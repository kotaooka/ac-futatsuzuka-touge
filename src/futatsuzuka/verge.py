import csv
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.spatial import cKDTree

from . import boulders, hardware, roadside, trees
from .ailine import draped
from .drawn import Floor
from .grid import Raster
from .hardware import UP
from .mesh import to_track
from .parts import join

GUTTER = 0.4
LID_LONG = 0.5
PROUD = 0.012
SUNK = 0.35
ARROWS, RIDER = 0.415, 0.585
PAINTED = 0.016
CLEAR = 0.006
FACED = 0.14
FOOT = 1.0
LEAN = 0.45
BULGE = 0.2
COBBLED = 0.09
LUMPS = {"boulder": (0.25, 0.2), "cobble": (0.14, 0.12)}
RIB = 0.22
RIB_GAP = 2.0
RIB_ROWS = 1.1
RIB_CELLS = 4
RIB_DEEP = 0.16
RIB_SHEET = 2.0
CELLS_WIDE = 4
CELLS_TALL = 2
LITTER = 0.05
LEVEL = 0.93
TUCK = 0.4
BENCH = 0.25
BENCH_RISE = 2.2
BENCH_REACH = 6.0
TALL = 2.6
BEND = 0.45
SHEET_HIGH = 2.0
FLAG_HIGH = 6.6
BAR = 0.45
LID = 0.36
RIM = 0.06
LID_HIGH = 0.002
RIM_HIGH = 0.008
SEAM_AT = 0.4
SEAM_WIDE = 0.08
SEAM_HIGH = 0.004


def slab(inner, outer, tile, deep=SUNK):
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(inner, axis=0), axis=1))] / tile
    out = []
    n = hardware.unit(np.cross(np.gradient(inner, axis=0), outer - inner))
    n *= np.sign(n[:, 1:2])
    side = hardware.unit((outer - inner) * [1, 0, 1])
    for low, high, normal, u in ((inner, outer, n, (0, 1)), (inner - UP * deep, inner, -side, (0.0, 0.02)), (outer - UP * deep, outer, side, (0.98, 1.0))):
        p = np.stack([low, high], 1).reshape(-1, 3)
        uv = np.stack([np.tile(u, len(low)), np.repeat(along, 2)], -1)
        out.append(hardware.wound(p, uv, np.repeat(normal, 2, 0), hardware.lattice(len(low), 2)))
    return join(out)


def border(road, row, dem, origin, wide, high, tile, follow=0.0):
    s, offset = roadside.spread(row, 1.0)
    a, _, z = roadside.beside(road, row.side, s, offset)
    b, _, _ = roadside.beside(road, row.side, s, offset + wide)
    rise = np.clip(roadside.level(dem, b, z) - z, 0, follow) if follow else np.zeros(len(s))
    rise = gaussian_filter1d(rise, 2.0, mode="nearest")
    return slab(to_track(np.c_[a, z + high], origin), to_track(np.c_[b, z + high + rise], origin), tile)


def gutter(road, row, dem, origin):
    tile = {"plain": 4.0, "lid": LID_LONG * 4, "grate": 1.0}[row.style]
    return {f"gutter_{row.style}": [border(road, row, dem, origin, GUTTER, PROUD, tile, 0.06)]}


def kerb(road, row, dem, origin):
    return {"gutter_plain": [border(road, row, dem, origin, 0.18, float(row.style), 4.0)]}


def slope(road, row, dem, origin, step=1.0, across=0.5):
    toe, top = np.reshape(row.offsets, (-1, 2)).T
    s = np.linspace(row.start, row.end, max(round((row.end - row.start) / step), 1) + 1)
    even = np.linspace(row.start, row.end, len(toe))
    toe, top = np.interp(s, even, toe), np.interp(s, even, top)
    away = np.linspace(toe, top, max(round((top - toe).max() / across), 1) + 1)
    grid = []
    for k in away:
        at, _, z = roadside.beside(road, row.side, s, k)
        level = gaussian_filter1d(roadside.level(dem, at, z), 1.0 / step, mode="nearest")
        grid.append(to_track(np.c_[at, level], origin))
    p = np.stack(grid, 1)
    n = hardware.unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    return p, n * np.sign(n[..., 1:2])


def fronted(road, row, dem, origin):
    p, n = slope(road, row, dem, origin, *LUMPS.get(row.style, (1.0, 0.5)))
    rough = dem.sample(p[..., 0] + origin[0], origin[1] - p[..., 2])
    proud = np.maximum(rough - p[..., 1], 0) * n[..., 1]
    return p, n, p + n * (FACED + gaussian_filter(maximum_filter(proud, 3), 0.7))[..., None]


def footing(face, toe):
    down = face[:, :1] - face[:, 1:2]
    flat = down * [1, 0, 1]
    long = np.linalg.norm(flat, axis=-1, keepdims=True)
    reach = np.minimum(FOOT * long / np.maximum(-down[..., 1:2], 0.2), LEAN * toe)
    return face[:, :1] + flat / np.maximum(long, 1e-6) * reach - UP * FOOT


def rested(face, high=0.4):
    drop = np.linalg.norm(face - face[:, :1], axis=-1).mean(0)
    k = int(np.clip(np.searchsorted(drop, high), 1, face.shape[1] - 3))
    way = gaussian_filter1d(face[:, k] - face[:, k + 2], 2.0, axis=0, mode="nearest") / 2
    out = face.copy()
    for j in range(k):
        out[:, j] = face[:, k] + way * (k - j)
    return out


def crest(p, dem, origin, deep=0.6):
    ground = dem.sample(p[:, -1, 0] + origin[0], origin[1] - p[:, -1, 2])
    top = p[:, -1:].copy()
    top[:, 0, 1] = np.fmin(top[:, 0, 1], ground) - deep
    return top


def wall(road, row, dem, origin):
    p, n, face = fronted(road, row, dem, origin)
    face = rested(face) if row.style in LUMPS and face.shape[1] > 6 else face
    rim = crest(p, dem, origin)
    face = np.concatenate([footing(face, row.offsets[0]), face, rim], 1)
    normal = np.concatenate([n[:, :1], n, n[:, -1:]], 1)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(face[:, 1], axis=0), axis=1))]
    up = np.c_[np.zeros(len(face)), np.cumsum(np.linalg.norm(np.diff(face, axis=1), axis=2), 1)]
    up += FOOT - up[:, 1:2]
    uv = np.stack([np.broadcast_to(along[:, None], up.shape), -up], -1) / (2.4 if row.style == "cobble" else 3.0)
    if row.style in LUMPS:
        height, _ = (boulders.cobbles if row.style == "cobble" else boulders.field)(uv[..., 0], uv[..., 1])
        face = face + normal * ((COBBLED if row.style == "cobble" else BULGE) * height)[..., None]
    back = np.concatenate([p[:, :1] - UP * FOOT, p, rim], 1) - normal * 0.3
    caps = [cap(face[i], back[i], hardware.unit(face[i, 1] - face[j, 1])) for i, j in ((0, 1), (-1, -2))]
    made = hardware.wound(face.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*face.shape[:2]))
    return {f"face_{row.style}": [made, *caps]}


def cap(front, back, outward):
    p = np.r_[front, back]
    k = len(front)
    t = np.array([[a, a + 1, k + a] for a in range(k - 1)] + [[a + 1, k + a + 1, k + a] for a in range(k - 1)])
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    flip = face @ outward < 0
    t[flip] = t[flip][:, ::-1]
    uv = np.c_[np.r_[np.zeros(k), np.full(k, 0.1)], np.r_[-np.arange(k), -np.arange(k)] * 0.1]
    return hardware.wound(p, uv, np.tile(outward, (len(p), 1)), t)


def rib(path, normal, wide, start=0.0, deep=RIB_DEEP):
    way = hardware.unit(np.gradient(path, axis=0))
    normal = hardware.unit(normal - way * (normal * way).sum(1)[:, None])
    side = np.cross(way, normal)
    along = start + np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))] / RIB_SHEET
    half, top = wide / 2, wide / 2
    parts = []
    for rows, out, across in (
        ([(half, -deep), (half, 0.03), (half, top - 0.012), (half - 0.012, top)], side, (0.0, 0.14, 0.24, 0.26)),
        ([(half - 0.012, top), (0.012 - half, top)], normal, (0.26, 0.74)),
        ([(0.012 - half, top), (-half, top - 0.012), (-half, 0.03), (-half, -deep)], -side, (0.74, 0.76, 0.86, 1.0)),
    ):
        p = np.stack([path + side * a + normal * b for a, b in rows], 1)
        uv = np.stack(np.broadcast_arrays(np.array(across)[None], along[:, None]), -1)
        parts.append(hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), np.repeat(out, len(rows), 0), hardware.lattice(len(path), len(rows))))
    for k, out in ((0, -way[0]), (-1, way[-1])):
        q = np.array([path[k] + side[k] * a + normal[k] * b for a, b in ((half, -deep), (-half, -deep), (-half, top), (half, top))])
        parts.append(hardware.wound(q, np.array([[0, 0], [1, 0], [1, 0.1], [0, 0.1]]) + [0, along[k]], np.tile(out, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return join(parts)


def ribs_of(line, n, steep):
    out = []
    half = RIB_CELLS // 2
    for axis in (0, 1):
        at, up, held = (np.moveaxis(a, axis, 0) for a in (line, n, steep))
        for row in range(0, at.shape[1], RIB_CELLS):
            for i in range(0, len(at) - half, half):
                if not (held[i, row] and held[i + half, row]):
                    continue
                path, normal = at[i : i + half + 1, row], up[i : i + half + 1, row]
                spot = np.arange(half + 1.0)
                inset = RIB * 0.7 / np.linalg.norm(path[1:] - path[:-1], axis=1)
                spot = np.sort(np.r_[spot, inset[0] if i % RIB_CELLS == 0 else half - inset[-1]])
                path, normal = (np.stack([np.interp(spot, np.arange(half + 1), a[:, k]) for k in range(3)], 1) for a in (path, normal))
                out.append(rib(path, normal, RIB, (i * 0.13 + row * 0.37 + axis * 0.21) % 1))
    return out


def frame(road, row, dem, origin):
    p, n = slope(road, row, dem, origin, RIB_GAP / RIB_CELLS, RIB_ROWS / RIB_CELLS)
    rough = dem.sample(p[..., 0] + origin[0], origin[1] - p[..., 2])
    proud = np.maximum(np.nan_to_num(rough - p[..., 1]), 0) * n[..., 1]
    swell = 0.03 + np.minimum(gaussian_filter(maximum_filter(proud, 3), 0.7), 0.3)
    face = p + n * swell[..., None]
    steep = n[..., 1] < LEVEL
    line = p + n * (0.04 + np.maximum(swell, gaussian_filter(swell, 2)))[..., None]
    ribs = ribs_of(line, n, steep)
    bolts = [anchor(line[i, k] + n[i, k] * RIB / 2, n[i, k]) for i in range(0, len(p), RIB_CELLS) for k in range(0, p.shape[1], RIB_CELLS) if steep[i, k]]
    face = face + n * (LITTER * np.array([1.0, 0.8, 0.1, 0.0])[np.arange(p.shape[1]) % RIB_CELLS])[None, :, None]
    face = np.where(steep[..., None], face, p - n * TUCK)
    rim = np.pad(p - n * TUCK, ((1, 1), (1, 1), (0, 0)), mode="edge")
    rim[1:-1, 1:-1] = face
    face, normal = rim, np.pad(n, ((1, 1), (1, 1), (0, 0)), mode="edge")
    i, k = np.mgrid[-1 : len(p) + 1, -1 : p.shape[1] + 1]
    uv = np.stack([i / RIB_CELLS / CELLS_WIDE, -k / RIB_CELLS / CELLS_TALL], -1)
    return {"rib_concrete": ribs, "steel": bolts, "shrub": sprigs(p + n * swell[..., None], n, steep), "face_frame": [hardware.wound(face.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*face.shape[:2]))]}


def sprigs(line, n, steep, seed=23):
    rng = np.random.default_rng(seed)
    high = np.arange(line.shape[1]) / max(line.shape[1] - 1, 1)
    patchy = gaussian_filter(rng.normal(size=steep.shape), (3, 2))
    k = np.flatnonzero((steep & (rng.random(steep.shape) < 0.05 + 0.3 * high + 0.35 * (patchy > 1.1 * patchy.std()))).ravel())
    if not len(k):
        return []
    way = hardware.unit(n.reshape(-1, 3)[k] * [1, 0, 1])
    return [trees.shoots(line.reshape(-1, 3)[k] - n.reshape(-1, 3)[k] * 0.1, way, rng, 0.3, 0.6)]


def benched(road, rows, dem):
    array = dem.array.copy()
    for row in rows:
        if row.kind != "frame":
            continue
        edge, other = (road.left, road.right) if row.side == "left" else (road.right, road.left)
        within = (road.s >= row.start - 1) & (road.s <= row.end + 1)
        lo, hi = edge[within].min(0) - BENCH_REACH, edge[within].max(0) + BENCH_REACH
        r0, c0 = (int(v) for v in dem.index(lo[0], hi[1]))
        r1, c1 = (int(v) for v in dem.index(hi[0], lo[1]))
        r, c = np.mgrid[max(r0, 0):min(r1 + 1, array.shape[0]), max(c0, 0):min(c1 + 1, array.shape[1])]
        spot = np.c_[dem.west + (c.ravel() + 0.5) * dem.cell, dem.north - (r.ravel() + 0.5) * dem.cell]
        fine = np.linspace(0, len(edge) - 1, len(edge) * 4)
        rim, far = (np.stack([np.interp(fine, np.arange(len(edge)), line[:, k]) for k in (0, 1)], -1) for line in (edge, other))
        gap, i = cKDTree(rim).query(spot)
        s, z = np.interp(fine[i], np.arange(len(edge)), road.s), np.interp(fine[i], np.arange(len(edge)), road.heights[:, -1 if row.side == "left" else 0])
        out = ((spot - rim[i]) * (rim[i] - far[i])).sum(1) > 0
        toe = row.offsets[0] - 0.1
        cap = z + BENCH + np.maximum(gap - toe, 0) * BENCH_RISE
        use = out & (gap < BENCH_REACH) & (s >= row.start) & (s <= row.end)
        old = array[r.ravel(), c.ravel()]
        array[r.ravel(), c.ravel()] = np.where(use, np.fmin(old, cap), old)
    return Raster(array, dem.west, dem.north, dem.cell)


def anchor(at, normal):
    _, side, rise = hardware.frame(normal)
    plate = hardware.block(at + normal * 0.008, (side, rise, normal), (0.24, 0.24, 0.02))
    return join([plate, hardware.lathe(at + normal * 0.015, normal, [0.075, 0.075, 0.05, 0.0], [0.0, 0.05, 0.095, 0.11], 10)])


def flags(road, row, dem, origin):
    a, b = (roadside.beside(road, side, np.array([row.start]), np.array([2.0])) for side in ("left", "right"))
    p, q = (to_track(np.c_[at, z + FLAG_HIGH], origin)[0] for at, _, z in (a, b))
    f = np.linspace(0, 1, 13)
    line = p + (q - p) * f[:, None] - UP * (1.6 * f * (1 - f))[:, None]
    way = hardware.unit((q - p) * [1, 0, 1])
    face = np.cross(way, UP)
    cloth = []
    for t in np.linspace(0.12, 0.88, 6):
        c = np.array([np.interp(t, f, line[:, k]) for k in range(3)])
        tri = np.array([c - way * 0.17, c + way * 0.17, c - UP * 0.42])
        uv = np.array([[0, 0], [1, 0], [0.5, 1]], float)
        cloth += [hardware.wound(tri, uv, np.tile(face * side, (3, 1)), np.array([[0, 1, 2]])) for side in (1, -1)]
    posts = [hardware.rod(end - UP * (FLAG_HIGH + 1.5), end + UP * 0.12, 0.034, 10) for end in (p, q)]
    return {"wire": [hardware.rod(i, j, 0.008, 4) for i, j in pairwise(line)], "flag": cloth, "steel": posts}


def line_of(road, row, dem, origin, step):
    s, offset = roadside.spread(row, step)
    at, n, z = roadside.beside(road, row.side, s, offset)
    return to_track(np.c_[at, roadside.level(dem, at, z)], origin), to_track(np.c_[at, z], origin), np.c_[n[:, 0], np.zeros(len(n)), -n[:, 1]]


def tallnet(road, row, dem, origin):
    foot, level, out = line_of(road, row, dem, origin, 2.0)
    level = level * [1, 0, 1] + UP * np.maximum(level[:, 1], foot[:, 1])[:, None]
    top = level + UP * TALL
    tip = top - out * BEND * 0.8 + UP * BEND
    steel = [hardware.rod(a - UP * 0.4, b, 0.032, 8) for a, b in zip(foot, top)] + [hardware.rod(a, b, 0.028, 8) for a, b in zip(top, tip)]
    steel += [hardware.rod(a, b, 0.022, 6) for h in (0.1, 1.25, TALL) for a, b in pairwise(level + UP * h)]
    barbs = [hardware.rod(a, b, 0.007, 3) for f in (0.33, 0.66, 1.0) for a, b in pairwise(top + (tip - top) * f)]
    return {"fence": steel, "net": [roadside.curtain(level + UP * 0.1, top, roadside.NET_TILE)], "wire": barbs}


def sheet(road, row, dem, origin):
    foot, level, _ = line_of(road, row, dem, origin, 1.0)
    top = level + UP * SHEET_HIGH
    steel = [hardware.rod(a - UP * 0.4, b, 0.03, 8) for a, b in zip(foot[::2], top[::2])]
    return {"steel": steel, "sheet": [roadside.curtain(foot - UP * 0.05, top, 2.0)]}


def banner(road, row, dem, origin):
    _, level, out = line_of(road, row, dem, origin, 0.5)
    line = level - out * 0.03
    if (np.cross(UP, -out[0]) @ (line[-1] - line[0])) < 0:
        line, out = line[::-1], out[::-1]
    u = np.linspace(0, 1, len(line))
    sag = 0.05 * np.sin(np.pi * u) ** 2
    p = np.stack([line + UP * 0.55, line + UP * (1.6 - sag)[:, None]], 1).reshape(-1, 3)
    uv = np.stack([np.repeat(u, 2), np.tile([1.0, 0.0], len(u))], -1)
    n = np.repeat(-out, 2, 0)
    t = hardware.lattice(len(u), 2)
    return {f"sign_{row.style}": [hardware.wound(p, uv, n, t)], "sheet": [hardware.wound(p + np.repeat(out, 2, 0) * 0.01, uv * 0.2, -n, t.copy())]}


MAKERS = {"gutter": gutter, "kerb": kerb, "wall": wall, "frame": frame, "flags": flags, "tallnet": tallnet, "sheet": sheet, "banner": banner}
SOLID = ("tallnet", "sheet")
FLAT = {"gutter": "GUTTER", "kerb": "KERB"}


def gathered(road, rows, dem, origin):
    made, hits = {}, []
    for row in rows:
        for name, group in MAKERS[row.kind](road, row, dem, origin).items():
            made.setdefault(name, []).extend(group)
        if row.kind in SOLID:
            foot, level, _ = line_of(road, row, dem, origin, 1.0)
            hits.append(hardware.slab(np.minimum(foot, level) - UP * 0.5, np.maximum(foot, level) + UP * 1.5))
        elif row.kind == "flags":
            hits += [hardware.block(np.r_[at[0, 0] - origin[0], z[0] + 1, origin[1] - at[0, 1]], ([1, 0, 0], UP, [0, 0, 1]), (0.12, 4.0, 0.12)) for at, _, z in (roadside.beside(road, side, np.array([row.start]), np.array([2.0])) for side in ("left", "right"))]
        elif row.kind in ("wall", "frame"):
            hits.append(faced(road, row, dem, origin))
    return made, hits


def faced(road, row, dem, origin):
    if row.kind == "wall":
        _, n, p = fronted(road, row, dem, origin)
    else:
        p, n = slope(road, row, dem, origin)
        p = p + n * (FACED + 0.03)
    p = np.concatenate([footing(p, row.offsets[0]) if row.kind == "wall" else p[:, :1] - UP * 0.5, p], 1)
    n = np.concatenate([n[:, :1], n], 1)
    return hardware.wound(p.reshape(-1, 3), np.zeros((p.shape[0] * p.shape[1], 2)), n.reshape(-1, 3), hardware.lattice(*p.shape[:2]))


def lying(road, rows, dem, origin):
    out = {}
    for row in rows:
        if row.kind in FLAT:
            for p, uv, n, t in next(iter(MAKERS[row.kind](road, row, dem, origin).values())):
                up = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
                up = up[:, 1] / np.maximum(np.linalg.norm(up, axis=1), 1e-12)
                out.setdefault(FLAT[row.kind], []).append((p, uv, n, t[up > 0.5]))
    return out


def load_marks(path):
    with open(path, encoding="utf-8", newline="") as file:
        return [(r["kind"], np.array([[float(v) for v in p.split(":")] for p in r["points"].split(";")]), float(r["width"] or 0), r["colour"]) for r in csv.DictReader(file)]


def on_line(road, points):
    way = np.gradient(road.centre, axis=0)
    left = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
    left *= np.sign(((road.left - road.right) * left).sum(1).mean())
    return np.stack([np.interp(points[:, 0], road.s, road.centre[:, k]) + points[:, 1] * np.interp(points[:, 0], road.s, left[:, k]) for k in (0, 1)], -1)


def ground_height(road, dem, origin):
    if isinstance(dem, Floor):
        return lambda plan: dem.sample(plan[:, 0], plan[:, 1])

    def height(plan):
        spots = to_track(np.c_[plan, np.zeros(len(plan))], origin)
        made = draped(road, origin, spots)
        return np.where(np.isfinite(made), made, dem.sample(plan[:, 0], plan[:, 1]))

    return height


def smooth(line, step=0.1):
    p = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    out = [line[:1]]
    for k in range(1, len(p) - 2):
        a, b, c, d = p[k - 1 : k + 3]
        t1 = np.linalg.norm(b - a) ** 0.5
        t2 = t1 + np.linalg.norm(c - b) ** 0.5
        t3 = t2 + np.linalg.norm(d - c) ** 0.5
        t = np.linspace(t1, t2, max(round(np.linalg.norm(c - b) / step), 1) + 1)[1:, None]
        a1 = (t1 - t) / t1 * a + t / t1 * b
        a2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        a3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        b1 = (t2 - t) / t2 * a1 + t / t2 * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(out)


def widened(rows, parts):
    f = np.linspace(0, rows.shape[1] - 1, (rows.shape[1] - 1) * parts + 1)
    k = np.minimum(f.astype(int), rows.shape[1] - 2)
    g = (f - k).reshape(1, -1, *[1] * (rows.ndim - 2))
    return rows[:, k] * (1 - g) + rows[:, k + 1] * g


def cleared(rows, z, height, parts=20):
    wide, level = widened(rows, 4), widened(z, 4)
    f = np.linspace(0, 1, parts + 1)[:, None, None]
    between = wide[:-1] * (1 - f[..., None]) + wide[1:] * f[..., None]
    ground = height(between.reshape(-1, 2)).reshape(between.shape[:-1])
    short = np.nan_to_num(np.maximum(ground + CLEAR - (level[:-1] * (1 - f) + level[1:] * f), 0)).max((0, 2))
    lift = np.maximum(np.r_[short, 0], np.r_[0, short])
    return z + lift[:, None]


SHARP = 3.0


def turns(marks, touch=0.02):
    lines = [(k, points, width, colour) for k, (kind, points, width, colour) in enumerate(marks) if kind == "line"]
    spots = [(points[end], k, end, points[1 if end == 0 else -2], width, colour) for k, points, width, colour in lines for end in (0, -1)]
    found = {}
    if not spots:
        return found
    for one, near in zip(spots, cKDTree(np.array([spot[0] for spot in spots])).query_ball_point(np.array([spot[0] for spot in spots]), touch), strict=True):
        others = [spots[j] for j in near if spots[j][1] != one[1]]
        if len(others) != 1 or others[0][4:] != one[4:]:
            continue
        here, there = (np.asarray(spot[3], float) - spot[0] for spot in (one, others[0]))
        here, there = here / np.hypot(*here), there / np.hypot(*there)
        middle = here + there
        across = here[0] * middle[1] - here[1] * middle[0]
        if np.hypot(*middle) > 1e-3 and abs(here @ middle) <= SHARP * abs(across):
            found[one[1], one[2]] = float(here @ middle / across)
    return found


def ribbon(line, width, height, origin, tile=1.6, step=0.5, turned=(0.0, 0.0)):
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    t = np.unique(np.r_[np.linspace(0, along[-1], max(round(along[-1] / step), 1) + 1), along])
    p = np.stack([np.interp(t, along, line[:, k]) for k in (0, 1)], -1)
    way = np.gradient(p, axis=0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None] * width / 2
    rows = np.stack([p + k * side for k in (-1, 0, 1)], 1)
    for end, lean in zip((0, -1), turned, strict=True):
        ahead = way[end] / np.hypot(*way[end])
        rows[end] += np.array([-1, 0, 1])[:, None] * ahead * lean * width / 2
    z = cleared(rows, height(rows.reshape(-1, 2)).reshape(-1, 3) + PAINTED, height).ravel()
    spots = to_track(np.c_[rows.reshape(-1, 2), z], origin)
    uv = np.stack([np.tile([0, 0.5, 1], len(t)), np.repeat(t / tile, 3)], -1)
    return hardware.wound(spots, uv, np.tile(UP, (len(spots), 1)), hardware.lattice(len(t), 3))


def arm(road, s, middle, half, deep, width, height, origin, step=0.25):
    shift = width * np.hypot(deep, half) / abs(half)
    f = np.linspace(0, 1, max(round(np.hypot(deep, half) / step), 1) + 1)
    rows = np.stack([np.c_[s - deep * f - shift * k, middle + half * f] for k in (0, 0.5, 1)], 1)
    flat = on_line(road, rows.reshape(-1, 2))
    spots = to_track(np.c_[flat, height(flat) + PAINTED], origin)
    uv = np.stack([np.tile([0, 0.5, 1], len(f)), np.repeat(f * np.hypot(deep, half) / 1.6, 3)], -1)
    faces = hardware.lattice(len(f), 3)
    if half < 0:
        faces = faces[:, ::-1]
    return hardware.wound(spots, uv, np.tile(UP, (len(spots), 1)), faces)


def crossing(points, long):
    a, b = points
    way = (b - a) / np.hypot(*(b - a))
    across = np.array([-way[1], way[0]]) * long / 2
    count = max(round(np.hypot(*(b - a)) / (2 * BAR)), 1)
    middle = a + (b - a) * np.linspace(0, 1, count + 1)[:, None]
    return [np.array([m - across, m + across]) for m in middle]


SHAFT = 0.075
AHEAD = (2.5, 0.225)
SPLIT = (2.2, 0.225)
HEAD = (0.225, 5.0, 2.8, 3.9, 0.55)
NECK = ((3.57, 0.15), (3.98, 0.3))
BRANCH = (-0.225, 2.5, 0.3, 1.4, -0.55)
SLANT = ((0.9, 1.01), (1.63, 1.73))
SUNK = 0.011
FINE = 0.4


def quarter(centre, r, start, end, steps=8):
    a = np.radians(np.linspace(start, end, steps))[:, None]
    return np.asarray(centre) + r * np.c_[np.cos(a), np.sin(a)]


def outline(turn="", long=5.0):
    h = SHAFT
    if turn == "straight_right":
        return (outline("straight_left", long) * [-1, 1])[::-1]
    shift = long - 5.0
    if turn == "right":
        base, front, rear, middle, barb = HEAD
        (low, small), (high, big) = NECK
        inner = quarter((base, low + shift), small, 180, 90)
        outer = quarter((base, high + shift), big, 90, 180)
        head = [[base, rear + shift], [barb, middle + shift], [base, front + shift]]
        return np.vstack([[-h, 0], [h, 0], inner, head, outer])
    size, half = SPLIT if turn == "straight_left" else AHEAD
    top = long - size
    straight = np.array([[-h, 0], [h, 0], [h, top], [half, top], [0, long], [-half, top], [-h, top]])
    if turn != "straight_left":
        return straight
    base, front, rear, middle, barb = BRANCH
    (back, back_out), (fore, fore_out) = SLANT
    return np.vstack([straight, [[-h, fore], [base, fore_out], [base, front], [barb, middle], [base, rear], [base, back_out], [-h, back]]])


def ears(plan):
    x, y = plan.T
    order = list(range(len(plan))) if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else list(range(len(plan)))[::-1]
    tris = []
    while len(order) > 3:
        for k in range(len(order)):
            i, j, m = order[k - 1], order[k], order[(k + 1) % len(order)]
            a, b, c = plan[i], plan[j], plan[m]
            if (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0] <= 1e-12:
                continue
            rest = plan[[q for q in order if q not in (i, j, m)]]
            d = [(c - b)[0] * (rest - b)[:, 1] - (c - b)[1] * (rest - b)[:, 0], (a - c)[0] * (rest - c)[:, 1] - (a - c)[1] * (rest - c)[:, 0], (b - a)[0] * (rest - a)[:, 1] - (b - a)[1] * (rest - a)[:, 0]]
            if len(rest) and ((d[0] >= 0) & (d[1] >= 0) & (d[2] >= 0)).any():
                continue
            tris.append([i, j, m])
            order.pop(k)
            break
        else:
            raise ValueError("輪郭が交差している")
    return plan, np.array(tris + [order])


def finer(plan, tris, step=FINE):
    points, out = [tuple(p) for p in plan], []
    index = {p: k for k, p in enumerate(points)}

    def at(p):
        key = (round(p[0], 9), round(p[1], 9))
        if key not in index:
            index[key] = len(points)
            points.append(key)
        return index[key]

    todo = [tuple(t) for t in tris]
    while todo:
        i, j, m = todo.pop()
        a, b, c = (np.array(points[q]) for q in (i, j, m))
        sides = [np.hypot(*(b - a)), np.hypot(*(c - b)), np.hypot(*(a - c))]
        if max(sides) <= step:
            out.append([i, j, m])
            continue
        k = int(np.argmax(sides))
        (p, q, r) = [(i, j, m), (j, m, i), (m, i, j)][k]
        mid = at((np.array(points[p]) + np.array(points[q])) / 2)
        todo += [(p, mid, r), (mid, q, r)]
    return np.array(points, float), np.array(out)


def fill(plan, height, origin, lift, uv=None):
    flat, tris = finer(*ears(np.asarray(plan, float)))
    spots = to_track(np.c_[flat, height(flat) + lift], origin)
    return hardware.wound(spots, (flat - flat.min(0)) / 4 if uv is None else uv(flat), np.tile(UP, (len(flat), 1)), tris)


FONT = Path(__file__).resolve().parents[2] / "cache" / "fonts" / "ZenMaruGothic-Bold.ttf"
LETTER = 48


def figures(word, size=(96, 160), thick=9, gap=12, fine=4):
    each = (size[0] - gap * (len(word) - 1)) / len(word)
    image = Image.new("L", (size[0] * fine, size[1] * fine), 0)
    draw = ImageDraw.Draw(image)

    def spot(k, x, y):
        return (each + gap) * k * fine + x * each * fine, y * size[1] * fine

    for k, letter in enumerate(word):
        if letter == "0":
            box = [*spot(k, 0, 0), *spot(k, 1, 1)]
            draw.rounded_rectangle([box[0], box[1], box[2] - 1, box[3] - 1], radius=each / 2 * fine, fill=255)
            inner = [box[0] + thick * fine, box[1] + thick * 1.6 * fine, box[2] - thick * fine - 1, box[3] - thick * 1.6 * fine - 1]
            draw.rounded_rectangle(inner, radius=(each / 2 - thick) * fine, fill=0)
        elif letter == "4":
            slim = thick / each
            draw.rectangle([*spot(k, 0.86 - slim, 0), *spot(k, 0.86, 1)], fill=255)
            draw.polygon([spot(k, 0.86 - slim, 0), spot(k, 0.86, 0), spot(k, slim, 0.65), spot(k, 0, 0.65)], fill=255)
            draw.rectangle([*spot(k, 0, 0.65), *spot(k, 1, 0.75)], fill=255)
        else:
            raise ValueError(f"no road figure for {letter}")
    return np.asarray(image.resize(size, Image.BOX)) > 127


def bicycle(size=(240, 150), thick=11, fine=4):
    image = Image.new("L", (size[0] * fine, size[1] * fine), 0)
    draw = ImageDraw.Draw(image)
    radius, low = 48, size[1] - 48
    rear, front = (48, low), (size[0] - 48, low)
    crank, seat = (108, low), (84, 38)

    def stroke(*spots, wide=thick):
        draw.line([(x * fine, y * fine) for x, y in spots], fill=255, width=wide * fine, joint="curve")
        for x, y in spots:
            draw.ellipse([(x - wide / 2) * fine, (y - wide / 2) * fine, (x + wide / 2) * fine, (y + wide / 2) * fine], fill=255)

    for x, y in (rear, front):
        draw.ellipse([(x - radius) * fine, (y - radius) * fine, (x + radius) * fine, (y + radius) * fine], outline=255, width=thick * fine)
    stroke(rear, crank, (168, 50), (89, 52), rear, wide=9)
    stroke(crank, seat, wide=9)
    stroke(front, (158, 14), (182, 10), wide=9)
    stroke((68, 34), (100, 34))
    return np.asarray(image.resize(size, Image.BOX)) > 127


@lru_cache
def letters(word, across=False):
    if across == "speed":
        return figures(word)
    if across == "picture":
        return {"bicycle": bicycle}[word]()
    face = ImageFont.truetype(str(FONT), LETTER)
    image = Image.new("L", (LETTER * len(word), LETTER) if across else (LETTER, LETTER * len(word)), 0)
    draw = ImageDraw.Draw(image)
    for k, letter in enumerate(word):
        draw.text((LETTER * (k + 0.5), LETTER / 2) if across else (LETTER / 2, LETTER * (k + 0.5)), letter, fill=255, font=face, anchor="mm")
    return np.asarray(image) > 127


def text(word, points, width, height, origin, across=False):
    if across not in ("speed", "picture") and not FONT.exists():
        return []
    tail, tip = points
    long = np.hypot(*(tip - tail))
    way = (tip - tail) / long
    right = np.array([way[1], -way[0]])
    ink = letters(word, across)
    rows, cols = ink.shape
    corners = []
    for i, row in enumerate(ink):
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            corners.append([(a, i + 1), (b, i + 1), (b, i), (a, i)])
    if not corners:
        return []
    c = np.asarray(corners, float).reshape(-1, 2)
    flat = tip + (c[:, :1] / cols - 0.5) * width * right - (c[:, 1:] / rows) * long * way
    base = np.arange(len(corners))[:, None] * 4
    tris = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
    spots = to_track(np.c_[flat, height(flat) + PAINTED], origin)
    return [hardware.wound(spots, c / [cols, rows], np.tile(UP, (len(flat), 1)), tris)]


def sticker(points, width, height, origin, step=0.4):
    tail, tip = points
    long = np.hypot(*(tip - tail))
    way = (tip - tail) / long
    right = np.array([way[1], -way[0]])
    v, u = np.meshgrid(np.linspace(0, 1, max(round(long / step), 1) + 1), np.linspace(0, 1, max(round(width / step), 1) + 1), indexing="ij")
    flat = tail + way * long * v.reshape(-1, 1) + right * width * (u.reshape(-1, 1) - 0.5)
    spots = to_track(np.c_[flat, height(flat) + PAINTED], origin)
    return hardware.wound(spots, np.c_[u.ravel(), 1 - v.ravel()], np.tile(UP, (len(flat), 1)), hardware.lattice(*v.shape))


def spaced(y):
    return y * ARROWS / 0.475 if y < 0.48 else 1 - (1 - y) * (1 - RIDER) / 0.5


def cyclist(size=(256, 1024)):
    wide, tall = size
    ink = Image.new("L", size, 0)
    draw = ImageDraw.Draw(ink)
    shapes = [[(0.5, k), (0.98, k + 0.14), (0.98, k + 0.215), (0.5, k + 0.075), (0.02, k + 0.215), (0.02, k + 0.14)] for k in (0.01, 0.135, 0.26)]
    shapes.append([(0.38, 0.36), (0.5, 0.33), (0.62, 0.36), (0.62, 0.435), (0.38, 0.435)])
    shapes.append([(0.27, 0.6), (0.73, 0.6), (0.66, 0.665), (0.6, 0.76), (0.4, 0.76), (0.34, 0.665)])
    shapes += [[(0.5 + k * 0.27, 0.605), (0.5 + k * 0.36, 0.615), (0.5 + k * 0.44, 0.725), (0.5 + k * 0.34, 0.725)] for k in (-1, 1)]
    shapes += [[(0.5 + k * 0.44, 0.732), (0.5 + k * 0.34, 0.732), (0.5 + k * 0.1, 0.775), (0.5 + k * 0.1, 0.8), (0.5 + k * 0.42, 0.765)] for k in (-1, 1)]
    shapes.append([(0.42, 0.79), (0.58, 0.79), (0.55, 0.985), (0.45, 0.985)])
    shapes += [[(0.24, 0.79), (0.34, 0.79), (0.34, 0.955), (0.17, 0.955), (0.17, 0.925), (0.24, 0.925)], [(0.66, 0.79), (0.76, 0.79), (0.76, 0.885), (0.83, 0.885), (0.83, 0.915), (0.66, 0.915)]]
    for shape in shapes:
        draw.polygon([(x * wide, spaced(y) * tall) for x, y in shape], fill=255)
    draw.ellipse([0.36 * wide, spaced(0.5) * tall, 0.64 * wide, spaced(0.59) * tall], fill=255)
    return ink


def arrow(points, height, origin, turn=""):
    tail, tip = points
    long = np.hypot(*(tip - tail))
    way = (tip - tail) / long
    right = np.array([way[1], -way[0]])
    local = outline(turn, long)
    plan = tail + local[:, :1] * right + local[:, 1:] * way
    return [fill(plan, height, origin, PAINTED, lambda flat: np.c_[(flat - tail) @ right / 2 + 0.5, (flat - tail) @ way / 1.6])]


def area(points, height, origin):
    return fill(points, height, origin, SUNK)


def lid(at, height, origin, count=20):
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    rings = [np.zeros((1, 2))] + [np.c_[np.cos(a), np.sin(a)] * r for r in (LID * 0.6, LID)]
    flat = np.concatenate(rings)
    plan = at + flat
    spots = to_track(np.c_[plan, height(plan) + PAINTED], origin)
    k = np.arange(count)
    n = (k + 1) % count
    t = np.concatenate([np.c_[np.zeros(count, int), 1 + k, 1 + n], np.c_[1 + k, 1 + count + k, 1 + count + n], np.c_[1 + k, 1 + count + n, 1 + n]])
    return hardware.wound(spots, 0.5 + flat / LID / 2, np.tile(UP, (len(spots), 1)), t)


def ring(at, inner, outer, lift, height, origin, count=20):
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    circle = np.c_[np.cos(a), np.sin(a)]
    plan = at + np.concatenate([np.zeros((1, 2)) if inner == 0 else circle * inner, circle * outer])
    spots = to_track(np.c_[plan, np.full(len(plan), height(at[None])[0] + lift)], origin)
    k = np.arange(count)
    n = (k + 1) % count
    if inner == 0:
        t = np.c_[np.zeros(count, int), 1 + k, 1 + n]
    else:
        t = np.concatenate([np.c_[k, count + k, count + n], np.c_[k, count + n, n]])
    return hardware.wound(spots, plan * 0.0, np.tile(UP, (len(spots), 1)), t)


def seam(road, s, height, origin, step=0.5):
    i = np.searchsorted(road.s, s)
    half = [np.linalg.norm(edge[i] - road.centre[i]) for edge in (road.left, road.right)]
    off = np.linspace(-half[1], half[0], max(round(sum(half) / step), 1) + 1)
    rows = np.stack([np.c_[np.full(len(off), s + d), off] for d in (-SEAM_WIDE / 2, SEAM_WIDE / 2)], 1)
    flat = on_line(road, rows.reshape(-1, 2))
    spots = to_track(np.c_[flat, height(flat) + SEAM_HIGH], origin)
    return hardware.wound(spots, flat * 0.0, np.tile(UP, (len(spots), 1)), hardware.lattice(len(off), 2)[:, ::-1])


def bumps(road, marks, surface, dem, origin):
    height = ground_height(road, dem, origin)
    out = {"MANHOLE": [], "SEAM": []}
    for kind, points, _, _ in marks:
        if kind == "manhole":
            at = on_line(road, points)[0]
            out["MANHOLE"] += [ring(at, 0, LID, LID_HIGH, height, origin), ring(at, LID, LID + RIM, RIM_HIGH, height, origin)]
    for kind, start, _, _ in surface:
        if kind == "across":
            out["SEAM"] += [seam(road, start + d, height, origin) for d in (-SEAM_AT, SEAM_AT)]
    return out


def painted(road, marks, dem, origin):
    height = ground_height(road, dem, origin)
    made, joined = {}, turns(marks)
    for k, (kind, points, width, colour) in enumerate(marks):
        if kind == "manhole":
            made.setdefault("manhole", []).append(lid(on_line(road, points)[0], height, origin))
        elif kind == "chevron":
            for s, middle, *rest in points:
                half, deep = rest if rest else (0.75, 1.0)
                made.setdefault(colour, []).extend(arm(road, s, middle, k * half, deep, width, height, origin) for k in (-1, 1))
        elif kind.startswith(("text_", "across_", "speed_", "picture_")):
            style, word = kind.split("_", 1)
            made.setdefault(colour, []).extend(text(word, points + origin, width, height, origin, {"text": False, "across": True, "speed": "speed", "picture": "picture"}[style]))
        elif kind == "navi":
            made.setdefault("navi", []).append(sticker(points + origin, width, height, origin))
        elif kind == "bar":
            made.setdefault(colour, []).append(fill(points + origin, height, origin, PAINTED, lambda flat: flat / 1.6))
        elif kind == "area":
            made.setdefault(colour, []).append(area(points + origin, height, origin))
        else:
            plan = smooth(points) + origin if kind == "curve" else points + origin
            for line in crossing(plan, width) if kind == "crosswalk" else [plan]:
                made.setdefault(colour, []).extend(arrow(line, height, origin, kind[6:]) if kind.startswith("arrow") else [ribbon(line, BAR if kind == "crosswalk" else width, height, origin, turned=(joined.get((k, 0), 0.0), joined.get((k, -1), 0.0)))])
    return made
