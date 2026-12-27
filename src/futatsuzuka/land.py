import csv
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    grey_closing,
    map_coordinates,
    minimum_filter,
)
from scipy.spatial import Delaunay, cKDTree

from .drawn import Floor
from .fetch import store
from .grid import ORIGIN, mosaic
from .hardware import lattice, wound
from .kn5 import Mesh
from .mesh import dense_edge, inside_polygon, to_track

WEST, SOUTH, EAST, NORTH = -366, -862, 434, 938
HOME = WEST, SOUTH, EAST, NORTH
TILES = "https://cyberjapandata.gsi.go.jp/xyz/dem_png/14/{x}/{y}.png"
ZOOM = 14
REACH = 4000.0
COARSE = 50.0
CANOPY = 17.0
FINE = 6
CROWN = 1.1
STAND = 46.0, 11.5
ROWS = 13.0
STANDING = 3400.0
HILL = 20.0, 12.0
NEARBY = 1800.0
BLOCK = 700.0
SHEET = 400
PIXELS = 2048
LIFT = 0.035
LOW = 0.012
KERB = 0.15
SUNK = 0.45
SIDE_LINE = 0.4
_LONLAT = Transformer.from_crs(6677, 4326, always_xy=True)


class Layered:
    def __init__(self, *rasters):
        self.rasters = rasters

    def sample(self, east, north, order=1):
        out = self.rasters[0].sample(east, north, order)
        for more in self.rasters[1:]:
            out = np.where(np.isfinite(out), out, more.sample(east, north, order))
        return out


def wide(cache, origin=ORIGIN, area=HOME):
    west, south, east, north = area
    return mosaic(Path(cache) / "grd50", origin[0] + west, origin[1] + south, origin[0] + east, origin[1] + north, 0.5)


def tile_at(east, north):
    lon, lat = _LONLAT.transform(east, north)
    n = 2.0**ZOOM
    return (np.asarray(lon) + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n


def decoded(data):
    a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(np.int64)
    v = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
    return np.where(v == 1 << 23, np.nan, np.where(v < 1 << 23, v, v - (1 << 24)) * 0.01).astype(np.float32)


def fetched(cache, x, y):
    path = Path(cache) / "gsi10" / f"{x}_{y}.png"
    if not path.exists():
        request = urllib.request.Request(TILES.format(x=x, y=y), headers={"User-Agent": "futatsuzuka-build/0.1"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            data = reply.read()
        store(path, lambda file: file.write(data))
    return decoded(path.read_bytes())


def around(cache, origin=ORIGIN, reach=REACH):
    corner = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * (reach + 200) + origin
    x, y = tile_at(*corner.T)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()), int(y.max())
    keys = [(a, b) for b in range(y0, y1 + 1) for a in range(x0, x1 + 1)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda key: fetched(cache, *key), keys))
    wide_, tall = x1 - x0 + 1, y1 - y0 + 1
    whole = np.block([[got[b * wide_ + a] for a in range(wide_)] for b in range(tall)])
    whole = np.where(np.isfinite(whole), whole, np.nanmin(whole))

    def sample(east, north):
        u, v = tile_at(east, north)
        return map_coordinates(whole, [(v - y0) * 256 - 0.5, (u - x0) * 256 - 0.5], order=1, mode="nearest")

    return sample


def known(x, y, ground, origin, reach):
    spots = [(x + reach * a, y + reach * b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return np.array([np.isfinite(ground.sample(east + origin[0], north + origin[1])) for east, north in spots])


def crowned(corners, quads, fine=FINE, crown=CROWN, seed=4):
    share = np.bincount(quads.ravel(), minlength=len(corners))
    free = (share == 4).astype(float)
    f = np.linspace(0, 1, fine + 1)
    a, b = (q.ravel() for q in np.meshgrid(f, f))
    weight = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b])
    points = np.einsum("qkc,kn->qnc", corners[quads], weight).reshape(-1, 3)
    held = np.einsum("qk,kn->qn", free[quads], weight).ravel()
    i = np.arange((fine + 1) ** 2).reshape(fine + 1, fine + 1)
    cell = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    cell = np.concatenate([cell[:, [0, 1, 2]], cell[:, [0, 2, 3]]])
    tris = (cell[None] + np.arange(len(quads))[:, None, None] * len(a)).reshape(-1, 3)
    step = np.linalg.norm(np.diff(corners[quads[0]][:2], axis=0)[0][[0, 2]]) / fine
    at = np.round(points[:, [0, 2]] / step).astype(int)
    at -= at.min(0)
    spots, same = np.unique(at, axis=0, return_inverse=True)
    noise = gaussian_filter(np.random.default_rng(seed).normal(size=spots.max(0) + 1), 0.55)
    noise = (noise - noise.mean()) / noise.std() * crown
    merged = np.empty((len(spots), 3))
    merged[same.ravel()] = points
    lift = np.zeros(len(spots))
    lift[same.ravel()] = np.clip(held * 2, 0, 1)
    merged[:, 1] += noise[spots[:, 0], spots[:, 1]] * lift
    return merged, same.ravel()[tris]


def stands(x, y, high, cells, wooded, seed=9, steps=2, land=None, taken=None):
    rng = np.random.default_rng(seed)
    long, tall = STAND
    land = high if land is None else land
    level, lift = (RegularGridInterpolator((y[:, 0], x[0]), a, bounds_error=False, fill_value=None) for a in (gaussian_filter(np.maximum(high, land), 0.6), np.maximum(high - land, 0)))
    low = np.stack([x[:-1, :-1].ravel()[cells], y[:-1, :-1].ravel()[cells]], -1)
    many = max(round(COARSE / ROWS * COARSE / long * 1.15), 1)
    spot = np.repeat(low, many, 0) + rng.random((len(low) * many, 2)) * COARSE
    owner = np.repeat(np.arange(len(low)), many)
    grown = RegularGridInterpolator((y[:, 0], x[0]), wooded, bounds_error=False, fill_value=0.0)
    around = spot[:, None] + np.array([[0, 0], [long / 2, 0], [-long / 2, 0], [0, long / 2], [0, -long / 2]])
    held = grown(around[..., ::-1].reshape(-1, 2)).reshape(-1, 5)
    held = (held[:, 0] > 0.6) & (held.min(1) > 0.3)
    if taken is not None:
        held &= ~taken(around.reshape(-1, 2)).reshape(-1, 5).any(1)
    spot, owner = spot[held], owner[held]
    east, north = (level(spot[:, ::-1] + d) - level(spot[:, ::-1] - d) for d in ([0, 20.0], [20.0, 0]))
    rise = np.c_[east, north] / 40.0
    steep = np.hypot(*rise.T)
    turn = np.where(steep > 0.12, np.arctan2(rise[:, 0], -rise[:, 1]) + rng.normal(0, 0.3, len(spot)), rng.uniform(0, np.pi, len(spot)))
    way = np.c_[np.cos(turn), np.sin(turn)]
    f = np.linspace(-0.5, 0.5, steps + 1)
    size = rng.uniform(0.85, 1.2, len(spot))
    at = spot[:, None] + way[:, None] * (f[None] * long * size[:, None])[..., None]
    foot = level(at[..., ::-1].reshape(-1, 2)).reshape(at.shape[:2]) - 2.5
    top = foot + (tall * size + 0.35 * np.clip(CANOPY - lift(spot[:, ::-1]), 0, CANOPY) * (0 if land is high else 1))[:, None]
    p = np.stack([np.c_[at.reshape(-1, 2), z.ravel()] for z in (foot, top)], 1).reshape(-1, 3)
    shift = rng.random(len(spot))[:, None]
    u = np.repeat((f[None] + 0.5 + shift).ravel(), 2)
    uv = np.c_[u, np.tile([1.0, 0.01], len(u) // 2)]
    out = np.c_[-rise, np.ones(len(rise)) * 1.3]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    normal = to_track(np.repeat(out, 2 * (steps + 1), 0), (0, 0))
    k = np.arange(steps) * 2
    one = np.concatenate([np.c_[k, k + 2, k + 3], np.c_[k, k + 3, k + 1]])
    one = np.concatenate([one, one[:, ::-1]])
    tris = (one[None] + np.arange(len(spot))[:, None, None] * 2 * (steps + 1)).reshape(-1, 3)
    return to_track(p, (0, 0)), uv, normal, tris, np.repeat(owner, len(one))


def outer(cache, origin=ORIGIN, inset=40.0, ground=None, close=None, wood=False):
    sample = around(cache, origin)
    g = np.arange(-REACH, REACH + 1, COARSE)
    x, y = np.meshgrid(g, g)
    z = sample((x + origin[0]).ravel(), (y + origin[1]).ravel()).reshape(x.shape)
    slope = np.hypot(*np.gradient(gaussian_filter(z, 1.0), COARSE))
    wooded = np.clip((slope - 0.1) / 0.12, 0, 1)
    hill = np.maximum(grey_closing(wooded, 5), np.clip((z - minimum_filter(z, 11) - HILL[0]) / HILL[1], 0, 1))
    wooded = np.maximum(wooded, hill)
    rng = np.random.default_rng(3)
    inside = (x > WEST + inset) & (x < EAST - inset) & (y > SOUTH + inset) & (y < NORTH - inset)
    beside = (x > WEST - COARSE) & (x < EAST + COARSE) & (y > SOUTH - COARSE) & (y < NORTH + COARSE)
    if ground is not None:
        inside, beside = known(x, y, ground, origin, inset).all(0), known(x, y, ground, origin, COARSE).any(0)
    high = z + wooded * (CANOPY + rng.normal(0, 2.5, z.shape)) * ~beside - 3.0 * beside
    p = to_track(np.stack([x, y, high], -1).reshape(-1, 3), (0, 0))
    i = np.arange(x.size).reshape(x.shape)
    quad = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    cells = np.flatnonzero(~inside.ravel()[quad].all(1))
    quad = quad[cells]
    near = np.zeros(len(quad), bool)
    if close is not None:
        near = (cKDTree(close).query(p[quad].mean(1)[:, [0, 2]])[0] < NEARBY) & (wooded.ravel()[quad].mean(1) > 0.5)
    meshes = []
    if near.any():
        block = np.floor(p[quad[near]].mean(1)[:, [0, 2]] / BLOCK).astype(int)
        points, fine = crowned(p, quad[near])
        _, block = np.unique(block, axis=0, return_inverse=True)
        block = np.repeat(block.ravel(), len(fine) // near.sum())
        smooth = Mesh("x", points, points[:, [0, 2]] / 160.0, fine, "x").normals()
        for k in range(block.max() + 1):
            used, tri = np.unique(fine[block == k], return_inverse=True)
            meshes.append(Mesh(f"FAR_canopy_near_{k:02d}", points[used], points[used][:, [0, 2]] / 160.0, tri.reshape(-1, 3), "canopy", normal=smooth[used], shadows=False))
        if wood:

            def taken(spots):
                if ground is None:
                    return (spots[:, 0] > WEST) & (spots[:, 0] < EAST) & (spots[:, 1] > SOUTH) & (spots[:, 1] < NORTH)
                return np.isfinite(ground.sample(spots[:, 0] + origin[0], spots[:, 1] + origin[1]))

            seen = (cKDTree(close).query(p[quad].mean(1)[:, [0, 2]])[0] < STANDING) & (wooded.ravel()[quad].mean(1) > 0.5)
            spots, uv, normal, tris, owner = stands(x, y, high, cells[seen], wooded, land=z, taken=taken)
            block = np.floor(p[quad[seen]].mean(1)[:, [0, 2]] / BLOCK).astype(int)
            block = np.unique(block, axis=0, return_inverse=True)[1].ravel()[owner]
            for k in range(block.max() + 1):
                used, tri = np.unique(tris[block == k], return_inverse=True)
                meshes.append(Mesh(f"FAR_stand_{k:02d}", spots[used], uv[used], tri.reshape(-1, 3), "far_stand", normal=normal[used], shadows=False))
        quad = quad[~near]
    tris = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
    whole = Mesh("x", p, p[:, [0, 2]] / 160.0, tris, "x")
    normal = whole.normals()
    if normal[:, 1].mean() < 0:
        tris, normal = tris[:, ::-1], -normal
    open_ = wooded.ravel()[tris].mean(1) < 0.35
    for name, mine in (("canopy", ~open_), ("meadow", open_)):
        used, t = np.unique(tris[mine], return_inverse=True)
        meshes.append(Mesh(f"FAR_{name}", p[used], whole.uv[used], t.reshape(-1, 3), name, normal=normal[used], shadows=False))
    return meshes


def summer(rgb, green=(0.86, 1.02, 0.7), rich=1.35, bright=0.58, sober=True):
    a = np.asarray(rgb, float)
    grey = a.mean(-1, keepdims=True)
    if sober:
        blue = np.clip(((a[..., 2:] - a[..., :1]) / np.maximum(grey, 1) - 0.12) / 0.14, 0, 1)
        a = a * (1 - blue) + np.minimum(grey, 120) * np.array([1.0, 0.94, 0.84]) * blue
        grey = a.mean(-1, keepdims=True)
    return np.clip((grey + (a - grey) * rich) * green * bright, 0, 255)


def pictures(photo, origin=ORIGIN, area=HOME):
    out = {}
    west, south, east, north = area
    for a in range(west, east, SHEET):
        for b in range(south, north, SHEET):
            c = (np.arange(PIXELS) + 0.5) / PIXELS * SHEET
            x, y = np.meshgrid(a + c + origin[0], b + SHEET - c + origin[1])
            seen = photo.sample(x, y)
            if seen.any():
                out[f"land_{(a - west) // SHEET}_{(b - south) // SHEET}"] = Image.fromarray(summer(seen).astype(np.uint8))
    for name, spot in (("canopy", (150, 330)), ("meadow", (290, -470 + 390))):
        c = (np.arange(1024) + 0.5) / 1024 * 160
        x, y = np.meshgrid(spot[0] + c + origin[0], spot[1] + 160 - c + origin[1])
        out[name] = Image.fromarray(tiled(evened(summer(photo.sample(x, y)), 0.5 if name == "canopy" else 1.0)).astype(np.uint8))
    return out


def evened(a, keep):
    light = np.maximum(np.asarray(a, float).mean(-1, keepdims=True), 4.0)
    middle = light.mean() * 1.12
    return np.clip(a, 1.5, 255) * (light / middle) ** (keep - 1)


def tiled(a, share=0.18):
    a = np.asarray(a, float)
    low = gaussian_filter(a, (90, 90, 0), mode="nearest")
    a = a - low + a.mean((0, 1))
    for axis in (0, 1):
        a = np.moveaxis(a, axis, 0)
        n = int(len(a) * share)
        w = np.linspace(0, 1, n)[:, None, None]
        head = a[:n] * w + a[-n:] * (1 - w)
        a = np.concatenate([head, a[n:-n]])
        a = np.moveaxis(a, 0, axis)
    return np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)).astype(float)


def sheet_of(middle, origin=ORIGIN, area=HOME):
    west, south, east, north = area
    k = np.floor((middle - origin - [west, south]) / SHEET).astype(int)
    return np.clip(k, 0, [(east - west) // SHEET - 1, (north - south - 1) // SHEET])


def sheet_uv(points, key, origin=ORIGIN, area=HOME):
    q = (points[:, :2] - origin - [area[0], area[1]]) / SHEET - key
    return np.c_[q[:, 0], 1 - q[:, 1]]


def load(path):
    with open(path, encoding="utf-8", newline="") as file:
        return [(r["name"], r["kind"], np.array([[float(v) for v in p.split(":")] for p in r["points"].split(";")])) for r in csv.DictReader(file)]


YARDS = {"lot": "lane", "gravel": "gravel", "concrete": "yard_concrete", "field": "soil"}
PARKED = ("lot", "gravel", "concrete")
WALKS = "brickwalk", "plainwalk", "bricktop", "tartop", "greytop"


def lids(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [np.array([[float(v) for v in p.split(":")] for p in row["points"].split(";")]) for row in csv.DictReader(f)]


def under(yard, covers):
    out = []
    for cover in covers:
        spots = np.random.default_rng(3).uniform(yard.min(0), yard.max(0), (400, 2))
        inner = spots[inside_polygon(spots, yard)]
        if len(inner) and inside_polygon(inner, cover[:, :2]).mean() > 0.9:
            out.append(cover)
    return out


def lidded(raster, covers, origin=ORIGIN):
    out = raster.array.copy()
    for cover in covers:
        row, col = raster.index(cover[:, 0] + origin[0], cover[:, 1] + origin[1])
        y, x = np.mgrid[int(row.min()) : int(row.max()) + 2, int(col.min()) : int(col.max()) + 2].reshape(2, -1)
        at = np.c_[raster.west + (x + 0.5) * raster.cell, raster.north - (y + 0.5) * raster.cell] - origin
        slope = np.linalg.lstsq(np.c_[cover[:, :2] - cover[0, :2], np.ones(len(cover))], cover[:, 2], rcond=None)[0]
        within = inside_polygon(at, cover[:, :2])
        out[y[within], x[within]] = np.c_[at - cover[0, :2], np.ones(len(at))][within] @ slope
    return type(raster)(out, raster.west, raster.north, raster.cell)


def lined(knots, step=1.0):
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(knots[:, :2], axis=0).T))]
    t = np.linspace(0, along[-1], max(round(along[-1] / step), 2) + 1)
    out = np.stack([np.interp(t, along, knots[:, k]) for k in range(3)], 1)
    pinned = out.copy()
    out = gaussian_filter1d(out, 5.0, axis=0, mode="nearest")
    share = np.clip(np.minimum(t, 12.0) / 12.0, 0, 1)[:, None]
    return pinned * (1 - share) + out * share, t


def outline(kind, knots, origin=ORIGIN):
    if kind in (*YARDS, "walkway", "brickwalk") or kind.startswith("kerbwalk"):
        return knots[:, :2] + origin
    line, _ = lined(knots)
    side = sideways(line)
    return np.concatenate([line[:, :2] - side * line[:, 2:] / 2, (line[:, :2] + side * line[:, 2:] / 2)[::-1]]) + origin


def sideways(line):
    way = np.gradient(line[:, :2], axis=0)
    return np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]


def woven(p, uv):
    rows, cols = p.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]])
    flat = p.reshape(-1, 3)
    normal = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    normal = (normal * np.sign(normal[..., 1:2])).reshape(-1, 3)
    return wound(flat, uv.reshape(-1, 2), normal, t)


STEEPEST = 0.08


def road_parts(knots, dem, origin=ORIGIN, count=9, red=None, centred=None):
    line, t = lined(knots)
    side, half = sideways(line), line[:, 2] / 2
    f = np.linspace(-1, 1, count)
    at = line[:, None, :2] + side[:, None] * (f[None] * half[:, None])[..., None] + origin
    level = dem.sample(at[..., 0].ravel(), at[..., 1].ravel()).reshape(at.shape[:2])
    rough = level
    level = gaussian_filter1d(level, 4.0, axis=0, mode="nearest")
    level = level * 0.4 + np.polynomial.polynomial.polyval(f, np.polynomial.polynomial.polyfit(f, level.T, 2)) * 0.6
    middle, most = level[:, count // 2, None], STEEPEST * np.abs(f[None] * half[:, None])
    level = middle + np.clip(level - middle, -most, most)
    rough = rough[:, count // 2, None] + np.clip(rough - rough[:, count // 2, None], -2 * most, 2 * most)
    share = np.clip(t / 5.0, 0, 1)[:, None]
    level = rough * (1 - share) + (level + LIFT) * share

    def strip(low, high, name, lift=0.015, keep=slice(None), across=3):
        g = np.stack([low + (high - low) * k for k in np.linspace(0, 1, across)], 1)[keep]
        z = np.stack([[np.interp(v, f * h, row) for v in vs] for vs, h, row in zip(g, half[keep], level[keep])]) + lift
        spot = line[keep][:, None, :2] + side[keep][:, None] * g[..., None] + origin
        uv = np.stack([np.tile(np.linspace(0, 1, across), (len(g), 1)), np.repeat(t[keep][:, None] / 1.6, across, 1)], -1) if name != "road_red" else np.stack([g / 4, np.repeat(t[keep][:, None] / 4, across, 1)], -1)
        out.setdefault(name, []).append(woven(to_track(np.concatenate([spot, z[..., None]], -1), origin), uv))

    out = {"lane": [woven(to_track(np.concatenate([at, level[..., None]], -1), origin), np.stack([f[None] * half[:, None] / 4, np.repeat(t[:, None] / 4, count, 1)], -1))]}
    edge = np.maximum(half - SIDE_LINE, 0.5)
    if red is not None:
        centre = np.interp(t, *np.transpose(centred)) if centred is not None else np.zeros(len(t))
        low = centre + GAP if red[2] is None else -edge + GAP if red[2] == "edge" else np.full(len(t), red[2])
        high = centre - GAP if red[3] is None else edge - GAP if red[3] == "edge" else np.full(len(t), red[3])
        strip(low, high, "road_red", 0.009, (t > red[0]) & (t < red[1]), 13)
    for sign in (-1, 1):
        strip(sign * edge - 0.075, sign * edge + 0.075, "white", keep=t > 1.0)
    return out, strip, t


def lanes(rows, dem, origin=ORIGIN, shapes=(), floor=None, mouths=()):
    roads = [road_parts(k, dem, origin)[0]["lane"][0] for _, kind, k in rows if kind == "road"]
    if floor:
        roads = [raised([part], k, shapes, floor, origin)[0] for part, k in zip(roads, [k for _, kind, k in rows if kind == "road"], strict=True)]
    under = Below(roads, dem, origin)
    lots = [part for _, part in yards(rows, under, origin, shapes, mouths, floor) if len(part[3])]
    lots += [walkway_parts(k[:, :2] + origin, under, origin)[0] for _, kind, k in rows if kind == "walkway"]
    return [Mesh("lane", part[0], part[1], part[3], "lane") for part in tucked(roads, shapes, origin) + lots]


def pieces(road, step=2):
    left, right = ((np.r_[side[:-1][::step], side[-1:]])[:, :2] for side in (road.left, road.right))
    return [np.array([right[i], right[i + 1], left[i + 1], left[i]]) for i in range(len(left) - 1)]


def reached(rows, rings, dem, origin=ORIGIN, gap=0.9, over=0.12, drop=0.25):
    rings = [np.asarray(ring)[:, :2] - origin for ring in rings]
    corners = np.array([[*ring.min(0), *ring.max(0)] for ring in rings]).reshape(-1, 4)
    out, laid = [], []
    for name, kind, knots in rows:
        if kind not in PARKED:
            out.append((name, kind, knots))
            continue
        line = ringed(np.asarray(knots, float)[:, :2], 0.5)
        near = (corners[:, :2] < line.max(0) + gap).all(1) & (corners[:, 2:] > line.min(0) - gap).all(1)
        others = [ring for ring, some in zip(rings, near, strict=True) if some] + [ring for ring in laid if (ring.min(0) < line.max(0) + gap).all() and (ring.max(0) > line.min(0) - gap).all()]
        if others:
            rim = np.concatenate([ringed(ring, 0.1) for ring in others])
            away, i = cKDTree(rim).query(line)
            way = (rim[i] - line) / np.maximum(away, 1e-9)[:, None]
            spot = rim[i] + way * over
            step = np.abs(dem.sample(*(spot + origin).T) - dem.sample(*(line + origin).T))
            free = ~np.any([inside_polygon(line, ring) for ring in others], axis=0)
            move = free & (away > 1e-6) & (away < gap) & (step < drop)
            line = np.where(move[:, None], spot, line)
        laid.append(line)
        out.append((name, kind, np.c_[line, np.zeros((len(line), np.asarray(knots).shape[1] - 2))]))
    return out


def yards(rows, under, origin=ORIGIN, shapes=(), mouths=(), floor=None, walks=()):
    rows = [(kind, knots[:, :2]) for _, kind, knots in rows if kind in YARDS]
    holes = [np.asarray(shape)[:, :2] - origin for shape in [*shapes, *walks]]
    out = []
    for i, (kind, ring) in enumerate(rows):
        part = lot_parts(ring + origin, under, origin, mouths=shapes if len(shapes) else mouths)
        for hole in [*holes, *(other for _, other in rows[:i])]:
            part = carved(part, hole)
        if floor is not None:
            beside = [k for k, (_, other) in enumerate(rows[:i]) if len(out[k][1][3]) and (other.min(0) < ring.max(0) + 0.1).all() and (other.max(0) > ring.min(0) - 0.1).all()]
            laid = Floor([Mesh("lane", *(out[k][1][j] for j in (0, 1, 3)), "lane") for k in beside], floor, origin) if beside else floor
            edges = [*holes, *(rows[k][1] for k in beside)]
            part = flushed(stitched(part, edges), edges, laid, origin) if edges else part
        out.append((kind, part))
    return out


def stitched(part, holes, longest=0.25, near=2e-3):
    p, uv, normal, tris = part
    if not len(tris):
        return part
    plan = np.c_[p[:, 0], -p[:, 2]]
    holes = [hole for hole in holes if not ((plan.min(0) > hole.max(0) + near).any() or (plan.max(0) < hole.min(0) - near).any())]
    if not holes:
        return part
    a, b = (np.concatenate(some) for some in zip(*((hole, np.roll(hole, -1, 0)) for hole in holes), strict=True))
    rows = np.concatenate([p, uv, normal], 1)
    while True:
        ends = np.sort(np.stack([tris, np.roll(tris, -1, 1)], -1).reshape(-1, 2), 1)
        order, count = np.unique(ends, axis=0, return_inverse=True, return_counts=True)[1:]
        flat = rows[:, [0, 2]] * [1, -1]
        long = np.hypot(*(flat[ends[:, 0]] - flat[ends[:, 1]]).T)
        some = np.flatnonzero((count[order.ravel()] == 1) & (long > longest))
        some = some[off_lines(flat[ends[some]].mean(1), a, b) < near] if len(some) else some
        some = some[np.unique(some // 3, return_index=True)[1]]
        if not len(some):
            return rows[:, :3], rows[:, 3:5], rows[:, 5:8], tris
        face, turn = some // 3, some % 3
        first, second, third = (tris[face, (turn + k) % 3] for k in range(3))
        fresh = len(rows) + np.arange(len(some))
        rows = np.r_[rows, (rows[first] + rows[second]) / 2]
        tris = np.r_[np.delete(tris, face, 0), np.c_[first, fresh, third], np.c_[fresh, second, third]]


def off_lines(at, a, b, size=2000):
    way = b - a
    square = np.maximum((way**2).sum(1), 1e-12)
    out = []
    for k in range(0, len(at), size):
        rel = at[k : k + size, None] - a[None]
        share = np.clip((rel * way).sum(-1) / square, 0, 1)
        out.append(np.linalg.norm(rel - share[..., None] * way, axis=-1).min(1))
    return np.concatenate(out)


def carved(part, hole, near=1e-4):
    p, uv, normal, tris = part
    if not len(tris):
        return part
    plan = np.c_[p[:, 0], -p[:, 2]]
    if (plan.min(0) > hole.max(0)).any() or (plan.max(0) < hole.min(0)).any():
        return part
    soup = np.concatenate([p, uv, normal], 1)[tris]
    for a, b in zip(hole, np.roll(hole, -1, 0), strict=True):
        way = b - a
        long = np.hypot(*way)
        if long < 1e-9:
            continue
        flat = soup[:, :, [0, 2]] * [1, -1]
        off = ((flat[..., 0] - a[0]) * way[1] - (flat[..., 1] - a[1]) * way[0]) / long
        off[np.abs(off) < near] = 0.0
        along = ((flat - a) @ way) / long
        cross = (off.min(1) < 0) & (off.max(1) > 0) & (along.max(1) > -near) & (along.min(1) < long + near)
        if cross.any():
            soup = np.concatenate([soup[~cross], *(halved(soup[cross], sign * off[cross]) for sign in (1, -1))])
    flat = soup[:, :, [0, 2]] * [1, -1]
    face = np.abs(np.linalg.det(np.stack([flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]], 1)))
    soup = soup[(face > 1e-6) & ~inside_polygon(flat.mean(1), hole)]
    rows, tris = np.unique(soup.reshape(-1, soup.shape[-1]).round(7), axis=0, return_inverse=True)
    return wound(rows[:, :3], rows[:, 3:5], rows[:, 5:8], tris.reshape(-1, 3))


def halved(soup, off):
    out = []
    for turn in range(3):
        c, d = np.roll(soup, -turn, 1), np.roll(off, -turn, 1)
        lone = (d[:, 0] > 0) & (d[:, 1] <= 0) & (d[:, 2] <= 0)
        pair = (d[:, 0] > 0) & (d[:, 1] > 0) & (d[:, 2] <= 0)
        out.append(np.stack([c[lone, 0], between(c[lone], d[lone], 0, 1), between(c[lone], d[lone], 0, 2)], 1))
        far, side = (between(c[pair], d[pair], k, 2) for k in (0, 1))
        out += [np.stack([c[pair, 0], c[pair, 1], side], 1), np.stack([c[pair, 0], side, far], 1)]
    return np.concatenate(out)


def between(corner, off, i, k):
    share = off[:, i] / (off[:, i] - off[:, k])
    return corner[:, i] + (corner[:, k] - corner[:, i]) * share[:, None]


def flushed(part, holes, floor, origin=ORIGIN, reach=3.0, most=0.3):
    p, uv, normal, tris = part
    if not len(tris):
        return part
    plan = np.c_[p[:, 0], -p[:, 2]]
    rims = []
    for hole in holes:
        if (plan.min(0) - reach > hole.max(0)).any() or (plan.max(0) + reach < hole.min(0)).any():
            continue
        rim = ringed(hole, 0.1)
        way = np.roll(rim, -1, 0) - np.roll(rim, 1, 0)
        side = np.c_[-way[:, 1], way[:, 0]] / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        inner = np.where(inside_polygon(rim + side * 0.03, hole)[:, None], rim + side * 0.03, rim - side * 0.03)
        rims.append((rim, inner))
    if not rims:
        return part
    rim, inner = (np.concatenate(some) for some in zip(*rims, strict=True))
    close = cKDTree(plan).query(rim)[0] < 2.5
    own = Floor([Mesh("lane", p, uv, tris, "lane")], None, origin)
    outer = 2 * rim - inner
    step = floor.sample(*(inner + origin).T) - own.sample(*(outer + origin).T)
    good = close & np.isfinite(step) & (np.abs(step) < most)
    if not good.any():
        return part
    gap, i = cKDTree(rim[good]).query(plan, k=min(6, int(good.sum())))
    gap, i = gap.reshape(len(plan), -1), i.reshape(len(plan), -1)
    weight = 1 / (gap + 0.02) ** 2
    lift = (step[good][i] * weight).sum(1) / weight.sum(1)
    share = np.clip(1 - gap[:, 0] / reach, 0, 1)
    p = p + np.c_[np.zeros(len(p)), lift * share * share * (3 - 2 * share), np.zeros(len(p))]
    away, k = cKDTree(rim).query(plan)
    spot = plan + (inner - rim)[k] * 0.15
    level = floor.sample(*(spot + origin).T)
    p[:, 1] = np.where((away < 0.06) & (np.abs(level - p[:, 1]) < 0.05) & on_lines(plan, holes), level, p[:, 1])
    return p, uv, normal, tris


def on_lines(plan, holes, near=2e-3):
    a, b = (np.concatenate(some) for some in zip(*((hole, np.roll(hole, -1, 0)) for hole in holes), strict=True))
    return off_lines(plan, a, b) < near


class Below:
    def __init__(self, roads, dem, origin):
        self.floor = Floor([Mesh("lane", p, uv, t, "lane") for p, uv, _, t in roads], None, origin) if roads else None
        self.dem = dem

    def sample(self, east, north, order=1):
        level = self.dem.sample(east, north, order)
        if self.floor is None:
            return level
        top = self.floor.sample(east, north)
        return np.where(np.isfinite(top), top - LIFT - 0.03, level)


class Lifted:
    def __init__(self, dem, by):
        self.dem, self.by = dem, by

    def sample(self, east, north, order=1):
        return self.dem.sample(east, north) + self.by


def walkway_parts(shape, dem, origin=ORIGIN):
    top = lot_parts(shape, Lifted(dem, KERB), origin, step=0.75)
    ring = np.vstack([shape, shape[:1]])
    rim = dense_edge(np.c_[ring, np.zeros(len(ring))], 0.5)[:, :2]
    ground = dem.sample(*rim.T)
    way = np.gradient(rim, axis=0)
    out = np.c_[way[:, 1], -way[:, 0]] / np.hypot(*way.T)[:, None]
    if inside_polygon((rim[:1] + out[:1] * 0.05), shape)[0]:
        out = -out
    p = to_track(np.stack([np.c_[rim, ground + LIFT + KERB], np.c_[rim, ground - 0.2]], 1).reshape(-1, 3), origin)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(rim, axis=0).T))]
    uv = np.stack([np.repeat(along / 4, 2), np.tile([0.0, (KERB + 0.2) / 4], len(rim))], -1)
    n = np.repeat(np.c_[out[:, 0], np.zeros(len(out)), -out[:, 1]], 2, 0)
    tris = lattice(len(rim), 2)
    face = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    if (face * n[tris[:, 0]]).sum() < 0:
        tris = tris[:, ::-1]
    return [top, wound(p, uv, n, tris)]


def lot_parts(shape, dem, origin=ORIGIN, step=1.5, mouths=(), blend=2.5):
    rim = dense_edge(np.c_[np.vstack([shape, shape[:1]]), np.zeros(len(shape) + 1)], 1.5)[:-1, :2]
    lo, hi = shape.min(0), shape.max(0)
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)), -1).reshape(-1, 2)
    g = g[inside_polygon(g, shape)]
    seam = np.concatenate([np.concatenate([line, shape_middle(line, s, 0.35)]) for s in mouths for line in [ringed(s, 0.5)]]) if len(mouths) else np.empty((0, 2))
    seam = seam[inside_polygon(seam, shape)] if len(seam) else seam
    if len(seam):
        g = g[cKDTree(seam).query(g)[0] > step * 0.4]
        seam = seam[cKDTree(rim).query(seam)[0] > 0.2]
    gap = np.min(np.hypot(g[:, None, 0] - rim[None, :, 0], g[:, None, 1] - rim[None, :, 1]), 1)
    xy = np.concatenate([rim, seam, g[gap > step * 0.5]])
    tris = Delaunay(xy - xy.mean(0)).simplices
    tris = tris[inside_polygon(xy[tris].mean(1), shape)]
    lift = np.full(len(xy), LIFT)
    if len(mouths):
        off = cKDTree(np.concatenate([ringed(s, 0.1) for s in mouths])).query(xy)[0]
        lift = LOW + (LIFT - LOW) * np.clip(off / blend, 0, 1)
    p = to_track(np.c_[xy, dem.sample(*xy.T) + lift], origin)
    normal = Mesh("x", p, xy, tris, "x").normals()
    normal = normal * np.sign(normal[:, 1:2])
    return wound(p, (xy - origin) / 4.0, normal, tris)


REDS = {"west": (0.0, 46.0, None, "edge"), "east": (0.0, 32.0, -4.3, None)}
MIDDLES = {"west": ((0, 3.0), (11, 2.1), (22, 1.0), (33, -0.6), (40, -0.8), (55, 0.0)), "east": ((0, 1.7), (9, 1.27), (19, 1.3), (30, 0.6), (40, 0.6), (55, 0.0))}
GAP = 0.125
JOIN = 3.0
CENTRED = {"west": "yellow", "east": "yellow", "south": "yellow", "hall": "white", "north": "white"}


def paved(rows, dem, origin=ORIGIN, floor=None, shapes=(), middles=MIDDLES, reds=REDS, road=None):
    made = {}
    under = Below([road_parts(k, dem, origin)[0]["lane"][0] for _, kind, k in rows if kind == "road"], dem, origin)
    plain = {name: knots[:, :2] for name, kind, knots in rows if kind == "plain"}
    from . import pavement

    free, _ = pavement.loose(rows)
    for name, kind, knots in rows:
        if kind in YARDS and not np.isfinite(under.sample(*(knots[:, :2] + origin).T)).all():
            raise ValueError(f"{name}: the ground has no height under part of it")
    for i, (name, kind, knots) in enumerate(rows):
        if kind == "plain" or kind in YARDS:
            continue
        if kind.startswith("kerbwalk"):
            for key, parts in pavement.parts(kind, knots, floor or under, origin, tuple(free[i])).items():
                made.setdefault(key, []).extend(parts)
            continue
        if kind == "brickwalk":
            from . import footpath

            others = [line[:, :2] for other, sort, line in rows if other != name and (sort == "brickwalk" or sort.startswith("kerbwalk"))]
            for key, parts in footpath.parts(knots, floor or under, origin, plain.get(name), others).items():
                made.setdefault(key, []).extend(parts)
            continue
        if kind == "walkway":
            made.setdefault("walkway", []).extend(walkway_parts(knots[:, :2] + origin, under, origin))
            continue
        out, strip, t = road_parts(knots, dem, origin, red=reds.get(name), centred=middles.get(name))
        centre = np.interp(t, *np.transpose(middles[name])) if name in middles else np.zeros(len(t))
        strip(centre - 0.075, centre + 0.075, CENTRED[name], keep=t > (0.5 if name in middles else 3.0))
        if floor:
            for key, parts in out.items():
                if key != "lane":
                    out[key] = [(np.c_[p[:, 0], floor.sample(p[:, 0] + origin[0], origin[1] - p[:, 2]) + (0.014 if key == "road_red" else 0.022), p[:, 2]], uv, n, t) for p, uv, n, t in parts]
            out["lane"] = raised(out["lane"], knots, shapes, floor, origin)
        for key, parts in out.items():
            made.setdefault(key, []).extend(parts)
    for key in YARDS.values():
        if key in made:
            made[key] = tucked(made[key], shapes, origin)
    walks = [outline(kind, knots, origin) for _, kind, knots in rows if kind == "brickwalk" or kind.startswith("kerbwalk")]
    tops = [Mesh(key, p, uv, t, key) for key in WALKS for p, uv, _, t in made.get(key, [])]
    level = Floor(tops, floor or under, origin) if tops else floor
    for kind, part in yards(rows, under, origin, shapes, floor=level, walks=walks + (pieces(road) if road is not None else [])):
        if not np.isfinite(part[0]).all():
            raise ValueError("the ground has no height under part of a yard")
        if len(part[3]):
            made.setdefault(YARDS[kind], []).append(part)
    if "lane" in made:
        made["skirt"] = edged(made["lane"])
    return made


def raised(parts, knots, shapes, floor, origin):
    rise = joined(knots, parts[0][0], shapes, floor, origin)
    return [(p + np.c_[np.zeros(len(p)), rise(p), np.zeros(len(p))], uv, n, t) for p, uv, n, t in parts]


def joined(knots, lane, shapes, floor, origin, count=9, reach=JOIN, near=1.0):
    line, t = lined(knots)
    side, half = sideways(line), line[:, 2] / 2
    rows = lane[:, 1].reshape(len(t), count)
    f = np.linspace(-1, 1, count)
    nothing = lambda p: np.zeros(len(p))
    mouth = [s for s in shapes if cKDTree(ringed(s, 0.2)).query(line[0, :2] + origin)[0] < near]
    if not mouth:
        return nothing
    ahead = line[0, :2] - line[1, :2]
    ahead /= np.linalg.norm(ahead)
    probe = line[0, :2] + side[0] * (f[:, None] * half[0] * 0.95) + ahead * 0.15
    top = floor.sample(probe[:, 0] + origin[0], probe[:, 1] + origin[1])
    step = np.clip(np.where(np.isfinite(top), top - rows[0] - 0.004, 0.0), 0.0, 0.3)
    centres = cKDTree(line[:, :2])

    def rise(points):
        plan = np.c_[points[:, 0], -points[:, 2]]
        i = centres.query(plan)[1]
        across = np.clip(((plan - line[i, :2]) * side[i]).sum(1) / half[i], -1, 1)
        return np.interp(across, f, step) * np.clip(1 - t[i] / reach, 0, 1)

    return rise


def tucked(parts, shapes, origin, deep=0.06, inset=0.3):
    out = []
    rim = cKDTree(np.concatenate([ringed(s, 0.1) for s in shapes])) if len(shapes) else None
    for p, uv, n, t in parts:
        plan = np.c_[p[:, 0] + origin[0], origin[1] - p[:, 2]]
        inside = np.any([inside_polygon(plan, s) for s in shapes], axis=0) & (rim.query(plan)[0] > inset) if len(shapes) else np.zeros(len(p), bool)
        out.append((p - inside[:, None] * [0.0, deep, 0.0], uv, n, t))
    return out


def edged(parts, deep=0.25):
    out = []
    for p, uv, _, t in parts:
        sides = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1)
        kinds, count = np.unique(sides, axis=0, return_counts=True)
        a, b = kinds[count == 1].T
        k, n = np.arange(len(a)), len(a)
        hung = np.r_[p[a], p[b], p[b] - [0, deep, 0], p[a] - [0, deep, 0]]
        one = np.r_[np.c_[k, n + k, 2 * n + k], np.c_[k, 2 * n + k, 3 * n + k]]
        out.append((hung, np.r_[uv[a], uv[b], uv[b], uv[a]], np.tile([0.0, 1.0, 0.0], (len(hung), 1)), np.r_[one, one[:, ::-1]]))
    return out


def ringed(shape, step=0.45):
    return dense_edge(np.c_[np.vstack([shape, shape[:1]]), np.zeros(len(shape) + 1)], step)[:-1, :2]


def sunk(points, shapes, surface, spare=(), inset=0.25, deep=SUNK, under=0.012, reach=6.0):
    out = points.copy()
    free = ~np.any([inside_polygon(out[:, :2], s) for s in spare], axis=0) if len(spare) else np.ones(len(out), bool)
    if len(spare):
        free &= ~on_rim(out, spare)
    covered = np.any([inside_polygon(out[:, :2], s) for s in shapes], axis=0) if len(shapes) else np.zeros(len(out), bool)
    fill, cut = np.full(len(out), -np.inf), np.full(len(out), np.inf)
    for shape in shapes:
        lo, hi = shape.min(0) - reach, shape.max(0) + reach
        near = np.flatnonzero(((out[:, :2] > lo) & (out[:, :2] < hi)).all(1) & free)
        if not len(near):
            continue
        rim = ringed(shape, 0.2)
        gap, i = cKDTree(rim).query(out[near, :2])
        inside = inside_polygon(out[near, :2], shape)
        middle = shape_middle(rim, shape)
        level = surface.sample(middle[:, 0], middle[:, 1])[i] - under
        level = np.where(np.isfinite(level), level, out[near, 2])
        at = near[~covered[near]]
        side = ~covered[near]
        beyond = np.maximum(gap[side] - 0.3, 0)
        fill[at] = np.maximum(fill[at], np.where(gap[side] < reach, level[side] - beyond * 1.2, -np.inf))
        cut[at] = np.minimum(cut[at], np.where(gap[side] < reach, level[side] + beyond * 1.6, np.inf))
        deepest = inside & (gap > inset)
        top = surface.sample(out[near, 0], out[near, 1])
        out[near[deepest], 2] = np.where(np.isfinite(top[deepest]), top[deepest], out[near[deepest], 2]) - deep
        edge = (inside & ~deepest) | (gap < 0.05)
        out[near[edge], 2] = level[edge]
    loose = free & ~covered
    out[loose, 2] = np.maximum(np.minimum(out[loose, 2], cut[loose]), fill[loose])
    return out


def on_rim(points, shapes, near=0.02):
    return cKDTree(np.concatenate([ringed(s, near) for s in shapes])).query(points[:, :2])[0] <= near


def bedded(points, outlines, surface, shapes):
    out = points.copy()
    hem = np.flatnonzero(on_rim(points, shapes) & np.any([inside_polygon(points[:, :2], s) for s in outlines], axis=0))
    out[hem, 2] = np.minimum(out[hem, 2], sunk(points[hem], outlines, surface)[:, 2])
    return out


def lowered(points, faces, dem):
    out = points.copy()
    for face in faces:
        spot = np.flatnonzero(inside_polygon(points[:, :2], face))
        out[spot, 2] = np.fmin(out[spot, 2], dem.sample(points[spot, 0], points[spot, 1]))
    return out


def shape_middle(rim, shape, inward=0.02):
    way = np.roll(rim, -1, 0) - np.roll(rim, 1, 0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.maximum(np.hypot(*way.T), 1e-9)[:, None] * inward
    return np.where(inside_polygon(rim + side, shape)[:, None], rim + side, rim - side)
