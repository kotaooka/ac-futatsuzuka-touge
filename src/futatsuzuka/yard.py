import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import hardware, land, roadside, trees
from .mesh import dense_edge, inside_polygon, to_track

UP = hardware.UP
THICK = 0.2
LIP = 0.05
SPARE = 0.12
BRIM = 0.6
RIM = 0.06
CONCRETE = 3.6
BOARD = 0.9
SILL = 0.85
WINDOW = (1.55, 0.95)
DOOR = (0.8, 1.9)
LOW = 3.6
OVERHANG = 0.12
WALKED = land.LIFT + 0.11


def along(line, step=0.5):
    path = dense_edge(np.c_[np.asarray(line, float)[:, :2], np.zeros(len(line))], step)[:, :2]
    way = hardware.unit(np.gradient(path, axis=0))
    return path, np.c_[-way[:, 1], way[:, 0]]


def levels(line, wide, dem, origin):
    path, side = along(line)
    at = path + origin
    look = lambda k: dem.sample(*(at + side * k).T)
    floor = np.min([look(k) for k in (-0.4, -0.2, 0.0, 0.2, 0.4)], axis=0)
    rims = [np.max([look(sign * (wide / 2 + k)) for k in (0.3, 0.5, 0.7)], axis=0) for sign in (-1, 1)]
    ease = lambda v: gaussian_filter1d(v, 2.0, mode="nearest")
    return path, side, ease(floor), [ease(v) for v in rims]


def ahead(side):
    return np.c_[side[:, 1], -side[:, 0]]


def shelves(line, wide, dem, origin):
    path, side, floor, rims = levels(line, wide, dem, origin)
    out = []
    for sign, rim in zip((-1, 1), rims):
        out.append(np.c_[path + origin + side * sign * (wide / 2 + THICK / 2), floor - SPARE])
        out.append(np.c_[path + origin + side * sign * (wide / 2 + THICK + 0.03), rim])
    across = np.linspace(-1, 1, 7)[:, None]
    for end, way in ((0, -ahead(side)[0]), (-1, ahead(side)[-1])):
        foot = path[end] + origin
        level = np.interp(across[:, 0], [-1, 1], [rims[0][end], rims[1][end]])
        out.append(np.c_[foot + way * THICK * 0.1 + side[end] * across * (wide / 2 + THICK / 2), np.full(7, floor[end] - SPARE)])
        out.append(np.c_[foot + way * (THICK - 0.04) + side[end] * across * (wide / 2 + THICK + 0.03), level])
    return out


def collar(line, wide, dem, origin, off=0.08, others=(), room=0.3):
    path, side, _, rims = levels(line, wide, dem, origin)
    reach = wide / 2 + THICK + RIM + off
    out = [np.c_[path + origin + side * sign * reach, rim - 0.02] for sign, rim in zip((-1, 1), rims)]
    across = np.linspace(-1, 1, 7)[:, None]
    for end, way in ((0, -ahead(side)[0]), (-1, ahead(side)[-1])):
        level = np.interp(across[:, 0], [-1, 1], [rims[0][end], rims[1][end]]) - 0.02
        out.append(np.c_[path[end] + origin + way * (THICK + off) + side[end] * across * reach, level])
    for shape in others:
        rim = cKDTree(land.ringed(shape, 0.05))
        out = [row[~inside_polygon(row[:, :2], shape) & (rim.query(row[:, :2])[0] > room)] for row in out]
    return [row for row in out if len(row)]


def mended(dem, line, wide, origin, reach=1.4):
    path, side, _, rims = levels(line, wide, dem, origin)
    at = path + origin
    row, col = dem.index(at[:, 0], at[:, 1])
    margin = int((wide / 2 + reach) / dem.cell) + 3
    y, x = np.mgrid[max(int(row.min()) - margin, 0) : int(row.max()) + margin, max(int(col.min()) - margin, 0) : int(col.max()) + margin]
    keep = (y < dem.array.shape[0]) & (x < dem.array.shape[1])
    y, x = y[keep], x[keep]
    spots = np.c_[dem.west + (x + 0.5) * dem.cell, dem.north - (y + 0.5) * dem.cell]
    gap, i = cKDTree(at).query(spots)
    away = ((spots - at[i]) * side[i]).sum(1)
    past = np.abs(((spots - at[i]) * ahead(side)[i]).sum(1)) * ((i == 0) | (i == len(at) - 1))
    beyond = np.maximum(np.abs(away) - wide / 2 - THICK, past - THICK)
    near = (beyond > 0) & (gap < wide / 2 + reach)
    rim = np.where(away > 0, rims[1][i], rims[0][i]) - 0.02 - 0.08 * beyond
    out = dem.array.copy()
    out[y[near], x[near]] = np.maximum(out[y[near], x[near]], rim[near])
    return type(dem)(out, dem.west, dem.north, dem.cell)


def dug(points, line, wide, dem, origin, brim=True):
    path, side, floor, rims = levels(line, wide, dem, origin)
    out = points.copy()
    gap, i = cKDTree(path + origin).query(out[:, :2], distance_upper_bound=wide / 2 + 1.0)
    near = np.flatnonzero(np.isfinite(gap))
    i = i[near]
    away = ((out[near, :2] - path[i] - origin) * side[i]).sum(1)
    past = np.abs(((out[near, :2] - path[i] - origin) * ahead(side)[i]).sum(1))
    ends = (i == 0) | (i == len(path) - 1)
    inside = (np.abs(away) < wide / 2 + THICK * 0.75) & ~(ends & (past > THICK * 0.5))
    rim = np.where(away > 0, rims[1][i], rims[0][i])
    out[near, 2] = np.where(inside, np.minimum(out[near, 2], floor[i] - SPARE), np.where(brim & (np.abs(away) < wide / 2 + BRIM), np.clip(out[near, 2], rim - 0.02, rim + 0.02), out[near, 2]))
    return out


def outline(line, wide, spare=0.0):
    path, side = along(line)
    way = ahead(side)
    path = np.concatenate([path[:1] - way[:1] * (THICK + spare), path, path[-1:] + way[-1:] * (THICK + spare)])
    half = side[np.r_[0, np.arange(len(side)), -1]] * (wide / 2 + THICK + RIM + spare)
    return np.concatenate([path + half, (path - half)[::-1]])


def strip(a, b, normal):
    p = np.stack([a, b], 1).reshape(-1, 3)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))] / CONCRETE
    uv = np.stack([np.repeat(run, 2), np.c_[np.zeros(len(a)), np.linalg.norm(b - a, axis=1) / CONCRETE].ravel()], -1)
    return hardware.wound(p, uv, np.repeat(np.broadcast_to(normal, a.shape), 2, 0), hardware.lattice(len(a), 2))


def ditch(line, wide, dem, origin, measured=None):
    path, side, floor, rims = measured or levels(line, wide, dem, origin)
    level = np.tile(UP, (len(path), 1))
    spot = lambda k, z: to_track(np.c_[path + side * k, z], (0, 0))
    out = np.c_[side[:, 0], np.zeros(len(side)), -side[:, 1]]
    half, parts, lips = wide / 2, [strip(spot(-wide / 2, floor), spot(wide / 2, floor), level)], []
    for sign, rim in zip((-1, 1), rims):
        inner, outer = sign * half, sign * (half + THICK + RIM)
        top = rim + LIP
        parts += [strip(spot(inner, top), spot(inner, floor), -out * sign), strip(spot(inner, top), spot(outer, top), level), strip(spot(outer, top), spot(outer, rim - 0.4), out * sign)]
        lips.append(spot(sign * (half + THICK / 2), rim))
    for end, turn in ((0, -1), (-1, 1)):
        way = ahead(side)[end] * turn
        out_of = np.array([way[0], 0.0, -way[1]])
        high = max(rims[0][end], rims[1][end]) + LIP
        foot = spot(0, floor)[end] * [1, 0, 1] + out_of * THICK / 2 + UP * (high + floor[end] - 0.3) / 2
        parts.append(hardware.block(foot, (out[end], UP, out_of), (wide + 2 * (THICK + RIM), high - floor[end] + 0.3, THICK)))
    lips += [np.array([lips[0][end], lips[1][end]]) for end in (0, -1)]
    return {"wall_post": parts}, lips


def mound(line, wide, high, dem, origin, seed=0):
    path, side = along(line, 0.3)
    rng = np.random.default_rng(seed + int(abs(path[0, 0] * 31 + path[0, 1] * 17)))
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    t = np.abs(2 * run / run[-1] - 1)
    taper = np.sqrt(np.maximum(1 - t ** max(2.0, 2.5 * run[-1] / wide), 0.01))
    angle = np.pi * (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 15)))
    rough = gaussian_filter1d(gaussian_filter1d(rng.normal(size=(len(path), len(angle))), 1.0, axis=0), 0.8, axis=1) * 0.12
    reach = np.cos(angle)[None] * wide / 2 * taper[:, None] * (1 + rough)
    tall = np.sin(angle)[None] ** 0.55 * high * taper[:, None] * (1 + rough)
    at = path[:, None] + side[:, None] * reach[..., None]
    z = dem.sample(at[..., 0] + origin[0], at[..., 1] + origin[1]) + tall - 0.12 * (np.sin(angle) < 0.01)
    p = np.stack([at[..., 0], z, -at[..., 1]], -1)
    normal = hardware.unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    normal *= np.sign(normal[:, 5:10, 1].mean())
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[len(p) // 2], axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(run[:, None], arc[None]), -1)
    body = hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2]))
    return {"azalea": [body], "spray_azalea": [roadside.leaves(p, normal, rng)]}, to_track(np.c_[path, dem.sample(*(path + origin).T)], (0, 0))


def bushes(line, wide, high, dem, origin, seed=0):
    path, side = along(line, 0.1)
    rng = np.random.default_rng(seed + int(abs(path[0, 0] * 31 + path[0, 1] * 17)))
    made = {"bush_core": [], "spray_fresh": [], "shrub": []}
    at, long = 0.3, 0.1 * (len(path) - 1)
    turn, lean = np.linspace(0, 2 * np.pi, 13), np.linspace(-0.25, np.pi / 2, 8)
    while at < long - 0.2:
        size = rng.uniform(0.3, 0.46) * wide / 0.9
        tall = high * rng.uniform(0.72, 1.12) * (0.62 if rng.random() < 0.18 else 1.0)
        i = min(int(at / 0.1), len(path) - 1)
        middle = path[i] + side[i] * rng.normal(0, 0.05)
        lumps = 1 + 0.16 * gaussian_filter1d(gaussian_filter1d(rng.normal(size=(len(lean), len(turn))), 0.7, axis=0), 0.8, axis=1, mode="wrap") * 2
        lumps[:, -1] = lumps[:, 0]
        reach = size * np.cos(lean)[:, None] * lumps * (0.8 + 0.2 * np.sin(np.clip(lean, 0, 1.2)))[:, None]
        level = float(dem.sample(*(middle[None] + origin).T)[0])
        p = np.stack([middle[0] + reach * np.cos(turn), level + 0.06 + tall * 0.93 * (0.18 + 0.82 * np.sin(lean))[:, None] * lumps, -middle[1] + reach * np.sin(turn)], -1)
        normal = hardware.unit(p - (np.array([middle[0], level + tall * 0.35, -middle[1]])))
        uv = np.stack(np.broadcast_arrays(turn[None] * size, np.linspace(0, tall, len(lean))[:, None]), -1)
        core = p * 0.82 + np.array([middle[0], level + tall * 0.3, -middle[1]]) * 0.18
        made["bush_core"].append(hardware.wound(core.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2])))
        made["spray_fresh"].append(roadside.leaves(p.transpose(1, 0, 2), normal.transpose(1, 0, 2), rng))
        crown = p[4:7, :-1].reshape(-1, 3)
        k = rng.choice(len(crown), 4, replace=False)
        made["shrub"].append(trees.shoots(crown[k] - UP * 0.05, hardware.unit(normal[4:7, :-1].reshape(-1, 3)[k] * [1, 0, 1]), rng, 0.2, 0.36))
        at += size * rng.uniform(1.35, 1.8) + (rng.uniform(0.25, 0.5) if rng.random() < 0.14 else 0.0)
    coarse, across = along(line, 0.5)
    half = wide / 2 + 0.08
    offsets = np.array([-half, -half * 0.5, 0.0, half * 0.5, half])
    spots = coarse[:, None] + across[:, None] * offsets[:, None]
    ground = dem.sample(spots[..., 0] + origin[0], spots[..., 1] + origin[1]) + np.array([0.04, 0.07, 0.085, 0.07, 0.04])
    p = np.stack([spots[..., 0], ground, -spots[..., 1]], -1)
    made["planting"] = [hardware.wound(p.reshape(-1, 3), spots.reshape(-1, 2) / 1.5, np.tile(UP, (p.size // 3, 1)), hardware.lattice(*p.shape[:2]))]
    made["kerb_walk"] = [part for sign in (-1, 1) for part in curbing(coarse + across * sign * (half + 0.05), dem, origin)]
    return made, to_track(np.c_[path[::3], dem.sample(*(path[::3] + origin).T)], (0, 0))


def ivy(line, wide, high, dem, origin, seed=0):
    path, side = along(line, 0.1)
    rng = np.random.default_rng(seed + int(abs(path[0, 0] * 31 + path[0, 1] * 17)))
    made = {"spray_dark": [], "spray_fresh": []}
    long = 0.1 * (len(path) - 1)
    turn, lean = np.linspace(0, 2 * np.pi, 13), np.linspace(-0.4, np.pi / 2, 8)
    cover = gaussian_filter1d(rng.normal(size=len(path)), 9, mode="nearest")
    cover = (cover - cover.min()) / max(np.ptp(cover), 1e-9)
    at = 0.25
    while at < long - 0.2:
        i = min(int(at / 0.1), len(path) - 1)
        tall = high * (0.25 + 0.85 * cover[i]) * rng.uniform(0.8, 1.1)
        size = rng.uniform(0.28, 0.45)
        way = np.array([side[i][1], -side[i][0]])
        lumps = 1 + 0.35 * gaussian_filter1d(rng.normal(size=(len(lean), len(turn))), 0.8, axis=1, mode="wrap")
        lumps[:, -1] = lumps[:, 0]
        ring = np.cos(lean)[:, None] * lumps
        spread = ring * np.cos(turn) * size
        thick = ring * np.sin(turn) * wide * 0.22
        plan = path[i] + spread[..., None] * way + thick[..., None] * side[i]
        level = float(dem.sample(*(path[i][None] + origin).T)[0])
        p = np.stack([plan[..., 0], level + 0.1 + np.clip(tall * (0.3 + 0.7 * np.sin(lean))[:, None] * np.clip(lumps, 0.7, 1.15), 0, high * 1.1), -plan[..., 1]], -1)
        normal = hardware.unit(p - np.array([path[i][0], level + tall * 0.4, -path[i][1]]))
        made["spray_dark" if rng.random() < 0.7 else "spray_fresh"].append(roadside.leaves(p.transpose(1, 0, 2), normal.transpose(1, 0, 2), rng))
        at += size * rng.uniform(0.7, 1.2)
    coarse, across = along(line, 0.5)
    spots = coarse[:, None] + across[:, None] * (np.linspace(-0.5, 0.5, 5) * wide)[:, None]
    ground = dem.sample(spots[..., 0] + origin[0], spots[..., 1] + origin[1]) + np.array([0.05, 0.07, 0.08, 0.07, 0.05]) + high * 0.1
    p = np.stack([spots[..., 0], ground, -spots[..., 1]], -1)
    made["planting"] = [hardware.wound(p.reshape(-1, 3), spots.reshape(-1, 2) / 1.5, np.tile(UP, (p.size // 3, 1)), hardware.lattice(*p.shape[:2]))]
    return {name: parts for name, parts in made.items() if parts}, to_track(np.c_[path[::3], dem.sample(*(path[::3] + origin).T)], (0, 0))


def curbing(path, dem, origin, wide=0.1, high=0.1):
    way = ahead_of(path)
    side = np.c_[-way[:, 1], way[:, 0]]
    level = dem.sample(*(path + origin).T)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] / 2.4
    lines = [np.c_[(path + side * k * wide / 2)[:, 0], level + z, -(path + side * k * wide / 2)[:, 1]] for k, z in ((-1, -0.25), (-1, high), (1, high), (1, -0.25))]
    out = np.c_[side[:, 0], np.zeros(len(side)), -side[:, 1]]
    parts = []
    for (a, b), n, u in zip(((0, 1), (1, 2), (2, 3)), (-out, np.tile(UP, (len(path), 1)), out), ((1.0, 0.8), (0.68, 0.78), (0.8, 1.0))):
        p = np.stack([lines[a], lines[b]], 1).reshape(-1, 3)
        uv = np.stack([np.tile(u, len(path)), np.repeat(run, 2)], -1)
        parts.append(hardware.wound(p, uv, np.repeat(n, 2, 0), hardware.lattice(len(path), 2)))
    return parts


def ahead_of(path):
    return hardware.unit(np.gradient(path, axis=0))


def weeds(line, count, high, dem, origin, seed=0):
    line = np.asarray(line, float)[:, :2]
    rng = np.random.default_rng(seed + int(abs(line[0, 0] * 53 + line[0, 1] * 29)))
    path = along(line, 0.1)[0] if len(line) > 1 else line
    root = path[rng.integers(0, len(path), max(round(count * max(0.1 * (len(path) - 1), 1.0)), 1))] + rng.normal(0, 0.05 if len(line) > 1 else 0.13, (max(round(count * max(0.1 * (len(path) - 1), 1.0)), 1), 2))
    z = dem.sample(*(root + origin).T) + WALKED
    root = np.c_[root[:, 0], z, -root[:, 1]]
    tall = high * rng.uniform(0.5, 1.15, len(root))
    out = []
    for turn in (0.0, np.pi / 2):
        a = rng.uniform(0, np.pi, len(root)) + turn
        wide = np.c_[np.cos(a), np.zeros(len(a)), np.sin(a)] * (tall * rng.uniform(0.6, 1.0, len(a)))[:, None]
        low, top = root - UP * 0.02, root + UP * tall[:, None]
        q = np.stack([low - wide, low + wide, top + wide, top - wide], 1)
        uv = np.stack([(rng.integers(0, 4, len(a))[:, None] + np.array([[0, 1, 1, 0]])) / 4, np.tile([1.0, 1.0, 0.02, 0.02], (len(a), 1))], -1)
        out.append(roadside.cards(q, uv, np.tile(UP, (len(q), 4, 1))))
    return {"tuft": out}


def laid(made, level, dem, origin):
    out = {}
    for name, parts in made.items():
        out[name] = []
        for p, *rest in parts:
            under = dem.sample(p[:, 0] + origin[0], origin[1] - p[:, 2])
            out[name].append((np.c_[p[:, 0], p[:, 1] + np.where(np.isfinite(under), under - level, 0), p[:, 2]], *rest))
    return out


def cover(foot, face, style, radius=0.33):
    centre = foot + UP * (WALKED + 0.006)
    side, a = np.cross(UP, face), np.linspace(0, 2 * np.pi, 28, endpoint=False)
    spoke = np.cos(a)[:, None] * side + np.sin(a)[:, None] * face
    k = np.arange(28)
    made = {}
    if style == "patch":
        p = np.vstack([centre, centre + spoke * radius * 1.25])
        return {"kerb_plain": [hardware.wound(p, np.vstack([[0.5, 0.5], np.c_[np.cos(a), np.sin(a)] * 0.2 + 0.5]), np.tile(UP, (len(p), 1)), np.c_[np.zeros(28, int), 1 + k, 1 + (k + 1) % 28])]}
    if style == "framed":
        q = centre + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([side, face]) * radius * 1.35
        made["kerb_plain"] = [hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]]) * 0.45, np.tile(UP, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]))]
    p = np.vstack([centre, centre + spoke * radius]) + UP * 0.012
    made["manhole"] = [hardware.wound(p, np.vstack([[0.5, 0.5], np.c_[np.cos(a), np.sin(a)] * 0.5 + 0.5]), np.tile(UP, (len(p), 1)), np.c_[np.zeros(28, int), 1 + k, 1 + (k + 1) % 28])]
    return made


def picture(centre, way, face, size):
    q = centre + np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) @ np.array([way * size[0], UP * size[1]])
    return hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(face, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]))


def hut(ring, base, front, banded=False):
    top = ring[:, 1].max()
    storeys = 2 if top - base > LOW else 1
    rise = (top - base) / storeys
    out = {"prefab": [], "prefab_window": [], "prefab_door": [], "steel": [], "wall_concrete": [], "roof_flat": []}
    edges = [(a * [1, 0, 1], b * [1, 0, 1]) for a, b in zip(ring, np.roll(ring, -1, 0))]
    faces = [hardware.unit(np.cross(b - a, UP)) for a, b in edges]
    door = int(np.argmax([n @ front + 0.01 * np.linalg.norm(b - a) for n, (a, b) in zip(faces, edges)]))
    for k, ((a, b), n) in enumerate(zip(edges, faces)):
        long, way = np.linalg.norm(b - a), hardware.unit(b - a)
        boards = max(round(long / BOARD), 1)
        q = np.array([a + UP * base, b + UP * base, b + UP * top, a + UP * top])
        uv = np.array([[0, storeys], [boards, storeys], [boards, 0], [0, 0]], float)
        out["prefab"].append(hardware.wound(q, uv, np.tile(n, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
        out["wall_concrete"].append(hardware.block((a + b) / 2 + UP * (base - 0.86) - n * 0.08, (way, UP, n), (long - 0.1, 2.0, 0.2)))
        places = [long / 2] if long < 3.4 else [WINDOW[0] / 2 + 0.25, long - WINDOW[0] / 2 - 0.25]
        for level in range(storeys):
            foot = base + rise * level
            for at in places:
                centre = a + way * at + UP * (foot + SILL + WINDOW[1] / 2) + n * 0.03
                out["prefab_window"].append(picture(centre, way, n, (min(WINDOW[0], long - 0.5), WINDOW[1])))
                out["steel"].append(hardware.block(centre - UP * (WINDOW[1] / 2 + 0.02), (way, UP, n), (min(WINDOW[0], long - 0.5) + 0.06, 0.04, 0.1)))
            for high in (foot + 0.18, foot + rise - 0.05):
                out["steel"].append(hardware.block((a + b) / 2 + UP * high, (way, UP, n), (long, 0.1, 0.05)))
        if k == door and long > 4.2:
            out["prefab_door"].append(picture((a + b) / 2 + UP * (base + 0.08 + DOOR[1] / 2) + n * 0.03, way, n, DOOR))
        if banded:
            out.setdefault("paint_blue", []).append(hardware.block((a + b) / 2 + UP * (base + rise + 0.12), (way, UP, n), (long + 0.04, 0.3, 0.07)))
        out["steel"].append(hardware.block(a + UP * (base + top - 0.9) / 2, (way, UP, n), (0.09, top - base + 0.9, 0.09)))
    middle = ring.mean(0) * [1, 0, 1]
    eaves = ring * [1, 0, 1] + hardware.unit(ring * [1, 0, 1] - middle) * OVERHANG * 1.41
    for a, b in zip(eaves, np.roll(eaves, -1, 0)):
        way = hardware.unit(b - a)
        out["steel"].append(hardware.block((a + b) / 2 + UP * (top + 0.04), (way, UP, np.cross(way, UP)), (np.linalg.norm(b - a) + 0.04, 0.14, 0.04)))
    for height, up in ((top + 0.09, 1.0), (top - 0.02, -1.0)):
        q = eaves + UP * height
        out["roof_flat"].append(hardware.wound(q, q[:, [0, 2]] / 3.0, np.tile(UP * up, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return {name: parts for name, parts in out.items() if parts}
