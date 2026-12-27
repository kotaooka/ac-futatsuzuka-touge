import csv

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from . import canopy, fetch, land, trees
from .grid import ORIGIN
from .hardware import unit
from .mesh import dense_edge, inside_polygon, to_track
from .paint import weeds
from .parts import merge

NEAR = 34.0
RICH = 15.0
SWITCH = 105.0
BACKED = ("conifer",)
TILE = 40.0
FAR_TILE = 160.0
CLEAR = 1.2
HEADROOM = 4.6
SPLIT = 0.018
GAP = {"conifer": 3.4, "leafy": 5.2}
WIDE = {"conifer": 0.33, "leafy": 0.66}
WOODED = (0.64, -2.99, -0.73, 2.0, 2.86)
STILL = 40.0
SHRUB = 1.7
SPRAWL = 0.6
CROWD = 6
LEAFY = 0.008
STEEP = 1.2
CLIMB = 0.9
TRUNK = 48
TWIG = 15
TILT = 0.45
SHOOTS = 0.35
UNDER = 11.0


def spread(points, gap, taken=None):
    tree = cKDTree(points)
    keep = np.ones(len(points), bool)
    if taken is not None and len(taken):
        keep &= cKDTree(taken).query(points)[0] > gap
    for i in range(len(points)):
        if keep[i]:
            near = np.array(tree.query_ball_point(points[i], gap))
            keep[near[near > i]] = False
    return points[keep]


def jittered(west, south, east, north, step, rng):
    g = np.stack(np.meshgrid(np.arange(west, east, step), np.arange(south, north, step)), -1).reshape(-1, 2)
    return g + rng.uniform(0, step, g.shape)


def filled(tall, found, rng, least=6.0, step=2.0, gap=4.2):
    crown = canopy.solid(tall.array)
    rows, cols = crown.shape
    spots = jittered(tall.west, tall.north - rows * tall.cell, tall.west + cols * tall.cell, tall.north, step, rng)
    row, col = ((tall.north - spots[:, 1]) / tall.cell).astype(int), ((spots[:, 0] - tall.west) / tall.cell).astype(int)
    high = crown[np.clip(row, 0, rows - 1), np.clip(col, 0, cols - 1)]
    mine = high > least
    order = rng.permutation(np.flatnonzero(mine))
    kept = spread(spots[order], gap, found[:, :2])
    index = {tuple(p): h for p, h in zip(spots[order], high[order])}
    return np.c_[kept, [index[tuple(p)] for p in kept]] if len(kept) else np.zeros((0, 3))


def kinds(photo, spots, rng):
    green, _ = canopy.greenness(photo, spots, reach=3.0)
    near = cKDTree(spots[:, :2]).query(spots[:, :2], k=min(6, len(spots)))[1].reshape(len(spots), -1)
    crowd = cKDTree(spots[:, :2]).query_ball_point(spots[:, :2], 9.0, return_length=True, workers=-1)
    stand = (crowd >= CROWD) & (spots[:, 2] > 8.0)
    return np.where(stand & (green[near].mean(1) + rng.normal(0, 0.002, len(spots)) > SPLIT), "conifer", "leafy")


def wooded(photo, spots, reach=6.0, step=0.75):
    d = np.arange(-reach, reach + step / 2, step)
    x, y = (v.ravel() for v in np.meshgrid(d, d))
    seen = photo.sample(spots[:, :1] + x, spots[:, 1:2] + y).astype(float)
    whole = seen.sum(-1)
    mean, rough = np.maximum(whole.mean(1), 1.0), whole.std(1)
    green = (seen[..., 1] - seen[..., 0]).sum(1) / np.maximum(seen.sum((1, 2)), 1.0)
    return np.c_[np.ones(len(spots)), mean / 300, rough / mean, green * 20, rough / 100] @ np.array(WOODED) > 0


def beyond(photo, tall, origin, rng, gap=6.0, area=land.HOME):
    west, south, east, north = area
    spots = jittered(origin[0] + west + 5, origin[1] + south + 5, origin[0] + east - 5, origin[1] + north - 5, gap, rng)
    spots = spots[~np.isfinite(tall.sample(spots[:, 0], spots[:, 1], order=0))]
    spots = spots[wooded(photo, spots)]
    return np.c_[spots, np.clip(rng.normal(17, 3, len(spots)), 9, 24)]


def rims(road, shapes):
    lines = [road.left, road.right]
    lines += [dense_edge(np.c_[np.vstack([s, s[:1]]), np.zeros(len(s) + 1)], 0.5)[:, :2] for s in shapes]
    return lines


def covered(road, shapes, grow=0.3, cell=0.25, around=20.0):
    rings = [np.r_[road.left, road.right[::-1]], *shapes]
    lo, hi = np.min([r.min(0) for r in rings], 0) - around, np.max([r.max(0) for r in rings], 0) + around
    cols, rows = np.ceil((hi - lo) / cell).astype(int)
    image = Image.new("1", (int(cols), int(rows)))
    for ring in rings:
        ImageDraw.Draw(image).polygon([tuple(p) for p in np.c_[ring[:, 0] - lo[0], hi[1] - ring[:, 1]] / cell], fill=1)
    mask, wide = np.asarray(image), round(grow / cell)
    mask = binary_dilation(mask, iterations=wide) if wide else mask

    def over(spots):
        col, row = np.floor(np.c_[spots[:, 0] - lo[0], hi[1] - spots[:, 1]] / cell).astype(int).T
        inside = (row >= 0) & (col >= 0) & (row < rows) & (col < cols)
        return inside & mask[np.clip(row, 0, rows - 1), np.clip(col, 0, cols - 1)]

    return over


def on_paving(road, shapes, spots, grow=0.0):
    edge = np.r_[road.left, road.right[::-1]]
    inside = np.any([inside_polygon(spots, s) for s in (edge, *shapes)], axis=0)
    if grow:
        inside |= cKDTree(np.concatenate(rims(road, shapes))).query(spots)[0] < grow
    return inside


def beside(road, shapes, spots, least, most):
    gap = cKDTree(np.concatenate(rims(road, shapes))).query(spots, distance_upper_bound=most + 1, workers=-1)[0]
    spots = spots[(gap < most) & (gap > least)]
    return spots[~on_paving(road, shapes, spots)]


def moved_off(road, shapes, spots, clear=CLEAR, rounds=4):
    rim = np.concatenate(rims(road, shapes))
    tree, out = cKDTree(rim), spots.copy()
    for _ in range(rounds):
        gap, i = tree.query(out[:, :2], workers=-1)
        inside = on_paving(road, shapes, out[:, :2])
        bad = np.flatnonzero(inside | (gap < clear))
        if not len(bad):
            break
        way = np.where(inside[bad, None], rim[i[bad]] - out[bad, :2], out[bad, :2] - rim[i[bad]])
        size = np.linalg.norm(way, axis=1, keepdims=True)
        way = np.where(size > 1e-6, way / np.maximum(size, 1e-6), [1.0, 0.0])
        out[bad, :2] = rim[i[bad]] + way * (clear + 0.15)
    gap = tree.query(out[:, :2])[0]
    good = ~on_paving(road, shapes, out[:, :2]) & (gap > clear * 0.9) & (np.hypot(*(out[:, :2] - spots[:, :2]).T) < 5.0)
    return out[good]


def above(road, held, spots, rng):
    out, trees_of = spots.copy(), {"left": cKDTree(road.left), "right": cKDTree(road.right)}
    for side, start, end, reach in held:
        side = "left" if side == "left" else "right"
        edge = getattr(road, side)
        gap, i = trees_of[side].query(out[:, :2], distance_upper_bound=reach + 1, workers=-1)
        other = trees_of["right" if side == "left" else "left"].query(out[:, :2], distance_upper_bound=reach + 1, workers=-1)[0]
        i = np.minimum(i, len(edge) - 1)
        k = np.flatnonzero((gap < reach) & (gap < other) & (road.s[i] >= start - 0.5) & (road.s[i] <= end + 0.5))
        way = (out[k, :2] - edge[i[k]]) / np.maximum(gap[k], 1e-6)[:, None]
        out[k, :2] = edge[i[k]] + way * (reach + rng.uniform(0, 1.5, len(k)))[:, None]
    return out


def roomy(spots, buildings, least=0.8):
    room = np.clip(0.2 * spots[:, 2], least, 4.5)
    keep = np.ones(len(spots), bool)
    for ring in buildings:
        rim = dense_edge(np.c_[np.vstack([ring, ring[:1]]), np.zeros(len(ring) + 1)], 0.4)[:, :2]
        k = np.flatnonzero(((spots[:, :2] > ring.min(0) - 5) & (spots[:, :2] < ring.max(0) + 5)).all(1))
        if len(k):
            keep[k] &= (cKDTree(rim).query(spots[k, :2])[0] > room[k]) & ~inside_polygon(spots[k, :2], ring)
    return spots[keep]


def off(spots, blocks, grow=0.8):
    keep = np.ones(len(spots), bool)
    for ring in blocks:
        rim = dense_edge(np.c_[np.vstack([ring, ring[:1]]), np.zeros(len(ring) + 1)], 0.4)[:, :2]
        near = ((spots[:, :2] > ring.min(0) - grow) & (spots[:, :2] < ring.max(0) + grow)).all(1)
        k = np.flatnonzero(near)
        if len(k):
            keep[k] &= ~inside_polygon(spots[k, :2], ring) & (cKDTree(rim).query(spots[k, :2])[0] > grow)
    return spots[keep]


def headroom(high, most, share):
    return min(most, share * high)


def trimmed(leaf, over, level, per=6, clear=HEADROOM):
    p, uv, normal, tris = leaf
    count = len(p) // per
    low = (p[:, 1] < level + clear) & over(p)
    good = ~low.reshape(count, per).any(1)
    if good.all():
        return leaf
    keep = np.repeat(good, per)
    index = np.cumsum(keep) - 1
    return p[keep], uv[keep], normal[keep], index[tris[keep[tris].all(1)]]


def grown(spot, kind, seed, foot, gap, tone=None):
    rng = np.random.default_rng(seed)
    high = spot[2]
    if kind == "conifer":
        parts = trees.conifer(high, rng, crown=rng.uniform(0.28, 0.45) if gap > 9 else rng.uniform(0.14, 0.32), count=84 if gap < RICH else 50)
    else:
        parts = trees.leafy(high, rng, count=170 if gap < RICH else 100, tone=tone)
    turn = rng.uniform(0, 2 * np.pi)
    return {name: trees.put(part, foot, turn) for name, part in parts.items()}


def cells(at, size):
    key = np.floor(at / size).astype(int)
    return np.unique(key, axis=0, return_inverse=True)[1].ravel()


def load(path, origin=ORIGIN):
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    spots = np.array([[float(r["east"]) + origin[0], float(r["north"]) + origin[1], float(r["high"])] for r in rows])
    return spots, np.array([r["kind"] for r in rows]), np.array([r["near"] == "1" for r in rows])


def reached(more, ground, far, bare, origin=ORIGIN):
    spots, kind, near = more
    at = spots[:, 0], spots[:, 1]
    level, real = far.sample(*at), bare(*at)
    keep = np.isfinite(ground.sample(*at)) | (np.isfinite(level) & (level < real + 1.0))
    return spots[keep], kind[keep], near[keep], far


def joined(spots, kind, more, room=3.0, poles=(), origin=ORIGIN):
    if more is None:
        return spots, kind, np.zeros(len(spots), bool)
    keep = cKDTree(spots[:, :2]).query(more[0][:, :2])[0] > room
    if len(poles):
        keep &= cKDTree(np.asarray(poles, float) * [1, -1] + origin).query(more[0][:, :2])[0] > np.clip(0.06 * more[0][:, 2], 0.9, 1.4)
    return np.concatenate([spots, more[0][keep]]), np.concatenate([kind, more[1][keep]]), np.r_[np.zeros(len(spots), bool), more[2][keep]]


def crowned(photo, spots, reach=2.6, step=0.5):
    d = np.arange(-reach, reach + step / 2, step)
    x, y = (v.ravel() for v in np.meshgrid(d, d))
    near = np.hypot(x, y) <= reach
    seen = photo.sample((spots[:, :1] + x[near]).ravel(), (spots[:, 1:2] + y[near]).ravel()).astype(float).reshape(len(spots), -1, 3)
    red, green, blue = np.moveaxis(seen, -1, 0)
    whole = np.maximum(seen.sum(-1), 1.0)
    leaf = (((green - np.maximum(red, blue)) / whole > 0.004) | (whole < 230)).mean(1)
    bright, brown = whole.mean(1), ((red - blue) / whole).mean(1)
    return (leaf >= 0.4) | (bright < 300) | ((bright < 350) & (brown > 0.03))


def standing(road, shapes, blocks, cache, photo, ground, origin=ORIGIN, seed=11, held=(), buildings=(), sheets=fetch.ON_ROAD, area=land.HOME, seen=False):
    rng = np.random.default_rng(seed)
    top = canopy.surface(cache, sheets)
    tall = canopy.heights(top, ground)
    found = canopy.crowns(tall)
    found = found[found[:, 2] >= 3.0]
    everything = np.concatenate([found, filled(tall, found, rng), beyond(photo, top, origin, rng, area=area)])
    everything = off(above(road, held, moved_off(road, shapes, everything), rng), blocks)
    everything = roomy(everything, buildings)
    everything = everything[np.isfinite(ground.sample(everything[:, 0], everything[:, 1]))]
    kind = kinds(photo, everything, rng)
    if seen:
        real = crowned(photo, everything)
        everything, kind = everything[real], kind[real]
    order = np.lexsort((everything[:, 1], everything[:, 0]))
    return everything[order], kind[order], tall


def shrubs(road, shapes, blocks, tall, ground, photo, reach=30.0, seed=12):
    rng = np.random.default_rng(seed)
    lo, hi = road.centre.min(0) - reach, road.centre.max(0) + reach
    spots = jittered(*lo, *hi, SHRUB, rng)
    spots = spots[cKDTree(road.centre).query(spots, distance_upper_bound=reach + 1, workers=-1)[0] < reach]
    high = np.nan_to_num(tall.sample(spots[:, 0], spots[:, 1], order=0))
    low = (high > 0.5) & (high < 3.2) & np.isfinite(ground.sample(spots[:, 0], spots[:, 1]))
    spots = np.c_[spots[low], np.clip(high[low], 0.6, 2.6)]
    level = [ground.sample(spots[:, 0] + dx, spots[:, 1] + dy) for dx, dy in ((0.8, 0), (-0.8, 0), (0, 0.8), (0, -0.8))]
    slope = np.hypot(level[0] - level[1], level[2] - level[3]) / 1.6
    green, _ = canopy.greenness(photo, spots, reach=0.8, step=0.4)
    spots = spots[(slope < STEEP) & (green > LEAFY)]
    spots = spots[~on_paving(road, shapes, spots[:, :2], 0.75)]
    room = cKDTree(np.concatenate(rims(road, shapes))).query(spots[:, :2])[0]
    return off(spots[room > SPRAWL * spots[:, 2]], blocks)


def vines(road, shapes, blocks, held, ground, reach=16.0, step=0.55, size=1.15, origin=ORIGIN, seed=14):
    rng = np.random.default_rng(seed)
    lo, hi = road.centre.min(0) - reach, road.centre.max(0) + reach
    spots = jittered(*lo, *hi, step, rng)
    spots = beside(road, shapes, spots, 0.4, 12)
    east, west, north, south = (ground.sample(spots[:, 0] + dx, spots[:, 1] + dy) for dx, dy in ((0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4)))
    rise = np.c_[east - west, north - south] / 0.8
    slope = np.hypot(*rise.T)
    steep = (slope > CLIMB) & (slope < 8)
    flat = np.c_[spots, np.zeros(len(spots))]
    steep &= (above(road, held, flat, rng) == flat).all(1)
    spots, rise = spots[steep], rise[steep]
    face = np.hypot(1.0, np.hypot(*rise.T))
    many = np.floor(np.minimum(face, 3.5) * 1.6 + rng.random(len(spots))).astype(int)
    spots, rise = np.repeat(spots, many, 0), np.repeat(rise, many, 0)
    spots = spots + rng.uniform(-step / 2, step / 2, spots.shape)
    kept = off(np.c_[spots, np.arange(len(spots))], blocks)[:, 2].astype(int)
    spots, rise = spots[kept], rise[kept]
    if not len(spots):
        return []
    gap = cKDTree(np.concatenate(rims(road, shapes))).query(spots)[0]
    paved = on_paving(road, shapes, spots)
    spots, rise, gap = spots[~paved & (gap > 0.3)], rise[~paved & (gap > 0.3)], gap[~paved & (gap > 0.3)]
    out = unit(np.c_[-rise[:, 0], np.ones(len(rise)), rise[:, 1]])
    foot = to_track(np.c_[spots, ground.sample(spots[:, 0], spots[:, 1])], origin) + out * rng.uniform(0.08, 0.22, len(spots))[:, None]
    leaf = unit(out + rng.uniform(-TILT, TILT, out.shape))
    along = unit(np.cross(leaf, [0.0, 1.0, 0.0]))
    down = np.cross(along, leaf)
    turn = rng.uniform(0, 2 * np.pi, len(spots))[:, None]
    a, b = along * np.cos(turn) + down * np.sin(turn), down * np.cos(turn) - along * np.sin(turn)
    half = np.minimum(size * rng.uniform(0.7, 1.25, len(spots)) / 2, 0.72 * gap)[:, None]
    p = np.stack([foot - a * half - b * half, foot + a * half - b * half, foot + a * half + b * half, foot - a * half + b * half], 1)
    u0, v0, u1, v1 = trees.LEAF_CELLS[rng.integers(0, len(trees.LEAF_CELLS), len(spots))].T
    uv = np.stack([np.c_[u0, v1], np.c_[u1, v1], np.c_[u1, v0], np.c_[u0, v0]], 1)
    normal = np.repeat(unit(out + [0, 0.7, 0]), 4, 0)
    quad = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])
    return [(p[k], uv[k], normal[4 * k : 4 * k + 4], quad) for k in np.lexsort((foot[:, 2], foot[:, 0]))]


def sprouting(creeping, ground, origin, seed=19):
    rng = np.random.default_rng(seed)
    foot = np.array([part[0].mean(0) for part in creeping])
    foot = foot[rng.random(len(foot)) < SHOOTS]
    east, north = foot[:, 0] + origin[0], origin[1] - foot[:, 2]
    foot[:, 1] = ground.sample(east, north) - 0.04
    rise = np.c_[ground.sample(east + 0.4, north) - ground.sample(east - 0.4, north), ground.sample(east, north + 0.4) - ground.sample(east, north - 0.4)]
    p, uv, normal, tris = trees.shoots(foot, unit(np.c_[-rise[:, 0], np.zeros(len(rise)), rise[:, 1]]), rng)
    return [(p[6 * k : 6 * k + 6], uv[6 * k : 6 * k + 6], normal[6 * k : 6 * k + 6], tris[:8]) for k in range(len(foot)) if np.isfinite(p[6 * k : 6 * k + 6]).all()]


def seated(part, at, ground, origin):
    p, uv, normal, tris = part
    p = p + at
    root = p.reshape(-1, 6, 3)[:, :2]
    lift = np.nan_to_num(ground.sample(root[..., 0] + origin[0], origin[1] - root[..., 2]) - at[1])
    return p + np.tile(lift, (1, 3)).reshape(-1, 1) * [0, 1, 0], uv, normal, tris


def undergrowth(road, shapes, blocks, held, tall, ground, origin=ORIGIN, step=0.95, seed=15):
    rng = np.random.default_rng(seed)
    lo, hi = road.centre.min(0) - UNDER - 8, road.centre.max(0) + UNDER + 8
    spots = jittered(*lo, *hi, step, rng)
    spots = beside(road, shapes, spots, 1.5, UNDER)
    shade = np.max([np.nan_to_num(tall.sample(spots[:, 0] + dx, spots[:, 1] + dy, order=0)) for dx, dy in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2))], axis=0)
    level = [ground.sample(spots[:, 0] + dx, spots[:, 1] + dy) for dx, dy in ((0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4))]
    slope = np.hypot(level[0] - level[1], level[2] - level[3]) / 0.8
    spots = spots[(shade > 5) & (slope < STEEP * 1.6) & (rng.random(len(spots)) < 0.25 + 0.7 * weeds(spots[:, 0], spots[:, 1]))]
    flat = np.c_[spots, np.zeros(len(spots))]
    spots = off(flat[(above(road, held, flat, rng) == flat).all(1)], blocks)[:, :2]
    foot = to_track(np.c_[spots, ground.sample(spots[:, 0], spots[:, 1])], origin)
    out = []
    for at in foot[np.lexsort((foot[:, 2], foot[:, 0]))]:
        out.append(seated(trees.bush(rng.uniform(0.38, 0.75), rng, 4, 3), at, ground, origin))
    return out


def dropped(part, bad, per):
    p, uv, normal, tris = part
    keep = np.repeat(~bad, per)
    index = np.cumsum(keep) - 1
    return p[keep], uv[keep], normal[keep], index[tris[keep[tris].all(1)]]


def height(p, floor, origin):
    return p[:, 1] - np.nan_to_num(floor.sample(p[:, 0] + origin[0], origin[1] - p[:, 2]))


def propped(part, floor, origin, low=0.25, reach=0.7):
    if not len(part[0]):
        return part
    foot = height(part[0], floor, origin).reshape(-1, 6).min(1)
    middle = part[0][:, [0, 2]].reshape(-1, 6, 2).mean(1)
    held = foot < low
    near = cKDTree(middle[held]).query(middle)[0] < reach if held.any() else held
    return part if near.all() else dropped(part, ~near, 6)


def parted(part, posts, floor, origin, clear=0.9):
    if not len(posts) or not len(part[0]):
        return part
    gap = cKDTree(posts).query(part[0][:, [0, 2]])[0].reshape(-1, 6).min(1)
    bad = (gap < clear) & (height(part[0], floor, origin).reshape(-1, 6).max(1) > clear)
    return dropped(part, bad, 6) if bad.any() else part


def pruned(parts, post, leaves=0.9, twigs=1.15):
    out = {}
    for name, part in parts.items():
        gap = np.hypot(*(part[0][:, [0, 2]] - post).T)
        if name.startswith("bark"):
            count = (len(gap) - TRUNK) // TWIG
            if name != "bark_leafy" or count < 1:
                out[name] = part
                continue
            rings = part[0][TRUNK:].reshape(count, 3, TWIG // 3, 3).mean(2)[..., [0, 2]]
            line = np.concatenate([rings[:, :1] + (rings[:, 1:2] - rings[:, :1]) * f for f in (0, 0.33, 0.66)] + [rings[:, 1:2] + (rings[:, 2:] - rings[:, 1:2]) * f for f in (0, 0.33, 0.66, 1)], 1)
            bad = np.hypot(*np.moveaxis(line - post, -1, 0)).min(1) < twigs
            whole = np.r_[np.zeros(TRUNK, bool), np.repeat(bad, TWIG)]
            out[name] = dropped(part, whole, 1)
        else:
            out[name] = dropped(part, gap.reshape(-1, 6).min(1) < leaves, 6)
    return out


def lifted(parts, line, level, origin, high=3.0, reach=3.5):
    out = {}
    for name, part in parts.items():
        near = line.query(np.c_[part[0][:, 0] + origin[0], origin[1] - part[0][:, 2]])[0] < reach
        low = near & (part[0][:, 1] < level + high)
        if not name.startswith("bark"):
            out[name] = dropped(part, low.reshape(-1, 6).any(1), 6)
        elif name == "bark_leafy" and len(low) > TRUNK:
            twigs = low[TRUNK:].reshape(-1, TWIG).any(1)
            out[name] = dropped(part, np.r_[np.zeros(TRUNK, bool), np.repeat(twigs, TWIG)], 1)
        else:
            out[name] = part
    return out


def rooted(floor, spots, thick, count=8):
    a = np.arange(count) * 2 * np.pi / count
    ring = spots[:, None] + np.stack([np.cos(a), np.sin(a)], -1)[None] * np.asarray(thick)[:, None, None]
    level = floor.sample(ring[..., 0], ring[..., 1])
    middle = floor.sample(spots[:, 0], spots[:, 1])
    return np.minimum(middle, np.where(np.isfinite(level), level, middle[:, None]).min(1)) - 0.03


def planted(part, floor, origin):
    p = part[0].copy()
    low = np.flatnonzero(part[1][:, 1] > 0.5)
    level = floor.sample(p[low, 0] + origin[0], origin[1] - p[low, 2]) - 0.3
    p[low, 1] = np.where(np.isfinite(level), np.minimum(p[low, 1], level), p[low, 1])
    return (p, *part[1:])


def built(road, shapes, blocks, cache, photo, ground, origin=ORIGIN, held=(), floor=None, buildings=(), poles=(), lines=(), bare=None, sheets=fetch.ON_ROAD, area=land.HOME, more=None, seen=False):
    bare = held if bare is None else bare
    poles = np.asarray(poles, float).reshape(-1, 2)
    floor = floor or ground
    spots, kind, tall = standing(road, shapes, blocks, cache, photo, ground, origin, held=held, buildings=buildings, sheets=sheets, area=area, seen=seen)
    foot = to_track(np.c_[spots[:, :2], rooted(floor, spots[:, :2], 0.014 * spots[:, 2])], origin)
    if len(poles):
        clear = cKDTree(poles).query(foot[:, [0, 2]])[0] > np.clip(0.06 * spots[:, 2], 0.9, 1.4)
        clear &= cKDTree(lines).query(foot[:, [0, 2]])[0] > 0.5 + 0.03 * spots[:, 2] if len(lines) else True
        spots, kind, foot = spots[clear], kind[clear], foot[clear]
    count = len(spots)
    spots, kind, close = joined(spots, kind, more, poles=poles, origin=origin)
    if more:
        added = spots[count:]
        foot = np.concatenate([foot, to_track(np.c_[added[:, :2], rooted(land.Layered(floor, more[3]), added[:, :2], 0.014 * added[:, 2])], origin)])
    look = np.random.default_rng(17).integers(0, trees.FAR, len(spots))
    line = cKDTree(np.concatenate(rims(road, shapes)))
    gap = line.query(spots[:, :2])[0]
    middle, paving = cKDTree(road.centre), covered(road, shapes)

    def over(p):
        return paving(np.c_[p[:, 0] + origin[0], origin[1] - p[:, 2]])

    meshes, near = [], (gap < NEAR) | close
    group = cells(foot[:, [0, 2]], TILE)
    for g in np.unique(group[near]):
        made = {}
        for i in np.flatnonzero(near & (group == g)):
            parts = grown(spots[i], kind[i], 1000 + i, foot[i], gap[i], look[i])
            if gap[i] < 9:
                k = middle.query(spots[i, :2])[1]
                parts[kind[i]] = trimmed(parts[kind[i]], over, max(road.heights[k].max(), foot[i, 1]), clear=headroom(spots[i, 2], HEADROOM, 0.48))
            if more and gap[i] < 9:
                parts = lifted(parts, line, foot[i, 1], origin, headroom(spots[i, 2], 3.0, 0.42))
            for post in poles[np.hypot(*(poles - foot[i, [0, 2]]).T) < 9.0]:
                parts = pruned(parts, post)
            for name, part in parts.items():
                made.setdefault(name, []).append(part)
        for name, parts in made.items():
            meshes += merge(f"TREE_{name}_{g}", name, parts, lod_out=SWITCH + 20)
    for name in ("conifer", "leafy"):
        for by in (True, False):
            mine = (kind == name) & (near == by)
            group = cells(foot[:, [0, 2]], TILE if by else FAR_TILE)
            for g in np.unique(group[mine]):
                parts = []
                for i in np.flatnonzero(mine & (group == g)):
                    one = np.random.default_rng(5000 + i)
                    parts.append(planted(trees.distant(foot[i], spots[i, 2], np.clip(spots[i, 2] * WIDE[name], 2.0, 14.0) * one.uniform(0.9, 1.15), look[i], one.uniform(0, np.pi)), floor, origin))
                meshes += merge(f"FAR_{name}_{int(by)}_{g}", f"far_{name}", parts, lod_in=SWITCH if by and name not in BACKED else 0.0, shadows=by)
    low = shrubs(road, shapes, blocks, tall, ground, photo)
    low = roomy(low, buildings, 1.6)
    still = above(road, held, low, np.random.default_rng(13))
    low = low[(still == low).all(1)]
    level = to_track(np.c_[low[:, :2], floor.sample(low[:, 0], low[:, 1])], origin)
    group, tight = cells(level[:, [0, 2]], TILE), line.query(low[:, :2])[0] < 3
    for g in np.unique(group):
        parts = []
        for i in np.flatnonzero(group == g):
            part = seated(trees.bush(low[i, 2], np.random.default_rng(9000 + i)), level[i], floor, origin)
            part = trimmed(part, over, 1e9, 6) if tight[i] else part
            part = propped(parted(part, poles, floor, origin), floor, origin)
            if len(part[0]):
                parts.append(part)
        if parts:
            meshes += merge(f"BUSH_{g}", "shrub", parts, lod_out=140.0)
    creeping = vines(road, shapes, blocks, bare, floor, origin=origin)
    if creeping:
        group = cells(np.array([part[0][0, [0, 2]] for part in creeping]), TILE)
        for g in np.unique(group):
            meshes += merge(f"VINE_{g}", "creeper", [creeping[i] for i in np.flatnonzero(group == g)], shadows=False, lod_out=220.0)
    sprouts = [parted(part, poles, floor, origin) for part in sprouting(creeping, floor, origin)] if creeping else []
    lower = [propped(part, floor, origin) for part in undergrowth(road, shapes, blocks, bare, tall, floor, origin)] + sprouts
    lower = [part for part in lower if len(part[0])]
    if lower:
        group = cells(np.array([part[0][0, [0, 2]] for part in lower]), TILE)
        for g in np.unique(group):
            meshes += merge(f"BUSH_LOW_{g}", "shrub", [lower[i] for i in np.flatnonzero(group == g)], shadows=False, lod_out=90.0)
    solid = np.flatnonzero(gap < STILL)
    return meshes, [(foot[i], 0.011 * spots[i, 2]) for i in solid], {"trees": len(spots), "near": int(near.sum()), "shrubs": len(low) + len(creeping) + len(lower), "conifer": int((kind == "conifer").sum())}
