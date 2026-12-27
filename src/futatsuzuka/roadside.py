import csv
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import hardware, trees
from . import kit as pieces
from .mesh import inside_polygon, to_track
from .paint import weeds
from .parts import join

UP = hardware.UP
BEHIND = 0.28
FENCE_HIGH = 1.62
POLE_HIGH = 11.0
LAMP_HIGH = 6.5
SPRAYS = 40
TALL = 1.5
TUFTS = 11.0
NET_TILE = 1.0
ARM = 1.7
TAPER = (0.17, 0.1)
ROUND = ("limit", "nopass", "nopark", "end")
LEGS = {"road_notice": 2, "faded": 2}
PLATES = {
    "pair": [(1.9, 0.6, 0.6, "limit"), (1.25, 0.6, 0.6, "nopark")],
    "pair_notice": [(2.2, 0.6, 0.6, "limit"), (1.6, 0.6, 0.6, "nopark"), (0.1, 0.62, 1.3, "notice_blue")],
    "trio": [(2.55, 0.6, 0.6, "limit"), (1.9, 0.6, 0.6, "nopass"), (1.25, 0.6, 0.6, "nopark")],
    "quad": [(3.05, 0.4, 0.4, "end"), (2.4, 0.6, 0.6, "limit"), (1.77, 0.6, 0.6, "nopass"), (1.14, 0.6, 0.6, "nopark")],
    "zando": [(0.45, 0.45, 1.8, "zando")],
    "large": [(0.9, 0.6, 1.4, "large")],
    "curve": [(1.0, 0.34, 1.5, "curve")],
    "slow": [(0.6, 0.6, 1.5, "slow")],
    "camera": [(1.05, 0.9, 0.9, "camera")],
    "permit": [(0.7, 0.75, 1.5, "permit")],
    "dumping": [(0.5, 0.6, 1.25, "dumping")],
    "blank": [(0.5, 0.9, 1.2, "blank")],
    "faded": [(0.55, 0.9, 1.2, "faded")],
    "hall": [(1.35, 0.95, 0.4, "hall_blue"), (0.8, 0.5, 0.5, "hall_arrow")],
    "pillar": [(0.0, 0.3, 1.4, "concrete")],
    "hall_white": [(1.45, 0.8, 0.4, "hall_white")],
    "hall400": [(2.05, 0.95, 0.45, "hall_blue"), (1.55, 0.7, 0.35, "hall_400")],
    "road_notice": [(0.45, 0.55, 1.1, "road_notice")],
}


@dataclass
class Row:
    kind: str
    start: float
    end: float
    side: str
    offsets: np.ndarray
    style: str


def load(path):
    with open(path, encoding="utf-8", newline="") as file:
        return [Row(r["kind"], float(r["start"]), float(r["end"] or r["start"]), r["side"], np.array([float(v) for v in r["offsets"].split(";")]), r["style"]) for r in csv.DictReader(file)]


def load_surface(path):
    with open(path, encoding="utf-8", newline="") as file:
        return [(r["kind"], float(r["start"]), float(r["end"] or r["start"]), [tuple(float(v) for v in k.split(":")) for k in r["offsets"].split(";") if k]) for r in csv.DictReader(file)]


def beside(road, side, s, offset):
    edge, other, column = (road.left, road.right, -1) if side == "left" else (road.right, road.left, 0)
    out = gaussian_filter1d(edge - other, 3, axis=0, mode="nearest")
    out /= np.linalg.norm(out, axis=1)[:, None]
    n = np.stack([np.interp(s, road.s, out[:, k]) for k in range(2)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    at = np.stack([np.interp(s, road.s, edge[:, k]) for k in range(2)], -1) + n * np.asarray(offset)[..., None]
    return at, n, np.interp(s, road.s, road.heights[:, column])


def spread(row, step):
    s = np.linspace(row.start, row.end, max(round((row.end - row.start) / step), 1) + 1)
    even = np.linspace(row.start, row.end, len(row.offsets))
    return s, gaussian_filter1d(np.interp(s, even, row.offsets), 4 / step, mode="nearest") if len(even) > 1 else np.full(len(s), row.offsets[0])


def level(dem, spots, fallback):
    z = dem.sample(spots[:, 0], spots[:, 1])
    return np.where(np.isfinite(z), z, fallback)


def rail(road, row, origin):
    s, offset = spread(row, 1.0)
    at, n, z = beside(road, row.side, s, offset)
    path = to_track(np.c_[at, z], origin)
    facing = np.c_[-n[:, 0], np.zeros(len(n)), n[:, 1]]
    made = hardware.rail(path, facing, 2.0)
    return path, {"beam_white" if row.style == "white" else "rail": made["rail"] + made["rail_post"]}


def clamps(kit, foot, tops):
    way = np.gradient(foot, axis=0) * [1, 0, 1]
    return [pieces.placed(kit["clamp"], a * [1, 0, 1] + UP * y, (w, UP, np.cross(w, UP)), 0.55) for a, w, ys in zip(foot, way, tops) for y in ys]


def netting(road, row, dem, origin, kit=None):
    s, offset = spread(row, 2.0)
    at, _, z = beside(road, row.side, s, offset + BEHIND)
    foot = to_track(np.c_[at, level(dem, at, z)], origin)
    top = to_track(np.c_[at, z + FENCE_HIGH], origin)
    low = top - UP * (FENCE_HIGH - 0.1)
    low[:, 1] = np.minimum(np.maximum(low[:, 1], foot[:, 1] + 0.06), top[:, 1] - 0.6)
    posts = [hardware.rod(a - UP * 0.4, b, 0.024, 8) for a, b in zip(foot, top)]
    bars = [hardware.rod(a, b, 0.019, 6) for line in (top, low) for a, b in pairwise(line)]
    out = {"fence": posts + bars, "net": [curtain(low, top, NET_TILE)]}
    if kit:
        out["fence_parts"] = clamps(kit, foot, np.c_[top[:, 1], low[:, 1]])
    return out


def curtain(low, top, tile):
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(low, axis=0), axis=1))]
    p = np.stack([low, top], 1)
    uv = np.stack([np.stack([along, -low[:, 1]], 1), np.stack([along, -top[:, 1]], 1)], 1) / tile
    n = np.cross(np.gradient(low, axis=0), UP)
    n = np.repeat(hardware.unit(n)[:, None], 2, 1)
    t = hardware.lattice(len(low), 2)
    flat = p.reshape(-1, 3), uv.reshape(-1, 2)
    return join([hardware.wound(*flat, side * n.reshape(-1, 3), t.copy()) for side in (1, -1)])


HANG = 2.6


def hedge(road, row, dem, origin, seed=0, tall=1.0, ground=False, wild=0.045):
    s = np.linspace(row.start, row.end, max(round((row.end - row.start) / 0.5), 2) + 1)
    inner, outer = row.offsets
    wide = outer - inner
    tall = float(row.style) / 0.75 if row.style else tall
    shape = np.array([[0, -0.4], [0, 0.1], [-0.02, 0.4], [0.0, 0.62], [0.1, 0.73], [0.3, 0.75], [0.7, 0.75], [0.9, 0.73], [1.0, 0.62], [1.02, 0.4], [1.0, 0.1], [1.0, -0.6]])
    rng = np.random.default_rng(seed + int(row.start))
    rough = gaussian_filter1d(rng.normal(size=(len(s), len(shape), 2)), 0.8, axis=0) * wild
    taper = np.clip(np.minimum(s - s[0], s[-1] - s) / 0.5, 0, 1) * 0.35 + 0.65
    points = []
    for k, (f, h) in enumerate(shape):
        shift = inner + wide * (0.5 + (f - 0.5) * taper) + np.maximum(rough[:, k, 0], -0.05)
        at, _, z = beside(road, row.side, s, shift)
        if ground:
            z = np.nan_to_num(dem.sample(at[:, 0], at[:, 1]), nan=z)
        z = z + (h * tall * taper + rough[:, k, 1] * min(tall, 1.0) if h > 0 else h)
        if k in (0, len(shape) - 1):
            z = np.maximum(np.minimum(z, level(dem, at, z) - 0.15), z - max(HANG, 1.6 * tall))
        points.append(to_track(np.c_[at, z], origin))
    p = np.stack(points, 1)
    along, across = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, 4], axis=0), axis=1))], np.r_[0, np.cumsum(np.hypot(np.diff(shape[:, 0]) * wide, np.diff(shape[:, 1])))]
    uv = np.stack(np.broadcast_arrays(along[:, None], across[None]), -1)
    normal = hardware.unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    middle = p[:, [0, -1]].mean(1, keepdims=True) + UP * 0.6
    normal *= np.sign((normal * (p - middle)).sum(-1).mean())
    body = hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2]))
    ends = []
    for i, way in ((0, p[0] - p[1]), (-1, p[-1] - p[-2])):
        ring, n = p[i], hardware.unit(way.mean(0) * [1, 0, 1])
        k = np.arange(1, len(ring) - 1)
        ends.append(hardware.wound(ring, np.c_[across, ring[:, 1]], np.tile(n, (len(ring), 1)), np.c_[np.zeros(len(k), int), k, k + 1]))
    made = {"hedge": [join([body, *ends])], "spray": [leaves(p, normal, rng, 0 if tall > TALL else 1)]}
    return made | ({"shrub": [overgrown(p, normal, rng)]} if tall > TALL else {})


def overgrown(p, normal, rng):
    root, way = p[1:-1, 2:-2].reshape(-1, 3), normal[1:-1, 2:-2].reshape(-1, 3)
    k = rng.choice(len(root), int(len(root) * 0.75), replace=False)
    level = hardware.unit(way[k] * [1, 0, 1] + rng.normal(0, 0.25, (len(k), 3)) * [1, 0, 1])
    return trees.shoots(root[k] - way[k] * 0.12, level, rng, 0.6, 1.15)


def leaves(p, normal, rng, low=1):
    quads = np.stack([p[:-1, low:-2], p[:-1, low + 1 : -1], p[1:, low + 1 : -1], p[1:, low:-2]], 2).reshape(-1, 4, 3)
    facing = normal[:-1, low:-2].reshape(-1, 3)
    area = np.linalg.norm(np.cross(quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0]), axis=1)
    k = rng.choice(len(quads), int(area.sum() * SPRAYS), p=area / area.sum())
    f, g = rng.random((2, len(k), 1))
    root = (quads[k, 0] * (1 - f) + quads[k, 1] * f) * (1 - g) + (quads[k, 3] * (1 - f) + quads[k, 2] * f) * g
    out = hardware.unit(facing[k] + rng.normal(0, 0.2, (len(k), 3)))
    way = hardware.unit(np.cross(out, rng.normal(size=(len(k), 3))))
    rise = hardware.unit(np.cross(way, out) + out * rng.uniform(0.05, 0.6, (len(k), 1)))
    size = rng.uniform(0.24, 0.38, (len(k), 1))
    beside, above = np.array([-0.5, 0.5, 0.5, -0.5])[None, :, None], np.array([-0.5, -0.5, 0.5, 0.5])[None, :, None]
    q = root[:, None] + out[:, None] * 0.035 + size[:, None] * (beside * way[:, None] + above * rise[:, None])
    cell = rng.integers(0, 4, len(k))
    uv = np.stack([cell % 2, cell // 2], -1)[:, None] * 0.5 + np.array([[0.02, 0.48], [0.48, 0.48], [0.48, 0.02], [0.02, 0.02]])[None]
    return cards(q, uv, np.repeat(hardware.unit(facing[k] + UP * 0.6)[:, None], 4, 1))


def cards(q, uv, n):
    t = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])[None] + 4 * np.arange(len(q))[:, None, None]
    return q.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), t.reshape(-1, 3)


HANGING = 0.05


def tufts(road, rows, dem, shapes, origin, seed=33):
    rng = np.random.default_rng(seed)
    out = []
    for side in ("left", "right"):
        count = int(road.s[-1] * TUFTS)
        s = rng.uniform(1, road.s[-1] - 1, count)
        away = 0.06 + np.where(rng.random(count) < 0.55, rng.uniform(0, 0.6, count), rng.gamma(1.6, 0.9, count))
        for row in rows:
            if row.side == side and row.kind == "hedge":
                away[(s > row.start - 0.3) & (s < row.end + 0.3) & (away > row.offsets[0] - 0.1) & (away < row.offsets[-1] + 0.1)] = np.nan
            if row.side == side and row.kind == "gutter":
                away = np.where((s > row.start) & (s < row.end) & (away < 0.42) & (rng.random(count) < 0.85), away + 0.4, away)
        good = np.isfinite(away) & (away < 5)
        s, away = s[good], away[good]
        at, _, z = beside(road, side, s, away)
        thick = weeds(at[:, 0], at[:, 1])
        gap, i = cKDTree(road.centre).query(at)
        keep = (rng.random(len(s)) < 0.15 + 0.85 * thick) & (gap > road.width[i] / 2 + 0.04)
        for shape in shapes:
            keep &= ~inside_polygon(at, shape)
        lowest = np.min([level(dem, at + shift, z) for shift in ((0, 0), (0.12, 0), (-0.12, 0), (0, 0.12), (0, -0.12))], axis=0)
        root = to_track(np.c_[at, lowest], origin)[keep]
        high = (np.where(away < 0.7, rng.uniform(0.07, 0.2, len(s)), rng.uniform(0.15, 0.42, len(s))) * (0.6 + 0.6 * thick))[keep]
        for turn in (0.0, np.pi / 2):
            a = rng.uniform(0, np.pi, len(root)) + turn
            wide = np.c_[np.cos(a), np.zeros(len(a)), np.sin(a)] * (high * rng.uniform(0.6, 0.95, len(a)))[:, None]
            low, top = root - UP * 0.03, root + UP * high[:, None]
            q = np.stack([low - wide, low + wide, top + wide, top - wide], 1)
            uv = np.stack([(rng.integers(0, 4, len(a))[:, None] + np.array([[0, 1, 1, 0]])) / 4, np.tile([1.0, 1.0, 0.02, 0.02], (len(a), 1))], -1)
            feet = q[:, :2].reshape(-1, 3)
            under = level(dem, np.c_[feet[:, 0] + origin[0], origin[1] - feet[:, 2]], feet[:, 1])
            rests = (feet[:, 1] - under).reshape(-1, 2).min(1) < HANGING
            q, uv = q[rests], uv[rests]
            out += [cards(q[k : k + 10000], uv[k : k + 10000], np.tile(UP, (len(q[k : k + 10000]), 4, 1))) for k in range(0, len(q), 10000)]
    return out


def stand(road, row, dem, origin):
    at, n, z = beside(road, row.side, np.array([row.start]), row.offsets[:1])
    foot = to_track(np.c_[at, level(dem, at, z)], origin)[0]
    return foot, np.array([-n[0, 0], 0.0, n[0, 1]]), float(z[0])


def oncoming(road, row, turn=0.0):
    i = int(np.clip(np.searchsorted(road.s, row.start), 4, len(road.s) - 5))
    way = road.centre[i + 4] - road.centre[i - 4]
    way = way / np.linalg.norm(way) * (1 if row.side == "left" else -1)
    a, b = -way[0], way[1]
    c, d = np.cos(turn), np.sin(turn)
    return np.array([a * c + b * d, 0.0, -a * d + b * c])


def pole(road, row, dem, origin, kit=None):
    foot, inward, z = stand(road, row, dem, origin)
    return mast(foot, inward, z, POLE_HIGH, row.style, kit)


def fittings(foot, across, high, kit, style):
    axes = across, UP, np.cross(across, UP)
    out = [pieces.placed(kit[name], foot + UP * (high - drop), axes, ARM) for name, drop in (("arm_large", 0.45), ("arm_small", 1.45))]

    def thick(y):
        return TAPER[0] + (TAPER[1] - TAPER[0]) * y / high

    for y in (high - 2.2, LAMP_HIGH + 0.3, LAMP_HIGH - 0.5):
        size = thick(y) / 0.072
        out.append(pieces.placed(kit["ring"], foot + UP * y, axes, (size, 2.5, size)))
    if "transformer" in style:
        out.append(pieces.placed(kit["transformer"], foot + UP * (high - 3.4), axes, (ARM * 1.15, ARM, ARM * 1.15)))
    for k, y in enumerate(np.arange(2.0, high - 2.4, 0.45)):
        side = axes[2] * (1 if k % 2 else -1)
        out.append(pieces.placed(kit["step"], foot + UP * y + side * (thick(y) - 0.09), (np.cross(UP, side), UP, side), (1.4, 1.4, 1.2)))
    return join(out)


WRAPS = {"band": ("sign_hazard", 0.55, 1.15, (0.0, 1.25)), "red": ("band_orange", 0.05, 1.3, (0.0, 1.0))}


def mast(foot, inward, level_at, high, style, kit=None):
    wrap = next((name for name in WRAPS if name in style), None)
    if wrap:
        made = mast(foot, inward, level_at, high, style.replace(wrap, "").strip("+"), kit)
        look, low, tall, u = WRAPS[wrap]
        made.setdefault(look, []).append(hardware.lathe(foot + UP * low, UP, [0.17, 0.181, 0.181, 0.17], [0.0, 0.004, tall - 0.004, tall], 18, u=u, v=[1.0, 0.99, 0.01, 0.0]))
        return made
    out = {"pole": [hardware.lathe(foot, UP, [0.17, 0.17, 0.1, 0.0], [-1.0, 0.0, high, high + 0.03], 14, u=(0.0, 1.0), v=[-0.5, 0.0, 5.0, 5.05])]}
    if style != "plain":
        side = np.cross(UP, inward)
        out["arm"] = [join([hardware.block(foot + UP * (high - k), (inward, UP, side), (long, 0.08, 0.12)) for k, long in ((0.45, 2.0), (1.45, 1.2))])]
        if kit:
            out["pole_parts"] = [fittings(foot, inward, high, kit, style)]
    if "lamp" in style:
        out.setdefault("steel", [])
        root = foot + UP * (LAMP_HIGH - foot[1] + level_at)
        head = root + inward * 1.25 + UP * 0.4
        elbow = root + inward * 0.5 + UP * 0.28
        out["steel"] += [hardware.rod(root, elbow, 0.028, 10), hardware.rod(elbow, head, 0.028, 10)]
        out["steel"] += [hardware.lathe(root + UP * h, UP, [0.155, 0.155], [0.0, 0.05], 14) for h in (-0.2, 0.05)]
        out["lamp_body"] = [lamp(head, inward + UP * 0.12)]
        out["lamp_glow"] = [lens(head, inward + UP * 0.12)]
        out["lamp_side"] = [skirt(head, inward + UP * 0.12)]
    return out


def lamp(base, reach):
    up, reach = np.array([0.0, 1.0, 0.0]), reach / np.linalg.norm(reach)
    side, a = np.cross(up, reach), np.linspace(0, 2 * np.pi, 13)
    rows = []
    for t, wide, high in ((0.0, 0.035, 0.035), (0.12, 0.07, 0.06), (0.3, 0.12, 0.075), (0.52, 0.13, 0.07), (0.66, 0.08, 0.045), (0.72, 0.01, 0.01)):
        rows.append(base + reach * t + np.cos(a)[:, None] * side * wide + np.sin(a)[:, None] * up * high)
    p = np.array(rows)
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    if (n[2] * (p[2] - p[2].mean(0))).sum() < 0:
        n = -n
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    t = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]])
    q, n = p.reshape(-1, 3), n.reshape(-1, 3)
    if (np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]) * n[t[:, 0]]).sum() < 0:
        t = t[:, ::-1]
    return q, np.full((len(q), 2), 0.5), n, t


def lens(base, reach, count=16):
    up, reach = np.array([0.0, 1.0, 0.0]), reach / np.linalg.norm(reach)
    side, a = np.cross(up, reach), np.linspace(0, 2 * np.pi, count, endpoint=False)
    middle = base + reach * 0.41 - up * 0.098
    rim = middle + np.cos(a)[:, None] * reach * 0.2 + np.sin(a)[:, None] * side * 0.105 + up * 0.02
    p = np.vstack([middle, rim])
    k = np.arange(count)
    t = np.c_[np.zeros(count, int), 1 + k, 1 + (k + 1) % count]
    if np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]])[1] > 0:
        t = t[:, ::-1]
    return p, np.full((len(p), 2), 0.5), np.tile(-up, (len(p), 1)), t


def skirt(base, reach, count=24, tall=0.055):
    up, reach = np.array([0.0, 1.0, 0.0]), reach / np.linalg.norm(reach)
    side, a = np.cross(up, reach), np.linspace(0, 2 * np.pi, count + 1)
    away = np.cos(a)[:, None] * reach * 0.2 + np.sin(a)[:, None] * side * 0.105
    rim = base + reach * 0.41 - up * 0.078 + away
    p = np.stack([rim, rim + away * 0.12 + up * tall], 1)
    normal = np.repeat(hardware.unit(np.cos(a)[:, None] * reach * 0.105 + np.sin(a)[:, None] * side * 0.2), 2, 0)
    return hardware.wound(p.reshape(-1, 3), np.full((len(normal), 2), 0.5), normal, hardware.lattice(count + 1, 2))


def wires(tops):
    out = []
    for a, b in pairwise(tops):
        long = np.linalg.norm(b - a)
        if long > 75:
            continue
        side = hardware.unit(np.cross(UP, b - a))
        f = np.linspace(0, 1, 9)
        for shift, drop in ((-0.8, 0.22), (0.0, 0.22), (0.8, 0.22), (0.0, 2.4)):
            line = a + (b - a) * f[:, None] + side * shift - UP * (drop + 4 * long * 0.012 * f * (1 - f))[:, None]
            out += [hardware.rod(p, q, 0.011, 3) for p, q in pairwise(line)]
    return out


def board(road, row, dem, origin):
    foot, _, z = stand(road, row, dem, origin)
    face = oncoming(road, row)
    right = np.cross(UP, face)
    plates = PLATES[row.style]
    across = foot + right * np.linspace(-0.5, 0.5, 5)[:, None] * max(wide for _, wide, *_ in plates) + face * 0.05
    highest = np.nanmax(np.r_[foot[1], level(dem, np.c_[across[:, 0] + origin[0], origin[1] - across[:, 2]], foot[1])])
    base = np.array([foot[0], max(z, highest + 0.06 - min(low for low, *_ in plates)), foot[2]])
    top = max(low + high for low, _, high, _ in plates) - 0.05
    legs = LEGS.get(row.style, 1)
    spread = (max(wide for _, wide, *_ in plates) / 2 - 0.08) * np.linspace(-1, 1, legs) if legs > 1 else [0.0]
    out = {"steel": [hardware.rod(foot + right * k - UP * 0.4, base + right * k + UP * top, 0.03, 10) for k in spread]}
    for low, wide, high, look in plates:
        c = base + face * 0.045 + UP * low
        q, uv = panel(c, right, wide, high)
        t = np.array([[0, 1, 2], [0, 2, 3]])
        round_sign = look in ROUND
        if round_sign:
            a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
            mid = c + UP * high / 2
            q = np.r_[[mid], mid + wide / 2 * (np.cos(a)[:, None] * right + np.sin(a)[:, None] * UP)]
            uv = np.r_[[[0.5, 0.5]], np.c_[0.5 + np.cos(a) / 2, 0.5 - np.sin(a) / 2]]
            k = np.arange(28)
            t = np.c_[np.zeros(28, int), 1 + k, 1 + (k + 1) % 28]
        out[f"sign_{look}"] = [hardware.wound(q, uv, np.tile(face, (len(q), 1)), t)]
        out["steel"].append(hardware.wound(q - face * 0.004, uv, np.tile(-face, (len(q), 1)), t.copy()))
    return out


def mirror(road, row, dem, origin):
    foot, inward, _ = stand(road, row, dem, origin)
    uphill = oncoming(road, row) * (1 if row.side == "left" else -1)
    facing = inward * 0.76 + uphill * (0.64 if row.style == "down" else -0.64)
    made = hardware.curve_mirror(foot, facing)
    face = hardware.unit(facing * [1, 0, 1])
    q, uv = panel(foot + face * 0.06 + UP * 1.25, np.cross(UP, face), 0.17, 0.65)
    t = np.array([[0, 1, 2], [0, 2, 3]])
    made["sign_care"] = [hardware.wound(q, uv, np.tile(face, (4, 1)), t)]
    made["steel"] = join([made["steel"], hardware.wound(q - face * 0.004, uv, np.tile(-face, (4, 1)), t.copy())])
    return made


def panel(low, right, wide, high):
    q = np.array([low - right * wide / 2, low + right * wide / 2, low + right * wide / 2 + UP * high, low - right * wide / 2 + UP * high])
    return q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)


def barrier(path, low=-0.5, high=1.0):
    return hardware.slab(path + UP * low, path + UP * high)


def chunked(road, row, dem, origin, seed, tall, ground=True, long=25.0, wild=0.045):
    made = {}
    edges = np.linspace(row.start, row.end, max(int(np.ceil((row.end - row.start) / long)), 1) + 1)
    for a, b in pairwise(edges):
        for name, group in hedge(road, replace(row, start=a, end=b), dem, origin, seed=seed, tall=tall, ground=ground, wild=wild).items():
            made.setdefault(name, []).extend(group)
    return made


def thicket(road, row, dem, origin):
    return chunked(road, row, dem, origin, 7, 2.3, wild=0.17)


def ivy(road, row, dem, origin):
    return chunked(road, row, dem, origin, 5, 0.25, ground=False)


def beside_fence(rows, clear=0.37):
    lines = [(row.side, row.start, row.end, row.offsets + (BEHIND if row.kind == "fence" else 0.0)) for row in rows if row.kind in ("fence", "tallnet", "sheet", "rail")]
    out = []
    for row in rows:
        if row.kind in ("pole", "mirror", "sign"):
            offset = float(row.offsets[0])
            for _ in range(3):
                for side, start, end, line in lines:
                    at = np.interp(row.start, np.linspace(start, end, len(line)), line)
                    if side == row.side and start - 0.3 <= row.start <= end + 0.3 and abs(offset - at) < clear:
                        offset = at + clear
            row = replace(row, offsets=np.array([offset]))
        out.append(row)
    return out


GROWN = ("hedge", "thicket", "ivy")


def trimmed(road, rows, shapes, room=0.3, least=0.8):
    out = []
    for row in rows:
        if row.kind not in GROWN or row.end <= row.start:
            out.append(row)
            continue
        s = np.linspace(row.start, row.end, max(int((row.end - row.start) / 0.1), 2))
        left, right = (np.stack([np.interp(s, road.s, side[:, k]) for k in (0, 1)], -1) for side in (road.left, road.right))
        away = left - right if row.side == "left" else right - left
        away /= np.hypot(*away.T)[:, None]
        edge = left if row.side == "left" else right
        spots = np.stack([edge + away * (offset + more) for offset in (row.offsets.min(), row.offsets.mean(), row.offsets.max()) for more in (-room, 0, room)], 1)
        free = ~np.any([inside_polygon(spots.reshape(-1, 2), shape).reshape(spots.shape[:2]).any(1) for shape in shapes], 0) if len(shapes) else np.ones(len(s), bool)
        edges = np.flatnonzero(np.diff(np.r_[False, free, False].astype(int))).reshape(-1, 2)
        for first, last in edges:
            start, end = s[first] + (room if first else 0), s[last - 1] - (room if last < len(s) else 0)
            if end - start >= least:
                out.append(replace(row, start=float(start), end=float(end)))
    return out


def gathered(road, rows, dem, origin, kit=None):
    made, hits, tops = {}, [], {}
    for row in rows:
        if row.kind == "rail":
            path, got = rail(road, row, origin)
            hits.append(barrier(path))
        elif row.kind == "pole":
            got = pole(road, row, dem, origin, kit)
            foot, inward, _ = stand(road, row, dem, origin)
            side = np.cross(UP, inward)
            hits.append(hardware.block(foot + UP * 1.5, (side, UP, inward), (0.3, 4.0, 0.3)))
            tops.setdefault("main" if row.side == "right" else "left", []).append(foot + UP * POLE_HIGH)
        elif row.kind == "fence":
            got = netting(road, row, dem, origin, kit)
            s, offset = spread(row, 2.0)
            at, _, z = beside(road, row.side, s, offset + BEHIND)
            hits.append(barrier(to_track(np.c_[at, z], origin), high=1.6))
        else:
            got = {"hedge": hedge, "sign": board, "mirror": mirror, "thicket": thicket, "ivy": ivy}[row.kind](road, row, dem, origin)
            if row.kind in ("hedge", "thicket"):
                s = np.linspace(row.start, row.end, max(round(row.end - row.start), 2) + 1)
                lines = (*row.offsets, row.offsets.mean())
                if row.kind == "thicket":
                    lines = np.arange(row.offsets.min() - 0.6, row.offsets.max() + 1.5, 0.9)
                for offset in lines:
                    at, _, z = beside(road, row.side, s, np.full(len(s), offset))
                    if row.kind == "thicket":
                        z = np.nan_to_num(dem.sample(at[:, 0], at[:, 1]), nan=z)
                    hits.append(barrier(to_track(np.c_[at, z], origin), high=float(row.style or 0.75) if row.kind == "hedge" else 1.5))
            elif row.kind != "ivy":
                hits.append(hardware.block(stand(road, row, dem, origin)[0] + UP, ([1, 0, 0], UP, [0, 0, 1]), (0.12, 3.0, 0.12)))
        for name, group in got.items():
            made.setdefault(name, []).extend(group if isinstance(group, list) else [group])
    if "main" in tops:
        made["wire"] = wires(tops["main"])
    return made, hits
