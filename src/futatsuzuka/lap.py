from itertools import pairwise

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .ailine import draped, on_road, raised, resampled, spline, travel
from .aispline import Spline
from .grid import ORIGIN
from .lane import bridged, grounded

HALF = 0.85
MARGIN = 0.55
JOINT = 2.6
SPACING = 2.0
GRIP = 0.95
BRAKE = 6.5
TOP = 42.0
SHY = 0.35
LOW, HIGH = 0.12, 1.4
REACH = 6.0
SHOULDER = 0.3
TURNS = 6
SWEEPS = 400


def strip(road, sign, first, last, origin):
    s, line, _ = on_road(road, sign, np.full(len(road.s), 0.5), origin)
    _, right, left, _ = travel(road, sign)
    a, b = (int(np.clip(np.searchsorted(s, sign * x), 0, len(s) - 1)) for x in (first, last))
    half = np.hypot(*(left - right).T) / 2
    return line[a : b + 1], half[a : b + 1]


def between(ins, outs, ground, origin):
    ins, outs = np.array(ins, float), np.array(outs, float)[::-1]
    u, v = (np.r_[0, np.cumsum(np.hypot(*np.diff(k, axis=0).T))] for k in (ins, outs))
    t = np.linspace(0, 1, 260)
    a, b = (np.stack([np.interp(t, w / w[-1], k[:, j]) for j in (0, 1)], 1) for w, k in ((u, ins), (v, outs)))
    middle = np.stack([gaussian_filter1d((a + b)[:, j] / 2, 6.0, mode="nearest") for j in (0, 1)], 1)
    line = grounded(np.c_[middle[:, 0], np.zeros(len(t)), -middle[:, 1]], ground, origin)
    return line, np.hypot(*(a - b).T) / 2 + 1.4


def mouth(first, last, ground, origin):
    flat = np.linspace(first, last, 9)
    return grounded(np.c_[flat[:, 0], np.zeros(len(flat)), -flat[:, 1]], ground, origin), np.full(len(flat), JOINT)


def laid(leg, roads, ground, origin):
    kind, *rest = leg
    if kind == "yard":
        return between(*rest, ground, origin)
    if kind == "mouth":
        return mouth(*rest, ground, origin)
    return strip(roads[kind][0], *rest, origin)


def joined(legs, ground, origin):
    line, half = [], []
    for (here, wide), (after, _) in pairwise([*legs, legs[0]]):
        joint = grounded(bridged(here, after), ground, origin)
        off = np.array([here[-1, 1], after[0, 1]]) - joint[[0, -1], 1]
        ramp = np.linspace(0, 1, len(joint))
        joint[:, 1] += off[0] * np.clip(1 - 4 * ramp, 0, 1) + off[1] * np.clip(4 * ramp - 3, 0, 1)
        line += [here, joint]
        half += [wide, np.full(len(joint), JOINT)]
    return np.concatenate(line), np.concatenate(half)


def evenly(line, half, step=SPACING):
    closed = np.concatenate([line, line[:1]])
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(closed[:, [0, 2]], axis=0).T))]
    keep = np.r_[True, np.diff(along) > 1e-6]
    t = np.linspace(0, along[-1], round(along[-1] / step), endpoint=False)
    return np.stack([np.interp(t, along[keep], closed[keep, k]) for k in range(3)], 1), np.interp(t, along[keep], np.r_[half, half[:1]][keep])


def barriers(meshes, step=0.4):
    corners = [np.asarray(mesh.points, float)[np.asarray(mesh.triangles)] for mesh in meshes if mesh.name[:1].isdigit() and ("WALL" in mesh.name or "KERB_WALK" in mesh.name)]
    if not corners:
        return np.zeros((0, 3))
    corners = np.concatenate(corners)
    pieces = np.ceil(np.ptp(corners[:, :, [0, 2]], axis=1).max(1) / step).astype(int) + 1
    made = []
    for count in np.unique(pieces):
        some = corners[pieces == count]
        t = np.linspace(0, 1, count + 1)[:, None, None]
        made += [(some[:, a] * (1 - t) + some[:, b] * t).reshape(-1, 3) for a, b in ((0, 1), (1, 2), (2, 0))]
    return np.concatenate(made)


def clearance(line, walls):
    space = np.full((len(line), 2), REACH)
    if not len(walls):
        return space
    away, near = cKDTree(line[:, [0, 2]]).query(walls[:, [0, 2]], distance_upper_bound=REACH)
    seen = np.isfinite(away)
    walls, near = walls[seen], near[seen]
    above = walls[:, 1] - line[near, 1]
    seen = (above > LOW) & (above < HIGH)
    walls, near = walls[seen], near[seen]
    way = np.roll(line, -1, 0) - np.roll(line, 1, 0)
    normal = np.c_[way[:, 2], -way[:, 0]] / np.hypot(way[:, 0], way[:, 2])[:, None]
    off = ((walls - line[near])[:, [0, 2]] * normal[near]).sum(1)
    for side, sign in enumerate((1, -1)):
        there = off * sign > 0
        np.minimum.at(space[:, side], near[there], off[there] * sign)
    return space


def loops(n, *shifts):
    return sum(sparse.diags([np.full(n, v)], [0]) @ sparse.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + k) % n)), (n, n)) for k, v in shifts)


def eased(flat, room, turns=TURNS, sweeps=SWEEPS):
    n = len(flat)
    bend = loops(n, (-1, 1.0), (0, -2.0), (1, 1.0))
    slope = loops(n, (0, -1.0), (1, 1.0))
    base, offset = flat.copy(), np.zeros(n)
    way = np.roll(base, -1, 0) - np.roll(base, 1, 0)
    way = np.stack([gaussian_filter1d(way[:, k], 1.5, mode="wrap") for k in (0, 1)], 1)
    normal = np.c_[way[:, 1], -way[:, 0]] / np.hypot(*way.T)[:, None]
    across = sparse.vstack([bend @ sparse.diags([normal[:, k]], [0]) for k in (0, 1)]).tocsr()
    want = -np.concatenate([bend @ base[:, 0], bend @ base[:, 1]])
    square = across.T @ across + 2e-4 * slope.T @ slope
    rho = 0.02
    solve = splu((square + rho * sparse.identity(n)).tocsc()).solve
    pull = across.T @ want
    low, high = room if isinstance(room, tuple) else (-room, room)
    kept, dual = np.zeros(n), np.zeros(n)
    for _ in range(sweeps * turns):
        offset = solve(pull + rho * (kept - dual))
        kept = np.clip(offset + dual, low, high)
        dual += offset - kept
    return base + kept[:, None] * normal, kept


def racing_line(roads, layout, ground, origin=ORIGIN, walls=()):
    legs = [laid(leg, roads, ground, origin) for leg in layout["lap"]]
    line, half = joined(legs, ground, origin)
    line, half = evenly(line, half)
    wide = np.minimum(half[:, None], clearance(line, np.asarray(walls)) - SHOULDER)
    wide = gaussian_filter1d(minimum_filter1d(wide, 7, axis=0, mode="wrap"), 2.0, axis=0, mode="wrap")
    high, low = wide[:, 0] - HALF - MARGIN, HALF + MARGIN - wide[:, 1]
    tight = high - low < 0.4
    middle = (high + low) / 2
    high, low = np.where(tight, middle + 0.2, high), np.where(tight, middle - 0.2, low)
    flat, offset = eased(line[:, [0, 2]], (low, high))
    flat = np.stack([gaussian_filter1d(flat[:, k], 1.2, mode="wrap") for k in (0, 1)], 1)
    level = grounded(np.c_[flat[:, 0], line[:, 1], flat[:, 1]], ground, origin)
    for road, _ in roads.values():
        seen = draped(road, origin, level)
        level[:, 1] = np.where(np.isfinite(seen), seen, level[:, 1])
    line = np.c_[flat[:, 0], gaussian_filter1d(level[:, 1], 1.5, mode="wrap"), flat[:, 1]]
    road, _ = roads[layout["line"][0]]
    start = road.centre[np.searchsorted(road.s, layout["line"][1])] * [1, -1] + origin * np.array([-1, 1])
    first = np.hypot(*(line[:, [0, 2]] - start).T).argmin()
    line, wide, offset = (np.roll(k, -first, 0) for k in (line, wide, offset))
    closed = np.concatenate([line, line[:1]])
    position, up = resampled(closed, np.tile([0.0, 1.0, 0.0], (len(closed), 1)))
    run, share = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))] for k in (closed, position))
    left, right = (np.maximum(np.interp(share, run, np.r_[wide[:, j] + k * offset, (wide[:, j] + k * offset)[:1]]) - SHY, 0.6) for j, k in ((0, -1), (1, 1)))
    return position, up, np.c_[left, right]


def ring(line):
    flat = line.points["position"][:, [0, 2]].astype(float)
    return np.concatenate([flat, flat[:1]])


def fast_lap(roads, layout, ground, origin=ORIGIN, walls=()):
    position, up, sides = racing_line(roads, layout, ground, origin, walls)
    n = len(position) - 1
    lead = 200
    twice = np.concatenate([position[n - lead : n], position, position[1 : lead + 1]])
    rolling = spline(twice, np.ones((len(twice), 2)), np.tile([0.0, 1.0, 0.0], (len(twice), 1)), grip=GRIP, brake=BRAKE, top=TOP)
    made = spline(position[:-1], sides[:-1], up[:-1], grip=GRIP, brake=BRAKE, top=TOP)
    for name in ("speed", "gas", "brake", "lateral_g", "radius", "direction", "length", "forward", "grade", "camber"):
        made.extra[name] = rolling.extra[name][lead : lead + n]
    return made


def ideal(made):
    points = made.points.copy()
    points["position"] = raised(points["position"].astype(float))
    return Spline(points, made.extra.copy(), made.grid)
