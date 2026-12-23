import numpy as np

from .hardware import unit
from .parts import join

CONIFER_CELLS = np.array([[0, 0, 0.5, 1], [0.5, 0, 1, 1]], float)
LEAF_CELLS = np.array([[0, 0, 0.5, 0.5], [0.5, 0, 1, 0.5], [0, 0.5, 0.5, 1], [0.5, 0.5, 1, 1]], float)
SHRUBS = 4
FAR = 4
GOLDEN = 2.39996


def tube(path, radius, sides=7, tile=(1.0, 2.5)):
    path, radius = np.asarray(path, float), np.asarray(radius, float)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.c_[np.cos(a), np.zeros(sides + 1), np.sin(a)]
    p = path[:, None] + ring[None] * radius[:, None, None]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, tile[0], sides + 1)[None], along[:, None] / tile[1]), -1)
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[3], q[2]], np.c_[q[0], q[2], q[1]]])
    return p.reshape(-1, 3), uv.reshape(-1, 2), np.broadcast_to(ring, p.shape).reshape(-1, 3).copy(), t


def cards(base, heading, pitch, droop, length, width, cell, centre, roll, steps=2):
    n = len(base)
    out = np.c_[np.cos(heading), np.zeros(n), np.sin(heading)]
    side = np.c_[-np.sin(heading), np.zeros(n), np.cos(heading)]
    lift = np.cross(side, out * np.cos(pitch)[:, None] + [0, 1, 0] * np.sin(pitch)[:, None])
    side = side * np.cos(roll)[:, None] + lift * np.sin(roll)[:, None]
    rows, at = [], np.array(base, float)
    for k in range(steps + 1):
        rows.append(np.stack([at - side * width[:, None] / 2, at + side * width[:, None] / 2], 1))
        a = pitch - droop * (k + 0.5) / steps
        at = at + (out * np.cos(a)[:, None] + [0, 1, 0] * np.sin(a)[:, None]) * (length / steps)[:, None]
    p = np.stack(rows, 1).reshape(-1, 3)
    u0, v0, u1, v1 = cell.T
    uv = np.stack([np.stack([np.stack([u, v0 + (v1 - v0) * x], -1) for u in (u0, u1)], 1) for x in np.linspace(1, 0, steps + 1)], 1).reshape(-1, 2)
    normal = unit(unit(p - np.repeat(centre, 2 * (steps + 1), 0)) + [0, 0.55, 0])
    tri = np.concatenate([[[2 * k, 2 * k + 2, 2 * k + 1], [2 * k + 1, 2 * k + 2, 2 * k + 3]] for k in range(steps)])
    tri = np.concatenate([tri, tri[:, ::-1]])
    return p, uv, normal, (tri[None] + 2 * (steps + 1) * np.arange(n)[:, None, None]).reshape(-1, 3)


def conifer(height, rng, crown=0.45, count=52):
    lean = rng.normal(0, 0.012, 2) * height
    t = np.array([0, 0.012, 0.05, 0.3, 0.65, 0.97])
    path = np.c_[lean[0] * t**1.5, t * height, lean[1] * t**1.5]
    path[0, 1] = -0.6
    thick = 0.0082 * height * rng.uniform(0.85, 1.2)
    trunk = tube(path, thick * np.array([1.6, 1.25, 1.0, 0.82, 0.48, 0.06]))
    f = np.sort(rng.random(count) ** 0.85)
    y = height * (crown + (0.965 - crown) * f)
    x = np.c_[np.interp(y, path[:, 1], path[:, 0]), y, np.interp(y, path[:, 1], path[:, 2])]
    reach = (0.108 * height + 0.6) * (1.03 - f) ** 0.5 * rng.uniform(0.75, 1.2, count) + 0.5
    reach *= np.where(f < 0.12, 0.75, 1)
    heading = np.arange(count) * GOLDEN + rng.normal(0, 0.3, count)
    pitch = np.interp(f, [0, 0.6, 1], [-0.35, 0.05, 1.0]) + rng.normal(0, 0.12, count)
    centre = np.c_[x[:, 0], y - reach * 0.4, x[:, 2]]
    leaf = cards(x, heading, pitch, np.full(count, 0.6), reach, reach, CONIFER_CELLS[rng.integers(0, 2, count)], centre, rng.uniform(0.35, 1.05, count) * rng.choice((-1, 1), count))
    leaf[0][:, 1] = np.minimum(leaf[0][:, 1], height)
    return {"bark_conifer": trunk, "conifer": leaf}


def leafy(height, rng, count=80, low=0.34, tone=None):
    tone = int(rng.integers(0, len(LEAF_CELLS))) if tone is None else tone
    wide = np.clip(0.19 * height, 0.9, 4.6) * rng.uniform(0.85, 1.15)
    lean = rng.normal(0, 0.05, 2) * height
    t = np.array([0, 0.02, 0.12, 0.4, 0.7, 0.93])
    path = np.c_[lean[0] * t, t * height, lean[1] * t] + np.c_[rng.normal(0, 0.012, 6), np.zeros(6), rng.normal(0, 0.012, 6)] * height * np.minimum(t * 4, 1)[:, None]
    path[0, 1] = -0.6
    trunk = [tube(path, 0.0085 * height * np.array([1.5, 1.15, 1, 0.75, 0.42, 0.08]))]
    size = np.clip(0.115 * height, 0.7, 2.9) * rng.uniform(0.8, 1.2, count)
    f = (np.arange(count) + rng.random(count)) / count
    lift = 1 - 2 * f
    round_ = np.sqrt(np.maximum(1 - lift**2, 0))
    heading = np.arange(count) * GOLDEN + rng.normal(0, 0.35, count)
    out = np.c_[np.cos(heading), np.zeros(count), np.sin(heading)]
    deep = rng.uniform(0.3, 0.75, count)
    middle, half = height * (1 + low) / 2, height * (1 - low) / 2 - size.mean() * 0.35
    y = middle + half * lift * np.maximum(deep, 0.6)
    stem = np.c_[np.interp(y, path[:, 1], path[:, 0]), y, np.interp(y, path[:, 1], path[:, 2])]
    base = stem + out * (wide * round_ * deep)[:, None]
    for k in range(0, count, max(count // 24, 1)):
        down = max(y[k] - wide * 0.5 * round_[k], 0.05 * height)
        root = np.array([np.interp(down, path[:, 1], path[:, 0]), down, np.interp(down, path[:, 1], path[:, 2])])
        trunk.append(tube([root, (root + base[k]) / 2 + [0, 0.05 * wide, 0], base[k]], 0.0028 * height * np.array([1, 0.7, 0.3]), 4))
    centre = np.c_[np.interp(middle, path[:, 1], path[:, 0]) * np.ones(count), np.full(count, middle - half * 0.35), np.interp(middle, path[:, 1], path[:, 2]) * np.ones(count)]
    leaf = cards(base, heading, 0.15 + 1.1 * lift + rng.normal(0, 0.3, count), np.full(count, 0.6), size, size, LEAF_CELLS[np.where(rng.random(count) < 0.12, rng.integers(0, len(LEAF_CELLS), count), tone)], centre, rng.uniform(-1.0, 1.0, count))
    leaf[0][:, 1] = np.minimum(leaf[0][:, 1], height)
    return {"bark_leafy": join(trunk), "leafy": leaf}


def bush(high, rng, whole=5, loose=5):
    count, kind = whole + loose, int(rng.integers(0, SHRUBS))
    first = np.arange(count) < whole
    heading = np.where(first, rng.uniform(0, np.pi) + np.arange(count) * np.pi * (1 + 1 / whole), np.arange(count) * GOLDEN) + rng.normal(0, 0.2, count)
    out = np.c_[np.cos(heading), np.zeros(count), np.sin(heading)]
    base = out * np.where(first, rng.uniform(0.06, 0.3, count), rng.uniform(0.1, 0.3, count))[:, None] * high
    base[:, 1] = np.where(first, rng.uniform(-0.08, 0.0, count), rng.uniform(0.15, 0.45, count)) * high
    long = high * np.where(first, rng.uniform(0.8, 1.05, count), rng.uniform(0.5, 0.75, count))
    wide = np.where(first, high * rng.uniform(1.05, 1.35, count), long)
    pitch = np.where(first, rng.uniform(1.2, 1.5, count), rng.uniform(0.5, 1.2, count))
    cell = np.c_[np.full(count, kind), np.where(first, 0, 1), np.full(count, kind + 1), np.where(first, 1, 2)] / [SHRUBS, 2, SHRUBS, 2]
    roll = np.where(first, 0.0, rng.uniform(-0.8, 0.8, count))
    return cards(base, heading, pitch, np.where(first, 0.25, 0.6), long, wide, cell, np.tile([0.0, -0.2 * high, 0.0], (count, 1)), roll)


def shoots(base, way, rng, low=0.5, high=0.95):
    count, kind = len(base), rng.integers(0, SHRUBS, len(base))
    row = (rng.random(count) < 0.6).astype(int)
    size = rng.uniform(low, high, count)
    cell = np.c_[kind, row, kind + 1, row + 1] / [SHRUBS, 2, SHRUBS, 2]
    heading = np.arctan2(way[:, 2], way[:, 0]) + rng.uniform(-0.9, 0.9, count)
    centre = np.asarray(base) - way * size[:, None] - [0, 0.2, 0]
    return cards(base, heading, rng.uniform(0.45, 1.2, count), np.full(count, 0.5), size, size * rng.uniform(0.9, 1.2, count), cell, centre, rng.uniform(-0.7, 0.7, count))


def distant(position, height, wide, cell, turn, planes=2):
    parts = []
    u = np.array([cell, cell + 1]) / FAR
    for k in range(planes):
        a = turn + k * np.pi / planes
        side = np.array([np.cos(a), 0.0, np.sin(a)]) * wide / 2
        p = position + np.array([-side, side, side + [0, height, 0], -side + [0, height, 0]]) - [0, 0.3, 0]
        uv = np.array([[u[0], 1], [u[1], 1], [u[1], 0], [u[0], 0]])
        n = unit(np.array([-side, side, side, -side]) / wide + [0, 0.8, 0])
        t = np.array([[0, 1, 2], [0, 2, 3]])
        parts.append((p, uv, n, np.concatenate([t, t[:, ::-1]])))
    return join(parts)


def put(part, position, turn):
    p, uv, n, t = part
    c, s = np.cos(turn), np.sin(turn)
    m = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return p @ m + position, uv, n @ m, t
