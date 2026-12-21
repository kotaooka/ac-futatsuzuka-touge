import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .ailine import STEP, closed, draped
from .grid import ORIGIN
from .mesh import to_track
from .turning import Car

FINE = 0.25
HALF_BASE = 1.3
KEPT = 1.05
TURNING = 0.3
BACK = {"t": 16.0, "y": 12.0}
WINDOW = 14.0
SPARE = 0.12
EASY = 0.95
LANE_GRIP = 0.8


def paint_on(road, paint):
    i = cKDTree(paint).query(road.centre)[1]
    line = gaussian_filter1d(paint[i], 4.0, axis=0, mode="nearest")
    across = road.left - road.right
    f = ((line - road.right) * across).sum(1) / (across**2).sum(1)
    return road.right + np.clip(f, 0.3, 0.7)[:, None] * across


def lanes(road, paint):
    middle = paint_on(road, paint)
    return tuple(gaussian_filter1d((edge + middle) / 2, 8.0, axis=0, mode="nearest") for edge in (road.left, road.right))


def best_turn(found, name):
    turn = max(t for (n, t), path in found.items() if n == name and path is not None)
    return found[name, turn]


def centred(path, goal):
    ahead = HALF_BASE * np.c_[np.cos(path[:, 2]), np.sin(path[:, 2])]
    left = np.r_[np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T)[::-1])[::-1], 0]
    pull = np.clip(1 - left / 10, 0, 1)
    pull = pull * pull * (3 - 2 * pull)
    return path[:, :2] + ahead + pull[:, None] * (np.asarray(goal) - path[-1, :2])


def spaced(line, step):
    ring = np.concatenate([line, line[:1]])
    keep = np.r_[True, np.hypot(*np.diff(ring, axis=0).T) > 1e-6]
    ring = ring[keep]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(ring, axis=0).T))]
    t = np.linspace(0, along[-1], max(round(along[-1] / step), 8) + 1)[:-1]
    return np.c_[np.interp(t, along, ring[:, 0]), np.interp(t, along, ring[:, 1])]


def tracked(line, half=HALF_BASE, fine=0.1):
    ring = spaced(line, fine)
    move = np.roll(ring, -1, axis=0) - ring
    step, way = np.hypot(*move.T), np.arctan2(move[:, 1], move[:, 0])
    heading, out = way[0], np.zeros(len(ring))
    for _ in range(2):
        for i in range(len(ring)):
            out[i] = heading
            heading += step[i] * np.sin(way[i] - heading) / half
    return ring, out


def spare_room(line, room, car):
    ring, heading = tracked(line)
    along, half = car.discs
    ahead = np.c_[np.cos(heading), np.sin(heading)]
    spots = ring[:, None] + (along - HALF_BASE)[:, None] * ahead[:, None]
    return ring, room.at(spots[..., 0], spots[..., 1]).min(1) - half


def tightest(car):
    return float(np.hypot(car.rear, HALF_BASE))


def bends(line):
    before, after = line[1:-1] - line[:-2], line[2:] - line[1:-1]
    a, b = np.hypot(*before.T), np.hypot(*after.T)
    c = np.hypot(*(line[2:] - line[:-2]).T)
    return 2 * (before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]) / np.maximum(a * b * c, 1e-6)


def refined(line, room, car, target, pull):
    n, held = len(line), 2
    along, half = car.discs
    most = EASY / tightest(car)
    gap = np.hypot(*np.diff(line, axis=0).T).mean()

    def cost(moved):
        p = line.copy()
        p[held:-held] = moved.reshape(-1, 2)
        k = bends(p)
        way = p[2:] - p[:-2]
        heading = np.arctan2(way[:, 1], way[:, 0]) - np.arcsin(np.clip(HALF_BASE * k, -0.9, 0.9))
        spots = p[1:-1, None] + (along - HALF_BASE)[:, None] * np.c_[np.cos(heading), np.sin(heading)][:, None]
        short = np.maximum(half + SPARE - room.at(spots[..., 0], spots[..., 1]), 0)
        return np.concatenate([
            2.0 * np.diff(k) / gap,
            1.0 * k,
            300.0 * np.maximum(np.abs(k) - most, 0),
            60.0 * short.ravel(),
            3.0 * (np.hypot(*np.diff(p, axis=0).T) / gap - 1),
            (pull[:, None] * (p - target)).ravel(),
        ])

    near = np.zeros((n, n), bool)
    for d in range(-2, 3):
        near |= np.eye(n, k=d, dtype=bool)
    free = near[:, held:-held]
    rows = [free[1:-2] | free[2:-1], free[1:-1], free[1:-1], free[1:-1].repeat(len(along), 0), free[:-1] | free[1:], np.eye(n, dtype=bool)[:, held:-held].repeat(2, 0)]
    sparsity = np.concatenate(rows).repeat(2, 1)
    found = least_squares(cost, line[held:-held].ravel(), jac_sparsity=sparsity, max_nfev=200)
    out = line.copy()
    out[held:-held] = found.x.reshape(-1, 2)
    return out


def circuit(road, paint, turns, begin, room, back=None, car=None):
    back, car = back or BACK, car or Car()
    down, up = lanes(road, paint)
    s, low, high = road.s, back["t"], road.s[-1] - back["y"]

    def at(lane, spot):
        return np.array([np.interp(spot, s, lane[:, k]) for k in (0, 1)])

    skip = HALF_BASE + 1.2
    parts = [
        down[(s >= begin) & (s <= high)],
        centred(turns["y"], at(up, high)),
        up[(s <= high - skip) & (s >= low)][::-1],
        centred(turns["t"], at(down, low)),
        down[(s >= low + skip) & (s < begin)],
    ]
    line = spaced(np.concatenate(parts), FINE)
    line = spaced(gaussian_filter1d(line, 0.6 / FINE, axis=0, mode="wrap"), 0.75)
    for name in ("y", "t"):
        far = high - WINDOW if name == "y" else low + WINDOW
        i = cKDTree(road.centre).query(line)[1]
        inside = (road.s[i] > far) if name == "y" else (road.s[i] < far)
        first = int(np.flatnonzero(~inside & np.roll(inside, -1))[0])
        line, inside, i = (np.roll(v, -first, axis=0) for v in (line, inside, i))
        count = int(np.flatnonzero(~inside[1:])[0]) + 2
        free = road.s[i[:count]] > high if name == "y" else road.s[i[:count]] < low
        line = np.concatenate([refined(line[:count], room, car, line[:count].copy(), np.where(free, 0.0, 0.05)), line[count:]])
    line = spaced(line, STEP)
    first = int(np.hypot(*(line - at(down, begin)).T).argmin())
    return np.roll(line, -first, axis=0)


def lane_room(road, paint, line, back=None):
    back = back or BACK
    middle = paint_on(road, paint)
    i = cKDTree(road.centre).query(line)[1]
    away = np.gradient(line, axis=0)
    way = np.gradient(road.centre, axis=0)[i]
    downhill = (away * way).sum(1) > 0
    edge = np.where(downhill[:, None], road.left[i], road.right[i])
    across = middle[i] - edge
    width = np.hypot(*across.T)
    f = ((line - edge) * across).sum(1) / width
    in_lane = (road.s[i] > back["t"] + WINDOW) & (road.s[i] < road.s[-1] - back["y"] - WINDOW)
    return np.where(in_lane[:, None], np.maximum(np.c_[f - KEPT, width - f - KEPT], TURNING), TURNING), downhill, in_lane


def fast_lane(road, paint, turns, begin, height, room, origin=ORIGIN):
    line = circuit(road, paint, turns, begin, room)
    made = draped(road, origin, to_track(np.c_[line, np.zeros(len(line))], origin))
    z = gaussian_filter1d(np.where(np.isfinite(made), made, height(line)), 1.0, mode="wrap")
    sides, _, _ = lane_room(road, paint, line)
    return closed(to_track(np.c_[line, z], origin), sides, np.tile([0.0, 1.0, 0.0], (len(line), 1)), grip=LANE_GRIP)
