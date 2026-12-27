from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from .aispline import EXTRA, POINT, Spline, nearest_grid
from .grid import ORIGIN
from .mesh import to_track

GRAVITY = 9.81
STEP = 1.5
CREST = 0.3
DIP = 0.8
GRIP = 1.1
ACCEL = 4.0
BRAKE = 8.5
TOP = 36.0
SHARP = 14.0
SHOWN = 0.05
CHORD = 10.5
UNDER = 2.0
RAMP = 8
CREEP = 3.0


def travel(road, sign):
    if sign < 0:
        return -road.s[::-1], road.left[::-1], road.right[::-1], road.heights[::-1, ::-1]
    return road.s, road.right, road.left, road.heights


def on_road(road, sign, f, origin=ORIGIN):
    s, right, left, heights = travel(road, sign)
    across = np.linspace(0, 1, heights.shape[1])
    at = np.clip(f, 0, 1) * (len(across) - 1)
    i = np.minimum(at.astype(int), len(across) - 2)
    rows = np.arange(len(f))
    z = heights[rows, i] * (1 - (at - i)) + heights[rows, i + 1] * (at - i)
    line = to_track(np.c_[right + f[:, None] * (left - right), z], origin)
    edge_right = to_track(np.c_[right, heights[:, 0]], origin)
    edge_left = to_track(np.c_[left, heights[:, -1]], origin)
    tangent = np.gradient(line, axis=0)
    up = np.cross(tangent, edge_left - edge_right)
    up /= np.linalg.norm(up, axis=1)[:, None]
    return s, line, up


def draped(road, origin, points, reach=0.6):
    flat = np.c_[points[:, 0] + origin[0], origin[1] - points[:, 2]]
    across = road.left - road.right
    rows = cKDTree(road.centre).query(flat, k=min(6, len(road.centre)))[1]
    best, out = np.full(len(flat), np.inf), np.full(len(flat), np.nan)
    grid = np.linspace(0, 1, road.heights.shape[1])
    for i in rows.T:
        f = ((flat - road.right[i]) * across[i]).sum(1) / (across[i] ** 2).sum(1)
        off = np.hypot(*(flat - road.right[i] - f[:, None] * across[i]).T)
        better = (off < best) & (off < reach) & (f > 0) & (f < 1)
        best[better] = off[better]
        out[better] = np.array([np.interp(f[k], grid, road.heights[i[k]]) for k in np.flatnonzero(better)])
    return out


def resampled(line, up, step=STEP):
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    keep = np.r_[True, np.diff(along) > 1e-6]
    along, line, up = along[keep], line[keep], up[keep]
    t = np.linspace(0, along[-1], max(round(along[-1] / step), 3) + 1)
    out_up = np.stack([np.interp(t, along, up[:, k]) for k in range(3)], 1)
    out_up /= np.linalg.norm(out_up, axis=1)[:, None]
    return CubicSpline(along, line)(t), out_up


def turning(position):
    a, b, c = position[:-2, [0, 2]], position[1:-1, [0, 2]], position[2:, [0, 2]]
    cross = (b - a)[:, 0] * (c - b)[:, 1] - (b - a)[:, 1] * (c - b)[:, 0]
    sides = np.hypot(*(b - a).T) * np.hypot(*(c - b).T) * np.hypot(*(c - a).T)
    radius = sides / np.maximum(2 * np.abs(cross), 1e-9)
    return np.r_[np.inf, radius, np.inf], np.r_[-1.0, np.where(cross > 0, -1.0, 1.0), 1.0]


def speeds(radius, step, grade, grip=GRIP, accel=ACCEL, brake=BRAKE, top=TOP, first=0.0, last=CREEP, cap=None, rest=()):
    limit = np.minimum(np.sqrt(grip * GRAVITY * np.minimum(radius, 1e9)), top)
    limit = limit if cap is None else np.minimum(limit, cap)
    limit[0], limit[-1] = min(first, limit[0]), min(last, limit[-1])
    limit[list(rest)] = 0.0

    def spare(v, i):
        return np.sqrt(max(1 - (v * v / (radius[i] * GRAVITY * grip)) ** 2, 0.0))

    v = limit.copy()
    for i in range(len(v) - 1):
        push = accel * spare(v[i], i) - GRAVITY * grade[i + 1]
        v[i + 1] = min(v[i + 1], np.sqrt(max(v[i] ** 2 + 2 * max(push, 0.3) * step[i + 1], 0.0)))
    for i in range(len(v) - 1, 0, -1):
        hold = brake * spare(v[i], i) + GRAVITY * grade[i]
        v[i - 1] = min(v[i - 1], np.sqrt(v[i] ** 2 + 2 * max(hold, 0.5) * step[i]))
    return v


def heave(grade, step, crest=CREST, dip=DIP):
    calm = gaussian_filter1d(grade, 2.0, mode="nearest")
    arc = -np.gradient(calm) / np.maximum(np.r_[step[1], step[1:]], 0.1)
    most = np.where(arc > 0, crest, dip) * GRAVITY
    return np.sqrt(most / np.maximum(np.abs(arc), 1e-9))


def spline(position, sides, up, grip=GRIP, accel=ACCEL, brake=BRAKE, top=TOP, rest=()):
    position = np.asarray(position, np.float32).astype(float)
    n = len(position)
    move = np.diff(position, axis=0)
    step = np.r_[0, np.linalg.norm(move, axis=1)]
    forward = np.concatenate([move[:1], move]) / np.r_[step[1], step[1:]][:, None]
    grade = forward[:, 1].copy()
    grade[0] = 0
    radius, direction = turning(position)
    v = speeds(radius, step, grade, grip, accel, brake, top, cap=heave(grade, step), rest=rest)
    push = np.r_[(v[1:] ** 2 - v[:-1] ** 2) / (2 * step[1:]) + GRAVITY * grade[1:], 0]
    side = np.cross(forward, up)
    points = np.zeros(n, POINT)
    points["position"], points["length"], points["id"] = position, np.cumsum(step), np.arange(n)
    extra = np.zeros(n, EXTRA)
    extra["speed"] = np.maximum(v, 0.004)
    extra["gas"] = np.clip(push / accel, 0, 1)
    extra["brake"] = np.clip(-push / brake, 0, 1)
    extra["lateral_g"] = direction * v * v / np.minimum(radius, 1e9) / GRAVITY
    extra["radius"] = np.r_[9000.0, np.minimum(radius[1:-1], 9e6), 0.0]
    extra["side_left"], extra["side_right"] = sides[:, 0], sides[:, 1]
    extra["camber"] = side[:, 1] * direction
    extra["direction"] = direction
    extra["normal"] = up
    extra["length"] = np.r_[step[:-1], 0]
    extra["forward"] = forward
    extra["grade"] = np.r_[grade[:-1], 0]
    return Spline(points, extra, nearest_grid(points["position"]))


def beyond(road, layout, made, origin=ORIGIN, count=RAMP, step=STEP):
    _, right, left, heights = travel(road, layout["sign"])
    middle = to_track(np.c_[(left + right) / 2, heights[:, heights.shape[1] // 2]], origin)
    last = made.points["position"][-1].astype(float)
    near = int(np.argmin(np.hypot(*(middle[:, [0, 2]] - last[[0, 2]]).T)))
    ahead = middle[near:] - middle[near] + last
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ahead, axis=0), axis=1))]
    reach = step * np.arange(1, count + 1)
    out = np.stack([np.interp(reach, along, ahead[:, k]) for k in range(3)], 1)
    short = reach > along[-1]
    if short.any():
        base = ahead[-1] if len(ahead) > 1 else last
        way = made.extra["forward"][-1].astype(float)
        out[short] = base + way * (reach[short] - along[-1])[:, None]
    return out


def raised(position, least=SHOWN, chord=CHORD, most=0.3):
    step = np.linalg.norm(np.diff(position, axis=0), axis=1)
    grade = np.diff(position[:, 1]) / step
    calm = gaussian_filter1d(np.r_[grade[0], grade], 2.0, mode="nearest")
    crest = np.maximum(-np.gradient(calm) / np.r_[step[0], step], 0)
    lift = least + np.minimum(crest * chord**2 / 8, most)
    out = position.copy()
    out[:, 1] += gaussian_filter1d(maximum_filter1d(lift, 7, mode="nearest"), 2.0, mode="nearest")
    return out


def ideal_line(made, tail=None, depth=UNDER, count=RAMP, step=STEP):
    road = made.points["position"].astype(float)
    n = len(road)
    ways = made.extra["forward"].astype(float)
    reach = step * np.arange(1, count + 1)[:, None]
    tail = road[-1] + ways[-1] * reach if tail is None else np.asarray(tail, float)
    head = road[0] - ways[0] * [1, 0, 1] / np.hypot(ways[0, 0], ways[0, 2]) * reach
    sink = np.arange(1, count + 1) / count
    sink = depth * sink * sink * (3 - 2 * sink)
    low = np.array([0, depth, 0])
    position = np.concatenate(
        [
            raised(road),
            tail - np.c_[0 * sink, sink, 0 * sink],
            tail[-2::-1] - low,
            road[::-1] - low,
            head[:-1] - low,
            head[::-1] - np.c_[0 * sink, sink, 0 * sink][::-1],
        ]
    )
    move = np.diff(position, axis=0)
    gap = np.linalg.norm(move, axis=1)
    points = np.zeros(len(position), POINT)
    points["position"], points["length"], points["id"] = position, np.r_[0, np.cumsum(gap)], np.arange(len(position))
    extra = np.zeros(len(position), EXTRA)
    extra[:n] = made.extra
    extra["normal"][n:] = [0, 1, 0]
    extra["side_left"][n:], extra["side_right"][n:] = 1.0, 1.0
    extra["speed"][n:] = made.extra["speed"][-1]
    extra["forward"][1:] = move / np.maximum(gap, 1e-6)[:, None]
    extra["forward"][0] = extra["forward"][1]
    extra["length"] = np.r_[np.linalg.norm(road[0] - position[-1]), gap]
    extra["grade"] = extra["forward"][:, 1]
    radius, direction = turning(np.concatenate([position[-1:], position, position[:1]]))
    extra["radius"], extra["direction"] = np.clip(radius[1:-1], 1.0, 9e6), direction[1:-1]
    return Spline(points, extra, nearest_grid(points["position"][:n]))


def hints(made, grip=0.85, brake=0.8, danger=1.0, span=20.0, least=20.0, before=50.0, sharp_grip=0.7, sharp_brake=0.65, lead=30.0):
    length = made.points["length"].astype(float)
    total = length[-1]
    kmh = made.extra["speed"].astype(float) * 3.6
    step = np.r_[STEP, np.diff(length)]
    cap = heave(np.r_[0, made.extra["grade"][1:]].astype(float), step) * 3.6
    sharp = np.r_[False, made.extra["radius"][1:-1] < SHARP, False]
    risky = sharp | ((cap < TOP * 3.6) & (kmh > 0.97 * cap))
    out = [f"[DANGER_0]\nSTART=0\nEND=1\nLEFT={danger}\nRIGHT={danger}\n"]
    runs = np.flatnonzero(np.diff(np.r_[False, sharp, False].astype(int)))
    marks = [0.0]
    for a, b in zip(runs[::2], runs[1::2], strict=True):
        start, end = max(length[a] - before, 0.0) / total, length[b - 1] / total
        if len(marks) > 1 and start <= marks[-1]:
            marks[-1] = end
        else:
            marks += [start, end]
    marks.append(1.0)
    spans = [(start, end, k % 2 == 1) for k, (start, end) in enumerate(pairwise(marks)) if end - start > 1e-6]
    for i, (start, end, inside) in enumerate(spans):
        out.append(f"[HINT_{i}]\nSTART={start:.5f}\nEND={end:.5f}\nVALUE={sharp_grip if inside else grip}\n")
        out.append(f"[BRAKEHINT_{i}]\nSTART={start:.5f}\nEND={end:.5f}\nVALUE={sharp_brake if inside else brake}\n")
    count = 0
    for start in np.arange(0, total, span):
        end = min(start + span, total)
        here = (length >= start) & (length <= end)
        soon = (length >= min(start + lead, total)) & (length <= min(end + lead, total))
        if risky[here | soon].any():
            most = min(kmh[here].max(), kmh[soon].max())
            out.append(f"[MAXSPEED_{count}]\nSTART={start / total:.5f}\nEND={end / total:.5f}\nVALUE={max(np.ceil(most), least):.0f}\n")
            count += 1
    return "\n".join(out)
