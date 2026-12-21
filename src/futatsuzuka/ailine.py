from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .aispline import EXTRA, POINT, Spline, nearest_grid
from .grid import ORIGIN
from .mesh import to_track

GRAVITY = 9.81
STEP = 1.5
MARGIN = 1.6
HARD = 0.3
SOLID = ("wall", "kerb", "rail", "fence", "stairs", "barrier", "railing")
TIGHT = 0.15
RELAX = 0.5
INSIDE = 1.0
BENDY = 0.06
CREST = 0.3
DIP = 0.8
PULL = 0.004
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


def corridor(width, right=MARGIN, left=MARGIN):
    width = np.maximum(width, 1e-6)
    low, high = right / width, 1 - left / width
    middle = right / (right + left) + 0 * width
    return np.where(low > high, middle, low), np.where(low > high, middle, high)


def hard_sides(rows, rails=()):
    return [(row["side"], row["start"], row["end"]) for row in rows if row["kind"] in SOLID] + [tuple(r[:3]) for r in rails]


def margins(road, sign, hard=(), margin=MARGIN, more=HARD):
    side = {name: np.full(len(road.s), float(margin)) for name in ("left", "right")}
    for name, start, end in hard:
        for key, kept in side.items():
            if name in (key, "both"):
                kept[(road.s >= start - 2) & (road.s <= end + 2)] = margin + more
    right, left = (gaussian_filter1d(side[name], 8.0, mode="nearest") for name in ("right", "left"))
    return (left[::-1], right[::-1]) if sign < 0 else (right, left)


def bend(points):
    step = np.hypot(*np.diff(points, axis=0).T)
    return step[:-1], step[1:]


def boxed(matrix, wanted, low, high, start, rounds=6000, close=1e-7):
    normal = (matrix.T @ matrix).tocsc()
    pulled = matrix.T @ wanted
    n = len(start)
    bands = np.zeros((3, n))
    for k in range(3):
        bands[k, : n - k] = normal.diagonal(-k)
    weight = bands[0].mean() * 0.01
    z, u = np.clip(start, low, high), np.zeros(n)

    def factor():
        lifted = bands.copy()
        lifted[0] += weight
        return cholesky_banded(lifted, lower=True)

    solved = factor()
    for i in range(rounds):
        x = cho_solve_banded((solved, True), pulled + weight * (z - u))
        moved = np.clip(x + u, low, high)
        u += x - moved
        apart, shift = np.abs(x - moved).max(), np.abs(moved - z).max()
        z = moved
        if max(apart, shift) < close:
            break
        if i % 25 == 24 and (apart > 5 * shift or shift > 5 * apart):
            factor_by = 2.0 if apart > shift else 0.5
            weight *= factor_by
            u /= factor_by
            solved = factor()
    return z


def curvature(points):
    before, after = bend(points)
    before, after = np.maximum(before, 0.05), np.maximum(after, 0.05)
    turn = 2 * ((points[2:] - points[1:-1]) / after[:, None] - (points[1:-1] - points[:-2]) / before[:, None]) / (before + after)[:, None]
    return np.hypot(*turn.T)


def fractions(right, left, low, high, rounds=12, pull=PULL, tight=TIGHT, power=4, calm=6.0, most=200.0):
    across = left - right
    n = len(right)
    boost = np.ones(n - 2)
    f = np.full(n, 0.5)
    mid = np.arange(1, n - 1)
    for _ in range(rounds):
        before, after = bend(right + f[:, None] * across)
        before, after = np.maximum(before, 0.05), np.maximum(after, 0.05)
        span = (before + after) / 2
        scale = np.sqrt(span) / span
        gain = np.stack([scale / before, -scale * (1 / before + 1 / after), scale / after], 1)
        felt = gaussian_filter1d(curvature(right + f[:, None] * across), calm, mode="nearest")
        boost = 0.5 * boost + 0.5 * np.minimum(1 + (felt / tight) ** power, most)
        gain *= np.sqrt(boost)[:, None]
        rows, cols, values, wanted = [], [], [], []
        for axis in range(2):
            row = (axis * (n - 2) + np.arange(n - 2))[:, None].repeat(3, 1)
            col = mid[:, None] + np.array([-1, 0, 1])
            rows.append(row)
            cols.append(col)
            values.append(gain * across[col, axis])
            wanted.append(-(gain * right[col, axis]).sum(1))
        rows.append(2 * (n - 2) + np.arange(n))
        cols.append(np.arange(n))
        values.append(np.full(n, pull))
        wanted.append(np.full(n, pull * 0.5))
        matrix = coo_matrix(
            (np.concatenate([v.ravel() for v in values]), (np.concatenate([r.ravel() for r in rows]), np.concatenate([c.ravel() for c in cols]))),
            shape=(3 * n - 4, n),
        ).tocsr()
        f = boxed(matrix, np.concatenate(wanted), low, high, f)
    return np.clip(f, low, high)


def racing_line(road, sign, margin=MARGIN, hard=()):
    _, right, left, _ = travel(road, sign)
    middle = gaussian_filter1d((left + right) / 2, 4.0, axis=0, mode="nearest")
    way = np.gradient(middle, axis=0)
    spin = np.gradient(way, axis=0)
    leftward = way[:, 0] * spin[:, 1] - way[:, 1] * spin[:, 0] > 0
    bent = np.clip(np.r_[0, curvature(middle), 0] / BENDY - 1, 0, 1)
    shift = [np.where(leftward == inner, INSIDE, -RELAX) * bent for inner in (False, True)]
    keep = [gaussian_filter1d(m + more, 6.0, mode="nearest") for m, more in zip(margins(road, sign, hard, margin), shift, strict=True)]
    low, high = corridor(np.hypot(*(left - right).T), *keep)
    return fractions(right, left, low, high)


def on_road(road, sign, f, origin=ORIGIN, hard=()):
    s, right, left, heights = travel(road, sign)
    across = np.linspace(0, 1, heights.shape[1])
    at = np.clip(f, 0, 1) * (len(across) - 1)
    i = np.minimum(at.astype(int), len(across) - 2)
    rows = np.arange(len(f))
    z = heights[rows, i] * (1 - (at - i)) + heights[rows, i + 1] * (at - i)
    line = to_track(np.c_[right + f[:, None] * (left - right), z], origin)
    edge_right = to_track(np.c_[right, heights[:, 0]], origin)
    edge_left = to_track(np.c_[left, heights[:, -1]], origin)
    width = np.hypot(*(left - right).T)
    tangent = np.gradient(line, axis=0)
    up = np.cross(tangent, edge_left - edge_right)
    up /= np.linalg.norm(up, axis=1)[:, None]
    keep_right, keep_left = (m - m.min() for m in margins(road, sign, hard))
    room = np.c_[(1 - f) * width - keep_left, f * width - keep_right]
    return s, line, np.maximum(room, 0.3), up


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


def resampled(line, sides, up, step=STEP):
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    keep = np.r_[True, np.diff(along) > 1e-6]
    along, line, sides, up = along[keep], line[keep], sides[keep], up[keep]
    t = np.linspace(0, along[-1], max(round(along[-1] / step), 3) + 1)
    out_up = np.stack([np.interp(t, along, up[:, k]) for k in range(3)], 1)
    out_up /= np.linalg.norm(out_up, axis=1)[:, None]
    return CubicSpline(along, line)(t), np.stack([np.interp(t, along, sides[:, k]) for k in range(2)], 1), out_up, t


def turning(position):
    a, b, c = position[:-2, [0, 2]], position[1:-1, [0, 2]], position[2:, [0, 2]]
    cross = (b - a)[:, 0] * (c - b)[:, 1] - (b - a)[:, 1] * (c - b)[:, 0]
    sides = np.hypot(*(b - a).T) * np.hypot(*(c - b).T) * np.hypot(*(c - a).T)
    radius = sides / np.maximum(2 * np.abs(cross), 1e-9)
    return np.r_[np.inf, radius, np.inf], np.r_[-1.0, np.where(cross > 0, -1.0, 1.0), 1.0]


def speeds(radius, step, grade, grip=GRIP, accel=ACCEL, brake=BRAKE, top=TOP, first=0.0, last=CREEP, cap=None):
    limit = np.minimum(np.sqrt(grip * GRAVITY * np.minimum(radius, 1e9)), top)
    limit = limit if cap is None else np.minimum(limit, cap)
    limit[0], limit[-1] = min(first, limit[0]), min(last, limit[-1])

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


def spline(position, sides, up, grip=GRIP, accel=ACCEL, brake=BRAKE, top=TOP):
    position = np.asarray(position, np.float32).astype(float)
    n = len(position)
    move = np.diff(position, axis=0)
    step = np.r_[0, np.linalg.norm(move, axis=1)]
    forward = np.concatenate([move[:1], move]) / np.r_[step[1], step[1:]][:, None]
    grade = forward[:, 1].copy()
    grade[0] = 0
    radius, direction = turning(position)
    v = speeds(radius, step, grade, grip, accel, brake, top, cap=heave(grade, step))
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


def fast_lane(road, layout, origin=ORIGIN, margin=MARGIN, hard=()):
    sign = layout["sign"]
    f = racing_line(road, sign, margin, hard)
    s, line, sides, up = on_road(road, sign, f, origin, hard)
    a, b = (int(np.clip(np.searchsorted(s, sign * layout[k]), 0, len(s) - 1)) for k in ("first", "stop"))
    position, sides, up, _ = resampled(line[a : b + 1], sides[a : b + 1], up[a : b + 1])
    return spline(position, sides, up)


def closed(position, sides, up, grip=GRIP, brake=BRAKE, neighbours=40):
    n = len(position)
    three = spline(np.tile(position, (3, 1)), np.tile(sides, (3, 1)), np.tile(up, (3, 1)), grip=grip, brake=brake)
    points, extra = three.points[n : 2 * n].copy(), three.extra[n : 2 * n].copy()
    points["length"] -= points["length"][0]
    points["id"] = np.arange(n)
    return Spline(points, extra, nearest_grid(points["position"], neighbours=neighbours))


def lifted(made):
    points = made.points.copy()
    points["position"] = raised(points["position"].astype(float))
    return Spline(points, made.extra.copy(), made.grid)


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


def hints(made, grip=0.85, brake=0.8, danger=1.0, span=20.0, least=20.0, before=50.0, sharp_grip=0.7, sharp_brake=0.65, lead=30.0, approach=0.0):
    length = made.points["length"].astype(float)
    total = length[-1]
    kmh = made.extra["speed"].astype(float) * 3.6
    step = np.r_[STEP, np.diff(length)]
    cap = heave(np.r_[0, made.extra["grade"][1:]].astype(float), step) * 3.6
    sharp = np.r_[False, made.extra["radius"][1:-1] < SHARP, False]
    ahead = (length[sharp] - length[:, None]) % total if sharp.any() else np.full((len(length), 1), np.inf)
    risky = sharp | (ahead.min(1) < approach) | ((cap < TOP * 3.6) & (kmh > 0.97 * cap))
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
