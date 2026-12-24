from dataclasses import dataclass

import numpy as np
from scipy.ndimage import (
    gaussian_filter1d,
    maximum_filter1d,
    median_filter,
    minimum_filter1d,
)

STEP = 0.5
REACH = 9.0
FINE = 0.1
EDGE_SLOPE = 0.28


def resample(line, step):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    n = max(round(s[-1] / step), 2)
    t = np.linspace(0, s[-1], n + 1)
    return np.c_[np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])]


def smooth_line(line, sigma):
    pad = int(4 * sigma) + 1
    head = 2 * line[0] - line[pad:0:-1]
    tail = 2 * line[-1] - line[-2 : -pad - 2 : -1]
    full = np.concatenate([head, line, tail])
    return gaussian_filter1d(full, sigma, axis=0)[pad:-pad]


def left_normal(line):
    t = np.gradient(line, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return np.c_[-t[:, 1], t[:, 0]]


def sections(dem, line, offsets):
    n = left_normal(line)
    e = line[:, :1] + n[:, :1] * offsets
    m = line[:, 1:] + n[:, 1:] * offsets
    return dem.sample(e, m)


def lateral_slope(z):
    zs = gaussian_filter1d(np.where(np.isfinite(z), z, np.nan), 2.0, axis=1)
    return np.gradient(zs, FINE, axis=1)


def track_centre(flat, offsets, jump=2):
    score = flat.astype(float)
    k = int(1.6 / FINE)
    pad = np.pad(score, ((0, 0), (k, k)))
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0))), axis=1)
    band = (c[:, 2 * k + 1 :] - c[:, : -2 * k - 1]) / (2 * k + 1)
    gain = band - 0.004 * np.abs(offsets)
    total = gain[0].copy()
    back = np.zeros(flat.shape, np.int32)
    idx = np.arange(flat.shape[1])
    for i in range(1, len(flat)):
        best, arg = total.copy(), idx.copy()
        for d in range(-jump, jump + 1):
            if d == 0:
                continue
            cand = np.full(len(idx), -np.inf)
            src = idx + d
            ok = (src >= 0) & (src < len(idx))
            cand[ok] = total[src[ok]] - 0.02 * abs(d)
            better = cand > best
            best[better], arg[better] = cand[better], src[better]
        back[i] = arg
        total = best + gain[i]
    path = np.empty(len(flat), np.int32)
    path[-1] = int(np.argmax(total))
    for i in range(len(flat) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return offsets[path]


def find_edges(slope, offsets):
    mid = len(offsets) // 2
    centre = np.abs(offsets) < 0.8
    with np.errstate(all="ignore"):
        base = np.nanmedian(np.where(centre, slope, np.nan), axis=1)
    base = np.where(np.isfinite(base), base, 0)
    steep = ~(np.abs(slope - base[:, None]) < EDGE_SLOPE)
    run = 3
    left = np.full(len(slope), np.nan)
    right = np.full(len(slope), np.nan)
    for i, row in enumerate(steep):
        hits = np.convolve(row, np.ones(run), "valid") == run
        a = np.nonzero(hits[mid:])[0]
        b = np.nonzero(hits[: mid - run + 1])[0]
        if len(a):
            left[i] = offsets[mid + a[0]]
        if len(b):
            right[i] = offsets[b[-1] + run - 1]
    return left, right


def fill(values, good):
    x = np.arange(len(values))
    if not good.any():
        raise ValueError("no usable elevation data along the road")
    return np.interp(x, x[good], values[good])


@dataclass
class Road:
    centre: np.ndarray
    left: np.ndarray
    right: np.ndarray
    heights: np.ndarray
    filled: np.ndarray
    start: float = 0.0
    top: tuple | None = None
    along: np.ndarray | None = None

    @property
    def width(self):
        return np.hypot(*(self.left - self.right).T)

    @property
    def s(self):
        if self.along is not None:
            return self.start + self.along
        return self.start + np.r_[0, np.cumsum(np.hypot(*np.diff(self.centre, axis=0).T))]

    def surface(self, fractions):
        t = np.linspace(0, 1, self.heights.shape[1])
        f = np.clip(np.asarray(fractions, float), 0, 1) * (len(t) - 1)
        i = np.minimum(f.astype(int), len(t) - 2)
        w = f - i
        return self.heights[:, i] * (1 - w) + self.heights[:, i + 1] * w

    def position(self, fractions):
        f = np.asarray(fractions, float)[None, :, None]
        return self.right[:, None] * (1 - f) + self.left[:, None] * f


def calm_surface(z, step, length=2.0, most=0.12):
    x = np.linspace(-0.5, 0.5, z.shape[1])
    middle = np.abs(x) < 0.26
    level = np.median(z[:, middle], axis=1)
    tilt = ((z - level[:, None])[:, middle] * x[middle]).sum(1) / (x[middle] ** 2).sum()
    base = gaussian_filter1d(level, length / step, mode="nearest")[:, None]
    base = base + gaussian_filter1d(tilt, 1.5 * length / step, mode="nearest")[:, None] * x
    return gaussian_filter1d(base + np.clip(z - base, -most, most), length / step, axis=0, mode="nearest")


def ease_jolts(z, step, limit=0.3, length=3.0, reach=2.0, speed=50 / 3.6):
    jolt = np.abs(np.gradient(np.gradient(z, step, axis=0), step, axis=0)) * speed**2 / 9.81
    rough = jolt[:, 2:-2].max(1) > limit
    near = maximum_filter1d(rough.astype(float), int(2 * reach / step) + 1)
    weight = gaussian_filter1d(near, 2 / step)[:, None]
    pad = int(5 * length / step)
    k = np.arange(1, pad + 1)[:, None]
    before = z[0] - (z[4] - z[0]) / 4 * k[::-1]
    after = z[-1] + (z[-1] - z[-5]) / 4 * k
    smooth = gaussian_filter1d(np.vstack([before, z, after]), length / step, axis=0)[pad:-pad]
    return np.where(weight > 0, z * (1 - weight) + smooth * weight, z)


def ease(path, first, last, sigma=2.5):
    out = path.copy()
    first, last = max(first, 1), min(last, len(path) - 1)
    out[first:last] = gaussian_filter1d(path, sigma, axis=0, mode="nearest")[first:last]
    return out


def bridge_edge(line, edge, start, end, straight=False):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    i, j = np.searchsorted(s, [start, end])
    lead = 8
    if i < lead or j + lead >= len(line):
        raise ValueError(f"{start}-{end} m is too close to the end of the road")
    a, b = edge[i], edge[j]
    reach = np.hypot(*(b - a))
    if straight:
        out = edge.copy()
        out[i : j + 1] = np.linspace(a, b, j - i + 1)
        return ease(ease(out, i - lead, i), j + 1, j + lead)
    ways = [(edge[i] - edge[i - lead]), (edge[j + lead] - edge[j])]
    p, q = (w / np.hypot(*w) * reach for w in ways)
    t = np.linspace(0, 1, 4 * (j - i) + 1)[:, None]
    curve = (2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * p + (3 * t**2 - 2 * t**3) * b + (t**3 - t**2) * q
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(curve, axis=0).T))]
    u = np.linspace(0, along[-1], j - i + 1)
    out = edge.copy()
    out[i : j + 1] = np.c_[np.interp(u, along, curve[:, 0]), np.interp(u, along, curve[:, 1])]
    return out


def crossing(at, way, edge, reach=12.0):
    p, d = edge[:-1], np.diff(edge, axis=0)
    cross = way[0] * d[:, 1] - way[1] * d[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((p[:, 0] - at[0]) * d[:, 1] - (p[:, 1] - at[1]) * d[:, 0]) / cross
        u = ((p[:, 0] - at[0]) * way[1] - (p[:, 1] - at[1]) * way[0]) / cross
    t = t[(u >= -1e-9) & (u <= 1 + 1e-9) & (t > 0) & (t < reach)]
    return at + way * t.min() if len(t) else np.full(2, np.nan)


def between(left, right):
    right = smooth_line(resample(right, STEP), 2)
    left = smooth_line(resample(left, STEP), 2)
    near = np.hypot(*(right[:, None] - left[None]).transpose(2, 0, 1)).argmin(1)
    near = np.maximum.accumulate(near)
    line = smooth_line(resample((right + left[near]) / 2, STEP), 5)
    n = left_normal(line)
    a = np.array([crossing(p, way, left) for p, way in zip(line, n)])
    b = np.array([crossing(p, -way, right) for p, way in zip(line, n)])
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if not ok[4:-4].all():
        raise ValueError("the drawn edges do not face each other")
    return line[ok], a[ok], b[ok]


def redraw_end(line, left, right, drawn, blend=10):
    centre, a, b = between(*drawn)
    i = int(np.hypot(*(line - centre[0]).T).argmin())
    keep = i - 1
    k = np.linspace(0, 1, blend)[:, None]
    k = k * k * (3 - 2 * k)
    for new, old in ((centre, line), (a, left), (b, right)):
        new[:blend] += (old[i] - new[0]) * (1 - k)
    return tuple(ease(np.vstack([old[:keep], new]), keep - 14, keep + 14, 4) for old, new in ((line, centre), (left, a), (right, b)))


def extract_road(dem, line, rounds=6, across=17, fixes=(), drawn=None):
    line = smooth_line(resample(np.asarray(line, float), STEP), 4)
    offsets = np.arange(-REACH, REACH + FINE / 2, FINE)
    for r in range(rounds):
        slope = lateral_slope(sections(dem, line, offsets))
        if r < 3:
            move = track_centre(np.abs(slope) < EDGE_SLOPE, offsets)
        else:
            a, b = find_edges(slope, offsets)
            good = np.isfinite(a) & np.isfinite(b) & (a - b > 1.8) & (a - b < 12)
            move = fill((a + b) / 2, good)
            move = median_filter(move, 9, mode="nearest")
        move = gaussian_filter1d(move, 4, mode="nearest")
        line = line + left_normal(line) * move[:, None]
        line = smooth_line(resample(line, STEP), 3)
    slope = lateral_slope(sections(dem, line, offsets))
    a, b = find_edges(slope, offsets)
    good = np.isfinite(a) & np.isfinite(b) & (a - b > 1.8) & (a - b < 14)
    a = gaussian_filter1d(median_filter(fill(a, good), 9, mode="nearest"), 3, mode="nearest")
    b = gaussian_filter1d(median_filter(fill(b, good), 9, mode="nearest"), 3, mode="nearest")
    n = left_normal(line)
    left, right = line + n * a[:, None], line + n * b[:, None]
    for side, start, end, straight in fixes:
        if side == "left":
            left = bridge_edge(line, left, start, end, straight)
        else:
            right = bridge_edge(line, right, start, end, straight)
    if drawn is not None:
        line, left, right = redraw_end(line, left, right, drawn)
        good = np.r_[good, np.ones(max(len(line) - len(good), 0), bool)][: len(line)]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    line = (left + right) / 2
    f = np.linspace(0, 1, across)
    inset = 0.15 / np.maximum(np.hypot(*(left - right).T), 1)
    g = inset[:, None] + (1 - 2 * inset[:, None]) * f
    e = right[:, :1] * (1 - g) + left[:, :1] * g
    m = right[:, 1:] * (1 - g) + left[:, 1:] * g
    z = dem.sample(e, m)
    missing = ~np.isfinite(z)
    for j in range(across):
        ok = ~missing[:, j]
        z[:, j] = fill(z[:, j], ok)
    z = ease_jolts(calm_surface(gaussian_filter1d(z, 1.0, axis=1, mode="nearest"), STEP), STEP)
    return Road(line, left, right, z, missing.any(1) | ~good, along=along)


def level(road, spots, reach=9.0, ramp=1.5):
    along = road.s
    step = np.gradient(along)
    for start, end, grade, *soft in spots:
        ramp, reach = soft[0] if soft else 1.5, soft[1] if len(soft) > 1 else 9.0
        fall = -np.gradient(road.heights.mean(axis=1), along)
        inside = np.clip(np.minimum(along - start, end - along) / ramp + 1, 0, 1)
        inside = inside * inside * (3 - 2 * inside)
        beside = np.clip(np.minimum(along - start + reach, end + reach - along) / ramp, 0, 1) * (1 - inside)
        change = inside * (grade - fall)
        change -= beside * (change * step).sum() / (beside * step).sum()
        road.heights -= np.cumsum(change * step)[:, None]
    return road


def calm(road, keep=(), length=7.0, tight=20.0, least=2.2):
    along = road.s
    step = float(np.median(np.diff(along)))
    way = np.gradient(road.centre, axis=0)
    turn = np.gradient(np.unwrap(np.arctan2(way[:, 1], way[:, 0]))) / np.maximum(np.hypot(*way.T), 1e-6)
    bend = np.abs(gaussian_filter1d(turn, 3.0 / step, mode="nearest"))
    weight = np.clip((1 / np.maximum(bend, 1e-6) - tight) / tight, 0, 1)
    for start, end in keep:
        weight[(along >= start) & (along <= end)] = 0
    weight = gaussian_filter1d(minimum_filter1d(weight, 2 * int(6.0 / step) + 1), 3.0 / step, mode="nearest")[:, None]

    def soft(line):
        once = gaussian_filter1d(line, length / step, axis=0, mode="nearest")
        return 2 * once - gaussian_filter1d(once, length / step, axis=0, mode="nearest")

    left, right = (edge + weight * (soft(edge) - edge) for edge in (road.left, road.right))
    narrow = np.hypot(*(left - right).T) < least
    left[narrow], right[narrow] = road.left[narrow], road.right[narrow]
    across = (road.left - road.right) / road.width[:, None]
    f = np.linspace(0, 1, road.heights.shape[1])
    old = f * road.width[:, None]
    new = ((right - road.right) * across).sum(1)[:, None] + f * np.hypot(*(left - right).T)[:, None]
    heights = np.empty_like(road.heights)
    for i in range(len(heights)):
        z = np.interp(new[i], old[i], road.heights[i])
        low, high = new[i] < old[i, 0], new[i] > old[i, -1]
        z[low] = road.heights[i, 0] + (new[i, low] - old[i, 0]) * (road.heights[i, 1] - road.heights[i, 0]) / (old[i, 1] - old[i, 0])
        z[high] = road.heights[i, -1] + (new[i, high] - old[i, -1]) * (road.heights[i, -1] - road.heights[i, -2]) / (old[i, -1] - old[i, -2])
        heights[i] = z
    return Road((left + right) / 2, left, right, heights, road.filled, road.start, road.top, None if road.along is None else road.along)


def eased(road, spans, length=5.0, ramp=3.0):
    if not spans:
        return road
    along = road.s
    step = float(np.median(np.diff(along)))
    edges = {"left": road.left.copy(), "right": road.right.copy()}
    for side, start, end in spans:
        edge = edges[side]
        once = gaussian_filter1d(edge, length / step, axis=0, mode="nearest")
        soft = 2 * once - gaussian_filter1d(once, length / step, axis=0, mode="nearest")
        w = np.clip(np.minimum(along - start, end - along) / ramp, 0, 1)
        w = (w * w * (3 - 2 * w))[:, None]
        edges[side] = edge + w * (soft - edge)
    left, right = edges["left"], edges["right"]
    across = (road.left - road.right) / road.width[:, None]
    f = np.linspace(0, 1, road.heights.shape[1])
    old = f * road.width[:, None]
    new = ((right - road.right) * across).sum(1)[:, None] + f * np.hypot(*(left - right).T)[:, None]
    heights = road.heights.copy()
    for i in np.flatnonzero(np.abs(new - old).max(1) > 1e-6):
        z = np.interp(new[i], old[i], road.heights[i])
        low, high = new[i] < old[i, 0], new[i] > old[i, -1]
        z[low] = road.heights[i, 0] + (new[i, low] - old[i, 0]) * (road.heights[i, 1] - road.heights[i, 0]) / (old[i, 1] - old[i, 0])
        z[high] = road.heights[i, -1] + (new[i, high] - old[i, -1]) * (road.heights[i, -1] - road.heights[i, -2]) / (old[i, -1] - old[i, -2])
        heights[i] = z
    return Road((left + right) / 2, left, right, heights, road.filled, road.start, road.top, None if road.along is None else road.along)


def inset(road, spans, ramp=4.0):
    if not spans:
        return road
    along = road.s
    across = (road.left - road.right) / road.width[:, None]
    move = {"left": np.zeros(len(along)), "right": np.zeros(len(along))}
    for side, start, end, amount, *soft in spans:
        w = np.clip(np.minimum(along - start, end - along) / (soft[0] if soft else ramp), 0, 1)
        move[side] = np.maximum(move[side], amount * w * w * (3 - 2 * w))
    spare = np.maximum(road.width - 2.2, 0) / np.maximum(move["left"] + move["right"], 1e-9)
    move = {side: m * np.minimum(spare, 1) for side, m in move.items()}
    left, right = road.left - across * move["left"][:, None], road.right + across * move["right"][:, None]
    f = np.linspace(0, 1, road.heights.shape[1])
    old = f * road.width[:, None]
    new = move["right"][:, None] + f * (road.width - move["left"] - move["right"])[:, None]
    heights = road.heights.copy()
    for i in np.flatnonzero(move["left"] + move["right"] > 1e-9):
        heights[i] = np.interp(new[i], old[i], road.heights[i])
    return Road((left + right) / 2, left, right, heights, road.filled, road.start, road.top, None if road.along is None else road.along)


def fanned(road, spans, ramp=10.0, rounds=800):
    if not spans:
        return road
    heights, along = road.heights.copy(), road.s
    f = np.linspace(0, 1, heights.shape[1])
    for side, start, end, *given in spans:
        wide = given[0] if given else 6.0
        k = np.flatnonzero((along >= start) & (along <= end))
        flat, z = road.position(f)[k], heights[k]
        inner = (f if side == "right" else 1 - f)[None] * road.width[k][:, None]
        a = np.clip(np.minimum(along[k] - start, end - along[k]) / ramp, 0, 1)
        b = np.clip((wide - inner) / (0.5 * wide), 0, 1)
        rate = (a * a * (3 - 2 * a))[:, None] * b * b * (3 - 2 * b)
        ahead = 1 / np.maximum(np.hypot(*(flat[1:] - flat[:-1]).transpose(2, 0, 1)), 0.08) ** 2
        beside = 1 / np.maximum(np.hypot(*(flat[:, 1:] - flat[:, :-1]).transpose(2, 0, 1)), 0.08) ** 2
        weight = np.zeros_like(z)
        weight[1:] += ahead
        weight[:-1] += ahead
        weight[:, 1:] += beside
        weight[:, :-1] += beside
        for _ in range(rounds):
            near = np.zeros_like(z)
            near[1:] += ahead * z[:-1]
            near[:-1] += ahead * z[1:]
            near[:, 1:] += beside * z[:, :-1]
            near[:, :-1] += beside * z[:, 1:]
            z = z + rate * (near / weight - z)
        heights[k] = z
    return Road(road.centre, road.left, road.right, heights, road.filled, road.start, road.top, road.along)


def flipped(road):
    flat = road.position(np.linspace(0, 1, road.heights.shape[1]))
    a, b, c, d = flat[:-1, :-1], flat[1:, :-1], flat[1:, 1:], flat[:-1, 1:]
    out = np.zeros(a.shape[:2], bool)
    for x, y, z in ((a, b, c), (a, c, d)):
        out |= (y[..., 0] - x[..., 0]) * (z[..., 1] - x[..., 1]) - (y[..., 1] - x[..., 1]) * (z[..., 0] - x[..., 0]) <= 0
    return {"right": out[:, 0], "left": out[:, -1], "any": out.any(1)}


def unfolded(road, most=60):
    edges = {"left": road.left.copy(), "right": road.right.copy()}

    def made(**changed):
        left, right = ({**edges, **changed}[name] for name in ("left", "right"))
        return Road((left + right) / 2, left, right, road.heights, road.filled, road.start, road.top, road.s - road.start)

    for side in ("left", "right"):
        while True:
            bad = np.flatnonzero(flipped(made())[side])
            if not len(bad):
                break
            first, last = bad[0], bad[bad < bad[0] + most][-1] + 1
            for grow in range(most):
                a, b = max(first - grow, 0), min(last + grow, len(road.s) - 1)
                trial = edges[side].copy()
                trial[a + 1 : b] = np.linspace(trial[a], trial[b], b - a + 1)[1:-1]
                if not flipped(made(**{side: trial}))["any"][max(a - 1, 0) : b + 1].any():
                    break
            else:
                raise ValueError(f"the {side} edge stays folded near {road.s[first]:.0f} m")
            edges[side] = trial
    return made()
