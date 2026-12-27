import csv

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from .road import (
    STEP,
    Road,
    calm_surface,
    ease_jolts,
    fill,
    left_normal,
    resample,
)

CELL = 0.1
REACH = 10.0
BLOCK = 5
SHOULDER = 0.4
SEEN = 150.0
NEAREST, FARTHEST = 2.4, 6.6


def frame(line):
    centre = gaussian_filter1d(line, 20, axis=0, mode="nearest")
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    way = left_normal(centre)
    q = np.arange(0, s[-1], CELL)
    offsets = np.arange(REACH, -REACH - CELL / 2, -CELL)
    middle = np.c_[np.interp(q, s, centre[:, 0]), np.interp(q, s, centre[:, 1])]
    side = np.c_[np.interp(q, s, way[:, 0]), np.interp(q, s, way[:, 1])]
    side /= np.hypot(*side.T)[:, None]
    return q, offsets, middle, side


def shine(points, offsets, middle, side):
    gap, i = cKDTree(middle).query(points[:, :2], distance_upper_bound=REACH + 2)
    keep = np.isfinite(gap)
    points, i = points[keep], i[keep]
    off = ((points[:, :2] - middle[i]) * side[i]).sum(1)
    keep = np.abs(off) < REACH
    row = np.round((REACH - off[keep]) / CELL).astype(int).clip(0, len(offsets) - 1)
    total, count = np.zeros((2, len(offsets), len(middle)))
    np.add.at(total, (row, i[keep]), points[keep, 3])
    np.add.at(count, (row, i[keep]), 1)
    return gaussian_filter(total, (0.8, 3)) / np.maximum(gaussian_filter(count, (0.8, 3)), 1e-4)


def trace(cost, jump, bend):
    n, m = cost.shape
    total, back = cost[:, 0].copy(), np.zeros((n, m), int)
    rows = np.arange(n)
    for i in range(1, m):
        best, arg = total.copy(), rows.copy()
        for k in range(-jump, jump + 1):
            near = rows + k
            ok = (near >= 0) & (near < n)
            value = np.where(ok, total[near.clip(0, n - 1)] + bend * abs(k), np.inf)
            better = value < best
            best[better], arg[better] = value[better], near[better]
        total, back[:, i] = best + cost[:, i], arg
    path = np.zeros(m, int)
    path[-1] = total.argmin()
    for i in range(m - 1, 0, -1):
        path[i - 1] = back[path[i], i]
    return path


def shrunk(strip):
    n = strip.shape[1] // BLOCK
    return strip[:, : n * BLOCK].reshape(len(strip), n, BLOCK).mean(2)


def raised(strip, k):
    return strip - 0.5 * (np.roll(strip, k, 0) + np.roll(strip, -k, 0))


def traced(offsets, look, bright, height):
    light = shrunk(np.asarray(look, float).mean(2))
    yellow = shrunk(np.asarray(look[..., 0], float) - look[..., 2]) / np.maximum(light, 20)
    bright, height = shrunk(bright), shrunk(height)
    seen = bright > SEEN
    inner = np.where(seen & (np.abs(offsets) < 3)[:, None], bright, np.nan)
    known = np.isfinite(inner).any(0)
    usual = np.full(inner.shape[1], np.nan)
    usual[known] = np.nanmedian(inner[:, known], axis=0)
    usual = gaussian_filter1d(fill(usual, known), 10)
    ratio = np.where(seen, bright / usual, 1.0)
    paint = np.where((np.abs(offsets) < 3.2)[:, None], raised(ratio, 4), -1)
    cost = -np.clip(paint, -0.2, 0.8) - 2 * np.clip(raised(yellow, 5), -0.1, 0.3) + 0.003 * np.abs(offsets)[:, None]
    middle = gaussian_filter1d(offsets[trace(cost, 1, 0.1)], 6)
    fall = np.gradient(gaussian_filter1d(height, 1.5, axis=0), -CELL, axis=0)
    columns = np.arange(len(middle))
    base = np.array([np.median(fall[max(k - 20, 0) : k + 20, i]) for i, k in enumerate(np.round((REACH - middle) / CELL).astype(int))])
    steep = np.abs(fall - base)
    out = []
    for sign in (1, -1):
        reach = np.arange(NEAREST, FARTHEST, CELL)

        def mean(strip, extra, reach=reach, sign=sign):
            rows = [np.round((REACH - middle[None] - sign * (reach[:, None] + e)) / CELL).astype(int).clip(0, len(offsets) - 1) for e in extra]
            return np.mean([strip[row, columns] for row in rows], 0)

        inside, outside = mean(ratio, (-0.2, -0.4, -0.6, -0.8)), mean(ratio, (0.1, 0.3, 0.5))
        sure = mean(seen.astype(float), (-0.4, -0.2, 0.2, 0.4))
        score = sure * np.clip(outside - inside, -0.3, 1.2) - 0.8 * sure * np.clip(inside - 1.25, 0, 1)
        score += 1.2 * np.clip(mean(steep, (0.1, 0.3, 0.5)), 0, 0.5) - 1.5 * np.clip(mean(steep, (-0.3, -0.6, -0.9)), 0, 0.5)
        far = reach[trace(-score + 0.02 * reach[:, None], 1, 0.25)]
        out.append(middle + sign * gaussian_filter1d(median_filter(far, 9, mode="nearest"), 3))
    return middle, *out


def load_marks(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            out.setdefault(row["line"], []).append((float(row["s"]), float(row["offset"])))
    return {name: np.array(sorted(rows)) for name, rows in out.items()}


def straightened(line):
    middle = gaussian_filter1d(line, 8, axis=0, mode="nearest")
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(middle, axis=0).T))]
    q = np.arange(0, s[-1], CELL)
    middle = gaussian_filter1d(np.c_[np.interp(q, s, middle[:, 0]), np.interp(q, s, middle[:, 1])], 10, axis=0, mode="nearest")
    return q, middle, left_normal(middle)


def drawn(line, marks, soft=4.0):
    q, middle, side = straightened(line)
    out = {}
    for name, rows in marks.items():
        at = np.clip(q, rows[0, 0], rows[-1, 0])
        out[name] = middle + side * gaussian_filter1d(PchipInterpolator(*rows.T)(at), soft / CELL, mode="nearest")[:, None]
    return out


def widened(lines, shoulder=SHOULDER):
    across = lines["left"] - lines["right"]
    across /= np.hypot(*across.T)[:, None]
    return lines.get("left_edge", lines["left"] + across * shoulder), lines.get("right_edge", lines["right"] - across * shoulder)


def laid(dem, left, right, across=17, gaps=()):
    middle = resample((left + right) / 2, STEP)
    given = np.r_[0, np.cumsum(np.hypot(*np.diff((left + right) / 2, axis=0).T))]
    along = np.linspace(0, given[-1], len(middle))
    left, right = (np.c_[np.interp(along, given, edge[:, 0]), np.interp(along, given, edge[:, 1])] for edge in (left, right))
    f = np.linspace(0, 1, across)[None, :, None]
    spots = right[:, None] * (1 - f) + left[:, None] * f
    z = dem.sample(spots[..., 0].ravel(), spots[..., 1].ravel()).reshape(spots.shape[:2])
    for start, end in gaps:
        z[(along > start) & (along < end)] = np.nan
    missing = ~np.isfinite(z)
    for j in range(across):
        z[:, j] = fill(z[:, j], ~missing[:, j])
    z = ease_jolts(calm_surface(gaussian_filter1d(z, 1.0, axis=1, mode="nearest"), STEP), STEP)
    return Road((left + right) / 2, left, right, z, missing.any(1))
