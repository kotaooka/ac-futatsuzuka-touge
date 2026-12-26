from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from .ailine import on_road, resampled, spline, travel
from .grid import ORIGIN

ROOM = 2.5
GRIP = 0.8
BRAKE = 5.0
INNER = 0.55
CLEAR = 1.7
SHARE = 0.5


def paint_on(road, paint):
    i = cKDTree(paint).query(road.centre)[1]
    line = gaussian_filter1d(paint[i], 4.0, axis=0, mode="nearest")
    across = road.left - road.right
    f = ((line - road.right) * across).sum(1) / (across**2).sum(1)
    return road.right + np.clip(f, 0.3, 0.7)[:, None] * across


def lanes(road, paint):
    middle = paint_on(road, paint)
    return tuple(cleared(gaussian_filter1d(edge * (1 - INNER) + middle * INNER, 8.0, axis=0, mode="nearest"), middle, edge) for edge in (road.left, road.right))


def cleared(line, middle, edge):
    out = edge - middle
    wide = np.hypot(*out.T)
    out = out / wide[:, None]
    short = np.minimum(CLEAR, SHARE * wide) - ((line - middle) * out).sum(1)
    push = gaussian_filter1d(maximum_filter1d(np.maximum(short, 0), 33, mode="nearest"), 8.0, mode="nearest")
    return line + push[:, None] * out


def share(road, paint, sign):
    line = lanes(road, paint)[0 if sign > 0 else 1][::sign]
    _, right, left, _ = travel(road, sign)
    across = left - right
    return ((line - right) * across).sum(1) / (across**2).sum(1)


def fast_lane(road, paint, layout, origin=ORIGIN):
    sign = layout["sign"]
    s, line, up = on_road(road, sign, share(road, paint, sign), origin)
    a, b = (int(np.clip(np.searchsorted(s, sign * layout[k]), 0, len(s) - 1)) for k in ("first", "stop"))
    position, up = resampled(line[a : b + 1], up[a : b + 1])
    return spline(position, np.full((len(position), 2), ROOM), up, grip=GRIP, brake=BRAKE)


def along(road, paint, sign, first, last, origin):
    s, line, up = on_road(road, sign, share(road, paint, sign), origin)
    a, b = (int(np.clip(np.searchsorted(s, sign * x), 0, len(s) - 1)) for x in (first, last))
    return line[a : b + 1], up[a : b + 1]


def bridged(a, b, reach=0.55, step=0.5, reach_back=6):
    start, end = a[-1], b[0]
    out, into = (v / np.linalg.norm(v) for v in (a[-1] - a[-reach_back], b[reach_back - 1] - b[0]))
    pull = reach * max(np.linalg.norm(end - start), 5.0)
    knots = np.stack([start, start + out * pull, end - into * pull, end])
    t = np.linspace(0, 1, max(int(3 * pull / step), 8))[1:-1, None]
    return (1 - t) ** 3 * knots[0] + 3 * (1 - t) ** 2 * t * knots[1] + 3 * (1 - t) * t**2 * knots[2] + t**3 * knots[3]


def grounded(flat, ground, origin):
    z = np.asarray(ground.sample(flat[:, 0] + origin[0], -flat[:, 2] + origin[1]), float)
    out = flat.copy()
    out[:, 1] = gaussian_filter1d(np.where(np.isfinite(z), z, flat[:, 1]), 2.0, mode="nearest")
    return out


def through(knots, ground, origin, step=0.5):
    knots = np.array(knots, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(knots, axis=0).T))]
    line = CubicSpline(s, knots)(np.arange(0, s[-1], step))
    return grounded(np.c_[line[:, 0], np.zeros(len(line)), -line[:, 1]], ground, origin), np.tile([0.0, 1.0, 0.0], (len(line), 1))


def tour(home, linked, looped, layout, ground, origin=ORIGIN):
    roads = {"home": home, "far": linked, "loop": looped}
    legs = [through(leg[1], ground, origin) if leg[0] == "yard" else along(*roads[leg[0]], *leg[1:], origin) for leg in layout["tour"]]
    position, up = [legs[0][0]], [legs[0][1]]
    for (before, _), (after, lift) in pairwise(legs):
        joint = grounded(bridged(before, after), ground, origin)
        ends = np.array([before[-1, 1], after[0, 1]])
        ramp = np.linspace(0, 1, len(joint))
        off = ends - joint[[0, -1], 1]
        joint[:, 1] += off[0] * np.clip(1 - 4 * ramp, 0, 1) + off[1] * np.clip(4 * ramp - 3, 0, 1)
        position += [joint, after]
        up += [np.tile([0.0, 1.0, 0.0], (len(joint), 1)), lift]
    halt = legs[layout["halt"]][0][-1] if "halt" in layout else None
    position, up = resampled(np.concatenate(position), np.concatenate(up))
    rest = () if halt is None else np.arange(5) + np.linalg.norm(position - halt, axis=1).argmin() - 4
    return spline(position, np.full((len(position), 2), ROOM), up, grip=GRIP, brake=BRAKE, rest=rest)
