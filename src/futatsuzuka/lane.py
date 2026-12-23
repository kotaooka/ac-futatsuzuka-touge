import numpy as np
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
