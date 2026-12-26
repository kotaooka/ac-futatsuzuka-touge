import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from . import edges, fetch, survey
from .akigawa import CORNER, eased
from .divide import Side
from .grid import ORIGIN

SHEETS = ("09KC9645", *fetch.ROUND_ON_ROAD)
AREA = (-1366, -1862, 634, -262)
BEGIN = CORNER
FINISH = ((32.65, -580.09), (41.96, -577.75))
GAPS = ((400.5, 447.5), (1504.0, 1538.5))
BORDER = (
    BEGIN[1], BEGIN[0], (-1288.2, -1534.5), (-1268, -1500), (-1240, -1440), (-1000, -1340), (-150, -1340), (-150, -862),
    (-110, -720), (-62, -645), (-28, -596), (-4, -584), (24, -575), (29.5, -579), FINISH[0], FINISH[1], (60, -585), (110, -645), (200, -645),
    (900, -645), (900, -2100), (-1310, -2100),
)
SURVEYED = ((-1560, -1760), (-1560, -1461), (40, -1461), (40, -862), (-360, -862), (-360, -260), (440, -260), (440, -1760))
SEAMS = (((29.5, -579), *FINISH, (46.0, -579.4)),)
SHOULDER = 0.4
APPROACH = ((-1440, -1391), (-1424, -1421), (-1404, -1455), (-1373, -1489), (-1341, -1514), (-1311, -1535.5))


def load(path, step=0.25, origin=ORIGIN):
    with open(path, encoding="utf-8", newline="") as file:
        rows = np.array([[float(v) for name, v in row.items() if name != "evidence"] for row in csv.DictReader(file)])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(rows[:, :2], axis=0).T))]
    made = CubicSpline(s, rows)(np.arange(0, s[-1], step))
    return {name: made[:, 2 * k : 2 * k + 2] + origin for k, name in enumerate(("centre", "left", "right"))}


def painted(line, inset=SHOULDER):
    across = line["left"] - line["right"]
    across /= np.hypot(*across.T)[:, None]
    return {"centre": line["centre"], "left": line["left"] - across * inset, "right": line["right"] + across * inset}


def measured(cache, table):
    line = load(table)
    dem = survey.mosaic(Path(cache) / "grd25", *survey.box(line["centre"]))
    return edges.laid(dem, line["left"], line["right"], gaps=GAPS), painted(line), dem


def path(road, origin=ORIGIN):
    return np.r_[np.array(APPROACH, float) + origin, road.centre[::5]]


def side(within, origin=ORIGIN):
    return Side(np.array(BORDER, float) + origin, within)


def fitted(road, dem, beyond=None, origin=ORIGIN):
    ends = [[np.array(spot) + origin for spot in pair] for pair in (BEGIN, FINISH)]
    first, last = (cKDTree(road.centre).query(np.mean(pair, axis=0))[1] for pair in ends)
    keep = slice(first, last + 1)
    s = road.s[keep]
    a, b = (eased(eased(line[keep], s, ends[0][k])[::-1], -s[::-1], ends[1][k])[::-1] for k, line in enumerate((road.left, road.right)))
    made = replace(road, centre=(a + b) / 2, left=a, right=b, heights=road.heights[keep], filled=road.filled[keep], along=s - s[0])
    spots = made.position(np.linspace(0, 1, made.heights.shape[1]))
    here, there = (ground.sample(spots[..., 0].ravel(), spots[..., 1].ravel()).reshape(made.heights.shape) for ground in (dem, beyond or dem))
    z = np.where((s - s[0] < (s[-1] - s[0]) / 2)[:, None], here, there)
    share = np.clip(1 - np.minimum(s - s[0], s[-1] - s) / 8.0, 0, 1)[:, None]
    share = share * share * (3 - 2 * share)
    return replace(made, heights=np.where(np.isfinite(z), made.heights * (1 - share) + z * share, made.heights))
