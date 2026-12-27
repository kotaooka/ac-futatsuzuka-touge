from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import fetch, survey
from .divide import Side
from .grid import ORIGIN
from .source import chained, load_map

PIECES = (26575911, 1079146891, 1079146890, 146173010, 1079146945, 1079146946, 26575912, 844771271)
LONG = 3140.0
GAPS = ((2010.0, 2038.0),)
SHEETS = ("09KC8678", "09KC8679", *fetch.MORE_ON_ROAD)
AREA = (-1966, -1662, 434, 938)
END = 3080.0
MOUTH = ((-27.94, 529.84), (-31.1, 542.55))
CORNER = ((-1290.46, -1540.0), (-1293.73, -1547.9))
BORDER = (
    (-1966, 1300), (-62, 1300), (-62, 600), (-42, 558), MOUTH[1], MOUTH[0], (-36, 505), (-75, 440), (-120, 340),
    (-150, 200), (-190, 0), (-200, -100), (-170, -300), (-150, -862), (-150, -1340), (-1000, -1340), (-1240, -1440),
    (-1268, -1500), (-1288.2, -1534.5), *CORNER, (-1310, -2100), (-1966, -2100),
)
SURVEYED = ((-1564, -1655), (-1166.5, -1655), (-1166.5, -1461.6), (434, -1461.6), (434, 938), (-1564, 938))
BLEND = 14.0


def route(cache):
    line = chained(*load_map(Path(cache) / "osm_akigawa.json"), PIECES)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    q = np.arange(0, LONG, 2.0)
    return np.c_[np.interp(q, s, line[:, 0]), np.interp(q, s, line[:, 1])]


def measured(cache, marks):
    return survey.measured(Path(cache), route(cache), marks, SHEETS, "akigawa_", GAPS)


def side(within, origin=ORIGIN):
    return Side(np.array(BORDER, float) + origin, within)


def eased(line, s, first, blend=BLEND):
    share = np.clip(1 - (s - s[0]) / blend, 0, 1)
    share = share * share * (3 - 2 * share)
    return line + (np.asarray(first) - line[0]) * share[:, None]


def fitted(road, dem, origin=ORIGIN):
    left, right = (np.array(spot) + origin for spot in MOUTH)
    middle = (left + right) / 2
    near = road.s < 60
    start = road.s[near][cKDTree(road.centre[near]).query(middle)[1]]
    keep = (road.s >= start) & (road.s <= END)
    s = road.s[keep]
    a, b = eased(road.left[keep], s, left), eased(road.right[keep], s, right)
    made = replace(road, centre=(a + b) / 2, left=a, right=b, heights=road.heights[keep], filled=road.filled[keep], along=s)
    spots = made.position(np.linspace(0, 1, made.heights.shape[1]))
    z = dem.sample(spots[..., 0].ravel(), spots[..., 1].ravel()).reshape(made.heights.shape)
    share = np.clip(1 - (s - s[0]) / 8.0, 0, 1)[:, None]
    share = share * share * (3 - 2 * share)
    return replace(made, heights=np.where(np.isfinite(z), made.heights * (1 - share) + z * share, made.heights))


FRESH = {"yellow": "yellow_deep"} | {f"wall_{name}": f"wall_{name}_fresh" for name in ("mortar", "cream", "light", "greige", "timber")}


def repainted(materials):
    for material in materials:
        if material.name in FRESH:
            material.textures = material.textures | {"txDiffuse": f"{FRESH[material.name]}.dds"}
    return materials
