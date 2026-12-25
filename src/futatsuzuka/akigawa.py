from dataclasses import replace
from pathlib import Path

import numpy as np

from . import fetch, survey
from .source import chained, load_map

PIECES = (26575911, 1079146891, 1079146890, 146173010, 1079146945, 1079146946, 26575912, 844771271)
LONG = 3140.0
GAPS = ((2010.0, 2038.0),)
SHEETS = ("09KC8678", "09KC8679", *fetch.MORE_ON_ROAD)
STORE_SIGNAL = 2984.0


def route(cache):
    line = chained(*load_map(Path(cache) / "osm_akigawa.json"), PIECES)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    q = np.arange(0, LONG, 2.0)
    return np.c_[np.interp(q, s, line[:, 0]), np.interp(q, s, line[:, 1])]


def measured(cache, marks):
    return survey.measured(Path(cache), route(cache), marks, SHEETS, "akigawa_", GAPS)


def between(road, start, end):
    keep = (road.s >= start) & (road.s <= end)
    return replace(road, centre=road.centre[keep], left=road.left[keep], right=road.right[keep], heights=road.heights[keep], filled=road.filled[keep], along=road.s[keep])
