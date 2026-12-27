from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import forest, land, structures
from futatsuzuka.branch import BRANCHES, homes
from futatsuzuka.grid import ORIGIN
from futatsuzuka.mesh import inside_polygon

DATA = Path(__file__).parents[1] / "data"
KINDS = ("block", "hip", "house", "store", "premises", "office", "civic", "shopfront")
SHARED = 4.0
STEP = 0.25


def houses():
    return [(f"{table}:{k + 2}", thing.points[:, :2], thing.base, thing.points[:, -1].max() if thing.points.shape[1] > 2 else np.inf) for table in BRANCHES for k, thing in enumerate(structures.load(DATA / table / "structures.csv")) if thing.kind in KINDS and len(thing.points) > 2]


def shared(a, b):
    lo, hi = np.maximum(a.min(0), b.min(0)), np.minimum(a.max(0), b.max(0))
    if (hi - lo < STEP).any():
        return 0.0
    x, y = np.meshgrid(np.arange(lo[0], hi[0], STEP), np.arange(lo[1], hi[1], STEP))
    spots = np.c_[x.ravel(), y.ravel()]
    return float((inside_polygon(spots, a) & inside_polygon(spots, b)).sum()) * STEP**2


def test_no_house_stands_inside_another():
    found = [(p, q, round(area, 1)) for (p, a, low, top), (q, b, under, over) in combinations(houses(), 2) if min(top, over) - max(low, under) > 0.5 and (area := shared(a, b)) > SHARED]
    assert found == []


def test_no_tree_grows_out_of_a_house():
    for name in BRANCHES:
        spots = forest.load(DATA / name / "trees.csv")[0]
        kept = forest.off(np.c_[spots[:, :2], np.zeros(len(spots))], homes(), 1.0)[:, :2]
        for _, ring, *_ in houses():
            assert not inside_polygon(kept, ring + ORIGIN).any()


@pytest.mark.parametrize("name", ["akigawa", "circuit"])
def test_no_wall_or_fence_runs_through_a_house(name):
    things = structures.load(DATA / name / "structures.csv")
    homes = [thing for thing in things if thing.kind in ("block", "hip", "house", "premises", "garage") and len(thing.points) > 3]
    for wall in things:
        if wall.kind not in ("garden", "pickets", "net", "rail", "parting") or len(wall.points) < 2:
            continue
        line = land.dense_edge(np.c_[wall.points[:, :2], np.zeros(len(wall.points))], 0.1)[:, :2]
        for home in homes:
            ring = home.points[:, :2]
            middle = ring.mean(0)
            inner = middle + (ring - middle) * 0.96
            assert inside_polygon(line, inner).sum() <= 3, (wall.kind, wall.points[0], home.points[0])
