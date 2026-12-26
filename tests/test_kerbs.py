import csv

import numpy as np
import pytest
from scipy.spatial import cKDTree

from futatsuzuka import footpath

LOW = 0.055
START = 9.8
OPEN = [(1846, 1851), (1859, 1864), (1977, 1986), (2140, 2147), (2157, 2164), (2372, 2381), (2396, 2404)]


def rows(name):
    with open(f"data/circuit/{name}.csv", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def lowered(side):
    line = np.array([[float(r["centre_east"]), float(r["centre_north"])] for r in rows("lanes")])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    along = np.arange(0, run[-1], 0.1)
    tree = cKDTree(np.c_[np.interp(along, run, line[:, 0]), np.interp(along, run, line[:, 1])])
    low = np.zeros(len(along), bool)
    for row in rows("paved"):
        if row["kind"].startswith("kerbwalk") and row["name"].startswith(f"walk_{side[0]}"):
            ring, count = footpath.rims([[float(v) for v in p.split(":")] for p in row["points"].split(";")])
            gap, near = tree.query(ring[:count, :2])
            at = along[near]
            for k in range(count - 1):
                if ring[k : k + 2, 2].max() < LOW and gap[k : k + 2].max() < 5.5:
                    low |= (along >= at[k : k + 2].min()) & (along <= at[k : k + 2].max())
    return along, low


@pytest.mark.parametrize("side", ["left", "right"])
def test_kerbs_stay_high_in_front_of_hedges(side):
    along, low = lowered(side)
    for row in rows("roadside"):
        if row["kind"] == "hedge" and row["side"] == side:
            here = (along >= float(row["start"]) + START) & (along <= float(row["end"]) + START)
            assert low[here].sum() * 0.1 <= 1.0, row


def test_kerbs_south_of_the_pass_drop_only_at_crossings_and_side_roads():
    along, low = lowered("left")
    inside = np.any([(along >= a) & (along <= b) for a, b in OPEN], axis=0)
    here = (along > 1690) & (along < 2820)
    assert not (low & here & ~inside).any()
    for spot in (1981, 2376):
        assert low[np.abs(along - spot) < 1].all()


def test_no_tree_or_fence_stands_in_a_lowered_place():
    line = np.array([[float(r["centre_east"]), float(r["centre_north"])] for r in rows("lanes")])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    along = np.arange(0, run[-1], 0.1)
    spots = np.c_[np.interp(along, run, line[:, 0]), np.interp(along, run, line[:, 1])]
    tree = cKDTree(spots)
    low = {side: lowered(side)[1] for side in ("left", "right")}
    points = [(row["evidence"], [(float(row["east"]), float(row["north"]))]) for row in rows("trees")]
    for row in rows("structures"):
        if row["kind"] == "pickets" and "植栽帯の後ろの柵" in row["evidence"]:
            ring = np.array([[float(v) for v in p.split(":")[:2]] for p in row["points"].split(";")])
            points.append((row["evidence"], ring[1:-1]))
    for name, group in points:
        for spot in group:
            gap, k = tree.query(spot)
            if gap > 6.5 or not 0 < k < len(along) - 1:
                continue
            ahead, across = spots[k + 1] - spots[k - 1], np.asarray(spot) - spots[k]
            side = "left" if ahead[0] * across[1] - ahead[1] * across[0] > 0 else "right"
            assert not low[side][k], (name, side, round(along[k], 1))
