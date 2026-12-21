import io

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

from futatsuzuka import drawn, land
from futatsuzuka.grid import Raster
from futatsuzuka.mesh import inside_polygon


class Slope:
    def sample(self, east, north, order=1):
        return 200 + 0.05 * np.asarray(east) + 0.02 * np.asarray(north)


KNOTS = np.array([[0, 0, 9.0], [40, 5, 9.0], [90, 30, 8.0]])


def test_elevation_tiles_follow_the_published_formula():
    image = Image.fromarray(np.array([[[1, 2, 3], [255, 255, 246], [128, 0, 0]]], np.uint8))
    data = io.BytesIO()
    image.save(data, "PNG")
    got = land.decoded(data.getvalue())[0]
    assert got[0] == pytest.approx(660.51) and got[1] == pytest.approx(-0.1) and np.isnan(got[2])


def test_the_second_height_map_fills_the_holes_of_the_first():
    first = Raster(np.array([[1.0, 1.0, np.nan]] * 3, np.float32), 0.0, 3.0, 1.0)
    second = Raster(np.full((5, 5), 7.0, np.float32), -1.0, 4.0, 1.0)
    got = land.Layered(first, second).sample(np.array([0.9, 2.5]), np.array([1.4, 1.4]))
    assert got.tolist() == [1.0, 7.0]


def test_a_side_road_lies_just_above_the_ground():
    out, _, _ = land.road_parts(KNOTS, Slope(), (0, 0))
    p = out["lane"][0][0]
    gap = p[:, 1] - Slope().sample(p[:, 0], -p[:, 2])
    assert gap.min() > -0.06 and gap.max() < 0.12
    assert (out["lane"][0][2][:, 1] > 0.9).all()


def test_the_ground_runs_under_a_side_road_and_meets_its_edge():
    shape = land.outline("road", KNOTS, (0, 0))
    spots = np.random.default_rng(1).uniform([-10, -20], [100, 50], (3000, 2))
    before = np.c_[spots, Slope().sample(*spots.T)]
    lane = drawn.Floor(land.lanes([("side", "road", KNOTS)], Slope(), (0, 0)), None, (0, 0))
    before[:, 2] += 2.0
    after = land.sunk(before, [shape], lane)
    top = lane.sample(*spots.T)
    under, gap = inside_polygon(spots, shape), cKDTree(land.ringed(shape, 0.1)).query(spots)[0]
    deep = under & (gap > 0.3) & np.isfinite(top)
    assert (top[deep] - after[deep, 2]) == pytest.approx(land.SUNK, abs=0.01)
    beside = ~under & (gap < 0.3)
    assert beside.any() and (np.abs(after[beside, 2] - Slope().sample(*spots[beside].T)) < 0.15).all()
    assert (after[gap > 7, 2] == before[gap > 7, 2]).all()


def test_a_yard_covers_its_whole_outline():
    ring = np.array([[0, 0], [30, 0], [30, 20], [15, 8], [0, 20]], float)
    p, _, normal, tris = land.lot_parts(ring, Slope(), (0, 0))
    a, b, c = (p[tris[:, k]][:, [0, 2]] for k in range(3))
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() / 2
    assert area == pytest.approx(420, rel=0.03)
    assert (normal[:, 1] > 0).all()


def test_every_place_belongs_to_one_photo_sheet():
    spots = np.array([[land.WEST + 1, land.SOUTH + 1], [land.EAST - 1, land.NORTH - 1]], float)
    keys = land.sheet_of(spots, (0, 0))
    assert keys.tolist() == [[0, 0], [1, 4]]
    for spot, key in zip(spots, keys):
        uv = land.sheet_uv(spot[None], key, (0, 0))
        assert ((uv >= 0) & (uv <= 1)).all()
