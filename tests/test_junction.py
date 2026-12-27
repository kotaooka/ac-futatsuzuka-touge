import numpy as np
import pytest
from test_roadside import straight

from futatsuzuka import junction
from futatsuzuka.grid import Raster


@pytest.mark.parametrize("side", [1, -1])
def test_a_side_road_meets_the_edge_of_the_main_road_without_a_step(side):
    road = straight()
    road.heights[:, -1 if side > 0 else 0] = 0.05
    low = Raster(np.zeros((900, 200), np.float32), -25.0, 10.0, 0.25)
    ring = np.array([[3.0, -40], [20, -40], [20, -60], [3.0, -60]], float) * [side, 1]
    x = np.array([4.06, 4.5, 6.0, 8.0, 15.0])
    points = np.c_[x * side, np.full(len(x), -50.0), np.zeros(len(x))]
    z = junction.settled(points, road, low, [ring])[:, 2]
    assert z[0] == pytest.approx(0.05, abs=0.003)
    assert (np.diff(z) <= 0).all() and z[3:].tolist() == [0.0, 0.0]


def test_the_rim_of_a_yard_does_not_droop_over_the_bank():
    size = 160
    x = (np.arange(size) + 0.5) * 0.25
    ground = np.where(x > 25, 100 - (x - 25), 100.0)
    dem = Raster(np.tile(ground, (size, 1)).astype(np.float32), 0.0, 40.0, 0.25)
    yard = np.array([[10, 10], [25.6, 10], [25.6, 30], [10, 30]], float)
    out = junction.rimmed(dem, [yard], [])
    assert float(out.sample(np.array([25.4]), np.array([20.0]))[0]) == pytest.approx(100, abs=0.12)
    assert float(out.sample(np.array([28.0]), np.array([20.0]))[0]) == pytest.approx(97, abs=0.05)
    road = np.array([[24, 5], [30, 5], [30, 35], [24, 35]], float)
    assert np.array_equal(junction.rimmed(dem, [yard], [road]).array[:, 96:], dem.array[:, 96:])


@pytest.mark.parametrize("name", ["akigawa", "circuit"])
def test_the_paving_at_a_side_road_mouth_does_not_climb_the_bank(name):
    from futatsuzuka import branch, floors, pavement

    if not (branch.CACHE / f"{name}_dem.npz").exists():
        pytest.skip("測量データが無い")
    made = branch.surveyed(name, [])
    walks = [pavement.outline(knots) + branch.ORIGIN for _, kind, knots in made.paths if kind in pavement.KINDS]
    raster = made.fine
    inside = junction.masked(raster, made.shapes) & ~junction.masked(raster, [*walks, *floors.corridor(made.road, 1.5)])
    down, across = np.gradient(raster.array, raster.cell)
    assert inside.sum() > 10000
    assert not (inside & (np.hypot(down, across) > 1.0)).any()


def test_a_yard_comes_down_to_the_walk_in_front_of_it():
    size = 120
    y = 30 - (np.arange(size) + 0.5) * 0.25
    ground = np.where(y > 10, 10.4, 10.0)
    dem = Raster(np.tile(ground[:, None], (1, size)).astype(np.float32), 0.0, 30.0, 0.25)
    yard = np.array([[5, 10], [25, 10], [25, 25], [5, 25]], float)
    walk = np.array([[0, 7], [30, 7], [30, 10], [0, 10]], float)
    out = junction.seamed(dem, [yard], [walk])
    line = out.sample(np.full(8, 15.0), np.array([9.0, 9.8, 10.2, 11.0, 12.0, 13.0, 15.0, 20.0]))
    assert np.abs(np.diff(line)).max() < 0.2 and line[2] == pytest.approx(10.0, abs=0.06)
    assert line[0] == pytest.approx(10.0, abs=0.001) and line[-1] == pytest.approx(10.4, abs=0.001)


def test_a_strip_of_pavers_stays_level_with_the_walk_at_the_foot_of_a_bank():
    size = 120
    y = 30 - (np.arange(size) + 0.5) * 0.25
    ground = 10 + np.clip(y - 10, 0, None) * 1.5
    dem = Raster(np.tile(ground[:, None], (1, size)).astype(np.float32), 0.0, 30.0, 0.25)
    strip = np.array([[5, 10], [25, 10], [25, 11], [5, 11]], float)
    walk = np.array([[0, 7], [30, 7], [30, 10], [0, 10]], float)
    out = junction.followed(dem, [strip], [walk])
    assert out.sample(np.full(2, 15.0), np.array([10.4, 10.7])).max() < 10.1
    assert out.sample(np.array([15.0]), np.array([14.0])) == pytest.approx(dem.sample(np.array([15.0]), np.array([14.0])))
