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
