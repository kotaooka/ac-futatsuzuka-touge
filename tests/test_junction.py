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
