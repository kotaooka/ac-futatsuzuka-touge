from types import SimpleNamespace

import numpy as np

from futatsuzuka import plots, structures
from futatsuzuka.grid import Raster

ROAD = SimpleNamespace(centre=np.array([[0.0, 0.0], [40.0, 0.0]]))


def bumpy(high=0.4, slope=0.0, size=160):
    y, x = np.mgrid[0:size, 0:size] * 0.25
    return Raster((10 + slope * x + high * np.sin(x * 2.5) * np.cos(y * 2.1)).astype(np.float32), 0.0, 40.0, 0.25)


def house():
    points = np.array([[14.0, 14.0, 16.0], [24.0, 14.0, 16.0], [24.0, 24.0, 16.0], [14.0, 24.0, 16.0]])
    return SimpleNamespace(kind="house", points=points)


def rough(raster, x, y):
    z = raster.sample(x, y)
    return float(np.abs(np.diff(z, 2)).max())


def test_ground_beside_a_house_has_no_bumps():
    raster = bumpy()
    held = np.zeros(raster.array.shape, bool)
    out = plots.levelled(raster, [house()], held, ROAD, origin=(0, 0))
    x = np.arange(13, 25, 0.25)
    assert rough(out, x, np.full(len(x), 13.2)) < 0.2 * rough(raster, x, np.full(len(x), 13.2))


def test_paving_and_far_ground_stay_where_they_are():
    raster = bumpy()
    held = plots.painted(raster, [np.array([[10.0, 11], [28, 11], [28, 13], [10, 13]])])
    out = plots.levelled(raster, [house()], held, ROAD, origin=(0, 0))
    assert np.array_equal(out.array[held], raster.array[held])
    assert np.array_equal(out.array[:20], raster.array[:20])


def test_small_bumps_go_but_slopes_and_walls_stay():
    raster = bumpy(0.05, 0.3)
    raster.array[:, 80:] += 2.0
    out = plots.eased(raster, np.zeros(raster.array.shape, bool))
    x = np.arange(4, 14, 0.25)
    assert rough(out, x, np.full(len(x), 20.0)) < 0.4 * rough(raster, x, np.full(len(x), 20.0))
    assert abs(out.sample([8.0], [20.0])[0] - (10 + 0.3 * 7.875)) < 0.05
    assert out.array[80, 81] - out.array[80, 78] > 1.7


def test_held_ground_is_not_smoothed():
    raster = bumpy()
    held = np.zeros(raster.array.shape, bool)
    held[60:100, 60:100] = True
    assert np.array_equal(plots.eased(raster, held).array[held], raster.array[held])


def test_soil_before_a_wall_beside_a_walk_goes_down_to_the_walk_and_the_wall_keeps_its_top():
    y = np.mgrid[0:160, 0:160][0]
    north = 40.0 - (y + 0.5) * 0.25
    raster = Raster(np.where(north > 6.2, 11.0, 10.0).astype(np.float32), 0.0, 40.0, 0.25)
    road = SimpleNamespace(centre=np.c_[np.arange(0, 41, 1.0), np.zeros(41)])
    walk = np.array([[0.0, 4.0], [40.0, 4.0], [40.0, 6.0], [0.0, 6.0]])
    near = structures.Thing("garden", np.array([[8.0, 7.0], [30.0, 7.0]]), high=0.8, style="cobble")
    far = structures.Thing("garden", np.array([[8.0, 10.0], [30.0, 10.0]]), high=0.8, style="cobble")
    out, things = plots.fronted(raster, [near, far], [walk], road, (0.0, 0.0))
    x = np.arange(9.0, 29.0, 0.5)
    assert np.all(out.sample(x, np.full(len(x), 6.6)) < 10.1)
    assert np.allclose(out.sample(x, np.full(len(x), 7.8)), 11.0)
    assert abs(things[0].high - 1.8) < 0.1 and things[1] is far
