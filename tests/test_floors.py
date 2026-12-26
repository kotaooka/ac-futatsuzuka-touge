import sys
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import floors, houses
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.structures import Thing

ROOT = Path(__file__).resolve().parents[1]


def slope(rise, size=160):
    x = np.mgrid[0:size, 0:size][1]
    return Raster(100 + rise * x * 0.25, 0.0, 40.0, 0.25)


def home(base=99.0, eave=106.0, facing=180.0):
    return Thing("house", np.array([[15, 15, eave], [25, 15, eave], [25, 22, eave], [15, 22, eave]], float), base, eave + 2, "cream/slate", facing)


@pytest.mark.parametrize("rise", [0.0, 0.05, 0.15, 0.4])
def test_the_floor_of_a_house_is_never_under_the_ground_around_it(rise):
    raster = slope(rise)
    made = floors.seated([home()], raster, (0, 0))
    after = floors.dug(raster, made, (), (0, 0))
    z = after.sample(*floors.around(made[0].points[:, :2]).T)
    assert z.max() <= made[0].base + 0.01
    assert made[0].base - z.min() < floors.STEEP + 0.1


def test_the_road_is_left_alone_when_the_ground_is_dug():
    raster = slope(0.4)
    road = np.array([[26, 0], [32, 0], [32, 40], [26, 40]], float)
    after = floors.dug(raster, floors.seated([home()], raster, (0, 0)), [road], (0, 0))
    x, y = np.meshgrid(np.arange(26.3, 31.7, 0.5), np.arange(1, 39, 1.0))
    assert np.allclose(after.sample(x.ravel(), y.ravel()), raster.sample(x.ravel(), y.ravel()))


@pytest.mark.parametrize("facing", [0.0, 90.0, 180.0, 270.0])
def test_steps_lead_from_the_ground_to_the_door(facing):
    raster = slope(0.1)
    things = floors.seated([home(facing=facing)], raster, (0, 0))
    raster = floors.dug(raster, things, (), (0, 0))
    made = floors.doorsteps(things, raster, (0, 0))[0]
    out = houses.house(made)[0]
    door = out["door_house"][0][0]
    assert door[:, 1].min() == pytest.approx(made.base, abs=0.01)
    foot = door[:, [0, 2]].mean(0) * [1, -1]
    assert float(raster.sample(foot[:1], foot[1:])[0]) <= made.base + 0.05
    for quad, *_ in out.get("window_pane", []) + out.get("window_glow", []):
        away = np.hypot(*(quad.mean(0) - door.mean(0))[[0, 2]])
        assert away > 1.0 or quad[:, 1].min() > door[:, 1].max()


@pytest.mark.parametrize("name", ["akigawa", "circuit"])
def test_no_building_beside_the_new_roads_is_buried(name):
    if not (ROOT / "cache" / f"{name}.pkl").exists():
        pytest.skip("needs the surveyed roads")
    sys.path.insert(0, str(ROOT / "tools"))
    from futatsuzuka.branch import Extension

    made = Extension(name, [])
    deep, doors, seen = [], 0, 0
    for thing in made.things:
        if thing.kind not in floors.KINDS:
            continue
        z = made.ground.sample(*(floors.around(thing.points[:, :2]) + ORIGIN).T)
        deep.append(np.nanpercentile(z, 90) - thing.base)
        if thing.kind == "house":
            for quad, *_ in houses.house(thing)[0].get("door_house", []):
                spot = quad.mean(0)
                level = float(made.ground.sample(np.array([spot[0] + ORIGIN[0]]), np.array([ORIGIN[1] - spot[2]]))[0])
                doors += level > quad[:, 1].min() + 0.12
                seen += 1
    deep = np.array(deep)
    assert seen > 100 and doors == 0
    assert (deep > 0.15).mean() < 0.02, (np.count_nonzero(deep > 0.15), deep.max())


WALK = np.array([[24.3, 0], [27, 0], [27, 40], [24.3, 40]], float)


def test_a_house_stops_short_of_the_walk_beside_it():
    made = floors.cleared([home()], [WALK], (0, 0))[0]
    ring = made.points[:, :2]
    assert ring[:, 0].max() == pytest.approx(24.3 - floors.SHY, abs=0.06)
    assert ring[:, 0].min() == 15 and ring[:, 1].min() == 15 and ring[:, 1].max() == 22


def test_a_house_clear_of_the_walk_keeps_its_shape():
    assert np.allclose(floors.cleared([home()], [WALK + [1.0, 0]], (0, 0))[0].points, home().points)


@pytest.mark.parametrize(("gap", "reach"), [(0.6, 0.3), (6.0, 1.5)])
def test_the_step_of_a_door_beside_a_walk_is_too_short_to_reach_it(gap, reach):
    raster = slope(0.0)
    paths = [np.array([[25 + gap, 0], [28 + gap, 0], [28 + gap, 40], [25 + gap, 40]], float)]
    things = floors.doorsteps(floors.seated([home(facing=90.0)], raster, (0, 0)), raster, (0, 0), paths)
    out = houses.house(things[0])[0]
    assert out.get("door_house")
    top = np.concatenate([part[0] for name in out if name.startswith("porch_") for part in out[name]])
    assert 25 < top[:, 0].max() <= 25 + reach


def test_no_door_opens_onto_a_walk_right_against_the_wall():
    raster = slope(0.0)
    things = floors.doorsteps(floors.seated([home(facing=90.0)], raster, (0, 0)), raster, (0, 0), [WALK + [0.8, 0]])
    assert not houses.house(things[0])[0].get("door_house")
