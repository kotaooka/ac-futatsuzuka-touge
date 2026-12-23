import pickle
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import lane, track
from futatsuzuka.aispline import parse, serialise
from futatsuzuka.road import Road

CACHE = Path(__file__).resolve().parents[1] / "cache"
CAR = 1.76
DRIFT = 0.75
RUNS = {
    "down": {"sign": 1, "first": 1.0, "stop": 380.0, "start": 40.0, "finish": 330.0, "grid": 30.0, "gap": 7.0},
    "up": {"sign": -1, "first": 399.0, "stop": 20.0, "start": 360.0, "finish": 60.0, "grid": 370.0, "gap": 7.0},
}


@pytest.fixture(scope="module")
def course():
    s = np.arange(0, 400.1, 0.5)
    centre = np.c_[8 * np.sin(s / 60), -s]
    way = np.gradient(centre, axis=0)
    way /= np.hypot(*way.T)[:, None]
    side = np.c_[-way[:, 1], way[:, 0]]
    z = np.repeat((300 - 0.04 * s)[:, None], 17, 1)
    return Road(centre, centre + side * 4, centre - side * 4, z, np.zeros(len(s), bool)), centre


def beside(road, points):
    spot = np.c_[points[:, 0], -points[:, 2]]
    i = np.hypot(*(spot[:, None] - road.centre[None]).transpose(2, 0, 1)).argmin(1)
    out = road.left[i] - road.centre[i]
    return ((spot - road.centre[i]) * out).sum(1) / np.hypot(*out.T)


@pytest.mark.parametrize(("run", "side"), [("down", 1), ("up", -1)])
def test_the_line_keeps_the_whole_car_in_the_left_lane(course, run, side):
    road, paint = course
    made = lane.fast_lane(road, paint, RUNS[run], origin=(0, 0))
    away = side * beside(road, made.points["position"].astype(float))
    assert away.min() > CAR / 2 and away.max() < 4 - CAR / 2


@pytest.mark.parametrize("run", ["down", "up"])
def test_the_line_runs_the_way_of_the_layout_and_can_be_read_back(course, run):
    road, paint = course
    made = lane.fast_lane(road, paint, RUNS[run], origin=(0, 0))
    south = np.diff(made.points["position"][:, 2])
    assert (south * RUNS[run]["sign"] > 0).all()
    assert len(parse(serialise(made)).points) == len(made.points)
    height = 300 - 0.04 * made.points["position"][:, 2]
    assert np.abs(made.points["position"][:, 1] - height).max() < 0.02


@pytest.mark.parametrize(("run", "side"), [("down", 1), ("up", -1)])
def test_every_car_starts_in_line_in_the_left_lane_behind_the_timing_line(course, run, side):
    road, paint = course
    spots = {n.name: n.matrix[3, :3].astype(float) for n in track.layout_nodes(road, paint, RUNS[run], origin=(0, 0))}
    grid = np.array([spots[f"AC_START_{i}"] for i in range(track.PITS)])
    away = side * beside(road, grid)
    assert (away > CAR / 2).all() and (away < 4 - CAR / 2).all()
    line = (spots["AC_AB_START_L"] + spots["AC_AB_START_R"]) / 2
    assert ((line[2] - grid[:, 2]) * side > 5).all()
    assert (np.diff(grid[:, 2]) * side < -6).all()


def test_the_timing_lines_cover_the_whole_road(course):
    road, paint = course
    spots = {n.name: n.matrix[3, :3].astype(float) for n in track.layout_nodes(road, paint, RUNS["down"], origin=(0, 0))}
    for name in ("AC_AB_START", "AC_AB_FINISH"):
        left, right = beside(road, np.array([spots[f"{name}_L"], spots[f"{name}_R"]]))
        assert left > 4.5 and right < -4.5


def test_the_ai_has_room_on_both_sides_so_it_keeps_to_the_line():
    assert lane.ROOM >= 2.0


def test_there_are_only_the_two_runs():
    assert set(track.LAYOUTS) == {"downhill", "uphill"}


@pytest.mark.parametrize(("name", "side"), [("downhill", 1), ("uphill", -1)])
def test_the_line_on_the_surveyed_road_never_crosses_the_painted_centre_line(name, side):
    saved = CACHE / "road.pkl"
    if not saved.exists():
        pytest.skip("needs the surveyed road")
    saved = pickle.loads(saved.read_bytes())
    road, paint = saved["road"], saved["paint"]
    made = lane.fast_lane(road, paint, track.LAYOUTS[name], origin=(0, 0))
    middle = lane.paint_on(road, paint)
    spot = np.c_[made.points["position"][:, 0], -made.points["position"][:, 2]].astype(float)
    i = np.hypot(*(spot[:, None] - middle[None]).transpose(2, 0, 1)).argmin(1)
    edge = (road.left if side > 0 else road.right)[i]
    out = edge - middle[i]
    wide = np.hypot(*out.T)
    away = ((spot - middle[i]) * out).sum(1) / wide
    assert away.min() > CAR / 2 + DRIFT and (wide - away).min() > CAR / 2 + DRIFT
