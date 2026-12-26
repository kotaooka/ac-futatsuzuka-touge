import pickle
from itertools import pairwise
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


def test_the_runs_are_downhill_uphill_and_downhill_from_the_shop():
    assert set(track.LAYOUTS) == {"downhill", "uphill", "convenience_store", "full_lap"}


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


def surveyed():
    import sys

    from futatsuzuka import junction, land
    from futatsuzuka.grid import Raster

    if not all((CACHE / name).exists() for name in ("road.pkl", "dem.npz", "akigawa.pkl", "akigawa_dem.npz", "circuit.pkl", "circuit_dem.npz")):
        pytest.skip("needs the surveyed roads")
    sys.path.insert(0, str(CACHE.parent / "tools"))
    import make

    saved, d = pickle.loads((CACHE / "road.pkl").read_bytes()), np.load(CACHE / "dem.npz")
    shapes = list(junction.load(CACHE.parent / "data" / "junctions.json").values())
    dem = junction.calmed(Raster(d["a"], float(d["west"]), float(d["north"]), 0.25), shapes)
    road, more = junction.joined(saved["road"], dem), make.Extension("akigawa", shapes)
    linked, round_road = (more.road, more.lines["centre"]), make.Extension("circuit", [*shapes, *more.shapes], (more.ground, dem))
    looped, ground = (round_road.road, round_road.lines["centre"]), land.Layered(more.fine, dem, more.ground)
    return (road, saved["paint"]), linked, looped, ground


def shop_tour():
    home, linked, looped, ground = surveyed()
    return {name: lane.tour(home, linked, looped, layout, ground) for name, layout in track.LAYOUTS.items() if "lap" not in layout}, home[0], linked[0], looped[0]


@pytest.fixture(scope="module")
def tours():
    return shop_tour()


@pytest.fixture(params=[name for name, layout in track.LAYOUTS.items() if "lap" not in layout])
def tour(request, tours):
    return tours[0][request.param], tours[1], tours[2]


def heading(made, spot):
    p, way = made.points["position"].astype(float), made.extra["forward"].astype(float)
    i = np.hypot(p[:, 0] - spot[0], p[:, 2] + spot[1]).argmin()
    return np.array([way[i, 0], -way[i, 2]])


def test_nobody_who_keeps_left_is_going_the_wrong_way_between_the_shop_and_the_pass(tours):
    from futatsuzuka.grid import ORIGIN

    made, home, far, loop = tours
    both = ((far, 60, 3040, -1), (far, 60, 3040, 1), (loop, 15, 3045, -1), (loop, 15, 3045, 1))
    runs = {"downhill": (*both, (home, 30, 1340, 1)), "uphill": (*both, (home, 30, 1340, -1)), "convenience_store": (*both, (home, 30, 1340, 1), (home, 30, 1340, -1))}
    for name, parts in runs.items():
        for road, first, last, sign in parts:
            edge = road.left if sign > 0 else road.right
            way = np.gradient(road.centre, axis=0) * sign
            way /= np.hypot(*way.T)[:, None]
            for i in np.flatnonzero((road.s > first) & (road.s < last))[::40]:
                spot = (road.centre[i] + edge[i]) / 2 - ORIGIN
                assert heading(made[name], spot) @ way[i] > 0.8, (name, road.s[i], sign)


@pytest.mark.parametrize(("name", "sign"), [("downhill", 1), ("uphill", -1)])
def test_a_timed_run_may_use_the_whole_width_of_the_pass(tours, name, sign):
    from futatsuzuka.grid import ORIGIN

    made, home = tours[0][name], tours[1]
    way = np.gradient(home.centre, axis=0) * sign
    way /= np.hypot(*way.T)[:, None]
    for i in np.flatnonzero((home.s > 40) & (home.s < 1300))[::20]:
        for edge in (home.left, home.right):
            assert heading(made, edge[i] - ORIGIN) @ way[i] > 0.5, home.s[i]


def test_leaving_the_bays_of_the_shop_is_not_the_wrong_way(tours):
    made = tours[0]["convenience_store"]
    for x, y, facing in track.LAYOUTS["convenience_store"]["spots"]:
        ahead = np.array([np.sin(np.radians(facing)), np.cos(np.radians(facing))])
        assert heading(made, np.array([x, y]) + ahead * 2) @ ahead > -0.2


def test_the_line_from_the_shop_has_no_gap_or_step(tour):
    made, _, _ = tour
    p = made.points["position"].astype(float)
    gap = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert np.isfinite(p).all() and gap.max() < 1.7 and gap.min() > 0.9
    assert np.abs(np.diff(p[:, 1]) / gap).max() < 0.12
    assert 13500 < made.points["length"][-1] < 16500


def test_the_replay_cameras_cover_the_whole_way_from_the_shop_and_back(tour):
    from futatsuzuka import cameras

    made, _, _ = tour
    placed = cameras.place(made)
    assert placed[0]["enter"] == 0.0 and placed[-1]["leave"] == 1.0
    assert all(a["leave"] == b["enter"] for a, b in pairwise(placed))
    spots = np.array([c["position"] for c in placed])
    assert (np.hypot(spots[:, 0] + 1450, -spots[:, 2] + 1400) < 60).any()


def test_the_ai_stops_after_the_timed_climb_instead_of_driving_on_to_the_shop(tours):
    from futatsuzuka.grid import ORIGIN

    made, home, s = tours[0]["uphill"], tours[1], 20.0
    still = np.flatnonzero(made.extra["speed"] < 0.01)
    still = still[still > 10]
    assert len(still) == 5 and (np.diff(still) == 1).all()
    spot = made.points["position"][still[-1]].astype(float)
    i = np.searchsorted(home.s, s)
    assert np.hypot(*(np.array([spot[0], -spot[2]]) + ORIGIN - home.centre[i])) < 5
