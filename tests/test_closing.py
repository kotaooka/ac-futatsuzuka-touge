import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_roadside import Flat, straight

from futatsuzuka import closing, land, pavement, roadside, structures, verge
from futatsuzuka.grid import ORIGIN
from futatsuzuka.mesh import inside_polygon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def closed(facing=90):
    thing = structures.Thing("closure", np.array([[0.0, 0.0], [0.0, 10.0]]), facing=facing)
    return structures.gathered([thing], Flat(), (0, 0))


def test_a_closed_road_has_a_wall_wider_than_its_cones():
    made, hits = closed()
    cones, wall = np.concatenate([p[0] for p in made["cone"]]), np.concatenate([p[0] for p in hits])
    assert wall[:, 2].min() < cones[:, 2].min() - 0.5 and wall[:, 2].max() > cones[:, 2].max() + 0.5
    assert np.ptp(wall[:, 1]) > 2


def test_the_boards_of_a_closed_road_face_the_way_told_and_stand_on_the_ground():
    made, _ = closed(90)
    normal = made["sign_closed"][0][2]
    assert (normal[:, 0] > 0.9).all()
    steel = np.concatenate([p[0] for name in ("steel", "pipe_green", "pipe_navy") for p in made[name]])
    assert steel[:, 1].min() == pytest.approx(Flat().sample(0, 0), abs=0.02)


def test_a_chain_across_a_yard_hangs_between_its_posts_and_stops_a_car():
    made, hits = structures.gathered([structures.Thing("chain", np.array([[0.0, 0.0], [0.0, 6.0]]), high=0.7)], Flat(), (0, 0))
    floor = Flat().sample(0, 0)
    links = np.concatenate([p[0] for p in made["steel"]])
    assert floor + 0.3 < links[:, 1].min() < floor + 0.6 and len(made["beam_white"]) == 3
    assert np.concatenate([p[0] for p in hits])[:, 1].max() > floor + 0.7


class Slope:
    def sample(self, x, y):
        return 5 + 0.12 * np.asarray(x, float) - 0.08 * np.asarray(y, float)


@pytest.mark.parametrize("kind", ["closure", "notice"])
def test_a_closed_road_board_is_placed_on_sloping_ground_and_not_driven_into_it(kind):
    points = np.array([[0.0, 0.0], [0.0, 10.0]])[: 2 if kind == "closure" else 1]
    style = "" if kind == "closure" else "road_closed"
    made, _ = structures.gathered([structures.Thing(kind, points, style=style, high=0.4, facing=90)], Slope(), (0, 0))
    for name in ("steel", "car_cover", "pipe_green"):
        spots = np.concatenate([part[0] for part in made[name]])
        over = spots[:, 1] - Slope().sample(spots[:, 0], -spots[:, 2])
        assert over.min() > -0.03 and (name == "steel" or over.min() < 0.02)


@pytest.mark.parametrize(("folder", "count"), [(DATA, 3), (DATA / "akigawa", 16), (DATA / "circuit", 24)])
def test_every_way_out_is_closed_close_to_the_road_but_off_the_carriageway_walks_and_marks(folder, count):
    ways = [t for t in structures.load(folder / "structures.csv") if t.kind == "closure"]
    assert len(ways) == count
    if folder == DATA:
        return
    folders = DATA, DATA / "akigawa", DATA / "circuit"
    marks = [points[:, :2] for one in folders for kind, points, _, colour in verge.load_marks(one / "marks.csv") if colour == "white" and kind == "line"]
    painted = cKDTree(np.concatenate([np.linspace(a, b, max(int(np.hypot(*(b - a)) / 0.2), 2)) for line in marks for a, b in itertools.pairwise(line)]))
    walks = [pavement.outline(knots) for one in folders[1:] for _, kind, knots in pavement.eased(land.load(one / "paved.csv")) if kind in pavement.KINDS]
    for way in ways:
        spots = structures.evened(way.points, 0.25)[:, :2]
        assert painted.query(spots)[0].min() > 0.3, way.points
        assert not any(inside_polygon(spots, walk).any() for walk in walks), way.points
    saved = [ROOT / "cache" / f"{name}.pkl" for name in ("akigawa", "circuit")]
    if not all(path.exists() for path in saved):
        pytest.skip("測量データが無い")
    crossroads = np.array(json.loads((DATA / "akigawa" / "junctions.json").read_text(encoding="utf-8"))["store"], float)
    corner = land.dense_edge(np.c_[crossroads, np.zeros(len(crossroads))], 0.25)[:, :2]
    edges = cKDTree(np.concatenate([corner + ORIGIN, *(np.concatenate([road.left, road.right]) for road in (pickle.loads(path.read_bytes())["road"] for path in saved))]) - ORIGIN)
    gaps = np.array([edges.query(structures.evened(way.points, 0.25)[:, :2])[0].min() for way in ways if way.points[:, 0].mean() > -1540])
    assert gaps.min() > 0.75 and np.median(gaps) < 6 and gaps.max() < 20


def test_the_crossing_is_closed_beyond_the_far_arrows_so_no_arrow_lies_under_a_barrier():
    ways = [t.points[:, 0].mean() for t in structures.load(DATA / "structures.csv") if t.kind == "closure" and t.points[:, 1].mean() > 500 and t.points[:, 0].mean() > 20]
    arrows = [points[:, 0] for kind, points, _, _ in verge.load_marks(DATA / "marks.csv") if kind.startswith("arrow") and points[0, 1] > 500 and points[:, 0].mean() > 0]
    assert len(ways) == 1 and arrows
    assert all(a.max() < ways[0] - 1.5 for a in arrows)


def test_the_way_to_the_new_road_is_open():
    from futatsuzuka import akigawa

    mouth = np.mean(akigawa.MOUTH, 0)
    for folder in (DATA, DATA / "akigawa"):
        for thing in structures.load(folder / "structures.csv"):
            if thing.kind == "closure":
                assert np.hypot(*(thing.points[:, :2] - mouth).T).min() > 20


def test_the_outer_wall_goes_round_the_whole_road():
    road = straight()
    line, = closing.outlines(road, [np.array([[-6.0, -6], [6, -6], [6, 6], [-6, 6]])])
    assert (line[0] == line[-1]).all()
    assert inside_polygon(np.concatenate([road.left, road.right]), line).all()
    gap = np.hypot(*(road.left[len(road.left) // 2] - line).T).min()
    assert abs(gap - closing.BESIDE_ROAD) < 0.6


def test_posts_hedges_and_nets_stop_a_car():
    road = straight()
    for kind, offsets, style in (("hedge", [0.5, 1.2], ""), ("sign", [1.0], "limit" if "limit" in roadside.PLATES else "pair"), ("fence", [0.5], "")):
        row = roadside.Row(kind, 20.0, 20.0 if kind == "sign" else 30.0, "left", np.array(offsets), style)
        assert roadside.gathered(road, [row], Flat(), (0, 0))[1], kind


def test_the_gutter_can_be_driven_on():
    row = roadside.Row("gutter", 10.0, 40.0, "left", np.array([0.0]), "plain")
    p, _, _, t = verge.lying(straight(), [row], Flat(), (0, 0))["GUTTER"][0]
    up = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert len(t) and (up[:, 1] > 0).all()


def test_a_barricade_stands_on_its_legs_with_the_stripes_toward_the_road():
    face = np.array([1.0, 0.0, 0.0])
    made = closing.barricade(np.zeros(3), face)
    n = np.concatenate([q[2] for q in made["barricade"]])
    assert (n @ face > 0.9).any() and (n @ -face > 0.9).any()
    for p, _, normal, t in made["barricade"]:
        turn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        assert ((turn * normal[t[:, 0]]).sum(1) > 0).all()
    p = np.concatenate([q[0] for q in made["barricade"]])
    assert p[:, 1].max() == pytest.approx(closing.BARRICADE[1], abs=0.01)
    legs = np.concatenate([q[0] for q in made["barricade_leg"]])
    assert legs[:, 1].min() == pytest.approx(0.0, abs=0.01)
    assert np.ptp(legs[:, 0]) > 0.4 and np.ptp(legs[:, 2]) > closing.BARRICADE[0] - 0.1


def test_the_outer_wall_beside_a_bridge_rises_from_the_road_and_not_from_the_river():
    class River:
        def sample(self, x, y):
            return np.where(np.abs(np.asarray(y) + 100) < 15, -7.0, 0.0)

    road = straight()
    crossing = np.array([[-9.0, -109], [9, -109], [9, -91], [-9, -91]])
    walls = np.concatenate([part[0] for part in closing.enclosure(road, [crossing], River(), np.zeros(2))])
    spots, which = np.unique(walls[:, [0, 2]].round(2), axis=0, return_inverse=True)
    tops = np.full(len(spots), -np.inf)
    np.maximum.at(tops, which.ravel(), walls[:, 1])
    assert tops.min() >= closing.WALL_HIGH - 0.01


def test_the_outer_wall_around_a_low_yard_still_rises_above_the_road_beside_it():
    class Step:
        def sample(self, x, y):
            return np.where(np.asarray(x) > 9, -6.0, 0.0)

    yard = np.array([[6.0, -110], [26, -110], [26, -90], [6, -90]])
    walls = np.concatenate([part[0] for part in closing.enclosure(straight(), [yard], Step(), np.zeros(2))])
    beside = np.abs(walls[:, 2] - 100) < 8
    assert walls[beside & (walls[:, 0] > 12)][:, 1].max() >= closing.WALL_HIGH - 0.01


def test_the_outer_wall_goes_round_a_deep_yard_and_does_not_cross_it():
    yard = np.array([[4.0, -110], [60, -110], [60, -80], [4, -80]])
    line = closing.outlines(straight(), [yard])[0]
    assert inside_polygon(yard, line).all()
    assert not inside_polygon(line, yard).any()


def test_every_kind_of_paved_yard_but_a_field_is_open_to_cars():
    assert set(land.PARKED) == set(land.YARDS) - {"field"}


def test_both_fuel_stations_are_open_from_edge_to_edge():
    spots = structures.forecourts(structures.load(DATA / "circuit" / "structures.csv"))
    pumps = np.array([thing.points[0, :2] for thing in structures.load(DATA / "circuit" / "structures.csv") if thing.kind == "pump"])
    assert len(pumps) >= 4
    assert np.any([inside_polygon(pumps, spot) for spot in spots], axis=0).all()


@pytest.mark.parametrize("way", ["left", "right"])
def test_the_folded_arrow_points_the_same_way_on_both_sides_and_rests_on_the_ground(way):
    face = np.array([0.0, 0.0, 1.0])
    made = closing.folded(np.zeros(3), face, way, structures.facing_picture)
    other = {"left": "right", "right": "left"}[way]
    assert made[f"sign_fold_{way}"][0][2][0, 2] > 0.5 and made[f"sign_fold_{other}"][0][2][0, 2] < -0.5
    spots = np.concatenate([part[0] for parts in made.values() for part in parts])
    assert spots[:, 1].min() == pytest.approx(0, abs=0.02) and 0.45 < spots[:, 1].max() < 0.55


@pytest.mark.parametrize("cones", [2, 3, 4, 6])
def test_the_boards_never_stand_in_front_of_each_other_even_on_a_narrow_way(cones):
    foot = np.c_[np.arange(cones) * 1.5, np.zeros(cones), np.zeros(cones)]
    made, _ = closing.closure(foot, np.array([0.0, 0.0, 1.0]), structures.facing_picture, arrow="right")
    spans = sorted((part[0][:, 0].min(), part[0][:, 0].max()) for name, parts in made.items() if name in ("sign_closed", "sign_works") for part in parts)
    assert spans and all(one[1] < two[0] + 0.02 for one, two in itertools.pairwise(spans))


def test_a_car_cannot_climb_the_stairs_that_stand_open():
    way = structures.Thing("stairs", np.array([[0.0, 0.0, 0.0], [0.0, 4.0, 2.0]]), high=2.0)
    _, hits = structures.gathered([way], Flat(), (0, 0))
    wall = np.concatenate([part[0] for part in hits])
    foot = wall[np.abs(wall[:, 2]) < 0.2]
    assert np.ptp(foot[:, 0]) >= 1.9 and np.ptp(foot[:, 1]) > 2
