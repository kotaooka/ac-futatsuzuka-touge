import csv
import json
import pickle
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_roadside import straight

from futatsuzuka import (
    build,
    circuit,
    footpath,
    junction,
    land,
    pavement,
    structures,
    verge,
)
from futatsuzuka.grid import ORIGIN
from futatsuzuka.mesh import inside_polygon, to_track

ROOT = Path(__file__).resolve().parents[1]
CACHE, DATA = ROOT / "cache", ROOT / "data" / "circuit"
measured = pytest.mark.skipif(not (CACHE / "circuit.pkl").exists(), reason="needs the survey data")
SIGNALS = {"文化の森入口": (282, -1657), "西平井": (147, -1685)}


class Flat:
    def sample(self, east, north, order=1):
        return np.full(np.shape(east), 200.0)


def edge_of(path, name, pair):
    shape = json.loads((ROOT / path).read_text(encoding="utf-8"))[name]
    return any({tuple(a), tuple(b)} == set(pair) for a, b in pairwise([*shape, shape[0]]))


def test_both_ends_of_the_round_road_are_edges_of_the_roads_that_already_exist():
    assert edge_of("data/akigawa/junctions.json", "store", circuit.BEGIN)
    assert edge_of("data/junctions.json", "y", circuit.FINISH)


def test_the_round_road_passes_both_signals_and_keeps_its_two_lanes():
    line = circuit.load(DATA / "lanes.csv", origin=(0, 0))
    for east, north in SIGNALS.values():
        assert np.hypot(*(line["centre"] - (east, north)).T).min() < 6
    for name in ("left", "right"):
        wide = np.hypot(*(line[name] - line["centre"]).T)
        assert wide.min() > 2.4 and wide.max() < 6.5
    across = line["left"] - line["right"]
    way = np.gradient(line["centre"], axis=0)
    assert (way[:, 0] * across[:, 1] - way[:, 1] * across[:, 0] > 0).all()


@measured
def test_the_round_road_is_about_3040_m_long_and_never_too_steep():
    road = pickle.loads((CACHE / "circuit.pkl").read_bytes())["road"]
    made = circuit.fitted(road, Flat())
    assert 3000 < made.s[-1] < 3080
    assert np.allclose(made.left[[0, -1]] - ORIGIN, [circuit.BEGIN[0], circuit.FINISH[0]], atol=0.02)
    assert np.allclose(made.right[[0, -1]] - ORIGIN, [circuit.BEGIN[1], circuit.FINISH[1]], atol=0.02)
    grade = np.gradient(road.heights.mean(1), road.s)
    assert np.abs(grade).max() < 0.12


def test_the_grounds_of_the_three_parts_meet_without_overlapping():
    from futatsuzuka import akigawa, divide

    spots = np.random.default_rng(1).uniform((-1900, -2000), (800, 900), (20000, 2)) + ORIGIN
    parts = [akigawa.side(True).holds(spots), circuit.side(True).holds(spots), divide.Rest(akigawa.BORDER, circuit.BORDER).holds(spots)]
    assert (np.sum(parts, axis=0) == 1).all()


def test_side_streets_touch_the_round_road():
    line = circuit.load(DATA / "lanes.csv", origin=(0, 0))
    ring = np.r_[line["left"], line["right"][::-1]]
    for shape in junction.load(DATA / "junctions.json", (0, 0)).values():
        inside = inside_polygon(shape, ring)
        assert inside.any() and not inside.all()


def spans(things):
    decks = [t for t in things if t.kind == "deck" and t.style != "under"]
    side = [t.points[:, :2].mean(0) for t in decks if t.style == "road"]
    return [t for t in decks if all(np.hypot(*(t.points[:, :2].mean(0) - at)) > 12 for at in side)], side


def test_both_bridges_have_a_walk_and_a_railing_on_either_side():
    things = structures.load(ROOT / "data" / "circuit" / "structures.csv")
    decks, _ = spans(things)
    assert len(decks) == 4 and {np.sign(t.base) for t in decks} == {-1, 1}
    for deck in decks:
        rails = [t for t in things if t.kind in ("parapet", "pickets", "beams") and np.hypot(*(t.points[:, :2].mean(0) - deck.points[:, :2].mean(0))) < 12]
        assert len(rails) >= 2


def test_a_car_can_stand_on_the_walks_of_both_bridges():
    things = [thing for thing in structures.load(ROOT / "data" / "circuit" / "structures.csv") if thing.kind == "deck"]
    floor = [mesh for mesh in build.furnished(straight(), [], things, [], Flat(), [], (0, 0))[1] if mesh.name.startswith("1ROAD_DECK")]
    points = np.concatenate([mesh.points for mesh in floor])
    assert not any(mesh.renderable for mesh in floor)
    walks = [thing for thing in things if thing.style != "under"]
    assert len(spans(things)[0]) == 4
    for thing in walks:
        rim = to_track(thing.points, (0, 0))
        away = np.linalg.norm(points[:, None] - (rim + [0, 0.15, 0])[None], axis=2).min(0)
        assert away.max() < 0.02


def test_the_side_roads_cross_the_river_on_a_bridge_with_rails():
    things = structures.load(ROOT / "data" / "circuit" / "structures.csv")
    paving = [np.asarray(knots)[:, :2] for name, kind, knots in land.load(ROOT / "data" / "circuit" / "paved.csv") if kind == "lot"]
    decks = [t for t in things if t.kind == "deck" and t.style == "road"]
    assert len(decks) == 2
    for deck in decks:
        rails = [t for t in things if t.kind == "beams" and np.hypot(*(t.points[:, :2].mean(0) - deck.points[:, :2].mean(0))) < 12]
        assert len(rails) == 2
        way = deck.points[-1, :2] - deck.points[0, :2]
        way /= np.hypot(*way)
        middle = np.array([way[1], -way[0]]) * deck.base / 2
        for end, out in ((deck.points[0, :2], -way), (deck.points[-1, :2], way)):
            spot = (end + middle + out * 0.6)[None]
            assert any(inside_polygon(spot, ring)[0] for ring in paving)


def test_the_walk_before_the_first_bridge_meets_its_deck():
    walk = next(knots for name, _, knots in land.load(ROOT / "data" / "circuit" / "paved.csv") if name == "walk_r350")
    deck = next(thing for thing in structures.load(ROOT / "data" / "circuit" / "structures.csv") if thing.kind == "deck" and thing.base == 1.95)
    assert np.hypot(*(np.asarray(walk)[:, :2] - deck.points[0, :2]).T).min() < 0.6


@measured
def test_signs_beside_the_round_road_face_the_cars_that_keep_left():
    road = pickle.loads((CACHE / "circuit.pkl").read_bytes())["road"]
    way = np.gradient(road.centre, axis=0)
    seen = 0
    things = [thing for thing in structures.load(DATA / "structures.csv") if thing.kind == "discs"]
    for thing in things:
        fronts = [other for other in things if not other.style.endswith("_bare") and np.allclose(other.points, thing.points)]
        if thing.style.endswith("_bare") and any(np.cos(np.radians(other.facing - thing.facing)) < -0.5 for other in fronts):
            continue
        away = thing.points[0, :2] + ORIGIN - road.centre
        i = np.hypot(*away.T).argmin()
        left = way[i, 0] * away[i, 1] - way[i, 1] * away[i, 0] > 0
        travel = way[i] / np.hypot(*way[i]) * (1 if left else -1)
        look = np.array([np.sin(np.radians(thing.facing)), np.cos(np.radians(thing.facing))])
        if thing.style == "halt":
            assert look @ away[i] > 0, (thing.style, thing.points[0])
            continue
        assert look @ travel < -0.85, (thing.style, thing.points[0])
        seen += 1
    assert seen >= 4


@measured
def test_a_stone_wall_stands_at_the_foot_of_the_slope_and_not_on_the_road():
    road = pickle.loads((CACHE / "circuit.pkl").read_bytes())["road"]
    ring = np.r_[road.left, road.right[::-1]]
    walls = [thing for thing in structures.load(DATA / "structures.csv") if thing.kind == "retaining"]
    assert len(walls) == 2
    for wall in walls:
        assert not inside_polygon(wall.points[:, :2] + ORIGIN, ring).any()
        assert min(np.hypot(*(road.left - at - ORIGIN).T).min() for at in wall.points[:, :2]) > 4


@pytest.mark.parametrize(("name", "least"), [("akigawa", 2), ("circuit", 20)])
def test_a_sidewalk_that_stops_at_a_side_road_drops_to_the_paving(name, least):
    folder, spread = ROOT / "data" / name, np.array([[0.6, 0], [-0.6, 0], [0, 0.6], [0, -0.6]])
    mouths = [np.array(ring, float) for key, ring in json.loads((folder / "junctions.json").read_text(encoding="utf-8")).items() if key.startswith(("side_c", "side_L"))]
    ends = []
    for _, kind, knots in land.load(folder / "paved.csv"):
        if kind in pavement.KINDS:
            half = len(knots) // 2
            ends += [np.array([knots[0], knots[-1]], float), np.array([knots[half - 1], knots[half]], float)]
    met = [end for end in ends if any(inside_polygon(end[:, :2].mean(0) + spread, ring).any() for ring in mouths)]
    assert len(met) >= least
    assert max(end[:, 2].max() for end in met) < 0.04


def test_the_edge_line_stays_off_the_gutter_beside_the_sidewalks():
    front = np.c_[np.linspace(0, 60, 601), np.zeros(601)]
    line = np.c_[np.linspace(-5, 65, 700), 0.38 + 0.03 * np.sin(np.linspace(-5, 65, 700))]
    kept = pavement.kept(line, front)
    along = (kept[:, 0] > 0) & (kept[:, 0] < 60)
    assert kept[along, 1].min() > footpath.GUTTER + build.LINE / 2 + 0.05
    assert np.abs(np.diff(kept[:, 1])).max() < 0.03


@pytest.mark.parametrize("folder", ["akigawa", "circuit"])
def test_no_white_line_lies_on_the_gutter_beside_a_sidewalk(folder):
    data = DATA.parent / folder
    fronts = pavement.fronts(land.load(data / "paved.csv"))
    front = cKDTree(np.concatenate([land.dense_edge(np.c_[line, np.zeros(len(line))], 0.05)[:, :2] for line in fronts]))
    for kind, points, width, _ in verge.load_marks(data / "marks.csv"):
        if kind != "line":
            continue
        line = land.dense_edge(np.c_[points[:, :2], np.zeros(len(points))], 0.05)[:, :2]
        way = np.gradient(line, axis=0)
        side = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
        for shift in (-0.5, 0, 0.5):
            gap = front.query(line + side * shift * width)[0]
            assert (gap > footpath.GUTTER - 0.02).all(), (kind, points[0], round(float(gap.min()), 2))


def test_no_street_tree_stands_on_the_paving_of_a_side_road():
    rings = [np.array(ring, float)[:, :2] for ring in json.loads((DATA / "junctions.json").read_text(encoding="utf-8")).values()]
    with open(DATA / "trees.csv", encoding="utf-8", newline="") as file:
        spots = np.array([[float(row["east"]), float(row["north"])] for row in csv.DictReader(file)])
    assert len(spots) > 100
    assert not any(inside_polygon(spots, ring).any() for ring in rings)


def test_no_wall_or_fence_closes_a_side_road():
    rings = [np.array(ring, float)[:, :2] for name, ring in json.loads((DATA / "junctions.json").read_text(encoding="utf-8")).items() if name.startswith("side_")]
    with open(DATA / "structures.csv", encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["kind"] in ("garden", "pickets", "net", "pipes")]
    assert len(rows) > 50
    for row in rows:
        path = np.array([[float(v) for v in spot.split(":")[:2]] for spot in row["points"].split(";")])
        spots = structures.evened(path, 0.25)
        for ring in rings:
            assert inside_polygon(spots, ring).sum() * 0.25 <= 1.5, row["points"][:40]


def test_no_yard_is_laid_over_a_bank_or_a_retaining_wall():
    if not Path("cache/circuit.pkl").exists():
        pytest.skip("needs the survey")
    ground = land.wide(Path("cache"), area=circuit.AREA)
    lids = land.lids(DATA / "lids.csv")
    with open(DATA / "paved.csv", encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["name"].startswith("yard_") and row["kind"] in ("lot", "concrete", "gravel")]
    for row in rows:
        ring = np.array([[float(v) for v in spot.split(":")[:2]] for spot in row["points"].split(";")])
        east, north = np.meshgrid(*(np.arange(ring[:, k].min(), ring[:, k].max(), 0.5) for k in range(2)))
        spots = np.c_[east.ravel(), north.ravel()]
        spots = spots[inside_polygon(spots, ring)]
        for lid in lids:
            touched = [inside_polygon(spots + step, lid[:, :2]) for step in ([0.4, 0], [-0.4, 0], [0, 0.4], [0, -0.4])]
            spots = spots[~np.any(touched, axis=0)]
        spots = spots + ORIGIN
        rise = [ground.sample(*(spots + step).T) - ground.sample(*(spots - step).T) for step in ([0.4, 0], [0, 0.4])]
        steep = np.nansum(np.hypot(*rise) / 0.8 > 0.8) * 0.25
        assert steep <= max(6.0, 0.03 * len(spots) * 0.25), (row["name"], steep)


def test_signals_look_at_the_cars_they_are_for():
    line = circuit.load(DATA / "lanes.csv", origin=(0, 0))["centre"]
    way = np.gradient(line, axis=0)
    lamps = [thing for thing in structures.load(DATA / "structures.csv") if thing.kind == "signal" and np.hypot(*(thing.points[0][:2] - SIGNALS["文化の森入口"])) > 30]
    assert len(lamps) == 17
    for lamp in lamps:
        tip = lamp.points[-1][:2]
        near = np.hypot(*(line - tip).T).argmin()
        along = way[near] / np.hypot(*way[near])
        angle = np.radians(lamp.facing)
        match = abs(along @ (np.sin(angle), np.cos(angle)))
        assert match > 0.9 if lamp.style.startswith("go") else match < 0.4, lamp


def test_bunkanomori_has_lamps_back_to_back_on_both_corners():
    lamps = [thing for thing in structures.load(DATA / "structures.csv") if thing.kind == "signal" and np.hypot(*(thing.points[0][:2] - SIGNALS["文化の森入口"])) < 30]
    corners = {}
    for lamp in lamps:
        corners.setdefault(tuple(lamp.points[0][:2]), []).append(lamp.facing)
    assert sorted(sorted(int(way) for way in ways) for ways in corners.values()) == [[0], [91, 271], [93, 273], [175]]


def test_no_hedge_grows_in_a_crossroads_or_the_mouth_of_a_side_road():
    from futatsuzuka import junction, roadside
    from futatsuzuka.mesh import inside_polygon

    saved = ROOT / "cache" / "circuit.pkl"
    if not saved.exists():
        pytest.skip("needs the surveyed roads")
    road = pickle.loads(saved.read_bytes())["road"]
    shapes = list(junction.load(DATA / "junctions.json").values())
    rows = [one for one in roadside.trimmed(road, roadside.load(DATA / "roadside.csv"), shapes) if one.kind in roadside.GROWN]
    assert len(rows) > 100
    for one in rows:
        s = np.arange(one.start, one.end, 0.2)
        left, right = (np.stack([np.interp(s, road.s, side[:, k]) for k in (0, 1)], -1) for side in (road.left, road.right))
        away = (left - right if one.side == "left" else right - left) / np.hypot(*(left - right).T)[:, None]
        spots = (left if one.side == "left" else right) + away * one.offsets.mean()
        assert not any(inside_polygon(spots, shape).any() for shape in shapes), (one.kind, one.start, one.side)
