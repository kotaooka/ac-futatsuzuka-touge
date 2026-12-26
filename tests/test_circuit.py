import json
import pickle
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from test_roadside import straight

from futatsuzuka import build, circuit, junction, land, structures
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


def test_both_bridges_have_a_walk_and_a_railing_on_either_side():
    things = structures.load(ROOT / "data" / "circuit" / "structures.csv")
    decks = [t for t in things if t.kind == "deck" and t.style != "under"]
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
    assert len(walks) == 4
    for thing in walks:
        rim = to_track(thing.points, (0, 0))
        away = np.linalg.norm(points[:, None] - (rim + [0, 0.15, 0])[None], axis=2).min(0)
        assert away.max() < 0.02


def test_the_walk_before_the_first_bridge_meets_its_deck():
    walk = next(knots for name, _, knots in land.load(ROOT / "data" / "circuit" / "paved.csv") if name == "walk_r350")
    deck = next(thing for thing in structures.load(ROOT / "data" / "circuit" / "structures.csv") if thing.kind == "deck" and thing.base == 1.95)
    assert np.hypot(*(np.asarray(walk)[:, :2] - deck.points[0, :2]).T).min() < 0.6
