import pickle
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import akigawa, houses, junction, roadside, structures, verge
from futatsuzuka.grid import ORIGIN, to_plane
from futatsuzuka.kn5 import Material

ROOT = Path(__file__).resolve().parents[1]
CACHE, DATA = ROOT / "cache", ROOT / "data" / "akigawa"
measured = pytest.mark.skipif(not (CACHE / "akigawa.pkl").exists(), reason="needs the survey data")
SIGNAL = (35.7450616, 139.2376243)


@pytest.fixture(scope="module")
def road():
    return pickle.loads((CACHE / "akigawa.pkl").read_bytes())["road"]


@measured
def test_the_road_to_the_last_signal_has_the_specified_length_and_fall(road):
    k = np.hypot(*(road.centre - np.array(to_plane(*SIGNAL))).T).argmin()
    assert 2930 < road.s[k] < 3040
    assert 109 < road.heights[0].mean() - road.heights[k].mean() < 117


@measured
def test_the_road_never_jumps_and_is_never_too_steep(road):
    grade = np.gradient(road.heights.mean(1), road.s)
    assert np.abs(grade).max() < 0.12 and np.abs(np.gradient(grade, road.s)).max() < 0.01
    assert 6.5 < road.width.min() and road.width.max() < 14


@measured
def test_the_road_begins_exactly_at_the_mouth_of_the_junction(road):
    class Flat:
        def sample(self, east, north, order=1):
            return np.full(np.shape(east), 304.0)

    made = akigawa.fitted(road, Flat())
    assert np.allclose(made.left[0] - ORIGIN, akigawa.MOUTH[0]) and np.allclose(made.right[0] - ORIGIN, akigawa.MOUTH[1])
    assert made.s[-1] <= akigawa.END and np.hypot(*np.diff(made.centre, axis=0).T).max() < 1.2
    assert np.allclose(made.heights[0], 304.0)


def test_the_mouth_is_an_edge_of_the_junction():
    shape = junction.load(ROOT / "data" / "junctions.json", (0, 0))["t"].tolist()
    k = shape.index(list(akigawa.MOUTH[0]))
    assert shape[k + 1] == list(akigawa.MOUTH[1])


def test_every_thing_on_the_new_road_says_where_it_came_from():
    for name in ("lanes", "surface", "marks", "roadside", "structures"):
        rows = (DATA / f"{name}.csv").read_text(encoding="utf-8").splitlines()
        assert len(rows) > 3 and all(row.rsplit(",", 1)[1].strip('"') for row in rows)


@measured
def test_no_building_stands_on_the_new_road_or_its_junctions(road):
    from futatsuzuka.mesh import inside_polygon

    ring = np.r_[road.left, road.right[::-1]] - ORIGIN
    shapes = [ring, *(s for name, s in junction.load(DATA / "junctions.json", (0, 0)).items() if name != "store")]
    corners = np.concatenate([t.points[:, :2] for t in structures.load(DATA / "structures.csv") if t.kind in ("block", "hip")])
    assert not any(inside_polygon(corners, shape).any() for shape in shapes)


def test_the_tables_of_the_new_road_can_be_read():
    assert roadside.load(DATA / "roadside.csv") and verge.load_marks(DATA / "marks.csv") and roadside.load_surface(DATA / "surface.csv")


def test_the_walls_beside_the_main_road_are_hardly_stained():
    grain = np.ones((1024, 1024, 1))
    made = houses.fresh(lambda a: np.asarray(a, float), grain)
    for name in ("mortar", "cream", "light"):
        wall = made[f"wall_{name}_fresh"].mean(2)
        assert ((wall / np.median(wall, 1, keepdims=True))[:, 100:-100] < 0.88).mean() < 0.02


def test_only_the_named_materials_are_repainted():
    made = akigawa.repainted([Material("yellow", "ksPerPixel", {}, {"txDiffuse": "yellow.dds"}), Material("white", "ksPerPixel", {}, {"txDiffuse": "white.dds"})])
    assert [m.textures["txDiffuse"] for m in made] == ["yellow_deep.dds", "white.dds"]
