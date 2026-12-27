import itertools

import numpy as np
import pytest

from futatsuzuka import build, river, span, structures
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.mesh import inside_polygon


@pytest.fixture
def valley():
    y = 40 - (np.arange(320) + 0.5) * 0.25
    ground = np.tile((100 + 0.02 * np.abs(y))[:, None], (1, 400)).astype(np.float32)
    return Raster(ground, ORIGIN[0] - 50, ORIGIN[1] + 40, 0.25)


@pytest.fixture
def line():
    x = np.arange(-40, 41, 3.0)
    return river.fine(np.c_[x, 0 * x, 100.2 - x * 0.005, 0 * x + 6.0])


def level(raster, x, y):
    return float(raster.sample(np.array([x + ORIGIN[0]]), np.array([y + ORIGIN[1]]))[0])


def test_bed_lies_under_the_water_and_banks_stay(valley, line):
    cut = river.carved(valley, [line])
    assert level(cut, 0, 0) == pytest.approx(100.2 - river.DEEP, abs=0.03)
    assert level(cut, 0, 2.0) < 100.2 - 0.15
    assert level(cut, 0, 5) == pytest.approx(level(valley, 0, 5), abs=1e-3)
    assert level(valley, 0, 0) == pytest.approx(100, abs=0.01)


def test_carving_only_lowers(valley, line):
    assert (river.carved(valley, [line]).array <= valley.array + 1e-4).all()


def test_water_is_level_across_and_faces_up(valley, line):
    water = [m for m in river.surface("t", line, river.carved(valley, [line]), np.zeros((1, 2))) if m.material == "water"]
    assert water
    for mesh in water:
        p, tris = mesh.points, mesh.triangles
        assert np.ptp(p.reshape(-1, 3, 3)[..., 1], axis=1).max() < 1e-4
        assert (np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])[:, 1] > 0).all()


def test_stones_stand_only_near_a_crossing(valley, line):
    cut = river.carved(valley, [line])
    assert river.stones(line, np.empty((0, 2)), cut) == []
    near = river.stones(line, np.array([[0.0, 0.0]]), cut)
    assert len(near) > 20


def test_streams_run_downhill():
    for path in river.load("data/rivers.csv").values():
        assert (np.diff(path[:, 2]) <= 1e-6).all()
        assert path[:, 3].min() > 3


def test_water_reflects():
    assert build.material("water").shader == "ksPerPixelReflection"


@pytest.mark.parametrize("make", [span.balustrade, span.looped])
def test_bridge_fences_keep_to_their_height(make):
    foot = np.array([[0.0, 0, 0], [2, 0, 0], [4, 0.1, 0], [6, 0.1, 0]])
    parts = np.concatenate([part[0] for made in make(foot, 1.0).values() for part in made])
    assert 0.95 < parts[:, 1].max() < 1.25
    assert np.abs(parts[:, 2]).max() < 0.1


def test_deck_outline_covers_its_walk():
    deck = structures.Thing("deck", np.array([[0.0, 0, 5], [10, 0, 5]]), 1.5, 0.3)
    ring = span.outlines([deck], 0.4)[0]
    top = np.concatenate([part[0] for part in span.floors([deck])])
    assert inside_polygon(np.c_[top[:, 0], -top[:, 2]] * [0.98, 1] + [0.1, 0], ring).all()


@pytest.mark.parametrize("step", [0.0, 0.08, -0.06])
def test_a_plate_bridges_the_joint_between_deck_and_walk(step):
    deck = structures.Thing("deck", np.array([[0.0, 0, 5], [10, 0, 5]]), 1.5, 0.3)
    floor = Raster(np.full((80, 120), 5.15 + step, np.float32), ORIGIN[0] - 10, ORIGIN[1] + 10, 0.25)
    made = span.joints([deck], floor, ORIGIN)
    assert set(made) == {"walk_plain", "wall_concrete"}
    plates = made["walk_plain"]
    assert len(plates) == 2
    for p, _, _, _ in plates:
        assert min(p[:, 1]) > 5.15 + min(step, 0)
        assert max(p[:, 1]) < 5.15 + max(step, 0) + 3 * span.PLATE
        assert np.ptp(p[:, 0]) > 0.2


def test_no_plate_hangs_over_a_drop():
    deck = structures.Thing("deck", np.array([[0.0, 0, 5], [10, 0, 5]]), 1.5, 0.3)
    floor = Raster(np.full((80, 120), 2.0, np.float32), ORIGIN[0] - 10, ORIGIN[1] + 10, 0.25)
    assert span.joints([deck], floor, ORIGIN) == {}


def test_the_pieces_of_a_bending_bank_meet_without_a_notch(valley):
    turn = np.linspace(-0.9, 0.9, 61)
    bend = river.fine(np.c_[25 * np.sin(turn), 25 * np.cos(turn) - 25, 0 * turn + 100.2, 0 * turn + 6.0])
    made = [m for m in river.surface("a", bend, valley, bend[:, :2]) if m.name.startswith("RIVERBED")]
    assert len(made) > 1
    for one, two in itertools.pairwise(made):
        assert np.allclose(one.points[-11:], two.points[:11], atol=1e-3)
