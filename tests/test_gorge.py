from types import SimpleNamespace

import numpy as np
import pytest

from futatsuzuka import build, gorge
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.structures import Thing


@pytest.fixture
def dam():
    side = (np.arange(320) + 0.5) * 0.25 - 40
    level = np.clip(106 - (np.abs(side) - 5) * 1.5, 100, 106)
    return Raster(np.tile(level[::-1, None], (1, 400)).astype(np.float32), ORIGIN[0] - 50, ORIGIN[1] + 40, 0.25)


@pytest.fixture
def bridge():
    x = np.linspace(-10, 10, 21)
    return Thing("bridge", np.c_[x, 0 * x, 0 * x + 106.0], 0.0, 1.3)


def level(raster, x, y):
    return float(raster.sample(np.array([x + ORIGIN[0]]), np.array([y + ORIGIN[1]]))[0])


def test_the_dam_under_a_bridge_is_dug_out(dam, bridge):
    dug = gorge.beneath(dam, [bridge])
    for x in (-8, 0, 8):
        assert level(dug, x, 0) < 101
    assert level(dug, -14, 0) == pytest.approx(level(dam, -14, 0), abs=1e-3)
    assert level(dug, 0, 20) == pytest.approx(100, abs=1e-3)


def test_new_ground_faces_up_and_fills_the_opening(dam, bridge):
    gap = gorge.gaps([bridge])[0]
    points, tris = gorge.sheet(gap, gorge.beneath(dam, [bridge]))
    a, b, c = (points[tris[:, k], :2] for k in range(3))
    area = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    assert (area > 0).all()
    assert area.sum() == pytest.approx(20 * 2 * (gap.wide + gorge.LAP), rel=0.01)


def test_end_walls_reach_from_the_bank_to_below_the_ground(dam, bridge):
    gap = gorge.gaps([bridge])[0]
    walls = gorge.abutments(gap, dam, gorge.beneath(dam, [bridge]))
    points = np.concatenate([wall[0] for wall in walls])
    assert points[:, 1].min() < 100
    assert points[:, 1].max() <= 106.2
    fronts = [wall for wall in walls if abs(wall[2][0, 1]) < 0.5]
    outer = [max((wall for wall in fronts if np.sign(wall[0][:, 0].mean()) == side), key=lambda wall: abs(wall[0][:, 0].mean())) for side in (-1, 1)]
    inner = [min((wall for wall in fronts if np.sign(wall[0][:, 0].mean()) == side), key=lambda wall: abs(wall[0][:, 0].mean())) for side in (-1, 1)]
    assert [round(float(wall[2][0, 0])) for wall in inner] == [1, -1]
    assert [round(float(wall[2][0, 0])) for wall in outer] == [-1, 1]


def test_paving_beside_the_bridge_is_left_standing(dam, bridge):
    corner = np.array([[-10, 4], [-4, 4], [-4, 8], [-10, 8]], float) + ORIGIN
    dug = gorge.beneath(dam, [bridge], [corner])
    assert level(dug, -7, 5) == pytest.approx(level(dam, -7, 5), abs=1e-3)
    assert level(dug, 5, 5) < (level(dam, 5, 5) + 100) / 2
    points, tris = gorge.sheet(gorge.gaps([bridge])[0], dug, [corner])
    assert not gorge.within(points[:, :2][tris].mean(1), [corner * 0.999 + corner.mean(0) * 0.001]).any()


def test_paving_that_hung_over_the_bank_is_held_up(dam, bridge):
    x = np.linspace(-40, 40, 81)
    road = SimpleNamespace(centre=np.c_[x, 0 * x] + ORIGIN, heights=np.full((81, 2), 106.0))
    corner = np.array([[-16, -2], [-8, -2], [-8, 9], [-16, 9]], float) + ORIGIN
    held = gorge.propped(dam, [bridge], [corner], road)
    assert level(held, -12, 8) == pytest.approx(106, abs=0.3)
    assert level(held, -12, 14) == pytest.approx(level(dam, -12, 14), abs=1e-3)


def test_a_step_between_two_sheets_of_ground_is_closed_from_both_sides():
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    points = np.r_[np.c_[corners, np.full(4, 5.0)], np.c_[corners + [1.05, 0], np.full(4, 4.4)]]
    tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    hung, flap = build.hem(points, tris, [np.array([[1.0, -5], [9, -5], [9, 6], [1.0, 6]])], reach=0.3)
    upright = hung[flap]
    step = np.isclose(upright[..., 0], 1.0).all(1)
    assert step.sum() == 4 and upright[step][..., 2].min() < 4.4 and upright[step][..., 2].max() == 5.0
    facing = np.cross(upright[step][:, 1] - upright[step][:, 0], upright[step][:, 2] - upright[step][:, 0])[:, 0]
    assert (facing > 0).any() and (facing < 0).any()
