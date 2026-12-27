from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from test_lane import surveyed

from futatsuzuka import lap, track
from futatsuzuka.grid import ORIGIN


@cache
def solved(name):
    home, linked, looped, ground = surveyed()
    roads = {"home": home, "far": linked, "loop": looped}
    return lap.fast_lap(roads, track.LAYOUTS[name], ground), roads, track.LAYOUTS[name]


@pytest.fixture(scope="module", params=["full_lap", "full_lap_reverse"])
def made(request):
    return solved(request.param)


def turn(flat):
    a, b = flat - np.roll(flat, 1, 0), np.roll(flat, -1, 0) - flat
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))


def test_the_lap_closes_without_a_gap_step_or_kink(made):
    p = made[0].points["position"].astype(float)
    move = np.roll(p, -1, 0) - p
    gap = np.linalg.norm(move, axis=1)
    assert 1.3 < gap.min() and gap.max() < 1.7
    assert np.abs(move[:, 1] / gap).max() < 0.13
    assert abs(abs(turn(p[:, [0, 2]]).sum()) - 2 * np.pi) < 0.01
    assert 7300 < gap.sum() < 7900


def test_the_racing_line_stays_on_the_tarmac_and_cuts_the_bends(made):
    line, roads, _ = made
    spot = line.points["position"][:, [0, 2]] * [1, -1] + ORIGIN
    used = []
    for road, first, last in ((roads["home"][0], 40, 1300), (roads["far"][0], 80, 2900), (roads["loop"][0], 60, 2980)):
        for i in np.flatnonzero((road.s > first) & (road.s < last))[::10]:
            k = np.hypot(*(spot - road.centre[i]).T).argmin()
            out = road.left[i] - road.right[i]
            wide = np.hypot(*out)
            away = (spot[k] - road.right[i]) @ out / wide
            assert lap.HALF < away < wide - lap.HALF
            used.append(abs(away / wide - 0.5))
    assert np.percentile(used, 90) > 0.2


def test_the_line_reports_the_room_that_is_left_on_each_side(made):
    line, roads, layout = made
    down = next(leg[1] for leg in layout["lap"] if leg[0] == "home") > 0
    road = roads["home"][0]
    spot = line.points["position"][:, [0, 2]] * [1, -1] + ORIGIN
    for i in np.flatnonzero((road.s > 100) & (road.s < 1200))[::20]:
        k = np.hypot(*(spot - road.centre[i]).T).argmin()
        for edge, side in ((road.left, "side_left" if down else "side_right"), (road.right, "side_right" if down else "side_left")):
            assert line.extra[side][k] < np.hypot(*(edge[i] - spot[k])) + 0.35


def test_the_cars_line_up_behind_the_line_and_face_the_way_of_the_lap(made):
    line, roads, layout = made
    nodes = {n.name: n.matrix for n in track.lap_nodes(roads, layout)}
    p, way = line.points["position"].astype(float), line.extra["forward"].astype(float)
    middle = (nodes["AC_TIME_0_L"][3, :3] + nodes["AC_TIME_0_R"][3, :3]) / 2
    assert np.hypot(*(p[0] - middle)[[0, 2]]) < 4
    for i in range(layout["pits"]):
        spot = nodes[f"AC_START_{i}"]
        near = np.hypot(p[:, 0] - spot[3, 0], p[:, 2] - spot[3, 2]).argmin()
        assert near > len(p) - 100
        assert spot[2, :3] @ way[near] > 0.95
        assert (middle - spot[3, :3]) @ spot[2, :3] > 4
    assert {f"AC_TIME_{i}_{side}" for i in range(3) for side in "LR"} <= set(nodes)


def test_a_car_sent_back_to_the_pits_does_not_block_the_line(made):
    line, roads, layout = made
    nodes = {n.name: n.matrix for n in track.lap_nodes(roads, layout)}
    p = line.points["position"].astype(float)
    road = roads["far"][0]
    for i in range(layout["pits"]):
        spot = nodes[f"AC_PIT_{i}"][3, :3]
        assert np.hypot(p[:, 0] - spot[0], p[:, 2] - spot[2]).min() > 2.4
        ground = spot[[0, 2]] * [1, -1] + ORIGIN
        assert 0.9 < min(np.hypot(*(edge - ground).T).min() for edge in (road.left, road.right)) < 1.4


def test_the_line_goes_round_a_post_that_stands_in_its_way():
    line = np.c_[np.zeros(80), np.zeros(80), -np.arange(80) * 2.0]
    post = np.array([[-1.5, 0.5, -80.0], [2.0, 3.0, -40.0], [0.4, 0.05, -20.0]])
    space = lap.clearance(line, post)
    assert space[40].tolist() == pytest.approx([1.5, lap.REACH])
    assert space[20].tolist() == [lap.REACH, lap.REACH]
    assert space[10].tolist() == [lap.REACH, lap.REACH]


def test_only_collision_meshes_count_as_barriers():
    def mesh(name):
        return SimpleNamespace(name=name, points=np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0.0]]), triangles=np.array([[0, 1, 2]]))

    found = lap.barriers([mesh("1WALL_a"), mesh("hedge")])
    assert np.diff(np.unique(found[:, 0])).max() < 0.5
    assert len(lap.barriers([mesh("hedge")])) == 0


def test_the_reverse_lap_runs_the_other_way():
    turned = [turn(solved(name)[0].points["position"][:, [0, 2]].astype(float)).sum() for name in ("full_lap", "full_lap_reverse")]
    assert turned[0] == pytest.approx(-turned[1], abs=0.02)
