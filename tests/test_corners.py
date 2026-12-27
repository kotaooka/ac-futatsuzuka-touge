from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import beacon, corners, forecourt, structures

DATA = Path(__file__).resolve().parents[1] / "data"
TABLES = ("structures.csv", "akigawa/structures.csv", "circuit/structures.csv")
UP = np.array([0.0, 1.0, 0.0])
FOOT = np.zeros(3)
CROSSINGS = {"かやくぼ": ((-1441, -1387), 28, 6), "玉の内": ((-766, -420), 18, 6), "坂本": ((-1175, -704), 24, 6), "日の出団地前の先": ((-1176, -1022), 16, 8), "文化の森入口": ((282, -1658), 18, 6), "西平井": ((146, -1684), 20, 8), "押ボタン 1": ((-1226, -1568), 12, 2), "押ボタン 2": ((-929, -1526), 14, 2), "押ボタン 3": ((-304, -1597), 12, 2), "押ボタン 4": ((-62, -1661), 12, 2), "二ツ塚": ((3, 530), 22, 4)}


def lamps():
    return [thing for table in TABLES for thing in structures.load(DATA / table) if thing.kind in ("signal", "walk")]


def bounds(parts):
    p = np.concatenate([part[0] for part in parts])
    return p.min(0), p.max(0)


@pytest.mark.parametrize("name", CROSSINGS)
def test_people_see_a_lamp_at_both_ends_of_every_crossing(name):
    middle, reach, count = CROSSINGS[name]
    walks = [thing for thing in lamps() if thing.kind == "walk" and np.hypot(*(thing.points[0, :2] - middle)) < reach]
    assert len(walks) == count
    for walk in walks:
        turned = [abs((walk.facing - other.facing + 180) % 360) for other in walks if other is not walk]
        assert min(min(gap, 360 - gap) for gap in turned) < 25, walk.points


def test_no_lamp_is_hidden_behind_its_own_pole():
    for lamp in lamps():
        if len(lamp.points) < 2:
            continue
        face = structures.heading(lamp.facing)[[0, 2]] * [1, -1]
        away = (lamp.points[0] - lamp.points[1])[:2]
        half = 0.62 if lamp.kind == "signal" else 0.21
        assert away @ face < 0 or abs(away @ [-face[1], face[0]]) > half + 0.05, lamp


def test_a_lamp_without_a_pole_hangs_on_one_that_is_there():
    things = [thing for table in TABLES for thing in structures.load(DATA / table)]
    bare = lambda thing: {"shared", "hung"} & set(thing.style.split("+"))
    poles = np.array([thing.points[0, :2] for thing in things if thing.kind == "pole" or (thing.kind in ("signal", "walk") and not bare(thing))])
    for thing in things:
        if thing.kind in ("signal", "walk") and bare(thing):
            assert np.hypot(*(poles - thing.points[0, :2]).T).min() < 0.01, thing


@pytest.mark.parametrize("way", ([1.2, 0, 0], [-1.2, 0, 0], [0, 0, 1.4], [0.8, 0, -0.9]))
def test_a_walk_lamp_hangs_at_the_end_of_its_arm(way):
    face, tip = structures.heading(180), np.array(way, float)
    made = beacon.walk(FOOT, 3.4, face, "stop_lit+push+box", tip=tip)
    low, high = bounds(made["walk_stop_lit"])
    assert np.allclose(((low + high) / 2)[[0, 2]], (tip + face * 0.084)[[0, 2]], atol=1e-6) and (low[1] + high[1]) / 2 == pytest.approx(3.4)
    assert bounds(made["steel"])[1][1] == pytest.approx(4.3)
    assert len(made["sign_push"]) == 1


def test_a_second_walk_lamp_on_an_arm_has_neither_arm_nor_pole():
    face, tip = structures.heading(180), np.array([0.8, 0, 0])
    made = beacon.walk(FOOT, 3.4, face, "go_lit+shared+hung", tip=tip)
    assert "steel" not in made and bounds(made["bracket"])[0][0] > 0.6


def test_a_lamp_on_a_bridge_stands_at_the_height_it_is_given():
    class Low:
        def sample(self, x, _y):
            return np.full(np.shape(x), 5.0)

    row = structures.Thing("walk", np.array([[0.0, 0.0, 12.0], [1.2, 0.0, 12.0]]), 0.0, 3.4, "go_lit+plan_a", 180.0)
    made, _ = structures.gathered([row], Low(), (0, 0))
    assert bounds(made["signal_a_m_go"])[0][1] > 14.5


@pytest.mark.parametrize(("style", "low", "make"), [("shop_rear", 0.5, forecourt.lattice), ("shop_quiet", 0.98, forecourt.screen)])
def test_a_board_on_a_fence_touches_it_and_clears_its_posts(style, low, make):
    face = np.array([0.0, 0.0, 1.0])
    made, _ = corners.clipboard(FOOT, low, face, style)
    fence = make(np.array([[-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]]), 1.84 if style == "shop_quiet" else 1.5, face)
    back = min(part[0][:, 2].min() for part in made["steel"] if np.ptp(part[0][:, 0]) > 0.5)
    front = max(part[0][:, 2].max() for part in fence["pipe_white"] if part[0][:, 1].max() > low + 0.05)
    assert front < back < front + 0.03
    assert min(part[0][:, 2].min() for part in made["steel"]) < 0.0


def test_the_boards_on_the_fences_lie_on_the_line_of_a_fence():
    things = structures.load(DATA / "akigawa" / "structures.csv")
    fences = [structures.evened(thing.points[:, :2], 0.02) for thing in things if thing.kind == "screen"]
    boards = [thing for thing in things if thing.kind == "clipboard"]
    assert {board.style for board in boards} == set(corners.SIZES)
    for board in boards:
        near = min(fences, key=lambda line, at=board.points[0, :2]: np.hypot(*(line - at).T).min())
        k = np.hypot(*(near - board.points[0, :2]).T).argmin()
        assert np.hypot(*(near[k] - board.points[0, :2])) < 0.03
        way = near[min(k + 5, len(near) - 1)] - near[max(k - 5, 0)]
        face = structures.heading(board.facing)[[0, 2]] * [1, -1]
        assert abs(way @ face) / np.hypot(*way) < 0.03


def test_the_town_sign_stands_and_the_orange_one_is_not_drawn_in_its_place():
    row, = [thing for thing in structures.load(DATA / "akigawa" / "structures.csv") if thing.kind == "townsign"]

    class Flat:
        def sample(self, x, _y):
            return np.zeros(np.shape(x))

    made, hits = structures.gathered([row], Flat(), (0, 0))
    assert "sign_info_board" in made and "orange" not in made and len(hits) == 1
    tops = sorted(part[0][:, 1].max() for part in made["sash_dark"])
    assert tops[1] - tops[0] > 0.7


@pytest.mark.parametrize("kind", corners.KINDS)
def test_every_new_shape_stands_on_the_ground_with_its_faces_outward(kind):
    row = structures.Thing(kind, np.array([[0.0, 0.0], [3.0, 0.0]]), 0.0, 1.0 if kind == "crossrail" else 2.6, "shop_rear" if kind == "clipboard" else "", 180.0)
    foot = np.array([[0.0, 0, 0], [3.0, 0, 0]])
    made, hits = corners.built(row, foot, np.array([0.0, 0.0, 1.0]), structures.picture)
    for name, parts in made.items():
        for p, uv, n, t in parts:
            assert np.isfinite(p).all() and np.isfinite(uv).all() and t.max() < len(p), name
            turn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((turn * n[t].mean(1)).sum(1) > -1e-9).all(), name
    assert bool(hits) == (kind != "clipboard")
