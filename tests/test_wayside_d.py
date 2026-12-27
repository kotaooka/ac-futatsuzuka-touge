import numpy as np
import pytest

from futatsuzuka import structures, wayside_d

UP = np.array([0.0, 1.0, 0.0])
NORTH = structures.heading(0)


def thing(kind, points=((0, 0),), **more):
    return structures.Thing(kind, np.array(points, float), **more)


SAMPLES = {
    "bigmirror": (thing("bigmirror", base=1.0, high=2.3), [[0, 0, 0]]),
    "crosspillar": (thing("crosspillar", high=1.9), [[0, 0, 0]]),
    "crosslamp": (thing("crosslamp", high=7.5), [[0, 0, 0]]),
    "pier": (thing("pier", base=2.2, high=1.6), [[0, 0, 0]]),
    "bluefence": (thing("bluefence", high=1.8), [[0, 0, 0], [2, 0.1, 0], [4, 0.3, 0]]),
    "barrel": (thing("barrel", base=5.0, high=7.0), [[0, 0, 0], [9, 0.2, 0]]),
    "plates": (thing("plates", base=6.0, high=3.0), [[0, 0, 0]]),
    "twinmirror": (thing("twinmirror", high=2.5), [[0, 0, 0]]),
    "railfence": (thing("railfence", high=1.0), [[0, 0, 0], [2, 0.1, 0], [4, 0.3, 0]]),
    "overhead": (thing("overhead", high=7.5), [[0, 0, 0]]),
    "cable": (thing("cable", ((0, 0, 6), (30, 0, 6)), base=4), [[0, 0, 0], [30, 0, 0]]),
    "striped": (thing("striped", base=0.16, high=1.2), [[0, 0, 0], [2, 0, 0]]),
}
HUNG = ("cable", "plates")


def made(kind):
    row, foot = SAMPLES[kind]
    return wayside_d.built(row, np.array(foot, float), NORTH)


def spots(parts):
    return np.concatenate([part[0] for group in parts.values() for part in group])


@pytest.mark.parametrize("kind", wayside_d.KINDS)
def test_every_part_has_sound_faces_and_rests_on_the_ground(kind):
    got, hits = made(kind)
    for parts in got.values():
        for p, uv, n, t in parts:
            assert len(p) == len(uv) == len(n) and t.max() < len(p)
            assert np.isfinite(p).all() and np.isfinite(uv).all()
            assert np.linalg.norm(n, axis=1) == pytest.approx(1.0, abs=1e-3)
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((face * n[t].mean(1)).sum(1) >= -1e-6).all()
    assert (spots(got)[:, 1].min() < 0.05) == (kind not in HUNG)
    assert bool(hits) == (kind not in HUNG)


def test_every_material_is_painted_somewhere():
    painted = set(wayside_d.pictures(lambda a: a, None, 64))
    drawn = {f"sign_{name}" for name in wayside_d.boards(lambda *a, **k: None, None, None, None)}
    known = {"orange", "mirror", "steel", "sill_rust", "wall_concrete", "wall_aged", "lamp_glow", "bolt", "paint_blue", "net_white", "sash_dark", "wire", "sign_hazard"}
    used = {name for kind in wayside_d.KINDS for name in made(kind)[0]}
    assert used <= painted | drawn | known
    assert {f"sign_{name}" for name in wayside_d.NOTICES} <= drawn


def test_the_two_mirrors_look_to_the_left_and_to_the_right():
    glass = made("twinmirror")[0]["mirror"]
    ways = np.array([part[2].mean(0) for part in glass])
    middles = np.array([part[0].mean(0) for part in glass])
    assert (ways @ NORTH > 0.5).all()
    assert ways[0, 0] * middles[0, 0] > 0 and ways[1, 0] * middles[1, 0] > 0
    assert ways[0, 0] * ways[1, 0] < 0


def test_the_arms_reach_over_the_road_on_the_same_side():
    side = np.cross(UP, NORTH)
    lamp = made("crosslamp")[0]
    assert (lamp["wayd_crossing"][0][0] @ side).min() > 0.5
    assert lamp["wayd_crossing"][0][0][:, 1].min() > 7.0
    assert (lamp["wayd_crossing"][0][0] @ side).min() > 2.0
    board = made("overhead")[0]["sign_route_kayakubo"][0][0]
    assert (board @ side).min() > 0.5 and board[:, 1].min() > 5.0


def test_a_barrel_store_is_round_and_as_high_as_it_was_told():
    p = spots(made("barrel")[0])
    assert p[:, 1].max() == pytest.approx(7.06, abs=0.05)
    crown = p[p[:, 1] > 6.99]
    assert np.abs(crown[:, 0] - 4.5).max() < 1.5
    low = p[(p[:, 1] < 0.1)]
    assert low[:, 0].min() == pytest.approx(0, abs=0.05) and low[:, 0].max() == pytest.approx(9, abs=0.05)


def test_the_cables_hang_between_the_poles_and_clear_the_road():
    p = spots(made("cable")[0])
    assert 4.7 < p[:, 1].min() and p[:, 1].max() < 6.1
    assert -0.1 < p[:, 0].min() and p[:, 0].max() < 30.1


def test_a_crossing_lamp_of_either_style_is_painted_and_the_walker_one_stands_on_a_dark_pole():
    painted = set(wayside_d.pictures(lambda a: a, None, 64)) | {"steel", "bolt", "lamp_glow", "sign_crosswalk", "sash_dark", "case_white"}
    for style in ("", "walker"):
        lamp = wayside_d.crosslamp(np.zeros(3), np.array([0.0, 0, 1]), 6.6, style)
        assert set(lamp) <= painted, set(lamp) - painted
        assert ("wayd_dark" in lamp) == (style == "walker")
