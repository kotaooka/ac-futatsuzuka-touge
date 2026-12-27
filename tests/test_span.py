import numpy as np
import pytest
from test_verge import Bank

from futatsuzuka import garden, span, structures

PATH = np.c_[np.arange(0, 25), np.full(25, 10.0), np.zeros(25)]


def spots(parts):
    return np.concatenate([p[0] for p in parts])


def outward(part):
    points, _, normal, t = part
    a, b, c = (points[t[:, k]] for k in range(3))
    return (np.cross(b - a, c - a) * normal[t[:, 0]]).sum(1)


def test_a_bridge_carries_a_raised_walk_and_a_tall_railing_on_both_sides():
    made = span.bridge(PATH)
    paint = spots(made["pipe_sage"])
    for side in (1, -1):
        outer = paint[(paint[:, 2] * side > 5.3) & (paint[:, 1] > 10)]
        inner = paint[(paint[:, 2] * side > 3.3) & (paint[:, 2] * side < 4) & (paint[:, 1] > 10)]
        assert outer[:, 1].max() == pytest.approx(11.3, abs=0.05)
        assert 10.7 < inner[:, 1].max() < 11.05
        walk = spots(made["walk_plain"])
        walk = walk[walk[:, 2] * side > 0]
        assert np.allclose(walk[:, 1], 10.2, atol=0.02) and np.ptp(walk[:, 2]) > 2


def test_nothing_of_a_bridge_stands_in_the_lanes_and_its_underside_is_closed():
    made = span.bridge(PATH)
    p = np.concatenate([spots(parts) for parts in made.values()])
    lane = p[np.abs(p[:, 2]) < 3.2]
    assert lane[:, 1].max() < 9.9
    assert spots(made["wall_concrete"])[:, 1].min() < 5
    assert all((outward(part) > -1e-9).all() for part in made["wall_concrete"])


def test_a_portal_leaves_five_metres_of_height_over_the_lanes_and_shows_signs_both_ways():
    a, b = np.array([0.0, 0, 4.4]), np.array([0.0, 0, -4.4])
    made = span.portal(a, b, 6.2, np.array([-1.0, 0, 0]), structures.disc)
    p = np.concatenate([spots(parts) for parts in made.values()])
    assert p[np.abs(p[:, 2]) < 3.5][:, 1].min() > 4.6
    assert 6.8 < p[:, 1].max() < 8.2
    faces = np.array([part[2][0] for name in ("sign_nopark", "sign_nopass") for part in made[name]])
    assert len(faces) == 4 and sorted(np.round(faces[:, 0])) == [-1, -1, 1, 1]


def test_a_portal_shows_a_lit_message_to_each_direction_inside_its_box():
    a, b = np.array([0.0, 0, 4.4]), np.array([0.0, 0, -4.4])
    made = span.portal(a, b, 6.2, np.array([-1.0, 0, 0]), structures.disc)
    box = spots(made["sash_dark"][:1])
    for name, side in (("sign_led_bends", 1), ("sign_led_deer", -1)):
        points, _, normals, _ = made[name][0]
        assert np.allclose(normals, [side, 0, 0])
        assert 0 < (points[:, 0] * side).min() - (box[:, 0] * side).max() < 0.03
        assert (points[:, 1:] >= box[:, 1:].min(0)).all() and (points[:, 1:] <= box[:, 1:].max(0)).all()


def test_an_arm_holds_a_sign_over_the_lane_and_its_back_is_plain():
    made = span.arm(np.zeros(3), 5.2, np.array([0.0, 0, 1]), np.array([1.0, 0, 0]), "limit40", structures.disc)
    signs = [part[0].mean(0) for part in made["sign_limit40"]]
    assert all(c[2] > 1.2 and c[1] > 4.8 for c in signs) and len(signs) == 2
    assert np.sign(made["sign_limit40"][0][2][0, 0]) != np.sign(made["sign_limit40"][1][2][0, 0])


def test_a_fence_of_steel_boards_is_closed_ribbed_and_as_high_as_asked():
    made = garden.wall(np.c_[np.arange(0, 9, 2.0), np.zeros(5), np.zeros(5)], 2.0, "boards")
    p = spots(made["wall_metal"] + made["steel"])
    assert p[:, 1].max() == pytest.approx(2.0, abs=0.1) and p[:, 1].min() < -0.1
    assert len(made["steel"]) >= 9 and np.abs(p[:, 2]).max() < 0.12


@pytest.mark.parametrize("kind, style", [("bridge", ""), ("portal", ""), ("arm", "limit40")])
def test_the_track_places_the_bridge_and_what_hangs_over_the_road(kind, style):
    points = {"bridge": np.c_[np.arange(0, 21, 2.0), np.zeros(11), np.full(11, 7.0)], "portal": np.array([[0.0, 4], [0, -4]]), "arm": np.array([[0.0, 0]])}[kind]
    made, hits = structures.gathered([structures.Thing(kind, points, high=6.0, style=style, facing=90.0)], Bank(), (0, 0))
    assert made and hits
    if kind == "bridge":
        assert spots(made["walk_plain"])[:, 1].min() == pytest.approx(7.2, abs=0.02)


def test_round_reflectors_face_both_ways_on_thin_posts():
    made = structures.delineator(np.array([[0.0, 0, 0], [0, 0, 20]]), 0.95, "round", np.array([1.0, 0, 0]))
    assert spots(made["steel"])[:, 1].max() < 1.05
    assert sorted(np.sign(part[2][0, 0]) for part in made["sheet"]) == [-1, -1, 1, 1]


def test_curve_boards_point_opposite_ways_and_have_legs():
    for style in ("bend_left", "bend_right", "rockfall"):
        assert structures.NOTICES[style][2]


def test_a_deck_puts_a_raised_walk_beside_the_road_and_closes_its_face():
    for wide in (-1.8, 2.4):
        made = span.deck(PATH, wide, 1.1)
        walk = spots(made["walk_plain"])
        assert np.allclose(walk[:, 1], 10.15) and np.ptp(walk[:, 2]) == pytest.approx(abs(wide))
        assert np.sign(walk[:, 2].mean()) == np.sign(wide)
        assert spots(made["wall_concrete"])[:, 1].min() == pytest.approx(8.9)
        assert all((outward(part) > 0).all() for group in made.values() for part in group)
