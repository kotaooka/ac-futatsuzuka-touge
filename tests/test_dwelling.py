import numpy as np
import pytest

from futatsuzuka import build, dwelling, houses
from futatsuzuka.structures import Thing


def home(style="cream/slate", eave=5.7, long=9.0, deep=7.0, x=0.0, **extra):
    points = np.array([[x, 0, eave], [x + long, 0, eave], [x + long, deep, eave], [x, deep, eave]], float)
    return Thing("house", points, 0.0, eave + 1.9, style, 180.0, {"steps": [-0.05] * 4, "short": [0.0] * 3} | extra)


def names(**how):
    return set().union(*(houses.house(home(x=20.0 * k, **how))[0] for k in range(12)))


def test_a_house_near_the_road_has_its_small_parts():
    assert {"fine_white", "fine_dark", "fine_steel", "antenna", "bottle"} <= names()


def test_a_house_far_from_the_road_stays_plain():
    assert not {"fine_steel", "antenna", "bottle"} & names(far=True)


def test_nothing_hangs_over_a_road_or_a_walk():
    for k in range(20):
        made = houses.house(home(x=20.0 * k, short=[0.0, 1.0, 0.0], steps=[houses.TAKEN] * 4))[0]
        reach = max(part[0][part[0][:, 1] < 4.5][:, 2].max(initial=0) for parts in made.values() for part in parts)
        assert reach < 0.4, k


def test_every_part_has_a_triangle_facing_its_normal():
    for style in ("cream/slate", "mortar/kawara", "greige/white+lean", "light/kawara+hip"):
        for name, parts in houses.house(home(style))[0].items():
            for p, _, n, t in parts:
                turn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
                size = np.linalg.norm(turn, axis=1)
                keep = size > 1e-9
                assert ((turn * n[t[:, 0]]).sum(1)[keep] > 0).mean() > 0.95, (style, name)


def test_small_parts_are_not_drawn_from_afar():
    for name in ("fine_white", "fine_dark", "fine_steel", "antenna"):
        assert 0 < build.SEEN[name] <= 200
        assert build.SAME[name] in ("trim_white", "sash_dark", "steel")


def test_an_old_hip_roof_becomes_a_house_that_looks_at_the_road():
    ring = np.array([[0, 0, 5.5], [10, 0, 5.5], [10, 8, 5.5], [0, 8, 5.5]], float)
    made = dwelling.converted(Thing("hip", ring, 0.0, 7.5, "siding/grey"), np.array([[5.0, -20.0], [80.0, 0.0]]))
    assert made.kind == "house"
    assert made.facing == pytest.approx(180.0, abs=0.01)
    assert np.ptp(made.points[:, 0]) == pytest.approx(10 - 2 * dwelling.OVERHANG, abs=0.3)
    assert "hip" in made.style.split("+")


def test_a_hall_with_a_hip_roof_is_left_alone():
    ring = np.array([[0, 0, 5.5], [10, 0, 5.5], [10, 8, 5.5], [0, 8, 5.5]], float)
    thing = Thing("hip", ring, 0.0, 7.5, "window/grey")
    assert dwelling.converted(thing, np.array([[5.0, -20.0]])) is thing


def test_fittings_keep_clear_of_windows():
    taken = dwelling.Placed()
    taken.add(np.array([1.0, 2.0, 0.0]), 1.6, 1.0)
    assert not taken.free(np.array([1.6, 2.2, 0.0]), 0.3, 0.3)
    assert taken.free(np.array([1.0, 3.5, 0.0]), 0.3, 0.3)
