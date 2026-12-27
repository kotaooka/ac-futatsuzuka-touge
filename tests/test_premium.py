import numpy as np
import pytest

from futatsuzuka import premium, structures

UP = np.array([0.0, 1.0, 0.0])
NORTH = structures.heading(0)


def spots(made):
    return np.concatenate([part[0] for parts in made.values() for part in parts])


def thing(kind, **more):
    return structures.Thing(kind, np.zeros((1, 2)), **more)


SAMPLES = {
    "parting": (thing("parting", high=2.0, style="wall_block"), [[0, 0, 0], [6, 0.3, 0], [6, 0.1, 5]]),
    "bay": (thing("bay", base=4.0, high=1.6, style="sand+crush"), [[0, 0, 0], [8, 0, 0]]),
    "heap": (thing("heap", base=5.0, high=1.2, style="soil"), [[0, 0, 0]]),
    "skip": (thing("skip", base=3.0, high=1.3, style="crush"), [[0, 0, 0]]),
    "hut": (thing("hut", base=2.2, high=2.2, style="trim_white"), [[0, 0, 0]]),
    "stops": (thing("stops"), [[0, 0, 0], [2.5, 0, 0]]),
    "posts": (thing("posts", high=0.85), [[0, 0, 0], [2, 0, 0]]),
    "tarp": (thing("tarp", base=5.0, high=1.3, style="5"), [[0, 0, 0]]),
    "digger": (thing("digger"), [[0, 0, 0]]),
    "bench": (thing("bench", base=1.5), [[0, 0, 0]]),
    "load": (thing("load", base=4.0, high=1.4, style="pipes"), [[0, 0, 0], [6, 0, 0]]),
}


@pytest.mark.parametrize("kind", premium.KINDS)
def test_every_part_has_sound_faces_and_rests_on_the_ground(kind):
    row, foot = SAMPLES[kind]
    made, hits = premium.built(row, np.array(foot, float), NORTH)
    for parts in made.values():
        for p, uv, n, t in parts:
            assert len(p) == len(uv) == len(n) and t.max() < len(p)
            assert np.isfinite(p).all() and np.isfinite(uv).all()
            assert np.linalg.norm(n, axis=1) == pytest.approx(1.0, abs=1e-3)
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((face * n[t].mean(1)).sum(1) >= -1e-6).all()
    assert spots(made)[:, 1].min() < 0.05
    assert hits or kind == "stops"


def test_a_parting_wall_is_level_and_closed_at_its_corner():
    foot = np.array([[0, 0, 0], [6, 0.4, 0], [6, 0.1, 5]], float)
    made, _ = premium.parting(foot, 2.0, "wall_block")
    p = spots(made)
    assert p[:, 1].max() == pytest.approx(2.4)
    assert p[:, 1].min() < -0.3
    corner = [6 + 0.105, 2.4, -0.105]
    assert np.linalg.norm(p - corner, axis=1).min() < 1e-6


def test_a_nearly_straight_wall_loses_its_small_kinks():
    foot = np.array([[0, 0, 0], [2, 0, 0.01], [4, 0, 0]], float)
    assert len(premium.straight(foot)) == 2
    bent = np.array([[0, 0, 0], [2, 0, 0.5], [4, 0, 0]], float)
    assert len(premium.straight(bent)) == 3


@pytest.mark.parametrize("style", ["pipes", "pipes_white", "timbers", "forms", "frames"])
def test_a_load_stays_inside_the_size_it_was_given(style):
    foot = np.array([[0, 0, 0], [6, 0, 0]], float)
    made, _ = premium.load(foot, 3.6, 1.4, style)
    p = spots(made)
    assert np.abs(p[:, 2]).max() < 1.95
    assert -0.15 < p[:, 0].min() and p[:, 0].max() < 6.15
    assert 0.9 < p[:, 1].max() < 1.65


def test_a_pipe_can_be_seen_from_its_end_and_from_inside():
    p, _, _, t = premium.tube(np.zeros(3), np.array([3.0, 0, 0]), 0.3)
    middle = p[t].mean(1)
    way = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    inside = np.hypot(middle[:, 1], middle[:, 2]) < 0.27
    assert ((way[inside] * middle[inside] * [0, 1, 1]).sum(1) < 0).any()
    assert (way[:, 0] < -1e-6).any() and (way[:, 0] > 1e-6).any()


def test_the_wheel_stops_come_in_pairs_across_the_bay():
    made, _ = premium.stops(np.zeros((1, 3)), NORTH)
    p = spots(made)
    assert np.ptp(p[:, 0]) == pytest.approx(1.8, abs=0.02)
    assert np.ptp(p[:, 2]) < 0.17


def test_the_new_materials_are_all_painted():
    got = premium.pictures(lambda a: a, None, 64)
    for row, foot in SAMPLES.values():
        used = premium.built(row, np.array(foot, float), NORTH)[0]
        assert {name for name in used if name.startswith("yard_")} <= set(got)
