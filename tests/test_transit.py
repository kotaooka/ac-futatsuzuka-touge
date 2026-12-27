from types import SimpleNamespace

import numpy as np
import pytest

from futatsuzuka import structures, transit

FOOT, FACE = np.array([3.0, 10.0, -5.0]), np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("style", transit.STOPS)
def test_a_bus_stop_is_a_pole_with_a_round_head_above_its_timetable(style):
    made = transit.stop(FOOT, 2.75, FACE, style)
    head, board = (np.concatenate([p[0] for p in made[name]]) - FOOT for name in ("sign_bus_head", f"sign_bus_{style}"))
    assert np.ptp(head[:, 0]) == pytest.approx(2 * transit.HEAD, abs=0.01) and head[:, 1].max() == pytest.approx(2.75, abs=0.01)
    assert board[:, 1].max() < head[:, 1].min() and board[:, 1].min() > 1.0


def test_its_timetable_reads_from_both_directions():
    made = transit.stop(FOOT, 2.75, FACE, "community")
    for points, uv, normal, _ in made["sign_bus_community"]:
        right = np.cross([0, 1, 0], normal[0])
        assert np.corrcoef(points @ right, uv[:, 0])[0, 1] > 0.99
        assert (points[:, 2] - FOOT[2]).mean() * normal[0, 2] > 0.07


def test_its_case_is_closed_and_every_face_looks_outward():
    made = transit.stop(FOOT, 2.75, FACE, "plain")
    middle = np.concatenate([p[0] for p in made["sash_dark"]]).mean(0)
    for points, _, _, t in made["sash_dark"]:
        a, b, c = (points[t[:, k]] for k in range(3))
        assert (((a + b + c) / 3 - middle) * np.cross(b - a, c - a)).sum(1).min() > 0


def test_a_car_cannot_pass_through_a_bus_stop():
    thing = structures.Thing("busstop", np.array([[0.0, 0.0]]), 0.0, 2.75, "community", 0.0)
    made, hits = structures.gathered([thing], SimpleNamespace(sample=lambda east, north, order=1: np.zeros(np.shape(east))), (0.0, 0.0))
    assert any(name.startswith("sign_bus") for name in made)
    assert hits
