import numpy as np
import pytest

from futatsuzuka import forecourt, structures

FOOT = np.array([[0.0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0]])
FRONT = np.array([0.0, 0, 1])


def spots(parts):
    return np.concatenate([part[0] for part in parts])


def test_a_mesh_fence_stands_on_a_low_block_wall_with_a_post_every_two_metres():
    out = forecourt.lattice(FOOT, 1.5, FRONT)
    wall, mesh, posts = (spots(out[name]) for name in ("wall_block", "net_white", "pipe_white"))
    assert wall[:, 1].max() == pytest.approx(0.35, abs=0.02) and wall[:, 1].min() < -0.3
    assert mesh[:, 1].min() == pytest.approx(0.4, abs=0.06) and mesh[:, 1].max() == pytest.approx(1.5, abs=0.02)
    assert np.ptp(mesh[:, 0]) == pytest.approx(6, abs=0.05)
    tall = posts[posts[:, 1] > 1.51]
    assert {round(x) for x in tall[:, 0]} == {0, 2, 4, 6} and tall[:, 2].min() > 0


def test_the_top_of_the_mesh_is_folded_toward_the_car_park():
    mesh = spots(forecourt.lattice(FOOT, 1.5, FRONT)["net_white"])
    assert mesh[mesh[:, 1] < 1.2][:, 2].max() < 0.01
    assert mesh[(mesh[:, 1] > 1.35) & (mesh[:, 1] < 1.49)][:, 2].max() > 0.03


def test_a_lattice_screen_stops_a_car():
    thing = structures.Thing("screen", np.array([[0.0, 0], [6, 0]]), "", 1.5, "lattice", 0.0)
    dem = type("Flat", (), {"sample": staticmethod(lambda x, y: np.zeros(np.shape(x)))})
    made, hits = structures.gathered([thing], dem, (0, 0))[:2]
    assert "net_white" in made and len(hits)
