import numpy as np
import pytest

from futatsuzuka import crossing


def test_a_direction_board_hangs_over_the_viewers_right_of_its_pole():
    foot, face = np.array([0.0, 100.0, 0.0]), np.array([0.0, 0.0, 1.0])
    made = crossing.route(foot, 6.95, face, "route_fussa")
    p = made["sign_route_fussa"][0][0]
    assert p[:, 0].mean() == pytest.approx(1.5) and np.ptp(p[:, 0]) == pytest.approx(1.46)
    assert p[:, 1].min() - 100 > 5.6 and p[:, 1].max() - 100 == pytest.approx(6.95)
    assert max(q[0][:, 0].max() for q in made["steel"]) <= 1.5 + 1.46 / 2 + 0.01
