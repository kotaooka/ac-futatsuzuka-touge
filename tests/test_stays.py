import numpy as np

from futatsuzuka import stays


def bounds(parts):
    points = np.vstack([part[0] for part in parts])
    return points.min(0), points.max(0)


def test_a_stay_wire_runs_from_the_ground_to_the_pole():
    made = stays.stay(np.array([4.0, 10.0, 3.0]), np.array([0.0, 10.2, 0.0]), 7.0)
    low, high = bounds(made["wire"])
    assert abs(high[1] - 17.2) < 0.05
    assert low[0] < 0.05
    low, high = bounds(made["gas_yellow"])
    assert 10.0 < low[1] < 10.3
    assert 11.5 < high[1] < 12.1


def test_a_solar_post_faces_the_way_it_is_told():
    made = stays.solar(np.zeros(3), 4.1, np.array([0.0, 0.0, 1.0]))
    _, high = bounds(made["window_pane"])
    assert high[1] > 4.1
    normal = made["window_pane"][0][2]
    assert normal[:, 1].max() > 0.8
    points = made["window_pane"][0][0]
    assert points[points[:, 1].argmin()][2] > points[points[:, 1].argmax()][2]
