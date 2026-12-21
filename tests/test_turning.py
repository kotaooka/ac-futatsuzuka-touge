import numpy as np

from futatsuzuka.turning import Car, clearance, turn_back


def box(width, length=60.0):
    return np.array([[0, 0], [width, 0], [width, length], [0, length]], float)


def test_rear_wheel_radius_follows_the_outer_front_wheel():
    assert abs(Car(turn=5.5, wheelbase=2.6, track=1.5).rear - (np.sqrt(5.5**2 - 2.6**2) - 0.75)) < 1e-9


def test_a_wide_yard_allows_the_turn_without_reversing():
    path = turn_back(clearance(box(16.0)), (4.0, 10.0, np.pi / 2), (8.0, 10.0, -np.pi / 2), Car())
    assert path is not None
    step = np.hypot(*np.diff(path[:, :2], axis=0).T)
    bend = np.abs(np.diff(np.unwrap(path[:, 2]))) / step
    assert bend.max() < 1 / Car().rear + 0.02


def test_a_two_lane_road_is_too_narrow():
    assert turn_back(clearance(box(8.0)), (2.0, 10.0, np.pi / 2), (6.0, 10.0, -np.pi / 2), Car()) is None


def test_a_long_approach_to_a_wide_end_is_not_cut_short():
    lane, yard = np.array([[4, 0], [12, 0], [12, 31], [4, 31]], float), np.array([[-4, 30], [20, 30], [20, 50], [-4, 50]], float)
    path = turn_back(clearance(lane, yard), (6.0, 5.0, np.pi / 2), (10.0, 5.0, -np.pi / 2), Car(turn=6.5))
    assert path is not None and path[:, 1].max() > 30


def test_the_turn_goes_the_way_round_that_was_asked_for():
    room = clearance(box(22.0, 30.0))
    for way in (-1, 1):
        path = turn_back(room, (11.0, 10.0, np.pi / 2), (11.0 - way * 4, 10.0, np.pi / 2 + way * np.pi), Car())
        assert np.sign(path[-1, 2] - path[0, 2]) == way
        assert abs(abs(path[-1, 2] - path[0, 2]) - np.pi) < 0.2
    path = turn_back(room, (9.0, 10.0, np.pi / 2), (13.0, 10.0, np.pi / 2 + np.pi), Car())
    assert path is None or path[-1, 2] > path[0, 2]
