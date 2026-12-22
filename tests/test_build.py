import numpy as np

from futatsuzuka.build import at_mouth, markings, under_joint
from futatsuzuka.road import Road


def straight(length=200.0):
    s = np.arange(0, length + 0.1, 0.5)
    centre = np.c_[np.zeros(len(s)), -s]
    return Road(centre, centre + [4, 0], centre - [4, 0], np.zeros((len(s), 5)), np.zeros(len(s), bool))


def test_the_junction_pavement_stops_beside_the_road():
    assert at_mouth(straight(), np.array([[5.0, -5.0], [5.0, -100.0], [5.0, -198.0]])).tolist() == [True, False, True]


def test_ground_is_left_out_only_where_a_side_road_covers_a_triangle_touching_its_junction():
    square = np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])
    side = np.array([[10.0, 3], [40, 3], [40, 7], [10, 7]])
    corners = np.array([[[10.0, 4], [11.5, 4], [11, 6]], [[11, 4], [12, 4], [11.5, 6]], [[20, 4], [21, 4], [20, 6]], [[10.5, 6], [11.5, 6], [11, 8]], [[4, 4], [6, 4], [5, 6]]])
    assert under_joint(corners, [side], [square]).tolist() == [True, False, False, False, False]


def test_the_centre_line_is_double_or_single_as_listed():
    road = straight()
    y = -np.arange(0, 200, 0.1)
    lines = {name: np.c_[np.full(len(y), x), y] for name, x in (("centre", 0.0), ("left", 3.6), ("right", -3.6))}
    made = markings(road, lines, [(20, 60, "double", "yellow"), (80, 120, "single", "white")], (0, 0))
    yellow = np.concatenate([m.points for m in made if m.material == "yellow"])
    assert np.abs(np.abs(yellow[:, 0]) - 0.25).max() < 0.08
    assert 19 < yellow[:, 2].min() < 21 and 59 < yellow[:, 2].max() < 61
    middle = np.concatenate([m.points for m in made if m.name.startswith("LINE_C1")])
    assert np.abs(middle[:, 0]).max() < 0.08
