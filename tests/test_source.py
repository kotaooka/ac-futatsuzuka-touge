import numpy as np
import pytest

from futatsuzuka.source import chained, road_line

NODES = {1: (35.7600, 139.2500), 2: (35.7590, 139.2500), 3: (35.7580, 139.2500), 4: (35.7570, 139.2500)}


def test_line_runs_from_the_top_junction_to_the_lower_junction():
    line = road_line(NODES, {9: [4, 3, 2, 1]}, way=9, top=1, bottom=NODES[3])
    assert len(line) == 3
    assert (np.diff(line[:, 1]) < 0).all()
    assert abs(np.hypot(*(line[0] - line[-1])) - 221.9) < 0.5


def test_a_road_that_misses_the_lower_junction_is_refused():
    with pytest.raises(ValueError, match="lower junction"):
        road_line(NODES, {9: [1, 2]}, way=9, top=1, bottom=NODES[4])


def test_a_missing_road_is_refused():
    with pytest.raises(ValueError, match="not in the map"):
        road_line(NODES, {}, way=9, top=1, bottom=NODES[3])


def test_pieces_of_a_road_are_joined_from_the_junction_to_its_end():
    line = chained(NODES, {7: [2, 1], 8: [2, 3], 9: [4, 3]}, (7, 8, 9), top=1)
    assert len(line) == 4
    assert (np.diff(line[:, 1]) < 0).all()


def test_a_joined_road_starts_at_the_junction_even_in_the_middle_of_a_piece():
    line = chained(NODES, {7: [3, 2, 1], 8: [3, 4]}, (7, 8), top=2)
    assert len(line) == 3


def test_pieces_that_do_not_meet_are_refused():
    with pytest.raises(ValueError, match="does not meet"):
        chained(NODES, {7: [1, 2], 9: [3, 4]}, (7, 9), top=1)
