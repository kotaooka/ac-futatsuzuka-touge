import numpy as np
import pytest

from futatsuzuka.source import road_line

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
