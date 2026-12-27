import numpy as np

from futatsuzuka import lap, pavement
from futatsuzuka.road import Road


class Level:
    def __init__(self, hole=None):
        self.hole = hole

    def sample(self, x, y):
        z = np.zeros(len(x))
        if self.hole:
            z[(y > self.hole[0]) & (y < self.hole[1])] = -5.0
        return z


def bulging():
    y = np.arange(0, 100, 0.5)
    centre = np.c_[np.zeros(len(y)), y]
    heights = np.zeros((len(y), 17))
    heights[:, 0], heights[:, 1], heights[:, 2] = 0.15, 0.12, 0.05
    return Road(centre, centre - [4.0, 0], centre + [4.0, 0], heights, np.zeros(len(y), bool))


def walk():
    front = [(3.2, y, 0.13) for y in np.linspace(20, 80, 7)]
    return [front + [(x + 2.0, y, 0.0) for x, y, _ in front[::-1]]]


def test_the_road_does_not_climb_towards_the_kerb():
    road = bulging()
    made = pavement.lowered(road, Level(), walk(), origin=(0, 0))
    there = (road.s > 25) & (road.s < 75)
    assert np.abs(made.surface([0.05, 0.1, 0.15])[there]).max() < 0.03
    assert np.allclose(made.heights[:, 6:], road.heights[:, 6:])
    assert np.allclose(made.heights[road.s < 8], road.heights[road.s < 8], atol=0.002)
    assert np.abs(np.diff(made.heights, axis=0)).max() / 0.5 < 0.035


def test_a_bridge_is_not_pulled_down_to_the_river():
    made = pavement.lowered(bulging(), Level((40, 60)), walk(), origin=(0, 0))
    assert made.heights.min() > -0.02


def test_the_racing_line_keeps_away_from_the_kerb_of_a_walk():
    class Mesh:
        points = np.array([[0, 0, 0], [2, 0, 0], [2, 0.2, 0.0]])
        triangles = np.array([[0, 1, 2]])

        def __init__(self, name):
            self.name = name

    assert len(lap.barriers([Mesh("1KERB_WALK_000_ak")])) > 0
    assert len(lap.barriers([Mesh("1KERB_000")])) == 0
