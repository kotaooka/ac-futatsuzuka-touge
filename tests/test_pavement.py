import numpy as np

from futatsuzuka import lap, pavement
from futatsuzuka.grid import ORIGIN, Raster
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


def test_the_end_of_a_walk_is_rounded_and_the_kerb_goes_round_it():
    front = [(x, 0.0, 0.13) for x in np.arange(0, 21.0)]
    knots = front + [(x, 2.4, 0.15) for x, _, _ in front[::-1]]
    made = pavement.parts("kerbwalk", knots, Level(), (0, 0), (True, True))
    top = np.concatenate([part[0] for part in made["plainwalk"]])
    kerb = np.concatenate([part[0] for part in made["kerb"]])
    corner = (kerb[:, 0] < 0.15) & (kerb[:, 2] > -0.15) & (kerb[:, 1] > 0.05)
    assert not corner.any()
    assert top[:, 0].min() > pavement.footpath.STONE - 1e-6 and top[:, 0].max() < 20 - pavement.footpath.STONE + 1e-6
    along = kerb[(np.abs(kerb[:, 0]) < 0.02) & (kerb[:, 1] > 0.1)]
    assert -along[:, 2].min() > 2.3
    assert np.isfinite(kerb).all() and np.isfinite(top).all()


def test_a_walk_comes_down_at_its_open_end_and_meets_its_neighbour_level():
    def strip(first, last, rise):
        front = [(x, 0.0, 0.13) for x in np.arange(first, last + 1.0)]
        return np.array(front + [(x, 2.0, rise) for x, _, _ in front[::-1]])

    rows = pavement.eased([("a", "kerbwalk", strip(0, 20, 0.30)), ("b", "kerbwalk", strip(20, 40, 0.14))])
    free, _ = pavement.loose(rows)
    assert free == {0: [True, False], 1: [False, True]}
    (_, back_a, *_), (_, back_b, *_) = (pavement.pair(knots) for _, _, knots in rows)
    assert abs(back_a[-1, 2] - back_b[0, 2]) < 1e-6
    assert back_a[0, 2] < 0.15 and back_a[len(back_a) // 2, 2] == 0.30


def test_a_brick_walk_lies_flat_over_bumpy_ground():
    y, x = np.mgrid[0:120, 0:160] * 0.25
    bumps = 5.0 + 0.4 * np.sin(x * 1.1) * np.clip((22 - y) / 3, 0, 1)
    raster = Raster(bumps.astype(np.float32), ORIGIN[0], ORIGIN[1] + 30, 0.25)
    ring = np.array([[5.0, 8, 0.11], [30, 8, 0.11], [30, 11, 0], [5, 11, 0]])
    flat = pavement.levelled(raster, [ring])
    spots = np.stack([np.linspace(7, 28, 60) + ORIGIN[0], np.full(60, 10.0) + ORIGIN[1]], 1)
    assert np.ptp(raster.sample(*spots.T)) > 0.4
    assert np.ptp(flat.sample(*spots.T)) < 0.03
    beyond = spots + [0, 6.0]
    assert np.allclose(flat.sample(*beyond.T), raster.sample(*beyond.T))
