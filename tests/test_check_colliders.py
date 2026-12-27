import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import check_colliders

from futatsuzuka.grid import ORIGIN
from futatsuzuka.kn5 import Mesh


def test_points_are_thinned_to_tenths_like_rounding_and_sorting_them():
    p = np.random.default_rng(2).uniform(-40, 40, (20000, 3)) * [1, 0.05, 1]
    assert np.array_equal(check_colliders.tenths(p), np.unique(np.round(p, 1), axis=0))


def test_only_triangles_that_cannot_reach_the_road_are_left_out():
    p = np.array([[0.0, 0, 3], [0, 1, 3], [90, 0, 3], [0, 0, 30], [0, 1, 30], [1, 0, 30]])
    mesh = Mesh("1WALL", p, p[:, :2], np.array([[0, 1, 2], [3, 4, 5]]), "x")
    line = cKDTree(np.array([[0.0, 0.0]]) + ORIGIN)
    assert check_colliders.beside(mesh, line, 4.0)[1].tolist() == [[0, 1, 2]]
    assert len(check_colliders.beside(mesh, line, 31.0)[1]) == 2


def test_the_nearest_distance_is_the_same_when_far_points_are_dropped_first():
    dice = np.random.default_rng(4)
    points, spots = dice.uniform(-50, 50, (30000, 3)), dice.uniform(-5, 5, (40, 3))
    true = cKDTree(points).query(spots)[0]
    assert np.array_equal(check_colliders.nearest(points, spots, true.max() + 0.01), true)


def test_a_wall_counts_as_unseen_only_where_nothing_is_drawn_beside_it():
    drawn = SimpleNamespace(points=np.array([[0.0, 0, 0], [10, 0, 0], [10, 3, 0], [0, 3, 0]]), triangles=np.array([[0, 1, 2], [0, 2, 3]]))
    spots = np.array([[x, 1.0, 0.1] for x in np.arange(0.5, 20, 1.0)])
    assert (check_colliders.unshown(spots, [drawn]) == (spots[:, 0] > 10.5)).all()
    assert check_colliders.unshown(spots, []).all()
