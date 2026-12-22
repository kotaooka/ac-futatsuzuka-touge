import numpy as np
import pytest

from futatsuzuka import canopy, forest, trees
from futatsuzuka.grid import Raster
from futatsuzuka.road import Road


@pytest.fixture
def road():
    s = np.arange(0.0, 101.0)
    left, right = np.c_[np.full(len(s), 4.0), -s], np.c_[np.full(len(s), -4.0), -s]
    return Road((left + right) / 2, left, right, np.zeros((len(s), 5)), np.zeros(len(s), bool))


def test_a_tall_crown_is_found_where_it_stands():
    y, x = np.mgrid[:80, :80]
    high = np.maximum(20 - 0.15 * ((x - 40) ** 2 + (y - 30) ** 2), 0).astype(np.float32)
    found = canopy.crowns(Raster(high, 100.0, 200.0, 0.5))
    assert len(found) == 1
    assert np.hypot(found[0, 0] - 120.25, found[0, 1] - 184.75) < 0.8
    assert 18 < found[0, 2] <= 20


def test_heights_are_measured_from_the_ground():
    top = Raster(np.full((8, 8), 112.0, np.float32), 0.0, 4.0, 0.5)
    ground = Raster(np.full((12, 12), 100.0, np.float32), -1.0, 5.0, 0.5)
    assert canopy.heights(top, ground).array == pytest.approx(12.0)


def test_no_trunk_is_left_on_the_road(road):
    spots = np.c_[np.random.default_rng(1).uniform([-9, -90], [9, -10], (400, 2)), np.full(400, 12.0)]
    kept = forest.moved_off(road, [], spots)
    assert len(kept) > 200
    assert (np.abs(kept[:, 0]) - 4 >= forest.CLEAR * 0.9).all()


def test_no_tree_grows_inside_a_building():
    ring = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    spots = np.c_[np.random.default_rng(2).uniform(-5, 15, (300, 2)), np.full(300, 9.0)]
    kept = forest.off(spots, [ring], 0.8)
    inside = ((kept[:, :2] > -0.7) & (kept[:, :2] < 10.7)).all(1)
    corner = np.hypot(*(np.abs(kept[:, :2] - 5) - 5).clip(0).T) > 0.75
    assert not (inside & ~corner).any()


def test_leaves_do_not_hang_low_over_the_road(road):
    over = forest.covered(road, [])
    leaf = trees.leafy(9.0, np.random.default_rng(3), low=0.1)["leafy"]
    p, uv, normal, tris = leaf
    part = p + [5.5, 0, 50], uv, normal, tris
    out = forest.trimmed(part, lambda q: over(np.c_[q[:, 0], -q[:, 2]]), 0.0)
    low = out[0][:, 1] < forest.HEADROOM
    assert low.any()
    assert not over(np.c_[out[0][low, 0], -out[0][low, 2]]).any()
    assert out[3].max() < len(out[0]) < len(p)


@pytest.mark.parametrize(("kind", "bark"), [("conifer", "bark_conifer"), ("leafy", "bark_leafy")])
def test_a_tree_stands_in_the_ground_and_keeps_its_height(kind, bark):
    made = getattr(trees, kind)(20.0, np.random.default_rng(4))
    assert made[bark][0][:, 1].min() < -0.3
    assert 17 < made[kind][0][:, 1].max() <= 20.0
    for p, uv, normal, tris in made.values():
        assert len(p) == len(uv) == len(normal) and tris.max() < len(p)
        assert np.linalg.norm(normal, axis=1) == pytest.approx(1, abs=1e-6)


def test_a_distant_tree_uses_one_picture_of_the_sheet():
    p, uv, _, tris = trees.distant(np.array([5.0, 100.0, 7.0]), 20.0, 6.0, 2, 0.3)
    assert p[:, 1].min() == pytest.approx(99.7) and p[:, 1].max() == pytest.approx(119.7)
    assert uv[:, 0].min() == 0.5 and uv[:, 0].max() == 0.75
    assert len(tris) == 8


def test_spread_points_keep_their_distance():
    kept = forest.spread(np.random.default_rng(5).uniform(0, 40, (500, 2)), 4.0)
    gap = np.hypot(*(kept[:, None] - kept[None]).transpose(2, 0, 1))
    assert gap[~np.eye(len(kept), dtype=bool)].min() > 4.0


def test_no_tree_stands_in_the_middle_of_a_large_building():
    hall = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], float)
    spots = np.array([[10, 10, 8.0], [30, 10, 8.0], [19.5, 10, 8.0]])
    kept = forest.roomy(spots, [hall])
    assert kept[:, :2].tolist() == [[30, 10]]
