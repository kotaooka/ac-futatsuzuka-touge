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


class Steep:
    def sample(self, east, north, order=1):
        return np.broadcast_arrays(np.maximum(np.abs(np.asarray(east, float)) - 4.0, 0) * 2.0, np.asarray(north, float))[0]


def test_creepers_on_a_steep_bank_are_tilted_every_way_instead_of_lying_flat_on_it(road):
    normals = []
    for p, *_ in forest.vines(road, [], [], [], Steep(), origin=(0, 0)):
        n = np.cross(p[1] - p[0], p[3] - p[0])
        normals.append(n / np.linalg.norm(n) * np.sign(n[1]))
    normals = np.array(normals)
    bank = np.array([-2.0, 1.0, 0.0]) / np.sqrt(5)
    east = np.abs(normals @ bank) > np.abs(normals @ (bank * [-1, 1, 1]))
    lean = np.degrees(np.arccos(np.clip(np.abs(normals[east] @ bank), 0, 1)))
    assert np.median(lean) > 15 and lean.max() < 70


class Gentle:
    def sample(self, east, north, order=1):
        return np.broadcast_arrays(np.maximum(np.abs(np.asarray(east, float)) - 4.0, 0) * 0.7, np.asarray(north, float))[0]


def test_undergrowth_grows_only_under_trees_and_off_the_road_and_stands_on_the_bank(road):
    tall = Raster(np.where(np.arange(120)[None] >= 60, 12.0, 0.0).repeat(240, 0).astype(np.float32), -30.0, 10.0, 0.5)
    parts = forest.undergrowth(road, [], [], [], tall, Gentle(), origin=(0, 0))
    assert len(parts) > 100
    p = np.concatenate([part[0] for part in parts])
    root = np.array([part[0].mean(0) for part in parts])
    root = root[(root[:, 2] > 2) & (root[:, 2] < 98)]
    assert (root[:, 0] > 4.8).all() and (root[:, 0] < 4 + forest.UNDER + 0.5).all()
    above = p[:, 1] - Gentle().sample(p[:, 0], -p[:, 2])
    assert np.percentile(above, 95) < 0.9 and above.max() > 0.3
    assert min((part[0][:, 1] - Gentle().sample(part[0][:, 0], -part[0][:, 2])).min() for part in parts) > -0.6


def leaf(x, low, high=0.8):
    p = np.array([[x - 0.3, low, 0], [x + 0.3, low, 0], [x, low, 0.1], [x - 0.3, low + high, 0], [x + 0.3, low + high, 0], [x, low + high, 0.1]], float)
    return p, np.zeros((6, 2)), np.tile([0.0, 1.0, 0.0], (6, 1)), np.array([[0, 1, 4], [0, 4, 3]])


def shrub(*leaves):
    p, uv, normal, tris = (list(k) for k in zip(*leaves, strict=True))
    return np.concatenate(p), np.concatenate(uv), np.concatenate(normal), np.concatenate([t + 6 * i for i, t in enumerate(tris)])


def test_a_leaf_with_nothing_under_it_is_not_left_hanging():
    flat = Raster(np.zeros((80, 80), np.float32), -10.0, 10.0, 0.25)
    whole = shrub(leaf(0.0, 0.0), leaf(0.2, 0.9))
    assert len(forest.propped(whole, flat, (0, 0))[0]) == 12
    p, _, _, tris = forest.propped(shrub(leaf(0.0, 0.0), leaf(3.0, 0.9)), flat, (0, 0))
    assert len(p) == 6 and p[:, 0].max() < 1 and tris.max() < 6
    assert len(forest.propped(leaf(3.0, 0.9), flat, (0, 0))[0]) == 0


def test_a_shrub_does_not_cover_the_board_or_mirror_on_a_post():
    flat = Raster(np.zeros((80, 80), np.float32), -10.0, 10.0, 0.25)
    posts = np.array([[0.0, 0.0]])
    p = forest.parted(shrub(leaf(0.0, 0.0, 0.7), leaf(0.2, 1.0), leaf(2.0, 1.0)), posts, flat, (0, 0))[0]
    assert len(p) == 12 and not ((np.abs(p[:, 0]) < 0.9) & (p[:, 1] > 0.9)).any()


def test_a_shrub_is_one_kind_of_plant_and_reaches_the_ground_all_round():
    seen = set()
    for seed in range(40):
        p, uv, _, tris = trees.bush(1.4, np.random.default_rng(seed))
        kinds = set(np.floor(uv.reshape(-1, 6, 2)[..., 0].mean(1) * trees.SHRUBS).astype(int))
        assert len(kinds) == 1
        seen |= kinds
        whole = uv.reshape(-1, 6, 2)[..., 1].max(1) <= 0.5
        assert 4 <= whole.sum() < len(whole)
        assert np.abs(p.reshape(-1, 6, 3)[whole, :2, 1]).max() < 0.15
        assert 1.0 < p[:, 1].max() < 1.8 and tris.max() < len(p)
    assert seen == set(range(trees.SHRUBS))


def test_a_shrub_follows_the_bank_on_both_sides():
    part = forest.seated(trees.bush(1.2, np.random.default_rng(1)), np.array([12.0, Gentle().sample(12.0, 0.0), 0.0]), Gentle(), (0, 0))
    whole = part[1].reshape(-1, 6, 2)[..., 1].max(1) <= 0.5
    foot = part[0].reshape(-1, 6, 3)[whole, :2].reshape(-1, 3)
    assert np.abs(foot[:, 1] - Gentle().sample(foot[:, 0], -foot[:, 2])).max() < 0.15


def test_a_tree_has_leaves_of_mostly_one_tone_and_trees_differ():
    main = []
    for seed in range(24):
        uv = trees.leafy(14.0, np.random.default_rng(seed))["leafy"][1].reshape(-1, 6, 2).mean(1)
        cell = np.floor(uv[:, 0] * 2) + 2 * np.floor(uv[:, 1] * 2)
        count = np.bincount(cell.astype(int), minlength=4)
        assert count.max() > 0.7 * count.sum()
        main.append(count.argmax())
    assert set(main) == {0, 1, 2, 3}


def test_shoots_grow_out_of_the_slope_and_no_further_than_a_metre():
    way = np.tile([1.0, 0.0, 0.0], (50, 1))
    p = trees.shoots(np.zeros((50, 3)), way, np.random.default_rng(1))[0].reshape(50, 6, 3)
    assert p[:, :, 0].max(1).min() > 0.05 and np.linalg.norm(p, axis=2).max() < 1.2


def test_a_listed_tree_is_not_planted_through_a_pole():
    more = np.array([[10.0, 20.0, 12.0], [30.0, 20.0, 12.0]]), np.array(["leafy", "leafy"]), np.array([True, True])
    spots, _, near = forest.joined(np.array([[100.0, 100.0, 8.0]]), np.array(["leafy"]), more, poles=[[10.3, -20.2]], origin=(0.0, 0.0))
    assert spots[near][:, 0].tolist() == [30.0]


class Aerial:
    colours = np.array([[150, 148, 146], [70, 92, 60], [122, 108, 88], [40, 46, 38], [176, 160, 132]], float)

    def sample(self, east, north):
        return self.colours[np.clip((np.asarray(east) // 20).astype(int), 0, 4)]


def test_a_tree_stands_only_where_the_aerial_photo_shows_a_crown_and_not_a_pole_over_asphalt_or_soil():
    spots = np.array([[10.0 + 20 * k, 0.0, 9.0] for k in range(5)])
    assert forest.crowned(Aerial(), spots).tolist() == [False, True, True, True, False]


def test_a_second_place_kept_clear_does_not_undo_the_first():
    yard = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], float)
    beside = np.array([[-6, 5], [6, 25], [-6, 25]], float)
    spots = np.c_[np.random.default_rng(3).uniform(1, 19, (400, 2)), np.zeros(400)]
    for blocks in ([yard, beside], [beside, yard]):
        assert len(forest.off(spots, blocks)) == 0


def test_a_small_street_tree_keeps_its_crown_over_the_road_and_the_footway():
    over = forest.covered(Road(*(np.c_[np.full(101, x), -np.arange(0.0, 101.0)] for x in (0.0, 4.0, -4.0)), np.zeros((101, 5)), np.zeros(101, bool)), [np.array([[4, 0], [9, 0], [9, -100], [4, -100]], float)])
    part = trees.leafy(5.2, np.random.default_rng(3), count=170)["leafy"]
    leaf = part[0] + [4.8, 0, 50], *part[1:]
    clear = forest.headroom(5.2, forest.HEADROOM, 0.48)
    out = forest.trimmed(leaf, lambda q: over(np.c_[q[:, 0], -q[:, 2]]), 0.0, clear=clear)
    assert 2.2 < clear < 2.7 and out[0][:, 1].min() >= clear
    assert len(out[0]) > 0.4 * len(leaf[0])
    assert forest.headroom(14.0, forest.HEADROOM, 0.48) == forest.HEADROOM
