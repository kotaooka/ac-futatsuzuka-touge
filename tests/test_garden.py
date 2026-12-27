import numpy as np
import pytest
from test_verge import Bank, row, straight

from futatsuzuka import forecourt, garden, looks, roadside, structures, verge
from futatsuzuka.grid import Raster


def spots(parts):
    return np.concatenate([p[0] for p in parts])


def line(long=6.0, rise=0.0, step=2.0):
    x = np.arange(0, long + 0.1, step)
    return np.c_[x, x * rise, np.zeros(len(x))]


def test_the_green_railing_has_arches_between_its_rails_and_stays_as_high_as_a_real_one():
    made = garden.railing(line(), 0.8)
    p = spots(made["pipe_forest"])
    assert 0.8 <= p[:, 1].max() <= 0.95
    between = p[(np.abs(p[:, 0] % 2 - 1.0) < 0.34) & (p[:, 1] > 0.5) & (p[:, 1] < 0.72)]
    assert len(between) > 0
    assert np.abs(p[:, 2]).max() < 0.06


def test_a_garden_wall_climbs_in_steps_and_never_shows_a_gap_under_it():
    foot = line(12, 0.06)
    made = garden.wall(foot, 1.2, "rib")
    p = spots(made["wall_rib"])
    ground = p[:, 0] * 0.06
    assert (p[:, 1] - ground).max() < 1.2 + 0.25
    base = spots(made["wall_concrete"])
    assert (base[:, 1] - base[:, 0] * 0.06).min() < -0.3
    levels = np.unique(np.round(p[p[:, 1] - ground > 0.7, 1] - 1.15, 2))
    assert 1 < len(levels) < 9 and np.allclose(np.round(levels * 10), levels * 10, atol=0.01)


@pytest.mark.parametrize("style", ["block", "rib", "block+pickets"])
def test_a_garden_wall_is_a_hand_wide_and_as_high_as_asked(style):
    made = garden.wall(line(), 1.4, style)
    p = spots([part for parts in made.values() for part in parts])
    assert p[:, 1].max() == pytest.approx(1.4, abs=0.12)
    assert np.ptp(p[:, 2]) < 0.25


def test_the_track_places_a_garden_wall_with_something_to_hit():
    made, hits = structures.gathered([structures.Thing("garden", np.array([[0.0, 0], [8, 0]]), high=1.2, style="rib")], Bank(), (0, 0))
    assert made["wall_rib"] and hits


def test_a_hedge_can_be_taller_than_a_person():
    low = verge.UP @ spots(roadside.hedge(straight(), row("hedge", 20, 30, "left", [1, 2]), Bank(), (0, 0))["hedge"]).T
    tall = verge.UP @ spots(roadside.hedge(straight(), row("hedge", 20, 30, "left", [1, 2], "2.4"), Bank(), (0, 0))["hedge"]).T
    assert low.max() < 1.0 and 2.2 < tall.max() < 2.7


def test_a_low_bank_of_cobbles_is_lumpy_closed_at_its_ends_and_rooted():
    made = garden.wall(line(12, 0.04), 0.55, "cobble")["face_cobble"]
    p = spots(made)
    top = p[:, 1] - p[:, 0] * 0.04
    assert 0.5 < top.max() < 0.68 and top.min() < -0.25
    middle = p[(p[:, 0] > 2) & (p[:, 0] < 10) & (p[:, 1] - p[:, 0] * 0.04 > 0.1)]
    assert np.abs(middle[:, 2]).max() < 0.32
    face = middle[np.abs(middle[:, 2]) > 0.15]
    assert face[:, 2].std() > 0.05 and len(made) == 3


def test_every_triangle_of_the_cobble_bank_looks_outward():
    points, _, normal, t = garden.wall(line(6), 0.55, "cobble")["face_cobble"][0]
    a, b, c = (points[t[:, k]] for k in range(3))
    facing = (np.cross(b - a, c - a) * normal[t[:, 0]]).sum(1)
    assert (facing > 0).mean() > 0.97


def test_a_clipped_garden_tree_shows_its_stem_between_separate_pads():
    made = garden.topiary(np.zeros(3), 1.1, 4.0)
    core = spots(made["bush_core"])
    levels = np.sort([part[0][:, 1].mean() for part in made["bush_core"]])
    assert len(levels) >= 7 and np.diff(levels).max() < 1.0
    assert 3.6 < spots(made["spray_dark"])[:, 1].max() < 4.5
    assert np.hypot(core[:, 0], core[:, 2]).max() < 1.6
    stem = spots(made["bark_leafy"])
    assert stem[:, 1].min() < -0.1 and stem[:, 1].max() > 3.0
    assert core[:, 1].min() > 0.6


def test_a_garage_under_a_garden_has_a_slab_a_slatted_door_and_no_open_sides():
    foot = np.array([[0.0, 0, 0], [6.0, 0, 0]])
    made = garden.garage(foot, 2.3, np.array([0.0, 0, 1]))
    slab, door = spots(made["wall_concrete"]), spots(made["wall_greige"])
    assert slab[:, 1].max() == pytest.approx(2.3, abs=0.01)
    assert slab[:, 2].max() > door[:, 2].max() + 0.2
    assert door[:, 0].min() > 0.3 and door[:, 0].max() < 5.7 and door[:, 1].max() < 2.2
    assert len(np.unique(np.round(door[:, 2], 3))) > 2
    assert slab[:, 0].min() < 0 and slab[:, 0].max() > 6


@pytest.mark.parametrize("kind", ["topiary", "garage"])
def test_the_track_places_garden_trees_and_garages_with_something_to_hit(kind):
    points = np.array([[0.0, 0]] if kind == "topiary" else [[0.0, 0], [6, 0]])
    made, hits = structures.gathered([structures.Thing(kind, points, base=1.0, high=2.4, facing=0.0)], Bank(), (0, 0))
    assert made["bush_core" if kind == "topiary" else "wall_greige"] and hits


def test_a_round_clipped_shrub_stands_on_the_ground_and_is_widest_near_its_middle():
    made = garden.topiary(np.zeros(3), 0.95, 2.2, "round")
    core = spots(made["bush_core"])
    assert core[:, 1].min() < 0.3 and 1.7 < core[:, 1].max() < 2.3
    far = np.hypot(core[:, 0], core[:, 2])
    assert 0.4 < core[far.argmax(), 1] < 1.4 and far[core[:, 1] > 1.75].max() < 0.7 * far.max()
    assert "bark_leafy" not in made


def test_a_big_rock_sits_in_the_ground_and_stops_a_car():
    made, hits = structures.gathered([structures.Thing("rock", np.array([[0.0, 0]]), 1.4, 1.1, "", 0.0)], Bank(), (0, 0))
    points = np.concatenate([part[0] for part in made["crag"]])
    level = Bank().sample(np.zeros(1), np.zeros(1))[0]
    assert points[:, 1].min() < level - 0.05 and 0.9 < points[:, 1].max() - level < 1.35
    assert np.ptp(points[:, 0]) > 1.6 and np.hypot(points[:, 0], points[:, 2]).std() > 0.05
    assert hits


def test_every_face_of_a_big_rock_looks_outward_whichever_way_it_is_turned():
    for k in range(12):
        points, _, normal, t = garden.rock(np.array([3.0 * k, 0.0, 1.7 * k]), 1.2, 2.2)["crag"][0]
        a, b, c = (points[t[:, n]] for n in range(3))
        middle = points.mean(0)
        out = (np.cross(b - a, c - a) * ((a + b + c) / 3 - middle)).sum(1)
        assert out[np.abs(out) > 1e-6].min() > -0.02 and (out > 0).mean() > 0.97
        assert ((normal * (points - middle)).sum(1) > 0).mean() > 0.95


def test_the_parapet_of_the_bridge_has_stone_posts_and_a_pierced_panel():
    foot = np.array([[0.0, 0, 0], [2.35, 0, 0], [4.7, 0, 0]])
    made = garden.ornate(foot, 1.1)
    assert len(made["grave"]) == 6 and len(made["net_birds"]) == 8
    points = np.concatenate([part[0] for part in made["net_birds"]])
    assert points[:, 1].min() > 0.1 and points[:, 1].max() < 1.1
    ink = np.asarray(looks.birds())[..., 3] > 115
    assert all(side & (side - 1) == 0 for side in ink.shape)
    assert 0.2 < ink.mean() < 0.5


@pytest.mark.parametrize(("style", "name"), [("concrete", None), ("split", "wall_split"), ("slats", "wall_slat")])
def test_a_faced_wall_has_a_concrete_foot_and_its_own_face_above(style, name):
    made = garden.wall(line(8, 0.03), 1.6 if name else 0.9, style)
    foot = spots(made["wall_aged"])
    assert foot[:, 1].min() < 0
    if name:
        face = spots(made[name])
        assert face[:, 1].min() > 0.4
        assert 1.55 < face[:, 1].max() < 1.95
    else:
        assert 0.85 < foot[:, 1].max() < 1.25


def test_the_split_blocks_repeat_without_a_seam():
    image = garden.split(np.random.default_rng(5))
    assert image.shape == (1024, 1024, 3)
    assert np.abs(image[:, 0] - image[:, -1]).mean() < 2.5 * np.abs(np.diff(image, axis=1)).mean() + 12


def test_the_boards_of_the_slat_fence_keep_their_spacing_across_the_join():
    image = garden.slats(np.random.default_rng(5))
    dark = np.flatnonzero((image[10] < 40).all(-1))
    starts = dark[np.r_[True, np.diff(dark) > 1]]
    assert len(starts) == 20
    assert np.abs(np.diff(np.r_[starts, starts[0] + len(image)]) - 512 / 20).max() < 1.5


def rough(size=400, step=0.5):
    rng = np.random.default_rng(3)
    east = np.mgrid[0:size, 0:size][1] * step
    return Raster((0.03 * east + rng.normal(0, 0.05, (size, size)))[::-1], 0.0, size * step, step)


def test_a_wall_on_uneven_ground_keeps_an_even_top_and_line():
    rng = np.random.default_rng(4)
    x = np.arange(20.0, 81.0, 2.0)
    foot = structures.settled(np.c_[x, 50 + rng.normal(0, 0.08, len(x))], 2.0, rough(), np.zeros(2))
    step = np.diff(foot, axis=0)
    slope, heading = step[:, 1] / np.hypot(step[:, 0], step[:, 2]), np.arctan2(step[:, 2], step[:, 0])
    assert np.degrees(np.abs(np.diff(np.arctan(slope)))).max() < 1.0
    assert np.degrees(np.abs(np.diff(heading))).max() < 2.5
    assert np.allclose(foot[[0, -1], 0], [20, 80], atol=0.01)


def test_a_block_wall_steps_by_whole_courses_and_only_where_the_ground_asks():
    foot = np.c_[np.arange(0, 60, 2.0), 0.03 * np.arange(0, 60, 2.0), np.zeros(30)]
    level = forecourt.stepped(foot)
    turns = np.flatnonzero(np.diff(level))
    assert np.allclose(level / 0.2, np.round(level / 0.2))
    assert np.allclose(np.diff(level)[turns], 0.2)
    assert np.diff(turns).min() >= 3
    assert (level - np.maximum(foot[:-1, 1], foot[1:, 1])).min() >= -0.061


def test_a_corner_of_a_fence_stays_sharp():
    foot = structures.settled(np.array([[20.0, 20.0], [40.0, 20.0], [40.0, 40.0]]), 2.0, rough(), np.zeros(2))
    assert np.hypot(foot[:, 0] - 40, foot[:, 2] + 20).min() < 0.01


def test_a_concrete_wall_can_carry_a_fence_on_its_top():
    made = garden.wall(np.array([[0.0, 0, 0], [6.0, 0, 0]]), 1.45, "concrete+pickets")
    solid = np.concatenate([part[0] for part in made["wall_aged"]])
    rail = np.concatenate([part[0] for part in made["pipe_white"]])
    assert abs(solid[:, 1].max() - (1.45 - garden.FENCED)) < 0.01
    assert rail[:, 1].max() > 1.35 and solid[:, 1].max() - 0.45 < rail[:, 1].min() < solid[:, 1].max()


def test_two_garages_side_by_side_share_a_flat_front_without_lapping_over_each_other():
    way = np.array([0.0, 0, 1])
    left = garden.garage(np.array([[0.0, 0, 0], [4.0, 0, 0]]), 2.7, way, 0.0)
    right = garden.garage(np.array([[4.0, 0, 0], [8.0, 0, 0]]), 2.7, way, 0.0)
    assert spots(left["wall_concrete"])[:, 0].max() == pytest.approx(4.0, abs=0.01)
    assert spots(right["wall_concrete"])[:, 0].min() == pytest.approx(4.0, abs=0.01)
