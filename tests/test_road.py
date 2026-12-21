import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from futatsuzuka.grid import Raster
from futatsuzuka.road import (
    Road,
    bridge_edge,
    calm_surface,
    ease_jolts,
    eased,
    extract_road,
    flipped,
    level,
    unfolded,
)

CELL = 0.25


def synthetic(width, offset, crossfall=0.03, grade=0.10, noise=0.015):
    rng = np.random.default_rng(1)
    east = np.arange(0, 320, CELL) + CELL / 2
    north = np.arange(120, 0, -CELL) - CELL / 2
    e, n = np.meshgrid(east, north)
    centre = 60 + 12 * np.sin(e / 30)
    slope = 12 / 30 * np.cos(e / 30)
    t = (n - centre) / np.sqrt(1 + slope**2)
    half = width / 2
    along = grade * e
    z = along + crossfall * t
    z = np.where(t > half, along + crossfall * half + (t - half) * 1.2, z)
    z = np.where(t < -half, along - crossfall * half + (t + half) * 0.9, z)
    z = z + rng.normal(0, noise, z.shape)
    x = np.arange(20, 300, 10.0)
    line = np.c_[x, 60 + 12 * np.sin(x / 30) + offset]
    return Raster(z.astype(np.float32), 0.0, 120.0, CELL), line, crossfall, grade


@pytest.mark.parametrize("width", [3.0, 4.5, 6.0])
def test_width_is_recovered_within_a_quarter_metre(width):
    dem, line, *_ = synthetic(width, offset=1.5)
    road = extract_road(dem, line)
    inner = slice(40, -40)
    assert abs(np.median(road.width[inner]) - width) < 0.25
    assert np.percentile(np.abs(road.width[inner] - width), 90) < 0.5


def test_centre_moves_from_a_wrong_start_line_onto_the_road():
    dem, line, *_ = synthetic(4.0, offset=2.5)
    road = extract_road(dem, line)
    mid = road.centre[40:-40]
    assert np.percentile(np.abs(mid[:, 1] - (60 + 12 * np.sin(mid[:, 0] / 30))), 95) < 0.4


def test_surface_height_matches_the_true_plane():
    dem, line, _crossfall, grade = synthetic(4.0, offset=1.0)
    road = extract_road(dem, line)
    z = road.surface(np.array([0.5]))[40:-40, 0]
    true = grade * road.centre[40:-40, 0]
    assert np.percentile(np.abs(z - true), 95) < 0.05


def test_left_and_right_follow_the_direction_of_travel():
    dem, line, *_ = synthetic(4.0, offset=0.0)
    road = extract_road(dem, line)
    assert (road.left[40:-40, 1] > road.right[40:-40, 1]).all()


def test_gap_in_the_elevation_data_is_bridged_and_listed():
    dem, line, *_ = synthetic(4.0, offset=0.0)
    dem.array[:, 600:632] = np.nan
    road = extract_road(dem, line)
    assert np.isfinite(road.surface(np.linspace(0, 1, 5))).all()
    assert road.filled.any() and not road.filled.all()


def test_start_line_nine_metres_off_is_still_recovered():
    dem, line, *_ = synthetic(4.0, offset=0.0)
    far = line.copy()
    far[12:16, 1] += 8.5
    road = extract_road(dem, far)
    mid = road.centre[40:-40]
    assert np.abs(mid[:, 1] - (60 + 12 * np.sin(mid[:, 0] / 30))).max() < 0.6


def shake(heights, step, speed=50 / 3.6):
    bend = np.gradient(np.gradient(heights, step, axis=0), step, axis=0)[20:-20]
    return np.std(bend * speed**2 / 9.81, axis=0).max()


def test_short_bumps_are_calmed_but_hills_and_crossfall_stay():
    rng = np.random.default_rng(5)
    s = np.arange(0, 400, 0.5)
    f = np.linspace(0, 1, 17)
    true = 3 * np.sin(s / 30)[:, None] + 0.25 * np.sin(s / 25)[:, None] * (f - 0.5)
    rough = true + rng.normal(0, 0.012, true.shape)
    calm = calm_surface(rough, 0.5)
    assert shake(rough - true, 0.5) > 0.5
    assert shake(calm - true, 0.5) < 0.06
    assert np.abs(calm - true)[20:-20].max() < 0.03


def test_bank_caught_at_the_edge_does_not_lift_the_road():
    z = np.zeros((300, 17))
    z[140:150, 14:] = 1.4
    assert np.abs(calm_surface(z, 0.5)).max() < 0.13


def test_a_lone_hump_is_eased_and_the_rest_is_left_alone():
    s = np.arange(0, 300, 0.5)
    slope = np.repeat((-0.1 * s)[:, None], 17, axis=1)
    hump = 0.09 * np.exp(-(((s - 150) / 2.5) ** 2))[:, None]
    z = slope + hump
    eased = ease_jolts(z, 0.5)
    jolt = np.abs(np.gradient(np.gradient(eased, 0.5, axis=0), 0.5, axis=0)) * (50 / 3.6) ** 2 / 9.81
    assert jolt.max() < 0.2
    assert np.array_equal(eased[s < 120], z[s < 120]) and np.array_equal(eased[s > 180], z[s > 180])
    assert np.abs(eased - slope).max() < 0.09


def test_a_yard_beside_the_road_is_cut_off_where_told():
    dem, line, *_ = synthetic(5.0, 0.0)
    plain = extract_road(dem, line)
    i, j = 80, 120
    swollen = plain.left.copy()
    way = (plain.left - plain.right) / plain.width[:, None]
    swollen[i:j] += way[i:j] * 3 * np.sin(np.linspace(0, np.pi, j - i))[:, None]
    mended = bridge_edge(plain.centre, swollen, plain.s[i] - 2, plain.s[j] + 2)
    assert np.hypot(*(mended - plain.left).T).max() < 0.3
    assert np.hypot(*(swollen - plain.left).T).max() > 2.5
    flat = bridge_edge(plain.centre, swollen, plain.s[i], plain.s[j], straight=True)[i : j + 1]
    assert np.allclose(np.diff(flat, n=2, axis=0), 0, atol=1e-9)


def test_a_folded_edge_is_straightened_and_the_rest_of_the_road_is_untouched():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    assert not flipped(road)["any"].any()
    i = len(road.s) // 2
    bent = road.right.copy()
    bent[i : i + 6] = bent[i : i + 6][::-1]
    folded = Road((road.left + bent) / 2, road.left, bent, road.heights, road.filled, road.start, road.top, road.along)
    assert flipped(folded)["right"].any()
    made = unfolded(folded)
    assert not flipped(made)["any"].any()
    changed = np.flatnonzero((made.right != folded.right).any(1))
    assert i - 12 < changed.min() and changed.max() < i + 18
    assert np.array_equal(made.left, folded.left) and np.array_equal(made.heights, folded.heights) and np.array_equal(made.s, folded.s)
    assert np.array_equal(made.centre, (made.left + made.right) / 2)
    same = unfolded(road)
    assert np.array_equal(same.right, road.right) and np.array_equal(same.left, road.left)


def test_a_level_spot_can_ask_for_a_longer_ramp():
    def fall(spot):
        dem, line, *_ = synthetic(4.0, 0.0)
        road = level(extract_road(dem, line), [spot])
        return road.s, -np.gradient(gaussian_filter1d(road.heights.mean(axis=1), 2), road.s)

    (s, sharp), (_, soft) = fall((50.0, 56.0, 0.04)), fall((50.0, 56.0, 0.04, 4.0, 14.0))
    middle = int(np.argmin(abs(s - 53.0)))
    assert abs(sharp[middle] - 0.04) < 0.015 and abs(soft[middle] - 0.04) < 0.015
    near = (s > 40) & (s < 66)
    assert np.abs(np.diff(soft[near])).max() < np.abs(np.diff(sharp[near])).max() * 0.8


def test_an_inset_narrows_the_asked_side_smoothly_and_keeps_the_surface():
    from futatsuzuka.road import inset

    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    made = inset(road, [("left", 100.0, 130.0, 0.8, 5.0)])
    s = road.s
    assert np.array_equal(made.right, road.right) and np.array_equal(made.s, s)
    lost = road.width - made.width
    assert np.abs(lost[(s > 106) & (s < 124)] - 0.8).max() < 0.01
    assert np.abs(lost[(s < 100) | (s > 130)]).max() < 1e-9
    assert np.abs(np.diff(lost)).max() < 0.13
    i = int(np.argmin(abs(s - 115)))
    assert abs(made.heights[i, 0] - road.heights[i, 0]) < 1e-9
    assert abs(made.heights[i, -1] - road.surface([1 - 0.8 / road.width[i]])[i, 0]) < 0.01
    assert np.array_equal(made.centre, (made.left + made.right) / 2)
    assert inset(road, []) is road
    tight = inset(road, [("left", 100.0, 130.0, 3.0), ("right", 100.0, 130.0, 3.0)])
    assert tight.width.min() > 2.19


def test_a_wavy_edge_is_eased_only_where_asked():
    s = np.arange(0, 200, 0.5)
    wave = 0.5 * np.sin(s / 1.6) * ((s > 80) & (s < 120))
    left, right = np.c_[s, np.full(len(s), 2.0)], np.c_[s, -2.0 + wave]
    road = Road((left + right) / 2, left, right, np.tile(np.linspace(0.0, 0.16, 17), (len(s), 1)), np.zeros(len(s), bool))
    made = eased(road, [("right", 75.0, 125.0)])
    assert np.abs(made.right[:, 1] + 2.0).max() < 0.15
    assert np.array_equal(made.left, road.left) and np.array_equal(made.right[s < 75], road.right[s < 75])
    assert np.abs(made.heights[:, -1] - 0.16).max() < 1e-9
    assert eased(road, []) is road


def test_the_inside_of_a_hairpin_is_smoothed_and_the_outside_is_kept():
    from futatsuzuka.road import fanned

    s = np.arange(0, 60.25, 0.5)
    turn = np.clip((s - 20) / 20, 0, 1) * np.pi
    way = np.c_[np.cos(turn), np.sin(turn)]
    right = np.cumsum(way * np.where((s > 20) & (s < 40), 0.02, 0.5)[:, None], axis=0)
    left = right + np.c_[-way[:, 1], way[:, 0]] * 8.0
    heights = np.tile((30 - 0.12 * s)[:, None], (1, 17))
    road = Road((left + right) / 2, left, right, heights, np.zeros(len(s), bool), along=s)
    made = fanned(road, [("right", 5.0, 55.0, 5.0)])

    def pivot(z):
        return np.ptp(z[(s > 21) & (s < 39), 0])

    assert pivot(road.heights) > 2.0 and pivot(made.heights) < 0.5 * pivot(road.heights)
    assert np.array_equal(made.heights[:, 11:], road.heights[:, 11:])
    assert np.array_equal(made.heights[s < 5], road.heights[s < 5]) and np.array_equal(made.heights[s > 55], road.heights[s > 55])
    assert np.array_equal(made.left, road.left) and np.array_equal(made.right, road.right) and np.array_equal(made.s, s)
    assert fanned(road, []) is road
