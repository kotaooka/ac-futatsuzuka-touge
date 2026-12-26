import numpy as np
import pytest

from futatsuzuka import build
from futatsuzuka.build import at_mouth, markings, under_joint
from futatsuzuka.road import Road


def straight(length=200.0):
    s = np.arange(0, length + 0.1, 0.5)
    centre = np.c_[np.zeros(len(s)), -s]
    return Road(centre, centre + [4, 0], centre - [4, 0], np.zeros((len(s), 5)), np.zeros(len(s), bool))


def test_the_junction_pavement_stops_beside_the_road():
    assert at_mouth(straight(), np.array([[5.0, -5.0], [5.0, -100.0], [5.0, -198.0]])).tolist() == [True, False, True]


def test_paving_a_little_wider_than_the_road_begins_with_a_taper():
    road = straight()
    shape = np.array([[-4.0, -180.0], [4.35, -180.0], [4.35, -215.0], [-4.0, -215.0]])
    (soil,) = build.tapers(road, [shape])
    begin = -(200.0 - build.MOUTH["south"])
    spots = np.array([[4.1, begin - 0.1], [4.3, begin - 1.0], [4.1, begin - 1.5], [4.3, begin - 2.9], [3.9, begin - 0.1], [4.05, begin + 0.8]])
    assert build.inside_polygon(spots, soil).tolist() == [True, True, False, False, False, True]
    flared = np.array([[-4.0, -180.0], [9.0, -180.0], [9.0, -215.0], [-4.0, -215.0]])
    assert build.tapers(road, [flared]) == []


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


def test_a_skirt_hangs_under_every_open_edge_of_the_junction_paving_and_faces_both_ways():
    points = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 2], [0, 0, 2], [1, 0, 1]], float)
    tris = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    p, t, source = build.skirt(points, tris)
    assert np.allclose(p[:, [0, 2]], points[source][:, [0, 2]])
    assert len(t) == 4 * 2 * 2
    assert p[:, 1].min() == pytest.approx(-build.SKIRT) and p[:, 1].max() == 0
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert np.allclose(face[:, 1], 0) and (np.abs(face).sum(1) > 0).all()
    edges = {tuple(sorted(map(tuple, p[t[k, :2]].round(6)))) for k in range(len(t))}
    assert len(edges) >= 4
    centre = p[t].mean(1)
    outward = face[:, [0, 2]] @ np.array([1.0, 0.0]) * np.sign(centre[:, 0] - 1)
    assert (outward[np.abs(centre[:, 0] - 1) > 0.9] > 0).sum() == (outward[np.abs(centre[:, 0] - 1) > 0.9] < 0).sum()


def test_a_painted_tile_is_kept_only_while_the_ground_under_it_is_the_same():
    from futatsuzuka.grid import Raster
    from futatsuzuka.paint import STRIDE

    heights = np.zeros((1600, 1600), np.float32)
    before = {key: build.relief(Raster(heights, -100.0, 300.0, 0.25), key) for key in ((0, 0), (1, 0))}
    row, col = (300 - 50) * 4, (100 + 50) * 4
    changed = heights.copy()
    changed[row, col] = 0.5
    after = {key: build.relief(Raster(changed, -100.0, 300.0, 0.25), key) for key in before}
    assert after[0, 0] != before[0, 0] and after[1, 0] == before[1, 0]
    edge = heights.copy()
    edge[row, int((100 + STRIDE + 3.6) * 4)] = 0.5
    assert build.relief(Raster(edge, -100.0, 300.0, 0.25), (0, 0)) != before[0, 0]


def test_paving_that_ends_at_sunken_ground_is_lit_as_flat_up_to_its_rim():
    points = np.array([[0, 0, 0], [0, 0, 2], [2, 0, 0], [2, 0, 2], [2.2, -0.4, 0], [2.2, -0.4, 2]], float)
    tris = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]])
    paved = np.array([True, True, False, False])
    assert np.allclose(build.lit(points, tris, paved)[:4], [0, 1, 0])
    assert build.lit(points, tris, ~paved)[2:, 1].max() < 0.6


def test_every_plain_road_surface_shines_no_more_than_the_painted_road():
    shine = {name: build.material(name).values["ksSpecular"] for name in ("lane", "road_red", "road_worn", "road_green", "road_pale", "road_lemon")}
    assert set(shine.values()) == {0}


def test_a_steep_bank_is_lit_from_the_sky_and_a_level_lot_is_left_alone():
    made = build.raised(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    assert made[0, 1] > 0.6
    assert np.allclose(made[1], [0, 1, 0])
    assert np.allclose(np.linalg.norm(made, axis=1), 1)
