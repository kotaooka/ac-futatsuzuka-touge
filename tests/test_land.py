import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

from futatsuzuka import drawn, land
from futatsuzuka.grid import Raster
from futatsuzuka.mesh import Mesh, inside_polygon

DATA = Path(__file__).parents[1] / "data"


class Slope:
    def sample(self, east, north, order=1):
        return 200 + 0.05 * np.asarray(east) + 0.02 * np.asarray(north)


KNOTS = np.array([[0, 0, 9.0], [40, 5, 9.0], [90, 30, 8.0]])


def test_elevation_tiles_follow_the_published_formula():
    image = Image.fromarray(np.array([[[1, 2, 3], [255, 255, 246], [128, 0, 0]]], np.uint8))
    data = io.BytesIO()
    image.save(data, "PNG")
    got = land.decoded(data.getvalue())[0]
    assert got[0] == pytest.approx(660.51) and got[1] == pytest.approx(-0.1) and np.isnan(got[2])


def test_the_second_height_map_fills_the_holes_of_the_first():
    first = Raster(np.array([[1.0, 1.0, np.nan]] * 3, np.float32), 0.0, 3.0, 1.0)
    second = Raster(np.full((5, 5), 7.0, np.float32), -1.0, 4.0, 1.0)
    got = land.Layered(first, second).sample(np.array([0.9, 2.5]), np.array([1.4, 1.4]))
    assert got.tolist() == [1.0, 7.0]


def test_the_edge_of_a_lot_hangs_down_so_nothing_shows_under_it():
    p = np.array([[0.0, 5, 0], [4, 5, 0], [4, 5, 4], [0, 5, 4]])
    part = (p, p[:, [0, 2]], np.tile([0.0, 1, 0], (4, 1)), np.array([[0, 2, 1], [0, 3, 2]]))
    ((q, _, _, t),) = land.edged([part])
    assert q[:, 1].max() == 5 and q[:, 1].min() == pytest.approx(4.75)
    assert len(t) == 16
    assert np.allclose(np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])[:, 1], 0)


def test_a_lot_comes_down_to_the_road_where_it_meets_a_junction():
    lot = np.array([[0.0, 0], [12, 0], [12, 12], [0, 12]])
    junction = np.array([[-20.0, -20], [32, -20], [32, 0], [-20, 0]])
    p = land.lot_parts(lot, Slope(), (0, 0), mouths=[junction])[0]
    lift = p[:, 1] - Slope().sample(p[:, 0], -p[:, 2])
    near, far = np.abs(p[:, 2]) < 0.01, -p[:, 2] > 3
    assert lift[near].max() < 0.02 and lift[near].min() > 0.005
    assert lift[far] == pytest.approx(land.LIFT)


def test_a_side_road_lies_just_above_the_ground():
    out, _, _ = land.road_parts(KNOTS, Slope(), (0, 0))
    p = out["lane"][0][0]
    gap = p[:, 1] - Slope().sample(p[:, 0], -p[:, 2])
    assert gap.min() > -0.06 and gap.max() < 0.12
    assert (out["lane"][0][2][:, 1] > 0.9).all()


def test_a_side_road_can_set_its_centre_line_off_the_middle_and_paint_red_up_to_it():
    straight = np.array([[0, 0, 10.0], [60, 0, 10.0]])
    made = land.paved([("east", "road", straight)], Slope(), (0, 0), middles={"east": ((0, 1.7), (20, 1.3), (60, 0.0))}, reds={"east": (0.5, 40.0, -4.3, None)})
    yellow = np.concatenate([q[0] for q in made["yellow"]])
    red = np.concatenate([q[0] for q in made["road_red"]])
    north = -yellow[:, 2]
    near = np.abs(yellow[:, 0] - 10) < 0.3
    assert near.any() and np.mean(north[near]) == pytest.approx(1.5, abs=0.02)
    assert yellow[:, 0].min() < 1.5
    redn = -red[:, 2][np.abs(red[:, 0] - 10) < 0.3]
    assert redn.max() == pytest.approx(1.5 - 0.075 - 0.05, abs=0.02) and redn.min() == pytest.approx(-4.3, abs=0.02)


def test_the_ground_runs_under_a_side_road_and_meets_its_edge():
    shape = land.outline("road", KNOTS, (0, 0))
    spots = np.random.default_rng(1).uniform([-10, -20], [100, 50], (3000, 2))
    before = np.c_[spots, Slope().sample(*spots.T)]
    lane = drawn.Floor(land.lanes([("side", "road", KNOTS)], Slope(), (0, 0)), None, (0, 0))
    before[:, 2] += 2.0
    after = land.sunk(before, [shape], lane)
    top = lane.sample(*spots.T)
    under, gap = inside_polygon(spots, shape), cKDTree(land.ringed(shape, 0.1)).query(spots)[0]
    deep = under & (gap > 0.3) & np.isfinite(top)
    assert (top[deep] - after[deep, 2]) == pytest.approx(land.SUNK, abs=0.01)
    beside = ~under & (gap < 0.3)
    assert beside.any() and (np.abs(after[beside, 2] - Slope().sample(*spots[beside].T)) < 0.15).all()
    assert (after[gap > 7, 2] == before[gap > 7, 2]).all()


def test_the_rim_of_the_junction_keeps_its_height_where_a_lot_runs_over_it():
    junction = np.array([[0.0, 0], [21.3, -4.7], [26.1, 13.2], [3.7, 17.9]])
    lot = junction + [3.0, 9.0]
    lane = drawn.Floor(land.lanes([("yard", "lot", lot)], Slope(), (0, 0)), None, (0, 0))
    rim = land.ringed(junction, 0.3)
    before = np.c_[rim, Slope().sample(*rim.T)]
    assert inside_polygon(rim, lot).sum() > 20
    assert np.allclose(land.sunk(before, [lot], lane, [junction]), before)


def test_the_soil_beside_the_rim_of_the_junction_stays_under_the_lot():
    junction = np.array([[0.0, 0], [21.3, -4.7], [26.1, 13.2], [3.7, 17.9]])
    lot = junction + [3.0, 9.0]
    lane = drawn.Floor(land.lanes([("yard", "lot", lot)], Slope(), (0, 0)), None, (0, 0))
    rim = land.ringed(junction, 0.3)
    before = np.c_[rim, Slope().sample(*rim.T)]
    bed = land.bedded(before, [lot], lane, [junction])
    under = inside_polygon(rim, lot)
    top = lane.sample(*rim[under].T)
    assert (bed[under, 2] < top - 0.005)[np.isfinite(top)].all()
    assert np.allclose(bed[~under & (cKDTree(land.ringed(lot, 0.05)).query(rim)[0] > 0.1)], before[~under & (cKDTree(land.ringed(lot, 0.05)).query(rim)[0] > 0.1)])


def test_a_yard_covers_its_whole_outline():
    ring = np.array([[0, 0], [30, 0], [30, 20], [15, 8], [0, 20]], float)
    p, _, normal, tris = land.lot_parts(ring, Slope(), (0, 0))
    a, b, c = (p[tris[:, k]][:, [0, 2]] for k in range(3))
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() / 2
    assert area == pytest.approx(420, rel=0.03)
    assert (normal[:, 1] > 0).all()


def test_every_place_belongs_to_one_photo_sheet():
    spots = np.array([[land.WEST + 1, land.SOUTH + 1], [land.EAST - 1, land.NORTH - 1]], float)
    keys = land.sheet_of(spots, (0, 0))
    assert keys.tolist() == [[0, 0], [1, 4]]
    for spot, key in zip(spots, keys):
        uv = land.sheet_uv(spot[None], key, (0, 0))
        assert ((uv >= 0) & (uv <= 1)).all()


class Raised:
    def __init__(self, high):
        self.high = high

    def sample(self, east, north, order=1):
        east = np.asarray(east, float)
        return Slope().sample(east, north) + np.where(east < 0, self.high, 0.0)


def test_a_side_road_climbs_smoothly_to_its_junction_instead_of_leaving_a_step():
    straight = np.array([[0, 0, 8.0], [40, 0, 8.0]])
    junction = np.array([[-10.0, -6], [0.02, -6], [0.02, 6], [-10, 6]])
    flat = land.paved([("east", "road", straight)], Slope(), (0, 0), floor=Slope(), shapes=[junction], middles={}, reds={})
    lifted = land.paved([("east", "road", straight)], Slope(), (0, 0), floor=Raised(0.1), shapes=[junction], middles={}, reds={})
    a, b = flat["lane"][0][0], lifted["lane"][0][0]
    rise = b[:, 1] - a[:, 1]
    start, far = (a[:, 0] > 0.2) & (a[:, 0] < 1.2), a[:, 0] > 3.2
    assert start.any() and rise[start].min() > 0.05 and np.abs(rise[far]).max() < 1e-9
    assert np.all(np.diff(rise[np.abs(a[:, 2]) < 0.01][np.argsort(a[np.abs(a[:, 2]) < 0.01, 0])]) <= 1e-9)


def rim_gap(point, shape):
    a, b = shape, np.roll(shape, -1, 0)
    t = np.clip(((point - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
    return np.linalg.norm(point - (a + t[:, None] * (b - a)), axis=1).min()


def test_a_red_lane_can_reach_the_white_edge_line():
    straight = np.array([[0, 0, 10.0], [60, 0, 10.0]])
    made = land.paved([("west", "road", straight)], Slope(), (0, 0), middles={"west": ((0, 1.0), (60, 1.0))}, reds={"west": (0.5, 40.0, None, "edge")})
    red = np.concatenate([q[0] for q in made["road_red"]])
    white = np.concatenate([q[0] for q in made["white"]])
    north = -red[:, 2][np.abs(red[:, 0] - 10) < 0.3]
    edge = (-white[:, 2][np.abs(white[:, 0] - 10) < 0.3]).max() - 0.075
    assert north.min() == pytest.approx(1.125, abs=0.02) and north.max() == pytest.approx(edge - 0.125, abs=0.03)


def test_every_side_road_meets_its_junction_with_no_strip_of_ground_between():
    import json
    from pathlib import Path

    data = Path(__file__).resolve().parents[1] / "data"
    shapes = [np.array(v) for v in json.loads((data / "junctions.json").read_text(encoding="utf-8")).values()]
    for name, kind, knots in land.load(data / "paved.csv"):
        if kind != "road":
            continue
        line, _ = land.lined(knots)
        side = land.sideways(line)
        for i, back in ((0, 1), (-1, -2)):
            ahead = line[i, :2] - line[back, :2]
            ahead /= np.linalg.norm(ahead)
            half = line[i, 2] / 2
            across = line[i, :2] + side[i] * np.linspace(-half, half, 41)[:, None] + ahead * 0.05
            near = [s for s in shapes if rim_gap(line[i, :2], s) < 1.0]
            if near:
                assert np.any([inside_polygon(across, s) for s in near], axis=0).all(), (name, i)


def test_a_sidewalk_stands_a_kerb_high_above_the_ground_with_a_face_down_to_it_all_round():
    ring = np.array([[0, 0], [8, 0], [8, 2], [0, 2]], float)
    parts = land.walkway_parts(ring, Slope(), (0, 0))
    p = np.concatenate([q[0] for q in parts])
    ground = Slope().sample(p[:, 0], -p[:, 2])
    top = p[:, 1] - ground > 0.05
    assert np.abs(p[top, 1] - ground[top] - land.KERB - land.LIFT).max() < 0.01
    assert (p[~top, 1] < ground[~top]).all()
    side = parts[1]
    rim = side[0][:, [0, 2]]
    assert np.abs(rim[:, 0]).min() < 0.01 and np.abs(rim[:, 0] - 8).min() < 0.01 and np.abs(rim[:, 1]).min() < 0.01 and np.abs(-rim[:, 1] - 2).min() < 0.01


def test_a_gravel_lot_comes_out_as_its_own_pale_stony_surface():
    from futatsuzuka import looks

    ring = [("park", "gravel", np.array([[0, 0], [12, 0], [12, 9], [0, 9]], float))]
    made = land.paved(ring, Slope(), (0, 0), middles={}, reds={})
    assert "gravel" in made and "lane" not in made
    picture = np.asarray(looks.gravel(np.random.default_rng(1)), float)[..., :3]
    grey = picture.mean(-1)
    assert 55 < grey.mean() < 95
    assert grey.std() > 8
    assert np.abs(picture[..., 0] - picture[..., 2]).mean() < 8
    assert land.outline("gravel", ring[0][2], (0, 0)).shape == (4, 2)


def test_concrete_yards_and_fields_come_out_as_their_own_surfaces():
    ring = np.array([[0, 0], [12, 0], [12, 9], [0, 9]], float)
    made = land.paved([("yard", "concrete", ring), ("farm", "field", ring + [20, 0])], Slope(), (0, 0), middles={}, reds={})
    assert {"yard_concrete", "soil"} <= set(made) and "lane" not in made
    assert land.outline("concrete", ring, (0, 0)).shape == land.outline("field", ring, (0, 0)).shape == (4, 2)
    floor = drawn.Floor(land.lanes([("farm", "field", ring)], Slope(), (0, 0)), None, (0, 0))
    assert np.isfinite(floor.sample(np.array([6.0]), np.array([4.0]))).all()


def test_a_yard_over_ground_without_height_is_named_instead_of_built():
    class Half(Slope):
        def sample(self, east, north, order=1):
            return np.where(np.asarray(east) < 6, super().sample(east, north), np.nan)

    ring = np.array([[0, 0], [12, 0], [12, 9], [0, 9]], float)
    with pytest.raises(ValueError, match="yard_7"):
        land.paved([("yard_7", "lot", ring)], Half(), (0, 0), middles={}, reds={})


def test_the_south_east_corner_is_paved_right_up_to_the_junction():
    from pathlib import Path

    from futatsuzuka import junction
    from futatsuzuka.grid import ORIGIN

    data = Path(__file__).resolve().parents[1] / "data"
    rim = land.ringed(junction.load(data / "junctions.json")["t"], 0.1) - ORIGIN
    corner = next(knots[:, :2] for name, _, knots in land.load(data / "paved.csv") if name == "corner")
    beside = rim[(rim[:, 0] > 3) & (rim[:, 0] < 13.5) & (rim[:, 1] > 519) & (rim[:, 1] < 529)]
    assert len(beside) > 80 and inside_polygon(beside, corner).all()


def test_every_movable_barrier_at_the_y_junction_stands_on_paving():
    from pathlib import Path

    from futatsuzuka import junction, structures
    from futatsuzuka.grid import ORIGIN

    data = Path(__file__).resolve().parents[1] / "data"
    paving = [junction.load(data / "junctions.json")["y"] - ORIGIN] + [knots[:, :2] for _, kind, knots in land.load(data / "paved.csv") if kind == "lot"]
    barriers = [thing for thing in structures.load(data / "structures.csv") if thing.kind == "movable"]
    assert len(barriers) == 12
    for thing in barriers:
        line = np.linspace(thing.points[0, :2], thing.points[1, :2], 9)
        assert np.any([inside_polygon(line, shape) for shape in paving], axis=0).all(), thing.points


@pytest.mark.data
def test_no_paved_lot_runs_over_the_white_line_at_the_edge_of_the_road():
    import pickle

    from futatsuzuka.build import NO_LINES

    saved = DATA.parent / "cache" / "road.pkl"
    if not saved.exists():
        pytest.skip("needs a measured road")
    held = pickle.loads(saved.read_bytes())
    road, lines = held["road"], held["lines"]
    s = road.s[cKDTree(road.centre).query(lines["centre"])[1]]
    for name, kind, knots in land.load(DATA / "paved.csv"):
        if kind != "lot":
            continue
        shape = knots[:, :2] + land.ORIGIN
        for side in ("left", "right"):
            line = lines[side][s > NO_LINES, :2]
            assert not inside_polygon(line, shape).any(), (name, side)
            assert cKDTree(land.ringed(shape, 0.05)).query(line)[0].min() > 0.08, (name, side)


def hill():
    side = np.arange(0.0, 501, 50)
    x, y = np.meshgrid(side, side)
    corners = np.c_[x.ravel(), 0.3 * x.ravel(), -y.ravel()]
    i = np.arange(x.size).reshape(x.shape)
    return corners, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


def test_a_wooded_hill_far_off_gets_a_bumpy_top_of_tree_crowns():
    corners, quads = hill()
    points, tris = land.crowned(corners, quads)
    rise = points[:, 1] - 0.3 * points[:, 0]
    inner = (points[:, 0] > 60) & (points[:, 0] < 440) & (points[:, 2] < -60) & (points[:, 2] > -440)
    assert 0.7 < rise[inner].std() < 2
    assert abs(rise[inner].mean()) < 1.5
    assert (np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])[:, 1] > 0).all()


def test_the_crowns_meet_the_coarse_hill_beside_them_without_a_crack():
    corners, quads = hill()
    points, _ = land.crowned(corners, quads)
    rim = (points[:, 0] < 0.01) | (points[:, 0] > 499.9) | (points[:, 2] > -0.01) | (points[:, 2] < -499.9)
    assert points[rim, 1] == pytest.approx(0.3 * points[rim, 0], abs=1e-6)


def test_a_lot_ends_in_a_clean_line_where_it_meets_the_road():
    lot = np.array([[0.0, 0.0], [20.0, 1.0], [19.0, 14.0], [1.0, 13.0]])
    mouth = np.array([[-3.0, -4.0], [24.0, -3.0], [23.0, 4.3], [-2.0, 6.1]])
    part = land.tucked([land.lot_parts(lot, Slope(), (0, 0), mouths=[mouth])], [mouth], (0, 0))[0]
    floor = drawn.Floor([Mesh("lane", part[0], part[1], part[3], "lane")], None, (0, 0))
    grid = np.stack(np.meshgrid(np.arange(1.5, 18.5, 0.1), np.arange(1.5, 12.5, 0.1)), -1).reshape(-1, 2)
    over = floor.sample(*grid.T) - Slope().sample(*grid.T)
    line = 6.1 + (grid[:, 0] + 2.0) * (4.3 - 6.1) / 25.0
    assert (over[grid[:, 1] < line - 0.45] < -0.02).all()
    assert (over[grid[:, 1] > line + 0.05] > 0.005).all()


def test_a_lid_covers_the_channel_and_leaves_the_rest():
    array = np.full((40, 40), 10.0)
    array[:, 18:22] = 8.0
    raster = Raster(array, 0.0, 10.0, 0.25)
    cover = np.array([[3.0, 2.0, 10.0], [7.0, 2.0, 10.4], [7.0, 5.0, 10.4], [3.0, 5.0, 10.0]])
    made = land.lidded(raster, [cover], origin=np.zeros(2))
    assert made.sample(np.array([5.0]), np.array([3.5]))[0] == pytest.approx(10.2, abs=0.02)
    assert made.sample(np.array([5.0]), np.array([8.0]))[0] == pytest.approx(8.0)
    assert (raster.array[:, 18:22] == 8.0).all()


def test_the_bank_of_a_yard_does_not_reach_into_a_wall():
    dem = Raster(np.full((40, 40), 5.0), 0.0, 10.0, 0.25)
    face = np.array([[2.0, 2.0], [8.0, 2.0], [8.0, 4.0], [2.0, 4.0]])
    points = np.array([[3.0, 3.0, 6.5], [3.0, 5.0, 6.5], [4.0, 3.0, 4.2]])
    assert np.allclose(land.lowered(points, [face], dem)[:, 2], [5.0, 6.5, 4.2])
    assert points[0, 2] == 6.5


def test_rows_of_trees_stand_only_on_wooded_hills():
    g = np.arange(-400, 401, land.COARSE)
    x, y = np.meshgrid(g, g)
    high = np.maximum(x, 0) * 0.5
    cells = np.arange((len(g) - 1) ** 2)
    points, uv, normal, tris, owner = land.stands(x, y, high, cells, (x > 0).astype(float))
    assert len(points) and points[:, 0].min() > -land.COARSE - land.STAND[0] / 2
    ground = np.maximum(points[:, 0], 0) * 0.5
    low = uv[:, 1] > 0.5
    assert np.median(points[low, 1] - ground[low]) < 0 < np.median(points[~low, 1] - ground[~low])
    assert len(owner) == len(tris) and tris.max() == len(points) - 1
    assert (normal[:, 1] > 0).all()


def test_the_canopy_photo_keeps_no_black_holes():
    photo = np.full((64, 64, 3), 60.0)
    photo[10:30, 10:30] = 6.0
    made = land.evened(photo, 0.5)
    assert made[20, 20].mean() > 2.5 * 6
    assert made[40, 40].mean() > made[20, 20].mean()


def test_no_row_of_trees_stands_where_the_near_ground_is():
    g = np.arange(-400, 401, land.COARSE)
    x, y = np.meshgrid(g, g)
    cells = np.arange((len(g) - 1) ** 2)
    points = land.stands(x, y, x * 0.5, cells, np.ones(x.shape), taken=lambda spots: spots[:, 0] < 0)[0]
    assert len(points) and points[:, 0].min() > -2


def area(part):
    p, tris = part[0], part[3]
    return np.abs(np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])[:, 1]).sum() / 2


def test_a_lot_does_not_lie_under_another_lot():
    square = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]])
    rows = [("a", "lot", square), ("b", "gravel", square * [1.0, 0.7] + [6.0, 1.5]), ("c", "road", square)]
    (_, first), (_, second) = land.yards(rows, Slope(), (0, 0))
    assert area(first) == pytest.approx(144.0, rel=1e-6)
    assert area(second) == pytest.approx(6.0 * 8.4, rel=1e-6)
    assert second[0][second[3]][:, :, 0].min() == pytest.approx(12.0, abs=1e-6)


def test_a_yard_is_cut_along_the_exact_shape_of_a_bent_junction():
    yard = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0]])
    bent = np.array([[-2.0, -2.0], [22.0, -2.0], [22.0, 3.0], [12.0, 3.0], [10.0, 8.0], [7.0, 5.0], [-2.0, 4.0]])
    part = land.lot_parts(yard, Slope(), (0, 0))
    cut = land.carved(part, bent)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(0.025, 20, 0.05), np.arange(0.025, 15, 0.05)))
    kept = ~inside_polygon(np.c_[x, y], bent)
    assert area(cut) == pytest.approx(kept.mean() * 300.0, rel=2e-3)
    floor = drawn.Floor([Mesh("lane", cut[0], cut[1], cut[3], "lane")], None, (0, 0))
    seen = np.isfinite(floor.sample(x, y))
    assert (seen != kept).mean() < 0.004
    whole = drawn.Floor([Mesh("lane", part[0], part[1], part[3], "lane")], None, (0, 0))
    assert floor.sample(x[seen], y[seen]) == pytest.approx(whole.sample(x[seen], y[seen]), abs=1e-3)


def test_a_yard_meets_the_junction_at_the_same_height():
    yard = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0]])
    mouth = np.array([[-5.0, -5.0], [25.0, -5.0], [25.0, 4.0], [-5.0, 5.0]])
    ((_, part),) = land.yards([("a", "lot", yard)], Slope(), (0, 0), [mouth], floor=land.Lifted(Slope(), 0.12))
    x, y = part[0][:, 0], -part[0][:, 2]
    line = 5.0 - (x + 5.0) / 30.0
    over = part[0][:, 1] - Slope().sample(x, y)
    rim = np.abs(y - line) < 1e-3
    assert rim.sum() > 10 and over[rim] == pytest.approx(0.12, abs=0.006)
    assert over[y > line + 3.1] == pytest.approx(land.LIFT, abs=1e-6)



def test_a_yard_with_its_own_lid_is_told_from_the_rest():
    yard = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    whole, corner = (np.c_[yard * size - 0.1, np.full(4, 5.0)] for size in (1.05, 0.3))
    assert [len(land.under(yard, [lid])) for lid in (whole, corner)] == [1, 0]


class Bumpy:
    def sample(self, x, y, order=1):
        return Slope().sample(np.asarray(x), np.asarray(y)) + 0.04 * np.sin(np.asarray(x) * 2.0)


def test_a_yard_follows_every_bump_of_the_junction_and_of_the_yard_beside_it():
    first, second = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 9.0], [0.0, 9.0]]), np.array([[0.0, 9.0], [20.0, 9.0], [20.0, 15.0], [0.0, 15.0]])
    mouth = np.array([[-5.0, -5.0], [25.0, -5.0], [25.0, 4.0], [-5.0, 4.0]])
    one, two = (part for _, part in land.yards([("a", "lot", first), ("b", "lot", second)], Slope(), (0, 0), [mouth], floor=Bumpy()))
    low, high = (drawn.Floor([Mesh("lane", part[0], part[1], part[3], "lane")], None, (0, 0)) for part in (one, two))
    x = np.arange(0.5, 19.5, 0.05)
    assert low.sample(x, np.full(len(x), 4.002)) == pytest.approx(Bumpy().sample(x, np.full(len(x), 4.002)), abs=0.004)
    assert high.sample(x, np.full(len(x), 9.002)) == pytest.approx(low.sample(x, np.full(len(x), 8.998)), abs=0.004)


def test_a_yard_drawn_just_short_of_the_road_is_drawn_up_to_it():
    road = np.array([[-5.0, -4.0], [25.0, -4.0], [25.0, 0.0], [-5.0, 0.0]])
    yard = np.array([[0.0, 0.5], [20.0, 0.3], [20.0, 12.0], [0.0, 12.0]])
    ((_, _, near),) = land.reached([("a", "lot", yard)], [road], Slope(), (0, 0))
    ((_, part),) = land.yards([("a", "lot", near)], Slope(), (0, 0), floor=Slope(), walks=[road])
    floor = drawn.Floor([Mesh("lane", part[0], part[1], part[3], "lane")], None, (0, 0))
    x = np.arange(1.0, 19.0, 0.1)
    assert floor.sample(x, np.full(len(x), 0.005)) == pytest.approx(Slope().sample(x, np.full(len(x), 0.005)), abs=0.004)
    assert part[0][:, 2].max() < 1e-3 and near[:, 1].max() == pytest.approx(12.0)


def test_a_yard_above_a_wall_stays_behind_it():
    class Terrace:
        def sample(self, x, y, order=1):
            return np.where(np.asarray(y) > 0.25, 1.0, 0.0)

    road = np.array([[-5.0, -4.0], [25.0, -4.0], [25.0, 0.0], [-5.0, 0.0]])
    yard = np.array([[0.0, 0.5], [20.0, 0.5], [20.0, 12.0], [0.0, 12.0]])
    ((_, _, near),) = land.reached([("a", "lot", yard)], [road], Terrace(), (0, 0))
    assert near[:, 1].min() == pytest.approx(0.5)
