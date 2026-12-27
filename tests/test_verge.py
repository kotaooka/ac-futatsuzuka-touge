import itertools
from pathlib import Path

import numpy as np
import pytest
from test_roadside import Flat

from futatsuzuka import akigawa, roadside, signboards, structures, verge
from futatsuzuka.grid import Raster
from futatsuzuka.road import Road
from futatsuzuka.roadside import Row

DATA = Path(__file__).resolve().parents[1] / "data"
FONT = DATA.parent / "cache" / "fonts" / "ZenMaruGothic-Bold.ttf"


class Bank:
    def __init__(self, slope=0.0):
        self.slope = slope

    def sample(self, x, y):
        return np.maximum(np.abs(np.asarray(x, float)) - 4.5, 0) * self.slope


def straight(length=200.0):
    s = np.arange(0, length + 0.1, 0.5)
    centre = np.c_[np.zeros(len(s)), -s]
    return Road(centre, centre + [4, 0], centre - [4, 0], np.zeros((len(s), 17)), np.zeros(len(s), bool))


def row(kind, start, end, side, offsets, style=""):
    return Row(kind, start, end, side, np.array(offsets, float), style)


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_gutter_lies_just_outside_the_pavement(side):
    p, _, n, t = verge.gutter(straight(), row("gutter", 20, 60, side, [0], "lid"), Bank(), (0, 0))["gutter_lid"][0]
    away = np.abs(p[:, 0])
    assert away.min() == pytest.approx(4.0, abs=1e-6) and away.max() == pytest.approx(4.4, abs=1e-6)
    assert p[:, 1].max() == pytest.approx(verge.PROUD, abs=1e-6)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert ((face * n[t[:, 0]]).sum(1) > 0).all()


def test_a_gutter_lid_is_half_a_metre_long():
    p, uv, _, _ = verge.gutter(straight(), row("gutter", 20, 60, "left", [0], "lid"), Bank(), (0, 0))["gutter_lid"][0]
    lids = np.ptp(uv, axis=0).max() * 4
    assert np.ptp(p[:, 2]) / lids == pytest.approx(0.5, abs=0.01)


def test_a_wall_stands_in_front_of_the_bank():
    p, _, _, _ = verge.wall(straight(), row("wall", 20, 60, "left", [1, 4], "stone"), Bank(2.0), (0, 0))["face_stone"][0]
    front = p.reshape(-1, 9, 3)[:, 1:-1].reshape(-1, 3)
    assert (front[:, 1] > Bank(2.0).sample(front[:, 0], 0)).all()


class Lumpy(Bank):
    def sample(self, east, north, order=1):
        east, north = np.broadcast_arrays(np.asarray(east, float), np.asarray(north, float))
        lump = 0.8 * np.exp(-((np.abs(north) - 40.0) ** 2) / 0.8) * (np.abs(east) > 4.2)
        return super().sample(east, north) + lump


def test_no_lump_of_the_bank_sticks_out_of_a_wall():
    ground = Lumpy(2.0)
    p = verge.wall(straight(), row("wall", 20, 60, "left", [1, 4], "stone"), ground, (0, 0))["face_stone"][0][0]
    front = p.reshape(-1, 9, 3)[:, 1:-1].reshape(-1, 3)
    assert (front[:, 1] > ground.sample(front[:, 0], -front[:, 2])).all()


def test_ribs_follow_the_bank():
    parts = verge.frame(straight(), row("frame", 20, 40, "right", [0.8, 3.4]), Bank(1.0), (0, 0))["rib_concrete"]
    p = np.concatenate([part[0] for part in parts])
    assert np.abs(p[:, 1] - Bank(1.0).sample(p[:, 0], 0)).max() < 0.6
    assert np.abs(p[:, 0]).min() > 4.4


def test_a_frame_is_a_grid_of_two_metre_cells_with_an_anchor_on_every_crossing():
    made = verge.frame(straight(), row("frame", 20, 40, "right", [0.8, 6.3]), Bank(1.0), (0, 0))
    assert len(made["steel"]) == 11 * 6
    face = made["face_frame"][0][0].reshape(-1, 23, 3)
    over = face[..., 1] - Bank(1.0).sample(face[..., 0], 0)
    assert (over[1:-1, 1:-1] > -0.01).all()
    assert max(over[0].max(), over[-1].max(), over[:, 0].max(), over[:, -1].max()) < -0.2


def test_the_foot_of_a_frame_leaves_a_low_strip_beside_the_road():
    rows = np.mgrid[0:400, 0:160].astype(float)
    east = -20 + (rows[1] + 0.5) * 0.25
    dem = Raster(np.maximum(np.abs(east) - 4.0, 0) * 2.0, -20.0, 0.0, 0.25)
    out = verge.benched(straight(), [row("frame", 20, 40, "right", [1.15, 6.65])], dem)
    changed = np.flatnonzero((out.array < dem.array - 0.01).any(0))
    side = np.sign(-20 + (changed + 0.5) * 0.25)
    assert len(changed) and len(set(side)) == 1
    x = side[0] * (np.abs(straight().right[0, 0]) + np.array([0.5, 0.9]))
    north = straight().centre[60, 1]
    assert (out.sample(x, np.full(2, north)) <= verge.BENCH + 0.15).all()


def test_a_frame_stops_where_the_bank_is_level():
    made = verge.frame(straight(), row("frame", 20, 40, "right", [0.8, 6.3]), Bank(0.1), (0, 0))
    assert not made["rib_concrete"] and not made["steel"]


def test_every_rib_is_bedded_in_the_face_and_stands_proud_of_it():
    made = verge.frame(straight(), row("frame", 20, 40, "right", [0.8, 6.3]), Lumpy(1.0), (0, 0))
    face = made["face_frame"][0][0].reshape(-1, 23, 3)[1:-1, 1:-1].reshape(-1, 3)
    normal = made["face_frame"][0][2].reshape(-1, 23, 3)[1:-1, 1:-1].reshape(-1, 3)
    for p, *_ in made["rib_concrete"]:
        near = np.linalg.norm(p[:, None] - face[None], axis=2).argmin(1)
        away = ((p - face[near]) * normal[near]).sum(1)
        assert away.min() < 0.02 and away.max() > 0.05


def test_the_fallen_leaves_lie_at_the_bottom_of_every_cell():
    made = verge.frame(straight(), row("frame", 20, 40, "right", [0.8, 6.3]), Bank(1.0), (0, 0))
    down = made["face_frame"][0][1].reshape(-1, 23, 2)[1:-1, 1:-1, 1]
    assert np.allclose(down[:, :: verge.RIB_CELLS] * 2 % 1, 0)
    assert (np.diff(down, axis=1) < 0).all()


def test_flags_hang_clear_above_the_road():
    p = np.concatenate([part[0] for part in verge.flags(straight(), row("flags", 50, 50, "left", [0]), Bank(), (0, 0))["flag"]])
    assert p[:, 1].min() > 4.7 and np.ptp(p[:, 0]) > 6


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_banner_reads_the_right_way_from_the_road(side):
    p, uv, n, _ = verge.banner(straight(), row("banner", 20, 24, side, [0.3], "banner"), Bank(), (0, 0))["sign_banner"][0]
    seen_from = n[0]
    assert seen_from[0] * p[0, 0] < 0
    start, end = p[uv[:, 0] == 0].mean(0), p[uv[:, 0] == 1].mean(0)
    assert np.cross([0, 1, 0], seen_from) @ (end - start) > 0


def test_marks_sit_on_the_pavement_at_the_place_listed():
    marks = [("manhole", np.array([[50.0, 2.0]]), 0.0, ""), ("chevron", np.array([[80.0, 2.0]]), 0.3, "white"), ("crosswalk", np.array([[-3.0, -100.0], [3.0, -100.0]]), 4.0, "white")]
    made = verge.painted(straight(), marks, Bank(), (0, 0))
    lid = made["manhole"][0][0]
    assert lid.mean(0) == pytest.approx([2.0, verge.PAINTED, 50.0], abs=0.02)
    tip = np.vstack([m[0] for m in made["white"][:2]])
    assert tip[:, 2].max() > 79.9 and abs(tip[tip[:, 2].argmax(), 0] - 2) < 0.2
    bars = made["white"][2:]
    assert len(bars) == 8 and all(np.ptp(bar[0][:, 2]) == pytest.approx(4.0, abs=0.01) for bar in bars)


def test_a_line_clears_a_narrow_ridge_between_its_middle_and_its_edge():
    ridge = lambda plan: np.where(np.abs(plan[:, 0] - 0.12) < 0.03, 0.03, 0.0)
    part = verge.ribbon(np.array([[0.0, 0.0], [0.0, 4.0]]), 0.45, ridge, (0, 0))
    assert part[0][:, 1].min() >= 0.03


def test_every_listed_mark_can_be_painted():
    marks = verge.load_marks(DATA / "marks.csv")
    assert {m[0] for m in marks} == {"manhole", "chevron", "crosswalk", "line", "curve", "arrow", "arrow_right", "arrow_straight_left", "area", "text_止まれ", "across_止まれ", "navi", "bar"}
    for parts in verge.painted(straight(1366.0), marks, Bank(), (0, 0)).values():
        for p, uv, n, t in parts:
            assert np.isfinite(p).all() and np.isfinite(uv).all() and (n[:, 1] == 1).all() and t.max() < len(p)


@pytest.mark.skipif(not FONT.exists(), reason="書体が無い")
def test_every_board_named_has_a_picture_and_no_real_facility_is_named():
    boards = signboards.boards(FONT)
    used = {plate[3] for plates in roadside.PLATES.values() for plate in plates} | {r.style for r in roadside.load(DATA / "roadside.csv") if r.kind == "banner"}
    used |= {t.style for t in structures.load(DATA / "structures.csv") if t.kind in ("notice", "monument", "column") and t.style}
    assert used <= set(boards)
    assert all(np.log2(side) % 1 == 0 for image in boards.values() for side in image.size)
    text = Path(signboards.__file__).read_text(encoding="utf-8")
    assert not any(word in text for word in ("ひので", "山の子", "谷戸沢", "メモリアル", "グランド", "組合", "042"))
    rows = "".join(path.read_text(encoding="utf-8") for path in DATA.rglob("*.csv"))
    assert not any(word in rows for word in ("山の子", "谷戸沢"))


@pytest.mark.skipif(not FONT.exists(), reason="書体が無い")
def test_the_no_overtaking_sign_shows_a_short_arrow_and_a_longer_one_swinging_right_as_sign_314():
    image = np.asarray(signboards.boards(FONT)["nopass"]).astype(int)
    blue = (image[..., 2] > 120) & (image[..., 0] < 80)
    left, right = blue[:, 160:205], blue[:, 240:]
    assert left.any() and right.any()
    assert np.nonzero(left)[0].min() > 230 and np.nonzero(right)[0].min() < 130
    swing = blue[280:300].nonzero()[1]
    assert swing.max() > 310 and blue[380:400].nonzero()[1].min() > 240
    red = (image[..., 0] > 150) & (image[..., 1] < 80)
    assert red[205:240, 180:220].any() and red[350:390, 360:400].any()


def test_flexible_posts_stand_upright():
    made = structures.delineator(np.array([[0.0, 0.0, 0.0]]), 0.8)
    assert made["flag"][0][0][:, 1].max() == pytest.approx(0.81)


def test_a_wide_chevron_spans_the_lane_and_points_down_the_road():
    road = straight()
    made = verge.painted(road, [("chevron", np.array([[80.0, 2.05, 1.78, 1.0]]), 0.35, "white")], Flat(), (0, 0))
    p = np.vstack([m[0] for m in made["white"]])
    across = p[:, 0]
    assert across.min() < 0.4 and across.max() > 3.7
    middle, edge = np.abs(across - 2.05) < 0.3, np.abs(across - 2.05) > 1.5
    assert p[middle, 2].mean() > p[edge, 2].mean() + 0.7


def test_the_chevron_arms_end_parallel_to_the_edge_line():
    road = straight()
    made = verge.painted(road, [("chevron", np.array([[80.0, 2.05, 1.78, 1.0]]), 0.35, "white")], Flat(), (0, 0))
    for mesh in made["white"]:
        p = mesh[0]
        tip = p[np.abs(np.abs(p[:, 0] - 2.05) - 1.78) < 0.01]
        assert len(tip) == 3
        assert np.ptp(tip[:, 2]) == pytest.approx(0.35 * np.hypot(1.0, 1.78) / 1.78, abs=0.01)


def upward(mesh):
    p, _, _, t = mesh
    return np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1]


def test_a_manhole_has_a_raised_rim_and_a_low_lid_you_can_feel():
    marks = [("manhole", np.array([[50.0, 2.0]]), 0.0, "")]
    made = verge.bumps(straight(), marks, [], Flat(), (0, 0))
    lid, rim = made["MANHOLE"]
    assert lid[0][:, 1].max() == pytest.approx(verge.LID_HIGH) and rim[0][:, 1].max() == pytest.approx(verge.RIM_HIGH)
    reach = np.hypot(rim[0][:, 0] - 2.0, rim[0][:, 2] - 50.0)
    assert reach.min() == pytest.approx(verge.LID, abs=0.01) and reach.max() == pytest.approx(verge.LID + verge.RIM, abs=0.01)
    assert all((upward(m) > 0).all() for m in made["MANHOLE"])


def test_a_patch_across_the_road_has_a_low_ridge_at_both_seams_from_edge_to_edge():
    made = verge.bumps(straight(), [], [("across", 100.0, 100.0, []), ("red", 20, 60, [])], Flat(), (0, 0))
    strips = made["SEAM"]
    assert len(strips) == 2
    for strip, at in zip(strips, (100.0 - verge.SEAM_AT, 100.0 + verge.SEAM_AT)):
        p = strip[0]
        assert p[:, 2].mean() == pytest.approx(at, abs=0.01) and np.ptp(p[:, 2]) == pytest.approx(verge.SEAM_WIDE, abs=0.01)
        assert p[:, 1].max() == pytest.approx(verge.SEAM_HIGH) and np.ptp(p[:, 0]) > 7.0
        assert (upward(strip) > 0).all()


def turns(kind):
    corner = np.array([[0.0, 0.0], [10.0, 0.0], [15.0, 5.0], [15.0, 15.0]])
    made = verge.painted(straight(), [(kind, corner, 0.2, "white")], Bank(), (0, 0))
    middle = made["white"][0][0][1::3][:, [0, 2]] * [1, -1]
    way = np.diff(middle, axis=0)
    angle = np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(way[:, 1], way[:, 0])))))
    return corner, middle, angle


def test_a_curve_runs_smoothly_through_every_listed_point():
    corner, middle, angle = turns("curve")
    assert np.linalg.norm(middle[:, None] - corner[None], axis=2).min(0).max() < 0.01
    assert angle.max() < 8


def test_a_line_keeps_its_corners():
    _, _, angle = turns("line")
    assert angle.max() > 40


def near(outline, point, tol=0.02):
    return np.hypot(*(outline - point).T).min() < tol


def flat_area(outline):
    x, y = outline.T
    return abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2


def painted_area(kind):
    made = verge.painted(straight(), [(kind, np.array([[0.0, 0.0], [0.0, 5.0]]), 0.0, "white")], Bank(), (0, 0))
    total = 0.0
    for p, _, _, t in made["white"]:
        q = p[:, [0, 2]] * [1, -1]
        u, v = q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        assert (cross > 0).all()
        total += cross.sum() / 2
    return total


def test_a_straight_arrow_follows_the_order_drawing():
    o = verge.outline("")
    assert near(o, [0, 5]) and near(o, [-0.225, 2.5]) and near(o, [0.225, 2.5])
    assert near(o, [-0.075, 0]) and near(o, [0.075, 0]) and o[:, 0].max() == pytest.approx(0.225)


def test_a_right_turn_arrow_turns_its_stem_into_a_flat_head_lying_along_the_lane_as_drawn_by_kictec():
    o = verge.outline("right")
    assert near(o, [0.225, 5.0]) and near(o, [0.55, 3.9]) and near(o, [0.225, 2.8])
    assert o[:, 0].min() == pytest.approx(-0.075) and o[:, 0].max() == pytest.approx(0.55) and o[:, 1].max() == pytest.approx(5.0)
    outer = o[(o[:, 0] > -0.07) & (o[:, 0] < 0.22) & (o[:, 1] > 3.99)]
    inner = o[(o[:, 0] > 0.08) & (o[:, 0] < 0.22) & (o[:, 1] > 3.5) & (o[:, 1] < 3.75)]
    assert len(outer) >= 3 and np.hypot(*(outer - [0.225, 3.98]).T) == pytest.approx(0.3, abs=1e-6)
    assert len(inner) >= 3 and np.hypot(*(inner - [0.225, 3.57]).T) == pytest.approx(0.15, abs=1e-6)


def test_a_straight_and_left_arrow_has_the_same_flat_head_on_a_slanted_neck_near_its_root_as_drawn_by_kictec():
    o = verge.outline("straight_left")
    assert near(o, [0, 5]) and near(o, [-0.225, 2.8]) and near(o, [0.225, 2.8]) and o[:, 0].max() == pytest.approx(0.225)
    assert near(o, [-0.225, 2.5]) and near(o, [-0.55, 1.4]) and near(o, [-0.225, 0.3])
    assert near(o, [-0.075, 0.9]) and near(o, [-0.075, 1.63]) and near(o, [-0.225, 1.01]) and near(o, [-0.225, 1.73])
    assert o[:, 0].min() == pytest.approx(-0.55)


@pytest.mark.parametrize("kind", ["arrow", "arrow_right", "arrow_straight_left", "arrow_straight_right"])
def test_an_arrow_is_painted_as_its_whole_outline_facing_up(kind):
    assert painted_area(kind) == pytest.approx(flat_area(verge.outline(kind[6:])), rel=1e-6)


def test_a_red_area_is_filled_under_the_white_paint():
    square = np.array([[-1.0, 1.0], [1.0, 1.0], [1.0, 3.0], [-1.0, 3.0]])
    made = verge.painted(straight(), [("area", square, 0.0, "road_red"), ("line", np.array([[0.0, 0.0], [0.0, 4.0]]), 0.15, "white")], Bank(), (0, 0))
    p, _, _, t = made["road_red"][0]
    a, b, c = (p[t[:, k]][:, [0, 2]] for k in range(3))
    u, v = b - a, c - a
    assert np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2 == pytest.approx(4.0, abs=1e-6)
    assert p[:, 1].max() < made["white"][0][0][:, 1].min()


def across(points, x):
    for a, b in itertools.pairwise(points):
        if min(a[0], b[0]) <= x <= max(a[0], b[0]):
            return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
    return None


@pytest.mark.parametrize(("x", "seen"), [(-28.0, (533.2, 536.07, 539.3)), (-24.5, (533.55, 536.5, 539.9)), (17.5, (533.97, 531.04, 527.93)), (29.5, (532.2, 529.17, 526.1))])
def test_the_lanes_before_the_crossing_lie_where_the_aerial_photo_shows_them(x, seen):
    rows = [points[:, :2] for kind, points, _, colour in verge.load_marks(DATA / "marks.csv") if kind in ("line", "curve") and colour in ("white", "yellow")]
    lines = np.array([y for y in (across(verge.smooth(p, 0.05) if len(p) > 2 else p, x) for p in rows) if y is not None and 520 < y < 545])
    for y in seen:
        assert np.abs(lines - y).min() < 0.12, (y, lines.tolist())


def test_every_lane_before_the_crossing_has_two_arrows_of_its_kind_8_to_14_metres_apart_as_in_the_aerial_photo():
    arrows = [(kind, points[:, :2]) for folder in (DATA, DATA / "akigawa") for kind, points, _, _ in verge.load_marks(folder / "marks.csv") if kind.startswith("arrow") and points[0, 1] > 500]
    assert len(arrows) == 8
    for kind in ("arrow", "arrow_right", "arrow_straight_left"):
        same = [p for k, p in arrows if k == kind]
        for p in same:
            mates = [q for q in same if q is not p and abs(q[0, 1] - p[0, 1]) < 2.5 and np.sign(q[0, 0]) == np.sign(p[0, 0])]
            assert len(mates) == 1 and 8 < np.hypot(*(mates[0][1] - p[1])) < 14


def test_the_lane_leaving_to_the_west_is_red_like_the_road_beyond():
    from futatsuzuka.mesh import inside_polygon

    areas = [points[:, :2] for kind, points, _, colour in verge.load_marks(DATA / "marks.csv") if kind == "area" and colour == "road_red"]
    spots = np.array([[-28.2, 531.8], [-21.0, 532.5]])
    assert np.any([inside_polygon(spots, a) for a in areas], axis=0).all()
    beyond = min(roadside.load_surface(DATA / "akigawa" / "surface.csv"), key=lambda row: row[1])
    assert beyond[0] == "red" and beyond[1] <= 24.5 and beyond[2] > 45


def test_both_lanes_entering_from_the_east_are_red_up_to_the_stop_line():
    from futatsuzuka.mesh import inside_polygon

    areas = [points[:, :2] for kind, points, _, colour in verge.load_marks(DATA / "marks.csv") if kind == "area" and colour == "road_red"]
    spots = np.array([[17.0, 528.9], [17.0, 531.9], [29.0, 527.6], [29.0, 530.9]])
    assert np.any([inside_polygon(spots, a) for a in areas], axis=0).all()


def edge_gap(points, shape):
    a, b = shape, np.roll(shape, -1, 0)
    t = np.clip(((points[:, None] - a) * (b - a)).sum(2) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * (b - a)), axis=2).min(1)


def test_junction_paint_stays_on_the_pavement():
    import json

    from futatsuzuka import land
    from futatsuzuka.mesh import inside_polygon

    shapes = [np.array(v) for v in json.loads((DATA / "junctions.json").read_text(encoding="utf-8")).values()]
    roads = [land.outline(kind, knots, (0, 0)) for _, kind, knots in land.load(DATA / "paved.csv") if kind == "road"]
    mouth = np.array(akigawa.MOUTH)
    roads.append(np.r_[mouth, mouth[::-1] + [-3.0, -0.75]])
    rim = np.concatenate([land.ringed(shape, 0.05) for shape in shapes])
    open_rim = rim[~np.any([inside_polygon(rim, r) | (edge_gap(rim, r) < 0.1) for r in roads], axis=0)]
    for kind, points, width, _ in verge.load_marks(DATA / "marks.csv"):
        if kind not in ("line", "curve", "crosswalk"):
            continue
        p = points[:, :2]
        dense = verge.smooth(p, 0.05) if kind == "curve" else np.vstack([np.linspace(a, b, 60) for a, b in itertools.pairwise(p)])
        need = 0.05 if kind == "crosswalk" else width / 2 + 0.05
        gap = np.hypot(*(dense[:, None] - open_rim[None]).transpose(2, 0, 1)).min(1)
        on = np.any([inside_polygon(dense, shape) for shape in shapes], axis=0) | np.any([inside_polygon(dense, r) for r in roads], axis=0)
        near = gap < 2
        assert on[near].all() and (not near.any() or gap[near].min() >= need), (kind, points.tolist())


@pytest.mark.skipif(not FONT.exists(), reason="書体が無い")
def test_no_roadside_board_shows_a_plain_face():
    boards = signboards.boards(FONT)
    shown = {plate[3] for r in roadside.load(DATA / "roadside.csv") if r.kind == "sign" for plate in roadside.PLATES[r.style]}
    inner = {name: np.asarray(boards[name]).astype(int)[boards[name].height // 8:-boards[name].height // 8, boards[name].width // 8:-boards[name].width // 8] for name in shown}
    plain = sorted(name for name, image in inner.items() if image.std(axis=(0, 1)).max() < 6)
    assert plain == []


def test_the_faded_board_stands_on_two_legs():
    assert roadside.LEGS["faded"] == 2


@pytest.mark.parametrize("style", ["stone", "boulder", "cobble"])
def test_both_ends_of_a_wall_are_closed_and_its_foot_reaches_well_below_the_ground(style):
    parts = verge.wall(straight(), row("wall", 20, 60, "left", [1, 2], style), Bank(2.0), (0, 0))[f"face_{style}"]
    p = np.concatenate([part[0] for part in parts])
    tris = [part[0][part[3]] for part in parts]
    normal = np.concatenate([np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) for t in tris])
    centre = np.concatenate([t.mean(1) for t in tris])
    endwise = np.abs(normal[:, 2]) > 0.7 * np.linalg.norm(normal, axis=1)
    assert endwise.any() and centre[endwise, 2].min() < 20.5 and centre[endwise, 2].max() > 59.5
    assert p[:, 1].min() < Bank(2.0).sample(5.0, 0) - 0.9


def test_a_boulder_wall_bulges_stone_by_stone():
    plain = verge.wall(straight(), row("wall", 20, 60, "left", [1, 2], "stone"), Bank(2.0), (0, 0))["face_stone"][0][0]
    lumpy = verge.wall(straight(), row("wall", 20, 60, "left", [1, 2], "boulder"), Bank(2.0), (0, 0))["face_boulder"][0][0]
    reach = np.abs(lumpy[:, 0]) - np.interp(lumpy[:, 1], np.sort(plain[:, 1]), np.abs(plain[np.argsort(plain[:, 1]), 0]))
    assert len(lumpy) > 4 * len(plain) and np.std(np.abs(lumpy[:, 0])) > 0.04
    assert reach.max() - reach.min() > 0.12


def test_the_stones_of_a_cobble_wall_are_as_big_as_a_head():
    from futatsuzuka import boulders

    x = np.linspace(0, 1, 2000)
    _, cell = boulders.cobbles(np.repeat(x[None], 9, 0), np.linspace(0.05, 0.95, 9)[:, None])
    long = 2.4 * 9 / (np.diff(cell, axis=1) != 0).sum()
    assert 0.2 < long < 0.4


def test_the_red_paint_runs_on_across_the_joint_into_the_side_roads_without_a_grey_strip():
    from futatsuzuka import land
    from futatsuzuka.mesh import inside_polygon

    areas = [points[:, :2] for kind, points, _, colour in verge.load_marks(DATA / "marks.csv") if kind == "area" and colour == "road_red"]
    rows = {name: knots for name, kind, knots in land.load(DATA / "paved.csv")}
    for name in ("east",):
        start, _, _, _ = land.REDS[name]
        mouth = rows[name][0, :2]
        ahead = rows[name][1, :2] - mouth
        ahead /= np.linalg.norm(ahead)
        inner = mouth - ahead * 0.2 + np.array([-ahead[1], ahead[0]]) * -1.6
        assert start == 0.0
        assert np.any([inside_polygon(inner[None], a) for a in areas])


@pytest.mark.parametrize("name", ["home_plate", "camera_home"])
def test_the_gate_boards_carry_writing(name):
    font = Path(__file__).resolve().parents[1] / "cache" / "fonts" / "ZenMaruGothic-Bold.ttf"
    if not font.exists():
        pytest.skip("書体が無い")
    picture = np.asarray(signboards.facilities(font)[name], float)
    assert picture.std() > 20


@pytest.mark.skipif(not FONT.exists(), reason="書体が無い")
def test_stop_text_is_painted_inside_its_box_with_the_first_letter_furthest_away():
    made = verge.painted(straight(), [("text_止まれ", np.array([[0.0, 0.0], [0.0, 4.5]]), 1.2, "white")], Bank(), (0, 0))
    p, _, _, t = made["white"][0]
    q = p[:, [0, 2]] * [1, -1]
    u, v = q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    assert (cross > 0).all()
    assert 0.15 * 1.2 * 4.5 < cross.sum() / 2 < 0.6 * 1.2 * 4.5
    assert q[:, 0].min() >= -0.61 and q[:, 0].max() <= 0.61 and q[:, 1].min() >= -0.01 and q[:, 1].max() <= 4.51
    far = verge.letters("止まれ")[: verge.letters("止まれ").shape[0] // 3]
    assert np.array_equal(far, verge.letters("止")[: far.shape[0]])


@pytest.mark.skipif(not FONT.exists(), reason="書体が無い")
def test_stop_text_written_across_puts_the_first_letter_on_the_readers_left():
    made = verge.painted(straight(), [("across_止まれ", np.array([[0.0, 0.0], [0.0, 1.0]]), 2.7, "white")], Bank(), (0, 0))
    q = made["white"][0][0][:, [0, 2]] * [1, -1]
    assert np.ptp(q[:, 0]) > 2.0 and np.ptp(q[:, 1]) < 1.01
    ink = verge.letters("止まれ", True)
    assert ink.shape[1] == 3 * ink.shape[0]
    assert np.array_equal(ink[:, : ink.shape[0]], verge.letters("止", True))


class Hump:
    def sample(self, x, y):
        return 0.03 * np.exp(-((np.asarray(y, float) + 50.27) ** 2) / 0.004)


def test_a_painted_line_clears_a_hump_between_its_points(monkeypatch):
    ground = Hump()
    monkeypatch.setattr(verge, "ground_height", lambda road, dem, origin: lambda plan: dem.sample(plan[:, 0], plan[:, 1]))
    p, _, _, _ = verge.painted(straight(), [("line", np.array([[0.0, -48.0], [0.0, -53.0]]), 0.15, "white")], ground, (0, 0))["white"][0]
    line = p.reshape(-1, 3, 3)[:, 1]
    order = np.argsort(line[:, 2])
    north = np.linspace(-52.9, -48.1, 400)
    over = np.interp(-north, line[order, 2], line[order, 1]) - ground.sample(0, north)
    assert over.min() > 0.004 and over.max() < 0.05


def test_the_unseen_face_of_a_boulder_wall_stays_close_to_its_stones():
    rows = [row("wall", 20, 60, "left", [1, 1.45], "boulder")]
    made, hits = verge.gathered(straight(), rows, Lumpy(0.3), (0, 0))
    from scipy.spatial import cKDTree

    stones = np.concatenate([q[0] for q in made["face_boulder"]])
    seen = stones[stones[:, 1] > Lumpy(0.3).sample(stones[:, 0], -stones[:, 2]) - 0.2]
    p, _, _, t = hits[0]
    fine = np.concatenate([p[t[:, 0]] * (1 - a - b) + p[t[:, 1]] * a + p[t[:, 2]] * b for a in np.linspace(0, 1, 9) for b in np.linspace(0, 1 - a, 9)])
    assert cKDTree(fine).query(seen)[0].max() < 0.4


def test_the_two_way_arrow_is_a_broad_solid_arrow_on_a_yellow_board():
    if not FONT.exists():
        pytest.skip("書体が無い")
    red = np.asarray(signboards.facilities(FONT)["arrow_both"], int)
    red = (red[..., 0] > 180) & (red[..., 1] < 120)
    high = red.sum(0)
    assert 0.45 < high[len(high) // 2] / high.max() < 0.6
    assert np.flatnonzero(high).min() < 0.08 * len(high) and np.flatnonzero(high).max() > 0.92 * len(high)
    wide, tall, _ = structures.NOTICES["arrow_both"]
    assert 1.3 < wide / tall < 1.5


class Creeping:
    def sample(self, east, north, order=1):
        away = np.broadcast_arrays(np.asarray(east, float), np.asarray(north, float))[0] - 4.0
        return np.interp(away, [0, 0.4, 0.6, 1.0, 1.2, 1.5, 2.0, 2.5, 5.0], [0, 0.12, 0.21, 0.6, 1.04, 1.64, 2.78, 3.57, 5.4])


def test_the_foot_of_a_leaning_wall_covers_the_bank_that_rises_before_it():
    p = verge.wall(straight(), row("wall", 20, 60, "left", [1.1, 4.6], "stone"), Creeping(), (0, 0))["face_stone"][0][0]
    middle = p[np.abs(p[:, 2] - 40) < 0.51]
    middle = middle[np.argsort(middle[:, 0])]
    at = np.linspace(4.75, 5.1, 8)
    assert (np.interp(at, middle[:, 0], middle[:, 1]) > Creeping().sample(at, 0) - 0.02).all()


class Hollow(Bank):
    def sample(self, east, north, order=1):
        east, north = np.broadcast_arrays(np.asarray(east, float), np.asarray(north, float))
        return super().sample(east, north) - 0.9 * np.exp(-((np.abs(north) - 40.0) ** 2) / 0.05) * (np.abs(east) > 7.5)


def test_the_top_edge_of_a_wall_reaches_the_ground_where_the_ground_dips():
    ground = Hollow(2.0)
    p = verge.wall(straight(), row("wall", 20, 60, "left", [1, 4], "stone"), ground, (0, 0))["face_stone"][0][0].reshape(-1, 9, 3)
    assert (p[:, -1, 1] < ground.sample(p[:, -1, 0], -p[:, -1, 2]) - 0.2).all()


def test_the_speed_figures_stand_side_by_side_and_fill_their_whole_box():
    ink = verge.letters("40", "speed")
    rows, cols = ink.shape
    empty = np.flatnonzero(~ink.any(0))
    assert len(empty) and abs(empty.mean() - (cols - 1) / 2) < 1
    left, right = ink[:, : empty[0]], ink[:, empty[-1] + 1 :]
    assert ink[0].any() and ink[-1].any() and ink[:, 0].any() and ink[:, -1].any()
    middle = right[rows // 2]
    assert middle[:4].all() and middle[-4:].all() and not middle[len(middle) // 2]
    bar = left[int(rows * 0.7)]
    assert bar.mean() > 0.9 and left[int(rows * 0.95)].mean() < 0.5


def test_a_speed_mark_is_as_long_and_wide_as_the_table_says():
    made = verge.text("40", np.array([[0.0, 0], [0, 5]]), 1.25, lambda flat: np.zeros(len(flat)), (0, 0), "speed")[0]
    spots = made[0] if isinstance(made, tuple) else made.positions
    assert np.ptp(spots[:, 0]) == pytest.approx(1.25, abs=0.03) and np.ptp(spots[:, 2]) == pytest.approx(5, abs=0.05)


def test_every_painted_area_of_the_extension_can_be_filled():
    areas = [points[:, :2] for kind, points, _, _ in verge.load_marks(DATA / "akigawa" / "marks.csv") if kind == "area"]
    assert len(areas) > 20
    for points in areas:
        verge.ears(points)


def test_the_arrow_for_straight_and_right_mirrors_the_one_for_left():
    left, right = verge.outline("straight_left"), verge.outline("straight_right")
    assert left[:, 0].min() < -0.5 < 0.5 < right[:, 0].max()
    assert np.allclose(np.sort(left[:, 0]), np.sort(-right[:, 0]))


def test_two_lines_that_meet_share_one_mitred_corner():
    marks = [("line", np.array([[0.0, 0.0], [4.0, 0.0]]), 0.2, "white"), ("line", np.array([[4.0, 0.0], [4.0, 3.0]]), 0.2, "white")]
    level = lambda spots: np.zeros(len(spots))
    joined = verge.turns(marks)
    first, second = (verge.ribbon(line, width, level, (0, 0), turned=(joined.get((k, 0), 0.0), joined.get((k, -1), 0.0)))[0] for k, (_, line, width, _) in enumerate(marks))
    plan = lambda p: {tuple(np.round([x, -z], 3)) for x, _, z in p}
    assert {(4.1, -0.1), (3.9, 0.1)} <= plan(first) & plan(second)


def test_the_diamonds_have_whole_corners():
    checked = 0
    for folder in ("akigawa", "circuit"):
        bars = [points[:, :2] for kind, points, *_ in verge.load_marks(DATA / folder / "marks.csv") if kind == "bar" and len(points) == 4]
        for k in range(len(bars) - 3):
            group = bars[k : k + 4]
            if not all(np.hypot(*(group[j][1] - group[(j + 1) % 4][0])) < 0.03 for j in range(4)):
                continue
            tips = np.array([bar[0] for bar in group])
            assert 4.5 < np.hypot(*(tips[0] - tips[2])) < 5.5 and 1.2 < np.hypot(*(tips[1] - tips[3])) < 1.8
            assert all(np.hypot(*(group[j][2] - group[(j + 1) % 4][3])) < 0.03 for j in range(4))
            checked += 1
    assert checked >= 23


def test_the_foot_of_a_stone_wall_runs_straight_into_the_ground():
    rows = np.linspace(0, 3, 16)
    face = np.stack([np.stack([np.full(16, float(k)), rows, np.where(rows < 0.3, 0.4, -0.2 * rows)], -1) for k in range(8)])
    made = verge.rested(face)
    assert np.abs(np.diff(made[:, :, 2], axis=1)).max() < 0.1
    assert np.allclose(made[:, 6:], face[:, 6:])


@pytest.mark.skipif(not FONT.exists(), reason="書体が無い")
def test_every_board_has_sides_that_are_powers_of_two():
    assert not {name: image.size for name, image in signboards.boards(FONT).items() if any(side & (side - 1) for side in image.size)}
