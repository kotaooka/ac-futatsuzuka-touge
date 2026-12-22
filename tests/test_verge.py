from pathlib import Path

import numpy as np
import pytest
from test_roadside import Flat

from futatsuzuka import roadside, signboards, structures, verge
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
    parts = verge.frame(straight(), row("frame", 20, 40, "right", [0.8, 3.4]), Bank(1.0), (0, 0))["gutter_plain"]
    p = np.concatenate([part[0] for part in parts])
    assert np.abs(p[:, 1] - Bank(1.0).sample(p[:, 0], 0)).max() < 0.6
    assert np.abs(p[:, 0]).min() > 4.4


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


def test_every_listed_mark_can_be_painted():
    marks = verge.load_marks(DATA / "marks.csv")
    assert {m[0] for m in marks} == {"manhole", "chevron", "crosswalk", "line", "curve", "arrow"}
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
