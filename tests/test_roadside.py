from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import (
    build,
    closing,
    hardware,
    kit,
    paint,
    roadside,
    structures,
    verge,
)
from futatsuzuka.road import Road
from futatsuzuka.roadside import Row

DATA = Path(__file__).resolve().parents[1] / "data"


class Flat:
    def sample(self, x, y):
        return np.zeros(np.shape(x))


def straight(length=200.0):
    s = np.arange(0, length + 0.1, 0.5)
    centre = np.c_[np.zeros(len(s)), -s]
    return Road(centre, centre + [4, 0], centre - [4, 0], np.zeros((len(s), 5)), np.zeros(len(s), bool))


def row(kind, start, end, side, offsets, style=""):
    return Row(kind, start, end, side, np.array(offsets, float), style)


def everything(rows):
    made, hits = roadside.gathered(straight(), rows, Flat(), (0, 0))
    return {k: np.concatenate([p[0] for p in v]) for k, v in made.items() if v}, hits


@pytest.mark.parametrize(("side", "sign"), [("left", 1), ("right", -1)])
def test_the_rail_stands_outside_the_pavement(side, sign):
    made, hits = everything([row("rail", 20, 60, side, [0.2])])
    x = made["rail"][:, 0] * sign
    assert 4.1 < x.min() and x.max() < 4.6
    assert made["rail"][:, 1].max() == pytest.approx(0.75, abs=0.01)
    assert len(hits) == 1


def test_a_hedge_keeps_to_its_measured_width():
    made, _ = everything([row("hedge", 20, 60, "left", [0.3, 1.3])])
    x, y = made["hedge"][:, 0], made["hedge"][:, 1]
    assert 4.15 < x.min() < 4.4 and 5.2 < x.max() < 5.5
    assert 0.7 < y.max() < 0.95


def test_a_hedge_over_a_drop_reaches_down_to_the_ground():
    class Drop:
        def sample(self, x, y, order=1):
            return np.where(np.asarray(x) > 4.8, -1.5, 0.0)

    made, _ = roadside.gathered(straight(), [row("hedge", 20, 60, "left", [0.3, 1.3])], Drop(), (0, 0))
    p = np.concatenate([part[0] for part in made["hedge"]])
    assert p[p[:, 0] > 5.0][:, 1].min() == pytest.approx(-1.65, abs=0.02)
    assert p[p[:, 0] < 4.6][:, 1].min() > -0.5


def test_a_tall_hedge_on_a_steep_bank_does_not_hang_in_the_air():
    class Bank:
        def sample(self, x, y, order=1):
            return -1.3 * np.clip(np.asarray(x) - 4.6, 0, 3.2)

    tall = row("hedge", 20, 60, "left", [0.8, 3.3], "2.2")
    made, _ = roadside.gathered(straight(), [tall], Bank(), (0, 0))
    p = np.concatenate([part[0] for part in made["hedge"]])
    foot = p[(p[:, 0] > 7.0) & (p[:, 1] < 0)]
    assert len(foot) and (foot[:, 1] < Bank().sample(foot[:, 0], foot[:, 2])).all()


def test_the_net_is_behind_the_rail():
    made, _ = everything([row("fence", 20, 60, "right", [0.2])])
    assert made["net"][:, 0].max() < -4.4
    assert made["net"][:, 1].max() == pytest.approx(1.62, abs=0.01)


def test_red_and_repairs_lie_where_they_are_listed():
    road = straight()
    y = -np.arange(0, 200, 0.1)
    lines = {name: np.c_[np.full(len(y), x), y] for name, x in (("centre", 0.0), ("left", 3.6), ("right", -3.6))}
    rows = [("red", 50, 80, []), ("across", 100, 100, []), ("trench", 120, 150, [(120, 1.0), (150, 2.0)])]
    field = paint.Field(road, Flat(), lines, rows, [])
    s = np.array([65, 65, 65, 45, 100, 100, 101, 120.5, 149.5, 149.5], float)
    off = np.array([2, -2, 3.9, 2, 3, -3, 0, 1, 2, 1], float)
    red, patch, _ = paint.repairs(field, s, off, np.full(10, 4.0), np.zeros(10))
    assert (red > 0.5).tolist() == [True] + [False] * 9
    assert (patch > 0.5).tolist() == [False] * 4 + [True, True, False, True, True, False]


def test_red_paint_covers_the_repairs_unless_they_cut_it_and_reaches_the_centre_line():
    road = straight()
    y = -np.arange(0, 200, 0.1)
    lines = {name: np.c_[np.full(len(y), x), y] for name, x in (("centre", 0.0), ("left", 3.6), ("right", -3.6))}
    rows = [("red", 20, 60, []), ("red_cut", 100, 140, []), ("trench", 10, 150, [(10, 2.0), (150, 2.0)])]
    field = paint.Field(road, Flat(), lines, rows, [])
    s = np.array([40, 120, 40, 40], float)
    off = np.array([2, 2, 0.15, 3.45], float)
    red, patch, seam = paint.repairs(field, s, off, np.full(4, 4.0), np.zeros(4))
    assert (red > 0.5).tolist() == [True, True, True, True]
    assert (patch > 0.5).tolist() == [False, True, False, False]
    assert seam[0] < 0.05


def test_the_lists_are_complete():
    rows = roadside.load(DATA / "roadside.csv")
    assert all(r.start <= r.end and (r.offsets >= 0).all() for r in rows)
    assert {r.style for r in rows if r.kind == "sign"} <= set(roadside.PLATES)
    assert all(r.offsets[0] >= 0.5 for r in rows if r.kind in ("pole", "sign", "mirror"))


def test_every_part_has_a_material_and_the_walls_are_unseen():
    rows = [
        row("rail", 20, 60, "left", [0.2]), row("fence", 20, 60, "left", [0.2]), row("tallnet", 70, 90, "left", [1]),
        row("hedge", 100, 120, "left", [0.3, 1.3]), row("pole", 30, 30, "right", [0.6], "lamp"), row("pole", 70, 70, "right", [0.6], "lamp"),
        row("sign", 50, 50, "left", [1.5], "pair"), row("mirror", 90, 90, "right", [1.5], "down"),
    ]
    materials, meshes = build.furnished(straight(), rows, [], [], Flat(), [], (0, 0))
    assert {m.material for m in meshes} <= {m.name for m in materials}
    assert all(not m.renderable for m in meshes if m.name.startswith("1WALL"))
    assert all(np.isfinite(m.points).all() and m.triangles.max() < len(m.points) for m in meshes)


@pytest.mark.parametrize("side", ["left", "right"])
def test_mirrors_look_across_the_road_and_the_way_they_are_told(side):
    for style, uphill in (("down", True), ("up", False)):
        made = roadside.mirror(straight(), row("mirror", 90, 90, side, [1.5], style), Flat(), (0, 0))
        facing = made["mirror"][2].mean(0)
        toward = facing[0] < 0 if side == "left" else facing[0] > 0
        assert toward and (facing[2] < 0) == uphill


def test_grass_keeps_off_the_road_and_out_of_the_hedge():
    made = roadside.tufts(straight(), [row("hedge", 20, 180, "left", [0.3, 1.3])], Flat(), [], (0, 0))
    root = np.concatenate([p[0].reshape(-1, 4, 3)[:, :2].mean(1) for p in made])
    assert (np.abs(root[:, 0]) > 4.0).all()
    near = (root[:, 2] > 21) & (root[:, 2] < 179) & (root[:, 0] > 0)
    assert not ((root[near, 0] > 4.35) & (root[near, 0] < 5.25)).any()


@pytest.mark.skipif(not (DATA.parent / "cache" / "cc0").exists(), reason="素材が無い")
def test_every_texture_is_made():
    names = {name.removesuffix(".dds") for name in build.textures(DATA.parent / "cache")}
    used = {m.name for m in build.furnished(straight(1366.0), roadside.load(DATA / "roadside.csv"), structures.load(DATA / "structures.csv"), verge.load_marks(DATA / "marks.csv"), Flat(), [], (0, 0), kit.load(DATA.parent / "cache"))[0]}
    shown = {build.material(name).textures["txDiffuse"].removesuffix(".dds") for name in used}
    assert shown <= names and {"asphalt", "asphalt_nm", "grass", "white", "yellow", "far"} <= names


def test_no_sign_pole_or_mirror_stands_inside_a_cut_slope_or_wall():
    rows = roadside.load(DATA / "roadside.csv")
    slopes = [r for r in rows if r.kind in ("frame", "wall")]
    buried = [(r.kind, r.start, r.side) for r in rows if r.kind in ("pole", "sign", "mirror") for f in slopes if f.side == r.side and f.start <= r.start <= f.end and r.offsets[0] > f.offsets[0] - 0.15]
    assert buried == []


def test_every_pole_and_sign_stands_clear_of_the_foot_of_a_frame_or_wall():
    rows = roadside.load(DATA / "roadside.csv")
    thick = {"pole": 0.17, "sign": 0.03, "mirror": 0.05}
    near = [(r.kind, r.start, r.side) for r in rows if r.kind in thick for f in rows if f.kind in ("frame", "wall") and f.side == r.side and f.start <= r.start <= f.end and r.offsets[0] + thick[r.kind] > f.offsets[0] - 0.3]
    assert near == []


class Bank:
    def sample(self, x, y):
        return np.maximum(np.asarray(x) - 4.0, 0) * 1.5


def test_a_thicket_sits_on_the_bank_and_stands_taller_than_a_hedge_and_stops_cars_like_a_hedge():
    made, hits = roadside.gathered(straight(), [row("thicket", 20, 60, "left", [2.0, 6.0])], Bank(), (0, 0))
    p = np.concatenate([q[0] for q in made["hedge"]])
    ground = np.maximum(p[:, 0] - 4.0, 0) * 1.5
    above = p[:, 1] - ground
    assert above.max() > 1.2 and above.max() < 2.2
    assert p[:, 0].min() > 5.8 and p[:, 0].max() < 10.3
    wall = np.concatenate([h[0] for h in hits])
    outer = wall[wall[:, 0] > 9.5]
    assert (outer[:, 1] - np.maximum(outer[:, 0] - 4.0, 0) * 1.5).max() > 1.2


def test_ivy_lies_low_on_the_ground_with_no_collider():
    made, hits = roadside.gathered(straight(), [row("ivy", 20, 60, "left", [0.4, 1.1])], Flat(), (0, 0))
    p = np.concatenate([q[0] for q in made["hedge"]])
    assert 0.15 < p[:, 1].max() < 0.33
    assert not hits


class Ridge:
    def sample(self, x, y):
        return np.where(np.abs(np.abs(np.asarray(x, float)) - 5.2) < 0.25, 0.15, 0.0)


def test_no_tuft_hangs_in_the_air_beside_a_narrow_kerb():
    ground = Ridge()
    cards = np.concatenate([q[0] for q in roadside.tufts(straight(), [], ground, [], (0, 0))]).reshape(-1, 4, 3)
    feet = cards[:, :2]
    gap = feet[..., 1] - ground.sample(feet[..., 0], -feet[..., 2])
    assert len(cards) > 100
    assert gap.min(1).max() < 0.06


def test_no_barrier_is_two_faces_in_the_same_place():
    line = np.c_[np.arange(0.0, 9.0), np.zeros(9), np.zeros(9)]
    for p, _, _, t in (roadside.barrier(line), *closing.curtain(line, 1.0, 4.0)):
        assert not hardware.doubled(p, t).any()


def test_a_wrapped_pole_is_the_plain_pole_with_a_band_round_it():
    foot, inward = np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 0.0])
    bare = roadside.mast(foot, inward, 2.0, 11.0, "lamp")
    wrapped = roadside.mast(foot, inward, 2.0, 11.0, "lamp+band")
    assert set(wrapped) - set(bare) == {"sign_hazard"}
    points = wrapped["sign_hazard"][0][0]
    assert 2.5 < points[:, 1].min() and points[:, 1].max() < 4.0
    assert set(roadside.mast(foot, inward, 2.0, 8.0, "plain+band")) == {"pole", "sign_hazard"}


def test_a_hedge_is_cut_where_a_side_road_opens_and_a_rail_is_left_alone():
    mouth = np.array([[2.0, -40.0], [12.0, -40.0], [12.0, -48.0], [2.0, -48.0]])
    rows = [row("hedge", 20, 80, "left", [0.2, 0.9], "0.7"), row("rail", 20, 80, "left", [0.3]), row("hedge", 41, 47, "left", [0.2, 0.9], "0.7"), row("hedge", 20, 80, "right", [0.2, 0.9], "0.7")]
    made = roadside.trimmed(straight(), rows, [mouth])
    assert [(one.kind, one.side) for one in made] == [("hedge", "left"), ("hedge", "left"), ("rail", "left"), ("hedge", "right")]
    assert made[0].end < 39.8 and made[0].end > 39 and made[1].start > 48.2 and made[1].end == 80
    assert made[2] is rows[1]
