import json
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import build, circuit, facade, grid, land, looks, roadside, structures
from futatsuzuka.grid import Raster
from futatsuzuka.kn5 import Kn5, Material, Mesh, read_kn5, write_kn5
from futatsuzuka.mesh import inside_polygon
from futatsuzuka.structures import Thing

DATA = Path(__file__).resolve().parents[1] / "data"


class Flat:
    def sample(self, x, y):
        return np.zeros(np.shape(x))


def one(kind, points, **options):
    return structures.gathered([Thing(kind, np.array(points, float), **options)], Flat(), (0, 0))


def facing(part):
    p, _, n, t = part
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    return (f * n[t[:, 0]]).sum(1)


@pytest.mark.parametrize("order", [1, -1])
def test_a_block_has_the_listed_corners_and_faces_outwards(order):
    made, hits = one("block", [[0, 0, 5], [10, 0, 5], [10, 6, 7], [0, 6, 7]][::order], base=-1, style="siding/red")
    wall = np.concatenate([w[0] for w in made["wall_siding"]])
    assert wall.min(0) == pytest.approx([0, -1, -6]) and wall.max(0) == pytest.approx([10, 7, 0])
    for part in made["wall_siding"]:
        assert ((part[0].mean(0) - [5, 3, -3]) * part[2][0] * [1, 0, 1]).sum() > 0
        assert (facing(part) > 0).all()
    roof = made["roof_red"][0]
    assert roof[2][0, 1] > 0.9 and (facing(roof) > 0).all()
    assert len(hits) == 4


def test_windows_run_level_under_a_sloping_roof():
    made, _ = one("block", [[0, 0, 7], [10, 0, 7], [10, 6, 10], [0, 6, 10]], style="window/red")
    glass = np.concatenate([w[0] for w in made["wall_window"]])
    assert set(np.round(glass[:, 1], 6)) == {0.0, 6.6}
    plain = np.concatenate([w[0] for w in made["wall_tile"]])
    assert plain[:, 1].min() == pytest.approx(-4) and set(np.round(plain[:, 1], 6)) == {-4.0, 0.0, 6.6, 7.0, 10.0} and plain[:, 1].max() == pytest.approx(10)


def test_a_hip_roof_rises_from_the_eaves_to_the_listed_ridge():
    made, _ = one("hip", [[0, 0, 4], [12, 0, 4], [12, 8, 4], [0, 8, 4]], high=7, style="window/grey")
    roof = np.concatenate([r[0] for r in made["roof_grey"]])
    assert roof[:, 1].min() == pytest.approx(4) and roof[:, 1].max() == pytest.approx(7)
    wall = np.concatenate([w[0] for w in made["wall_window"]])
    assert 0.3 < wall[:, 0].min() < 1.2
    assert all(r[2][0, 1] > 0 for r in made["roof_grey"])


@pytest.mark.parametrize(("facing", "way"), [(0, (0, -1)), (90, (1, 0)), (180, (0, 1)), (270, (-1, 0))])
def test_a_signal_hangs_over_the_road_and_looks_the_listed_way(facing, way):
    made, _ = one("signal", [[0, 0], [4, 0]], high=5.4, style="stop", facing=facing)
    p, uv, n, _ = made["signal_red_on"][0]
    right = np.cross([0, 1, 0], n[0])
    assert p.mean(0)[[0, 2]] - right[[0, 2]] * structures.LENS_GAP == pytest.approx([4, 0], abs=0.1)
    assert p[:, 1].mean() == pytest.approx(5.4, abs=0.01)
    assert n[0, [0, 2]] == pytest.approx(way, abs=1e-9)
    assert np.corrcoef(p @ right, uv[:, 0])[0, 1] > 0.99


@pytest.mark.parametrize(("style", "lenses"), [("go", ("green_on", "yellow_flash", "red_off")), ("stop", ("green_off", "yellow_off", "red_on"))])
def test_the_lenses_go_green_yellow_red_from_left_to_right_under_hoods(style, lenses):
    made, _ = one("signal", [[0, 0], [4, 0]], high=5.4, style=style, facing=180)
    face = np.array([0.0, 0.0, 1.0])
    right = np.cross([0, 1, 0], face)
    centres = [made[f"signal_{name}"][0][0].mean(0) @ right for name in lenses]
    assert centres == sorted(centres)
    assert np.ptp([made[f"signal_{name}"][0][0].mean(0) @ face for name in lenses]) < 1e-6
    hoods = np.concatenate([q[0] for q in made["signal"]])
    assert (hoods @ face).max() > made[f"signal_{lenses[2]}"][0][0].mean(0) @ face + 0.08


def test_lit_lenses_are_bright_and_dark_lenses_are_dim():
    bright, dim = (np.asarray(looks.lens((255, 46, 40), on)).astype(float) for on in (True, False))
    assert bright[..., 0].max() > 200 and dim[..., 0].max() < 130
    assert bright[0, 0].sum() == dim[0, 0].sum()


def test_a_rail_faces_the_left_of_its_path():
    made, _ = one("rail", [[0, 0], [20, 0]])
    beam = made["rail"][0][0]
    assert abs(beam[:, 2].min()) < 0.1 or beam[:, 2].min() < 0
    assert np.concatenate([p[0] for p in made["rail"]])[:, 2].max() > 0.05


def test_a_tall_net_is_as_high_as_measured():
    made, hits = one("net", [[0, 0], [20, 5], [40, 5]], high=5)
    assert made["net"][0][0][:, 1].max() == pytest.approx(5)
    assert len(hits) == 1


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown structure"):
        one("castle", [[0, 0]])


def test_a_colour_value_goes_to_its_own_slot(tmp_path):
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], float)
    model = Kn5({}, [Material("m", "ksPerPixel", {"ksEmissive": (1.0, 2.0, 3.0), "ksDiffuse": 0.3}, {})], [Mesh("a", p, p[:, [0, 2]], np.array([[0, 2, 1]]), "m")], [])
    write_kn5(tmp_path / "a.kn5", model)
    back = read_kn5(tmp_path / "a.kn5").materials[0].values
    assert back["ksEmissive"] == pytest.approx((1.0, 2.0, 3.0)) and back["ksDiffuse"] == pytest.approx(0.3)


def test_a_fence_that_turns_a_corner_has_a_post_on_the_corner():
    path = np.array([[0.0, 0.0], [0.0, -3.4], [1.9, -3.4], [1.9, -2.2]])
    foot = structures.net(path, 1.2, Flat(), (0, 0))[1][:, [0, 2]] * [1, -1]
    for corner in path:
        assert np.hypot(*(foot - corner).T).min() < 1e-6
    assert np.hypot(*np.diff(foot, axis=0).T).max() < structures.NET_POST * 1.5


def test_nothing_listed_stands_on_the_junctions():
    shapes = [np.array(v) for v in json.loads((DATA / "junctions.json").read_text(encoding="utf-8")).values()]
    things = structures.load(DATA / "structures.csv")
    night_gate = np.array([[27.3, -571.2], [34.9, -567.0]])
    leaves = structures.evened(night_gate, 0.05)
    for thing in things:
        if thing.kind in ("wire", "delineator"):
            continue
        if thing.kind in ("gate", "notice") and all(np.hypot(*(leaves - p).T).min() < 0.3 for p in thing.points[:, :2]):
            continue
        feet = thing.points[:1, :2] if thing.kind == "signal" else thing.points[:, :2]
        if thing.kind in ("net", "rail"):
            feet = structures.evened(thing.points, 0.5)
        for shape in shapes:
            assert not inside_polygon(feet, shape).any(), (thing.kind, feet[0])


def test_every_listed_structure_can_be_built():
    made, hits = structures.gathered(structures.load(DATA / "structures.csv"), Flat(), (0, 0))
    assert hits
    for name, parts in made.items():
        build.material(name)
        for p, uv, n, t in parts:
            assert np.isfinite(p).all() and np.isfinite(uv).all() and len(p) == len(uv) == len(n) and t.max() < len(p)


def test_the_plates_hang_in_the_order_seen_on_site():
    assert [p[3] for p in roadside.PLATES["trio"]] == ["limit", "nopass", "nopark"]
    assert [p[3] for p in roadside.PLATES["quad"]] == ["end", "limit", "nopass", "nopark"]


class Bank:
    def sample(self, x, y):
        return np.where(np.asarray(y) > 1, 4.0, 0.0)


def test_an_l_shaped_roof_covers_the_building_and_nothing_else():
    ring = [[0, 0, 5], [10, 0, 5], [10, 4, 5], [4, 4, 5], [4, 9, 5], [0, 9, 5]]
    made, _ = one("block", ring, base=0, style="metal/flat")
    p, _, n, t = made["roof_flat"][0]
    a, b, c = (p[t[:, k]][:, [0, 2]] for k in range(3))
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    assert area.sum() == pytest.approx(60)
    assert (facing(made["roof_flat"][0]) > 0).all() and n[0, 1] == 1


def test_a_retaining_wall_stays_low_where_there_is_no_bank():
    made, _ = one("retaining", [[0, 0], [20, 0]], high=3.0, style="stone")
    assert made["face_stone"][0][0][:, 1].max() < 0.5
    held, _ = structures.gathered([Thing("retaining", np.array([[0.0, 0], [20, 0]]), high=3.0, style="stone")], Bank(), (0, 0))
    p = held["face_stone"][0][0]
    assert p[:, 1].max() == pytest.approx(3.0)
    assert p[p[:, 1] > 2, 2].max() < 0


def test_a_gate_pillar_is_square_and_goes_into_the_ground_with_a_collider():
    made, hits = one("pillar", [[0, 0]], high=2.3)
    box = made["fence"][0][0]
    assert box[:, 1].max() == pytest.approx(2.3, abs=0.01) and box[:, 1].min() < 0
    assert np.ptp(box[:, 0]) == pytest.approx(structures.PILLAR, abs=0.01) and np.ptp(box[:, 2]) == pytest.approx(structures.PILLAR, abs=0.01)
    assert len(hits) == 1


def test_graves_and_solar_panels_stand_on_the_ground():
    for kind, part in (("graves", "grave"), ("solar", "panel")):
        made, _ = one(kind, [[0, 0], [12, 0]], high=2.0)
        lowest = min(p[0][:, 1].min() for group in made.values() for p in group)
        assert lowest <= 0 and len(made[part]) >= 3


@pytest.mark.parametrize("style", sorted(structures.NOTICES))
def test_a_notice_faces_the_way_it_is_told_and_stands_clear_of_the_ground(style):
    face = structures.heading(302)
    p, uv, n, _ = structures.notice(np.zeros(3), 0.4, face, style)[f"sign_{style}"][0]
    assert n[0] == pytest.approx(face) and p[:, 1].min() == pytest.approx(0.4)
    left, right = p[uv[:, 0] == 0].mean(0), p[uv[:, 0] == 1].mean(0)
    assert np.cross(structures.UP, face) @ (right - left) > 0


def test_a_carved_stone_has_its_words_on_the_front():
    face = structures.heading(38)
    made = structures.arched(np.zeros(3), 1.9, face, "cemetery_stone")
    p = made["sign_cemetery_stone"][0][0]
    assert (p @ face).min() == pytest.approx(0.2) and p[:, 1].max() == pytest.approx(2.15)
    assert all(np.isfinite(part[2]).all() for part in made["grave"])


def test_the_view_kept_open_lies_in_front_of_a_board():
    ring = structures.seen(np.array([10.0, 20.0]), structures.heading(90), 2.0)
    assert inside_polygon(np.array([[14.0, 20.0], [14.0, 21.0], [9.0, 20.0], [10.5, 23.0]]), ring).tolist() == [True, True, False, False]


def test_some_windows_light_up_at_night_exactly_over_the_glass():
    ring = np.array([[0.0, 6.6, 0.0], [14.4, 6.6, 0.0], [14.4, 6.6, -10.8], [0.0, 6.6, -10.8]])
    made = structures.dressed(ring, 0.0, "window")
    glow = made["window_glow"]
    every = 2 * 2 * (4 + 3) * 2
    assert 0.15 * every <= len(glow) <= 0.7 * every
    high = (facade.GLASS_ROWS[1] - facade.GLASS_ROWS[0]) * facade.STOREY
    for p, _, n, _ in glow:
        assert np.ptp(p[:, 1]) == pytest.approx(high)
        assert p[:, 1].min() >= 0.0 and p[:, 1].max() <= 6.6
        outside = (p[:, [0, 2]] - [7.2, -5.4]) * n[:, [0, 2]]
        assert outside.sum(1).min() > 0


def test_no_window_lights_up_below_the_ground():
    ring = [[0.0, 0.0, 9.9], [14.4, 0.0, 9.9], [14.4, -10.8, 9.9], [0.0, -10.8, 9.9]]
    made, _ = one("block", ring, base=-3.3, style="window/flat")
    assert made["window_glow"] and min(p[0][:, 1].min() for p in made["window_glow"]) > 0.3


def test_no_road_mark_is_drawn_under_a_signal_head():
    import csv

    heads = np.array([thing.points[-1, :2] for thing in structures.load(DATA / "structures.csv") if thing.kind == "signal"])
    with open(DATA / "marks.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] in ("line", "curve")]
    for row in rows:
        p = np.array([[float(v) for v in q.split(":")[:2]] for q in row["points"].split(";")])
        middle = (p[:-1] + p[1:]) / 2
        near = np.linalg.norm(np.concatenate([p, middle])[:, None] - heads[None], axis=2).min(0)
        assert (near > 0.8).all(), row["points"]


def test_a_walk_signal_hangs_from_a_side_arm_with_a_tall_push_button_plate_beside_it():
    made, _ = one("walk", [[0, 0]], high=2.9, style="go", facing=180)
    lamp = made["walk_go"][0][0]
    plate = made["sign_push"][0][0]
    across = lambda p: np.hypot(p[:, 0], p[:, 2])
    assert across(lamp).min() > 0.45
    assert np.ptp(plate[:, 1]) > 2 * max(np.ptp(plate[:, 0]), np.ptp(plate[:, 2]))
    assert across(plate).mean() < across(lamp).mean()
    assert abs(plate[:, 1].mean() - lamp[:, 1].mean()) < 0.4
    housing = made["signal"][0][0]
    face = np.array([0.0, 0.0, 1.0]) if np.ptp(housing[:, 2]) < np.ptp(housing[:, 0]) else np.array([1.0, 0.0, 0.0])
    assert np.ptp(housing @ face) < 0.16


def test_a_mesh_gate_is_a_green_frame_filled_with_chain_link_across_its_whole_opening():
    made, hits = one("gate", [[0, 0], [4, 0]], high=1.8, style="mesh")
    assert "steel" not in made
    frame = np.concatenate([q[0] for q in made["fence"]])
    link = np.concatenate([q[0] for q in made["net"]])
    assert np.ptp(link[:, 0]) > 3.8 and np.ptp(link[:, 1]) > 1.6
    assert frame[:, 1].max() == pytest.approx(1.8, abs=0.08)
    assert len(hits) == 1


def test_a_standing_notice_blocks_a_car_across_its_whole_board():
    _, hits = one("notice", [[0, 0]], high=0.9, style="landfill", facing=180)
    across = np.concatenate([h[0] for h in hits])
    wide = structures.NOTICES["landfill"][0]
    assert np.ptp(across[:, 0]) >= wide - 0.01
    assert across[:, 1].min() < 0.1 and across[:, 1].max() > 0.9 + structures.NOTICES["landfill"][1] - 0.1


def test_the_two_pillars_beside_the_drive_of_the_home_are_as_high_as_each_other():
    posts = sorted((t for t in structures.load(DATA / "structures.csv") if t.kind == "gatepost"), key=lambda t: t.points[0, 0])
    assert len(posts) == 3
    assert abs(posts[0].high - posts[1].high) <= 0.15 and posts[2].high < posts[1].high - 0.8


def test_a_gatepost_is_a_tall_concrete_pillar_with_its_name_plate_on_the_road_face():
    made, hits = one("gatepost", [[0, 0]], high=2.9, style="home_plate", facing=180)
    pillar = np.concatenate([q[0] for q in made["wall_post"]])
    assert pillar[:, 1].max() == pytest.approx(2.9, abs=0.02)
    assert len(np.unique(np.round(pillar[:, 0], 3))) >= 4
    assert 0.7 < np.ptp(pillar[:, 0]) < 1.0 and 0.4 < np.ptp(pillar[:, 2]) < 0.7
    plate = made["sign_home_plate"][0][0]
    assert np.ptp(plate[:, 1]) > 2 * np.ptp(plate[:, 0])
    assert plate[:, 2].min() > pillar[:, 2].max() - 0.01
    assert len(hits) == 1


def test_the_stains_of_a_gatepost_run_down_from_its_top():
    made, _ = one("gatepost", [[0, 0]], high=2.9, facing=180)
    for p, uv, n, _ in made["wall_post"]:
        side = np.abs(n[:, 1]) < 0.5
        assert np.allclose(uv[side, 1], (2.9 - p[side, 1]) / structures.POST_SHEET, atol=0.02)


def test_the_low_gatepost_carries_the_intercom():
    made, _ = one("gatepost", [[0, 0]], high=1.9, style="intercom", facing=180)
    box = made["trim_white"][0][0]
    assert 1.0 < box[:, 1].min() and box[:, 1].max() < 1.6 and not any(name.startswith("sign_") for name in made)


def test_a_slatted_gate_is_close_set_brown_slats_across_the_opening():
    made, _ = one("gate", [[0, 0], [3, 0]], high=1.5, style="slats")
    slats = made["slat_brown"]
    assert len(slats) >= 3 / 0.12
    top = np.concatenate([q[0] for q in slats])[:, 1].max()
    assert top == pytest.approx(1.5, abs=0.05)


def test_a_green_gate_is_two_leaves_of_green_bars_split_by_a_middle_post():
    made, hits = one("gate", [[0, 0], [5, 0]], high=2.0, style="green")
    assert "steel" not in made
    steel = np.concatenate([q[0] for q in made["fence"]])
    assert steel[:, 1].max() == pytest.approx(2.06, abs=0.03)
    middle = [q[0] for q in made["fence"] if np.ptp(q[0][:, 0]) < 0.15 and abs(q[0][:, 0].mean() - 2.5) < 0.05 and np.ptp(q[0][:, 1]) > 2.0]
    assert middle
    assert len(hits) == 1


def test_a_barbed_net_leans_three_wires_out_to_the_right_of_its_line():
    made, _ = one("net", [[0, 0], [10, 0]], high=1.8, style="barbed")
    wires = np.concatenate([q[0] for q in made["wire"]])
    assert len(made["wire"]) >= 3
    assert wires[:, 1].min() > 1.75 and wires[:, 1].max() < 2.3
    assert wires[:, 2].mean() > 0.1


@pytest.mark.parametrize(("long", "posts"), [(2.4, 2), (4.0, 3)])
def test_a_movable_barrier_is_a_ribbed_white_beam_on_round_posts_and_an_open_steel_sill(long, posts):
    made, hits = one("movable", [[0, 0], [long, 0]], style="left", facing=180)
    beam = np.concatenate([q[0] for q in made["beam_white"]])
    middle = beam[np.abs(beam[:, 0] - long / 2) < long / 2 - 0.61]
    ends = beam[np.abs(beam[:, 0] - long / 2) > long / 2 - 0.35]
    assert beam[:, 1].max() == pytest.approx(0.95, abs=0.04) and beam[:, 1].min() > 0.45
    front = middle[middle[:, 2] > 0]
    ridge = front[:, 2].max()
    valley = front[np.abs(front[:, 1] - np.mean([middle[:, 1].min(), middle[:, 1].max()])) < 0.03]
    assert ridge - valley[:, 2].max() > 0.05
    assert ends[:, 2].max() > ridge
    tip = beam[beam[:, 0] > beam[:, 0].max() - 0.005]
    assert np.abs(tip[:, 2]).max() < 0.5 * ridge
    assert len(made["post_white"]) == posts
    sill = np.concatenate([q[0] for q in made["sill_rust"]])
    assert sill[:, 1].max() < 0.35
    hollow = (np.abs(sill[:, 1] - 0.24) < 0.03) & (np.abs(sill[:, 2]) < 0.1)
    assert not hollow.any() and len(made["sill_rust"]) == 3
    plate = made["sign_chevron_left"][0][0]
    assert plate[:, 1].min() > 1.0
    assert len(hits) == 1


def test_a_kerbstone_is_a_low_block_on_the_ground_that_slopes_down_at_both_ends():
    made, hits = one("kerbstone", [[0, 0], [3, 0]], high=0.15)
    p = np.concatenate([q[0] for q in made["gutter_plain"]])
    assert p[:, 1].max() == pytest.approx(0.15, abs=0.01) and p[:, 1].min() < -0.05
    assert p[(p[:, 0] < 0.01) | (p[:, 0] > 2.99), 1].max() < 0.03
    assert np.ptp(p[:, 2]) == pytest.approx(0.35, abs=0.05)
    assert not hits


def test_a_white_delineator_is_white_with_orange_bands():
    made, _ = one("delineator", [[0, 0]], high=0.8, style="white")
    white, orange = (np.concatenate([q[0] for q in made[name]]) for name in ("post_white", "band_orange"))
    assert white[:, 1].max() == pytest.approx(0.8, abs=0.03) and len(made["band_orange"]) == 2
    assert np.ptp(orange[:, 1]) < 0.3 and orange[:, 1].min() > 0.45


def test_the_ends_of_a_retaining_wall_are_closed():
    path = np.array([[0.0, 0.0], [20.0, 0.0]])

    class Slope:
        def sample(self, east, north, order=1):
            return np.maximum(np.asarray(north, float), 0) * 0.6

    parts = structures.retaining(path, 3.0, "stone", Slope(), (0, 0))[0]["face_stone"]
    points = np.concatenate([np.round(part[0], 3) for part in parts])
    index = np.cumsum([0] + [len(part[0]) for part in parts])
    tris = np.concatenate([part[3] + i for part, i in zip(parts, index, strict=False)])
    _, same = np.unique(points, axis=0, return_inverse=True)
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, count = np.unique(np.sort(same.ravel()[edges], axis=1), axis=0, return_counts=True)
    first = np.unique(np.sort(same.ravel()[edges], axis=1), axis=0, return_index=True)[1]
    for a, b in points[edges[first[count == 1]]]:
        middle = (a + b) / 2
        assert middle[1] < Slope().sample(0, -middle[2]) + 0.01


def test_every_window_has_glass_lit_or_not_and_a_sill_that_stands_out():
    ring = np.array([[0.0, 6.6, 0.0], [14.4, 6.6, 0.0], [14.4, 6.6, -10.8], [0.0, 6.6, -10.8]])
    made = structures.dressed(ring, 0.0, "window")
    assert len(made["window_glow"]) + len(made["window_pane"]) == 2 * 2 * (4 + 3) * 2
    glass = np.concatenate([part[0] for part in made["window_pane"]])
    frame = np.concatenate([part[0] for part in made["steel"]])
    assert glass[:, 2].max() < frame[:, 2].max() < 0.2
    assert all((facing(part) > 0).all() for part in made["window_pane"] + made["steel"])


def test_no_window_opens_into_a_building_that_stands_against_the_wall():
    near = [[0, 0, 6.6], [7.2, 0, 6.6], [7.2, 7.2, 6.6], [0, 7.2, 6.6]]
    beside = [[7.2, 0, 6.6], [14.4, 0, 6.6], [14.4, 7.2, 6.6], [7.2, 7.2, 6.6]]
    made, _ = structures.gathered([Thing("block", np.array(ring, float), style="window/flat") for ring in (near, beside)], Flat(), (0, 0))
    glass = np.array([part[0].mean(0) for name in ("window_glow", "window_pane") for part in made[name]])
    assert len(glass) and not (np.abs(glass[:, 0] - 7.2) < 0.2).any()


@pytest.mark.parametrize("facing", [180, 165, 205])
def test_the_fan_grille_lies_flat_on_the_front_of_its_unit_whatever_the_listed_heading(facing):
    made, _ = one("services", [[0, 0], [20, 0]], base=4.0, high=1.0, facing=facing)
    for unit, fan in zip(made["trim_white"], made["grille"], strict=True):
        front = unit[0][:, 2].max()
        assert fan[0][:, 2].min() > front - 0.001 and fan[0][:, 2].max() < front + 0.03


def test_outdoor_units_stand_on_the_ledge_and_the_wall_below_has_dark_slots():
    made, _ = one("services", [[0, 0], [20, 0]], base=4.0, high=1.0, facing=180)
    white = np.concatenate([part[0] for part in made["trim_white"]])
    assert white[:, 1].min() >= 4.0 and white[:, 1].max() < 4.8
    slots = np.concatenate([part[0] for part in made["recess"]])
    assert slots[:, 1].min() == pytest.approx(1.0) and slots[:, 1].max() < 4.0


def test_a_house_under_a_hip_roof_keeps_the_windows_on_all_its_sides():
    made, _ = one("hip", [[0, 0, 7], [14, 0, 7], [14, 10, 7], [0, 10, 7]], high=10, style="window/grey")
    glass = np.array([part[2][0] for name in ("window_glow", "window_pane") for part in made.get(name, [])])
    assert len({tuple(np.round(n, 3)) for n in glass}) == 4


class Terrace:
    def sample(self, east, north, order=1):
        return 3.0 * np.clip((np.asarray(north, float) - 1.0) / 1.5, 0, 1)


def test_a_masonry_wall_covers_the_bank_behind_it_and_carries_its_fence():
    path = np.array([[0.0, 1.0], [20.0, 1.0]])
    made, foot = structures.masonry(path, 5.0, "dark+pickets", Terrace(), (0, 0))
    face = made["face_dark"][0][0].reshape(-1, 5, 3)
    assert np.allclose(face[:, 2, 1], 3.1, atol=0.15)
    assert np.allclose(foot[:, 2], -1.0, atol=0.02)
    for level in np.linspace(0.3, 2.7, 9):
        share = (level - face[:, 1, 1]) / (face[:, 2, 1] - face[:, 1, 1])
        north = -(face[:, 1, 2] + (face[:, 2, 2] - face[:, 1, 2]) * share)
        assert (Terrace().sample(north, north) <= level + 0.12).all()
    rail = np.concatenate([part[0] for part in made["sash_dark"]])
    assert 0.9 < rail[:, 1].max() - 3.1 < 1.3


def test_ivy_on_a_masonry_wall_hangs_from_its_top_and_stays_on_the_face():
    made, _ = structures.masonry(np.array([[0.0, 1.0], [40.0, 1.0]]), 5.0, "stone+ivy", Terrace(), (0, 0))
    leaf = np.concatenate([part[0] for name in ("spray_dark", "spray_fresh") for part in made[name]])
    assert leaf[:, 1].max() < 4.0 and leaf[:, 1].min() > -0.3
    assert (leaf[:, 1] > 2.0).mean() > 0.3
    assert -leaf[:, 2].min() > 0.3


def test_the_ground_is_cut_so_that_no_soil_comes_out_of_a_masonry_wall():
    y, x = np.mgrid[0:80, 0:120]
    north = 14.0 - (y + 0.5) * 0.25
    bulge = 0.6 * np.exp(-((x * 0.25 - 14.0) ** 2) - (north - 2.0) ** 2)
    raster = Raster(np.clip(north - 1.0, 0.0, 3.0) + bulge, 0.0, 14.0, 0.25)
    thing = structures.Thing("masonry", np.array([[3.0, 1.0], [27.0, 1.0]]), base=5.0, style="dark")
    other = structures.Thing("post", np.array([[5.0, 8.0]]))
    cut, things = structures.terraced(raster, [thing, other], (0.0, 0.0))
    slab = things[0].extra["slab"]
    assert things[1] is other and "slab" not in thing.extra
    assert np.allclose(raster.array, np.clip(north - 1.0, 0.0, 3.0) + bulge)
    for share in np.linspace(0.0, 1.0, 9):
        spot = slab.foot + (slab.crest - slab.foot) * share
        assert (cut.sample(spot[:, 0], -spot[:, 2]) <= spot[:, 1] + 0.05).all()
    behind = slab.crest + slab.back * 0.6
    assert (np.abs(cut.sample(behind[:, 0], -behind[:, 2]) - slab.crest[:, 1]) < 0.5).all()


def test_a_wall_with_given_heights_is_steep_and_the_bank_starts_behind_it():
    y = np.mgrid[0:80, 0:120][0]
    north = 14.0 - (y + 0.5) * 0.25
    raster = Raster(np.clip(north - 1.0, 0.0, 3.0), 0.0, 14.0, 0.25)
    thing = structures.Thing("masonry", np.array([[3.0, 1.0, 1.8], [27.0, 1.0, 1.0]]), base=2.0, style="cobble")
    cut, things = structures.terraced(raster, [thing], (0.0, 0.0))
    slab = things[0].extra["slab"]
    high = slab.crest[:, 1] - slab.foot[:, 1]
    assert np.allclose(high[[0, -1]], [1.8, 1.0], atol=0.02)
    assert (np.linalg.norm((slab.crest - slab.foot)[:, [0, 2]], axis=1) < 0.3 * high).all()
    pole = slab.crest[3:-3] + slab.back[3:-3] * 0.7
    assert (np.abs(cut.sample(pole[:, 0], -pole[:, 2]) - slab.crest[3:-3, 1]) < 0.25).all()
    made, _ = structures.masonry(thing.points, 2.0, "cobble", cut, (0, 0), slab)
    points, _, normals, _ = made["face_cobble"][0]
    assert normals[:, 2].mean() > 0.6
    assert np.ptp(points[:, 2][np.abs(points[:, 1] - 0.5) < 0.05]) > 0.03


def test_no_pole_stands_in_a_retaining_wall():
    folder = Path(__file__).resolve().parents[1]
    if not (folder / "cache" / "grd50").exists():
        pytest.skip("cache")
    dem = land.wide(folder / "cache", area=circuit.AREA)
    things = structures.load(folder / "data" / "circuit" / "structures.csv")
    poles = np.array([thing.points[0, :2] for thing in things if thing.kind in ("pole", "lamp", "signal")])
    for wall in (thing for thing in things if thing.kind == "masonry"):
        slab = structures.slabbed(wall.points, wall.base, dem, grid.ORIGIN)
        assert not inside_polygon(poles + grid.ORIGIN, structures.strip(slab, 0.1, 0.1, grid.ORIGIN)).any()


def test_a_pump_out_of_use_stands_on_the_ground_and_stops_cars():
    made, hits = one("oldpump", [[0, 0]], base=0.85, style="farm", facing=180.0)
    points = np.concatenate([part[0] for parts in made.values() for part in parts])
    assert abs(points[:, 1].min()) < 0.03 and points[:, 1].max() > 2.0
    assert hits


def test_no_pole_stands_in_a_fence_or_a_garden_wall():
    for area in ("circuit", "akigawa"):
        things = structures.load(DATA / area / "structures.csv")
        poles = np.array([thing.points[0, :2] for thing in things if thing.kind in ("pole", "lamp", "signal")])
        for thing in things:
            if thing.kind in ("garden", "pickets", "net", "pipes"):
                a, b = thing.points[:-1, None, :2], thing.points[1:, None, :2]
                share = np.clip(((poles - a) * (b - a)).sum(-1) / np.maximum(((b - a) ** 2).sum(-1), 1e-9), 0, 1)
                gap = np.hypot(*np.moveaxis(a + (b - a) * share[..., None] - poles, -1, 0)).min()
                assert gap > (0.3 if thing.kind == "garden" else 0.22), (area, thing.kind, thing.points[0], gap)


def test_the_ground_never_climbs_through_a_masonry_wall_after_later_work():
    y = np.mgrid[0:160, 0:160][0]
    raster = Raster(np.where((y + 0.5) * 0.25 < 20, 12.0, 10.0).astype(float), 0.0, 40.0, 0.25)
    wall = structures.Thing("masonry", np.array([[8.0, 20.0, 1.9], [20.0, 20.0, 1.9], [32.0, 20.0, 1.9]]), 1.5, 0.0, "dark", None, {})
    _, (thing,) = structures.terraced(raster, [wall], (0.0, 0.0))
    slab = thing.extra["slab"]
    spoilt = Raster(np.full((160, 160), 12.0), 0.0, 40.0, 0.25)
    made = structures.backed(spoilt, [thing], (0.0, 0.0))
    for out, most in ((0.3, 0.16), (-0.1, 0.16), (-0.35, 0.0), (-0.6, 0.0)):
        spot = slab.foot[3:-3] - slab.back[3:-3] * out
        assert np.all(made.sample(spot[:, 0], -spot[:, 2]) <= slab.foot[3:-3, 1] + most), out
    behind = slab.crest[3:-3] + slab.back[3:-3] * 1.2
    assert np.allclose(made.sample(behind[:, 0], -behind[:, 2]), 12.0)


def ends(thing):
    wide = structures.NOTICES[thing.style][0]
    right = np.array([-np.cos(np.radians(thing.facing)), np.sin(np.radians(thing.facing))]) * wide / 2
    return thing.points[0, :2] - right, thing.points[0, :2] + right


@pytest.mark.parametrize("area", ("circuit", "akigawa"))
def test_no_notice_goes_into_a_building(area):
    things = structures.load(DATA / area / "structures.csv")
    homes = [thing for thing in things if thing.kind in ("house", "hip", "block")]
    for thing in things:
        if thing.kind == "notice":
            for home in homes:
                assert not inside_polygon(np.array(ends(thing)), home.points[:, :2]).any(), (thing.style, thing.points[0], home.points[0])


@pytest.mark.parametrize("style", structures.HUNG)
def test_a_hung_notice_has_one_pole_at_one_edge_and_two_faces(style):
    face = structures.heading(0)
    made = structures.notice(np.zeros(3), 2.5, face, style)
    right = np.cross(structures.UP, face)
    low = [part[0] for part in made["trim_white"] if part[0][:, 1].min() < 0.1]
    assert len(low) == 1 and (low[0] @ right).max() < -structures.NOTICES[style][0] / 2
    assert len(made[f"sign_{style}"]) == 2


@pytest.mark.parametrize("style", structures.FLAGS)
def test_a_flag_is_wavy_cloth_on_one_thin_pole(style):
    face = structures.heading(0)
    made = structures.notice(np.zeros(3), 0.7, face, style)
    front, back = made[f"sign_{style}"]
    assert np.ptp(front[0] @ face) > 0.05 and (front[2] @ face > 0).all() and (back[2] @ face < 0).all()
    assert sum(part[0][:, 1].min() < 0.1 for part in made["trim_white"]) == 1


@pytest.mark.parametrize("style", structures.TURNED)
def test_an_arrow_on_the_back_has_its_own_picture(style):
    made = structures.notice(np.zeros(3), 1.0, structures.heading(0), style)
    assert len(made[f"sign_{style}"]) == len(made[f"sign_{style}_back"]) == 1
