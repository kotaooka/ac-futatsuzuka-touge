import itertools
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import footpath, houses, shop, structures
from futatsuzuka.mesh import to_track

DATA = Path(__file__).resolve().parents[1] / "data" / "akigawa"


def made():
    thing = next(t for t in structures.load(DATA / "structures.csv") if t.kind == "store")
    corners = to_track(np.c_[thing.points[:, :2], np.zeros(4)], (0, 0))
    return thing, corners, *shop.store(corners, thing.base, thing.high)


def test_the_front_of_the_shop_looks_toward_the_car_park():
    _thing, corners, parts, _ = made()
    toward = np.array([-1440.0, 0.0, 1415.0]) - corners.mean(0) * [1, 0, 1]
    for name in ("shop_band", "sign_shop_plate", "sign_shop_quiet"):
        assert (parts[name][0][2] @ toward > 0).all(), name


def test_the_words_on_the_shop_are_not_mirrored():
    _thing, _corners, parts, _ = made()
    p, uv, n, _ = parts["sign_shop_plate"][0]
    right = np.cross(np.array([0.0, 1.0, 0.0]), n[0])
    assert (p[uv[:, 0] == 1] @ right).min() > (p[uv[:, 0] == 0] @ right).max()


def test_a_car_cannot_drive_into_the_shop():
    thing, _corners, _, hits = made()
    walls = np.concatenate([part[0] for part in hits[:1]])
    assert walls[:, 1].min() < thing.base - 1 and walls[:, 1].max() > thing.base + 3
    assert np.hypot(*np.ptp(walls[:, [0, 2]], axis=0)) > 20


def test_the_bays_are_beside_the_shop_and_not_under_it():
    from futatsuzuka import verge
    from futatsuzuka.mesh import inside_polygon

    thing, *_ = made()
    lines = [p[:, :2] for kind, p, wide, _ in verge.load_marks(DATA / "marks.csv") if kind == "line" and wide == 0.12]
    assert len(lines) > 100
    assert not inside_polygon(np.concatenate(lines), thing.points[:, :2]).any()


def flat(x, _y):
    return np.full(np.shape(x), 100.0)


def walk_of(high=0.11):
    from types import SimpleNamespace

    from futatsuzuka import footpath

    front = np.c_[np.linspace(0, 20, 41), np.zeros(41), np.full(41, high)]
    front[(front[:, 0] > 8) & (front[:, 0] < 12), 2] = 0.02
    ring = np.vstack([front, [(20.0, 2.5, 0.0), (0.0, 2.5, 0.0)]])
    return footpath.parts(ring, SimpleNamespace(sample=flat), origin=(0, 0))


def test_the_kerb_stands_low_with_a_rounded_edge_and_a_gutter_on_the_road():
    from futatsuzuka import land

    made = walk_of()
    gutter, stone = made["kerb"][:2]
    assert gutter[0][:, 1].min() > 100 and gutter[0][:, 1].max() < 100.02
    assert np.ptp(gutter[0][:, 2]) == pytest.approx(0.35, abs=0.03) and gutter[0][:, 2].max() > 0.3
    assert stone[0][:, 1].max() == pytest.approx(100 + land.LIFT + 0.11, abs=0.005)
    slopes = np.unique(np.round(stone[2][np.abs(stone[0][:, 0] - 3) < 0.05][:, 1], 1))
    assert len(slopes) >= 4
    for p, _, _, t in made["kerb"][:1] + made["kerb"][2:3] + made["brickwalk"]:
        assert (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1] >= -1e-9).all()


def test_the_walk_comes_down_to_the_road_at_a_crossing():
    from futatsuzuka import land

    p = walk_of()["brickwalk"][0][0]
    near, far = (p[(np.abs(p[:, 0] - x) < 1.2) & (p[:, 2] > -0.4)][:, 1].max() - 100 - land.LIFT for x in (10, 3))
    assert near < 0.05 and far > 0.1
    assert p[p[:, 2] < -2.2][:, 1].min() > 100.13


def test_the_kerbs_are_down_where_people_cross():
    from futatsuzuka import land, verge

    bars = [p[:, :2] for kind, p, wide, _ in verge.load_marks(DATA / "marks.csv") if kind == "line" and wide == 0.45]
    middles = np.array([(a + b) / 2 for a, b in bars])
    bars = [bar for bar, middle in zip(bars, middles) if (np.hypot(*(middles - middle).T) < 1.8).sum() > 1]
    fronts = np.concatenate([p[p[:, 2] > 0] for _, kind, p in land.load(DATA / "paved.csv") if kind == "brickwalk"])
    found = 0
    for a, b in bars:
        along = a + (b - a) * np.linspace(0, 1, 9)[:, None]
        gap = np.hypot(*(fronts[:, None, :2] - along[None]).transpose(2, 0, 1)).min(1)
        if gap.min() < 1.3:
            found += 1
            assert fronts[gap.argmin(), 2] < 0.04, a
    assert found >= 6
    assert (fronts[:, 2] > 0.1).mean() > 0.5


def test_the_walks_leave_the_ways_into_the_car_park_open():
    from futatsuzuka import land
    from futatsuzuka.mesh import inside_polygon

    walks = [p[:, :2] for _, kind, p in land.load(DATA / "paved.csv") if kind == "brickwalk"]
    assert len(walks) == 6
    for a, b in (((-1460, -1387), (-1460, -1398)), ((-1430.8, -1412.5), (-1437, -1415)), ((-1424, -1424), (-1431, -1427))):
        way = np.linspace(a, b, 60)
        assert not any(inside_polygon(way, walk).any() for walk in walks), (a, b)


@pytest.mark.skipif(not (DATA.parents[1] / "cache" / "fonts" / "ZenMaruGothic-Bold.ttf").exists(), reason="書体が無い")
def test_every_board_around_the_shop_has_a_picture():
    from futatsuzuka import signboards

    named = {thing.style for thing in structures.load(DATA / "structures.csv") if thing.kind == "notice"}
    drawn = signboards.boards(DATA.parents[1] / "cache" / "fonts" / "ZenMaruGothic-Bold.ttf")
    assert {"ad_clinic", "ad_hill", "flag_safe"} <= named <= set(structures.NOTICES)
    assert named <= set(drawn)
    assert all(side & (side - 1) == 0 for name in named for side in drawn[name].size)


def test_the_hatching_stays_between_the_lines_of_its_bay():
    from futatsuzuka import verge

    lines = [(p[:, :2], wide) for kind, p, wide, _ in verge.load_marks(DATA / "marks.csv") if kind == "line"]
    hatch = [p for p, wide in lines if wide == 0.15 and -1448 < p[0, 0] < -1441 and -1429 < p[0, 1] < -1422]
    others = [p for p, wide in lines if wide == 0.12]
    assert len(hatch) == 5

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for a, b in hatch:
        assert not any(cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0 for c, d in others)


def test_no_board_or_signal_stands_in_the_road():
    from futatsuzuka import land
    from futatsuzuka.mesh import inside_polygon

    walks = [p[:, :2] for _, kind, p in land.load(DATA / "paved.csv") if kind == "brickwalk"]
    around = [thing for thing in structures.load(DATA / "structures.csv") if thing.kind == "notice" and thing.points[0, 0] < -1400]
    wide = {thing.style: structures.NOTICES[thing.style][0] / 2 for thing in around}
    for thing in around:
        a = np.radians(thing.facing)
        ends = thing.points[0, :2] + np.array([[-1], [1]]) * wide[thing.style] * [np.cos(a), -np.sin(a)]
        if thing.style.startswith("ad_"):
            assert not any(inside_polygon(ends, walk).any() for walk in walks), thing.style


def around():
    return [thing for thing in structures.load(DATA / "structures.csv") if -1485 < thing.points[0, 0] < -1400 and thing.points[0, 1] < -1364]


def test_every_picture_at_the_crossing_reads_from_left_to_right():
    from types import SimpleNamespace

    kinds = ("notice", "guide", "guard", "signal", "stand", "discs", "tower")
    made, _ = structures.gathered([thing for thing in around() if thing.kind in kinds], SimpleNamespace(sample=flat), (0, 0))
    seen = 0
    for name, parts in made.items():
        for p, uv, n, _ in parts:
            if not name.startswith("sign_") or name == "sign_hazard" or np.ptp(uv[:, 0]) < 0.5:
                continue
            right = np.cross(np.array([0.0, 1.0, 0.0]), n[0])
            assert (p[uv[:, 0].argmax()] - p[uv[:, 0].argmin()]) @ right > 0, name
            assert p[uv[:, 1].argmin(), 1] > p[uv[:, 1].argmax(), 1], name
            seen += 1
    assert seen > 25


def test_the_name_of_the_crossing_is_beside_the_signals_of_every_approach():
    named = [thing for thing in around() if thing.kind == "signal" and ("name" in thing.style or "above" in thing.style)]
    assert sorted(thing.facing for thing in named) == [84, 153, 256]


def test_a_second_signal_on_a_pole_does_not_draw_the_pole_twice():
    foot, tip, face = np.zeros(3), np.array([0.0, 0.0, -3.0]), structures.heading(90)
    alone, hung = structures.signal(foot, tip, 5.2, face, "go_plain"), structures.signal(foot, tip, 5.2, face, "go_plain+hung")
    low = [min(part[0][:, 1].min() for parts in made.values() for part in parts) for made in (alone, hung)]
    assert low[0] < 0 and low[1] > 4


def test_nothing_stands_in_the_middle_of_a_lane_near_the_shop():
    from futatsuzuka import verge

    south = next(p[:, :2] for kind, p, _, _ in verge.load_marks(DATA / "marks.csv") if kind == "curve")
    line = np.concatenate([np.linspace(a, b, 60) for a, b in itertools.pairwise(south)])
    for thing in around():
        if thing.kind in ("block", "hip", "wire", "closure", "store"):
            continue
        foot = thing.points[:1, :2] if thing.kind == "signal" else thing.points[:, :2]
        assert np.hypot(*(foot[:, None] - line[None]).transpose(2, 0, 1)).min() > 2.4, (thing.kind, thing.points[0])


def test_the_plate_of_a_guard_is_between_its_posts():
    from futatsuzuka import crossing

    for style in ("beam", "planks", "board"):
        posts, plates = np.split(np.array([[part[0][:, 1].min(), part[0][:, 1].max()] for part in sorted(crossing.guard(np.zeros(3), np.array([0.0, 0.0, 1.0]), style)["beam_white"], key=lambda part: np.ptp(part[0][:, 0]) > 1)]), [-2 if style == "planks" else -1])
        assert (plates[:, 1] <= posts[:, 1].max()).all() and (plates[:, 0] > 0.2).all(), style


def test_the_front_of_the_store_sign_is_round():
    rise, push, share, normal = shop.rounded()
    middle = len(rise) // 2
    assert (np.diff(rise) < 0).all() and push.argmax() == middle and push[0] < push[middle] * 0.7
    assert normal[0, 1] > 0.5 and normal[-1, 1] < -0.5 and (np.diff(share) > 0).all()


def test_a_change_of_the_store_pictures_is_not_hidden_by_kept_pictures():
    from futatsuzuka import build, signboards

    assert {shop, signboards} <= set(build.PAINTERS)


def test_trees_are_kept_away_from_the_sides_of_the_advertising_boards():
    board = [thing for thing in structures.load(DATA / "structures.csv") if thing.style == "ad_paint"]
    clear = structures.views(board, None, (), np.zeros(2))[0]
    across = structures.heading(board[0].facing)
    side = np.abs((clear[:2] - board[0].points[0, :2]) @ np.array([-across[2], -across[0]]))
    assert (side > structures.NOTICES["ad_paint"][0] / 2 + 1.9).all()


def test_the_plates_of_a_signal_are_in_front_of_its_arm_and_beside_the_lamps():
    foot, tip, face = np.zeros(3), np.array([-0.6, 0.0, -3.0]), structures.heading(84)
    made = structures.signal(foot, tip, 5.2, face, "go_plain+name+timed")
    arm = max(made["bracket"], key=lambda part: np.ptp(part[0][:, 2]))[0]
    way = structures.hardware.unit((arm.max(0) - arm.min(0)) * [1, 0, 1])
    look = np.cross(way, [0, 1, 0])
    look = look if look @ face > 0 else -look
    lamps = min(part[0][:, 2].max() for part in made["signal_white"])
    for name in ("sign_kayakubo_tall", "sign_timed"):
        for part in made[name]:
            assert (part[0] @ look).min() > np.median(arm @ look) + 0.03, name
            assert part[0][:, 2].min() > lamps, name


def test_every_lens_of_a_signal_has_a_white_case_and_a_hood_that_is_dark_inside():
    made = structures.signal(np.zeros(3), np.array([0.0, 0.0, -3.0]), 5.2, structures.heading(90), "go_arrow_plain")
    face = structures.heading(90)
    lenses = [part for name, parts in made.items() if name.startswith("signal_") and name.split("_")[1] in ("green", "yellow", "red", "arrow") for part in parts]
    assert len(lenses) == 5
    front = max((part[0] @ face).max() for part in lenses)
    assert max((part[0] @ face).max() for part in made["signal_white"]) > front + 0.15
    assert max((part[0] @ face).max() for part in made["signal_black"]) > front + 0.15


def test_a_walk_changes_from_bricks_to_plain_paving_without_a_gap_or_a_step():
    from types import SimpleNamespace

    from futatsuzuka import footpath

    front = np.c_[np.linspace(0, 20, 41), np.zeros(41), np.full(41, 0.11)]
    ring = np.vstack([front, [(20.0, 2.5, 0.0), (0.0, 2.5, 0.0)]])
    made = footpath.parts(ring, SimpleNamespace(sample=flat), origin=(0, 0), plain=np.array([[8.0, 5.0], [8.0, -5.0]]))
    brick, plain = (made[name][0][0] for name in ("brickwalk", "plainwalk"))
    first, second = sorted((brick, plain), key=lambda p: p[:, 0].mean())
    assert first[:, 0].max() == pytest.approx(8, abs=1e-6) and second[:, 0].min() == pytest.approx(8, abs=1e-6)
    ends = [np.unique(np.round(p[np.abs(p[:, 0] - 8) < 1e-6], 4), axis=0) for p in (first, second)]
    assert np.allclose(ends[0], ends[1])


def test_the_bricks_are_at_the_corner_and_the_plain_paving_beside_the_fence():
    from types import SimpleNamespace

    from futatsuzuka import footpath, land

    rows = land.load(DATA / "paved.csv")
    ring, cut = (next(p for name, kind, p in rows if name == "shop_corner" and kind == want) for want in ("brickwalk", "plain"))
    made = footpath.parts(ring, SimpleNamespace(sample=flat), origin=(0, 0), plain=cut[:, :2])
    assert -made["brickwalk"][0][0][:, 2].mean() > -1396 and -made["plainwalk"][0][0][:, 2].mean() < -1400


def test_the_things_beside_the_shop_stand_on_the_car_park_and_do_not_overlap_the_bays():
    from futatsuzuka import verge

    lines = np.concatenate([np.linspace(p[0, :2], p[-1, :2], 12) for kind, p, wide, _ in verge.load_marks(DATA / "marks.csv") if kind == "line" and wide == 0.12])
    for thing in around():
        if thing.kind in ("charger", "feeder", "meters", "floodlight", "stand", "cypress"):
            assert np.hypot(*(lines - thing.points[0, :2]).T).min() > 0.5, thing.kind


@pytest.mark.parametrize("extra", ["", "+hip", "+lean", "+cross", "+deck+awning"])
def test_a_house_has_a_roof_wider_than_its_walls_and_windows_on_the_walls(extra):
    from futatsuzuka import houses

    ring = np.array([[0.0, 0.0, 106.0], [9.0, 0.0, 106.0], [9.0, 6.0, 106.0], [0.0, 6.0, 106.0]])
    made, skin = houses.house(structures.Thing("house", ring, 100.0, 108.0, "light/slate" + extra, 180.0))
    roof = np.concatenate([part[0] for part in made["roof_slate"]])
    wall = np.concatenate([part[0] for part in made["wall_light"] + [part for name in ("wall_navy", "wall_umber", "wall_brickface", "wall_zinc") for part in made.get(name, []) if len(part[0]) == 4]])
    assert (roof.min(0)[[0, 2]] < wall.min(0)[[0, 2]] - 0.3).all() and (roof.max(0)[[0, 2]] > wall.max(0)[[0, 2]] + 0.3).all()
    assert wall[:, 1].max() <= 108.01 and wall[:, 1].min() < 100.5
    panes = np.concatenate([part[0] for name in ("window_pane", "window_glow") for part in made.get(name, [])])
    assert len(panes) and (panes[:, [0, 2]] > [-0.05, -6.05]).all() and (panes[:, [0, 2]] < [9.05, 0.05]).all()
    for name in ("roof_slate",):
        assert all((part[2][:, 1] > 0.3).all() for part in made[name])
    for parts in made.values():
        for p, uv, n, t in parts:
            assert np.isfinite(p).all() and np.isfinite(uv).all()
            assert ((np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) * n[t].mean(1)).sum(1) > -1e-6).all()
    walls = [part for part in skin if np.ptp(part[0][:, 1]) > 3]
    assert len(walls) == 4
    assert all(part[0][:, 1].max() < 101.5 for part in skin if not any(part is one for one in walls))


def painted(points):
    from futatsuzuka import verge

    p = np.atleast_2d(np.asarray(points, float))
    on = np.zeros(len(p), bool)
    for kind, line, wide, colour in verge.load_marks(DATA / "marks.csv"):
        if kind != "line" or colour != "white" or len(line) != 2:
            continue
        a, b = line[:, :2]
        long = np.hypot(*(b - a))
        along, off = (p - a) @ (b - a) / long, np.abs((p - a) @ np.array([a[1] - b[1], b[0] - a[0]])) / long
        on |= (along > 0) & (along < long) & (off < wide / 2)
    return on


def test_the_zebra_south_of_the_junction_lies_where_the_aerial_photo_shows_it():
    white = [(-1442.7, -1392), (-1441.8, -1392), (-1440.8, -1392), (-1439.7, -1392), (-1438.7, -1392), (-1437.7, -1392), (-1436.6, -1392), (-1435.6, -1392), (-1438.0, -1395.2), (-1436.0, -1395.2)]
    grey = [(-1441.3, -1392), (-1440.2, -1392), (-1439.2, -1392), (-1438.2, -1392), (-1437.1, -1392), (-1440.0, -1389.2), (-1443.0, -1390.2), (-1437.0, -1397.0)]
    assert painted(white).all()
    assert not painted(grey).any()


def test_the_zebras_on_the_main_road_reach_both_kerbs():
    west = [(-1453.0, -1379.4), (-1452.5, -1383.8), (-1451.8, -1387.4)]
    east = [(-1431.5, -1376.0), (-1431.0, -1379.7), (-1430.3, -1384.0)]
    found = [painted(np.array(p) + np.c_[np.zeros(19), np.linspace(-0.45, 0.45, 19)]).mean() for p in west + east]
    assert min(found) > 0.35
    assert max(found) < 0.65


def lookout(name):
    from types import SimpleNamespace

    made, _ = structures.gathered([thing for thing in around() if thing.kind == name], SimpleNamespace(sample=flat), (0, 0))
    return made


def test_the_road_name_plates_are_thick_boxes_with_dark_edges():
    made = lookout("guide")
    front, back = ([p for p, _, n, _ in made["sign_guide_akigawa"] if n[0, 2] * k < 0] for k in (1, -1))
    assert len(front) == len(back) == 2
    for near in front:
        far = min(back, key=lambda p: np.linalg.norm(p.mean(0) - near.mean(0)))
        assert 0.12 < np.linalg.norm(far.mean(0) - near.mean(0)) < 0.2
    assert len(made["sash_dark"]) == 3
    post = max(p[:, 1].max() for p, *_ in made["beam_white"])
    assert post < front[0][:, 1].max()


def test_the_pole_sign_has_a_rounded_head_and_the_small_one_hangs_beside_the_pole():
    made = lookout("tower")
    foot = np.array([-1447.3, 1398.6])
    for name, face, apart in (("tall", 331, (0.0, 0.25)), ("small", 66, (0.45, 0.9))):
        looks = [n[0] for _, _, n, _ in made[f"sign_shop_{name}"]]
        way = np.array([np.sin(np.radians(face)), 0, -np.cos(np.radians(face))])
        assert max(n @ way for n in looks) > 0.999
        centre = np.mean([p.mean(0) for p, *_ in made[f"sign_shop_{name}"]], 0)
        assert apart[0] <= np.hypot(*(centre[[0, 2]] - foot)) < apart[1]
    shell = np.concatenate([p for p, *_ in made["case_white"]])
    side = np.cross([0, 1, 0], way := np.array([np.sin(np.radians(331)), 0, -np.cos(np.radians(331))]))
    top = shell[shell[:, 1] > shell[:, 1].max() - 0.01]
    whole = shell[shell[:, 1] > 100 + 4.3]
    assert np.ptp(top @ side) < np.ptp(whole @ side) - 0.15
    assert np.ptp(top @ way) < np.ptp(whole @ way)


def test_the_signals_look_the_way_they_were_measured():
    heads = {(round(float(thing.points[0, 0]), 1), round(thing.facing)): thing for thing in around() if thing.kind == "signal"}
    expected = {(-1454.4, 262), (-1454.4, 84), (-1428.6, 256), (-1426.4, 81), (-1441.5, 147), (-1441.5, 1), (-1449.9, 153)}
    assert set(heads) == expected
    for thing in heads.values():
        arm = np.hypot(*(thing.points[1] - thing.points[0])[:2])
        assert 1.2 < arm < 3.1 and "+lit" in thing.style


def test_the_planting_is_made_of_single_bushes_on_soil():
    from types import SimpleNamespace

    from futatsuzuka import yard

    made, _ = yard.bushes(np.array([[0.0, 0.0], [12.0, 0.0]]), 0.9, 0.75, SimpleNamespace(sample=flat), (0, 0))
    tops = [part[0][:, 1].max() - 100 for part in made["bush_core"]]
    assert 12 < len(tops) < 30 and np.ptp(tops) > 0.15 and max(tops) < 1.05
    assert made["planting"][0][0][:, 1].min() > 100
    assert sum(len(part[0]) for part in made["spray_fresh"]) > 1500


def test_the_shop_throws_light_onto_the_car_park():
    lamps = structures.lamps([thing for thing in around() if thing.kind == "store"], None, (0, 0))
    toward = np.array([-1440.0, 0.0, 1415.0])
    assert len(lamps) >= 3
    for spot, way, *_ in lamps:
        assert way @ ((toward - spot) * [1, 0, 1]) > 0 and way[1] < -0.3


def test_added_trees_stand_only_where_there_is_ground():
    from types import SimpleNamespace

    from futatsuzuka import forest

    more = np.array([[1.0, 0, 9], [11.0, 0, 9], [21.0, 0, 9], [31.0, 0, 9]]), np.array(["leafy"] * 4), np.zeros(4, bool)
    ground = SimpleNamespace(sample=lambda x, _y: np.where(x < 10, 100.0, np.nan))
    far = SimpleNamespace(sample=lambda x, _y: np.where(x < 20, 97.0, np.where(x < 30, 117.0, np.nan)))
    spots, kind, near, _ = forest.reached(more, ground, far, flat, (0, 0))
    assert spots[:, 0].tolist() == [1.0, 11.0] and len(kind) == len(near) == 2


def test_every_signal_head_hangs_on_an_arm_from_its_pole():
    signals = [thing for thing in around() if thing.kind == "signal"]
    for thing in signals:
        shared = [other for other in signals if other is not thing and "hung" not in other.style and np.allclose(other.points[0], thing.points[0]) and np.hypot(*(other.points[1] - thing.points[1])[:2]) < 0.5]
        assert "hung" not in thing.style or "armed" in thing.style or shared, thing.facing


def test_the_ground_under_the_shop_is_below_its_floor():
    from futatsuzuka.grid import Raster

    dem = Raster(np.full((80, 80), 5.4), 0.0, 20.0, 0.25)
    ring = np.array([[4.0, 4], [14, 4], [14, 12], [4, 12]])
    flat_dem = shop.levelled(dem, ring, 5.3)
    east, north = np.array([9.0, 2.0, 9.0]), np.array([8.0, 8.0, 13.0])
    assert (flat_dem.sample(east, north) < 5.3).tolist() == [True, False, False]
    assert np.allclose(flat_dem.sample(east, north)[1:], 5.4) and np.allclose(dem.sample(east, north), 5.4)


def test_a_footpath_is_low_across_its_whole_end():
    front = np.c_[np.linspace(0, 10, 41), np.zeros(41), np.full(41, 0.11)]
    front[[0, -1], 2] = 0.02
    rise = footpath.risen(front)
    assert rise([[0.0, 1.8], [10.0, 1.8]]).max() < 0.03
    assert rise([[5.0, 1.8]])[0] == footpath.HIGH


def test_branches_do_not_hang_over_the_edge_of_the_road():
    from scipy.spatial import cKDTree

    from futatsuzuka import forest

    trunk = np.tile([1.0, 1.0, 0.0], (forest.TRUNK, 1))
    twigs = np.concatenate([np.tile([1.0, 1.0, 0.0], (forest.TWIG, 1)), np.tile([1.0, 6.0, 0.0], (forest.TWIG, 1)), np.tile([9.0, 1.0, 0.0], (forest.TWIG, 1))])
    p = np.concatenate([trunk, twigs])
    part = (p, p[:, :2], p, np.arange(len(p)).reshape(-1, 3))
    left = forest.lifted({"bark_leafy": part}, cKDTree([[0.0, 0.0]]), 0.0, (0, 0))["bark_leafy"][0]
    assert len(left) == forest.TRUNK + 2 * forest.TWIG


def test_a_walk_signal_on_the_pole_of_a_signal_has_no_pole_of_its_own():
    signals = np.array([thing.points[0][:2] for thing in around() if thing.kind == "signal"])
    for thing in around():
        if thing.kind == "walk":
            close = np.hypot(*(signals - thing.points[0][:2]).T).min()
            assert (close < 0.01) if "shared" in thing.style else (close > 1.0), thing.points


def test_a_cover_follows_the_slope_of_the_walk():
    from types import SimpleNamespace

    from futatsuzuka import yard

    slope = SimpleNamespace(sample=lambda x, _y: 0.1 * np.asarray(x))
    made = yard.laid(yard.cover(np.array([2.0, 0.2, 0.0]), np.array([0.0, 0.0, 1.0]), "framed"), 0.2, slope, (0, 0))
    for p, *_ in made["manhole"]:
        assert np.ptp(p[:, 1] - 0.1 * p[:, 0]) < 1e-9


def test_the_box_beside_the_shop_holds_a_picture_of_a_bicycle():
    from scipy.ndimage import label

    from futatsuzuka import verge

    marks = verge.load_marks(DATA / "marks.csv")
    tail, tip = next(p[:, :2] for kind, p, *_ in marks if kind == "picture_bicycle")
    assert not [kind for kind, *_ in marks if "駐輪" in kind]
    thing, _, _, _ = made()
    shop_middle = thing.points[:, :2].mean(0)
    assert np.hypot(*(tip - shop_middle)) < np.hypot(*(tail - shop_middle))
    ink = verge.letters("bicycle", "picture")
    holes = label(~ink)[0]
    inside = [(holes == k).sum() for k in range(1, holes.max() + 1) if not (holes[0] == k).any()]
    assert len(inside) >= 4 and ink.any(0).all() and 0.15 < ink.mean() < 0.4


def lit(parts, name):
    return np.concatenate([part[0] for part in parts[name]])


def spread(parts, name, f):
    spots = lit(parts, name) - f.foot
    return spots @ f.way, spots @ f.out


def test_the_machines_stand_inside_on_the_left_of_a_person_who_comes_in():
    _, corners, parts, _ = made()
    f = shop.Front(corners, 0.0)
    left = np.cross(np.array([0.0, 1.0, 0.0]), -f.out)
    assert left @ f.way > 0.99
    boxes = []
    for name, face in (("sign_shop_bins", -f.out), ("sign_shop_atm", -f.way), ("sign_shop_copier", -f.out)):
        x, d = spread(parts, name, f)
        assert x.min() > shop.DOOR[1] and x.max() < f.long and d.max() < 0 and d.min() > -shop.CORNER, name
        assert all((part[2] @ face > 0).all() for part in parts[name]), name
        boxes.append((x.min(), x.max(), d.min(), d.max()))
    for a, b in itertools.combinations(boxes, 2):
        assert a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2]


def test_the_shop_is_laid_out_like_the_photographs_of_its_inside():
    _, corners, parts, _ = made()
    f = shop.Front(corners, 0.0)
    where = {name: spread(parts, name, f) for name in ("shop_mags", "shop_shelf", "shop_room", "shop_drink", "shop_tobacco", "shop_wood", "shop_cafe")}
    assert where["shop_mags"][1].min() > -0.8 and where["shop_mags"][0].max() < shop.DOOR[0]
    assert where["shop_drink"][0].max() < shop.BRICKS + 0.6
    assert where["shop_room"][1].max() < -shop.BACK + 1.0
    assert where["shop_tobacco"][0].min() > f.long - 0.5 and where["shop_wood"][0].min() > f.long - 2.3
    assert where["shop_cafe"][1].mean() > where["shop_wood"][1].mean() + 1.0
    aisle = where["shop_mags"][1].min() - where["shop_shelf"][1].max()
    assert aisle > 0.9 and where["shop_wood"][0].min() - where["shop_shelf"][0].max() > 1.5
    assert all((d > -shop.BACK - 0.01).all() and (x > shop.BRICKS - 0.01).all() for x, d in where.values())


def test_the_glass_on_the_left_of_the_door_is_covered_by_blinds():
    _, corners, parts, _ = made()
    f = shop.Front(corners, 0.0)
    front = [part for part in parts["shop_blind"] if abs(part[2][0] @ f.out) > 0.9]
    side = [part for part in parts["shop_blind"] if abs(part[2][0] @ f.way) > 0.9]
    assert len(front) == 6 and len(side) == 4
    x = np.concatenate([(p - f.foot) @ f.way for p, *_ in front])
    assert shop.DOOR[1] < x.min() < shop.DOOR[1] + 0.1 and x.max() > f.long - 0.2
    high = lit(parts, "shop_blind")[:, 1] - made()[0].base
    assert high.min() < shop.KNEE + 0.1 and high.max() > shop.HEAD - 0.1


def test_the_head_of_the_ashtray_slopes_down_to_the_smoker():
    from futatsuzuka import fittings

    face = np.array([0.0, 0.0, 1.0])
    parts = fittings.ashtray(np.zeros(3), face)
    lid = parts["sign_shop_ashtop"][0]
    slope = np.polyfit(lid[0] @ face, lid[0][:, 1], 1)[0]
    assert -0.45 < slope < -0.25 and (lid[2][:, 1] > 0.8).all()
    a, b, c = (lid[0][lid[3][:, k]] for k in range(3))
    assert (np.cross(b - a, c - a)[:, 1] > 0).all()


def test_the_step_of_the_shop_has_rounded_kerbstones_with_joints():
    _, corners, parts, _ = made()
    thing = made()[0]
    f = shop.Front(corners, thing.base)
    stones = parts["kerb_stone"][:-1]
    assert len(stones) > 20
    high = np.concatenate([p for p, *_ in stones])[:, 1] - thing.base
    assert np.isclose(high.max(), shop.PAVED)
    slant = np.concatenate([n for _, _, n, _ in stones])
    assert ((slant[:, 1] > 0.5) & (slant[:, 1] < 0.9)).any()
    assert all(((p - f.foot) @ f.out).max() < shop.STEP + 1e-6 for p, *_ in stones)
    tiles = lit(parts, "shop_step")
    assert np.allclose(tiles[:, 1] - thing.base, shop.PAVED)


def test_nothing_in_front_of_the_shop_floats_or_overlaps():
    from futatsuzuka import fittings

    up = np.array([0.0, 1.0, 0.0])
    foot, face = np.zeros(3), np.array([0.0, 0.0, 1.0])
    for make in (fittings.bins, fittings.teller, fittings.copier, fittings.ashtray):
        low = min((part[0] @ up).min() for parts in make(foot, face).values() for part in parts)
        assert abs(low) < 1e-6, make.__name__
    pipes = np.concatenate([part[0] for part in fittings.guard(foot, np.array([1.0, 0.0, 0.0]))])
    assert np.isclose(np.ptp(pipes[:, 0]), 1.6 + 2 * 0.066, atol=0.01) and 0.76 < pipes[:, 1].max() < 0.81
    ways = [(x - 0.9, x + 0.9) for x in shop.RAILS]
    assert not [x for x in ways if x[0] < shop.DOOR[1] and x[1] > shop.DOOR[0]]


def test_a_shed_can_have_walls_without_any_window():
    ring = np.array([[0.0, 0, 13.0], [12, 0, 13.0], [12, 8, 13.0], [0, 8, 13.0]])
    made = [houses.house(structures.Thing("house", ring, 10.0, 14.5, f"light/white{more}", 0.0))[0] for more in ("", "+blind")]
    assert "window_pane" in made[0] and "window_pane" not in made[1] and "door_house" not in made[1]


def test_no_edging_crosses_the_end_where_another_sidewalk_goes_on():
    from types import SimpleNamespace

    from futatsuzuka import footpath

    ring = np.array([[0.0, 0.0, 0.11], [6.0, 0.0, 0.11], [6.0, 2.0, 0.0], [3.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
    ahead = np.array([[6.0, 0.0], [12.0, 0.0], [12.0, 2.0], [6.0, 2.0]])

    def across(others):
        made = footpath.parts(ring, SimpleNamespace(sample=flat), origin=(0, 0), others=others)
        spots = np.concatenate([p for p, *_ in made["kerb"]])
        return ((np.abs(spots[:, 0] - 6.0) < 0.1) & (-spots[:, 2] > 0.5) & (-spots[:, 2] < 1.5)).any()

    assert across([])
    assert not across([ahead])


def test_a_bent_tube_keeps_its_width_where_it_stands_upright():
    path = np.array([[0, -0.5, 0], [0, 2, 0], [0, 4, 0], [0.3, 4.6, 0], [2, 4.8, 0.0]])
    p = shop.swept(path, 0.05, 12)[0].reshape(-1, 3)
    for at in path:
        near = p[np.linalg.norm(p - at, axis=1) < 0.2]
        assert np.ptp(near, axis=0).max() > 0.09, at
    assert np.isfinite(shop.swept(np.array([[0, 0, 0], [0, 1.0, 0]]), 0.05, 8)[0]).all()
