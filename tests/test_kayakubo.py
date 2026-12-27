import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_verge import straight

from futatsuzuka import (
    akigawa,
    build,
    circuit,
    crossing,
    divide,
    forecourt,
    garden,
    junction,
    land,
    lumber,
    shop,
    structures,
    verge,
    yard,
)
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.mesh import inside_polygon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AKIGAWA = ROOT / "cache" / "akigawa.pkl"


class Flat:
    def sample(self, x, _y, order=1):
        return np.full(np.shape(x), 100.0)


def gap(spots, line):
    a, b = line[:-1], line[1:]
    way = b - a
    share = np.clip(((spots[:, None] - a) * way).sum(-1) / np.maximum((way**2).sum(-1), 1e-12), 0, 1)
    return np.hypot(*(spots[:, None] - a - share[..., None] * way).transpose(2, 0, 1)).min(1)


def spots_of(points, half, long=9):
    tail, tip = points[0, :2], points[-1, :2]
    way = (tip - tail) / np.hypot(*(tip - tail))
    along = tail + (tip - tail) * np.linspace(0, 1, long)[:, None]
    return np.concatenate([along + np.array([way[1], -way[0]]) * half * k for k in np.linspace(-1, 1, 2 * round(half / 0.05) + 1)])


def drawn_lines(colours=("white",)):
    out = []
    for folder in (DATA, DATA / "akigawa"):
        for kind, points, width, colour in verge.load_marks(folder / "marks.csv"):
            if colour in colours and kind in ("line", "curve"):
                out.append((verge.smooth(points[:, :2]) if kind == "curve" else points[:, :2], (width or 0.15) / 2))
    return out


def test_no_bicycle_mark_touches_another_line():
    lines = drawn_lines()
    if AKIGAWA.exists():
        with open(AKIGAWA, "rb") as file:
            saved = pickle.load(file)
        road, drawn = saved["road"], saved["lines"]
        lines.append((drawn["centre"][::4] - ORIGIN, 0.075))
        for start, end, name, _ in build.load_dividers(DATA / "akigawa" / "centreline.csv"):
            if name in ("left", "right"):
                s = road.s[cKDTree(road.centre).query(drawn[name])[1]]
                lines.append((drawn[name][(s >= start) & (s <= end)][::4] - ORIGIN, 0.075))
    rings = [np.asarray(knots, float)[:, :2] for _, kind, knots in land.load(DATA / "akigawa" / "paved.csv") if kind.startswith("kerbwalk") or kind == "brickwalk"]
    lines += [(np.r_[ring, ring[:1]], 0.3) for ring in rings]
    checked = 0
    for folder in (DATA, DATA / "akigawa"):
        for kind, points, width, _ in verge.load_marks(folder / "marks.csv"):
            if kind != "navi":
                continue
            spots = spots_of(points, width / 2)
            for line, half in lines:
                if np.hypot(*(line - spots.mean(0)).T).min() < 60:
                    assert gap(spots, line).min() > half + 0.04, (points[0], line[0])
            checked += 1
    assert checked > 270


def test_a_bicycle_mark_has_three_arrows_ahead_of_the_rider():
    ink = np.asarray(verge.cyclist()) > 128
    front = ink[: int(ink.shape[0] * 0.48), int(ink.shape[1] * 0.15)]
    assert np.count_nonzero(np.diff(front.astype(int)) == 1) == 3


def in_a_diamond(bars, k):
    sides = [bars[j : j + 4] for j in range(max(k - 3, 0), k + 1) if j + 4 <= len(bars)]
    return any(all(np.hypot(*(side[j][1] - side[(j + 1) % 4][0])) < 0.03 for j in range(4)) for side in sides)


def zebra():
    bars = [points[:, :2] for folder in (DATA, DATA / "akigawa") for kind, points, *_ in verge.load_marks(folder / "marks.csv") if kind == "bar"]
    return [bar for k, bar in enumerate(bars) if not in_a_diamond(bars, k)]


def test_both_ends_of_every_zebra_bar_lie_on_a_line():
    lines = [line for line, _ in drawn_lines(("white", "yellow"))]
    if AKIGAWA.exists():
        with open(AKIGAWA, "rb") as file:
            lines.append(pickle.load(file)["lines"]["centre"][::4] - ORIGIN)
    bars = zebra()
    assert len(bars) > 50
    for bar in bars:
        others = [ring for ring in bars if ring is not bar and np.hypot(*(ring.mean(0) - bar.mean(0))) < 9]
        borders = [line for line in lines if np.hypot(*(line - bar.mean(0)).T).min() < 40]
        on = np.min([gap(bar, line) for line in borders], axis=0) < 0.12
        for ring in others:
            on |= inside_polygon(bar, ring)
        assert np.count_nonzero(on) >= 4, bar.round(2)


def test_a_bar_is_painted_with_its_own_outline():
    ring = np.array([[0.0, 0.0], [2.0, 1.0], [2.0, 1.5], [0.0, 0.5]])
    made = verge.painted(straight(), [("bar", ring, 0.0, "white")], Flat(), (0, 0))["white"]
    p, _, _, t = made[0]
    a, b, c = (p[t[:, k]][:, [0, 2]] for k in range(3))
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() / 2
    assert area == pytest.approx(1.0) and p[:, 1].min() == pytest.approx(verge.PAINTED)


@pytest.mark.parametrize(("style", "wide"), [("board", 1.1), ("beam", 1.55)])
def test_a_guard_has_round_posts_with_a_rail_between(style, wide):
    made = crossing.guard(np.zeros(3), np.array([0.0, 0.0, 1.0]), style)
    p = np.concatenate([part[0] for part in made["beam_white"]])
    assert np.ptp(p[:, 0]) == pytest.approx(wide, abs=0.06)
    assert 0.8 < p[:, 1].max() < 0.95
    posts = [part[0] for part in made["beam_white"] if np.ptp(part[0][:, 0]) < 0.2 and part[0][:, 1].min() < 0]
    for post in posts:
        assert len(np.unique(np.degrees(np.arctan2(*(post[:, [0, 2]] - post[:, [0, 2]].mean(0)).T)).round())) > 10
    assert len(posts) == 2 and len(made["bolt"]) == 12


def test_the_black_fence_has_two_rails_and_a_mesh():
    foot = np.array([[0.0, 0, 0], [2.0, 0, 0], [4.0, 0, 0]])
    made = shop.pipes(foot, 0.8, "black")
    mesh = np.concatenate([part[0] for part in made["net_black"]])
    assert mesh[:, 0].min() < 0.1 and mesh[:, 0].max() > 3.9 and 0.6 < np.ptp(mesh[:, 1]) < 0.8
    assert len([part for part in made["sash_dark"] if np.ptp(part[0][:, 0]) > 3]) == 2


def test_the_entrance_keeps_a_low_kerb_and_the_gutter():
    made = forecourt.sill(np.array([[0.0, 0.0], [6.0, 0.0]]), 0.02, Flat(), (0, 0))
    p = np.concatenate([part[0] for part in made["kerb_walk"]])
    assert np.ptp(p[:, 0]) == pytest.approx(6.0, abs=0.01)
    assert 100.03 < p[:, 1].max() < 100.08 and np.ptp(p[:, 2]) > 0.45


def test_the_ivy_stays_on_the_fence():
    made, _ = yard.ivy(np.array([[0.0, 0.0], [12.0, 0.0]]), 0.5, 0.8, Flat(), (0, 0))
    leaves = np.concatenate([part[0] for part in made["spray_dark"]])
    assert np.abs(leaves[:, 2]).max() < 0.45 and leaves[:, 1].max() < 101.15
    assert "kerb_walk" not in made


def test_a_pile_of_logs_is_as_long_and_high_as_given_and_stands_on_the_ground():
    made = lumber.logs(np.zeros(3), np.array([0.0, 0.0, 1.0]), 6.0, 3.0, 1.8)
    p = np.concatenate([part[0] for part in made["bark_leafy"]])
    assert np.ptp(p[:, 0]) == pytest.approx(6.0, abs=0.9) and np.ptp(p[:, 2]) == pytest.approx(3.0, abs=0.6)
    assert p[:, 1].max() == pytest.approx(1.8, abs=0.35) and -0.15 < p[:, 1].min() < 0.05
    assert len(made["log_end"]) == 2 * len(made["bark_leafy"])


def test_a_crate_has_a_red_frame_around_wooden_sides():
    made = lumber.crate(np.zeros(3), np.array([0.0, 0.0, 1.0]), 1.8, 1.3)
    frame, sides = (np.concatenate([part[0] for part in made[name]]) for name in ("sill_rust", "wall_plank_old"))
    assert np.ptp(frame[:, 0]) == pytest.approx(1.8, abs=0.1) and frame[:, 1].max() == pytest.approx(1.3, abs=0.05)
    assert (np.ptp(sides, axis=0) < np.ptp(frame, axis=0)).all()


def test_the_ground_under_a_blue_roof_is_not_blue_but_asphalt_and_grass_keep_their_colour():
    blue, road, grass = land.summer([[104, 158, 196], [118, 120, 122], [96, 112, 74]])
    assert blue[2] < blue[1] and blue[2] < blue[0] * 1.05
    assert np.allclose([road, grass], land.summer([[118, 120, 122], [96, 112, 74]], sober=False), atol=2.5)


def test_the_road_south_of_the_junction_keeps_its_width_to_the_end():
    store = np.array(junction.load(DATA / "akigawa" / "junctions.json")["store"])[:, :2] - ORIGIN
    middle = np.array([[-1413.6, -1437.3], [-1407.3, -1450.2], [-1402.0, -1457.6]])
    assert inside_polygon(middle, store).all()
    assert not inside_polygon(np.array([[-1408.0, -1434.0], [-1399.0, -1448.0], [-1409.0, -1424.0]]), store).any()


@pytest.mark.skipif(not (ROOT / "cache" / "cc0").exists(), reason="素材が無い")
def test_every_thing_along_the_road_has_a_picture():
    names = {name.removesuffix(".dds") for name in build.textures(ROOT / "cache")}
    made, _ = structures.gathered(structures.load(DATA / "akigawa" / "structures.csv"), Flat(), (0, 0))
    shown = {build.material(build.SAME.get(name, name)).textures["txDiffuse"].removesuffix(".dds") for name in made}
    assert shown - names == set()


@pytest.mark.skipif(not (ROOT / "cache" / "akigawa_dem.npz").exists(), reason="標高が無い")
def test_every_yard_and_walk_lies_where_the_ground_was_measured():
    saved = np.load(ROOT / "cache" / "akigawa_dem.npz")
    ground = divide.Held(Raster(saved["a"], float(saved["west"]), float(saved["north"]), 0.25), divide.Side(np.array(akigawa.SURVEYED, float) + ORIGIN, True))
    rows = land.load(DATA / "akigawa" / "paved.csv")
    for row in rows:
        if row[1] not in ("plain", "road"):
            for name, parts in land.paved([row], ground).items():
                assert all(np.isfinite(part[0]).all() for part in parts), (row[0], name)


def test_no_white_mark_lies_on_a_yellow_line():
    marks = verge.load_marks(DATA / "akigawa" / "marks.csv")
    drawn = [verge.smooth(points[:, :2]) if kind == "curve" else points[:, :2] for kind, points, *_ in marks]
    dense = lambda line: np.concatenate([np.linspace(a, b, max(int(np.hypot(*(b - a)) / 0.03), 2)) for a, b in itertools.pairwise(line)])
    yellow = cKDTree(np.concatenate([dense(line) for line, mark in zip(drawn, marks, strict=True) if mark[0] in ("line", "curve") and mark[3] == "yellow"]))
    assert not [(mark[0], line[0]) for line, mark in zip(drawn, marks, strict=True) if mark[0] == "bar" and yellow.query(dense(np.r_[line, line[:1]]))[0].min() < 0.06]
    assert not [line[0] for line, mark in zip(drawn, marks, strict=True) if mark[0] == "line" and mark[3] == "white" and yellow.query(dense(line))[0].min() < 0.06]


def test_a_sidewalk_goes_on_past_every_drive_and_comes_down_where_it_ends():
    rows = [np.asarray(knots, float) for _, kind, knots in land.load(DATA / "akigawa" / "paved.csv") if kind.startswith("kerbwalk")]
    others = np.concatenate([np.asarray(knots, float)[:, :2] for name, kind, knots in land.load(DATA / "akigawa" / "paved.csv") if kind == "brickwalk" or name.startswith("bridge_")])
    ends = [(i, ring[k]) for i, ring in enumerate(rows) for k in (0, len(ring) // 2 - 1)]
    alone = [spot for i, spot in ends if min(np.hypot(*(spot - other)[:2]) for j, other in ends if j != i) > 0.7 and np.hypot(*(others - spot[:2]).T).min() > 8]
    assert len(alone) > 15
    assert max(spot[2] for spot in alone if spot[1] > -1400) <= 0.03
    gaps = [np.hypot(*(a - b)[:2]) for i, a in enumerate(alone) for b in alone[i + 1 :]]
    assert min(gaps) > 4.0


def test_the_road_goes_on_past_the_bend_and_joins_the_round_road():
    store = np.array(junction.load(DATA / "akigawa" / "junctions.json")["store"])[:, :2] - ORIGIN
    middle = np.array([[-1388.9, -1473.7], [-1365.9, -1493.4], [-1333.8, -1520.0], [-1308.3, -1535.8], [-1294.0, -1542.4]])
    assert inside_polygon(middle, store).all()
    assert np.hypot(*(np.mean(circuit.BEGIN, 0) - middle[-1])) < 3
    shut = [thing for folder in ("akigawa", "circuit") for thing in structures.load(DATA / folder / "structures.csv") if thing.kind == "closure"]
    ends = np.concatenate([structures.evened(thing.points, 0.5) for thing in shut])
    assert not inside_polygon(ends, store).any()
    way = np.concatenate([np.linspace(a, b, 40) for a, b in itertools.pairwise(middle)])
    assert min(np.hypot(*(way - spot).T).min() for spot in ends) > 6


def test_the_steel_fence_stands_right_behind_the_sidewalk():
    fence = next(thing for thing in structures.load(DATA / "akigawa" / "structures.csv") if thing.style == "panels")
    walk = next(np.asarray(knots, float) for name, _, knots in land.load(DATA / "akigawa" / "paved.csv") if name == "walk_R1871")
    assert gap(fence.points[:, :2], walk[len(walk) // 2 :, :2]).max() < 0.35
    made = garden.wall(np.array([[0.0, 0, 0], [2.0, 0, 0], [4.0, 0, 0]]), 2.0, "panels")
    p = np.concatenate([part[0] for part in made["wall_zinc"]])
    assert p[:, 1].max() == pytest.approx(2.0, abs=0.01) and np.ptp(p[:, 2]) < 0.1


def test_a_curve_mirror_stands_at_its_own_height():
    made, hits = structures.gathered([structures.Thing("mirror", np.array([[0.0, 0.0]]), 0.0, 2.5, "", 90.0)], Flat(), (0, 0))
    glass = np.concatenate([part[0] for part in made["mirror"]])
    assert glass[:, 1].mean() == pytest.approx(102.5, abs=0.1) and hits


def test_only_the_lane_toward_the_shop_is_red_on_the_long_bend():
    if not AKIGAWA.exists():
        pytest.skip("no survey data")
    road = pickle.loads(AKIGAWA.read_bytes())["road"]
    areas = [(points[:, :2], colour) for kind, points, _, colour in verge.load_marks(DATA / "akigawa" / "marks.csv") if kind == "area"]
    for s in range(2570, 2660, 10):
        i = np.abs(road.s - s).argmin()
        found = {}
        for side, edge in (("left", road.left), ("right", road.right)):
            spot = (road.centre[i] * 0.45 + edge[i] * 0.55 - ORIGIN)[None]
            found[side] = {colour for area, colour in areas if inside_polygon(spot, area)[0]}
        assert found == {"left": {"road_red"}, "right": {"road_worn"}}, s
