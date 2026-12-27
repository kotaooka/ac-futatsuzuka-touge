import csv
import itertools
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from futatsuzuka import footpath, land, pavement, structures, verge
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.mesh import inside_polygon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "akigawa"


class Flat:
    def sample(self, x, _y):
        return np.full(np.shape(x), 100.0)


def strip(long=40.0, rise=0.13, wide=1.3):
    x = np.arange(0, long + 1)
    front = [(a, 0.0, rise) for a in x]
    return front + [(a, wide, rise + 0.03) for a in x[::-1]]


def test_the_top_of_the_walk_is_as_high_as_the_kerb_is_given():
    made = pavement.parts("kerbwalk", strip(), Flat(), (0, 0))
    top = np.concatenate([part[0] for part in made["plainwalk"]])
    assert top[:, 1].min() == pytest.approx(100.13 + land.LIFT, abs=0.005)
    assert top[:, 1].max() == pytest.approx(100.16 + land.LIFT, abs=0.005)
    assert "kerb_orange" not in made


def test_the_orange_paint_is_in_dashes_and_lies_on_the_kerb():
    made = pavement.parts("kerbwalk_orange", strip(), Flat(), (0, 0))
    spans = sorted((part[0][:, 0].min(), part[0][:, 0].max()) for part in made["kerb_orange"])
    assert len(spans) > 8
    assert all(b - a == pytest.approx(pavement.DASH, abs=0.05) for a, b in spans)
    assert all(b[0] - a[1] == pytest.approx(pavement.GAP, abs=0.05) for a, b in itertools.pairwise(spans))
    points = np.concatenate([part[0] for part in made["kerb_orange"]])
    assert points[:, 1].max() == pytest.approx(100.13 + land.LIFT, abs=0.03)
    assert -points[:, 2].max() > -0.05 and -points[:, 2].min() < footpath.STONE + 0.02


def test_the_grates_are_in_the_gutter_on_the_side_of_the_road():
    made = pavement.parts("kerbwalk", strip(60), Flat(), (0, 0))
    points = np.concatenate([part[0] for part in made["grate"]])
    assert (points[:, 2] > 0).all()
    assert points[:, 1].max() < 100.05


def test_the_ground_does_not_come_through_the_walk():
    y, x = np.mgrid[0:80, 0:240]
    bumps = 100 + 0.25 * np.sin(x / 3) * np.cos(y / 4)
    raster = pavement.settled(Raster(bumps, -10.0, 10.0, 0.25), [strip()], (0, 0))
    made = pavement.parts("kerbwalk", strip(), raster, (0, 0))
    top = made["plainwalk"][0][0]
    inner = top[(top[:, 0] > 2) & (top[:, 0] < 38)]
    assert (inner[:, 1] - raster.sample(inner[:, 0], -inner[:, 2])).min() > 0.005


def test_the_bars_of_the_white_fence_are_closer_than_a_hand():
    foot = np.array([[0.0, 0, 0], [2, 0, 0], [4, 0, 0]])
    rods = [part for part in pavement.pickets(foot, 1.1)["pipe_white"] if np.ptp(part[0][:, 1]) > 0.8 and np.ptp(part[0][:, 0]) < 0.03]
    middles = np.sort([part[0][:, 0].mean() for part in rods])
    assert np.diff(middles).max() < 0.29 and np.median(np.diff(middles)) < 0.15


def walks():
    return [(name, np.asarray(knots, float)) for name, kind, knots in land.load(DATA / "paved.csv") if kind in pavement.KINDS]


def test_the_walks_along_the_road_leave_two_lanes_free():
    rows = walks()
    assert len(rows) > 30
    left = np.concatenate([k[: len(k) // 2, :2] for name, k in rows if "_L" in name])
    right = np.concatenate([k[: len(k) // 2, :2] for name, k in rows if "_R" in name])
    gap = np.array([np.hypot(*(right - spot).T).min() for spot in left])
    beside = gap < 12
    assert beside.mean() > 0.7
    assert gap[beside].min() > 4.9


def test_the_marks_for_bicycles_point_the_way_the_lane_goes():
    marks = [p[:, :2] for kind, p, *_ in verge.load_marks(DATA / "marks.csv") if kind == "navi"]
    rows = walks()
    assert len(marks) > 100
    left = np.concatenate([np.c_[k[: len(k) // 2, :2][:-1], np.diff(k[: len(k) // 2, :2], axis=0)] for name, k in rows if "_L" in name])
    right = np.concatenate([np.c_[k[: len(k) // 2, :2][:-1], np.diff(k[: len(k) // 2, :2], axis=0)] for name, k in rows if "_R" in name])
    for tail, tip in marks:
        middle = (tail + tip) / 2
        gaps = [np.hypot(*(line[:, :2] - middle).T) for line in (left, right)]
        if min(g.min() for g in gaps) > 1.6:
            continue
        side = int(gaps[1].min() < gaps[0].min())
        way = (left, right)[side][gaps[side].argmin(), 2:]
        assert ((tip - tail) @ way > 0) == (side == 0), middle


def test_nothing_stands_on_the_road_side_of_the_kerbs():
    from futatsuzuka.mesh import inside_polygon

    names = [name for name, _ in walks()]
    rings = {}
    for name, knots in walks():
        rings[name] = knots[:, :2]
    assert len(set(names)) == len(names)
    poles = [thing.points[0, :2] for thing in structures.load(DATA / "structures.csv") if thing.kind == "pole"]
    fronts = np.concatenate([k[: len(k) // 2, :2] for _, k in walks()])
    backs = np.concatenate([k[len(k) // 2 :][::-1][:, :2] for _, k in walks()])
    for pole in poles:
        gap = np.hypot(*(fronts - pole).T)
        i = gap.argmin()
        if gap[i] > 3:
            continue
        across = (backs[i] - fronts[i]) / np.hypot(*(backs[i] - fronts[i]))
        assert (pole - fronts[i]) @ across > 0.1, pole
    assert not any(inside_polygon(np.array([[-1455.0, -1425.0]]), ring).any() for ring in rings.values())


def test_a_stone_wall_follows_the_offsets_given_along_it():
    with open(DATA / "roadside.csv", encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["kind"] == "wall" and row["offsets"].count(";") > 1]
    assert rows
    for row in rows:
        toe, top = np.reshape([float(v) for v in row["offsets"].split(";")], (-1, 2)).T
        assert (top - toe > 0.35).all() and (toe > -0.6).all()


def test_the_yards_of_the_shop_are_not_under_a_walk_along_the_road():
    kinds = {kind: [] for _, kind, _ in land.load(DATA / "paved.csv")}
    for _, kind, knots in land.load(DATA / "paved.csv"):
        kinds[kind].append(np.asarray(knots, float)[:, :2])
    for ring in kinds["brickwalk"]:
        for _, knots in walks():
            half = len(knots) // 2
            middle = (knots[:half, :2] + knots[half:][::-1][:, :2]) / 2
            assert not inside_polygon(middle, ring).any()


def test_a_walk_cut_off_at_a_slant_comes_down_to_the_drive_along_its_whole_end():
    front = [(x, 0.0, 0.11 if 1.5 < x < 8.5 else 0.02) for x in np.arange(0, 10.1, 0.5)]
    ring = np.array([*front, (7.6, 2.4, 0.0), (0.0, 2.4, 0.0)])
    made = footpath.parts(ring, SimpleNamespace(sample=lambda east, north: np.zeros(np.shape(np.ravel(east)))), (0.0, 0.0))
    p = np.concatenate([part[0] for name in ("brickwalk", "kerb") for part in made[name]])
    corner = np.hypot(p[:, 0] - 7.6, -p[:, 2] - 2.4) < 0.2
    middle = (np.abs(p[:, 0] - 4) < 1) & (np.abs(-p[:, 2] - 1.2) < 0.6)
    assert corner.any() and p[corner, 1].max() < 0.02 + footpath.LIFT + 0.03
    assert p[middle, 1].max() > 0.09


def test_a_picket_fence_can_be_black():
    made, hits = structures.gathered([structures.Thing("pickets", np.array([[0.0, 0], [8, 0]]), high=1.3, style="black")], SimpleNamespace(sample=lambda east, north: np.zeros(np.shape(east))), (0, 0))
    assert "pipe_white" not in made and made["sash_dark"] and hits


def test_no_mark_on_the_road_is_covered_by_a_footpath():
    rings = [(name, np.asarray(knots)[:, :2]) for name, knots in walks()]
    checked = 0
    for kind, points, *_ in verge.load_marks(DATA / "marks.csv"):
        if kind not in ("navi", "arrow", "arrow_right", "arrow_straight_left"):
            continue
        tail, tip = points[0, :2], points[-1, :2]
        way = (tip - tail) / np.hypot(*(tip - tail))
        along = tail + (tip - tail) * np.linspace(0, 1, 9)[:, None]
        half = 0.3 if kind == "navi" else 0.1
        spots = np.concatenate([along + np.array([way[1], -way[0]]) * half * k for k in (-1, 1)])
        checked += 1
        assert not [name for name, ring in rings if inside_polygon(spots, ring).any()], (kind, tail)
    assert checked > 100


def test_no_mark_for_bicycles_touches_a_painted_line():
    marks = verge.load_marks(DATA / "marks.csv")
    painted = [(np.asarray(p)[:, :2], (w or 0.15) / 2) for kind, p, w, *_ in marks if kind in ("line", "curve")]
    spots = np.concatenate([np.concatenate([a + (b - a) * np.linspace(0, 1, 40)[:, None] for a, b in itertools.pairwise(p)]) for p, _ in painted])
    reach = np.concatenate([np.full(40 * (len(p) - 1), r) for p, r in painted])
    checked = 0
    for kind, points, width, *_ in marks:
        if kind != "navi":
            continue
        tail, tip = points[0, :2], points[-1, :2]
        long = np.hypot(*(tip - tail))
        way = (tip - tail) / long
        away = spots - (tail + tip) / 2
        along, across = np.maximum(np.abs(away @ way) - long / 2, 0), np.maximum(np.abs(away @ [-way[1], way[0]]) - width / 2, 0)
        assert width == 0.6 and (np.hypot(along, across) - reach).min() > 0.05, tail
        checked += 1
    assert checked > 200


def test_the_sign_with_the_name_of_the_road_stands_along_the_road():
    signs = [t for t in structures.load(DATA / "structures.csv") if t.kind == "guide" and t.style == "single"]
    assert sorted(sign.facing for sign in signs) == [170, 271, 285]


def test_a_heap_behind_the_sidewalk_does_not_lift_its_back_edge():
    heap = np.zeros((240, 240), np.float32)
    raster = Raster(heap, -10.0, 30.0, 0.25)
    x, y = np.meshgrid(-10 + (np.arange(240) + 0.5) * 0.25, 30 - (np.arange(240) + 0.5) * 0.25)
    knots = strip()
    front, back, side, wide, at = pavement.pair(knots)
    behind = ((np.c_[x.ravel(), y.ravel()] - front[0, :2]) @ side[0]).reshape(x.shape)
    heap[behind > wide[0] - 0.05] = 0.8
    settled = pavement.settled(raster, [knots], (0, 0))
    edge = pavement.surface(front, back, side, wide, at, settled, (0, 0))[0][0].reshape(len(front), 5, 3)[2:-2, -1, 1]
    assert edge.max() < back[:, 2].max() + 0.05


def test_a_walk_is_laid_with_the_material_its_kind_names():
    for kind, name in (("kerbwalk", "plainwalk"), ("kerbwalk_brick", "bricktop"), ("kerbwalk_tar", "tartop")):
        made = pavement.parts(kind, strip(), Flat(), (0, 0))
        assert name in made and len({"plainwalk", "bricktop", "tartop"} & set(made)) == 1


@pytest.mark.skipif(not (ROOT / "cache" / "circuit.pkl").exists(), reason="needs the survey data")
def test_the_side_with_the_white_guardrail_has_no_walk():
    r = pickle.loads((ROOT / "cache" / "circuit.pkl").read_bytes())["road"]
    middle = 1700 < r.s
    side = (r.right - r.centre) / np.linalg.norm(r.right - r.centre, axis=1)[:, None]
    spots = (r.right + side * 0.8 - ORIGIN)[middle & (r.s < 2300)]
    for _, kind, knots in land.load(ROOT / "data" / "circuit" / "paved.csv"):
        if kind.startswith("kerbwalk"):
            assert not inside_polygon(spots, pavement.outline(knots)).any()
