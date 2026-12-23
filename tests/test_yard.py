import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_roadside import Flat

from futatsuzuka import land, structures, verge, yard
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.mesh import inside_polygon

DATA = Path(__file__).resolve().parents[1] / "data"
LINE = np.array([[0.0, 0.0], [0.0, -20.0]])


class Trench:
    def sample(self, east, north, order=1):
        return np.where(np.abs(east) < 0.8, 8.4, 10.0)


def joined(parts):
    return np.concatenate([part[0] for part in parts])


def test_the_ditch_stands_open_with_its_floor_at_the_measured_depth():
    made, lips = yard.ditch(LINE, 1.5, Trench(), (0, 0))
    p = joined(made["wall_post"])
    assert p[:, 1].max() == pytest.approx(10.05, abs=0.02)
    floor = made["wall_post"][0][0]
    assert floor[:, 1] == pytest.approx(8.4, abs=0.02)
    assert np.ptp(floor[:, 0]) == pytest.approx(1.5, abs=0.01)
    assert len(lips) == 4


def test_the_floor_of_the_ditch_keeps_its_measured_height_over_ground_already_dug():
    held = yard.levels(LINE, 1.5, Trench(), (0, 0))
    made, _ = yard.ditch(LINE, 1.5, Flat(), (0, 0), held)
    assert made["wall_post"][0][0][:, 1] == pytest.approx(8.4, abs=0.02)


def test_the_ground_stays_below_the_floor_of_the_ditch_and_level_outside_it():
    x, y = np.meshgrid(np.arange(-3, 3.01, 0.1), np.arange(-19, -1, 0.5))
    points = np.c_[x.ravel(), y.ravel(), np.interp(np.abs(x.ravel()), [0.4, 1.3], [8.4, 10.0])]
    out = yard.dug(points, LINE, 1.5, Trench(), (0, 0))
    inside, outside = np.abs(points[:, 0]) < 0.8, np.abs(points[:, 0]) > 0.95
    assert out[inside, 2].max() < 8.35
    assert out[outside, 2].min() > 9.95


def test_the_ground_climbs_out_of_the_ditch_inside_its_concrete_all_round():
    _, side = yard.along(LINE)
    ends = yard.ahead(side)
    rims = [line for line in yard.shelves(LINE, 1.5, Trench(), (0, 0)) if line[:, 2].min() > 9.5]
    outer = np.concatenate(rims)[:, :2]
    concrete = np.abs(outer[:, 0]) < 1.5 / 2 + yard.THICK + yard.RIM
    concrete &= (outer[:, 1] < yard.THICK - 0.02) & (outer[:, 1] > -20 - yard.THICK + 0.02)
    assert len(rims) == 4 and ends[-1] @ np.array([0, -1]) > 0.99
    assert concrete.all()


def test_the_ground_has_points_in_the_open_close_to_the_concrete():
    ring = np.concatenate(yard.collar(LINE, 1.5, Trench(), (0, 0)))
    shape = yard.outline(LINE, 1.5)
    edge = np.concatenate([structures.evened(np.array(pair), 0.1) for pair in itertools.pairwise(np.r_[shape, shape[:1]])])
    gap = np.hypot(*(ring[:, None, :2] - edge[None]).transpose(2, 0, 1))
    assert not inside_polygon(ring[:, :2], shape).any()
    assert gap.min(1).max() < 0.2 and gap.min(0).max() < 0.6
    assert ring[:, 2].min() > 9.5


def test_the_points_round_the_ditch_keep_away_from_paving():
    lot = np.array([[1.2, 5.0], [6.0, 5.0], [6.0, -12.0], [1.2, -12.0]])
    ring = np.concatenate(yard.collar(LINE, 1.5, Trench(), (0, 0), others=[lot]))
    beside = ring[(ring[:, 0] > 0) & (ring[:, 1] < 0)]
    assert len(beside) and beside[:, 1].max() < -12


def test_a_pit_beyond_the_end_of_the_ditch_is_filled_to_its_brim_but_the_ditch_stays():
    north, east = np.mgrid[5:-28:-0.25, -8:8:0.25]
    heights = np.where((np.abs(east) < 0.8) & (north > -21.2), 8.4, 10.0).astype(np.float32)
    dem = Raster(heights, -8.125, 5.125, 0.25)
    out = yard.mended(dem, LINE, 1.5, (0, 0))
    pit, floor, far = out.sample(np.array([0.0, 0.0, 4.0]), np.array([-20.8, -10.0, -10.0]))
    assert pit > 9.7
    assert floor == pytest.approx(8.4, abs=0.01) and far == pytest.approx(10.0, abs=0.01)


def test_ground_heaped_up_beside_the_ditch_is_cleared_from_inside_it_only():
    points = np.array([[0.0, -9.0, 9.6], [0.7, -9.0, 9.9], [1.2, -9.0, 10.3]])
    out = yard.dug(points, LINE, 1.5, Trench(), (0, 0), brim=False)
    assert out[:2, 2].max() < 8.35 and out[2, 2] == 10.3


def test_a_clipped_mound_is_rounded_and_grows_from_the_ground():
    made, _ = yard.mound(np.array([[0.0, 0.0], [0.0, -9.0]]), 2.0, 0.8, Flat(), (0, 0))
    ground = float(Flat().sample(0, 0))
    p = joined(made["azalea"])
    assert 0.65 < p[:, 1].max() - ground < 0.95
    assert p[:, 1].min() < ground
    assert 1.7 < np.ptp(p[:, 0]) < 2.4 and 8.5 < np.ptp(p[:, 2]) < 9.6
    assert (made["azalea"][0][2][:, 1].reshape(-1, 15)[:, 7] > 0.6).mean() > 0.8


def test_a_prefab_hut_has_windows_all_round_and_one_door_to_the_front():
    ring = np.array([[0.0, 12.6, 0.0], [5.4, 12.6, 0.0], [5.4, 12.6, -3.8], [0.0, 12.6, -3.8]])
    made = yard.hut(ring, 10.0, np.array([0.0, 0.0, 1.0]))
    assert len(made["prefab_window"]) >= 6 and len(made["prefab_door"]) == 1
    assert made["prefab_door"][0][2][0] == pytest.approx([0, 0, 1])
    for q in made["prefab_window"] + made["prefab_door"]:
        assert q[0][:, 1].min() > 10.0 and q[0][:, 1].max() < 12.6
    tall = yard.hut(ring + [0, 3.2, 0], 10.0, np.array([0.0, 0.0, 1.0]), banded=True)
    assert len(tall["prefab_window"]) == 2 * len(made["prefab_window"]) and "paint_blue" in tall


@pytest.fixture(scope="module")
def measured():
    saved = DATA.parent / "cache" / "road.pkl"
    if not saved.exists():
        pytest.skip("needs a measured road")
    return pickle.loads(saved.read_bytes())


@pytest.mark.data
def test_every_chevron_lies_midway_between_the_centre_line_and_the_edge_line(measured):
    road, lines = measured["road"], measured["lines"]
    seen = 0
    for kind, points, _, _ in verge.load_marks(DATA / "marks.csv"):
        if kind != "chevron":
            continue
        for s, middle, half, _ in points:
            i = int(np.abs(road.s - s).argmin())
            way = road.centre[i + 1] - road.centre[i - 1]
            left = np.array([-way[1], way[0]]) / np.hypot(*way)
            centre, edge = ((lines[n][cKDTree(lines[n]).query(road.centre[i])[1]] - road.centre[i]) @ left for n in ("centre", "left"))
            assert middle == pytest.approx((centre + edge) / 2, abs=0.04), s
            assert middle - half > centre + 0.075 + 0.08 and middle + half < edge - 0.075 - 0.08, s
            seen += 1
    assert seen >= 29


def test_the_night_gate_at_the_y_is_shut_from_pillar_to_pillar():
    things = structures.load(DATA / "structures.csv")
    pillars = np.array([t.points[0, :2] for t in things if t.kind == "pillar" and t.points[0, 1] < -560])
    leaves = [t.points[:, :2] for t in things if t.kind == "gate" and cKDTree(pillars).query(t.points[:, :2])[0].min() < 0.6]
    assert len(pillars) == 2 and len(leaves) == 2
    ends = np.concatenate(leaves)
    assert max(np.hypot(*(ends - p).T).min() for p in pillars) < 0.4
    assert min(np.hypot(*(a - b)) for a, b in itertools.product(*leaves)) < 0.2
    assert not [t for t in things if t.kind == "closure" and t.points[:, 1].mean() < -570]


def test_the_shut_gate_leaves_the_turn_at_the_y_clear():
    saved = DATA.parent / "cache" / "turns.pkl"
    if not saved.exists():
        pytest.skip("needs the turning paths")
    gate = structures.evened(np.array([[27.3, -571.2], [34.9, -567.0]]), 0.2)
    paths = [path[:, :2] - ORIGIN for (name, _), path in pickle.loads(saved.read_bytes()).items() if name == "y" and path is not None]
    assert paths and min(cKDTree(gate).query(path)[0].min() for path in paths) > 5


def test_the_ditch_runs_clear_of_the_paved_path_and_the_fence_beside_it():
    things = structures.load(DATA / "structures.csv")
    ditch = next(t for t in things if t.kind == "ditch")
    path = yard.along(ditch.points)[0]
    lots = [k[:, :2] for name, _, k in land.load(DATA / "paved.csv") if name in ("ygate", "ynorth")]
    assert len(lots) == 2
    for lot in lots:
        assert not inside_polygon(path, lot).any()
        assert cKDTree(path).query(land.ringed(lot, 0.1))[0].min() > ditch.high / 2 + 0.2
    fence = next(t.points[:, :2] for t in things if t.kind == "net" and t.high == 1.3)
    beside = structures.evened(fence, 0.3)[:, :2]
    assert cKDTree(path).query(beside)[0].min() > ditch.high / 2


def test_no_fence_cuts_into_the_concrete_of_the_ditch_and_its_end_is_closed_off():
    things = structures.load(DATA / "structures.csv")
    ditch = next(t for t in things if t.kind == "ditch")
    rim = yard.outline(ditch.points, ditch.high)
    edge = cKDTree(land.ringed(rim, 0.05))
    for t in things:
        if t.kind not in ("net", "gate", "pillar", "rail"):
            continue
        feet = t.points[:, :2]
        if t.kind == "net":
            built = structures.net(t.points, t.high, Flat(), (0, 0))[1][:, [0, 2]] * [1, -1]
            feet = np.concatenate([structures.evened(np.array(pair), 0.05) for pair in itertools.pairwise(built)])
        elif len(t.points) > 1:
            feet = structures.evened(t.points, 0.05)
        assert not inside_polygon(feet, rim).any(), (t.kind, t.points[0])
        assert edge.query(feet)[0].min() > 0.06, (t.kind, t.points[0])
    end = yard.along(ditch.points)[0][-1]
    box = next(t.points[:, :2] for t in things if t.kind == "net" and t.high == 1.2 and np.hypot(*(t.points[:, :2] - end).T).min() < 2)
    pillar = next(t.points[0, :2] for t in things if t.kind == "gate" and np.hypot(*(t.points[0, :2] - end)) < 2)
    assert np.hypot(*(box - pillar).T).min() < 0.3


def test_nothing_green_grows_out_of_the_ditch():
    made = next((DATA.parent / "build").glob("*/*_ground.kn5"), None)
    if made is None:
        pytest.skip("needs a built track")
    from futatsuzuka.kn5 import read_kn5

    ditch = next(t for t in structures.load(DATA / "structures.csv") if t.kind == "ditch")
    inside = yard.outline(ditch.points, ditch.high - 2 * yard.THICK)
    leaves = np.concatenate([m.points[:, [0, 2]] * [1, -1] for m in read_kn5(made).meshes if m.name.startswith(("VINE", "BUSH", "OBJ_tuft"))])
    assert inside_polygon(leaves, inside).mean() * len(leaves) < 1


def test_the_ditch_follows_the_dip_in_the_measured_ground():
    saved = DATA.parent / "cache" / "dem.npz"
    if not saved.exists():
        pytest.skip("needs measured heights")
    held = np.load(saved)
    dem = Raster(held["a"], float(held["west"]), float(held["north"]), 0.25)
    ditch = next(t for t in structures.load(DATA / "structures.csv") if t.kind == "ditch")
    _, _, floor, rims = yard.levels(ditch.points, ditch.high, dem, ORIGIN)
    assert min(np.median(rim - floor) for rim in rims) > 1.3
    assert min((rim - floor).min() for rim in rims) > 0.6
