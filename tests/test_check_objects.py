import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import check_objects

from futatsuzuka.kn5 import Mesh


def sheet(name, y, x0, x1):
    p = np.array([[x0, y, 0], [x0, y, 8], [x1, y, 8], [x1, y, 0]], np.float32)
    return Mesh(name, p, np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [0, 2, 3]]), "x")


class Told(dict):
    def tell(self, name, found):
        self[name.split("（")[0]] = found


def told(*meshes):
    out = Told()
    check_objects.seams(list(meshes), out)
    return len(out["脇道と駐車場の上に出た地面"]), len(out["脇道と駐車場の縁の段"])


def test_a_real_step_and_ground_over_a_lot_are_told():
    high = told(sheet("1ROAD_SIDE_0", 1.0, 0, 4), sheet("1GROUND_0", 0.8, -9, 9))
    low = told(sheet("1ROAD_SIDE_0", 1.0, 0, 4), sheet("1GROUND_0", 1.03, -9, 9))
    assert high[0] == 0 and high[1] > 0
    assert low[0] > 0 and low[1] == 0


def test_a_lot_that_meets_or_runs_under_another_pavement_is_no_fault():
    hidden = sheet("1GROUND_0", 0.5, -9, 9)
    assert told(sheet("1ROAD_SIDE_0", 1.0, -9, 4), sheet("1ROAD_SIDE_1", 1.02, 2, 9), sheet("1GROUND_0", 0.98, -9, 9)) == (0, 0)
    assert told(sheet("1ROAD_SIDE_0", 1.02, 1, 3), sheet("1ROAD_SIDE_1", 1.0, -9, 9), sheet("1GROUND_0", 0.98, -9, 9), hidden)[1] == 0
    assert told(sheet("1ROAD_SIDE_0", 1.0, 0, 4), sheet("1ROAD_J_0", 1.05, -9, 9), sheet("1GROUND_0", 0.98, -9, 9)) == (0, 0)


def shell(lift):
    p = np.array([[0, -0.4, 0], [0, 2, 0], [5, 2, 0], [5, -0.4, 0], [0, -0.4, 7], [0, 2, 7], [5, 2, 7], [5, -0.4, 7]], np.float32) + [0, lift, 0.5]
    t = np.array([[0, 1, 4], [1, 5, 4], [1, 2, 5], [2, 6, 5], [2, 3, 6], [3, 7, 6], [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    return Mesh("OBJ_hedge_0", p.astype(np.float32), np.zeros((8, 2), np.float32), t, "x")


def test_only_air_that_shows_under_the_rim_of_a_hollow_thing_is_told():
    floor = check_objects.scene([sheet("1GROUND_0", 0.0, -20, 20)])
    assert not check_objects.gaping("OBJ_hedge", [shell(0.0)], floor)
    found = check_objects.gaping("OBJ_hedge", [shell(0.7)], floor)
    assert found and abs(max(f[0] for f in found) - 0.3) < 0.01


def test_the_cut_between_two_pieces_of_one_hollow_thing_is_no_rim():
    floor = check_objects.scene([sheet("1GROUND_0", 0.0, -20, 20)])

    def halves(lift):
        whole = shell(lift)
        out = []
        for k, part in enumerate((whole.triangles[:5], whole.triangles[5:])):
            used, t = np.unique(part, return_inverse=True)
            out.append(Mesh(f"OBJ_hedge_{k}", whole.points[used], whole.uv[used], t.reshape(-1, 3), "x"))
        return out

    assert not check_objects.gaping("OBJ_hedge", halves(0.0), floor)
    assert len(check_objects.gaping("OBJ_hedge", halves(0.7), floor)) == len(check_objects.gaping("OBJ_hedge", [shell(0.7)], floor))
