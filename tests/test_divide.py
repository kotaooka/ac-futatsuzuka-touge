import numpy as np
from scipy.spatial import cKDTree
from test_build import straight

from futatsuzuka.divide import Held, Side
from futatsuzuka.mesh import cut, terrain

RING = np.array([[25.0, 40.0], [31.0, -120.0], [24.0, -240.0], [24.0, -400.0], [300.0, -400.0], [300.0, 200.0], [25.0, 200.0]])


class Hill:
    def sample(self, east, north, order=1):
        return 0.05 * np.abs(np.asarray(east, float)) + 0.4 * np.sin(np.asarray(north, float) / 9)


def halves():
    other = straight()
    for name in ("centre", "left", "right"):
        setattr(other, name, getattr(other, name) + [60.0, 0.0])
    out = []
    for road, within in ((straight(), False), (other, True)):
        side = Side(RING, within)
        points, tris = terrain(Hill(), road, rings=((12, 1.0), (60, 4.0)), pads=[{"polygon": RING, "z": None}])
        out.append(side.only(*cut(points, tris, [RING])))
    return out


def on_seam(points):
    x = np.where(points[:, 1] > -120, np.interp(points[:, 1], [-120, 40], [31, 25]), np.interp(points[:, 1], [-240, -120], [24, 31]))
    return points[(np.abs(points[:, 0] - x) < 0.03) & (np.abs(points[:, 1] + 100) < 90)]


def test_two_grounds_meet_point_for_point_along_their_border():
    first, second = (on_seam(points) for points, _ in halves())
    assert len(first) > 300
    for a, b in ((first, second), (second, first)):
        assert cKDTree(b).query(a)[0].max() < 0.03


def test_neither_ground_crosses_the_border():
    (left, a), (right, b) = halves()
    assert left[a].mean(1)[:, 0].max() < 32 and right[b].mean(1)[:, 0].min() > 23


def test_a_held_ground_has_no_height_on_the_other_side():
    held = Held(Hill(), Side(RING, True))
    assert np.isfinite(held.sample(np.array([10.0, 60.0]), np.array([-50.0, -50.0]))).tolist() == [False, True]
