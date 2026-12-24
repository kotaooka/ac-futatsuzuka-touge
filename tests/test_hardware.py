import numpy as np
import pytest

from futatsuzuka import hardware


def sides_hit(part, x, high=0.5):
    p, _, _, t = part
    corners = p[t]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    out = []
    for origin, way in ((np.array([x, high, 3.0]), np.array([0, 0, -1.0])), (np.array([x, high, -3.0]), np.array([0, 0, 1.0]))):
        best = None
        for (a, b, c), n in zip(corners, face, strict=True):
            if abs(n @ way) < 1e-9:
                continue
            k = (a - origin) @ n / (way @ n)
            q = origin + way * k
            inside = all(np.cross(v - u, q - u) @ n >= -1e-9 for u, v in ((a, b), (b, c), (c, a)))
            if k > 0 and inside and (best is None or k < best[0]):
                best = k, float(n @ way)
        out.append(best)
    return out


@pytest.mark.parametrize("bend", [0.0, 1.5])
def test_a_slab_has_thickness_and_every_face_looks_outwards(bend):
    line = np.c_[np.linspace(0, 8, 9), np.zeros(9), bend * np.sin(np.linspace(0, 3, 9))]
    part = hardware.slab(line, line + [0, 1.0, 0], 0.12)
    for hit in sides_hit(part, 4.3):
        assert hit[1] < 0
    if not bend:
        assert [round(hit[0], 3) for hit in sides_hit(part, 4.3)] == [2.94, 2.94]
    assert not hardware.doubled(part[0], part[3]).any()


def test_a_sheet_drawn_on_both_sides_is_found_as_doubled():
    p = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    assert hardware.doubled(np.r_[p, p], np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5]])).tolist() == [True, False, True]
