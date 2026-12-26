import json
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import kit, roadside


def write(folder):
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "<f4")
    uv, n = np.zeros((3, 2), "<f4"), np.tile([0, 0, 1], (3, 1)).astype("<f4")
    t = np.array([0, 1, 2], "<u2")
    blobs, views, at = b"", [], 0
    for a in (p, uv, n, t):
        views.append({"buffer": 0, "byteOffset": at, "byteLength": a.nbytes})
        blobs, at = blobs + a.tobytes(), at + a.nbytes
    kinds = ((5126, "VEC3"), (5126, "VEC2"), (5126, "VEC3"), (5123, "SCALAR"))
    head = {
        "buffers": [{"uri": "a.bin"}], "bufferViews": views,
        "accessors": [{"bufferView": k, "componentType": c, "type": kind, "count": 3} for k, (c, kind) in enumerate(kinds)],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "NORMAL": 2}, "indices": 3}]}],
        "nodes": [{"name": "set_ring", "mesh": 0}],
    }
    (folder / "a.bin").write_bytes(blobs)
    (folder / "set.gltf").write_text(json.dumps(head), encoding="utf-8")
    return folder / "set.gltf"


def test_a_piece_is_read_under_its_short_name(tmp_path):
    p, uv, n, t = kit.read(write(tmp_path))["ring"]
    np.testing.assert_allclose(p, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert t.tolist() == [[0, 1, 2]] and n[0].tolist() == [0, 0, 1] and uv.shape == (3, 2)


def test_a_piece_is_turned_scaled_and_faces_its_normals(tmp_path):
    piece = kit.read(write(tmp_path))["ring"]
    p, _, n, t = kit.placed(piece, np.array([10, 0, 0]), ([0, 0, 1], [0, 1, 0], [-1, 0, 0]), 2)
    np.testing.assert_allclose(p, [[10, 0, 0], [10, 0, 2], [10, 2, 0]])
    face = np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]])
    assert face @ n[0] > 0 and n[0] == pytest.approx([-1, 0, 0])


def test_without_the_download_there_is_no_kit(tmp_path):
    assert kit.load(tmp_path) is None


def test_the_crossarm_is_square_to_the_road():
    made = roadside.mast(np.zeros(3), np.array([1.0, 0, 0]), 0.0, 11.0, "lamp")
    size = np.ptp(made["arm"][0][0], axis=0)
    assert size[0] == pytest.approx(2.0) and size[2] < 0.2


def test_a_thinned_part_keeps_its_size_and_loses_corners():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    rows = [np.c_[np.cos(t) * 0.1, np.full(200, y), np.sin(t) * 0.1] for y in (0.0, 0.3)]
    points = np.concatenate(rows)
    normal = np.concatenate([np.c_[np.cos(t), np.zeros(200), np.sin(t)]] * 2)
    k = np.arange(200)
    faces = np.concatenate([np.c_[k, (k + 1) % 200, k + 200], np.c_[(k + 1) % 200, (k + 1) % 200 + 200, k + 200]])
    p, _uv, n, f = kit.thinned((points, np.zeros((400, 2)), normal, faces), 0.016)
    assert len(p) < 200 and f.max() == len(p) - 1
    assert np.ptp(p, axis=0) == pytest.approx([0.2, 0.3, 0.2], abs=0.01)
    assert np.linalg.norm(n, axis=1) == pytest.approx(1.0)


def test_a_covered_car_stands_on_its_wheels_along_the_given_line():
    path = Path("cache/cc0/covered_car/covered_car.gltf")
    if not path.exists():
        pytest.skip("素材が無い")
    rear, front = np.array([10.0, 5.0, 0.0]), np.array([13.0, 5.3, 0.0])
    made = kit.covered(kit.car(path), rear, front, "car_cover_silver")
    cloth = made["car_cover_silver"][0][0]
    wheels = np.concatenate([part[0] for part in made["car_cover"]])
    assert len(made["car_cover"]) == 4 and 4.2 < np.ptp(cloth[:, 0]) < 4.6 and 1.6 < np.ptp(cloth[:, 2]) < 1.9
    ground = 5 + (wheels[:, 0] - 10) * 0.1
    assert (wheels[:, 1] - ground).min() == pytest.approx(0, abs=0.03)
