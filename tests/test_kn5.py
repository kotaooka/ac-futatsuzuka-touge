import numpy as np
import pytest

from futatsuzuka.kn5 import (
    ENDLESS,
    Kn5,
    Material,
    Mesh,
    Node,
    lean,
    read_kn5,
    write_kn5,
)


def quad(name="1ROAD_0"):
    p = np.array([[0, 0, 0], [0, 0, 2], [2, 0, 2], [2, 0, 0]], np.float32)
    uv = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], np.float32)
    return Mesh(name, p, uv, np.array([[0, 1, 2], [0, 2, 3]]), "asphalt")


def model():
    m = Material("asphalt", "ksPerPixel", {"ksAmbient": 0.4}, {"txDiffuse": "a.png"})
    matrix = np.eye(4, dtype=np.float32)
    matrix[3, :3] = [1, 2, 3]
    return Kn5({"a.png": b"abc"}, [m], [quad()], [Node("AC_START_0", matrix)])


def test_written_file_reads_back_the_same(tmp_path):
    path = tmp_path / "t.kn5"
    write_kn5(path, model())
    back = read_kn5(path)
    assert back.textures == {"a.png": b"abc"}
    assert back.materials[0].shader == "ksPerPixel"
    assert back.materials[0].textures == {"txDiffuse": "a.png"}
    assert back.materials[0].values["ksAmbient"] == pytest.approx(0.4)
    assert back.meshes[0].name == "1ROAD_0"
    np.testing.assert_allclose(back.meshes[0].points, quad().points)
    np.testing.assert_array_equal(back.meshes[0].triangles, quad().triangles)
    np.testing.assert_allclose(back.nodes[0].matrix[3, :3], [1, 2, 3])


def test_flat_road_normals_point_up():
    assert (quad().normals()[:, 1] > 0.99).all()


def test_mesh_over_the_vertex_limit_is_refused(tmp_path):
    n = 65536
    big = Mesh("x", np.zeros((n, 3)), np.zeros((n, 2)), np.array([[0, 1, 2]]), "asphalt")
    k = model()
    k.meshes = [big]
    with pytest.raises(ValueError, match="65535"):
        write_kn5(tmp_path / "t.kn5", k)


def test_missing_texture_is_refused(tmp_path):
    k = model()
    k.textures = {}
    with pytest.raises(ValueError, match="a.png"):
        write_kn5(tmp_path / "t.kn5", k)


def test_reads_a_stock_track_to_the_last_byte():
    from pathlib import Path

    path = Path("G:/SteamLibrary/steamapps/common/assettocorsa/content/tracks/magione/magione.kn5")
    if not path.exists():
        pytest.skip("Assetto Corsa is not installed here")
    back = read_kn5(path)
    assert len(back.meshes) == 959


def test_a_face_without_texture_area_still_gets_a_tangent_across_its_normal():
    points = np.array([[0.0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 0, 0], [0, 0, 1]])
    mesh = Mesh("wall", points, np.zeros((6, 2)), np.array([[0, 1, 2], [3, 5, 4]]), "m")
    normal = mesh.normals()
    tangent = mesh.tangents(normal)
    assert np.allclose(np.linalg.norm(tangent, axis=1), 1)
    assert np.allclose((tangent * normal).sum(1), 0, atol=1e-9)


def test_a_track_file_carries_only_the_pictures_its_shapes_use():
    mesh = Mesh("a", np.eye(3), np.zeros((3, 2)), np.array([[0, 1, 2]]), "used")
    model = Kn5({"a.dds": b"1", "b.dds": b"2", "c.dds": b"3"}, [Material("used", "ksPerPixel", {}, {"txDiffuse": "a.dds"}), Material("spare", "ksPerPixel", {}, {"txDiffuse": "b.dds"})], [mesh], [])
    thin = lean(model)
    assert list(thin.textures) == ["a.dds"]
    assert [m.name for m in thin.materials] == ["used"]


def test_a_shape_that_appears_from_a_distance_also_has_a_far_end(tmp_path):
    path, made = tmp_path / "t.kn5", model()
    made.meshes = [quad("near"), quad("far"), quad("always")]
    made.meshes[0].lod_out, made.meshes[1].lod_in = 125.0, 105.0
    write_kn5(path, made)
    assert [(m.lod_in, m.lod_out) for m in read_kn5(path).meshes] == [(0, 125), (105, ENDLESS), (0, 0)]
