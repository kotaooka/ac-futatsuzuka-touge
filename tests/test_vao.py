import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import vao

from futatsuzuka.kn5 import Kn5, Material, Mesh, write_kn5

GAME = Path(os.environ.get("AC_GAME", "C:/Program Files (x86)/Steam/steamapps/common/assettocorsa"))


def sheet(name, y, x0, x1, material="plain", flip=False, z=(0, 4), **more):
    p = np.array([[x0, y, z[0]], [x0, y, z[1]], [x1, y, z[1]], [x1, y, z[0]]], np.float32)
    t = np.array([[0, 2, 1], [0, 3, 2]] if flip else [[0, 1, 2], [0, 2, 3]])
    return Mesh(name, p, np.zeros((4, 2), np.float32), t, material, **more)


def model(*meshes):
    kinds = [Material("plain", "ksPerPixel"), Material("leaf", "ksTree", alpha_test=True)]
    return Kn5({}, kinds, list(meshes), [])


def test_the_hanging_edge_of_a_lot_is_as_light_as_its_top():
    p = np.array([[0, 0, 0], [4, 0, 0], [4, -0.25, 0], [0, -0.25, 0]], np.float32)
    edge = Mesh("SKIRT_LOT_0", p, np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [0, 2, 3]]), "plain", normal=np.tile(np.array([0, 1, 0], np.float32), (4, 1)))
    made = {r.name: r.values for r in vao.bake([model(sheet("1GROUND", -0.02, -9, 9, z=(-9, 9)), edge)])}["SKIRT_LOT_0"]
    assert made.min() > 200


def test_records_survive_packing():
    points = np.zeros(2, vao.POINT)
    points["at"], points["light"] = [[1, 2, 3], [4, 5, 6]], [7, 200]
    records = [
        vao.Record("1ROAD_000", (1.5, -2.0, 3.25), np.array([0, 51, 255], np.uint8)),
        vao.Record("@@__ALT@:峠", (0.0, 0.0, 0.0), np.array([9], np.uint8), vao.SECOND),
        vao.Record("@@__EXTRA_AO@", (0.0, 0.0, 0.0), points, vao.POINTS),
    ]
    data = vao.pack(records)
    assert data[:4] == b"\x09\x00\x00\x00" and data[4:13] == b"1ROAD_000"
    assert data[13:17] == b"\x01\x00\x00\x00" and data[29:33] == b"\x03\x00\x00\x00" and data[33:36] == b"\x00\x33\xff"
    back = vao.unpack(data)
    assert [(r.name, r.kind, r.anchor) for r in back] == [(r.name, r.kind, r.anchor) for r in records]
    assert all(np.array_equal(a.values, b.values) for a, b in zip(back, records))
    assert vao.pack(back) == data
    with pytest.raises(ValueError):
        vao.unpack(data[:-1])


def test_patch_file_is_a_zip_with_the_expected_entries(tmp_path):
    records = [vao.Record("a", (1.0, 2.0, 3.0), np.arange(5, dtype=np.uint8))]
    path = vao.write_patch(tmp_path / "models_x.vao-patch", records)
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["Config.ini", "Patch_v5.data"]
        assert z.read("Patch_v5.data") == vao.pack(records)
    assert np.array_equal(vao.read_patch(path)[0].values, records[0].values)


def test_values_are_stored_as_square_roots():
    assert vao.encode([0.0, 1.0]).tolist() == [51, 255]
    assert vao.decode(vao.encode([0.5]))[0] == pytest.approx(0.55, abs=0.02)


def test_patches_from_the_official_tool_repack_to_the_same_bytes():
    checked = 0
    for patch in sorted(GAME.glob("content/tracks/*/*.vao-patch")):
        with zipfile.ZipFile(patch) as z:
            for name in z.namelist():
                if name in ("Patch_v4.data", "Patch_v5.data") and z.getinfo(name).file_size < 5e6:
                    data = z.read(name)
                    assert vao.pack(vao.unpack(data)) == data
                    checked += 1
        if checked >= 5:
            break
    if not checked:
        pytest.skip("no installed patch to compare with")


def test_a_roof_darkens_what_is_under_it(tmp_path):
    pytest.importorskip("embreex")
    meshes = [
        sheet("1ROAD_open", 0, 0, 4),
        sheet("1ROAD_roofed", 0, 20, 24),
        sheet("roof", 1, 14, 30, flip=True, z=(-10, 14)),
        sheet("1WALL_hidden", 0, 40, 44, renderable=False),
        sheet("canopy", 3, 54, 70, "leaf", flip=True, z=(-10, 14)),
        sheet("1ROAD_shaded", 0, 60, 64),
    ]
    write_kn5(tmp_path / "t.kn5", model(*meshes))
    (tmp_path / "models_a.ini").write_text("[MODEL_0]\nFILE=t.kn5\nPOSITION=0,0,0\nROTATION=0,0,0\n")
    assert vao.stale(tmp_path) == ["models_a.vao-patch is missing"]
    records = vao.bake([vao.read_kn5(tmp_path / "t.kn5")], rays=32)
    vao.write_patch(tmp_path / "models_a.vao-patch", records)
    light = {r.name: vao.decode(r.values).mean() for r in vao.read_patch(tmp_path / "models_a.vao-patch")}
    assert "1WALL_hidden" not in light
    assert light["1ROAD_open"] > 0.95
    assert light["1ROAD_roofed"] < 0.3
    assert 0.5 < light["1ROAD_shaded"] < 0.85
    assert records[0].anchor == (0.0, 0.0, 0.0) and len(records[0].values) == 4
    assert vao.stale(tmp_path) == []
    write_kn5(tmp_path / "t.kn5", model(sheet("1ROAD_open", 0, 1, 4), *meshes[1:]))
    assert vao.stale(tmp_path) == ["models_a.vao-patch: t.kn5 1ROAD_open does not match"]
