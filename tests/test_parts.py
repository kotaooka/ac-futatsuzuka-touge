import numpy as np

from futatsuzuka.kn5 import Mesh
from futatsuzuka.parts import tiled


def ribbon(name, length, **options):
    x = np.arange(0, length + 0.1, 0.1)
    p = np.stack([np.c_[x, 0 * x, 0 * x], np.c_[x, 0 * x + 1, 0 * x]], 1).reshape(-1, 3)
    i = np.arange(len(x) - 1)[:, None] * 2
    t = np.concatenate([i + [0, 1, 2], i + [1, 3, 2]])
    return Mesh(name, p, p[:, :2], t, "rail", normal=np.tile([0.0, 0, 1], (len(p), 1)), **options)


def corners(meshes):
    return sorted(map(tuple, np.concatenate([np.c_[m.points, m.uv, m.normal][m.triangles].reshape(-1, 24) for m in meshes]).round(6).tolist()))


def test_a_long_mesh_is_split_so_that_what_is_out_of_view_can_be_skipped():
    long = ribbon("OBJ_rail_000", 600.0, shadows=False, lod_out=130.0)
    made = tiled([long])
    assert len(made) > 5 and max(np.ptp(m.points[:, 0]) for m in made) < 61
    assert corners(made) == corners([long])
    assert len({m.name for m in made}) == len(made) and all(m.name.startswith("OBJ_rail_000_") for m in made)
    assert all(m.lod_out == 130.0 and not m.shadows and m.material == "rail" for m in made)


def test_short_meshes_and_the_ground_and_walls_are_left_as_they_are():
    others = [ribbon("OBJ_rail_000", 90.0), ribbon("1WALL_SIDE_000", 600.0, renderable=False), ribbon("1ROAD_000", 600.0)]
    made = tiled(others)
    assert len(made) == 3 and all(a is b for a, b in zip(made, others, strict=True))
