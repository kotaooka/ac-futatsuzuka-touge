import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .ailine import draped
from .grid import ORIGIN
from .junction import settled
from .kn5 import Material, Mesh
from .mesh import inside_polygon, road_meshes, split_by_chunk, terrain, to_track
from .texture import dds

RINGS = ((12, 0.5), (35, 1.0), (90, 2.5), (140, 8.0))
PLAIN = {"ksAmbient": 0.3, "ksDiffuse": 0.3, "ksSpecular": 0.02, "ksSpecularEXP": 8, "ksEmissive": 0, "ksAlphaRef": 0}
CHUNK = 120.0
LINE = 0.15
LIFT = 0.012
NO_LINES = 14.0


def speckled(colour, spread, seed, size=512):
    rng = np.random.default_rng(seed)
    noise = sum(gaussian_filter(rng.normal(size=(size, size)), k, mode="wrap") * k for k in (0.7, 3, 12))
    noise = noise / noise.std() * spread
    return dds(Image.fromarray((np.array(colour) + noise[..., None]).clip(0, 255).astype(np.uint8)))


def stripe(name, line, road, material, origin, width=LINE, chunk=200):
    way = np.gradient(line, axis=0)
    way /= np.hypot(*way.T)[:, None]
    side = np.c_[-way[:, 1], way[:, 0]] * width / 2
    rows = np.stack([to_track(np.c_[line + k * side, np.zeros(len(line))], origin) for k in (-1, 0, 1)], 1)
    for k in range(3):
        rows[:, k, 1] = draped(road, origin, rows[:, k]) + LIFT
    rows = rows[np.isfinite(rows[..., 1]).all(1)]
    out = []
    for c, a in enumerate(range(0, len(rows) - 1, chunk)):
        part = rows[a : a + chunk + 1]
        i = np.arange(len(part) * 3).reshape(-1, 3)
        q = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        tri = np.concatenate([np.stack([q[0], q[1], q[2]], -1).reshape(-1, 3), np.stack([q[0], q[2], q[3]], -1).reshape(-1, 3)])
        uv = np.stack(np.meshgrid([0, 0.5, 1], np.arange(len(part))), -1).reshape(-1, 2)
        made = Mesh(f"{name}_{c:03d}", part.reshape(-1, 3), uv, tri, material, shadows=False)
        if made.normals()[:, 1].mean() < 0:
            made.triangles = tri[:, ::-1]
        out.append(made)
    return out


def ground(road, paint, dem, shapes, origin=ORIGIN):
    points, tris = terrain(dem, road, rings=RINGS, pads=[{"polygon": shape, "z": None} for shape in shapes])
    points = settled(points, road, dem, shapes)
    middle = points[:, :2][tris].mean(1)
    paved = np.any([inside_polygon(middle, shape) for shape in shapes], axis=0)
    spot = to_track(points, origin)
    meshes = road_meshes(road, origin)
    for name, material, mine in (("1ROAD_J", "asphalt", paved), ("1GROUND", "grass", ~paved)):
        cell = np.floor((middle[mine] - middle.min(0)) / CHUNK).astype(int)
        for k, (_, used, tri) in enumerate(split_by_chunk(points, tris[mine], cell[:, 0] * 1000 + cell[:, 1])):
            meshes.append(Mesh(f"{name}_{k:03d}", spot[used], spot[used][:, [0, 2]] / 4, tri, material))
    across = (road.left - road.right) / road.width[:, None]
    shown = road.s > NO_LINES
    paint = paint[np.hypot(*(paint - road.centre[0]).T) > NO_LINES]
    lines = {"centre": (paint, "yellow"), "left": ((road.left - across * 0.3)[shown], "white"), "right": ((road.right + across * 0.3)[shown], "white")}
    for name, (line, material) in lines.items():
        meshes += stripe(f"LINE_{name}", line, road, material, origin)
    materials = [Material(n, "ksPerPixel", dict(PLAIN), {"txDiffuse": f"{n}.dds"}) for n in ("asphalt", "grass", "yellow", "white")]
    textures = {
        "asphalt.dds": speckled((92, 92, 94), 7, 1),
        "grass.dds": speckled((74, 92, 48), 12, 2),
        "yellow.dds": speckled((205, 150, 60), 4, 3, 64),
        "white.dds": speckled((215, 215, 210), 4, 4, 64),
    }
    return materials, meshes, textures
