import csv

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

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
MOUTH = {"north": 16.0, "south": 8.0}
APART = 0.5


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


def load_dividers(path):
    with open(path, encoding="utf-8", newline="") as file:
        return [(float(r["start"]), float(r["end"]), r["style"], r["colour"]) for r in csv.DictReader(file)]


def markings(road, lines, dividers, origin):
    out = []
    centre = lines["centre"]
    s = road.s[cKDTree(road.centre).query(centre)[1]]
    way = np.gradient(centre, axis=0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
    for k, (start, end, style, colour) in enumerate(dividers):
        mine = (s >= start) & (s <= end)
        for j, shift in enumerate((-APART / 2, APART / 2) if style == "double" else (0.0,)):
            out += stripe(f"LINE_C{k}{j}", (centre + side * shift)[mine][::5], road, colour, origin)
    for name in ("left", "right"):
        out += stripe(f"LINE_{name}", lines[name][s > NO_LINES][::5], road, "white", origin)
    return out


def at_mouth(road, spots):
    s = road.s[cKDTree(road.centre).query(spots)[1]]
    return (s < MOUTH["north"]) | (s > road.s[-1] - MOUTH["south"])


def ground(road, lines, dividers, dem, shapes, origin=ORIGIN):
    points, tris = terrain(dem, road, rings=RINGS, pads=[{"polygon": shape, "z": None} for shape in shapes])
    points = settled(points, road, dem, shapes)
    middle = points[:, :2][tris].mean(1)
    paved = np.any([inside_polygon(middle, shape) for shape in shapes], axis=0)
    paved &= at_mouth(road, middle)
    spot = to_track(points, origin)
    meshes = road_meshes(road, origin)
    for name, material, mine in (("1ROAD_J", "asphalt", paved), ("1GROUND", "grass", ~paved)):
        cell = np.floor((middle[mine] - middle.min(0)) / CHUNK).astype(int)
        for k, (_, used, tri) in enumerate(split_by_chunk(points, tris[mine], cell[:, 0] * 1000 + cell[:, 1])):
            meshes.append(Mesh(f"{name}_{k:03d}", spot[used], spot[used][:, [0, 2]] / 4, tri, material))
    meshes += markings(road, lines, dividers, origin)
    materials = [Material(n, "ksPerPixel", dict(PLAIN), {"txDiffuse": f"{n}.dds"}) for n in ("asphalt", "grass", "yellow", "white")]
    textures = {
        "asphalt.dds": speckled((92, 92, 94), 7, 1),
        "grass.dds": speckled((74, 92, 48), 12, 2),
        "yellow.dds": speckled((205, 150, 60), 4, 3, 64),
        "white.dds": speckled((215, 215, 210), 4, 4, 64),
    }
    return materials, meshes, textures
