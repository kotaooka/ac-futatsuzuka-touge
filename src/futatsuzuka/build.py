import csv
import hashlib
import inspect
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import looks, paint, roadside, texture
from .ailine import draped
from .grid import ORIGIN
from .junction import settled
from .kn5 import Material, Mesh
from .mesh import inside_polygon, road_meshes, split_by_chunk, terrain, to_track
from .parts import merge
from .texture import dds

RINGS = ((12, 0.5), (35, 1.0), (90, 2.5), (140, 8.0))
PLAIN = {"ksAmbient": 0.3, "ksDiffuse": 0.3, "ksSpecular": 0.02, "ksSpecularEXP": 8, "ksEmissive": 0, "ksAlphaRef": 0}
CHUNK = 120.0
NEAR = 45.0
LINE = 0.15
LIFT = 0.014
NO_LINES = 14.0
MOUTH = {"north": 16.0, "south": 8.0}
APART = 0.5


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
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(part[:, 1], axis=0), axis=1))]
        uv = np.stack(np.meshgrid([0, 0.5, 1], along / 1.6), -1).reshape(-1, 2)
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


def layered(metres, gain, relief=2.5):
    r, g, b, a = (1 / m for m in metres)
    return {
        **PLAIN, "multR": r, "multG": g, "multB": b, "multA": a, "magicMult": gain,
        "fresnelC": 0.0, "fresnelEXP": 5, "fresnelMaxLevel": 0.0, "tarmacSpecularMultiplier": 1, "detailNMMult": 1 / relief,
    }


_field = None


def _start(*field):
    global _field
    _field = paint.Field(*field)


def _tile(job):
    key, on_road, path = job
    if not path.exists():
        made = paint.paint(_field, np.array(key), pixels=2048 if on_road else 1024)
        names = ("road", "road_mask", "ground", "ground_mask") if on_road else ("ground", "ground_mask")
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(pickle.dumps({f"{n}_{key[0]}_{key[1]}.dds": dds(made[n]) for n in names}))
        part.replace(path)


def by_tile(points, tris):
    kinds, group = np.unique(paint.tile_keys(points[tris].mean(1)), axis=0, return_inverse=True)
    for g, used, t in split_by_chunk(points, tris, group.ravel()):
        yield tuple(int(v) for v in kinds[g]), used, t


def ground(road, lines, dividers, dem, shapes, surface, cache, origin=ORIGIN):
    points, tris = terrain(dem, road, rings=RINGS, pads=[{"polygon": shape, "z": None} for shape in shapes])
    points = settled(points, road, dem, shapes)
    middle = points[:, :2][tris].mean(1)
    paved = np.any([inside_polygon(middle, shape) for shape in shapes], axis=0) & at_mouth(road, middle)
    near = cKDTree(road.centre).query(middle)[0] < NEAR
    spot = to_track(points, origin)
    whole = Mesh("x", spot, spot[:, [0, 2]], tris, "x").normals()
    jobs, meshes = {}, []
    for mesh in road_meshes(road, origin, length=100):
        world = np.c_[mesh.points[:, 0] + origin[0], origin[1] - mesh.points[:, 2], mesh.points[:, 1]]
        for key, used, tri in by_tile(world, mesh.triangles):
            jobs[key] = True
            meshes.append(Mesh(f"1ROAD_{len(meshes):03d}", mesh.points[used], paint.tile_uv(world[used], key), tri, f"road_{key[0]}_{key[1]}", normal=mesh.normals()[used]))
    for name, look, mine in (("1ROAD_J", "road", paved), ("1GROUND", "ground", near & ~paved)):
        for key, used, tri in by_tile(points, tris[mine]):
            jobs[key] = jobs.get(key, False) or look == "road"
            meshes.append(Mesh(f"{name}_{len(meshes):03d}", spot[used], paint.tile_uv(points[used], key), tri, f"{look}_{key[0]}_{key[1]}", normal=whole[used]))
    far = ~near & ~paved
    cell = np.floor((middle[far] - middle.min(0)) / CHUNK).astype(int)
    for _, used, tri in split_by_chunk(points, tris[far], cell[:, 0] * 1000 + cell[:, 1]):
        meshes.append(Mesh(f"1GROUND_{len(meshes):03d}", spot[used], spot[used][:, [0, 2]] / 5, tri, "far", normal=whole[used]))
    meshes += markings(road, lines, dividers, origin)
    materials = [Material("far", "ksPerPixel", {**PLAIN, "ksAmbient": 0.24, "ksDiffuse": 0.24}, {"txDiffuse": "far.dds"})]
    lined = {**PLAIN, "ksAmbient": 0.35, "ksDiffuse": 0.35, "ksAlphaRef": 0.4}
    materials += [Material(n, "ksPerPixelAT", lined, {"txDiffuse": f"{n}.dds"}, alpha_test=True) for n in ("yellow", "white")]
    for key, on_road in jobs.items():
        tag = f"{key[0]}_{key[1]}"
        if on_road:
            materials.append(Material(f"road_{tag}", "ksMultilayer_fresnel_nm", layered((3.0, 3.0, 1.6, 1.2), 0.9, 3.0), {
                "txDiffuse": f"road_{tag}.dds", "txMask": f"road_mask_{tag}.dds", "txDetailR": "asphalt.dds", "txDetailG": "asphalt_old.dds",
                "txDetailB": "litter.dds", "txDetailA": "moss.dds", "txDetailNM": "asphalt_nm.dds"}))
        materials.append(Material(f"ground_{tag}", "ksMultilayer_fresnel_nm", layered((2.1, 1.7, 3.1, 2.4), 0.85), {
            "txDiffuse": f"ground_{tag}.dds", "txMask": f"ground_mask_{tag}.dds", "txDetailR": "litter.dds", "txDetailG": "grass.dds",
            "txDetailB": "rock.dds", "txDetailA": "soil.dds", "txDetailNM": "ground_nm.dds"}))
    field = road, dem, lines, surface, shapes
    stamp = hashlib.sha256((inspect.getsource(paint) + inspect.getsource(texture)).encode() + pickle.dumps((field[:1], field[2:]))).hexdigest()[:20]
    folder = Path(cache) / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    work = [(key, on_road, folder / f"{stamp}_{key[0]}_{key[1]}_{int(on_road)}.pkl") for key, on_road in jobs.items()]
    missing = [job for job in work if not job[2].exists()]
    if missing:
        with ProcessPoolExecutor(min(10, len(missing), os.cpu_count() or 1), initializer=_start, initargs=field) as pool:
            list(pool.map(_tile, missing))
    textures = {}
    for _, _, path in work:
        textures.update(pickle.loads(path.read_bytes()))
    return materials, meshes, textures


SHINY = {"ksSpecular": 0.15, "ksSpecularEXP": 30}
LEAFY = {**PLAIN, "ksAmbient": 0.26, "ksDiffuse": 0.2, "ksSpecular": 0}
CUTOUT = {"net": 0.35, "spray": 0.45, "tuft": 0.4, "white": 0.4, "yellow": 0.4}
SEEN = {"spray": 130.0, "tuft": 70.0}


def material(name):
    picture = {"txDiffuse": f"{name}.dds"}
    if name in ("spray", "tuft"):
        return Material(name, "ksTree", {**LEAFY, "ksAlphaRef": CUTOUT[name]}, picture, alpha_test=True)
    if name == "net":
        return Material(name, "ksPerPixelAT", {**PLAIN, "ksAlphaRef": CUTOUT[name]}, picture, alpha_test=True)
    if name == "mirror":
        values = {**PLAIN, "ksSpecular": 0.6, "ksSpecularEXP": 200, "fresnelC": 0.75, "fresnelEXP": 1, "fresnelMaxLevel": 0.9, "isAdditive": 0}
        return Material(name, "ksPerPixelReflection", values, picture)
    values = {**PLAIN, **(SHINY if name in ("rail", "steel", "orange") or name.startswith("sign") else {})}
    return Material(name, "ksPerPixel", {**LEAFY, "ksDiffuse": 0.16} if name == "hedge" else values, picture)


def furnished(road, rows, dem, shapes, origin=ORIGIN):
    made, hits = roadside.gathered(road, rows, dem, origin)
    made["tuft"] = roadside.tufts(road, rows, dem, shapes, origin)
    meshes = []
    for name in sorted(made):
        meshes += merge(f"OBJ_{name}", name, made[name], shadows=name not in ("wire", "tuft"), lod_out=SEEN.get(name, 0.0))
    return [material(name) for name in sorted(made)], meshes + merge("1WALL_SIDE", "rail", hits, renderable=False, shadows=False)


def textures(cache):
    code = "".join(inspect.getsource(part) for part in (looks, looks.metalpaint, texture)) + repr(CUTOUT)
    path = Path(cache) / "tiles" / f"looks_{hashlib.sha256(code.encode()).hexdigest()[:20]}.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(pickle.dumps({f"{name}.dds": dds(image, cutout=CUTOUT.get(name)) for name, image in looks.pictures(cache).items()}))
        part.replace(path)
    return pickle.loads(path.read_bytes())
