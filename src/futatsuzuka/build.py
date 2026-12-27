import csv
import hashlib
import inspect
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import (
    closing,
    drawn,
    fetch,
    forecourt,
    forest,
    gorge,
    land,
    looks,
    paint,
    roadside,
    span,
    structures,
    survey,
    texture,
    traffic,
    verge,
    yard,
)
from .ailine import draped
from .fetch import store
from .grid import ORIGIN
from .junction import settled
from .kn5 import LIMIT, Material, Mesh
from .mesh import cut, inside_polygon, road_meshes, split_by_chunk, terrain, to_track
from .parts import merge
from .texture import dds

RINGS = ((12, 0.5), (35, 1.0), (90, 2.5), (140, 6.0), (300, 12.0), (1300, 25.0))
PLAIN = {"ksAmbient": 0.3, "ksDiffuse": 0.3, "ksSpecular": 0.02, "ksSpecularEXP": 8, "ksEmissive": 0, "ksAlphaRef": 0}
GRASSY = {**PLAIN, "ksAmbient": 0.26, "ksDiffuse": 0.24, "ksSpecular": 0}
NEAR = 45.0
JOINT = 2.0
SKIRT = 0.3
LINE = 0.15
LIFT = 0.015
NO_LINES = 14.0
MOUTH = {"north": 16.0, "south": 8.0}
APART = 0.5


def stripe(name, line, road, material, origin, width=LINE, chunk=200, floor=None):
    way = np.gradient(line, axis=0)
    way /= np.hypot(*way.T)[:, None]
    side = np.c_[-way[:, 1], way[:, 0]] * width / 2
    rows = np.stack([to_track(np.c_[line + k * side, np.zeros(len(line))], origin) for k in (-1, 0, 1)], 1)
    for k in range(3):
        level = draped(road, origin, rows[:, k])
        exact = floor.sample(rows[:, k, 0] + origin[0], origin[1] - rows[:, k, 2]) if floor else level
        rows[:, k, 1] = np.where(np.isfinite(level), exact, np.nan) + LIFT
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


def markings(road, lines, dividers, origin, floor=None):
    out = []
    centre = lines["centre"]
    s = road.s[cKDTree(road.centre).query(centre)[1]]
    edges = [row for row in dividers if row[2] in ("left", "right")]
    dividers = [row for row in dividers if row[2] not in ("left", "right")]
    way = np.gradient(centre, axis=0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
    for k, (start, end, style, colour) in enumerate(dividers):
        mine = (s >= start) & (s <= end)
        for j, shift in enumerate((-APART / 2, APART / 2) if style == "double" else (0.0,)):
            out += stripe(f"LINE_C{k}{j}", (centre + side * shift)[mine][::2], road, colour, origin, floor=floor)
    for k, (start, end, name, colour) in enumerate(edges):
        out += stripe(f"LINE_{name}{k}", lines[name][(s >= start) & (s <= end)][::2], road, colour, origin, floor=floor)
    for name in ("left", "right") if not edges else ():
        out += stripe(f"LINE_{name}", lines[name][s > NO_LINES][::2], road, "white", origin, floor=floor)
    return out


def under_joint(corners, outlines, shapes, reach=JOINT):
    if not len(outlines) or not len(shapes):
        return np.zeros(len(corners), bool)
    rim = cKDTree(np.concatenate([land.ringed(shape, 0.2) for shape in shapes]))
    out = rim.query(corners.mean(1), distance_upper_bound=reach + 1, workers=-1)[0] < reach
    near = np.flatnonzero(out)
    flat = corners[near].reshape(-1, 2)
    covered = np.any([inside_polygon(flat, o) for o in outlines], axis=0).reshape(-1, 3).all(1)
    out[near] = False
    near = near[covered]
    flat = corners[near].reshape(-1, 2)
    touching = np.any([inside_polygon(flat, s) | (rim_of(s).query(flat, distance_upper_bound=0.1, workers=-1)[0] < 0.01) for s in shapes], axis=0)
    out[near] = touching.reshape(-1, 3).any(1)
    return out


def skirt(points, tris):
    edges = np.sort(np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 1)
    kinds, count = np.unique(edges, axis=0, return_counts=True)
    a, b = kinds[count == 1].T
    n = len(a)
    drop = np.array([0, SKIRT, 0])
    p = np.r_[points[a], points[b], points[b] - drop, points[a] - drop]
    k = np.arange(n)
    one = np.r_[np.c_[k, n + k, 2 * n + k], np.c_[k, 2 * n + k, 3 * n + k]]
    return p, np.r_[one, one[:, ::-1]], np.r_[a, b, b, a]


def hem(points, tris, rings, reach=1.2, deep=1.2, over=None, high=2.2):
    name = np.unique(np.round(points * 200).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    ends = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    order, count = np.unique(np.sort(name[ends], 1), axis=0, return_inverse=True, return_counts=True)[1:]
    ends = ends[(count == 1)[order.ravel()] & (name[ends[:, 0]] != name[ends[:, 1]])]
    middle = points[ends].mean(1)[:, :2]
    beside = [cKDTree(land.ringed(ring, 0.1)).query(middle, distance_upper_bound=reach)[0] < reach for ring in rings]
    a, b = ends[np.any(beside, axis=0)].T
    n, drop, top = len(a), np.array([0, 0, deep]), points.copy()
    if over is not None:
        rise = over.sample(points[:, 0], points[:, 1]) - 0.05 - points[:, 2]
        top[:, 2] += np.where((rise > 0) & (rise < high), rise, 0)
    k = np.arange(n)
    one = np.r_[np.c_[k, n + k, 2 * n + k], np.c_[k, 2 * n + k, 3 * n + k]]
    return np.r_[top[a], top[b], points[b] - drop, points[a] - drop], np.r_[one, one[:, ::-1]]


def rim_of(shape):
    return cKDTree(land.ringed(shape, 0.05))


def at_mouth(road, spots):
    s = road.s[cKDTree(road.centre).query(spots)[1]]
    return (s < MOUTH["north"]) | (s > road.s[-1] - MOUTH["south"])


def tapers(road, shapes, long=3.0, wide=0.5):
    out = []
    for begin, turn in ((MOUTH["north"], -1), (road.s[-1] - MOUTH["south"], 1)):
        gone = np.r_[-1.0, np.linspace(0, long, 7)]
        s = begin + turn * gone
        for edge in (road.left, road.right):
            foot, middle = (np.stack([np.interp(s, road.s, line[:, k]) for k in (0, 1)], -1) for line in (edge, road.centre))
            away = foot - middle
            away /= np.hypot(*away.T)[:, None]
            line = foot + away * (np.maximum(gone, 0) / long * wide)[:, None]
            first, last = (np.any([inside_polygon(spot[None], shape)[0] for shape in shapes]) for spot in (foot[1] + away[1] * 0.05, foot[-1] + away[-1] * wide))
            if first and not last:
                out.append(np.concatenate([line, (foot + away * (wide + 0.1))[::-1]]))
    return out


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


def relief(dem, key, around=1.5):
    low = np.array(key) * paint.STRIDE - paint.MARGIN - around
    high = low + paint.EXTENT + 2 * around
    (top, bottom), (first, last) = dem.index([low[0], high[0]], [high[1], low[1]])
    rows, cols = (slice(max(int(a), 0), max(int(b) + 2, 0)) for a, b in ((top, bottom), (first, last)))
    return hashlib.sha256(np.ascontiguousarray(dem.array[rows, cols]).tobytes()).hexdigest()[:12]


def by_tile(points, tris):
    kinds, group = np.unique(paint.tile_keys(points[tris].mean(1)), axis=0, return_inverse=True)
    for g, used, t in split_by_chunk(points, tris, group.ravel()):
        yield tuple(int(v) for v in kinds[g]), used, t


def raised(normal, share=0.9):
    lean = 1 - np.clip((normal[:, 1:2] - 0.35) / 0.45, 0, 1)
    out = normal + lean * share * np.array([0.0, 1.0, 0.0])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def lit(spot, tris, mine):
    return Mesh("x", spot, spot[:, [0, 2]], tris[mine], "x").normals()


def ground(road, lines, dividers, dem, shapes, surface, cache, origin=ORIGIN, whole_dem=None, others=(), rings=(), ditches=(), side=None, everywhere=False, area=land.HOME, faces=(), below=(), brooks=()):
    lanes = land.lanes(others, whole_dem or dem, origin, mouths=shapes) if len(others) else []
    outlines = [land.outline(kind, knots, origin) for _, kind, knots in others]
    fine = np.concatenate([land.ringed(ring, 2.0) for ring in [*outlines, *rings]] + list(brooks)) if outlines or len(rings) or len(brooks) else None
    points, tris = terrain(whole_dem or dem, road, rings=RINGS, pads=[{"polygon": shape, "z": None} for shape in [*shapes, *outlines, *(side.rings if side else [])]], shelves=[shelf for line, wide in ditches for shelf in [*yard.shelves(line, wide, dem, origin), *yard.collar(line, wide, dem, origin, others=outlines)]], fine=fine)
    soil = [] if everywhere else tapers(road, shapes)
    points, tris = cut(points, tris, [*shapes, *outlines, *soil, *(side.rings if side else [])])
    if side:
        points, tris = side.only(points, tris)
    for ring, _ in below:
        points, tris = cut(points, tris, [ring])
        middle = points[:, :2][tris].mean(1)
        tris = tris[~inside_polygon(middle, ring) | gorge.within(middle, [*shapes, *outlines])]
    points = settled(points, road, whole_dem or dem, shapes)
    for line, wide in ditches:
        points = yard.dug(points, line, wide, dem, origin)
    bed = points.copy()
    if lanes:
        cover = drawn.Floor(lanes, None, origin)
        points = land.sunk(points, outlines, cover, shapes)
        for line, wide in ditches:
            points = yard.dug(points, line, wide, dem, origin, brim=False)
        bed = land.bedded(points, outlines, cover, shapes) if len(shapes) else points
        points, bed = (land.lowered(some, faces, whole_dem or dem) for some in (points, bed))
    low = len(points)
    points, tris = gorge.patched(points, tris, [more for _, more in below])
    bed = np.concatenate([bed, points[low:]])
    middle = points[:, :2][tris].mean(1)
    paved = np.any([inside_polygon(middle, shape) for shape in shapes], axis=0) & (everywhere | at_mouth(road, middle))
    for wedge in soil:
        paved &= ~inside_polygon(middle, wedge)
    hidden = under_joint(points[:, :2][tris], outlines, shapes)
    near = (cKDTree(road.centre).query(middle)[0] < NEAR) & ~hidden
    spot, soil_spot = to_track(points, origin), to_track(bed, origin)
    top, soft = lit(spot, tris, paved), raised(lit(soil_spot, tris, ~paved))
    jobs, meshes = {}, []
    for mesh in road_meshes(road, origin, length=100):
        world = np.c_[mesh.points[:, 0] + origin[0], origin[1] - mesh.points[:, 2], mesh.points[:, 1]]
        for key, used, tri in by_tile(world, mesh.triangles):
            jobs[key] = True
            meshes.append(Mesh(f"1ROAD_{len(meshes):03d}", mesh.points[used], paint.tile_uv(world[used], key), tri, f"road_{key[0]}_{key[1]}", normal=mesh.normals()[used]))
    for name, look, mine, high, normal in (("1ROAD_J", "road", paved, spot, top), ("1GROUND", "ground", near & ~paved, soil_spot, soft)):
        for key, used, tri in by_tile(points, tris[mine]):
            jobs[key] = jobs.get(key, False) or look == "road"
            meshes.append(Mesh(f"{name}_{len(meshes):03d}", high[used], paint.tile_uv(points[used], key), tri, f"{look}_{key[0]}_{key[1]}", normal=normal[used]))
    far = ~near & ~paved & ~hidden
    sheets = land.sheet_of(middle[far], origin, area)
    for number, used, tri in split_by_chunk(points, tris[far], sheets[:, 0] * 100 + sheets[:, 1]):
        key = divmod(number, 100)
        meshes.append(Mesh(f"1GROUND_{len(meshes):03d}", soil_spot[used], land.sheet_uv(points[used], key, origin, area), tri, f"land_{key[0]}_{key[1]}", normal=soft[used]))
    meshes += markings(road, lines, dividers, origin, drawn.Floor(meshes, None, origin))
    for number, (key, used, tri) in enumerate(by_tile(points, tris[paved])):
        hung, flap, source = skirt(spot[used], tri)
        meshes.append(Mesh(f"SKIRT_J_{number:03d}", hung, paint.tile_uv(points[used], key)[source], flap, f"road_{key[0]}_{key[1]}", normal=np.tile([0.0, 1.0, 0.0], (len(hung), 1))))
    if below:
        hung, flap = hem(bed, tris[near & ~paved], [ring for ring, _ in below], over=dem)
        for number, (key, used, tri) in enumerate(by_tile(hung, flap)):
            jobs[key] = jobs.get(key, False)
            meshes.append(Mesh(f"SKIRT_G_{number:03d}", to_track(hung[used], origin), paint.tile_uv(hung[used], key), tri, f"ground_{key[0]}_{key[1]}", normal=np.tile([0.0, 1.0, 0.0], (len(used), 1))))
    materials = [Material(name, "ksPerPixel", GRASSY, {"txDiffuse": f"{name}.dds"}) for name in sorted({m.material for m in meshes if m.material.startswith("land_")})]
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
    work = [(key, on_road, folder / f"{stamp}_{relief(dem, key)}_{key[0]}_{key[1]}_{int(on_road)}.pkl") for key, on_road in jobs.items()]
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
CUTOUT = {"conifer": 0.45, "leafy": 0.45, "far_conifer": 0.45, "far_leafy": 0.45, "far_stand": 0.45, "net": 0.35, "net_white": 0.35, "net_black": 0.35, "net_birds": 0.45, "navi": 0.4, "spray_gold": 0.45, "spray_dark": 0.45, "spray": 0.45, "spray_azalea": 0.45, "spray_fresh": 0.45, "spray_bamboo": 0.4, "shrub": 0.45, "creeper": 0.45, "tuft": 0.4, "white": 0.4, "yellow": 0.4}
SEEN = {"spray": 130.0, "spray_azalea": 130.0, "spray_fresh": 130.0, "spray_bamboo": 170.0, "spray_gold": 130.0, "spray_dark": 130.0, "bolt": 60.0, "tuft": 70.0, "pole_parts": 85.0, "car_cover": 160.0, "car_cover_silver": 160.0, "fence_parts": 50.0, "sash_dark": 200.0, "grille": 120.0, "fine_dark": 90.0, "fine_white": 90.0, "fine_steel": 90.0, "antenna": 160.0, "bottle": 140.0, "sash_white": 220.0, "shrub": 220.0, "bracket": 220.0} | {f"pipe_{tone}": 260.0 for tone in ("white", "green", "forest", "sage", "teal", "navy", "sky", "mint")}
FROM = {"arm": 85.0}
GROUP = {"pole_parts": 1, "arm": 1, "fence_parts": 12000}
SAME = {"fine_dark": "sash_dark", "fine_white": "trim_white", "fine_steel": "steel", "antenna": "steel", "arm": "steel", "bush_core": "hedge", "post_white": "beam_white", "pole_white": "beam_white"}
FLAT = ("wire", "tuft", "window_glow", "fence_parts", "navi", "white", "yellow", "manhole", "flag", "road_red", "road_worn", "road_green", "road_pale", "planting", "bolt", "fine_dark", "fine_white", "fine_steel", "sash_dark", "sash_white", "grille", "bottle", "antenna")
PAINT = ("white", "yellow")


def material(name):
    picture = {"txDiffuse": f"{name}.dds"}
    if name in ("spray", "spray_azalea", "spray_fresh", "spray_bamboo", "spray_gold", "spray_dark", "shrub", "creeper", "tuft", "conifer", "leafy", "far_conifer", "far_leafy", "far_stand"):
        return Material(name, "ksTree", {**LEAFY, "ksAlphaRef": CUTOUT[name]}, picture, alpha_test=True)
    if name in ("net", "net_white", "net_black", "net_birds", "navi"):
        return Material(name, "ksPerPixelAT", {**PLAIN, "ksAlphaRef": CUTOUT[name]}, picture, alpha_test=True)
    if name == "mirror":
        values = {**PLAIN, "ksSpecular": 0.6, "ksSpecularEXP": 200, "fresnelC": 0.75, "fresnelEXP": 1, "fresnelMaxLevel": 0.9, "isAdditive": 0}
        return Material(name, "ksPerPixelReflection", values, picture)
    if name == "water":
        values = {**PLAIN, "ksAmbient": 0.3, "ksDiffuse": 0.2, "ksSpecular": 0.5, "ksSpecularEXP": 180, "fresnelC": 0.06, "fresnelEXP": 4, "fresnelMaxLevel": 0.7, "isAdditive": 0}
        return Material(name, "ksPerPixelReflection", values, picture)
    if name == "window_pane":
        values = {**PLAIN, "ksSpecular": 0.3, "ksSpecularEXP": 120, "fresnelC": 0.08, "fresnelEXP": 4, "fresnelMaxLevel": 0.45, "isAdditive": 1}
        return Material(name, "ksPerPixelReflection", values, picture)
    if found := traffic.lamp(name):
        _, side, lens = found
        values = PLAIN if lens in traffic.FIRST[side] else {**PLAIN, "ksAmbient": 0.03, "ksDiffuse": 0.03}
        return Material(name, "ksPerPixel", values, {"txDiffuse": f"{traffic.PICTURE[lens]}.dds"})
    if name.startswith(("signal_", "walk_")):
        return Material(name, "ksPerPixel", PLAIN, picture)
    if name in ("canopy", "meadow"):
        return Material(name, "ksPerPixel", GRASSY, picture)
    if name.startswith("bark_"):
        return Material(name, "ksPerPixel", {**PLAIN, "ksAmbient": 0.25, "ksDiffuse": 0.25, "ksSpecular": 0}, picture)
    if name in ("kerb_walk", "kerb_orange", "pipe_white", "pipe_green", "pipe_forest", "pipe_sage", "pipe_teal", "pipe_navy", "pipe_sky", "pipe_mint", "signal_white", "bracket", "panel_hole", "bed_block"):
        return Material(name, "ksPerPixel", {**PLAIN, **(SHINY if name not in ("kerb_walk", "kerb_orange", "bed_block") else {}), "ksAmbient": 0.55, "ksDiffuse": 0.26}, picture)
    if name in ("lane", "walk_tar"):
        return Material(name, "ksPerPixel", {**PLAIN, "ksAmbient": 0.35, "ksDiffuse": 0.35, "ksSpecular": 0}, picture)
    if name in ("road_red", "road_worn", "road_green", "road_pale"):
        return Material(name, "ksPerPixel", {**PLAIN, "ksSpecular": 0}, picture)
    if name == "gas_ceiling":
        return Material(name, "ksPerPixel", {**PLAIN, "ksAmbient": 0.75, "ksSpecular": 0}, picture)
    values = {**PLAIN, **(SHINY if name in ("rail", "steel", "beam_white", "case_white", "panel_white", "pipe_white", "pipe_green", "pipe_forest", "pipe_sage", "pipe_teal", "pipe_navy", "pipe_sky", "pipe_mint", "band_orange", "orange", "pole_parts", "fence_parts") or name.startswith("sign") else {})}
    return Material(name, "ksPerPixel", {**LEAFY, "ksDiffuse": 0.16} if name in ("hedge", "azalea") else values, picture)


def fences(road, rows, things, dem, origin=ORIGIN):
    out = [structures.grounded(structures.evened(thing.points, 0.5), dem, origin)[:, [0, 2]] for thing in things if thing.kind in ("net", "rail", "gate", "retaining", "masonry", "closure", "chain", "ditch", "mound", "pipes", "pickets", "garden", "bed")]
    for thing in things:
        if thing.kind in ("retaining", "masonry"):
            foot = structures.evened(thing.points, 0.5)
            way = structures.hardware.unit(np.gradient(foot[:, :2], axis=0))
            out += [to_track(np.c_[foot[:, :2] + np.c_[-way[:, 1], way[:, 0]] * k, np.zeros(len(foot))], origin)[:, [0, 2]] for k in (-2.4, -1.2, 1.2, 2.4, *((-4.8, -3.6, 3.6, 4.8) if thing.kind == "masonry" else ()))]
    for row in rows:
        if row.kind in ("fence", "tallnet", "rail", "sheet"):
            s, offset = roadside.spread(row, 0.5)
            at, _, z = roadside.beside(road, row.side, s, offset + (roadside.BEHIND if row.kind == "fence" else 0))
            out.append(to_track(np.c_[at, z], origin)[:, [0, 2]])
        elif row.kind == "hedge":
            s = np.arange(row.start, row.end + 0.5, 0.5)
            for offset in row.offsets:
                at, _, z = roadside.beside(road, row.side, s, np.full(len(s), offset))
                out.append(to_track(np.c_[at, z], origin)[:, [0, 2]])
    return np.concatenate(out)


def masts(road, rows, things, dem, origin=ORIGIN):
    feet = [roadside.stand(road, row, dem, origin)[0] for row in roadside.beside_fence(rows) if row.kind in ("pole", "mirror", "sign")]
    feet += [structures.grounded(thing.points[:1], dem, origin)[0] for thing in things if thing.kind in ("pole", "signal", "walk", "column", "tower", "busstop")]
    return np.reshape(feet, (-1, 3))[:, [0, 2]]


def under(road, rows, dem, origin, marks=(), surface=()):
    out = []
    for key, parts in verge.lying(road, rows, dem, origin).items():
        out += merge(f"1{key}", "rail", parts, renderable=False, shadows=False)
    for key, parts in verge.bumps(road, marks, surface, dem, origin).items():
        out += merge(f"1{key}", "rail", parts, renderable=False, shadows=False) if parts else []
    return out


def enclosed(road, shapes, dem, origin, more=()):
    return merge("1WALL_RIM", "rail", closing.enclosure(road, shapes, dem, origin, more), renderable=False, shadows=False)


def holed(parts, holes):
    for hole in holes:
        parts = [land.carved(part, hole) for part in parts]
    return [part for part in parts if len(part[3])]


def furnished(road, rows, things, marks, dem, shapes, origin=ORIGIN, kit=None, surface=(), linked=(), rim=True, clear=()):
    rows = roadside.beside_fence(rows)
    made, hits = roadside.gathered(road, [row for row in rows if row.kind not in verge.MAKERS], dem, origin, kit)
    others = structures.gathered(things, dem, origin, kit), verge.gathered(road, [row for row in rows if row.kind in verge.MAKERS], dem, origin), (verge.painted(road, marks, dem, origin), [])
    for more, walls in others:
        for name, group in more.items():
            made.setdefault(name, []).extend(group)
        hits += walls
    holes = [ring - origin for ring in clear]
    for name in ("gas_slab", "sign_gas_in"):
        if name in made:
            made[name] = holed(made[name], holes)
    joints = span.joints(things, dem, origin)
    walks = span.floors(things) + [part for name, parts in joints.items() if name != "wall_concrete" for part in parts] + [part for thing in things if thing.kind == "apron" for part in holed(forecourt.treads([thing], dem, origin), holes if thing.style in ("gas_slab", "gas_in") else [])]
    for name, parts in joints.items():
        made.setdefault(name, []).extend(parts)
    made["tuft"] = roadside.tufts(road, rows, dem, [*shapes, *clear, *(yard.outline(thing.points, thing.high, 0.3) + origin for thing in things if thing.kind == "ditch")], origin)
    meshes = []
    for name in sorted(made):
        shadows = name not in FLAT
        near = FROM.get(name, 0.0) if kit else 0.0
        meshes += merge(f"OBJ_{name}", SAME.get(name, name), made[name], GROUP.get(name, LIMIT), shadows=shadows, lod_in=near, lod_out=SEEN.get(name, 0.0))
    return [material(name) for name in sorted({SAME.get(name, name) for name in made} - set(PAINT))], meshes + merge("1WALL_SIDE", "rail", hits, renderable=False, shadows=False) + (merge("1ROAD_DECK", "rail", walks, renderable=False, shadows=False) if walks else []) + under(road, rows, dem, origin, marks, surface) + (enclosed(road, [*shapes, *(shape for _, theirs in linked for shape in theirs)], dem if rim is True else rim, origin, [one for one, _ in linked]) if rim is not False and len(shapes) else [])


HELD = {"wall": 1.2, "frame": 0.6, "sheet": 1.2}
BARE = 3.3
CLOSE = np.array([[0, -700], [0, 0], [0, 700], [-740, 100], [-1100, 600], [-1450, 1390], [300, 1500], [-400, 1600]], float)


PAVED = {"lane": ("1ROAD_SIDE", "lane"), "gravel": ("1ROAD_GRAVEL", "gravel"), "yard_concrete": ("1ROAD_CONCRETE", "yard_concrete"), "soil": ("1ROAD_SOIL", "soil"), "walkway": ("1ROAD_WALK", "lane"), "brickwalk": ("1ROAD_BRICK", "brick_walk"), "plainwalk": ("1ROAD_PLAIN", "walk_plain"), "bricktop": ("1ROAD_BRICKTOP", "walk_brick"), "tartop": ("1ROAD_PLAINTAR", "walk_tar"), "greytop": ("1ROAD_GREYTOP", "walk_grey"), "kerb": ("1KERB_WALK", "kerb_walk"), "skirt": ("SKIRT_LOT", "lane")}


def sheets_of(rows, dem, origin, floor, shapes, road=None):
    return [mesh for name, parts in land.paved(rows, dem, origin, floor, shapes, road=road).items() for mesh in merge(*PAVED.get(name, (f"LINE_SIDE_{name}", name)), parts, shadows=False)]


def scenery(road, dem, shapes, side_roads, rings, cache, rows=(), origin=ORIGIN, floor=None, buildings=(), poles=(), lines=(), sheets=fetch.ON_ROAD, area=land.HOME, far=True, beyond=None, trees=None, seen=False, laid=None, paved=None):
    held = [(row.side, row.start, row.end, max(row.offsets) + HELD[row.kind]) for row in rows if row.kind in HELD]
    bare = [(row.side, row.start, row.end, BARE if row.kind == "frame" else max(row.offsets) + HELD[row.kind]) for row in rows if row.kind in HELD]
    lanes = [land.outline(kind, knots, origin) for _, kind, knots in side_roads if kind != "plain"]
    photo = survey.Photo(Path(cache) / "ortho")
    meshes, trunks, count = forest.built(road, [*shapes, *lanes], rings, cache, photo, dem, origin, held, floor, buildings, poles, lines, bare, sheets, area, trees, seen)
    meshes += paved if paved is not None else sheets_of(side_roads, laid or dem, origin, floor, shapes, road)
    meshes += land.outer(cache, origin, ground=beyond, close=CLOSE, wood=True) if far else []
    walls = [structures.post(foot, max(2 * thick, 0.25), 2.5) for foot, thick in trunks]
    meshes += merge("1WALL_TREE", "bark_leafy", walls, renderable=False, shadows=False)
    names = {m.material for m in meshes} - set(PAINT)
    print("木 {trees} 本（近く {near}、針葉樹 {conifer}）、低い木 {shrubs}".format(**count))
    return [material(name) for name in sorted(names)], meshes


def aerial(cache, area=land.HOME):
    code = inspect.getsource(land) + repr(sorted(file.name for file in (Path(cache) / "ortho").glob("*.zip")))
    path = Path(cache) / "tiles" / f"land_{hashlib.sha256((code + repr(area)).encode()).hexdigest()[:20]}.pkl"
    if not path.exists():
        images = land.pictures(survey.Photo(Path(cache) / "ortho"), area=area)
        with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            made = dict(zip((f"{name}.dds" for name in images), pool.map(dds, images.values()), strict=True))
        store(path, lambda file: pickle.dump(made, file))
    return pickle.loads(path.read_bytes())


PAINTERS = (looks, looks.footpath, looks.forecourt, looks.forecourt.lumber, looks.dwellings, looks.dwellings.dwelling, looks.pavement, looks.metalpaint, looks.signboards, looks.signboards.fittings, looks.signboards.corners, looks.fx, looks.shop, looks.shop.interior, looks.station, looks.premises, looks.plant, looks.premium, looks.crossroads, looks.wayside_d, looks.wayside_e, looks.signboards.wayside_f, looks.wayside_g, texture)


def textures(cache):
    code = "".join(inspect.getsource(part) for part in PAINTERS) + repr(CUTOUT)
    path = Path(cache) / "tiles" / f"looks_{hashlib.sha256(code.encode()).hexdigest()[:20]}.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        images = looks.pictures(cache)
        if odd := {name: image.size for name, image in images.items() if any(side & (side - 1) for side in image.size)}:
            raise ValueError(f"these pictures need sides that are powers of two: {odd}")
        with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            made = dict(zip((f"{name}.dds" for name in images), pool.map(dds, images.values(), map(CUTOUT.get, images)), strict=True))
        part.write_bytes(pickle.dumps(made))
        part.replace(path)
    return pickle.loads(path.read_bytes())
