from dataclasses import replace

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, label, minimum
from scipy.spatial import cKDTree

from .drawn import Floor
from .grid import ORIGIN
from .kn5 import Mesh

LAID = ("1ROAD_SIDE", "1ROAD_GRAVEL", "1ROAD_CONCRETE", "1ROAD_PLAIN", "1ROAD_BRICK", "1ROAD_GREYTOP")
UNDER = ("1GROUND", "1ROAD_J")
YARD = ("1ROAD_SIDE", "1ROAD_J", "1ROAD_GRAVEL", "1ROAD_CONCRETE")
WALK = ("1ROAD_PLAIN", "1ROAD_BRICK", "1ROAD_GREYTOP", "1KERB")
BELOW = 0.012
FINE, LAP, NARROW, TIGHT, STEEP, LANE = 0.1, 0.12, 0.8, 0.35, 0.09, 4.0
SPOTS = np.array([[1, 1, 1], [3, 0, 0], [0, 3, 0], [0, 0, 3], [1.5, 1.5, 0], [0, 1.5, 1.5], [1.5, 0, 1.5]]) / 3
CLOSE, HOLE, REACH, BANK = 0.9, 11.0, 3.0, 0.45
BRIM = 0.12
ROUND = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) * BRIM


def cleared(meshes, clear=0.003, most=1.5):
    laid = [mesh for mesh in meshes if mesh.name.startswith(LAID)]
    if not laid:
        return meshes
    top, out = Floor(laid, None), []
    for mesh in meshes:
        if not mesh.name.startswith(UNDER):
            out.append(mesh)
            continue
        tris, points = np.asarray(mesh.triangles, int), np.asarray(mesh.points, float)
        rise = points[:, 1] - np.fmin.reduce([top.sample(points[:, 0] + ORIGIN[0] + x, ORIGIN[1] - points[:, 2] + y) for x, y in ROUND])
        high = np.isfinite(rise) & (rise > -BELOW) & (rise < most)
        spots = np.einsum("ij,tjk->tik", SPOTS, points[tris])
        away = (spots - spots[:, :1]) * [1, 0, 1]
        spots = spots + away / np.maximum(np.linalg.norm(away, axis=2, keepdims=True), 1e-9) * BRIM
        over = spots[..., 1] - top.sample(spots[..., 0] + ORIGIN[0], ORIGIN[1] - spots[..., 2])
        gone = np.isfinite(over).all(1) & (np.abs(over) < most).all(1) & (over > clear).any(1)
        if high.any() or gone.any():
            sunk = points.copy()
            sunk[high, 1] -= rise[high] + BELOW
            mesh = replace(mesh, points=sunk, normal=mesh.normals(), triangles=tris[~gone])
        if len(mesh.triangles):
            out.append(mesh)
    return out


def inked(meshes, low, cells):
    from PIL import Image, ImageDraw

    image = Image.new("1", (cells, cells))
    draw = ImageDraw.Draw(image)
    for mesh in meshes:
        flat = (mesh.points[:, [0, 2]] - low) / FINE
        for corner in flat[np.asarray(mesh.triangles, int)]:
            if (corner.max(0) >= 0).all() and (corner.min(0) < cells).all():
                draw.polygon(corner.ravel().tolist(), fill=1)
    return np.asarray(image)


def contoured(value, rows, columns):
    a, b, c, d = value[:-1, :-1], value[:-1, 1:], value[1:, 1:], value[1:, :-1]
    some = np.argwhere((a > 0) | (b > 0) | (c > 0) | (d > 0))
    out = []
    for i, k in some:
        for corners in (((i, k), (i + 1, k + 1), (i, k + 1)), ((i, k), (i + 1, k), (i + 1, k + 1))):
            ring = []
            for one, two in zip(corners, corners[1:] + corners[:1], strict=True):
                u, v = value[one], value[two]
                p, q = (np.array([columns[at[1]], rows[at[0]]]) for at in (one, two))
                if u > 0:
                    ring.append(p)
                if (u > 0) != (v > 0):
                    ring.append(p + (q - p) * u / (u - v))
            out += [[ring[0], ring[n], ring[n + 1]] for n in range(1, len(ring) - 1)]
    return np.array(out).reshape(-1, 3, 2)


def filled(low, size, sides, walks, others):
    margin = 1.5
    cells = round((size + 2 * margin) / FINE)
    corner = low - margin
    yard, walk = inked(sides, corner, cells), inked(walks, corner, cells)
    if not yard.any() or not walk.any():
        return None
    empty = ~(yard | walk | inked(others, corner, cells))
    (from_yard, at_yard), (from_walk, at_walk) = (distance_transform_edt(~some, sampling=FINE, return_indices=True) for some in (yard, walk))
    gap = NARROW - from_yard - from_walk
    group, count = label((gap > 0) & empty, np.ones((3, 3)))
    if not count:
        return None
    tight = np.r_[False, minimum(from_yard + from_walk, group, np.arange(1, count + 1)) < TIGHT]
    if not tight.any():
        return None
    around, (row, column) = distance_transform_edt(~tight[group], sampling=FINE, return_indices=True)
    group = group[row, column]
    value = np.where(around < LAP, np.maximum(gap, 0.01), np.minimum(gap, -0.01))
    middle = corner + (np.arange(cells)[:, None] + 0.5) * FINE
    inner = slice(round(margin / FINE), round((size + margin) / FINE) + 1)
    flat = contoured(value[inner, inner], middle[inner, 1], middle[inner, 0])
    if not len(flat):
        return None
    spots = flat.reshape(-1, 2)
    k, i = np.clip(((spots - corner) / FINE).astype(int), 0, cells - 1).T
    ends = [(np.c_[middle[at[1, i, k], 0], middle[at[0, i, k], 1]], away[i, k]) for at, away in ((at_yard, from_yard), (at_walk, from_walk))]
    return spots, ends, group[i, k]


def joined(meshes, tile=60.0):
    sides, walks = ([mesh for mesh in meshes if mesh.name.startswith(names)] for names in (YARD, WALK))
    others = [mesh for mesh in meshes if mesh.name.startswith(("1ROAD", "1KERB", "1GUTTER")) and not mesh.name.startswith(YARD + WALK)]
    if not sides or not walks:
        return []
    cut = [parted(some, tile) for some in (sides, walks, others)]
    floors = Floor(sides, None), Floor(walks, None)
    earth = Floor(ground, None) if (ground := [mesh for mesh in meshes if mesh.name.startswith("1GROUND")]) else None
    out = []
    for key in sorted(cut[0].keys() & cut[1].keys()):
        got = filled(np.array(key) * tile, tile, cut[0][key], cut[1][key], cut[2].get(key, []))
        if got is None:
            continue
        spots, ends, group = got
        levels = [floor.sample(at[:, 0] + ORIGIN[0], ORIGIN[1] - at[:, 1]) for floor, (at, _) in zip(floors, ends, strict=True)]
        levels = [np.where(np.isfinite(level), level, other) for level, other in (levels, levels[::-1])]
        near = [away + 1e-3 for _, away in ends]
        high = (levels[0] * near[1] + levels[1] * near[0]) / (near[0] + near[1]) - 0.004
        if earth is not None:
            high = np.fmax(high, earth.sample(spots[:, 0] + ORIGIN[0], ORIGIN[1] - spots[:, 1]) + 0.008)
        tris = np.arange(len(spots)).reshape(-1, 3)
        steep = ~np.isfinite(high[tris]).all(1) | (np.ptp(high[tris], axis=1) > STEEP)
        rough = np.bincount(group[tris[:, 0]], steep, group.max() + 1) / np.maximum(np.bincount(group[tris[:, 0]], minlength=group.max() + 1), 1)
        sound = (rough < 0.04)[group[tris[:, 0]]] & np.isfinite(high[tris]).all(1)
        points = np.c_[spots[:, 0], high, spots[:, 1]]
        up = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
        tris = np.where(up[:, 1:2] > 0, tris, tris[:, ::-1])[sound & (np.abs(up[:, 1]) > 1e-7)]
        if not len(tris):
            continue
        used, tris = np.unique(tris, return_inverse=True)
        normal = np.tile([0.0, 1.0, 0.0], (len(used), 1))
        out.append(Mesh(f"1ROAD_SIDE_FILL_{len(out):03d}", points[used], points[used][:, [0, 2]] * [1, -1] / LANE, tris.reshape(-1, 3), "lane", normal, shadows=False))
    return out


def hollow(paved, yard, close=CLOSE, hole=HOLE):
    wide = distance_transform_edt(~paved, sampling=FINE) < close
    want = (distance_transform_edt(wide, sampling=FINE) >= close) & ~paved
    group, count = label(~paved)
    rim = np.unique(np.r_[group[0], group[-1], group[:, 0], group[:, -1]])
    small = np.bincount(group.ravel(), minlength=count + 1) * FINE**2 < hole
    small[np.r_[0, rim]] = False
    group, count = label(want | small[group], np.ones((3, 3)))
    for k, box in enumerate(find_objects(group), 1):
        box = tuple(slice(max(part.start - 1, 0), part.stop + 1) for part in box)
        some = group[box] == k
        around = (distance_transform_edt(~some) < 1.1) & ~some
        if (around & yard[box]).sum() < 0.3 * around.sum() or some.sum() < 4:
            group[box][some] = 0
    return group


def pockets(meshes, tile=60.0):
    sides = [mesh for mesh in meshes if mesh.name.startswith(YARD)]
    laid = [mesh for mesh in meshes if mesh.name.startswith(("1ROAD", "1KERB", "1GUTTER"))]
    if not sides:
        return []
    top = Floor(sides, None)
    earth = Floor(ground, None) if (ground := [mesh for mesh in meshes if mesh.name.startswith("1GROUND")]) else None
    yards, all_laid = parted(sides, tile, REACH), parted(laid, tile, REACH)
    cells = round((tile + 2 * REACH) / FINE)
    inner = slice(round(REACH / FINE), round((tile + REACH) / FINE) + 1)
    out = []
    for key in sorted(yards):
        corner = np.array(key) * tile - REACH
        yard = inked(yards[key], corner, cells)
        group = hollow(inked(all_laid[key], corner, cells), yard)
        if not group[inner, inner].any():
            continue
        gap, (row, column) = distance_transform_edt(group == 0, sampling=FINE, return_indices=True)
        owner = group[row, column]
        middle = corner + (np.arange(cells)[:, None] + 0.5) * FINE
        flat = contoured((LAP - gap)[inner, inner], middle[inner, 1], middle[inner, 0]).reshape(-1, 2)
        if not len(flat):
            continue
        k, i = np.argwhere(yard & (gap < 1.0)).T
        level = top.sample(middle[i, 0] + ORIGIN[0], ORIGIN[1] - middle[k, 1])
        known = np.isfinite(level)
        away, near = cKDTree(np.c_[middle[i, 0], middle[k, 1]][known]).query(flat, k=min(12, int(known.sum())))
        weight = 1 / (away.reshape(len(flat), -1) + 0.02) ** 2
        high = (level[known][near.reshape(len(flat), -1)] * weight).sum(1) / weight.sum(1) - 0.004
        k, i = np.clip(((flat - corner) / FINE).astype(int), 0, cells - 1).T
        tris = np.arange(len(flat)).reshape(-1, 3)
        name = owner[k, i][tris[:, 0]]
        bad = np.ptp(high[tris], axis=1) > STEEP
        if earth is not None:
            bank = np.abs(earth.sample(flat[:, 0] + ORIGIN[0], ORIGIN[1] - flat[:, 1]) - high)
            bad |= (np.nan_to_num(bank)[tris] > BANK).any(1)
        rough = np.bincount(name, bad, owner.max() + 1) / np.maximum(np.bincount(name, minlength=owner.max() + 1), 1)
        points = np.c_[flat[:, 0], high, flat[:, 1]]
        up = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
        tris = np.where(up[:, 1:2] > 0, tris, tris[:, ::-1])[(rough < 0.1)[name] & (np.abs(up[:, 1]) > 1e-7)]
        if not len(tris):
            continue
        used, tris = np.unique(tris, return_inverse=True)
        out.append(Mesh(f"1ROAD_SIDE_PATCH_{len(out):03d}", points[used], points[used][:, [0, 2]] * [1, -1] / LANE, tris.reshape(-1, 3), "lane", np.tile([0.0, 1.0, 0.0], (len(used), 1)), shadows=False))
    return out


def sealed(meshes):
    meshes = cleared(meshes)
    meshes = meshes + joined(meshes)
    patches = pockets(meshes)
    if not patches:
        return meshes
    earth, rest = ([mesh for mesh in meshes if mesh.name.startswith("1GROUND") == is_ground] for is_ground in (True, False))
    return cleared(earth + patches) + rest


def parted(meshes, tile, margin=1.5):
    out = {}
    for mesh in meshes:
        tris = np.asarray(mesh.triangles, int)
        flat = mesh.points[:, [0, 2]][tris]
        first, last = np.floor((flat.min(1) - margin) / tile).astype(int), np.floor((flat.max(1) + margin) / tile).astype(int)
        for key in np.unique(np.concatenate([first, last, np.c_[first[:, 0], last[:, 1]], np.c_[last[:, 0], first[:, 1]]]), axis=0):
            some = ((first <= key) & (last >= key)).all(1)
            out.setdefault(tuple(key.tolist()), []).append(replace(mesh, triangles=tris[some]))
    return out
