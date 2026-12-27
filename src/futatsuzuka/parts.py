import re
from dataclasses import replace

import numpy as np

from .kn5 import LIMIT, Mesh

CELL = 60.0
FEW = 3000
BODY = 30000


def merge(name, material, parts, limit=LIMIT, **options):
    out, group, count = [], [], 0

    def flush():
        if not group:
            return
        base = np.cumsum([0] + [len(g[0]) for g in group[:-1]])
        tris = np.concatenate([g[3] + b for g, b in zip(group, base)])
        points, uv, normal = (np.concatenate([g[i] for g in group]) for i in range(3))
        out.append(Mesh(f"{name}_{len(out):03d}", points, uv, tris, material, normal=normal, **options))
        group.clear()

    for part in parts:
        if count + len(part[0]) > limit:
            flush()
            count = 0
        group.append(part)
        count += len(part[0])
    flush()
    return out


PLACED = re.compile(r"(road|road_mask|ground|ground_mask|land)_-?\d+_-?\d+\.dds")


def own_names(materials, textures, tag):
    def named(name):
        return f"{tag}_{name}" if PLACED.fullmatch(name) else name

    for one in materials:
        one.textures = {slot: named(name) for slot, name in one.textures.items()}
    return {named(name): data for name, data in textures.items()}


def shared(mesh, most=BODY):
    tris = np.asarray(mesh.triangles, int)
    middle = np.asarray(mesh.points, float)[tris].mean(1)
    done, waiting = [], [np.arange(len(tris))]
    while waiting:
        mine = waiting.pop()
        if len(mine) <= most:
            done.append(mine)
            continue
        spots = middle[mine][:, [0, 2]]
        order = mine[np.argsort(spots[:, np.ptp(spots, axis=0).argmax()], kind="stable")]
        waiting += [order[: len(order) // 2], order[len(order) // 2 :]]
    out, normal = [], mesh.normals()
    for k, mine in enumerate(done):
        used, t = np.unique(tris[mine], return_inverse=True)
        out.append(replace(mesh, name=f"{mesh.name}_{k:02d}", points=mesh.points[used], uv=mesh.uv[used], normal=normal[used], triangles=t.reshape(-1, 3)))
    return out


def tiled(meshes, size=CELL, few=FEW):
    meshes = [part for mesh in meshes for part in (shared(mesh) if mesh.name.startswith("1") and len(mesh.triangles) > BODY else [mesh])]
    out = []
    for mesh in meshes:
        flat = np.asarray(mesh.points, float)[:, [0, 2]]
        if not len(flat):
            continue
        if np.ptp(flat, axis=0).max() <= 2 * size or not mesh.renderable or not mesh.name.startswith(("OBJ_", "LINE_")) or (len(mesh.triangles) < few and not mesh.lod_out):
            out.append(mesh)
            continue
        tris = np.asarray(mesh.triangles, int)
        _, cell = np.unique(np.floor(flat[tris].mean(1) / size).astype(int), axis=0, return_inverse=True)
        cell, normal = cell.ravel(), mesh.normals()
        for k in range(cell.max() + 1):
            used, t = np.unique(tris[cell == k], return_inverse=True)
            out.append(replace(mesh, name=f"{mesh.name}_{k:02d}", points=mesh.points[used], uv=mesh.uv[used], normal=normal[used], triangles=t.reshape(-1, 3)))
    return out


def join(parts):
    base = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (*(np.concatenate([p[i] for p in parts]) for i in range(3)), np.concatenate([p[3] + b for p, b in zip(parts, base)]))
