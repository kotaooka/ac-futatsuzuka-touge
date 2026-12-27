from dataclasses import replace

import numpy as np

from .drawn import Floor
from .grid import ORIGIN

LAID = ("1ROAD_SIDE", "1ROAD_GRAVEL", "1ROAD_CONCRETE", "1ROAD_PLAIN", "1ROAD_BRICK", "1ROAD_GREYTOP")
UNDER = ("1GROUND", "1ROAD_J")
BELOW = 0.012
SPOTS = np.array([[1, 1, 1], [2.94, 0.03, 0.03], [0.03, 2.94, 0.03], [0.03, 0.03, 2.94], [1.44, 1.44, 0.12], [0.12, 1.44, 1.44], [1.44, 0.12, 1.44]]) / 3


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
        rise = points[:, 1] - top.sample(points[:, 0] + ORIGIN[0], ORIGIN[1] - points[:, 2])
        high = np.isfinite(rise) & (rise > -BELOW) & (rise < most)
        spots = np.einsum("ij,tjk->tik", SPOTS, points[tris])
        over = spots[..., 1] - top.sample(spots[..., 0] + ORIGIN[0], ORIGIN[1] - spots[..., 2])
        gone = np.isfinite(over).all(1) & (np.abs(over) < most).all(1) & (over > clear).any(1)
        if high.any() or gone.any():
            sunk = points.copy()
            sunk[high, 1] -= rise[high] + BELOW
            mesh = replace(mesh, points=sunk, normal=mesh.normals(), triangles=tris[~gone])
        if len(mesh.triangles):
            out.append(mesh)
    return out
