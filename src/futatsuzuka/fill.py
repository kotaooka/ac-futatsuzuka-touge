import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .grid import Raster

COARSE = 16


def harmonic(z):
    hole = ~np.isfinite(z)
    number = np.full(z.shape, -1)
    number[hole] = np.arange(hole.sum())
    rows, cols, side = [], [], np.zeros(hole.sum())
    count = np.zeros(hole.sum())
    for axis in (0, 1):
        for step in (1, -1):
            near = np.roll(number, step, axis)
            value = np.roll(z, step, axis)
            inside = np.ones(z.shape, bool)
            edge = [slice(None)] * 2
            edge[axis] = 0 if step == 1 else -1
            inside[tuple(edge)] = False
            use = hole & inside
            me = number[use]
            count[me] += 1
            free = near[use] >= 0
            rows.append(me[free])
            cols.append(near[use][free])
            side[me[~free]] += value[use][~free]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    link = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(side),) * 2)
    out = z.copy()
    out[hole] = spsolve((diags(count) - link).tocsc(), side)
    return out


def fill_gaps(raster, cloud, flat=(3.5, 16.0), fall=0.12):
    z = raster.array
    hole = ~np.isfinite(z)
    h, w = (int(np.ceil(n / COARSE)) for n in z.shape)
    big = np.full((h * COARSE, w * COARSE), np.nan, np.float64)
    big[: z.shape[0], : z.shape[1]] = z
    blocks = big.reshape(h, COARSE, w, COARSE).swapaxes(1, 2).reshape(h, w, -1)
    ok = np.isfinite(blocks)
    coarse = np.where(ok.any(-1), np.where(ok, blocks, 0).sum(-1) / np.maximum(ok.sum(-1), 1), np.nan)
    away, nearest = distance_transform_edt(hole, return_indices=True)
    away *= raster.cell
    row, col = np.nonzero(hole)
    base = map_coordinates(harmonic(coarse), [(row + 0.5) / COARSE - 0.5, (col + 0.5) / COARSE - 0.5], order=1, mode="nearest")
    edge_row, edge_col = nearest[0][hole], nearest[1][hole]
    rim = z[edge_row, edge_col]
    blend = np.exp(-((away[hole] / 6.0) ** 2))
    value = base - fall * np.maximum(away[hole] - 30, 0)
    east = raster.west + (col + 0.5) * raster.cell
    north = raster.north - (row + 0.5) * raster.cell
    cloud = np.asarray(cloud, float)
    low, high = cloud[:, :2].min(0) - flat[1], cloud[:, :2].max(0) + flat[1]
    close = np.flatnonzero((east > low[0]) & (east < high[0]) & (north > low[1]) & (north < high[1]))
    reach, which = cKDTree(cloud[:, :2]).query(np.c_[east[close], north[close]])
    t = np.clip((reach - flat[0]) / (flat[1] - flat[0]), 0, 1)
    t = t * t * (3 - 2 * t)
    value[close] = cloud[which, 2] * (1 - t) + value[close] * t
    out = z.copy()
    out[hole] = value * (1 - blend) + rim * blend
    soft = gaussian_filter(out, 2)
    out[hole & (away > 1)] = soft[hole & (away > 1)]
    return Raster(out, raster.west, raster.north, raster.cell)
