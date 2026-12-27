import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from .grid import ORIGIN, Raster
from .mesh import inside_polygon

SMOOTH = 0.75
EASE = 1.0
BLEND = 2.5
MOST = 0.15


def load(path, origin=ORIGIN):
    return {name: np.array(points) + origin for name, points in json.loads(Path(path).read_text(encoding="utf-8")).items()}


def calmed(dem, shapes, smooth=SMOOTH, ease=EASE):
    image = Image.new("1", dem.array.shape[::-1])
    for shape in shapes:
        row, col = dem.index(shape[:, 0], shape[:, 1])
        ImageDraw.Draw(image).polygon(list(zip(col.tolist(), row.tolist())), fill=1)
    mask = np.asarray(image)
    good = np.isfinite(dem.array) & mask
    weight = gaussian_filter(good.astype(float), smooth / dem.cell)
    soft = gaussian_filter(np.where(good, dem.array, 0).astype(float), smooth / dem.cell) / np.maximum(weight, 1e-6)
    share = np.clip(distance_transform_edt(mask) * dem.cell / ease, 0, 1)
    out = np.where(good, dem.array * (1 - share) + soft * share, dem.array)
    return Raster(out.astype(np.float32), dem.west, dem.north, dem.cell)


def masked(dem, shapes, box=None):
    top, left, rows, cols = box or (0, 0, *dem.array.shape)
    image = Image.new("1", (cols, rows))
    for shape in shapes:
        row, col = dem.index(shape[:, 0], shape[:, 1])
        ImageDraw.Draw(image).polygon(list(zip((col - left).tolist(), (row - top).tolist())), fill=1)
    return np.asarray(image)


def rimmed(dem, yards, kept, deep=0.75, out=0.5, least=0.08):
    array = dem.array.copy()
    fixed, laid = masked(dem, kept), masked(dem, yards)
    margin = round((out + 1) / dem.cell)
    for yard in yards:
        row, col = dem.index(yard[:, 0], yard[:, 1])
        top, left = max(int(row.min()) - margin, 0), max(int(col.min()) - margin, 0)
        rows, cols = min(int(row.max()) + margin + 1, array.shape[0]) - top, min(int(col.max()) + margin + 1, array.shape[1]) - left
        if rows < 3 or cols < 3:
            continue
        window = slice(top, top + rows), slice(left, left + cols)
        mine = masked(dem, [yard], (top, left, rows, cols))
        part = array[window]
        inner = (distance_transform_edt(mine) * dem.cell >= deep) & np.isfinite(part)
        if not inner.any():
            continue
        near = distance_transform_edt(~inner, return_distances=False, return_indices=True)
        level = gaussian_filter(part[tuple(near)].astype(float), 1.0)
        band = (mine & ~inner) | ((distance_transform_edt(~mine) * dem.cell <= out) & ~laid[window])
        share = np.clip((np.abs(level - part) - least) / least, 0, 1) * (band & ~fixed[window])
        array[window] = np.where(share > 0, part * (1 - share) + level * share, part)
    return Raster(array, dem.west, dem.north, dem.cell)


def seamed(dem, yards, kept, reach=4.0, most=0.7, out=0.5, least=0.0):
    array = dem.array.copy()
    margin = round((out + 1) / dem.cell)
    laid = masked(dem, [*yards, *kept])
    held = masked(dem, kept)
    for yard in yards:
        row, col = dem.index(yard[:, 0], yard[:, 1])
        top, left = max(int(row.min()) - margin, 0), max(int(col.min()) - margin, 0)
        rows, cols = min(int(row.max()) + margin + 1, array.shape[0]) - top, min(int(col.max()) + margin + 1, array.shape[1]) - left
        if rows < 3 or cols < 3:
            continue
        window = slice(top, top + rows), slice(left, left + cols)
        part, hold = array[window], held[window]
        own = masked(dem, [yard], (top, left, rows, cols)) & ~hold
        depth = distance_transform_edt(hold)
        mine = (own | (hold & (depth < 1.8) & (distance_transform_edt(~own) < 1.8))) & np.isfinite(part)
        solid = (depth >= 1.8) & np.isfinite(part)
        if not solid.any() or not mine.any():
            continue
        gap, near = distance_transform_edt(~solid, return_indices=True)
        lift = part[tuple(near)] - part
        rim = mine & (gap < 3.3) & (np.abs(lift) < most)
        if not rim.any() or np.abs(np.median(lift[rim])) < least:
            continue
        far, foot = distance_transform_edt(~rim, return_indices=True)
        share = np.clip(1 - far * dem.cell / reach, 0, 1)
        beside = mine | ((distance_transform_edt(~mine) * dem.cell <= out) & ~laid[window])
        array[window] = np.where(beside, part + gaussian_filter(lift[tuple(foot)].astype(float), 0.8) * share * share * (3 - 2 * share), part)
    return Raster(array, dem.west, dem.north, dem.cell)


def followed(dem, strips, walks, most=0.08, reach=3.0):
    array = dem.array.copy()
    walk = distance_transform_edt(masked(dem, walks)) >= 1.8
    for strip in strips:
        row, col = dem.index(strip[:, 0], strip[:, 1])
        margin = round(reach / dem.cell)
        top, left = max(int(row.min()) - margin, 0), max(int(col.min()) - margin, 0)
        rows, cols = min(int(row.max()) + margin + 1, array.shape[0]) - top, min(int(col.max()) + margin + 1, array.shape[1]) - left
        if rows < 3 or cols < 3:
            continue
        window = slice(top, top + rows), slice(left, left + cols)
        part, solid = array[window], walk[window] & np.isfinite(array[window])
        if not solid.any():
            continue
        gap, near = distance_transform_edt(~solid, return_indices=True)
        beside = masked(dem, [strip], (top, left, rows, cols)) & ~walk[window] & (gap * dem.cell < reach) & np.isfinite(part)
        level = part[tuple(near)]
        array[window] = np.where(beside, np.clip(part, level - most, level + most), part)
    return Raster(array, dem.west, dem.north, dem.cell)


def raised(points, road, dem, reach=BLEND):
    edge = np.concatenate([road.left, road.right])
    lift = np.concatenate([road.heights[:, -1], road.heights[:, 0]]) - dem.sample(edge[:, 0], edge[:, 1])
    gap, i = cKDTree(edge).query(points, distance_upper_bound=reach, workers=-1)
    share = np.clip(1 - gap / reach, 0, 1)
    found = np.isfinite(gap)
    more = np.zeros(len(points))
    more[found] = np.nan_to_num(lift[i[found]]) * (share * share * (3 - 2 * share))[found]
    return np.clip(more, -MOST, MOST)


def settled(points, road, dem, shapes, near=0.02):
    out = points.copy()
    edge = cKDTree(np.concatenate([dense(road.left), dense(road.right), dense(np.stack([road.right[0], road.left[0]])), dense(np.stack([road.right[-1], road.left[-1]]))]))
    free = edge.query(points[:, :2], distance_upper_bound=near * 2, workers=-1)[0] > near
    for shape in shapes:
        mine = np.flatnonzero(free & inside_polygon(points[:, :2], shape))
        z = dem.sample(points[mine, 0], points[mine, 1]) + raised(points[mine, :2], road, dem)
        out[mine, 2] = np.where(np.isfinite(z), z, points[mine, 2])
    return out


def joined(road, dem, reach=8.0):
    spots = road.position(np.linspace(0, 1, road.heights.shape[1]))
    z = dem.sample(spots[..., 0].ravel(), spots[..., 1].ravel()).reshape(road.heights.shape)
    share = np.clip(1 - np.minimum(road.s, road.s[-1] - road.s) / reach, 0, 1)[:, None]
    share = share * share * (3 - 2 * share)
    return replace(road, heights=np.where(np.isfinite(z), road.heights * (1 - share) + z * share, road.heights))


def dense(line, step=0.01):
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    t = np.linspace(0, along[-1], int(along[-1] / step) + 2)
    return np.c_[np.interp(t, along, line[:, 0]), np.interp(t, along, line[:, 1])]
