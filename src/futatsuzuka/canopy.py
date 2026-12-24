import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter

from . import fetch
from .grid import Raster

CELL = 0.5
SIZE = (400.0, 300.0)
GROUND = 2
NOISE = (7, 18)


def highest(path, kept, chunk=3_000_000):
    if kept.exists():
        return np.load(kept)
    with zipfile.ZipFile(path) as z:
        las = path.with_suffix(".canopy.las")
        with z.open(next(n for n in z.namelist() if n.lower().endswith(".las"))) as src, open(las, "wb") as dst:
            while block := src.read(1 << 24):
                dst.write(block)
    top = None
    try:
        with laspy.open(las) as reader:
            west, north = np.floor(reader.header.mins[0] / 10) * 10, np.ceil(reader.header.maxs[1] / 10) * 10
            shape = round(SIZE[1] / CELL) + 4, round(SIZE[0] / CELL) + 4
            top = np.full(shape, -np.inf, np.float32)
            for points in reader.chunk_iterator(chunk):
                x, y, z, kind = (np.asarray(v) for v in (points.x, points.y, points.z, points.classification))
                row, col = ((north - y) / CELL).astype(int), ((x - west) / CELL).astype(int)
                fine = ~np.isin(kind, NOISE) & (row >= 0) & (col >= 0) & (row < shape[0]) & (col < shape[1])
                np.maximum.at(top, (row[fine], col[fine]), z[fine].astype(np.float32))
    finally:
        las.unlink(missing_ok=True)
    out = np.zeros(1, [("top", np.float32, shape), ("west", float), ("north", float)])
    out["top"][0], out["west"], out["north"] = top, west, north
    fetch.store(kept, lambda file: np.save(file, out))
    return out


def surface(cache, sheets=fetch.ON_ROAD):
    cache = Path(cache)
    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(lambda name: highest(fetch.place(cache, "lp", name), cache / f"top_{name}.npy"), sheets))
    west, north = min(p["west"][0] for p in parts), max(p["north"][0] for p in parts)
    east = max(p["west"][0] + SIZE[0] for p in parts)
    south = min(p["north"][0] - SIZE[1] for p in parts)
    out = np.full((round((north - south) / CELL) + 8, round((east - west) / CELL) + 8), -np.inf, np.float32)
    for part in parts:
        a = part["top"][0]
        r, c = round((north - part["north"][0]) / CELL), round((part["west"][0] - west) / CELL)
        view = out[r : r + a.shape[0], c : c + a.shape[1]]
        np.maximum(view, a[: view.shape[0], : view.shape[1]], out=view)
    return Raster(np.where(np.isfinite(out), out, np.nan), west, north, CELL)


def heights(top, ground):
    rows, cols = np.mgrid[: top.array.shape[0], : top.array.shape[1]]
    east, north = top.west + (cols + 0.5) * top.cell, top.north - (rows + 0.5) * top.cell
    high = top.array - ground.sample(east.ravel(), north.ravel()).reshape(top.array.shape)
    return Raster(np.where(np.isfinite(high), high, 0.0).astype(np.float32), top.west, top.north, top.cell)


def solid(high):
    return median_filter(high, 5)


def crowns(tall, least=3.0):
    crown = solid(tall.array)
    even = gaussian_filter(crown, 1.4)
    out = []
    for low, top, reach in ((least, 8.0, 5), (8.0, 14.0, 7), (14.0, 60.0, 9)):
        peak = (maximum_filter(even, size=reach) == even) & (crown >= low) & (crown < top)
        row, col = np.nonzero(peak)
        out.append(np.c_[tall.west + (col + 0.5) * tall.cell, tall.north - (row + 0.5) * tall.cell, crown[row, col]])
    return np.concatenate(out)


def greenness(photo, spots, reach=5.0, step=1.0):
    d = np.arange(-reach, reach + step / 2, step)
    x, y = (v.ravel() for v in np.meshgrid(d, d))
    seen = photo.sample(spots[:, :1] + x, spots[:, 1:2] + y).astype(float).reshape(len(spots), -1, 3).mean(1)
    return (seen[:, 1] - seen[:, 0]) / np.maximum(seen.sum(1), 1.0), seen.sum(1)
