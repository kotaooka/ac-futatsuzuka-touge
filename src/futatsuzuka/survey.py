import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from . import edges, fetch
from .grid import mosaic
from .points import crop_sheet
from .road import extract_road, unfolded
from .source import load_map, road_line

AROUND = 150.0
NEAR = 45.0
BATCH = 1 << 20


class Photo:
    def __init__(self, folder):
        self.sheets = []
        for path in sorted(Path(folder).glob("*.zip")):
            with zipfile.ZipFile(path) as z:
                data = z.read(next(n for n in z.namelist() if n.lower().endswith(".tif")))
            with tifffile.TiffFile(io.BytesIO(data)) as tif:
                page = tif.pages[0]
                cell = page.tags["ModelPixelScaleTag"].value[0]
                west, north = page.tags["ModelTiepointTag"].value[3:5]
                self.sheets.append((page.asarray(), cell, west, north))

    def sample(self, east, north):
        east, north = np.broadcast_arrays(east, north)
        x, y = east.reshape(-1), north.reshape(-1)
        out = np.zeros((len(x), 3), np.uint8)

        def some(first):
            use = slice(first, first + BATCH)
            for array, cell, west, top in self.sheets:
                row, col = np.floor((top - y[use]) / cell).astype(int), np.floor((x[use] - west) / cell).astype(int)
                inside = np.flatnonzero((row >= 0) & (col >= 0) & (row < array.shape[0]) & (col < array.shape[1]))
                out[use][inside] = array[row[inside], col[inside], :3]

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(some, range(0, len(x), BATCH)))
        return out.reshape(*east.shape, 3)


def box(line, around=AROUND):
    return (*np.floor(line.min(0) - around), *np.ceil(line.max(0) + around))


def ground_points(cache, line, sheets=fetch.ON_ROAD, tag=""):
    parts = []
    for sheet in sheets:
        kept = Path(cache) / f"crop_{tag}{sheet}.npy"
        if not kept.exists():
            cloud = crop_sheet(fetch.place(cache, "lp", sheet), line[::4], NEAR)
            fetch.store(kept, lambda file, cloud=cloud: np.save(file, cloud))
        cloud = np.load(kept)
        parts.append(cloud[np.isin(cloud[:, 4], (2, 4))])
    return np.concatenate(parts)


def build(cache, marks):
    cache = Path(cache)
    fetch.require(cache)
    return measured(cache, road_line(*load_map(cache / "osm.json")), marks)


def measured(cache, line, marks, sheets=fetch.ON_ROAD, tag="", gaps=()):
    dem = mosaic(cache / "grd25", *box(line))
    first = extract_road(dem, line).centre
    s, offsets, middle, side = edges.frame(first)
    east = middle[:, 0] + offsets[:, None] * side[:, 0]
    north = middle[:, 1] + offsets[:, None] * side[:, 1]
    look = Photo(cache / "ortho").sample(east, north)
    height = dem.sample(east.ravel(), north.ravel()).reshape(east.shape)
    bright = edges.shine(ground_points(cache, first, sheets, tag), offsets, middle, side)
    paint, _, _ = edges.traced(offsets, look, bright, height)
    n = len(paint)
    at = s[: n * edges.BLOCK].reshape(n, -1).mean(1)
    middle, side = (np.stack([np.interp(at, s, a[:, k]) for k in (0, 1)], 1) for a in (middle, side))
    lines = edges.drawn(middle + side * paint[:, None], edges.load_marks(marks))
    left, right = edges.widened(lines)
    return unfolded(edges.laid(dem, left, right, gaps=gaps)), lines, dem
