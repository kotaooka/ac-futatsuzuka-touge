import io
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from pyproj import Transformer
from scipy.ndimage import map_coordinates

CELL = 0.25
ORIGIN_LATLON = (35.7576, 139.2535)
_TO_PLANE = Transformer.from_crs(4326, 6677, always_xy=True)


def to_plane(lat, lon):
    east, north = _TO_PLANE.transform(lon, lat)
    return np.asarray(east), np.asarray(north)


ORIGIN = tuple(float(np.round(v)) for v in to_plane(*ORIGIN_LATLON))


def sheet_name(east, north):
    letters = "ABCDEFGHIJKLMNOPQRST"
    r, c = 300000 - north, east + 160000
    row, col = int(r // 30000), int(c // 40000)
    r, c = r - row * 30000, c - col * 40000
    a, b = int(r // 3000), int(c // 4000)
    r, c = r - a * 3000, c - b * 4000
    return f"09{letters[row]}{letters[col]}{a}{b}{int(r // 300)}{int(c // 400)}"


def read_sheet(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith((".tif", ".tiff")))
        data = z.read(name)
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        array = page.asarray()
        scale = page.tags["ModelPixelScaleTag"].value
        tie = page.tags["ModelTiepointTag"].value
    return array, scale[0], tie[3], tie[4]


class Raster:
    def __init__(self, array, west, north, cell):
        self.array, self.west, self.north, self.cell = array, west, north, cell

    def index(self, east, north):
        col = (np.asarray(east) - self.west) / self.cell - 0.5
        row = (self.north - np.asarray(north)) / self.cell - 0.5
        return row, col

    def sample(self, east, north, order=1):
        row, col = self.index(east, north)
        return map_coordinates(self.array, [row, col], order=order, mode="constant", cval=np.nan)


def mosaic(folder, west, south, east, north, cell=CELL):
    rows, cols = round((north - south) / cell), round((east - west) / cell)
    out = np.full((rows, cols), np.nan, np.float32)
    for path in sorted(Path(folder).glob("*.zip")):
        a, c, w, n = read_sheet(path)
        if abs(c - cell) > 1e-6:
            raise ValueError(f"{path.name}: cell size {c}, expected {cell}")
        r0, c0 = round((north - n) / cell), round((w - west) / cell)
        ra, ca = max(r0, 0), max(c0, 0)
        rb, cb = min(r0 + a.shape[0], rows), min(c0 + a.shape[1], cols)
        if ra >= rb or ca >= cb:
            continue
        part = a[ra - r0 : rb - r0, ca - c0 : cb - c0].astype(np.float32)
        good = (part > -100) & (part < 4000)
        out[ra:rb, ca:cb][good] = part[good]
    return Raster(out, west, north, cell)
