import csv
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import Delaunay, cKDTree

from .grid import ORIGIN, mosaic
from .hardware import wound
from .kn5 import Mesh
from .mesh import dense_edge, inside_polygon, to_track

WEST, SOUTH, EAST, NORTH = -366, -862, 434, 938
TILES = "https://cyberjapandata.gsi.go.jp/xyz/dem_png/14/{x}/{y}.png"
ZOOM = 14
REACH = 4000.0
COARSE = 50.0
CANOPY = 17.0
SHEET = 400
PIXELS = 2048
LIFT = 0.035
SUNK = 0.3
SIDE_LINE = 0.4
_LONLAT = Transformer.from_crs(6677, 4326, always_xy=True)


class Layered:
    def __init__(self, *rasters):
        self.rasters = rasters

    def sample(self, east, north, order=1):
        out = self.rasters[0].sample(east, north, order)
        for more in self.rasters[1:]:
            out = np.where(np.isfinite(out), out, more.sample(east, north, order))
        return out


def wide(cache, origin=ORIGIN):
    return mosaic(Path(cache) / "grd50", origin[0] + WEST, origin[1] + SOUTH, origin[0] + EAST, origin[1] + NORTH, 0.5)


def tile_at(east, north):
    lon, lat = _LONLAT.transform(east, north)
    n = 2.0**ZOOM
    return (np.asarray(lon) + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n


def decoded(data):
    a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(np.int64)
    v = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
    return np.where(v == 1 << 23, np.nan, np.where(v < 1 << 23, v, v - (1 << 24)) * 0.01).astype(np.float32)


def fetched(cache, x, y):
    path = Path(cache) / "gsi10" / f"{x}_{y}.png"
    if not path.exists():
        request = urllib.request.Request(TILES.format(x=x, y=y), headers={"User-Agent": "futatsuzuka-build/0.1"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            data = reply.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return decoded(path.read_bytes())


def around(cache, origin=ORIGIN, reach=REACH):
    corner = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * (reach + 200) + origin
    x, y = tile_at(*corner.T)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()), int(y.max())
    keys = [(a, b) for b in range(y0, y1 + 1) for a in range(x0, x1 + 1)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda key: fetched(cache, *key), keys))
    wide_, tall = x1 - x0 + 1, y1 - y0 + 1
    whole = np.block([[got[b * wide_ + a] for a in range(wide_)] for b in range(tall)])
    whole = np.where(np.isfinite(whole), whole, np.nanmin(whole))

    def sample(east, north):
        u, v = tile_at(east, north)
        return map_coordinates(whole, [(v - y0) * 256 - 0.5, (u - x0) * 256 - 0.5], order=1, mode="nearest")

    return sample


def outer(cache, origin=ORIGIN, inset=40.0):
    sample = around(cache, origin)
    g = np.arange(-REACH, REACH + 1, COARSE)
    x, y = np.meshgrid(g, g)
    z = sample((x + origin[0]).ravel(), (y + origin[1]).ravel()).reshape(x.shape)
    slope = np.hypot(*np.gradient(gaussian_filter(z, 1.0), COARSE))
    wooded = np.clip((slope - 0.1) / 0.12, 0, 1)
    rng = np.random.default_rng(3)
    inside = (x > WEST + inset) & (x < EAST - inset) & (y > SOUTH + inset) & (y < NORTH - inset)
    beside = (x > WEST - COARSE) & (x < EAST + COARSE) & (y > SOUTH - COARSE) & (y < NORTH + COARSE)
    high = z + wooded * (CANOPY + rng.normal(0, 2.5, z.shape)) * ~beside - 3.0 * beside
    p = to_track(np.stack([x, y, high], -1).reshape(-1, 3), (0, 0))
    i = np.arange(x.size).reshape(x.shape)
    quad = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    quad = quad[~inside.ravel()[quad].all(1)]
    tris = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
    meshes = []
    whole = Mesh("x", p, p[:, [0, 2]] / 160.0, tris, "x")
    normal = whole.normals()
    if normal[:, 1].mean() < 0:
        tris, normal = tris[:, ::-1], -normal
    open_ = wooded.ravel()[tris].mean(1) < 0.35
    for name, mine in (("canopy", ~open_), ("meadow", open_)):
        used, t = np.unique(tris[mine], return_inverse=True)
        meshes.append(Mesh(f"FAR_{name}", p[used], whole.uv[used], t.reshape(-1, 3), name, normal=normal[used], shadows=False))
    return meshes


def summer(rgb, green=(0.86, 1.02, 0.7), rich=1.35, bright=0.58):
    a = np.asarray(rgb, float)
    grey = a.mean(-1, keepdims=True)
    return np.clip((grey + (a - grey) * rich) * green * bright, 0, 255)


def pictures(photo, origin=ORIGIN):
    out = {}
    for a in range(WEST, EAST, SHEET):
        for b in range(SOUTH, NORTH, SHEET):
            c = (np.arange(PIXELS) + 0.5) / PIXELS * SHEET
            x, y = np.meshgrid(a + c + origin[0], b + SHEET - c + origin[1])
            out[f"land_{(a - WEST) // SHEET}_{(b - SOUTH) // SHEET}"] = Image.fromarray(summer(photo.sample(x, y)).astype(np.uint8))
    for name, spot in (("canopy", (150, 330)), ("meadow", (290, -470 + 390))):
        c = (np.arange(1024) + 0.5) / 1024 * 160
        x, y = np.meshgrid(spot[0] + c + origin[0], spot[1] + 160 - c + origin[1])
        out[name] = Image.fromarray(tiled(summer(photo.sample(x, y))).astype(np.uint8))
    return out


def tiled(a, share=0.18):
    a = np.asarray(a, float)
    low = gaussian_filter(a, (90, 90, 0), mode="nearest")
    a = a - low + a.mean((0, 1))
    for axis in (0, 1):
        a = np.moveaxis(a, axis, 0)
        n = int(len(a) * share)
        w = np.linspace(0, 1, n)[:, None, None]
        head = a[:n] * w + a[-n:] * (1 - w)
        a = np.concatenate([head, a[n:-n]])
        a = np.moveaxis(a, 0, axis)
    return np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)).astype(float)


def sheet_of(middle, origin=ORIGIN):
    k = np.floor((middle - origin - [WEST, SOUTH]) / SHEET).astype(int)
    return np.clip(k, 0, [(EAST - WEST) // SHEET - 1, (NORTH - SOUTH - 1) // SHEET])


def sheet_uv(points, key, origin=ORIGIN):
    q = (points[:, :2] - origin - [WEST, SOUTH]) / SHEET - key
    return np.c_[q[:, 0], 1 - q[:, 1]]


def load(path):
    with open(path, encoding="utf-8", newline="") as file:
        return [(r["name"], r["kind"], np.array([[float(v) for v in p.split(":")] for p in r["points"].split(";")])) for r in csv.DictReader(file)]


def lined(knots, step=1.0):
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(knots[:, :2], axis=0).T))]
    t = np.linspace(0, along[-1], max(round(along[-1] / step), 2) + 1)
    out = np.stack([np.interp(t, along, knots[:, k]) for k in range(3)], 1)
    pinned = out.copy()
    out = gaussian_filter1d(out, 5.0, axis=0, mode="nearest")
    share = np.clip(np.minimum(t, 12.0) / 12.0, 0, 1)[:, None]
    return pinned * (1 - share) + out * share, t


def outline(kind, knots, origin=ORIGIN):
    if kind == "lot":
        return knots[:, :2] + origin
    line, _ = lined(knots)
    side = sideways(line)
    return np.concatenate([line[:, :2] - side * line[:, 2:] / 2, (line[:, :2] + side * line[:, 2:] / 2)[::-1]]) + origin


def sideways(line):
    way = np.gradient(line[:, :2], axis=0)
    return np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]


def woven(p, uv):
    rows, cols = p.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]])
    flat = p.reshape(-1, 3)
    normal = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    normal = (normal * np.sign(normal[..., 1:2])).reshape(-1, 3)
    return wound(flat, uv.reshape(-1, 2), normal, t)


def road_parts(knots, dem, origin=ORIGIN, count=9, red=None):
    line, t = lined(knots)
    side, half = sideways(line), line[:, 2] / 2
    f = np.linspace(-1, 1, count)
    at = line[:, None, :2] + side[:, None] * (f[None] * half[:, None])[..., None] + origin
    level = dem.sample(at[..., 0].ravel(), at[..., 1].ravel()).reshape(at.shape[:2])
    level = gaussian_filter1d(level, 4.0, axis=0, mode="nearest")
    level = level * 0.4 + np.polynomial.polynomial.polyval(f, np.polynomial.polynomial.polyfit(f, level.T, 2)) * 0.6
    level = level + LIFT * np.clip(t / 4.0, 0, 1)[:, None]

    def strip(low, high, name, lift=0.012, keep=slice(None)):
        g = np.stack([low, (low + high) / 2, high], 1)[keep]
        z = np.stack([[np.interp(v, f * h, row) for v in vs] for vs, h, row in zip(g, half[keep], level[keep])]) + lift
        spot = line[keep][:, None, :2] + side[keep][:, None] * g[..., None] + origin
        uv = np.stack([np.tile([0, 0.5, 1.0], (len(g), 1)), np.repeat(t[keep][:, None] / 1.6, 3, 1)], -1) if name != "road_red" else np.stack([g / 4, np.repeat(t[keep][:, None] / 4, 3, 1)], -1)
        out.setdefault(name, []).append(woven(to_track(np.concatenate([spot, z[..., None]], -1), origin), uv))

    out = {"lane": [woven(to_track(np.concatenate([at, level[..., None]], -1), origin), np.stack([f[None] * half[:, None] / 4, np.repeat(t[:, None] / 4, count, 1)], -1))]}
    edge = np.maximum(half - SIDE_LINE, 0.5)
    if red is not None:
        strip(np.full(len(t), red[2]), np.full(len(t), red[3]), "road_red", 0.006, (t > red[0]) & (t < red[1]))
    for sign in (-1, 1):
        strip(sign * edge - 0.075, sign * edge + 0.075, "white", keep=t > 1.0)
    return out, strip, t


def lot_parts(shape, dem, origin=ORIGIN, step=3.0):
    rim = dense_edge(np.c_[np.vstack([shape, shape[:1]]), np.zeros(len(shape) + 1)], 1.5)[:-1, :2]
    lo, hi = shape.min(0), shape.max(0)
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)), -1).reshape(-1, 2)
    g = g[inside_polygon(g, shape)]
    gap = np.min(np.hypot(g[:, None, 0] - rim[None, :, 0], g[:, None, 1] - rim[None, :, 1]), 1)
    xy = np.concatenate([rim, g[gap > step * 0.5]])
    tris = Delaunay(xy - xy.mean(0)).simplices
    tris = tris[inside_polygon(xy[tris].mean(1), shape)]
    p = to_track(np.c_[xy, dem.sample(*xy.T) + LIFT], origin)
    normal = Mesh("x", p, xy, tris, "x").normals()
    normal = normal * np.sign(normal[:, 1:2])
    return wound(p, (xy - origin) / 4.0, normal, tris)


REDS = {"west": (6.0, 46.0, 0.35, 4.1), "east": (0.5, 32.0, -4.3, -0.4)}
CENTRED = {"west": "yellow", "east": "yellow", "south": "yellow", "hall": "white", "north": "white"}


def paved(rows, dem, origin=ORIGIN):
    made = {}
    for name, kind, knots in rows:
        if kind == "lot":
            made.setdefault("lane", []).append(lot_parts(knots[:, :2] + origin, dem, origin))
            continue
        out, strip, t = road_parts(knots, dem, origin, red=REDS.get(name))
        strip(np.full(len(t), -0.075), np.full(len(t), 0.075), CENTRED[name], keep=t > 3.0)
        for key, parts in out.items():
            made.setdefault(key, []).extend(parts)
    return made


def sunk(points, shapes, inset=0.25, deep=SUNK):
    out = points.copy()
    for shape in shapes:
        lo, hi = shape.min(0) - 1, shape.max(0) + 1
        near = np.flatnonzero(((out[:, :2] > lo) & (out[:, :2] < hi)).all(1))
        rim = dense_edge(np.c_[np.vstack([shape, shape[:1]]), np.zeros(len(shape) + 1)], 0.2)[:, :2]
        near = near[inside_polygon(out[near, :2], shape)]
        if len(near):
            near = near[cKDTree(rim).query(out[near, :2])[0] > inset]
            out[near, 2] -= deep
    return out
