from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from . import hardware, plots, span
from .grid import ORIGIN, Raster
from .mesh import cut, facing_up, inside_polygon, to_track

APRON = 6.0
CELL = 0.5
UNDER = 0.25
FOOT = 0.6
THICK = 0.45
LAP, SINK = 0.7, 0.05
PROP, SAG, DROP, LEAN = 0.5, 0.35, 1.0, 0.15
UP = hardware.UP


@dataclass
class Gap:
    path: np.ndarray
    half: float
    built: bool

    @property
    def side(self):
        way = np.gradient(self.path[:, :2], axis=0)
        return np.c_[way[:, 1], -way[:, 0]] / np.hypot(*way.T)[:, None]

    @property
    def wide(self):
        return self.half + APRON

    @property
    def ring(self):
        return np.concatenate([self.path[:, :2] - self.side * self.wide, (self.path[:, :2] + self.side * self.wide)[::-1]])

    def grid(self, cell=CELL):
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(self.path[:, :2], axis=0).T))]
        at = np.linspace(0, run[-1], round(run[-1] / cell) + 1)
        along = np.stack([np.interp(at, run, self.path[:, k]) for k in range(2)], -1)
        side = np.stack([np.interp(at, run, self.side[:, k]) for k in range(2)], -1)
        off = np.linspace(-self.wide, self.wide, round(2 * self.wide / cell) + 1)
        return along[:, None] + side[:, None] * off[None, :, None], off


def gaps(things):
    out = []
    for thing in things:
        if thing.kind == "bridge":
            out.append(Gap(thing.points, span.EDGE, True))
        elif thing.kind == "deck" and thing.style == "under":
            out.append(Gap(thing.points, thing.base / 2, False))
    return out


def within(spots, shapes):
    return np.any([inside_polygon(spots, shape) for shape in shapes], axis=0) if len(shapes) else np.zeros(len(spots), bool)


def emptied(raster, gap, keep=(), origin=ORIGIN):
    ring = gap.ring + origin
    lo, hi = ring.min(0) - 2, ring.max(0) + 2
    top, left = (int(v) for v in raster.index(lo[0], hi[1]))
    low, right = (int(v) + 2 for v in raster.index(hi[0], lo[1]))
    window = slice(max(top, 0), min(low, raster.array.shape[0])), slice(max(left, 0), min(right, raster.array.shape[1]))
    rows, cols = np.mgrid[window]
    spots = np.stack([raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell], -1) - origin
    a, b = gap.path[0, :2], gap.path[-1, :2]
    long = np.hypot(*(b - a))
    way = (b - a) / long
    along = (spots - a) @ way
    middle = np.stack([np.interp(along, (gap.path[:, :2] - a) @ way, gap.path[:, k]) for k in range(2)], -1)
    off = np.abs((spots - middle) @ np.array([way[1], -way[0]]))
    free = (along > -0.5) & (along < long + 0.5) & (off < gap.wide)
    free &= ~within(spots.reshape(-1, 2) + origin, keep).reshape(free.shape)
    part = raster.array[window].astype(float)
    known = np.where(free | ((along > -0.5) & (along < long + 0.5)), part, np.nan)
    known[free] = 0.0
    array = raster.array.copy()
    array[window] = np.where(free, plots.stretched(known, free), part)
    return Raster(array, raster.west, raster.north, raster.cell)


def propped(raster, things, keep, road, around=9.0, origin=ORIGIN):
    array = raster.array.copy()
    tree = cKDTree(road.centre)
    for gap in gaps(things):
        middle, reach = gap.path[:, :2].mean(0) + origin, np.hypot(*(gap.path[-1, :2] - gap.path[0, :2])) / 2 + gap.wide + around
        top, left = (int(v) for v in raster.index(middle[0] - reach, middle[1] + reach))
        low, right = (int(v) + 2 for v in raster.index(middle[0] + reach, middle[1] - reach))
        window = slice(max(top, 0), min(low, array.shape[0])), slice(max(left, 0), min(right, array.shape[1]))
        rows, cols = np.mgrid[window]
        spots = np.stack([raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell], -1)
        flat = spots.reshape(-1, 2)
        paved = binary_dilation(within(flat, keep).reshape(rows.shape), iterations=round(PROP / raster.cell))
        level = road.heights.mean(1)[tree.query(flat)[1]].reshape(rows.shape)
        over = inside_polygon(flat, gap.ring + origin).reshape(rows.shape)
        part = array[window].astype(float)
        free = paved & (part < level - np.where(over, SAG, DROP))
        free |= paved & (part < level - LEAN) & binary_dilation(free, iterations=round(3 * PROP / raster.cell))
        if free.any() and (paved & ~free).any():
            array[window] = np.where(free, plots.stretched(np.where(paved, part, np.nan), free), part)
    return Raster(array, raster.west, raster.north, raster.cell)


def beneath(raster, things, keep=()):
    for gap in gaps(things):
        raster = emptied(raster, gap, keep)
    return raster


def sheet(gap, ground, keep=(), origin=ORIGIN):
    spots, off = gap.grid()
    out = (spots[:, -1:] - spots[:, :1]) / (off[-1] - off[0]) * LAP
    spots = np.concatenate([spots[:, :1] - out, spots, spots[:, -1:] + out], axis=1)
    z = ground.sample(spots[..., 0] + origin[0], spots[..., 1] + origin[1])
    z[:, [0, -1]] -= SINK
    points = np.c_[spots.reshape(-1, 2) + origin, z.ravel()]
    tris = facing_up(to_track(points, origin), hardware.lattice(*spots.shape[:2]))
    if len(keep):
        points, tris = cut(points, tris, keep)
        tris = tris[~within(points[:, :2][tris].mean(1), keep)]
    return points, tris


def patched(points, tris, more):
    for spots, faces in more:
        tris = np.concatenate([tris, faces + len(points)])
        points = np.concatenate([points, spots])
    return points, tris


def abutments(gap, high, ground, origin=ORIGIN):
    parts = []
    spots, off = gap.grid()
    way = hardware.unit(np.r_[gap.path[-1, :2] - gap.path[0, :2], 0])[:2]
    for k, sign in ((0, 1), (-1, -1)):
        line = spots[k]
        behind = line - way * sign * 0.3
        top = high.sample(behind[:, 0] + origin[0], behind[:, 1] + origin[1])
        deck = np.abs(off) < gap.half
        top = np.where(deck, np.minimum(top, gap.path[k, 2] - UNDER), top - 0.03)
        low = ground.sample(line[:, 0] + origin[0], line[:, 1] + origin[1]) - FOOT
        dug = high.sample(line[:, 0] - way[0] * sign * 0.8 + origin[0], line[:, 1] - way[1] * sign * 0.8 + origin[1]) > low + FOOT + 0.4
        top = np.where(dug, np.maximum(top, low), low)
        face = np.array([way[0] * sign, 0, -way[1] * sign])
        for height, depth, normal in (((low, top), (0, 0), face), ((top, top), (0, -THICK), UP), ((low, top), (-THICK, -THICK), -face)):
            p = np.stack([np.stack([line[:, 0] + way[0] * sign * d, z, -(line[:, 1] + way[1] * sign * d)], -1) for z, d in zip(height, depth, strict=True)], 1)
            uv = np.stack([np.stack([off, z + d], -1) for z, d in zip(height, depth, strict=True)], 1) / 2.0
            parts.append(hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), np.tile(normal, (2 * len(line), 1)), hardware.lattice(len(line), 2)))
    return parts
