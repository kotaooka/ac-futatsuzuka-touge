import csv
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import garden, hardware, kn5
from .grid import ORIGIN, Raster
from .mesh import facing_up

DEEP, SHORE, EDGE, BANK = 0.38, 1.6, 0.3, 1.3
TUCK = 0.4
NEARBY = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) * 0.5
STEP = 1.5
SHEET = 2.4
MARGIN = 2.2
STONY = 70.0
UP = hardware.UP


def load(path):
    with Path(path).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    lines = {}
    for row in rows:
        lines.setdefault(row["name"], []).append([float(row[key]) for key in ("east", "north", "level", "width")])
    return {name: fine(np.array(line)) for name, line in lines.items()}


def fine(line, step=STEP):
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    at = np.arange(0, run[-1], step)
    return np.stack([np.interp(at, run, line[:, k]) for k in range(4)], -1)


def carved(raster, lines, origin=ORIGIN):
    array = raster.array.copy()
    for line in lines:
        tree = cKDTree(line[:, :2])
        reach = line[:, 3].max() / 2 + 4
        for part in np.array_split(line, max(len(line) // 20, 1)):
            lo, hi = part[:, :2].min(0) - reach + origin, part[:, :2].max(0) + reach + origin
            top, left = (int(v) for v in raster.index(lo[0], hi[1]))
            low, right = (int(v) + 2 for v in raster.index(hi[0], lo[1]))
            window = slice(max(top, 0), max(min(low, array.shape[0]), 0)), slice(max(left, 0), max(min(right, array.shape[1]), 0))
            piece = array[window]
            if not piece.size:
                continue
            rows, cols = np.mgrid[window]
            spots = np.c_[raster.west + (cols.ravel() + 0.5) * raster.cell, raster.north - (rows.ravel() + 0.5) * raster.cell] - origin
            gap, near = tree.query(spots, distance_upper_bound=reach)
            found = np.isfinite(gap)
            floor = np.full(len(spots), np.inf)
            half = line[near[found], 3] / 2
            away = np.maximum(gap[found] - half + SHORE, 0)
            floor[found] = np.where(gap[found] < half + EDGE, line[near[found], 2] - DEEP + away * DEEP / SHORE, line[near[found], 2] + (gap[found] - half) * BANK)
            array[window] = np.fmin(piece, floor.reshape(piece.shape))
    return Raster(array, raster.west, raster.north, raster.cell)


def across(line):
    way = np.gradient(line[:, :2], axis=0)
    return np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]


def strips(line, more=0.0, size=6):
    out = []
    for start in range(0, len(line) - 1, size):
        part, side = line[start : start + size + 1], across(line)[start : start + size + 1]
        wide = (part[:, 3:] / 2 + more) * side
        out.append(np.concatenate([part[:, :2] - wide, (part[:, :2] + wide)[::-1]]) + ORIGIN)
    return out


def ribbon(line, shares, level, side=None):
    side = across(line) if side is None else side
    spots = line[:, None, :2] + side[:, None] * (line[:, None, 3:] / 2 + MARGIN) * np.asarray(shares)[None, :, None]
    p = np.stack([spots[..., 0], level(spots), -spots[..., 1]], -1).reshape(-1, 3)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    uv = np.stack(np.broadcast_arrays(run[:, None], (np.asarray(shares) * (line[:, 3:] / 2 + MARGIN))), -1).reshape(-1, 2) / SHEET
    faces = facing_up(p, hardware.lattice(len(line), len(shares)))
    return p, uv, faces


def close(line, road, reach=STONY):
    return line[cKDTree(road).query(line[:, :2])[0] < reach, :2]


def surface(name, line, ground, road, origin=ORIGIN, size=20):
    out, sides = [], across(line)
    for number, start in enumerate(range(0, len(line) - 1, size)):
        part, side = line[start : start + size + 1], sides[start : start + size + 1]
        if len(part) < 2:
            continue
        p, uv, faces = ribbon(part, [-1, 0, 1], lambda spots, part=part: np.broadcast_to(part[:, None, 2], spots.shape[:2]), side)
        out.append(kn5.Mesh(f"WATER_{name}_{number}", p, uv, faces, "water", normal=np.tile(UP, (len(p), 1)), shadows=False))

        if cKDTree(road).query(part[:, :2])[0].min() > STONY:
            continue

        def bed(spots):
            z = np.stack([ground.sample(spots[..., 0] + origin[0] + east, spots[..., 1] + origin[1] + north) for east, north in NEARBY]).max(0)
            z = np.where(np.isfinite(z), z, 0) + 0.03
            z[:, [0, -1]] -= TUCK
            return z

        shares = np.linspace(-1, 1, 11)
        p, uv, faces = ribbon(part, shares, bed, side)
        normal = hardware.unit(np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]))
        smooth = np.zeros_like(p)
        for k in range(3):
            np.add.at(smooth, faces[:, k], normal)
        out.append(kn5.Mesh(f"RIVERBED_{name}_{number}", p, uv, faces, "face_cobble", normal=hardware.unit(smooth), shadows=False))
    return out


def crossed(line, road, near=6.0):
    gap = cKDTree(road).query(line[:, :2])[0]
    return line[gap < near, :2]


def stones(line, crossings, ground, seed=0, origin=ORIGIN):
    if not len(crossings):
        return []
    rng = np.random.default_rng(seed)
    side, parts = across(line), []
    near = cKDTree(crossings).query(line[:, :2])[0]
    for (a, b), turn, gap in zip(pairwise(line), side, near, strict=False):
        if gap > STONY:
            continue
        for _ in range(rng.poisson(1.7 * (1 - gap / STONY) + 0.5)):
            spot = a + (b - a) * rng.random()
            off = rng.choice([-1, 1]) * (spot[3] / 2 + rng.normal(0.1, 0.55)) if rng.random() < 0.8 else rng.uniform(-0.45, 0.45) * spot[3]
            at = spot[:2] + turn * off
            z = float(ground.sample(np.array([at[0] + origin[0]]), np.array([at[1] + origin[1]]))[0])
            if not np.isfinite(z):
                continue
            wide = float(np.clip(rng.lognormal(-1.25, 0.5), 0.12, 0.85))
            parts += garden.rock(np.array([at[0], z - wide * 0.25, -at[1]]), wide, wide * rng.uniform(0.7, 1.1), cells=(13, 8))["crag"]
    return parts
