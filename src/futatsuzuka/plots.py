from dataclasses import replace
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .grid import ORIGIN, Raster
from .mesh import inside_polygon

KINDS = ("block", "hip", "house", "premises", "garage")
WALLS = ("masonry", "retaining", "garden", "screen", "ditch")
REACH = 2.6
HOLD = 0.4
FAR = 60.0
BROAD, NEAR, ROUGH = 3.0, 1.25, 0.2
FADE = 1.0
PLAIN = ("cobble", "concrete", "block", "boards", "stucco", "rib", "panels")
CLOSE, LEAST = 1.5, 0.2


def painted(raster, outlines, lines=(), wide=HOLD):
    image = Image.new("1", raster.array.shape[::-1])
    draw = ImageDraw.Draw(image)
    for outline in outlines:
        row, col = raster.index(outline[:, 0], outline[:, 1])
        draw.polygon(list(zip(col.tolist(), row.tolist(), strict=True)), fill=1)
    for line in lines:
        row, col = raster.index(line[:, 0], line[:, 1])
        draw.line(list(zip(col.tolist(), row.tolist(), strict=True)), fill=1, width=max(round(2 * wide / raster.cell), 1))
    return np.array(image)


def eased(raster, held, broad=BROAD, near=NEAR, rough=ROUGH):
    good = np.isfinite(raster.array)
    share = np.clip(distance_transform_edt(good & ~held) * raster.cell / FADE, 0, 1)
    flat = np.where(good, raster.array, 0).astype(np.float32)

    def blurred(values, sigma):
        weight = gaussian_filter(good.astype(np.float32), sigma)
        return gaussian_filter(np.where(good, values, 0).astype(np.float32), sigma) / np.maximum(weight, 1e-3)

    rest = np.where(good, flat - blurred(flat, broad / raster.cell), 0)
    size = 2 * round(near / raster.cell) + 1
    count = np.maximum(uniform_filter(good.astype(np.float32), size), 1e-3)
    mean = uniform_filter(rest, size) / count
    spread = np.maximum(uniform_filter(rest * rest, size) / count - mean**2, 0)
    keep = spread / (spread + rough**2)
    calm = (uniform_filter(np.where(good, keep, 0), size) * rest + uniform_filter(np.where(good, (1 - keep) * mean, 0), size)) / count
    return Raster(np.where(good, flat + share * (calm - rest), raster.array).astype(np.float32), raster.west, raster.north, raster.cell)


def stretched(z, free):
    spots = np.full(z.shape, -1)
    spots[free] = np.arange(free.sum())
    count = int(free.sum())
    rows, cols, total, sides = [], [], np.zeros(count), np.zeros(count)
    for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        other, value = np.roll(spots, step, axis), np.roll(z, step, axis)
        edge = np.ones(z.shape, bool)
        edge[(slice(None),) * axis + (0 if step > 0 else -1,)] = False
        inner = free & edge & (other >= 0)
        outer = free & edge & (other < 0) & np.isfinite(value)
        rows.append(spots[inner])
        cols.append(other[inner])
        sides += np.bincount(spots[inner | outer], minlength=count)
        total += np.bincount(spots[outer], value[outer], minlength=count)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    table = coo_matrix((np.r_[np.full(len(rows), -1.0), sides + 1e-9], (np.r_[rows, np.arange(count)], np.r_[cols, np.arange(count)])), (count, count)).tocsr()
    out = z.copy()
    out[free] = spsolve(table, total + 1e-9 * np.nanmean(z), permc_spec="MMD_AT_PLUS_A")
    return out


def levelled(raster, things, held, road, reach=REACH, far=FAR, origin=ORIGIN):
    from .floors import distance

    array, near = raster.array.copy(), cKDTree(road.centre)
    for thing in things:
        if thing.kind not in KINDS or len(thing.points) < 3:
            continue
        ring = thing.points[:, :2] + origin
        if near.query(ring)[0].min() > far:
            continue
        lo, hi = ring.min(0) - reach - 1, ring.max(0) + reach + 1
        top, left = (int(v) for v in raster.index(lo[0], hi[1]))
        low, right = (int(v) + 2 for v in raster.index(hi[0], lo[1]))
        window = slice(max(top, 0), min(low, array.shape[0])), slice(max(left, 0), min(right, array.shape[1]))
        part = array[window]
        if not part.size:
            continue
        rows, cols = np.mgrid[window]
        spots = np.c_[raster.west + (cols.ravel() + 0.5) * raster.cell, raster.north - (rows.ravel() + 0.5) * raster.cell]
        free = (distance(spots, ring) < reach).reshape(part.shape) & ~held[window] & np.isfinite(part)
        if free.any() and (~free & np.isfinite(part)).any():
            array[window] = stretched(part.astype(float), free)
    return Raster(array, raster.west, raster.north, raster.cell)


def edged(thing, road, walks, raster, origin):
    line = thing.points[:, :2]
    p = np.concatenate([np.linspace(a, b, max(round(np.hypot(*(b - a)) / 0.25), 1), endpoint=False) for a, b in pairwise(line)] + [line[-1:]]) + origin
    gap, i = cKDTree(road.centre[:, :2]).query(p)
    if gap.min() > 14 or len(p) < 4:
        return None
    way = np.gradient(p, axis=0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
    side *= np.sign((side * (road.centre[i, :2] - p)).sum(1))[:, None]
    out = np.arange(0, CLOSE + 0.01, 0.125)
    spots = p[:, None] + side[:, None] * out[None, :, None]
    paved = np.any([inside_polygon(spots.reshape(-1, 2), walk).reshape(spots.shape[:2]) for walk in walks], axis=0) if len(walks) else np.zeros(spots.shape[:2], bool)
    reach = np.where(paved.any(1), out[paved.argmax(1)], np.nan)
    front = p + side * np.nan_to_num(reach + 0.4)[:, None]
    return p, side, reach, raster.sample(front[:, 0], front[:, 1])


def fronted(raster, things, walks, road, origin=ORIGIN):
    array, out = raster.array.copy(), []
    for thing in things:
        plain = thing.kind == "parting" or (thing.kind == "garden" and thing.style.split("+")[0] in PLAIN)
        found = edged(thing, road, walks, raster, origin) if plain and len(thing.points) > 1 else None
        near = np.isfinite(found[2]) & np.isfinite(found[3]) if found else np.zeros(1, bool)
        if not near.any():
            out.append(thing)
            continue
        p, side, reach, level = (part[near] for part in found)
        rise = raster.sample(p[:, 0], p[:, 1]) - level
        if near.mean() < 0.2 or np.nanmedian(rise) < LEAST:
            out.append(thing)
            continue
        lo, hi = p.min(0) - 2, p.max(0) + 2
        (top, low), (left, right) = (np.sort(v) for v in raster.index(np.array([lo[0], hi[0]]), np.array([hi[1], lo[1]])))
        rows, cols = np.mgrid[max(int(top), 0) : min(int(low) + 2, array.shape[0]), max(int(left), 0) : min(int(right) + 2, array.shape[1])].reshape(2, -1)
        at = np.c_[raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell]
        gap, i = cKDTree(p).query(at)
        ahead = ((at - p[i]) * side[i]).sum(1)
        take = (ahead > -0.45) & (ahead < reach[i] + 0.1) & (gap < np.hypot(ahead, 0.45))
        array[rows[take], cols[take]] = np.fmin(array[rows[take], cols[take]], level[i[take]] + 0.03)
        whole = near.mean() > 0.8
        out.append(replace(thing, high=thing.high + float(np.nanmedian(rise))) if whole else thing)
    return Raster(array, raster.west, raster.north, raster.cell), out


def tidied(raster, things, outlines, road, origin=ORIGIN):
    held = painted(raster, outlines, [thing.points[:, :2] + origin for thing in things if thing.kind in WALLS and len(thing.points) > 1])
    return levelled(eased(raster, held), things, held, road, origin=origin)
