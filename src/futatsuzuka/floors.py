from dataclasses import replace

import numpy as np

from . import houses
from .grid import ORIGIN, Raster
from .mesh import inside_polygon

KINDS = ("block", "hip", "house", "premises")
ABOVE = 0.03
STEEP = 1.0
HEAD = 2.3
APRON = 0.7
FAR = 4.0
SHY = 0.3
MOST = 1.6
EAVES = 0.35
LOW = 3.2
CLOSE = 0.8
ATTACHED = ("garage",)


def around(ring, out=0.35, count=9):
    middle = ring.mean(0)
    spots = []
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        way = (b - a) / max(np.hypot(*(b - a)), 1e-6)
        side = np.array([way[1], -way[0]])
        side = side if side @ ((a + b) / 2 - middle) > 0 else -side
        spots.append(a + (b - a) * np.linspace(0, 1, count)[:, None] + side * out)
    return np.concatenate(spots)


def beneath(ring, wide, step=0.05):
    lo, hi = ring.min(0) - wide, ring.max(0) + wide
    x, y = np.meshgrid(np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step))
    spots = np.c_[x.ravel(), y.ravel()]
    return spots[distance(spots, ring) < wide]


def touches(ring, outline):
    return bool((outline.max(0) > ring.min(0)).all() and (outline.min(0) < ring.max(0)).all())


def pulled(points, outline, shy=SHY):
    ring = points[:, :2]
    middle = ring.mean(0)
    spots = beneath(ring, shy)
    spots = spots[inside_polygon(spots, outline)]
    if not len(spots):
        return points
    choices = []
    for k in range(len(ring)):
        a, b = ring[k], ring[(k + 1) % len(ring)]
        way = (b - a) / max(np.hypot(*(b - a)), 1e-6)
        side = np.array([-way[1], way[0]])
        side = side if side @ (middle - a) > 0 else -side
        choices.append((float(((spots - a) @ side).max()) + shy, k, side))
    deep, k, side = min(choices, key=lambda choice: choice[0])
    if not 0 < deep < MOST:
        return points
    points = points.copy()
    points[[k, (k + 1) % len(ring)], :2] += side * deep
    return points


def follows(thing, moves):
    for a, b, shift in moves:
        way = b - a
        share = np.clip((thing.points[:, :2] - a) @ way / (way @ way), 0, 1)
        if np.hypot(*(thing.points[:, :2] - a - share[:, None] * way).T).max() < CLOSE:
            points = thing.points.copy()
            points[:, :2] += shift
            return replace(thing, points=points)
    return thing


def cleared(things, paths, origin=ORIGIN):
    out, moves = [], []
    for thing in things:
        if thing.kind in KINDS and len(thing.points) == 4:
            points = thing.points
            shy = SHY + (EAVES if points[:, 2].min() - thing.base < LOW else 0)
            for outline in paths:
                outline = outline - origin
                if touches(np.vstack([points[:, :2] - shy, points[:, :2] + shy]), outline):
                    points = pulled(points, outline, shy)
            if points is not thing.points:
                shift = points[:, :2] - thing.points[:, :2]
                ring = thing.points[:, :2]
                moves += [(ring[k], ring[(k + 1) % 4], (shift[k] + shift[(k + 1) % 4]) / 2) for k in range(4) if np.hypot(*shift[k]) > 0 and np.hypot(*shift[(k + 1) % 4]) > 0]
                thing = replace(thing, points=points)
        out.append(thing)
    return [follows(thing, moves) if thing.kind in ATTACHED else thing for thing in out]


def floor_of(thing, ground, origin=ORIGIN):
    z = ground.sample(*(around(thing.points[:, :2]) + origin).T)
    z = z[np.isfinite(z)]
    if not len(z):
        return thing.base
    return max(min(z.max() + ABOVE, z.min() + STEEP, thing.points[:, 2].min() - HEAD), z.min(), thing.base)


def seated(things, ground, origin=ORIGIN):
    out = []
    for thing in things:
        if thing.kind in KINDS:
            thing = replace(thing, base=round(float(floor_of(thing, ground, origin)), 3), extra=dict(thing.extra))
        out.append(thing)
    return out


def distance(spots, ring):
    best = np.full(len(spots), np.inf)
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        way = b - a
        share = np.clip((spots - a) @ way / max(way @ way, 1e-9), 0, 1)
        best = np.minimum(best, np.hypot(*(spots - a - share[:, None] * way).T))
    best[inside_polygon(spots, ring)] = 0
    return best


def dug(raster, things, keep=(), origin=ORIGIN):
    a = raster.array.copy()
    for thing in things:
        if thing.kind not in KINDS:
            continue
        ring = thing.points[:, :2] + origin
        lo, hi = ring.min(0) - FAR, ring.max(0) + FAR
        cols = np.arange(max(int((lo[0] - raster.west) / raster.cell), 0), min(int((hi[0] - raster.west) / raster.cell) + 1, a.shape[1]))
        rows = np.arange(max(int((raster.north - hi[1]) / raster.cell), 0), min(int((raster.north - lo[1]) / raster.cell) + 1, a.shape[0]))
        if not len(cols) or not len(rows):
            continue
        part = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        if not (part > thing.base).any():
            continue
        x, y = np.meshgrid(raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell)
        spots = np.c_[x.ravel(), y.ravel()]
        level = thing.base - ABOVE + np.maximum(distance(spots, ring) - APRON, 0)
        level[distance(spots, ring) > FAR] = np.inf
        for outline in keep:
            if (outline.max(0) > lo).all() and (outline.min(0) < hi).all():
                level[inside_polygon(spots, outline)] = np.inf
        flat = part.ravel()
        part[:] = np.where(np.isfinite(flat), np.minimum(flat, level), flat).reshape(part.shape)
    return Raster(a, raster.west, raster.north, raster.cell)


def met(thing, k, outlines, deep):
    foot = list(houses.footings(thing, deep))[k]
    return any(inside_polygon(foot, outline).any() for outline in outlines)


def doorsteps(things, ground, origin=ORIGIN, paths=()):
    for thing in things:
        if thing.kind == "house":
            spots = houses.entrances(thing)[0]
            z, close = (ground.sample(at[:, 0] + origin[0], origin[1] - at[:, 2]) for at in (spots, houses.entrances(thing, 0.05)[0]))
            z = np.where(close > thing.base + 0.05, close, z)
            thing.extra["steps"] = [round(float(v), 3) if np.isfinite(v) else None for v in z]
            near = [outline - origin for outline in paths if touches(np.vstack([thing.points[:, :2] - FAR, thing.points[:, :2] + FAR]), outline - origin)]
            wide = [met(thing, k, near, houses.reach_of(thing.base, thing.base if v is None else v)) for k, v in enumerate(thing.extra["steps"])]
            thing.extra["short"] = [float(b) for b in wide]
            for k in np.flatnonzero([*(met(thing, k, near, houses.SHORT) for k in range(3)), wide[3]]):
                thing.extra["steps"][k] = houses.TAKEN
    return things


def corridor(road, margin=1.5, step=8):
    across = road.left - road.right
    across /= np.hypot(*across.T)[:, None]
    left, right = (road.left + across * margin)[::step], (road.right - across * margin)[::step]
    return [np.array([right[i], right[i + 1], left[i + 1], left[i]]) for i in range(len(left) - 1)]


def settled(raster, things, road, paths=(), wide=None, origin=ORIGIN, lanes=()):
    ground = raster if wide is None else wide(raster)
    taken = [*corridor(road, 0.0), *paths, *lanes]
    things = cleared(things, taken, origin)
    things = seated(things, ground, origin)
    raster = dug(raster, things, [*corridor(road), *paths], origin)
    return raster, doorsteps(things, raster if wide is None else wide(raster), origin, taken)
