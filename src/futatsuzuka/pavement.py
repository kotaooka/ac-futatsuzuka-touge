import itertools
from dataclasses import replace

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from . import footpath, hardware
from .grid import ORIGIN, Raster
from .hardware import UP
from .land import LIFT
from .mesh import dense_edge, inside_polygon, inside_road
from .verge import cyclist

TOPS = {"kerbwalk_brick": "bricktop", "kerbwalk_tar": "tartop", "kerbwalk_grey": "greytop"}
KINDS = ("kerbwalk", "kerbwalk_orange", *TOPS)
STEP = 0.5
ABOVE = 0.012
UNEVEN = 0.02
UNDER = 0.07
GUTTER = 0.45
DASH, GAP = 2.0, 1.5
PAINT = 0.004
DRAIN = 22.0
BRIM = 0.3
CLEAR = 0.6
NOSE = 0.7
TAPER = 1.5
MEET = 0.35
TOUCH = 0.6
BANK = 0.7


def pair(knots):
    half = len(knots) // 2
    front, back = np.asarray(knots[:half], float), np.asarray(knots[half:][::-1], float)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(front[:, :2], axis=0).T))]
    at = np.linspace(0, run[-1], max(round(run[-1] / STEP), 2) + 1)
    front, back = (np.stack([np.interp(at, run, line[:, k]) for k in range(3)], -1) for line in (front, back))
    away = back[:, :2] - front[:, :2]
    wide = np.hypot(*away.T)
    return front, back, away / wide[:, None], wide, at


def gutter_of(raster, front, side, origin):
    spots = [front[:, :2] + origin - side * k for k in (0.25, 0.45, 0.65)]
    return gaussian_filter1d(np.nanmin([raster.sample(*spot.T) for spot in spots], axis=0), 2.0, mode="nearest")


def settled(raster, strips, origin=ORIGIN):
    a = raster.array.copy()
    for knots in strips:
        front, back, side, wide, _ = pair(knots)
        low = gutter_of(raster, front, side, origin)
        spots = front[:, :2] + origin
        reach = wide.max() + 1.0
        (west, south), (east, north) = spots.min(0) - reach, spots.max(0) + reach
        cols = np.arange(max(int((west - raster.west) / raster.cell), 0), min(int((east - raster.west) / raster.cell) + 1, a.shape[1]))
        rows = np.arange(max(int((raster.north - north) / raster.cell), 0), min(int((raster.north - south) / raster.cell) + 1, a.shape[0]))
        x, y = np.meshgrid(raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell)
        flat = np.c_[x.ravel(), y.ravel()]
        gap, i = cKDTree(spots).query(flat)
        v = ((flat - spots[i]) * side[i]).sum(1)
        level = low[i] + np.where(v > 0, np.clip(v / wide[i], 0, 1) * back[i, 2] - UNDER, 0.0)
        inside = (gap < np.hypot(v, STEP * 0.75)) & (v > -GUTTER) & (v < wide[i] + BRIM)
        part = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        new = np.where(inside, np.fmin(part.ravel(), level), part.ravel())
        a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = new.reshape(part.shape)
    return Raster(a, raster.west, raster.north, raster.cell)


def tucked(raster, strips, origin=ORIGIN, under=0.05, start=0.35, beyond=0.15):
    a = raster.array.copy()
    for knots in strips:
        front, back, side, wide, _ = pair(knots)
        spots = front[:, :2] + origin
        low = raster.sample(*spots.T)
        reach = wide.max() + 1.0
        (west, south), (east, north) = spots.min(0) - reach, spots.max(0) + reach
        cols = np.arange(max(int((west - raster.west) / raster.cell), 0), min(int((east - raster.west) / raster.cell) + 1, a.shape[1]))
        rows = np.arange(max(int((raster.north - north) / raster.cell), 0), min(int((raster.north - south) / raster.cell) + 1, a.shape[0]))
        if not len(cols) or not len(rows):
            continue
        x, y = np.meshgrid(raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell)
        flat = np.c_[x.ravel(), y.ravel()]
        rail = np.linspace(0, 1, max(int(np.ceil(wide.max() / 0.4)), 2) + 1)
        across = start + (wide[:, None] + beyond - start) * rail
        grid = (spots[:, None] + side[:, None] * across[..., None]).reshape(-1, 2)
        level = (low[:, None] + front[:, 2:] + (back[:, 2] - front[:, 2])[:, None] * np.clip(across / wide[:, None], 0, 1) - under).ravel()
        gap, i = cKDTree(grid).query(flat, distance_upper_bound=0.33)
        near = np.isfinite(gap)
        near[near] = (((flat[near] - grid[i[near]]) * np.repeat(side, len(rail), 0)[i[near]]).sum(1) * np.where(i[near] % len(rail) == len(rail) - 1, 1, 0) < 0.05) & (((flat[near] - spots[i[near] // len(rail)]) * side[i[near] // len(rail)]).sum(1) > start - 0.05)
        part = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].ravel()
        part[near] = np.fmin(part[near], level[i[near]])
        a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = part.reshape(len(rows), len(cols))
    return Raster(a, raster.west, raster.north, raster.cell)


def levelled(raster, rings, barred=(), origin=ORIGIN, fall=0.015, brim=0.35, blend=2.5, shy=1.5):
    a = raster.array.copy()
    for ring in rings:
        ring, count = footpath.rims(np.asarray(ring, float))
        front = dense_edge(np.c_[ring[:count, :2], np.zeros(count)], STEP)[:, :2]
        low = gutter_of(raster, front, footpath.inward(front), origin)
        good = np.isfinite(low)
        if good.sum() < 4:
            continue
        low = gaussian_filter1d(np.interp(np.arange(len(low)), np.flatnonzero(good), low[good]), 5.0, mode="nearest")
        shape = ring[:, :2] + origin
        far = blend + brim
        (west, south), (east, north) = shape.min(0) - far, shape.max(0) + far
        cols = np.arange(max(int((west - raster.west) / raster.cell), 0), min(int((east - raster.west) / raster.cell) + 1, a.shape[1]))
        rows = np.arange(max(int((raster.north - north) / raster.cell), 0), min(int((raster.north - south) / raster.cell) + 1, a.shape[0]))
        x, y = np.meshgrid(raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell)
        flat = np.c_[x.ravel(), y.ravel()]
        edge = cKDTree(dense_edge(np.c_[np.vstack([shape, shape[:1]]), np.zeros(len(shape) + 1)], 0.25)[:, :2])
        inside = inside_polygon(flat, shape)
        out = np.where(inside, 0.0, edge.query(flat)[0])
        gap, near = cKDTree(front + origin).query(flat)
        level = low[near] + fall * np.minimum(gap, 6.0)
        share = 1 - np.clip((out - brim) / blend, 0, 1)
        share = share * share * (3 - 2 * share)
        ahead = ~inside & (((flat - front[near] - origin) * footpath.inward(front)[near]).sum(1) < 0)
        share[ahead] = 0
        close = 1 - np.clip((out - brim) / shy, 0, 1)
        for other in barred:
            held = ~inside & ~ahead & inside_polygon(flat, other)
            share[held] = np.minimum(share[held], (close * close * (3 - 2 * close))[held])
        part = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        old = part.ravel()
        new = np.where(share > 0, old + (level - old) * share, old)
        a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = new.reshape(part.shape)
    return Raster(a, raster.west, raster.north, raster.cell)


def bermed(raster, strips, barred=(), road=None, origin=ORIGIN, under=0.015, brim=0.35, slope=0.12, reach=3.0, deep=1.2):
    a = raster.array.copy()
    pieces = [pair(knots) for knots in strips]
    for front, back, side, _, _ in pieces:
        top = gutter_of(raster, front, side, origin) + back[:, 2] - under
        rim = back[:, :2] + origin
        lack = top - np.nanmin([raster.sample(*(rim + side * k).T) for k in (0.4, 0.8)], axis=0)
        good = np.isfinite(lack)
        lack = maximum_filter1d(np.where(good, np.maximum(lack, 0), 0), 5)
        steep = np.where(lack < deep, np.maximum(slope, lack / reach), BANK)
        far = reach + brim + 1.0
        (west, south), (east, north) = rim.min(0) - far, rim.max(0) + far
        cols = np.arange(max(int((west - raster.west) / raster.cell), 0), min(int((east - raster.west) / raster.cell) + 1, a.shape[1]))
        rows = np.arange(max(int((raster.north - north) / raster.cell), 0), min(int((raster.north - south) / raster.cell) + 1, a.shape[0]))
        x, y = np.meshgrid(raster.west + (cols + 0.5) * raster.cell, raster.north - (rows + 0.5) * raster.cell)
        flat = np.c_[x.ravel(), y.ravel()]
        gap, i = cKDTree(rim).query(flat, distance_upper_bound=far)
        seen = np.flatnonzero(np.isfinite(gap))
        i, gap = i[seen], gap[seen]
        v = ((flat[seen] - rim[i]) * side[i]).sum(1)
        ends = (i == 0) | (i == len(rim) - 1)
        use = good[i] & (v > 0.02) & (~ends | (gap < np.hypot(v, STEP * 0.75)))
        seen, i, v = seen[use], i[use], v[use]
        if not len(seen):
            continue
        free = np.ones(len(seen), bool)
        spots = flat[seen]
        for shape in barred:
            if ((spots.max(0) > shape.min(0)) & (spots.min(0) < shape.max(0))).all():
                free &= ~inside_polygon(spots, shape)
        for other, far_side, *_ in pieces:
            ring = np.r_[other[:, :2], far_side[::-1, :2]] + origin
            if ((spots.max(0) > ring.min(0)) & (spots.min(0) < ring.max(0))).all():
                free &= ~inside_polygon(spots, ring)
        if road is not None:
            free &= ~inside_road(road, spots)
        seen, i, v = seen[free], i[free], v[free]
        level = top[i] - np.maximum(v - brim, 0) * steep[i]
        part = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        new = part.ravel().copy()
        new[seen] = np.where(level - new[seen] < 1.25 * deep, np.fmax(new[seen], level), new[seen])
        a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = new.reshape(part.shape)
    return Raster(a, raster.west, raster.north, raster.cell)


def lowered(road, raster, strips, origin=ORIGIN, inner=1.4, fade=0.8, run=9.0, deep=0.35):
    if not strips:
        return road
    pieces = [pair(knots) for knots in strips]
    front = np.concatenate([piece[0][:, :2] for piece in pieces]) + origin
    side = np.concatenate([piece[2] for piece in pieces])
    spots = road.position(np.linspace(0, 1, road.heights.shape[1]))
    flat = spots.reshape(-1, 2)
    gap, near = cKDTree(front).query(flat)
    away = ((flat - front[near]) * side[near]).sum(1)
    short = flat - side[near] * (np.maximum(away + 0.35, 0) * (np.abs(away) < run))[:, None]
    z = raster.sample(short[:, 0], short[:, 1]).reshape(road.heights.shape)
    middle = road.heights[:, [road.heights.shape[1] // 2]]
    drop = z - road.heights
    step = np.hypot(*np.diff(road.centre, axis=0).T).mean()
    seen = np.isfinite(drop) & (np.abs(drop) < deep)
    size = 2.5 / step
    level = gaussian_filter1d(np.where(seen, z - middle, 0.0), size, axis=0, mode="nearest") / np.maximum(gaussian_filter1d(seen.astype(float), size, axis=0, mode="nearest"), 1e-6)
    drop = np.where(seen, middle + level - road.heights, 0.0)
    past = np.sqrt(np.maximum(gap**2 - away**2, 0))
    share = np.clip((away + inner) / fade, 0, 1) * np.clip((run - past) / 6.0, 0, 1) * (np.abs(away) < run)
    share = share * share * (3 - 2 * share)
    return replace(road, heights=road.heights + gaussian_filter1d(np.minimum(drop, 0) * share.reshape(drop.shape), 1.5 / step, axis=0, mode="nearest"))


def fronts(rows):
    out = [pair(knots)[0][:, :2] for _, kind, knots in rows if kind in KINDS]
    for _, kind, knots in rows:
        if kind == "brickwalk":
            ring, count = footpath.rims(np.asarray(knots, float))
            out.append(ring[:count, :2])
    return out


def kept(line, front, clear=CLEAR, run=2.0):
    step = np.hypot(*np.diff(line, axis=0).T).mean()
    gap, near = cKDTree(front).query(line, distance_upper_bound=clear * 3)
    short = np.where(np.isfinite(gap), np.maximum(clear - gap, 0), 0)
    if not short.any():
        return line
    size = max(round(run / step), 1)
    push = gaussian_filter1d(maximum_filter1d(short, 4 * size + 1), size)
    way = np.gradient(line, axis=0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    hit = np.flatnonzero(short > 0)
    away = np.sign(np.median(((line[hit] - front[near[hit]]) * side[hit]).sum(1)))
    return line + side * away * push[:, None]


def outline(knots):
    return np.asarray(knots, float)[:, :2]


def painted(line, side, ground, origin, free=(False, False)):
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    out = []
    for start in np.arange(NOSE + 0.1 if free[0] else 0.4, run[-1] - DASH - (NOSE if free[1] else 0), DASH + GAP):
        at = np.linspace(start, start + DASH, 5)
        piece = np.stack([np.interp(at, run, line[:, k]) for k in range(3)], -1)
        if piece[:, 2].min() < 0.07:
            continue
        across = np.stack([np.interp(at, run, side[:, k]) for k in range(2)], -1)
        high = piece[:, 2:] + LIFT
        flat = np.ones((len(at), 1))
        turn = np.radians(np.linspace(0, 90, 5))
        small = np.minimum(footpath.ROUND, piece[:, 2:] * 0.9)
        x = np.concatenate([flat * -0.012, small * (1 - np.cos(turn)), flat * (footpath.STONE - 0.01)], 1)
        y = np.concatenate([high * 0.45, high - small * (1 - np.sin(turn)), high], 1)
        x[:, :3] -= PAINT
        y[:, 2:] += PAINT
        p, _, n, t = footpath.swept(piece, across, np.stack([x, y], -1), np.linspace(0, 1, 7), ground, origin)
        uv = np.stack(np.broadcast_arrays(np.linspace(0.02, 0.98, 7)[None], (at[:, None] - start) / DASH * 0.96 + 0.02), -1)
        out.append((p, uv.reshape(-1, 2), n, t))
    return out


def loose(rows):
    strips = [(i, pair(knots)) for i, (_, kind, knots) in enumerate(rows) if kind in KINDS]
    ends = [(i, k, (front[k, :2] + back[k, :2]) / 2) for i, (front, back, *_) in strips for k in (0, -1)]
    rings = [np.asarray(knots, float)[:, :2] for name, kind, knots in rows if kind == "brickwalk" or name.startswith("bridge_")]
    out, met = {i: [True, True] for i, _ in strips}, []
    for a, (i, k, spot) in enumerate(ends):
        for b, (j, other, there) in enumerate(ends):
            if i != j and np.hypot(*(spot - there)) < MEET:
                out[i][k] = False
                met += [((i, k), (j, other))] if a < b else []
        if any(footpath.beside(spot[None], p, q)[0] < TOUCH for ring in rings for p, q in zip(ring, np.roll(ring, -1, 0), strict=True)):
            out[i][k] = False
    return out, met


def eased(rows):
    free, met = loose(rows)
    made = {i: pair(rows[i][2]) for i in free}

    def bent(i, k, column, level, reach, lower=False):
        front, back, *_, at = made[i]
        line = (front, back)[column]
        gap = np.clip((at if k == 0 else at[-1] - at) / min(reach, at[-1] / 2), 0, 1)
        share = 1 - gap * gap * (3 - 2 * gap)
        new = line[:, 2] + (level - line[k, 2]) * share
        line[:, 2] = np.minimum(new, line[:, 2]) if lower else new

    for (i, k), (j, other) in met:
        for column in (0, 1):
            level = (made[i][column][k, 2] + made[j][column][other, 2]) / 2
            bent(i, k, column, level, TAPER)
            bent(j, other, column, level, TAPER)
    for i, ends in free.items():
        for k in (0, -1):
            if ends[k]:
                bent(i, k, 1, min(made[i][0][k, 2] + 0.01, made[i][1][k, 2]), TAPER, True)
    return [(name, kind, np.r_[made[i][0], made[i][1][::-1]] if i in made else knots) for i, (name, kind, knots) in enumerate(rows)]


def nose(run, corner):
    left = np.clip(corner - run, 0, corner)
    return corner - np.sqrt(np.maximum(corner**2 - left**2, 0))


def rounded(front, back, side, wide, at, free):
    corner = [min(NOSE, wide[k] * 0.4, at[-1] * 0.2) if ends else 0.0 for k, ends in zip((0, -1), free, strict=True)]
    turn = 1 - np.cos(np.radians(np.linspace(0, 90, 7)))
    stone = footpath.STONE

    def stations(edge):
        first = [edge + (corner[0] - edge) * turn] if free[0] else [[0.0]]
        last = [at[-1] - edge - (corner[1] - edge) * turn[::-1]] if free[1] else [[at[-1]]]
        low, high = first[0][-1], last[0][0]
        inner = at[(at > low + 0.1) & (at < high - 0.1)]
        return np.concatenate([first[0], inner, last[0]])

    def laid(run, edge):
        lines = [np.stack([np.interp(run, at, line[:, k]) for k in range(line.shape[1])], -1) for line in (front, back, side)]
        inset = np.zeros(len(run))
        for size, ends, gap in zip(corner, free, (run, at[-1] - run), strict=True):
            if ends:
                inset = np.maximum(inset, nose(gap - edge, size - edge))
        return *lines, np.interp(run, at, wide), inset

    top_run, rim_run = stations(stone), stations(0.0)
    f, b, s, w, inset = laid(top_run, stone)
    top = (f, b, s, w, top_run, inset + stone)
    f, _, s, w, inset = laid(rim_run, 0.0)
    pieces, sides, places = [f[:, :2] + s * inset[:, None]], [s], [np.c_[rim_run, inset]]
    for k, ends in ((0, free[0]), (-1, free[1])):
        if ends:
            off = np.linspace(inset[k], w[k], max(round((w[k] - inset[k]) / 0.25), 1) + 1)[1:]
            line = f[k, :2] + s[k] * off[:, None]
            way = f[1 if k == 0 else -1, :2] - f[0 if k == 0 else -2, :2]
            way = way - s[k] * (way @ s[k])
            inner = np.tile(way / np.hypot(*way) * (1 if k == 0 else -1), (len(off), 1))
            block = (line, inner, np.c_[np.full(len(off), rim_run[k]), off])
            if k == 0:
                pieces, sides, places = ([part[::-1], *old] for part, old in zip(block, (pieces, sides, places), strict=True))
            else:
                pieces, sides, places = ([*old, part] for part, old in zip(block, (pieces, sides, places), strict=True))
    line, inner, place = (np.concatenate(part) for part in (pieces, sides, places))
    normal = footpath.inward(line)
    return top, line, normal * np.sign((normal * inner).sum(1).mean()), place


def combed(front, side, at, plan, off, sharp=20.0, straight=8.0, look=3.0, most=9.0):
    out = np.stack(np.broadcast_arrays(off, at[:, None]), -1).copy()
    way = hardware.unit(np.gradient(front[:, :2], np.maximum.accumulate(at + np.arange(len(at)) * 1e-6), axis=0))
    for order in (np.arange(len(at)), np.arange(len(at))[::-1]):
        gone = np.abs(at[order] - at[order[0]])
        for k in np.flatnonzero(gone < min(most, gone[-1] / 2)):
            ahead = order[(gone >= gone[k]) & (gone <= gone[k] + look)]
            here = order[k]
            if (way[ahead] @ way[here]).min() > np.cos(np.radians(straight)) and abs(side[here] @ way[here]) < 0.2:
                if way[order[0]] @ way[here] < np.cos(np.radians(sharp)):
                    rest = order[:k]
                    away = plan[rest] - front[here, :2]
                    across = np.array([-way[here, 1], way[here, 0]])
                    out[rest] = np.stack([away @ (across * np.sign(across @ side[here])), at[here] + away @ way[here]], -1)
                break
    return out


def surface(front, back, side, wide, at, ground, origin, inset=None):
    low = ground.sample(*(front[:, :2] + origin).T)
    first, last = low + front[:, 2] + LIFT, low + back[:, 2] + LIFT
    start = np.full(len(at), footpath.STONE) if inset is None else inset
    off = start[:, None] + (wide - start)[:, None] * np.linspace(0, 1, 5)
    share = (off - footpath.STONE) / (wide[:, None] - footpath.STONE)
    plan = front[:, None, :2] + side[:, None] * off[..., None]
    rough = ground.sample((plan[..., 0] + origin[0]).ravel(), (plan[..., 1] + origin[1]).ravel()).reshape(off.shape)
    z = first[:, None] + (last - first)[:, None] * share
    z[:, 1:] += np.clip(rough + ABOVE - z, 0, UNEVEN)[:, 1:]
    p = np.stack([plan[..., 0], z, -plan[..., 1]], -1)
    n = hardware.unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    n = n * np.sign(n[..., 1:2])
    uv = combed(front, side, at, plan, off) / footpath.PAVED
    top = hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(*off.shape))
    lip = np.stack([p[:, -1], p[:, -1] - UP * 0.45], 1)
    out = np.repeat(np.c_[side[:, 0], np.zeros(len(side)), -side[:, 1]], 2, 0)
    band = np.stack(np.broadcast_arrays(np.array(footpath.BANDS["back"])[None], at[:, None] / (footpath.JOINT * footpath.REPEAT)), -1)
    return top, hardware.wound(lip.reshape(-1, 3), band.reshape(-1, 2), out, hardware.lattice(len(lip), 2))


def rimmed(front, back, wide, at, line, place, ground, origin):
    run, off = place.T
    here = np.stack([np.interp(run, at, front[:, k]) for k in range(3)], -1)
    low = ground.sample(*(here[:, :2] + origin).T)
    share = np.clip((off - footpath.STONE) / (np.interp(run, at, wide) - footpath.STONE), 0, 1)
    under = ground.sample(*(line + origin).T)
    high = low + here[:, 2] + (np.interp(run, at, back[:, 2]) - here[:, 2]) * share
    return np.c_[line, np.maximum(high - under, 0.012)]


def ended(front, back, side, ground, origin, free=(False, False)):
    out = []
    low = ground.sample(*(front[:, :2] + origin).T)
    for i, sign in ((0, -1), (-1, 1)):
        if free[i]:
            continue
        way = np.array([side[i, 1], -side[i, 0]])
        run = front[1 if i == 0 else -1, :2] - front[0 if i == 0 else -2, :2]
        way = way if way @ run * sign > 0 else -way
        q = np.array([[*front[i, :2], low[i] + front[i, 2] + LIFT], [*back[i, :2], low[i] + back[i, 2] + LIFT]])
        top = np.c_[q[:, 0], q[:, 2], -q[:, 1]]
        out.append(hardware.wound(np.r_[top - UP * 0.4, top], np.array([[0.8, 0.0], [0.8, 0.5], [1.0, 0.0], [1.0, 0.5]]), np.tile([way[0], 0.0, -way[1]], (4, 1)), np.array([[0, 1, 3], [0, 3, 2]])))
    return out


def drains(front, side, at, ground, origin):
    out = []
    for start in np.arange(DRAIN * 0.4, at[-1] - 1.5, DRAIN):
        i = int(np.searchsorted(at, start))
        way = hardware.unit(front[i + 1, :2] - front[i, :2])
        middle = front[i, :2] - side[i] * 0.2
        plan = np.array([middle + way * a * 0.45 + side[i] * b * 0.17 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        z = ground.sample(*(plan + origin).T) + 0.016
        out.append(hardware.wound(np.c_[plan[:, 0], z, -plan[:, 1]], np.array([[0, 0], [1, 0], [1, 0.4], [0, 0.4]], float), np.tile(UP, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return out


def parts(kind, knots, ground, origin=ORIGIN, free=(False, False)):
    front, back, side, wide, at = pair(knots)
    if any(free):
        shape, line, inner, place = rounded(front, back, side, wide, at, free)
        top, lip = surface(*shape[:5], ground, origin, shape[5])
        kerb = footpath.kerb(rimmed(front, back, wide, at, line, place, ground, origin), inner, ground, origin)
    else:
        top, lip = surface(front, back, side, wide, at, ground, origin)
        kerb = footpath.kerb(front, side, ground, origin)
    made = {"kerb": [*kerb, lip, *ended(front, back, side, ground, origin, free)], TOPS.get(kind, "plainwalk"): [top]}
    grates = drains(front, side, at, ground, origin)
    if grates:
        made["grate"] = grates
    paint = painted(front, side, ground, origin, free) if kind.endswith("orange") else []
    if paint:
        made["kerb_orange"] = paint
    return made


def pickets(foot, high=1.1, gap=0.13):
    out = []
    for at in foot:
        out.append(hardware.block(at + UP * (high - 0.4) / 2, ([1, 0, 0], UP, [0, 0, 1]), (0.06, high + 0.4, 0.06)))
    for a, b in itertools.pairwise(foot):
        long = np.linalg.norm(b - a)
        out += [hardware.rod(a + UP * y, b + UP * y, 0.021, 6) for y in (0.16, high - 0.03)]
        out += [hardware.rod(a + (b - a) * f + UP * 0.16, a + (b - a) * f + UP * (high - 0.03), 0.009, 4) for f in np.arange(1, int(long / gap)) / int(long / gap)]
    return {"pipe_white": out}


def pictures(picture, grain):
    rng = np.random.default_rng(613)
    size = 512
    worn = footpath.noise(rng, (size, size), 9) + 0.8 * footpath.noise(rng, (size, size), 2.2) + 0.5 * footpath.noise(rng, (size, size), (50, 14))
    grain = np.asarray(Image.fromarray(np.clip(grain * 128, 0, 255).astype(np.uint8).squeeze()).resize((size, size))).astype(float)
    grain = (grain if grain.ndim == 3 else grain[..., None]) / 128
    stone = np.array([112, 105, 94]) * grain
    paint = np.array([176, 100, 52]) * (0.7 + 0.3 * grain) * (1 - 0.1 * np.clip(worn[..., None], -1, 1))
    x = np.linspace(0, 1, size)[None, :, None]
    share = 1 / (1 + np.exp(-(worn[..., None] - 0.95 + 1.4 * np.exp(-(((x - 0.45) / 0.12) ** 2)) - 0.35) * 6))
    ink = np.asarray(cyclist()).astype(float)
    rub = footpath.noise(rng, ink.shape, 3) + 0.7 * footpath.noise(rng, ink.shape, 12)
    shade = 196 + 9 * footpath.noise(rng, ink.shape, 5)
    alpha = np.clip(ink * (1 - 0.75 / (1 + np.exp(-(rub - 2.1) * 5))), 0, 255)
    navi = Image.fromarray(np.dstack([shade, shade, shade * 0.98, alpha]).clip(0, 255).astype(np.uint8), "RGBA")
    return {"kerb_orange": picture(paint * (1 - share) + stone * share), "navi": navi}
