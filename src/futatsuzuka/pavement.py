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
from .verge import cyclist

TOPS = {"kerbwalk_brick": "bricktop", "kerbwalk_tar": "tartop", "kerbwalk_grey": "greytop"}
KINDS = ("kerbwalk", "kerbwalk_orange", *TOPS)
STEP = 0.5
ABOVE = 0.012
UNDER = 0.07
GUTTER = 0.45
DASH, GAP = 2.0, 1.5
PAINT = 0.004
DRAIN = 22.0
BRIM = 0.3
CLEAR = 0.6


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


def painted(line, side, ground, origin):
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    out = []
    for start in np.arange(0.4, run[-1] - DASH, DASH + GAP):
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


def surface(front, back, side, wide, at, ground, origin):
    low = ground.sample(*(front[:, :2] + origin).T)
    first, last = low + front[:, 2] + LIFT, low + back[:, 2] + LIFT
    share = np.linspace(0, 1, 5)[None]
    off = footpath.STONE + (wide[:, None] - footpath.STONE) * share
    plan = front[:, None, :2] + side[:, None] * off[..., None]
    rough = ground.sample((plan[..., 0] + origin[0]).ravel(), (plan[..., 1] + origin[1]).ravel()).reshape(off.shape)
    z = first[:, None] + (last - first)[:, None] * share
    z[:, 1:] = np.maximum(z, rough + ABOVE)[:, 1:]
    p = np.stack([plan[..., 0], z, -plan[..., 1]], -1)
    n = hardware.unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    n = n * np.sign(n[..., 1:2])
    uv = np.stack(np.broadcast_arrays(off / footpath.PAVED, at[:, None] / footpath.PAVED), -1)
    top = hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(*off.shape))
    lip = np.stack([p[:, -1], p[:, -1] - UP * 0.45], 1)
    out = np.repeat(np.c_[side[:, 0], np.zeros(len(side)), -side[:, 1]], 2, 0)
    band = np.stack(np.broadcast_arrays(np.array(footpath.BANDS["back"])[None], at[:, None] / (footpath.JOINT * footpath.REPEAT)), -1)
    return top, hardware.wound(lip.reshape(-1, 3), band.reshape(-1, 2), out, hardware.lattice(len(lip), 2))


def ended(front, back, side, ground, origin):
    out = []
    low = ground.sample(*(front[:, :2] + origin).T)
    for i, sign in ((0, -1), (-1, 1)):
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


def parts(kind, knots, ground, origin=ORIGIN):
    front, back, side, wide, at = pair(knots)
    top, lip = surface(front, back, side, wide, at, ground, origin)
    made = {"kerb": [*footpath.kerb(front, side, ground, origin), lip, *ended(front, back, side, ground, origin)], TOPS.get(kind, "plainwalk"): [top]}
    grates = drains(front, side, at, ground, origin)
    if grates:
        made["grate"] = grates
    paint = painted(front, side, ground, origin) if kind.endswith("orange") else []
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
