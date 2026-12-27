import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import boulders, hardware, pavement, roadside
from .forecourt import BLOCKS, eased, mixed, noise, stepped, walled

UP = hardware.UP
PLINTH = 0.2
RIBS = 1.2
LOW = 0.6
FENCED = 0.55
PLAIN = (0.5, 0.5)
FACED = {"concrete": (None, 9.0), "split": ("wall_split", 0.45), "slats": ("wall_slat", 0.45), "stucco": ("face_white", 0.05), "brick": ("face_brick", 0.0)}
COURSE = 2.4
AGED = 3.0
SLATS = 1.3


def tube(points, radius, sides=8):
    from .shop import swept

    return swept(np.asarray(points), radius, sides)


def railing(foot, high=0.8):
    steel, collars = [], []
    for at in foot:
        steel.append(hardware.lathe(at, UP, [0.038, 0.038, 0.043, 0.043, 0.028, 0.0], [-0.4, high + 0.01, high + 0.01, high + 0.03, high + 0.048, high + 0.052], 16))
        collars.append(hardware.lathe(at, UP, [0.09, 0.09, 0.06], [-0.3, 0.02, 0.03], 14))
    low, top, middle = 0.17, high - 0.035, 0.17 + 0.43 * (high - 0.205)
    for a, b in itertools.pairwise(foot):
        long, way = np.linalg.norm(b - a), hardware.unit(b - a)
        size, reach = min(long / 2.9, 1.0), long / 2 - 0.1
        rail = lambda x, y, m=(a + b) / 2, way=way: m + way * np.atleast_1d(x)[:, None] + UP * np.atleast_1d(y)[:, None]
        corner = rail([-reach, reach, reach, -reach], [low, low, top, top])
        steel += [hardware.rod(corner[k], corner[(k + 1) % 4], 0.019, 10) for k in range(4)]
        turn = np.radians(np.linspace(0, 90, 11))
        for k in (-1, 1):
            steel.append(tube(rail(np.r_[k * reach, k * size * (0.05 + 0.24 * (1 - np.sin(turn)))], np.r_[middle, low + (middle - low) * np.cos(turn)]), 0.014))
            for y in (low + 0.07, top - 0.09):
                steel.append(hardware.block(rail(k * (reach + 0.045), y)[0], (way, UP, hardware.unit(np.cross(way, UP))), (0.09, 0.035, 0.05)))
        arc = np.radians(np.linspace(180, 0, 41))
        x = np.cos(arc)
        dip = 0.16 * (np.cos(np.clip(np.abs(x) / 0.2, 0, 1) * np.pi) + 1) / 2
        steel.append(tube(rail(0.48 * size * x, middle + (top - middle) * np.clip(np.sin(arc) * 0.97 - dip / (top - middle) * 0.75, 0, None)), 0.014))
    return {"pipe_forest": steel, "wall_concrete": collars}


def ornate(foot, high, wide=0.26):
    out = {"grave": [], "pipe_teal": [], "net_birds": []}
    for at, way in zip(foot, hardware.unit(np.gradient(foot, axis=0) * [1, 0, 1])):
        axes = (way, UP, np.cross(way, UP))
        out["grave"].append(hardware.block(at + UP * (high - 0.3) / 2, axes, (wide, high + 0.3, wide * 0.8), uv=PLAIN, spread=0.4))
        out["grave"].append(hardware.lathe(at, UP, [0.095, 0.092, 0.075, 0.045, 0.0], [high - 0.01, high + 0.03, high + 0.07, high + 0.095, high + 0.105], 18))
    top, low = high - 0.07, 0.14
    for a, b in itertools.pairwise(foot):
        long, way = np.linalg.norm(b - a), hardware.unit(b - a)
        axes = (way, UP, hardware.unit(np.cross(way, UP)))
        reach = long / 2 - wide / 2
        middle = (a + b) / 2
        out["pipe_teal"] += [hardware.block(middle + UP * y, axes, (2 * reach, deep, 0.06)) for y, deep in ((top, 0.1), (low, 0.08))]
        out["pipe_teal"] += [hardware.block(middle + way * x + UP * (top + low) / 2, axes, (0.035, top - low, 0.05)) for x in (-reach + 0.03, 0.0, reach - 0.03)]
        for x0, x1 in ((-reach, 0.0), (0.0, reach)):
            corners = [middle + way * x + UP * y for x, y in ((x0, low), (x1, low), (x1, top), (x0, top))]
            for face in (axes[2], -axes[2]):
                n = np.tile(face, (4, 1))
                out["net_birds"].append(hardware.wound(np.array(corners) + face * 0.004, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), n, np.array([[0, 1, 2], [0, 2, 3]])))
    return out


def slim(foot, high):
    steel = [hardware.lathe(at, UP, [0.038, 0.038, 0.026, 0.0], [-0.3, high, high + 0.015, high + 0.02], 14) for at in foot]
    steel += [hardware.rod(a + UP * high * y, b + UP * high * y, 0.021, 10) for a, b in itertools.pairwise(foot) for y in (0.93, 0.6, 0.27)]
    return {"steel": steel}


def beams(foot, high):
    steel = []
    for at, way in zip(foot, hardware.unit(np.gradient(foot, axis=0) * [1, 0, 1])):
        steel.append(hardware.block(at + UP * (high - 0.4) / 2, (way, UP, np.cross(way, UP)), (0.13, high + 0.2, 0.09)))
    for a, b in itertools.pairwise(foot):
        steel += [hardware.rod(a + UP * y, b + UP * y, thick, 14) for y, thick in ((high - 0.07, 0.07), (high * 0.5, 0.057))]
    for end, inner in ((foot[0], foot[1]), (foot[-1], foot[-2])):
        steel += [hardware.lathe(end + UP * y, end - inner, [thick, thick, thick * 0.72, 0.0], [-0.02, 0.09, 0.115, 0.12], 14) for y, thick in ((high - 0.07, 0.07), (high * 0.5, 0.057))]
    return {"pipe_mint": steel}


def wall(foot, high, style):
    if style == "cobble":
        return bank(foot, high)
    if style == "boards":
        return boards(foot, high)
    if style == "panels":
        return panels(foot, high)
    skin, _, more = style.partition("+")
    if skin in FACED:
        top = high - FENCED if more else high
        made = faced(foot, top, *FACED[skin])
        for key, parts in (pavement.pickets(foot + UP * top, FENCED).items() if more else ()):
            made.setdefault(key, []).extend(parts)
        return made
    out, run = {}, 0.0
    top = LOW if more else high
    name, sheet = {"rib": ("wall_rib", RIBS), "block": ("wall_block", BLOCKS)}[skin]
    for a, b, level in zip(foot[:-1], foot[1:], stepped(foot), strict=True):
        a, b = a * [1, 0, 1] + UP * level, b * [1, 0, 1] + UP * level
        out.setdefault("wall_concrete", []).extend(walled(a, b, -0.6, PLINTH, 0.17, 2.0, run))
        out.setdefault(name, []).extend(walled(a, b, PLINTH, top - 0.05, 0.12, sheet, run))
        out["wall_concrete"].extend(walled(a, b, top - 0.05, top, 0.15, 2.0, run))
        run += np.linalg.norm(b - a)
        if more:
            for key, parts in pavement.pickets(np.array([a, b]) + UP * top, high - top).items():
                out.setdefault(key, []).extend(parts)
    return out


def faced(foot, high, name, base):
    out, run = {"wall_aged": []}, 0.0
    base = min(base, high)
    for a, b in itertools.pairwise(foot):
        out["wall_aged"].extend(walled(a, b, -0.6, base, 0.2, AGED, run))
        if name:
            deep, sheet = (0.05, SLATS) if name == "wall_slat" else (0.17, COURSE)
            out.setdefault(name, []).extend(walled(a, b, base, high, deep, sheet, run))
        run += np.linalg.norm(b - a)
    return out


def split(rng, size=1024):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * COURSE
    row = (y / 0.3).astype(int)
    shift = x + 0.4 * (row % 2)
    col = (shift / 0.8).astype(int) % 3
    tone = rng.normal(1.0, 0.07, (8, 3))[row, col]
    near = np.minimum(np.minimum(y % 0.3, 0.3 - y % 0.3), np.minimum(shift % 0.8, 0.8 - shift % 0.8))
    rough = 0.10 * noise(rng, (size, size), 3) + 0.08 * noise(rng, (size, size), 9)
    lit = np.clip(near / 0.03, 0, 1)
    face = np.array([192, 181, 166]) * (tone * (0.93 + rough))[..., None] * (0.72 + 0.28 * lit)[..., None]
    joint = near < 0.006 + 0.002 * noise(rng, (size, size), 6)
    face = np.where(joint[..., None], np.array([96, 92, 86]), face)
    stain = np.clip(0.5 * noise(rng, (size, size), (60, 8)) - 0.35, 0, 0.7)[..., None]
    return np.clip(face * (1 - stain) + np.array([86, 72, 58]) * stain, 0, 255)


def slats(rng, size=512):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * SLATS
    board = (x / 0.065).astype(int)
    tone = rng.normal(1.0, 0.1, 21)[board % 20]
    face = np.array([128, 110, 98]) * (tone * (1 + 0.08 * noise(rng, (size, size), (40, 1.5))))[..., None]
    face = np.where((x % 0.065 < 0.006)[..., None], 34.0, face)
    gap = np.abs((y - 0.09) % 0.225 - 0.0)
    pole = gap < 0.03
    round_ = np.sin(np.pi * np.clip(gap / 0.03, 0, 1))[..., None]
    face = np.where(pole[..., None], np.array([142, 124, 104]) * (0.55 + 0.5 * round_), face)
    face = np.where(((gap >= 0.03) & (gap < 0.042))[..., None], face * 0.6, face)
    return np.clip(face, 0, 255)


def boards(foot, high):
    out = {"wall_metal": [], "steel": []}
    for a, b in itertools.pairwise(foot):
        long, way = np.linalg.norm(b - a), hardware.unit(b - a)
        axes = (way, UP, np.cross(way, UP))
        out["wall_metal"].append(hardware.block((a + b) / 2 + UP * (high - 0.3) / 2, axes, (long, high + 0.3, 0.03), uv=PLAIN, spread=0.45))
        count = max(round(long / 0.5), 1)
        for f in np.arange(count) / count:
            out["steel"].append(hardware.block(a + (b - a) * f + UP * (high - 0.25) / 2, axes, (0.055, high + 0.3, 0.1)))
        out["steel"].append(hardware.block((a + b) / 2 + UP * (high - 0.02), axes, (long, 0.05, 0.06)))
    return out


def panels(foot, high, wide=0.5, rib=0.045):
    out, run = {"wall_zinc": []}, 0.0
    for a, b, level in zip(foot[:-1], foot[1:], stepped(foot), strict=True):
        a, b = a * [1, 0, 1] + UP * level, b * [1, 0, 1] + UP * level
        long, way = np.linalg.norm(b - a), hardware.unit(b - a)
        axes = (way, UP, np.cross(way, UP))
        out["wall_zinc"] += walled(a, b, -0.3, high, 0.02, high + 0.3, run)
        for f in np.arange(max(round(long / wide), 1)) * wide / long:
            for lean in (0.0, 0.07):
                out["wall_zinc"].append(hardware.block(a + (b - a) * f + way * lean + UP * (high - 0.3) / 2, axes, (0.03, high + 0.3, rib + 0.03), uv=PLAIN, spread=0.45))
        run += long
    return out


def bank(foot, high, deep=0.42, proud=0.07, sheet=2.4):
    way = hardware.unit(np.gradient(foot, axis=0) * [1, 0, 1])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))]
    s = np.linspace(0, run[-1], max(round(run[-1] / 0.07), 2))
    path, way = (np.stack([np.interp(s, run, line[:, k]) for k in range(3)], -1) for line in (foot, way))
    side = hardware.unit(np.cross(way, UP))
    a = np.linspace(0, np.pi, 11)
    x = np.r_[np.full(6, 0.5), 0.5 * np.cos(a), np.full(6, -0.5)] * deep
    y = np.r_[np.linspace(-0.3, high - 0.16, 6), high - 0.12 + 0.12 * np.sin(a), np.linspace(high - 0.16, -0.3, 6)]
    end = np.clip(np.minimum(s, s[-1] - s) / 0.35, 0, 1)
    end = np.sqrt(1 - (1 - end) ** 2)
    across = x[None] * (0.35 + 0.65 * end[:, None])
    rise = np.where(y > 0, y, 0)[None] * (0.55 + 0.45 * end[:, None]) + np.minimum(y, 0)[None]
    p = path[:, None] + across[..., None] * side[:, None] + rise[..., None] * UP
    over = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    uv = np.stack(np.broadcast_arrays(s[:, None], -over[None]), -1) / sheet
    normal = hardware.unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    outward = p - path[:, None] - UP * high * 0.4
    normal = normal * np.sign((normal * outward).sum(-1, keepdims=True))
    height, _ = boulders.cobbles(uv[..., 0], uv[..., 1])
    p = p + normal * (proud * height)[..., None]
    made = [hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2]))]
    for i, ahead in ((0, -way[0]), (-1, way[-1])):
        ring = np.r_[[p[i].mean(0)], p[i]]
        k = np.arange(1, len(ring) - 1)
        made.append(hardware.wound(ring, np.c_[(ring - ring[0]) @ side[i], -ring[:, 1]] / sheet, np.tile(ahead, (len(ring), 1)), np.c_[np.zeros(len(k), int), k, k + 1]))
    return {"face_cobble": made}


def ribbed(picture, grain, rng, size=1024):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * RIBS
    row, col = (y / 0.2).astype(int), (x / 0.4).astype(int)
    tone = rng.normal(1.0, 0.05, (6, 3))[row, col]
    rib = np.abs((x / 0.05) % 1 - 0.5) * 2
    lit = 0.62 + 0.42 * eased(rib, 0.85, 0.35)
    gap = np.minimum(np.minimum(x % 0.4, 0.4 - x % 0.4), np.minimum(y % 0.2, 0.2 - y % 0.2))
    base = np.array([146, 122, 96]) * (0.55 + 0.45 * grain) * (tone * lit)[..., None]
    base = mixed(base, (84, 72, 58), 0.8 * eased(gap, 0.007, 0.003))
    return picture(mixed(base, (62, 54, 44), 0.5 * eased(noise(rng, (size, size), (110, 8)), 0.4, 2.6)))


def pad(centre, wide, high, rng):
    turn, lean = np.linspace(0, 2 * np.pi, 13), np.linspace(-np.pi / 2, np.pi / 2, 9)
    lumps = 1 + 0.12 * gaussian_filter1d(gaussian_filter1d(rng.normal(size=(9, 13)), 0.8, axis=0), 0.9, axis=1, mode="wrap") * 2
    lumps[:, -1] = lumps[:, 0]
    lumps[[0, -1]] = 1
    reach = wide * np.cos(lean)[:, None] * lumps
    rise = np.where(lean > 0, 0.68, 0.32)[:, None] * high * np.sin(lean)[:, None] * lumps
    p = centre + np.stack([reach * np.cos(turn), rise, reach * np.sin(turn)], -1)
    normal = hardware.unit((p - centre) / [wide, high * 0.5, wide])
    uv = np.stack(np.broadcast_arrays(turn[None] * wide, lean[:, None] * high), -1)
    core = centre + (p - centre) * 0.84
    body = hardware.wound(core.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(9, 13))
    return body, [roadside.leaves(p.transpose(1, 0, 2), normal.transpose(1, 0, 2), rng) for _ in range(2)]


def rock(foot, wide, high, seed=0, cells=(33, 19)):
    across, tall = cells
    rng = np.random.default_rng(seed + int(abs(foot[0] * 53 + foot[2] * 29)))
    turn, lean = np.linspace(0, 2 * np.pi, across), np.linspace(-np.pi / 2, np.pi / 2, tall)
    way = np.stack([np.cos(lean)[:, None] * np.cos(turn), np.broadcast_to(np.sin(lean)[:, None], (tall, across)), np.cos(lean)[:, None] * np.sin(turn)], -1)
    cuts = hardware.unit(rng.normal(size=(16, 3)))
    reach = np.minimum((rng.uniform(0.72, 1.0, 16) / np.maximum(way @ cuts.T, 1e-3)).min(-1), 1.25)
    rough = gaussian_filter1d(gaussian_filter1d(rng.normal(size=(tall, across)), 0.7, axis=0), 0.7, axis=1, mode="wrap") * 0.09
    rough[:, -1], rough[[0, -1]] = rough[:, 0], 0
    p = way * (reach + rough)[..., None] * [wide, high * 0.62, wide * rng.uniform(0.6, 0.85)]
    a = rng.uniform(0, 2 * np.pi)
    p = foot + UP * high * 0.4 + np.stack([p[..., 0] * np.cos(a) - p[..., 2] * np.sin(a), p[..., 1], p[..., 0] * np.sin(a) + p[..., 2] * np.cos(a)], -1)
    normal = hardware.unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)) + 1e-9)
    normal *= np.sign((normal * (p - p.mean((0, 1)))).sum(-1).mean())
    normal[:, [0, -1]] = hardware.unit(normal[:, 0] + normal[:, -1])[:, None]
    normal[0], normal[-1] = -UP, UP
    uv = np.stack(np.broadcast_arrays(turn[None] * wide / 1.6, lean[:, None] * high / 1.6), -1)
    return {"crag": [hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(tall, across))]}


def topiary(foot, wide, high, style="", seed=0):
    rng = np.random.default_rng(seed + int(abs(foot[0] * 31 + foot[2] * 17)))
    if style == "round":
        body, leaf = pad(foot + UP * high * 0.35, wide, high * 0.9, rng)
        return {"bush_core": [body], "spray_dark": leaf}
    y = np.linspace(-0.3, high - 0.35, 14)
    turn = rng.uniform(0, 2 * np.pi)
    sway = 0.13 * np.clip(y, 0, 1) * np.sin(y * 2.1 + turn)
    stem = foot + np.stack([sway * np.cos(turn), y, sway * np.sin(turn)], -1)
    out = {"bark_leafy": [tube(stem, 0.065, 10)], "bush_core": [], "spray_dark": []}
    count = max(round(high * 2.1), 5)
    for k, level in enumerate(np.linspace(1.15, high - 0.3, count)):
        size = np.interp(level / high, [0.25, 0.6, 1.0], [0.55, 0.46, 0.36]) * wide * rng.uniform(0.85, 1.12)
        away = 0.0 if k == count - 1 else wide * np.interp(level / high, [0.25, 1.0], [0.85, 0.3])
        a = turn + k * 2.4
        joint = np.array([np.interp(level - 0.12, y, stem[:, j]) for j in range(3)])
        centre = joint + np.array([np.cos(a) * away, 0.12, np.sin(a) * away])
        body, leaf = pad(centre, size, size * 1.15, rng)
        out["bush_core"].append(body)
        out["spray_dark"] += leaf
        if away:
            out["bark_leafy"].append(tube(np.linspace(joint, centre - UP * 0.05, 3), 0.028, 7))
    return out


def garage(foot, high, face, over=0.35):
    a, b = foot[0], foot[1]
    way = hardware.unit((b - a) * [1, 0, 1])
    long = np.linalg.norm((b - a) * [1, 0, 1])
    face = hardware.unit(face * [1, 0, 1])
    axes, level = (way, UP, face), min(a[1], b[1])
    at = lambda x, y, z: a * [1, 0, 1] + way * x + UP * (level + y) + face * z
    out = {"wall_concrete": [], "wall_greige": [], "sash_dark": []}
    out["wall_concrete"].append(hardware.block(at(long / 2, high - 0.1, -0.45), axes, (long + 2 * over, 0.2, 1.9), uv=PLAIN, spread=0.4))
    for x, thick in ((0.2, 0.4), (long - 0.2, 0.4)):
        out["wall_concrete"].append(hardware.block(at(x, high / 2 - 0.35, -0.5), axes, (thick, high + 0.3, 1.4), uv=PLAIN, spread=0.4))
    top = high - 0.24
    out["sash_dark"].append(hardware.block(at(long / 2, top / 2, 0.02), axes, (0.07, top, 0.06)))
    for lo, hi in ((0.41, long / 2 - 0.035), (long / 2 + 0.035, long - 0.41)):
        count = round(top / 0.077)
        slat = np.array([0.0, 0.18, 0.5, 0.82, 0.97])
        y = ((np.arange(count)[:, None] + slat) * top / count).ravel()
        z = np.tile([-0.004, 0.009, 0.014, 0.009, -0.004], count)
        p = np.stack([at(x, 0, 0) + UP * y[:, None] + face * z[:, None] for x in (lo, hi)], 1)
        normal = np.zeros_like(p)
        for k, tilt in enumerate((-0.9, -0.45, 0.0, 0.45, 0.9)):
            normal[k::5] = hardware.unit(face + UP * tilt)
        uv = np.full((*p.shape[:2], 2), 0.5)
        out["wall_greige"].append(hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(len(y), 2)))
    return out
