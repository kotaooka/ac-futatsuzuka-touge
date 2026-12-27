import itertools

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from . import forecourt, garden, hardware
from .fittings import Spot
from .hardware import UP

KINDS = ("parting", "bay", "heap", "skip", "hut", "stops", "posts", "tarp", "digger", "bench", "load")
NOTICES = {"lot_month": (1.5, 1.05, True), "lot_guest": (1.2, 0.9, True), "yard_ready": (1.0, 3.2, True), "lot_slow": (0.5, 0.9, True)}
SUNK = 0.4
COPING = (0.03, 0.05)
SHEETS = {"wall_block": garden.BLOCKS, "wall_concrete": 2.0, "wall_aged": garden.AGED, "face_white": 2.4}


def put(made, name, *parts):
    made.setdefault(name, []).extend(parts)


def quad(corners, uv, normal):
    return hardware.wound(np.asarray(corners, float), np.asarray(uv, float), np.tile(np.asarray(normal, float), (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]))


def mitred(foot, half):
    way = hardware.unit(np.diff(foot * [1, 0, 1], axis=0))
    out = np.cross(way, UP)
    first, last = np.r_[out[:1], out], np.r_[out, out[-1:]]
    lean = first + last
    return lean / np.maximum(1 + (first * last).sum(1, keepdims=True), 0.35) * half


def slabbed(foot, low, high, wide, tile, tall=None):
    off, flat = mitred(foot, wide / 2), foot * [1, 0, 1]
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))] / tile
    drop = (high - low) / (tall or tile)
    out = []
    for k, (a, b) in enumerate(itertools.pairwise(flat)):
        way = hardware.unit(b - a)
        for turn in (-1, 1):
            p, q = a + off[k] * turn, b + off[k + 1] * turn
            out.append(quad([p + UP * low, q + UP * low, q + UP * high, p + UP * high], [[run[k], drop], [run[k + 1], drop], [run[k + 1], 0], [run[k], 0]], np.cross(way, UP) * turn))
        for y, turn in ((low, -1), (high, 1)):
            out.append(quad([a - off[k] + UP * y, b - off[k + 1] + UP * y, b + off[k + 1] + UP * y, a + off[k] + UP * y], [[run[k], 0.004], [run[k + 1], 0.004], [run[k + 1], 0.05], [run[k], 0.05]], UP * turn))
        for end, side, turn in ((a, off[k], -1), (b, off[k + 1], 1)):
            if k == (0 if turn < 0 else len(flat) - 2):
                out.append(quad([end - side + UP * low, end + side + UP * low, end + side + UP * high, end - side + UP * high], [[0.02, drop], [0.02 + wide / tile, drop], [0.02 + wide / tile, 0], [0.02, 0]], way * turn))
    return out


def straight(foot, near=0.02):
    keep = [0]
    for k in range(1, len(foot) - 1):
        a, b, c = foot[keep[-1]], foot[k], foot[k + 1]
        line = (c - a)[[0, 2]]
        off = (b - a)[[0, 2]]
        if abs(line[0] * off[1] - line[1] * off[0]) > near * np.linalg.norm(line):
            keep.append(k)
    return foot[[*keep, len(foot) - 1]]


def parting(foot, high, name, wide=0.15):
    line = straight(np.asarray(foot, float))
    top, low = line[:, 1].max() + high, line[:, 1].min() - SUNK
    proud, thick = COPING
    tall = top - thick - low
    made = {name: slabbed(line, low, top - thick, wide, tall if name.startswith("gas_wall") else SHEETS.get(name, 2.0), tall if name.startswith("gas_wall") else None)}
    put(made, "wall_concrete", *slabbed(line, top - thick, top, wide + proud * 2, 2.0))
    level = line * [1, 0, 1]
    return made, [hardware.slab(level + UP * low, level + UP * top)]


def dome(foot, wide, long, high, face, seed=0, sharp=1.0, rough=0.08, rings=12, sides=36):
    rng = np.random.default_rng(seed)
    r, a = np.linspace(0, 1, rings), np.linspace(0, 2 * np.pi, sides + 1)
    bumps = gaussian_filter(rng.normal(size=(rings, sides)), (1.2, 1.6), mode=("nearest", "wrap"))
    bumps = np.c_[bumps, bumps[:, :1]] / max(np.abs(bumps).max(), 1e-9)
    edge = 1 + 0.5 * rough * bumps[-1]
    tall = high * ((1 - r**sharp)[:, None] + rough * bumps * np.sin(np.pi * r)[:, None])
    tall[-1] = -0.12
    side = np.cross(UP, face)
    x, z = r[:, None] * np.cos(a) * edge * wide / 2, r[:, None] * np.sin(a) * edge * long / 2
    p = foot + side * x[..., None] + face * z[..., None] + UP * tall[..., None]
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n[0] = UP
    n = hardware.unit(np.where(n[..., 1:2] < 0, -n, n))
    n[:, -1] = n[:, 0] = hardware.unit(n[:, 0] + n[:, -1])
    uv = np.stack([x, z + tall * 0.6], -1) / 2.4
    return hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(rings, sides + 1))


def heap(foot, face, wide, high, style):
    seed = int(abs(foot[0] * 13 + foot[2] * 7))
    made = {f"yard_{style}": [dome(foot, wide, wide * 0.85, high, face, seed, 1.25, 0.12)]}
    side = np.cross(UP, face)
    put(made, f"yard_{style}", dome(foot + side * wide * 0.28 + face * wide * 0.12, wide * 0.6, wide * 0.55, high * 0.62, face, seed + 1, 1.3, 0.14, 9, 24))
    return made, [hardware.block(foot + UP * high * 0.3, (side, UP, face), (wide * 0.7, high * 0.7, wide * 0.6))]


def bay(foot, face, deep, high, styles):
    a, b = foot[0], foot[1]
    level = np.array([a[0], min(a[1], b[1]), a[2]]), np.array([b[0], min(a[1], b[1]), b[2]])
    count = len(styles)
    made, hits = {}, []
    ring = np.array([level[0] + face * deep, level[0], level[1], level[1] + face * deep])
    put(made, "wall_aged", *slabbed(ring, ring[0, 1] - SUNK, ring[0, 1] + high, 0.3, 3.0))
    hits.append(hardware.slab(ring - UP * 0.3, ring + UP * high))
    for k in range(1, count):
        at = level[0] + (level[1] - level[0]) * k / count
        wall = np.array([at + face * 0.15, at + face * deep])
        put(made, "wall_aged", *slabbed(wall, wall[0, 1] - SUNK, wall[0, 1] + high, 0.24, 3.0))
        hits.append(hardware.slab(wall - UP * 0.3, wall + UP * high))
    wide = np.linalg.norm(level[1] - level[0]) / count
    side = hardware.unit(level[1] - level[0])
    for k, style in enumerate(styles):
        at = level[0] + side * wide * (k + 0.5) + face * deep * 0.45
        put(made, f"yard_{style}", dome(at, wide - 0.3, deep * 0.94, high * (0.86 - 0.12 * (k % 2)), face, 31 + k, 1.5, 0.08))
        hits.append(hardware.block(at + UP * high * 0.3, (side, UP, face), (wide * 0.8, high * 0.6, deep * 0.6)))
    return made, hits


def skip(foot, face, long, high, load="crush"):
    s, deep = Spot(foot, face), 1.7
    made = {}
    x, d = long / 2, deep / 2
    put(made, "paint_blue", s.plain((-x, x), (0.14, 0.2), (-d, d)))
    for sign in (-1, 1):
        inner, outer = sorted((sign * (d - 0.05), sign * d))
        put(made, "paint_blue", s.plain((-x, x), (0.2, high), (inner, outer)), s.plain((-x - 0.03, x + 0.03), (high - 0.08, high), tuple(sorted((sign * d, sign * (d + 0.06))))))
        inner, outer = sorted((sign * (x - 0.05), sign * x))
        put(made, "paint_blue", s.plain((inner, outer), (0.2, high), (-d + 0.05, d - 0.05)), s.plain(tuple(sorted((sign * x, sign * (x + 0.06)))), (high - 0.08, high), (-d, d)))
        for k in np.linspace(-x + 0.25, x - 0.25, max(round(long / 0.55), 2)):
            put(made, "paint_blue", s.plain((k - 0.03, k + 0.03), (0.16, high - 0.08), tuple(sorted((sign * d, sign * (d + 0.055))))))
        for k in (-x + 0.35, x - 0.35):
            put(made, "steel", hardware.rod(s.at(k, 0.09, sign * d * 0.7 - 0.08), s.at(k, 0.09, sign * d * 0.7 + 0.08), 0.09, 14))
    if load:
        put(made, f"yard_{load}", dome(s.at(0, high * 0.55), long - 0.2, deep - 0.2, high * 0.35, face, 5, 1.6, 0.1, 8, 24))
    return made, [s.plain((-x, x), (0, high), (-d, d))]


def hut(foot, face, wide, high, name="trim_white", deep=1.35):
    s = Spot(foot, face)
    x, d = wide / 2, deep / 2
    made = {name: [s.plain((-x, x), (0.12, high - 0.1), (-d, d))]}
    for k in np.linspace(-x + 0.12, x - 0.12, max(round(wide / 0.24), 2)):
        put(made, name, s.plain((k - 0.02, k + 0.02), (0.14, high - 0.12), (-d - 0.015, -d)))
    for sign in (-1, 1):
        for k in np.linspace(-d + 0.12, d - 0.12, max(round(deep / 0.24), 2)):
            put(made, name, s.plain(tuple(sorted((sign * x, sign * (x + 0.015)))), (0.14, high - 0.12), (k - 0.02, k + 0.02)))
        for k in (-d + 0.15, d - 0.15):
            put(made, "wall_concrete", s.plain((sign * (x - 0.2) - 0.1, sign * (x - 0.2) + 0.1), (-0.15, 0.12), (k - 0.1, k + 0.1)))
    count = 2 if wide < 2.6 else 3
    for k in range(count):
        a, b = -x + 0.06 + (wide - 0.12) * k / count, -x + 0.06 + (wide - 0.12) * (k + 1) / count
        out = d + (0.045 if k % 2 else 0.02)
        put(made, "case_white", s.plain((a + 0.004, b - 0.004), (0.2, high - 0.2), (d, out)))
        put(made, "sash_dark", s.plain((b - 0.14, b - 0.1) if k % 2 == 0 else (a + 0.1, a + 0.14), (0.95, 1.2), (out, out + 0.014)))
        for low in (0.5, 1.15):
            put(made, "trim_white", s.plain((a + 0.2, b - 0.2), (low, low + 0.02), (out, out + 0.008)))
    put(made, "steel", s.plain((-x, x), (0.12, 0.2), (d, d + 0.05)), s.plain((-x, x), (high - 0.2, high - 0.1), (d, d + 0.05)))
    slope = hardware.unit(face * deep + UP * 0.12)
    put(made, "sash_dark", hardware.block(s.at(0, high - 0.02), (s.side, np.cross(slope, s.side), slope), (wide + 0.16, 0.06, deep + 0.24)))
    return made, [s.plain((-x, x), (0, high), (-d, d))]


def stops(foot, face, long=0.6, wide=0.15, high=0.11):
    side, made = np.cross(UP, face), {}
    ring = np.array([[-wide / 2, -0.05], [wide / 2, -0.05], [wide / 2, high * 0.55], [wide * 0.3, high], [-wide * 0.3, high], [-wide / 2, high * 0.55]])
    for at in foot:
        for k in (-0.6, 0.6):
            base = at + side * k
            for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
                p, q = base + face * a[0] + UP * a[1], base + face * b[0] + UP * b[1]
                normal = hardware.unit(face * (b - a)[1] - UP * (b - a)[0])
                put(made, "wall_concrete", quad([p - side * long / 2, p + side * long / 2, q + side * long / 2, q - side * long / 2], np.array([[0, 0], [0.3, 0], [0.3, 0.05], [0, 0.05]]) + abs(k), normal))
            for turn in (-1, 1):
                tip = base + side * turn * long / 2
                corners = tip + ring[:, :1] * face + ring[:, 1:] * UP
                fan = np.array([[0, i, i + 1] for i in range(1, len(ring) - 1)])
                put(made, "wall_concrete", hardware.wound(corners, ring + 0.5, np.tile(side * turn, (len(ring), 1)), fan))
                put(made, "band_orange", hardware.block(base + side * turn * long * 0.33 + face * (wide / 2 + 0.002) + UP * high * 0.32, (side, UP, face), (0.07, 0.03, 0.004)))
    return made, []


def posts(foot, high):
    made = {}
    for at in foot:
        for name, parts in forecourt.bollard(at, high).items():
            put(made, name, *parts)
    return made, [hardware.block(at + UP * high / 2, ([1, 0, 0], UP, [0, 0, 1]), (0.1, high, 0.1)) for at in foot]


def tarp(foot, face, wide, high, long):
    seed = int(abs(foot[0] * 3 + foot[2] * 11))
    rng, side = np.random.default_rng(seed), np.cross(UP, face)
    made = {"yard_tarp": [dome(foot, wide, long, high, face, seed, 2.2, 0.2, 16, 48)]}
    for k, a in enumerate(np.linspace(0, 2 * np.pi, max(round((wide + long) * 1.1), 6), endpoint=False)):
        a += rng.uniform(-0.12, 0.12)
        at = foot + side * np.cos(a) * wide * 0.47 + face * np.sin(a) * long * 0.47
        way = hardware.unit(side * -np.sin(a) + face * np.cos(a) + face * rng.uniform(-0.3, 0.3))
        put(made, "yard_bag", hardware.lathe(at - way * 0.24 + UP * (0.13 + 0.02 * (k % 2)), way, [0.0, 0.07, 0.115, 0.125, 0.115, 0.07, 0.0], [0.0, 0.03, 0.12, 0.24, 0.36, 0.45, 0.48], 14))
    return made, [hardware.block(foot + UP * high * 0.35, (side, UP, face), (wide * 0.75, high * 0.7, long * 0.75))]


def digger(foot, face):
    s, made = Spot(foot, face), {}
    for x in (-0.62, 0.62):
        track = np.array([[-0.85, 0.24], [-0.72, 0.04], [0.72, 0.04], [0.85, 0.24], [0.74, 0.42], [-0.74, 0.42]])
        for a, b in zip(track, np.roll(track, -1, 0), strict=True):
            normal = hardware.unit(s.face * (b - a)[1] - UP * (b - a)[0])
            p, q = s.at(x, a[1], a[0]), s.at(x, b[1], b[0])
            put(made, "gas_tyre", quad([p - s.side * 0.15, p + s.side * 0.15, q + s.side * 0.15, q - s.side * 0.15], [[0, 0], [0.3, 0], [0.3, 0.3], [0, 0.3]], normal))
            count = max(round(np.linalg.norm(b - a) / 0.1), 1)
            for f in (np.arange(count) + 0.5) / count:
                put(made, "gas_tyre", hardware.block(p + (q - p) * f + normal * 0.012, (s.side, normal, hardware.unit(q - p)), (0.3, 0.03, 0.04)))
        for turn in (-1, 1):
            rim = np.array([s.at(x + turn * 0.13, y, d) for d, y in track])
            fan = np.array([[0, i, i + 1] for i in range(1, len(track) - 1)])
            put(made, "sash_dark", hardware.wound(rim, track, np.tile(s.side * turn, (len(track), 1)), fan))
            for d in (-0.68, -0.34, 0.0, 0.34, 0.68):
                big = 0.14 if abs(d) > 0.5 else 0.075
                put(made, "steel", hardware.lathe(s.at(x + turn * 0.13, 0.23 if big > 0.1 else 0.13, d), s.side * turn, [big, big, big * 0.6, 0.0], [-0.02, 0.012, 0.02, 0.02], 18))
    put(made, "steel", s.plain((-0.48, 0.48), (0.24, 0.42), (-0.5, 0.5)), hardware.lathe(s.at(0, 0.42), UP, [0.36, 0.36], [0.0, 0.1], 24))
    put(made, "yard_machine", *s.box((-0.66, 0.66), (0.52, 0.72), (-0.86, 0.62), 0.05), *s.box((-0.66, 0.66), (0.7, 1.32), (-0.92, -0.32), 0.1), *s.box((0.24, 0.66), (0.7, 1.12), (-0.32, 0.5), 0.05))
    for k in range(5):
        put(made, "sash_dark", s.plain((-0.3, 0.3), (0.86 + k * 0.07, 0.89 + k * 0.07), (-0.932, -0.918)))
    for x, d in ((-0.62, 0.54), (0.14, 0.54), (-0.62, -0.28), (0.14, -0.28)):
        put(made, "sash_dark", hardware.rod(s.at(x, 0.7, d), s.at(x, 2.22, d * 0.9), 0.03, 8))
    put(made, "yard_machine", *s.box((-0.7, 0.22), (2.2, 2.3), (-0.42, 0.62), 0.04))
    put(made, "sash_dark", *s.box((-0.44, 0.0), (0.8, 0.94), (-0.24, 0.16), 0.03), *s.box((-0.44, 0.0), (0.94, 1.42), (-0.26, -0.16), 0.03))
    for x in (-0.42, -0.02):
        put(made, "steel", hardware.rod(s.at(x, 0.8, 0.34), s.at(x, 1.24, 0.3), 0.012, 6))
    aim, pin = s.face, s.at(0.0, 0.62, 0.72)
    knee, wrist, tip = pin + aim * 1.05 + UP * 1.55, pin + aim * 2.15 + UP * 0.75, pin + aim * 2.1 - UP * 0.32
    put(made, "yard_machine", *s.box((-0.13, 0.13), (0.42, 0.84), (0.6, 0.8), 0.03))
    for a, b, thick in ((pin, pin + aim * 0.42 + UP * 1.0, 0.2), (pin + aim * 0.36 + UP * 0.94, knee, 0.18), (knee - aim * 0.12 + UP * 0.1, wrist, 0.14)):
        way = hardware.unit(b - a)
        put(made, "yard_machine", hardware.block((a + b) / 2, (s.side, np.cross(way, s.side), way), (0.13, thick, np.linalg.norm(b - a) + 0.1)))
    for a, b in ((pin + aim * 0.22 + UP * 0.02, pin + aim * 0.62 + UP * 0.92), (pin + aim * 0.55 + UP * 1.3, knee + UP * 0.14), (knee + aim * 0.32 + UP * -0.02, wrist + aim * 0.14)):
        middle = a + (b - a) * 0.6
        put(made, "sash_dark", hardware.rod(a, middle, 0.045, 12))
        put(made, "steel", hardware.rod(middle, b, 0.024, 10))
    rows = np.array([[0.0, 0.0], [0.16, -0.12], [0.16, -0.42], [-0.05, -0.62], [-0.32, -0.6]])
    for a, b in itertools.pairwise(rows):
        p, q = wrist + aim * a[0] + UP * a[1], wrist + aim * b[0] + UP * b[1]
        way = hardware.unit(q - p)
        put(made, "steel", hardware.block((p + q) / 2, (s.side, np.cross(way, s.side), way), (0.5, 0.025, np.linalg.norm(q - p) + 0.02)))
    for x in (-0.25, 0.25):
        shape = np.array([wrist + aim * a + UP * b + s.side * x for a, b in rows])
        for turned in (-1, 1):
            put(made, "steel", hardware.wound(shape + s.side * turned * 0.008, rows, np.tile(s.side * turned, (len(rows), 1)), np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])))
    for x in (-0.2, -0.07, 0.07, 0.2):
        put(made, "steel", hardware.block(wrist + aim * -0.37 + UP * -0.6 + s.side * x, s.axes, (0.05, 0.03, 0.14)))
    put(made, "yard_machine", s.plain((-0.78, 0.78), (0.06, 0.36), (-1.24, -1.18)), *(s.plain((x - 0.04, x + 0.04), (0.18, 0.28), (-1.2, -0.45)) for x in (-0.36, 0.36)))
    return made, [s.plain((-0.8, 0.8), (0, 2.2), (-1.2, 0.9)), hardware.block((pin + tip) / 2 + UP * 0.4, s.axes, (0.4, 1.8, 2.4))]


def bench(foot, face, wide=1.5, name="case_white"):
    s, made = Spot(foot, face), {}
    for d in (-0.13, 0.0, 0.13):
        put(made, name, *s.box((-wide / 2, wide / 2), (0.4, 0.43), (d - 0.055, d + 0.055), 0.008))
    lean = hardware.unit(UP - face * 0.2)
    for y in (0.6, 0.74):
        put(made, name, hardware.block(s.at(0, y, -0.2 - (y - 0.43) * 0.2), (s.side, lean, np.cross(s.side, lean)), (wide, 0.1, 0.025)))
    for x in (-wide * 0.36, wide * 0.36):
        for d in (-0.17, 0.17):
            put(made, "steel", hardware.rod(s.at(x, -0.1, d), s.at(x, 0.4, d), 0.02, 10))
        put(made, "steel", s.plain((x - 0.02, x + 0.02), (0.37, 0.4), (-0.19, 0.19)), hardware.rod(s.at(x, 0.38, -0.19), s.at(x, 0.8, -0.285), 0.018, 10))
    return made, [s.plain((-wide / 2, wide / 2), (0, 0.8), (-0.28, 0.2))]


def tube(a, b, radius, wall=0.14, sides=18):
    long, inner = np.linalg.norm(b - a), radius * (1 - wall)
    return hardware.lathe(a, b - a, [inner, radius * 0.985, radius, radius, radius * 0.985, inner, inner], [0.0, 0.0, 0.01, long - 0.01, long, long, 0.0], sides)


def load(foot, wide, high, style):
    a, b = foot[0], foot[1]
    level = min(a[1], b[1])
    a, b = (np.array([p[0], level, p[2]]) for p in (a, b))
    way, long = hardware.unit(b - a), np.linalg.norm(b - a)
    across = np.cross(way, UP)
    solid = [hardware.block((a + b) / 2 + UP * high / 2, (across, UP, way), (wide, high, long))]
    made = {}
    for f in np.linspace(0.12, 0.88, max(round(long / 1.8), 2)):
        put(made, "porch_brown", hardware.block(a + (b - a) * f + UP * 0.02, (across, UP, way), (wide, 0.16, 0.1), spread=0.3))
    if style in ("pipes", "pipes_white"):
        rows = 3 if high > 1.2 else 2
        radius = high / (2 + (rows - 1) * 1.732)
        radius = min(radius, wide / 6)
        for row in range(rows):
            count = int((wide + 1e-6) / (2 * radius)) - row
            for k in range(count):
                off = across * ((k - (count - 1) / 2) * 2 * radius) + UP * (radius + 0.1 + row * radius * 1.732)
                skew = way * 0.06 * ((k * 7 + row * 3) % 5 - 2)
                put(made, "sash_dark" if style == "pipes" else "case_white", tube(a + off + skew + way * 0.12, b + off + skew - way * 0.12, radius * 0.985))
        return made, solid
    if style == "timbers":
        size = 0.18
        for row in range(int(high / (size + 0.02))):
            count = int(wide / (size + 0.03)) - row % 2
            for k in range(count):
                middle = (a + b) / 2 + across * ((k - (count - 1) / 2) * (size + 0.03)) + UP * (0.1 + (row + 0.5) * (size + 0.02)) + way * 0.05 * ((k * 5 + row * 3) % 5 - 2)
                put(made, "porch_brown", hardware.block(middle, (across, UP, way), (size, size, long - 0.2), spread=0.4))
        return made, solid
    count = max(round(long / 1.9), 1)
    rng = np.random.default_rng(int(abs(a[0] * 7 + a[2] * 3)))
    for k in range(count):
        middle, y = a + (b - a) * (k + 0.5) / count, 0.1
        tall = high * (0.72 + 0.28 * ((k * 2 + 1) % 3) / 2)
        size = long / count - 0.18
        while y + 0.06 < tall:
            shift = across * rng.uniform(-0.035, 0.035) + way * rng.uniform(-0.025, 0.025)
            put(made, "steel" if style == "frames" else "case_white", hardware.block(middle + shift + UP * (y + 0.0275), (way, UP, across), (size, 0.055, wide - 0.08), spread=0.4))
            y += 0.06
            if int(y / 0.06) % 6 == 0:
                for z in (-0.32, 0.32):
                    put(made, "porch_brown", hardware.block(middle + across * wide * z + UP * (y + 0.03), (way, UP, across), (size, 0.06, 0.09), spread=0.3))
                y += 0.06
    return made, solid


def built(thing, foot, face):
    kind, style = thing.kind, thing.style
    if kind == "parting":
        return parting(foot, thing.high, style)
    if kind == "bay":
        return bay(foot, face, thing.base, thing.high, style.split("+"))
    if kind == "load":
        return load(foot, thing.base, thing.high, style)
    if kind == "posts":
        return posts(foot, thing.high)
    if kind == "stops":
        return stops(foot, face)
    if kind == "digger":
        return digger(foot[0], face)
    if kind == "heap":
        return heap(foot[0], face, thing.base, thing.high, style)
    if kind == "tarp":
        return tarp(foot[0], face, thing.base, thing.high, float(style))
    if kind == "bench":
        return bench(foot[0], face, thing.base)
    if kind == "skip":
        return skip(foot[0], face, thing.base, thing.high, style)
    return hut(foot[0], face, thing.base, thing.high, style)


def pictures(picture, grain, size=512):
    rng = np.random.default_rng(277)

    def noise(*wide):
        a = gaussian_filter(rng.normal(size=(size, size)), wide, mode="wrap")
        return a / a.std()

    def stones(ink, small, big):
        return picture(np.clip(np.array(ink) * (1 + small * noise(1.1, 1.1) + big * noise(24, 24))[..., None], 0, 255))

    y, x = np.mgrid[0:size, 0:size]
    fold = 0.1 * noise(5, 40) + 0.08 * noise(34, 6) + 0.03 * np.sign(np.sin(x * np.pi / 4) * np.sin(y * np.pi / 4))
    return {
        "yard_sand": stones((164, 146, 116), 0.05, 0.05),
        "yard_crush": stones((128, 126, 120), 0.17, 0.05),
        "yard_soil": stones((112, 88, 62), 0.12, 0.12),
        "yard_tarp": picture(np.clip(np.array([44, 122, 186]) * (1 + fold)[..., None], 0, 255)),
        "yard_bag": stones((196, 192, 176), 0.05, 0.05),
        "yard_machine": stones((196, 84, 34), 0.01, 0.05),
    }


def boards(fitted, bold, black, narrow):
    out, white, blue = {}, (238, 238, 232), (30, 74, 150)
    month = Image.new("RGB", (768, 538), white)
    ImageDraw.Draw(month).rectangle([12, 12, 755, 525], outline=blue, width=10)
    fitted(month, black, "月極駐車場", 384, 150, 132, blue, 700)
    fitted(month, bold, "空きあります", 384, 310, 92, (190, 40, 40), 660)
    fitted(month, bold, "無断駐車はご遠慮ください", 384, 440, 54, (50, 50, 50), 680)
    out["lot_month"] = month
    guest = Image.new("RGB", (768, 576), white)
    ImageDraw.Draw(guest).rectangle([0, 0, 768, 250], fill=blue)
    fitted(guest, black, "P", 384, 128, 210, white)
    fitted(guest, black, "お客様駐車場", 384, 350, 108, blue, 700)
    fitted(guest, bold, "前向き駐車にご協力ください", 384, 490, 54, (50, 50, 50), 700)
    out["lot_guest"] = guest
    ready = Image.new("RGB", (512, 1638), white)
    ImageDraw.Draw(ready).rectangle([0, 0, 512, 210], fill=(40, 104, 164))
    fitted(ready, bold, "出入口", 256, 106, 130, white, 440)
    for k, letter in enumerate("生コン工場"):
        fitted(ready, black, letter, 256, 370 + k * 262, 220, (40, 104, 164))
    out["yard_ready"] = ready
    slow = Image.new("RGB", (512, 922), (232, 190, 44))
    ImageDraw.Draw(slow).rectangle([14, 14, 497, 907], outline=(40, 38, 34), width=12)
    fitted(slow, black, "徐行", 256, 270, 220, (40, 38, 34), 440)
    fitted(slow, bold, "場内", 256, 560, 150, (40, 38, 34), 440)
    fitted(slow, bold, "歩行者注意", 256, 770, 84, (190, 40, 40), 440)
    out["lot_slow"] = slow
    return out
