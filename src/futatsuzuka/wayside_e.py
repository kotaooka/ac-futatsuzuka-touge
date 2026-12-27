from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from . import hardware, roadside
from .fittings import Spot
from .hardware import UP
from .premium import quad, slabbed

KINDS = ("flasher", "chevron", "bamboo", "lagging", "jizo", "torii", "vboard", "lantern", "endmark", "noticecase", "infoboard", "oldshop", "openbay", "mirrors", "pylon", "diamond")
NOTICES = {"way_ready": (2.1, 0.62, True), "ad_garden": (1.5, 2.7, True), "poster_town": (0.8, 1.1, False), "rule_plate": (0.72, 0.62, False)}
CHEVRON = (0.45, 0.62)
CULM = 0.052


def put(made, name, *parts):
    for part in parts:
        made.setdefault(name, []).extend(part if isinstance(part, list) else [part])


def plate(s, x, y, d):
    q = [s.at(x[0], y[0], d), s.at(x[1], y[0], d), s.at(x[1], y[1], d), s.at(x[0], y[1], d)]
    return quad(q, [[0, 1], [1, 1], [1, 0], [0, 0]], s.face)


def back(s, x, y, d):
    q = [s.at(x[1], y[0], d), s.at(x[0], y[0], d), s.at(x[0], y[1], d), s.at(x[1], y[1], d)]
    return quad(q, [[0, 1], [1, 1], [1, 0], [0, 0]], -s.face)


def rounded(centre, face, radius, count=28):
    right = np.cross(UP, face)
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    p = np.r_[centre[None], centre + radius * (np.cos(a)[:, None] * right + np.sin(a)[:, None] * UP)]
    uv = 0.5 + 0.5 * np.r_[[[0, 0]], np.c_[np.cos(a), -np.sin(a)]]
    k = np.arange(count)
    return hardware.wound(p, uv, np.tile(face, (count + 1, 1)), np.c_[np.zeros(count, int), k + 1, (k + 1) % count + 1])


def flasher(foot, face, high):
    s, made = Spot(foot, face), {}
    wide, tall, deep = 0.2, 0.42, 0.13
    put(made, "steel", hardware.rod(foot - UP * 0.5, foot + UP * (high + tall), 0.038, 14), *(s.plain((-0.07, 0.07), (high + k - 0.02, high + k + 0.02), (-0.05, 0.05)) for k in (-0.25, 0.25)))
    put(made, "flasher_case", s.box((-wide, wide), (high - tall, high + tall), (0.05, 0.05 + deep), 0.03), s.plain((-wide - 0.012, wide + 0.012), (high - 0.008, high + 0.008), (0.05, 0.055 + deep)))
    for name, y in (("flasher_upper", 0.2), ("flasher_lower", -0.2)):
        middle = s.at(0, high + y, 0.05 + deep)
        put(made, name, rounded(middle + face * 0.012, face, 0.13))
        put(made, "sash_dark", hardware.lathe(middle, face, [0.128, 0.15, 0.15, 0.128], [0.0, 0.0, 0.022, 0.022], 24))
        a = np.linspace(0.0, np.pi, 13)
        ring = np.stack([middle + 0.145 * (np.cos(a)[:, None] * s.side + np.sin(a)[:, None] * UP) + face * d for d in (0.0, 0.17)])
        ring[1] -= UP * 0.02
        normal = np.tile(np.cos(a)[:, None] * s.side + np.sin(a)[:, None] * UP, (2, 1, 1))
        uv = np.stack(np.broadcast_arrays(a[None] / np.pi, np.array([[0.0], [1.0]])), -1)
        for turn in (1, -1):
            put(made, "sash_dark", hardware.wound((ring + normal * 0.0015 * turn).reshape(-1, 3), uv.reshape(-1, 2) * 0.1 + 0.4, turn * normal.reshape(-1, 3), hardware.lattice(2, len(a))))
    return made, [hardware.block(foot + UP, s.axes, (0.14, 2.6, 0.14))]


def chevron(foot, face, high, style):
    s, (wide, tall) = Spot(foot, face), CHEVRON
    y = (high, high + tall)
    made = {f"sign_chevron_{style or 'right'}": [plate(s, (-wide / 2, wide / 2), y, 0.062)]}
    put(made, "steel", hardware.rod(foot - UP * 0.5, foot + UP * (high + tall * 0.9), 0.03, 12), s.plain((-wide / 2, wide / 2), y, (0.05, 0.058)), *(s.plain((-0.09, 0.09), (high + tall * k - 0.018, high + tall * k + 0.018), (-0.04, 0.05)) for k in (0.25, 0.75)))
    return made, [hardware.block(foot + UP * 0.8, s.axes, (0.12, 2.0, 0.12))]


def culm(foot, lean, tall, rng, radius=CULM, sides=7):
    rise = np.linspace(-0.04, 1.0, 9)
    bend = np.clip(rise, 0, 1) ** 2.4
    path = foot + UP * (rise * tall * (1 - 0.07 * bend))[:, None] + lean * (bend * tall * 0.24)[:, None]
    girth = radius * np.clip(1.02 - 0.82 * np.clip(rise, 0, 1) ** 1.3, 0.12, 1)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    way = hardware.unit(np.gradient(path, axis=0))
    side = hardware.unit(np.cross(way, np.array([0.31, 0.0, 0.95])))
    over = np.cross(way, side)
    n = np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * over[:, None]
    p = path[:, None] + n * girth[:, None, None]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, sides + 1)[None], (rise * tall / 1.44)[:, None] + rng.random()), -1)
    return path, hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(len(path), sides + 1))


def plume(path, tall, rng, count):
    at = rng.uniform(0.42, 1.0, count) ** 0.8
    root = np.stack([np.interp(at, np.linspace(-0.04, 1, len(path)), path[:, k]) for k in range(3)], -1)
    turn = rng.uniform(0, 2 * np.pi, count)
    out = np.c_[np.cos(turn), np.zeros(count), np.sin(turn)]
    reach = (0.35 + 1.1 * np.sin(np.pi * np.clip((at - 0.35) / 0.75, 0, 1)))[:, None] * rng.uniform(0.6, 1.1, (count, 1))
    size = rng.uniform(0.55, 0.95, (count, 1))
    middle = root + out * reach * 0.55 + UP * rng.uniform(-0.25, 0.2, (count, 1))
    drop = hardware.unit(out + UP * rng.uniform(-0.75, 0.1, (count, 1)))
    across = hardware.unit(np.cross(drop, UP) + 0.5 * rng.normal(size=(count, 3)) * [0.4, 1.0, 0.4])
    corner = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    q = middle[:, None] + size[:, None] * (corner[None, :, :1] * across[:, None] + corner[None, :, 1:] * drop[:, None] * 1.25)
    cell = rng.integers(0, 4, count)
    uv = np.stack([cell % 2, cell // 2], -1)[:, None] * 0.5 + np.array([[0.02, 0.48], [0.48, 0.48], [0.48, 0.02], [0.02, 0.02]])[None]
    normal = np.repeat(hardware.unit(out * 0.5 + UP)[:, None], 4, 1)
    return roadside.cards(q, uv, normal)


def bamboo(foot, high, seed=0):
    rng = np.random.default_rng(seed + int(abs(foot[0, 0] * 17 + foot[0, 2] * 7)))
    made, hits = {}, []
    for at in foot:
        turn = rng.uniform(0, 2 * np.pi)
        tall = high * rng.uniform(0.78, 1.08)
        path, stem = culm(at, np.array([np.cos(turn), 0, np.sin(turn)]) * rng.uniform(0.4, 1.0), tall, rng, CULM * rng.uniform(0.75, 1.15))
        put(made, "culm_dry" if rng.random() < 0.12 else "culm", stem)
        put(made, "spray_bamboo", plume(path, tall, rng, 46))
        hits.append(hardware.block(at + UP, (np.array([1.0, 0, 0]), UP, np.array([0, 0, 1.0])), (0.12, 2.6, 0.12)))
    return made, hits


def lagging(foot, high, face):
    made = {}
    for k, (a, b) in enumerate(pairwise(foot)):
        way = b - a
        flat = hardware.unit(way * [1, 0, 1])
        out = np.cross(flat, UP)
        out = out if out @ face > 0 else -out
        up = hardware.unit(np.cross(way, out))
        up = up if up[1] > 0 else -up
        for row in range(3):
            low, tall = high * row / 3 + 0.02, high / 3 - 0.015
            put(made, "board_dark", hardware.block((a + b) / 2 + up * (low + tall / 2 - 0.05) - out * 0.02, (hardware.unit(way), up, out), (np.linalg.norm(way) + 0.02, tall, 0.045), uv=(0.1 + 0.27 * ((k + row) % 3), 0.05), spread=0.25))
        put(made, "sash_dark", hardware.block(a + UP * (high - 0.3) / 2 + out * 0.03, (flat, UP, out), (0.1, high + 0.42, 0.075)))
    put(made, "sash_dark", hardware.block(foot[-1] + UP * (high - 0.3) / 2, ([1, 0, 0], UP, [0, 0, 1]), (0.1, high + 0.42, 0.1)))
    return made, [roadside.barrier(foot, high=high)]


def statue(s, x, base, d, tall, kind):
    foot = s.at(x, base, d)
    made = {}
    put(made, "stone_old", s.box((x - 0.17, x + 0.17), (base, base + 0.12), (d - 0.14, d + 0.14), 0.015), hardware.lathe(foot + UP * 0.12, UP, [0.13, 0.15, 0.1, 0.0], [0.0, 0.05, 0.08, 0.08], 16))
    body = tall - 0.2
    if kind == "slab":
        a = np.linspace(0, np.pi, 11)
        edge = np.r_[[[0.15, 0.0]], np.c_[0.15 * np.cos(a), body - 0.15 + 0.15 * np.sin(a)], [[-0.15, 0.0]]]
        front = np.array([foot + s.side * u + UP * (0.2 + v) + s.face * 0.05 for u, v in edge])
        k = np.arange(1, len(front) - 1)
        for turn, shift in ((1, 0.0), (-1, -0.11)):
            put(made, "stone_old", hardware.wound(front + s.face * shift, edge * 1.4 + 0.3, np.tile(s.face * turn, (len(front), 1)), np.c_[np.zeros(len(k), int), k, k + 1]))
        for u, v in pairwise(front):
            n = hardware.unit(np.cross(v - u, s.face))
            middle = foot + UP * (0.2 + body / 2)
            put(made, "stone_old", quad([u, v, v - s.face * 0.11, u - s.face * 0.11], [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]], n if n @ (u - middle) > 0 else -n))
        put(made, "stone_old", hardware.lathe(foot + UP * (0.2 + body * 0.45) + s.face * 0.03, UP, [0.05, 0.062, 0.05, 0.034, 0.045, 0.045, 0.0], [0.0, body * 0.12, body * 0.24, body * 0.27, body * 0.31, body * 0.38, body * 0.43], 14))
        return made
    put(made, "stone_old", hardware.lathe(foot + UP * 0.2, UP, [0.095, 0.112, 0.105, 0.085, 0.04, 0.04], [0.0, body * 0.2, body * 0.45, body * 0.62, body * 0.68, body * 0.72], 18))
    put(made, "stone_old", hardware.lathe(foot + UP * (0.2 + body * 0.7), UP, [0.02, 0.06, 0.074, 0.066, 0.035, 0.0], [0.0, 0.025, 0.075, 0.12, 0.15, 0.158], 18))
    if kind == "red":
        put(made, "cloth_red", hardware.lathe(foot + UP * (0.2 + body * 0.08), UP, [0.135, 0.128, 0.115, 0.06], [0.0, body * 0.25, body * 0.5, body * 0.63], 18))
        put(made, "cloth_red", hardware.lathe(foot + UP * (0.2 + body * 0.7 + 0.085), UP, [0.08, 0.078, 0.045, 0.0], [0.0, 0.03, 0.07, 0.085], 18))
    return made


def tiled_roof(s, half, eave, ridge, deep, shift=0.0):
    made, over = {}, 0.42
    for turn in (1, -1):
        low, top = (deep / 2 + 0.45) * turn + shift, shift
        a, b = s.at(-half - over, eave, low), s.at(half + over, eave, low)
        c, d = s.at(half + over, ridge, top), s.at(-half - over, ridge, top)
        slope = np.linalg.norm(d - a)
        n = hardware.unit(np.cross(b - a, d - a))
        n = n if n[1] > 0 else -n
        long = np.linalg.norm(b - a)
        put(made, "roof_kawara", quad([a, b, c, d], np.array([[0, slope], [long, slope], [long, 0], [0, 0]]) / 2.7, n))
        put(made, "wall_plank", quad([a - n * 0.09, b - n * 0.09, c - n * 0.09, d - n * 0.09], np.array([[0, slope], [long, slope], [long, 0], [0, 0]]) / 2.0, -n))
        for x in np.arange(-half - over + 0.14, half + over, 0.27):
            p, q = s.at(x, eave, low) + n * 0.012, s.at(x, ridge, top) + n * 0.012
            put(made, "tile_edge", hardware.rod(p, q, 0.036, 8), hardware.lathe(p, hardware.unit(p - q), [0.05, 0.05, 0.0], [-0.03, 0.012, 0.012], 10))
        put(made, "tile_edge", hardware.block((a + b) / 2 - n * 0.045, (s.side, n, hardware.unit(np.cross(s.side, n))), (long, 0.09, 0.03)))
        for x in (-half - over, half + over):
            p, q = s.at(x, eave, low) - n * 0.07, s.at(x, ridge, top) - n * 0.07
            put(made, "timber_old", hardware.block((p + q) / 2, (hardware.unit(q - p), n, s.side), (slope, 0.15, 0.035), uv=(0.2, 0.2), spread=0.3))
    put(made, "tile_edge", s.box((-half - over - 0.03, half + over + 0.03), (ridge - 0.02, ridge + 0.1), (shift - 0.09, shift + 0.09), 0.02), hardware.rod(s.at(-half - over - 0.04, ridge + 0.13, shift), s.at(half + over + 0.04, ridge + 0.13, shift), 0.06, 12))
    return made


def jizo(foot, face, wide, high):
    s, made = Spot(foot, face), {}
    half, deep = wide / 2, 1.15
    eave, ridge = high - 0.55, high - 0.14
    put(made, "stone_old", s.box((-half - 0.12, half + 0.12), (-0.7, 0.1), (-deep / 2 - 0.12, deep / 2 + 0.12), 0.03))
    for x in (-half + 0.08, half - 0.08):
        for d in (-deep / 2 + 0.08, deep / 2 - 0.08):
            put(made, "timber_old", hardware.block(s.at(x, (0.1 + eave + 0.12) / 2, d), s.axes, (0.13, eave + 0.02, 0.13), uv=(0.15, 0.1), spread=0.3))
        put(made, "timber_old", hardware.block(s.at(x, eave + 0.02, 0), s.axes, (0.11, 0.14, deep + 0.3), uv=(0.4, 0.2), spread=0.3))
        put(made, "timber_old", hardware.block(s.at(x, (eave + ridge) / 2 + 0.04, 0), s.axes, (0.08, ridge - eave, 0.1), uv=(0.4, 0.2), spread=0.2))
        put(made, "wall_plank", s.plain((x - 0.035, x + 0.035), (0.1, eave), (-deep / 2 + 0.08, deep / 2 - 0.3)))
    put(made, "timber_old", *(hardware.block(s.at(0, eave + 0.03, d), s.axes, (wide + 0.5, 0.16, 0.12), uv=(0.1, 0.3), spread=0.4) for d in (deep / 2 - 0.08, -deep / 2 + 0.08)))
    rear = [s.at(-half, 0.1, -deep / 2 + 0.05), s.at(half, 0.1, -deep / 2 + 0.05), s.at(half, eave, -deep / 2 + 0.05), s.at(-half, eave, -deep / 2 + 0.05)]
    put(made, "wall_plank", s.plain((-half, half), (0.1, eave), (-deep / 2, -deep / 2 + 0.045)), quad(rear, np.array([[0, eave], [wide, eave], [wide, 0], [0, 0]]) / 2.0, face))
    for name, parts in tiled_roof(s, half, eave + 0.1, ridge + 0.02, deep).items():
        put(made, name, *parts)
    step = 0.42
    put(made, "stone_old", *(s.box((lo + 0.008, lo + wide * 0.215 - 0.008), (0.1, step), (-deep / 2 + 0.12, 0.2), 0.02) for lo in np.linspace(-half * 0.86, half * 0.86, 5)[:-1]))
    for x, tall, kind in ((-0.62, 0.48, "slab"), (-0.36, 0.5, "plain"), (0.0, 0.86, "red"), (0.36, 0.58, "slab"), (0.7, 0.54, "plain")):
        for name, parts in statue(s, x * half / 0.95, step, -0.08, tall, kind).items():
            put(made, name, *parts)
    for x in (-0.24, 0.2):
        put(made, "stone_old", hardware.lathe(s.at(x * half, step, 0.14), UP, [0.035, 0.045, 0.045, 0.036], [0.0, 0.02, 0.1, 0.11], 12))
    put(made, "timber_old", hardware.rod(s.at(-half * 0.55, step, 0.28), s.at(-half * 0.55, eave, 0.28), 0.018, 8))
    return made, [hardware.block(foot + UP * high / 2, s.axes, (wide, high, deep))]


def gate(s, wide, high, d):
    made, thick = {}, wide * 0.055
    post = high * 0.98
    for turn in (-1, 1):
        low, top = s.at(turn * wide / 2 * 1.05, -0.4, d), s.at(turn * wide / 2 * 0.94, post - 0.06, d)
        put(made, "torii_red", hardware.rod(low, top, thick, 16))
        put(made, "sash_dark", hardware.lathe(s.at(turn * wide / 2 * 1.04, 0.0, d), UP, [thick * 1.18, thick * 1.18, thick], [-0.1, 0.16, 0.17], 16))
        put(made, "torii_red", s.plain(tuple(sorted((turn * wide * 0.44, turn * wide * 0.43 + turn * thick))), (high * 0.76, high * 0.86), (d - thick * 1.9, d + thick * 1.9)))
    put(made, "torii_red", s.box((-wide * 0.6, wide * 0.6), (high * 0.78, high * 0.84), (d - thick * 0.7, d + thick * 0.7), 0.008), s.box((-0.06, 0.06), (high * 0.84, high * 0.92), (d - 0.03, d + 0.03), 0.006))
    x = np.linspace(-wide * 0.72, wide * 0.72, 13)
    lift = high * 0.045 * np.abs(x / (wide * 0.72)) ** 2.6
    for name, low, tall, deep in (("torii_red", 0.92, 0.055, thick * 1.7), ("sash_dark", 0.975, 0.028, thick * 2.3)):
        for u, v, a, b in zip(x[:-1], x[1:], lift[:-1], lift[1:], strict=True):
            p, q = s.at(u, high * (low + tall / 2) + a, d), s.at(v, high * (low + tall / 2) + b, d)
            way = hardware.unit(q - p)
            put(made, name, hardware.block((p + q) / 2, (way, np.cross(s.face, way), s.face), (np.linalg.norm(q - p) + 0.004, high * tall, deep * 2)))
    return made


def torii(foot, face, wide, high):
    s, made = Spot(foot, face), gate(Spot(foot, face), wide, high, 0.0)
    for name, parts in gate(Spot(foot - face * 1.3 + UP * 0.35, face), wide * 0.8, high * 0.94, 0.0).items():
        put(made, name, *parts)
    for k in range(4):
        put(made, "stone_old", s.box((-wide * 0.36, wide * 0.36), (0.16 * k - 0.4, 0.16 * (k + 1)), (-0.35 - 0.4 * (k + 1), -0.35 - 0.4 * k), 0.02))
    hall = Spot(foot - face * 2.35 + UP * 0.6, face)
    put(made, "stone_old", hall.box((-0.42, 0.42), (-0.6, 0.35), (-0.38, 0.38), 0.03))
    put(made, "timber_old", hardware.block(hall.at(0, 0.66, -0.04), hall.axes, (0.56, 0.62, 0.5), uv=(0.2, 0.2), spread=0.4))
    put(made, "sash_dark", hall.plain((-0.2, 0.2), (0.42, 0.86), (0.2, 0.222)))
    put(made, "torii_red", *(hall.plain((x - 0.02, x + 0.02), (0.35, 0.97), (0.3, 0.34)) for x in (-0.27, 0.27)))
    for turn in (1, -1):
        a, b, c, d = (hall.at(x, y, z) for x, y, z in ((-0.45, 0.94, 0.48 * turn), (0.45, 0.94, 0.48 * turn), (0.45, 1.3, 0.0), (-0.45, 1.3, 0.0)))
        n = hardware.unit(np.cross(b - a, d - a))
        n = n if n[1] > 0 else -n
        put(made, "tile_edge", hardware.block((a + c) / 2, (hall.side, n, np.cross(hall.side, n)), (0.9, 0.05, 0.6)))
    put(made, "tile_edge", hall.box((-0.48, 0.48), (1.28, 1.36), (-0.05, 0.05), 0.012))
    return made, [hardware.block(foot + s.side * wide / 2 * k + UP * high / 2, s.axes, (0.2, high, 0.2)) for k in (-1, 1)]


def vboard(foot, face, low, turn=62.0, size=(2.0, 2.05)):
    made, hits, (wide, tall) = {}, [], size
    a = np.radians(turn / 2)
    right = np.cross(UP, face)
    apex = foot + face * 0.55
    for sign in (-1, 1):
        out = face * np.cos(np.pi / 2 - a) + right * sign * np.sin(np.pi / 2 - a)
        along = right * sign * np.cos(np.pi / 2 - a) - face * np.sin(np.pi / 2 - a)
        s = Spot(apex + along * (wide / 2 + 0.06), out)
        x, y = (-wide / 2, wide / 2), (low, low + tall)
        put(made, "sign_ad_quarry", plate(s, x, y, 0.032))
        put(made, "trim_white", s.plain(x, y, (0.0, 0.03)))
        put(made, "rust_iron", s.plain((x[0] - 0.05, x[0]), (y[0] - 0.05, y[1] + 0.05), (-0.04, 0.045)), s.plain((x[1], x[1] + 0.05), (y[0] - 0.05, y[1] + 0.05), (-0.04, 0.045)))
        put(made, "rust_iron", s.plain((x[0], x[1]), (y[0] - 0.05, y[0]), (-0.04, 0.045)), s.plain((x[0], x[1]), (y[1], y[1] + 0.05), (-0.04, 0.045)))
        for u in np.linspace(x[0] + 0.12, x[1] - 0.12, 3):
            put(made, "rust_iron", s.plain((u - 0.03, u + 0.03), (-0.5, y[1]), (-0.1, -0.04)))
        for v in (y[0] + 0.25, y[1] - 0.25):
            put(made, "rust_iron", s.plain((x[0], x[1]), (v - 0.025, v + 0.025), (-0.04, 0.0)))
        put(made, "rust_iron", s.plain((x[0], x[1]), (0.02, 0.14), (-0.13, -0.01)))
        put(made, "rust_iron", hardware.rod(s.at(0, y[1] - 0.4, -0.08), s.at(0, 0.0, -0.95), 0.025, 8))
        hits.append(hardware.block(s.at(0, (low + tall) / 2, 0), s.axes, (wide, low + tall, 0.14)))
    return made, hits


def lantern(foot, face, high):
    s, k = Spot(foot, face), high / 1.5
    made = {"stone_old": [hardware.lathe(foot, UP, np.array([0.27, 0.27, 0.2, 0.1, 0.085, 0.09, 0.1, 0.22, 0.24, 0.24, 0.0]) * k, np.array([-0.2, 0.08, 0.13, 0.17, 0.4, 0.62, 0.72, 0.8, 0.84, 0.9, 0.9]) * k, 6)]}
    for x in (-0.13, 0.13):
        for d in (-0.13, 0.13):
            put(made, "stone_old", s.plain(((x - 0.035) * k, (x + 0.035) * k), (0.9 * k, 1.16 * k), ((d - 0.035) * k, (d + 0.035) * k)))
    put(made, "sash_dark", s.plain((-0.1 * k, 0.1 * k), (0.9 * k, 1.16 * k), (-0.1 * k, 0.1 * k)))
    put(made, "stone_old", hardware.lathe(foot + UP * 1.15 * k, UP, np.array([0.0, 0.2, 0.36, 0.37, 0.2, 0.09, 0.05, 0.075, 0.06, 0.0]) * k, np.array([0.0, 0.0, 0.03, 0.07, 0.15, 0.2, 0.22, 0.28, 0.33, 0.36]) * k, 6))
    return made, [hardware.block(foot + UP * high / 2, s.axes, (0.4, high, 0.4))]


def endmark(foot, face, high):
    s = Spot(foot, face)
    made = {"steel": [hardware.rod(foot - UP * 0.5, foot + UP * (high + 0.04), 0.028, 10)], "marker_amber": [rounded(foot + UP * high + face * 0.045, face, 0.145), rounded(foot + UP * high - face * 0.045, -face, 0.145)]}
    put(made, "steel", hardware.lathe(foot + UP * high - face * 0.043, face, [0.146, 0.155, 0.155, 0.146], [0.0, 0.0, 0.086, 0.086], 28))
    put(made, "bar", s.plain((-0.05, 0.05), (0.4, 0.74), (0.03, 0.05)))
    return made, [hardware.block(foot + UP * 0.6, s.axes, (0.12, 1.4, 0.12))]


def noticecase(foot, face, wide, high):
    s, made = Spot(foot, face), {}
    x, y = (-wide / 2, wide / 2), (high - 0.95, high)
    for k in (x[0] + 0.05, x[1] - 0.05):
        put(made, "steel", s.plain((k - 0.03, k + 0.03), (-0.4, high), (-0.09, -0.03)))
    put(made, "steel", s.plain(x, y, (-0.03, 0.02)), s.plain((x[0] - 0.06, x[1] + 0.06), (high, high + 0.05), (-0.1, 0.17)))
    put(made, "sign_town_news", plate(s, (x[0] + 0.05, x[1] - 0.05), (y[0] + 0.05, y[1] - 0.05), 0.022))
    for lo, hi, a, b in ((x[0], x[0] + 0.05, *y), (x[1] - 0.05, x[1], *y), (-0.02, 0.02, *y), (*x, y[0], y[0] + 0.05), (*x, y[1] - 0.05, y[1])):
        put(made, "steel", s.plain((lo, hi), (a, b), (0.02, 0.1)))
    put(made, "window_pane", plate(s, (x[0] + 0.05, x[1] - 0.05), (y[0] + 0.05, y[1] - 0.05), 0.085))
    return made, [hardware.block(foot + UP * high / 2, s.axes, (wide, high, 0.25))]


def infoboard(foot, face, wide, high):
    s, made = Spot(foot, face), {}
    y = (high - 1.5, high - 0.12)
    for k in (-1, 1):
        put(made, "timber_old", hardware.block(s.at(k * (wide / 2 + 0.07), high / 2 - 0.25, 0), s.axes, (0.14, high + 0.5, 0.14), uv=(0.2, 0.1), spread=0.4))
    put(made, "timber_old", hardware.block(s.at(0, high - 0.06, 0), s.axes, (wide + 0.36, 0.1, 0.2), uv=(0.1, 0.3), spread=0.4), hardware.block(s.at(0, y[0] - 0.04, 0), s.axes, (wide, 0.08, 0.1), uv=(0.1, 0.5), spread=0.4))
    put(made, "timber_old", s.plain((-wide / 2, wide / 2), y, (-0.03, 0.02)))
    put(made, "sign_area_map", plate(s, (-wide / 2 + 0.03, wide / 2 - 0.03), (y[0] + 0.02, y[1] - 0.03), 0.025))
    return made, [hardware.block(foot + UP * high / 2, s.axes, (wide, high, 0.2))]


def awning(s, half, high, reach, name="awning_white"):
    top, low = high, high - 0.32
    a, b, c, d = s.at(-half, low, reach), s.at(half, low, reach), s.at(half, top, 0.03), s.at(-half, top, 0.03)
    n = hardware.unit(np.cross(b - a, d - a))
    n = n if n[1] > 0 else -n
    long, slope = 2 * half, np.linalg.norm(d - a)
    sheet = np.array([[0, slope], [long, slope], [long, 0], [0, 0]]) / 1.5
    made = {name: [quad([a, b, c, d], sheet, n), quad(np.array([a, b, c, d]) - n * 0.012, sheet, -n)]}
    count = max(round(long / 0.3), 2)
    for x, y in zip(np.linspace(-half, half, count + 1)[:-1], np.linspace(-half, half, count + 1)[1:], strict=True):
        m = (x + y) / 2
        for turn in (1, -1):
            q = [s.at(x, low, reach), s.at(x, low - 0.13, reach), s.at(m, low - 0.19, reach), s.at(y, low - 0.13, reach), s.at(y, low, reach)]
            p = np.array(q) + s.face * 0.004 * turn
            put(made, name, hardware.wound(p, np.array([[0, 0], [0, 0.1], [0.1, 0.13], [0.2, 0.1], [0.2, 0]]), np.tile(s.face * turn, (5, 1)), np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])))
    put(made, "steel", hardware.rod(a, b, 0.018, 8), *(hardware.rod(s.at(x, low - 0.25, 0.05), s.at(x, low, reach), 0.014, 8) for x in np.linspace(-half + 0.2, half - 0.2, 4)))
    return made


def oldshop(foot, face, high):
    a, b = foot[0], foot[1]
    level = min(a[1], b[1])
    middle = (a + b) / 2 * [1, 0, 1] + UP * level
    s, half = Spot(middle, face), np.linalg.norm((b - a) * [1, 0, 1]) / 2
    made = {}
    band = (high + 0.08, high + 1.0)
    put(made, "umber_band", s.plain((-half - 0.1, half + 0.1), band, (0.02, 0.2)), s.plain((-half - 0.14, half + 0.14), (band[1], band[1] + 0.06), (0.0, 0.24)))
    put(made, "sign_ad_sweets", plate(s, (-half * 0.72, half * 0.32), (band[0] + 0.12, band[1] - 0.12), 0.216))
    put(made, "trim_white", s.plain((-half * 0.72 - 0.03, half * 0.32 + 0.03), (band[0] + 0.09, band[1] - 0.09), (0.2, 0.212)))
    for name, parts in awning(s, half + 0.1, high + 0.06, 0.95).items():
        put(made, name, *parts)
    pier = min(half * 0.3, 1.2)
    for turn in (-1, 1):
        x = tuple(sorted((turn * half, turn * (half - pier))))
        put(made, "wall_greige", s.plain(x, (-0.3, high), (0.0, 0.07)))
        u = sum(x) / 2
        put(made, "sash_dark", s.plain((u - 0.36, u + 0.36), (0.6, high - 0.35), (0.07, 0.082)))
        for sign in (-1, 1):
            p, q = s.at(u - 0.34 * sign, 0.62, 0.1), s.at(u + 0.34 * sign, high - 0.37, 0.1)
            way = hardware.unit(q - p)
            put(made, "wall_concrete", hardware.block((p + q) / 2, (way, np.cross(face, way), face), (np.linalg.norm(q - p), 0.12, 0.05)))
    inner = half - pier
    for lo, hi in ((-inner, -0.05), (0.05, inner)):
        put(made, "shutter_grey", quad([s.at(lo, 0.02, 0.05), s.at(hi, 0.02, 0.05), s.at(hi, high - 0.1, 0.05), s.at(lo, high - 0.1, 0.05)], np.array([[0, high], [hi - lo, high], [hi - lo, 0], [0, 0]]) / 1.0, face))
        put(made, "steel", s.plain((lo, hi), (0.0, 0.07), (0.04, 0.075)), s.plain((lo - 0.03, lo + 0.03), (0.0, high), (0.04, 0.09)), s.plain((hi - 0.03, hi + 0.03), (0.0, high), (0.04, 0.09)))
        put(made, "steel", s.plain(((lo + hi) / 2 - 0.1, (lo + hi) / 2 + 0.1), (0.4, 0.45), (0.05, 0.085)))
    put(made, "wall_concrete", s.plain((-half - 0.1, half + 0.1), (-0.4, 0.03), (0.0, 0.35)))
    return made, [roadside.barrier(np.array([a, b]), high=2.5)]


def openbay(foot, face, deep, high):
    a, b = foot[0], foot[1]
    level = max(a[1], b[1])
    middle = (a + b) / 2 * [1, 0, 1] + UP * level
    s, half = Spot(middle, face), np.linalg.norm((b - a) * [1, 0, 1]) / 2
    made, top = {}, high + 2.2
    ring = np.array([s.at(-half, 0, 0), s.at(-half, 0, -deep), s.at(half, 0, -deep), s.at(half, 0, 0)])
    put(made, "wall_mortar_old", *slabbed(ring, level - 0.6, level + high + 0.1, 0.16, 3.0))
    for lo, hi, out in ((-half - 0.1, half + 0.1, 0.12),):
        skin = [s.at(lo, high + 0.32, out), s.at(hi, high + 0.32, out), s.at(hi, top, out), s.at(lo, top, out)]
        put(made, "fascia_white", quad(skin, np.array([[0, top - high], [hi - lo, top - high], [hi - lo, 0], [0, 0]]) / 2.4, face))
    for turn in (-1, 1):
        x = turn * (half + 0.1)
        skin = [s.at(x, high + 0.1, 0.12), s.at(x, high + 0.1, -deep - 0.1), s.at(x, high + 0.7, -deep - 0.1), s.at(x, top, 0.12)]
        put(made, "fascia_white", quad(skin, np.array([[0, 2.2], [deep, 2.2], [deep, 1.6], [0, 0]]) / 2.4, s.side * turn))
    ends = [s.at(-half - 0.3, top + 0.04, 0.35), s.at(half + 0.3, top + 0.04, 0.35), s.at(half + 0.3, high + 0.72, -deep - 0.35), s.at(-half - 0.3, high + 0.72, -deep - 0.35)]
    n = hardware.unit(np.cross(ends[1] - ends[0], ends[3] - ends[0]))
    n = n if n[1] > 0 else -n
    long, slope = np.linalg.norm(ends[1] - ends[0]), np.linalg.norm(ends[3] - ends[0])
    put(made, "roof_tin_red", quad(ends, np.array([[0, 0], [long, 0], [long, slope], [0, slope]]) / 2.7, n))
    put(made, "sash_dark", quad(np.array(ends) - n * 0.06, np.full((4, 2), 0.5), -n), hardware.block((ends[0] + ends[1]) / 2 - n * 0.05, (s.side, n, np.cross(s.side, n)), (long, 0.1, 0.05)))
    for p, q in ((ends[0], ends[3]), (ends[1], ends[2])):
        way = hardware.unit(q - p)
        put(made, "sash_dark", hardware.block((p + q) / 2 - n * 0.05, (way, n, np.cross(way, n)), (slope, 0.1, 0.05)))
    put(made, "timber_old", hardware.block(s.at(0, high + 0.16, 0.02), s.axes, (2 * half + 0.2, 0.34, 0.2), uv=(0.1, 0.2), spread=0.5))
    for x in np.linspace(-half + 0.1, half - 0.1, 4):
        put(made, "timber_old", hardware.block(s.at(x, high / 2 - 0.1, 0), s.axes, (0.17, high + 0.2, 0.17), uv=(0.3, 0.1), spread=0.4))
    q = [s.at(-half, high + 0.06, -deep), s.at(half, high + 0.06, -deep), s.at(half, high + 0.06, 0), s.at(-half, high + 0.06, 0)]
    put(made, "timber_old", quad(q, np.array([[0, deep], [2 * half, deep], [2 * half, 0], [0, 0]]) / 3.0, -UP))
    floor = [s.at(-half, 0.03, -deep), s.at(half, 0.03, -deep), s.at(half, 0.03, 0.25), s.at(-half, 0.03, 0.25)]
    put(made, "wall_concrete", quad(floor, np.array([[0, deep], [2 * half, deep], [2 * half, 0], [0, 0]]) / 2.0, UP), s.plain((-half, half), (-0.5, 0.03), (0.1, 0.25)))
    put(made, "timber_old", s.plain((-half + 0.4, half * 0.1), (0.8, 0.86), (-deep + 0.1, -deep + 0.75)), *(s.plain((x - 0.04, x + 0.04), (0.03, 0.8), (-deep + 0.2, -deep + 0.28)) for x in np.linspace(-half + 0.5, half * 0.1 - 0.1, 4)))
    for x, tall in ((half * 0.35, 1.9), (half * 0.6, 1.5)):
        put(made, "sash_dark", s.plain((x - 0.45, x + 0.45), (0.03, tall), (-deep + 0.12, -deep + 0.55)))
    return made, [hardware.slab(ring - UP * 0.3, ring + UP * (high + 1.5))]


def mirrors(foot, face, high):
    made = {"orange": [hardware.mirror_post(foot, high + 0.2)]}
    right = np.cross(UP, face)
    way = hardware.unit(-right * 0.95 + face * 0.3)
    put(made, "steel", hardware.rod(foot + UP * (high - 0.06) - right * 0.95, foot + UP * (high - 0.06) + right * 0.4, 0.024, 10))
    for out, x, axis in ((0.16, 0.46, hardware.unit(face + right * 0.25)), (0.1, -0.5, hardware.unit(way)), (0.1, -0.95, hardware.unit(way * 0.8 - face * 0.6))):
        axis = hardware.unit(axis - UP * 0.12)
        head = foot + UP * high + right * x + axis * (out + 0.1)
        got = hardware.mirror_head(head, axis, 0.3)
        put(made, "orange", got["orange"])
        put(made, "mirror", got["mirror"])
        put(made, "steel", hardware.rod(foot + UP * (high - 0.06) + right * x, head - axis * 0.1, 0.02, 8))
    s = Spot(foot, face)
    put(made, "sign_care_plate", plate(s, (-0.09, 0.09), (high - 1.45, high - 0.85), 0.062))
    put(made, "steel", s.plain((-0.095, 0.095), (high - 1.455, high - 0.845), (0.046, 0.06)))
    return made, [hardware.block(foot + UP, s.axes, (0.14, 2.6, 0.14))]


def pylon(foot, face, low, high, wide=0.82):
    s, made = Spot(foot, face), {}
    put(made, "pipe_sky", hardware.rod(foot + s.side * wide * 0.5 - UP * 0.5, foot + s.side * wide * 0.5 + UP * (high + 0.05), 0.06, 16))
    x = (-wide * 0.62, wide * 0.38)
    put(made, "trim_white", s.box(x, (low, high), (-0.09, 0.09), 0.02))
    put(made, "sign_ad_ward", plate(s, (x[0] + 0.02, x[1] - 0.02), (low + 0.02, high - 0.02), 0.094), back(s, (x[0] + 0.02, x[1] - 0.02), (low + 0.02, high - 0.02), -0.094))
    put(made, "pipe_sky", *(s.plain((k - 0.022, k + 0.022), (low - 0.02, high + 0.02), (-0.1, 0.1)) for k in x), s.plain((x[0], x[1]), (high, high + 0.07), (-0.1, 0.1)))
    return made, [hardware.block(foot + s.side * wide * 0.5 + UP, s.axes, (0.2, 2.6, 0.2))]


def diamond(foot, face, high, half=0.32):
    s, middle = Spot(foot, face), foot + UP * high + face * 0.05
    way, over = hardware.unit(s.side + UP), hardware.unit(UP - s.side)
    q = [middle - UP * half, middle + s.side * half, middle + UP * half, middle - s.side * half]
    made = {"sign_narrows": [quad(np.array(q) + face * 0.008, [[0.5, 1], [1, 0.5], [0.5, 0], [0, 0.5]], face)]}
    put(made, "steel", hardware.block(middle, (way, over, face), (half * 2**0.5, half * 2**0.5, 0.012)), hardware.rod(foot - UP * 0.5, foot + UP * (high + 0.2), 0.03, 12), *(s.plain((-0.12, 0.12), (high + k - 0.015, high + k + 0.015), (0.0, 0.045)) for k in (-0.12, 0.12)))
    return made, [hardware.block(foot + UP, s.axes, (0.12, 2.6, 0.12))]


def built(thing, foot, face):
    kind, base, high = thing.kind, thing.base, thing.high
    if kind in ("flasher", "mirrors", "lantern", "endmark", "diamond"):
        return {"flasher": flasher, "mirrors": mirrors, "lantern": lantern, "endmark": endmark, "diamond": diamond}[kind](foot[0], face, high)
    if kind in ("jizo", "torii", "noticecase", "infoboard"):
        return {"jizo": jizo, "torii": torii, "noticecase": noticecase, "infoboard": infoboard}[kind](foot[0], face, base, high)
    if kind == "chevron":
        return chevron(foot[0], face, high, thing.style)
    if kind == "bamboo":
        return bamboo(foot, high)
    if kind == "lagging":
        return lagging(foot, high, face)
    if kind == "vboard":
        return vboard(foot[0], face, high, base or 62.0)
    if kind == "oldshop":
        return oldshop(foot, face, high)
    if kind == "openbay":
        return openbay(foot, face, base, high)
    return pylon(foot[0], face, base, high)


def config():
    lamps = []
    for k, (name, lut) in enumerate((("upper", "(|0=1|0.47=1|0.5=0|0.97=0|1=1|)"), ("lower", "(|0=0|0.47=0|0.5=1|0.97=1|1=0|)"))):
        tag, spot = f"FUTATSUZUKA_BEND_{name.upper()}", 380 + 2 * k
        flash = f"FLASHING_FREQUENCY=0.9\nFLASHING_SMOOTHNESS=LINEAR\nFLASHING_SKIP_OFF_STATE=0\nFLASHING_NOISE_AMPLITUDE=0\nFLASHING_MIN_VALUE=0\nFLASHING_SYNCED=1\nFLASHING_LUT={lut}\n"
        lamps.append(f"[CONDITION_{spot}]\nNAME={tag}\nINPUT=ONE\n{flash}")
        lamps.append(f"[CONDITION_{spot + 1}]\nNAME={tag}_NIGHT\nINPUT=SUN\nLUT=(|0=0|86=0|88=1|180=1|)\n{flash}")
        lamps.append(f"[MATERIAL_ADJUSTMENT_{spot}]\nACTIVE=1\nDESCRIPTION=bend warning lamp {name} by day\nMATERIALS=flasher_{name}\nKEY_0=ksAmbient\nVALUE_0=0.9\nVALUE_0_OFF=0.1\nKEY_1=ksDiffuse\nVALUE_1=0.3\nVALUE_1_OFF=0.1\nCONDITION={tag}\n")
        lamps.append(f"[MATERIAL_ADJUSTMENT_{spot + 1}]\nACTIVE=1\nDESCRIPTION=bend warning lamp {name} at night\nMATERIALS=flasher_{name}\nKEY_0=ksEmissive\nVALUE_0=255,120,20,0.008\nVALUE_0_OFF=0,0,0\nCONDITION={tag}_NIGHT\n")
    return "\n".join(lamps)


def foliage(rng, size=1024):
    image, half = Image.new("RGBA", (size, size), (98, 124, 52, 0)), size // 2
    draw = ImageDraw.Draw(image)
    for cell in range(4):
        left, low = cell % 2 * half, (cell // 2 + 1) * half
        turns = np.radians(rng.uniform(-24, 24, 5) + np.linspace(-46, 46, 5))
        for turn in rng.permutation(turns):
            start = np.array([left + half / 2, low - half * 0.03])
            reach = half * rng.uniform(0.5, 0.74)
            twig = start + reach * np.array([np.sin(turn), -np.cos(turn)]) * 0.62
            draw.line([*start, *twig], fill=(112, 118, 58, 255), width=max(size // 256, 1))
            for k in range(9):
                root = start + (twig - start) * (0.3 + 0.7 * k / 8)
                a = turn + rng.uniform(0.12, 0.75) * (-1) ** k * (k < 8)
                long, wide = half * rng.uniform(0.2, 0.34), half * rng.uniform(0.016, 0.026)
                way = np.array([np.sin(a), -np.cos(a)])
                side = np.array([way[1], -way[0]])
                u = np.linspace(0, 1, 12)
                broad = wide * np.sin(np.pi * u**0.62)[:, None] * side
                spine = root + (u * long)[:, None] * way + (u**2 * half * 0.02)[:, None] * [0, 1]
                edge = np.concatenate([spine + broad, (spine - broad)[::-1]])
                edge = np.stack([edge[:, 0].clip(left + 3, left + half - 4), edge[:, 1].clip(low - half + 3, low - 4)], -1)
                ink = np.array([98, 128, 48]) * rng.uniform(0.72, 1.24) + rng.uniform(-6, 14) * np.array([1.0, 0.5, 0.0])
                draw.polygon([tuple(q) for q in edge], fill=(*(int(v) for v in ink.clip(0, 255)), 255))
                draw.line([tuple(q) for q in spine[:-2]], fill=(*(int(v) for v in (ink * 1.14).clip(0, 255)), 255), width=max(size // 512, 1))
    return image


def pictures(picture, grain, size=512):
    rng = np.random.default_rng(1421)
    y, x = np.mgrid[0:size, 0:size]

    def noise(*wide):
        a = gaussian_filter(rng.normal(size=(size, size)), wide, mode="wrap")
        return (a / a.std())[..., None]

    def toned(ink, *waves):
        return picture(np.clip(np.array(ink) * (1 + sum(share * wave for share, wave in waves)), 0, 255))

    def mixed(ink, other, share):
        return np.array(ink) * (1 - share) + np.array(other) * share

    def patch(wave, low, high):
        return np.clip((wave - low) / (high - low), 0, 1)

    def stems(ink, pale):
        node = (y % 128) / 128
        ring = np.exp(-(((node - 0.5) / 0.018) ** 2))[..., None]
        under = np.exp(-(((node - 0.56) / 0.035) ** 2))[..., None]
        skin = mixed(ink, pale, 0.55 * under) * (1 - 0.42 * ring)
        return picture(np.clip(skin * (1 + 0.05 * noise(26, 1.2) + 0.09 * noise(30, 20)), 0, 255))

    fibre, broad = noise(40, 0.8), noise(26, 26)
    lens = np.hypot(x - size / 2, y - size / 2) / (size / 2)
    facet = 0.86 + 0.14 * np.cos(x * 2 * np.pi / 26) * np.cos(y * 2 * np.pi / 26)
    glass = (np.clip(1.12 - 0.35 * lens**2, 0, 1.2) * facet)[..., None]
    slat = (y % 40) / 40
    return {
        "culm": stems((104, 132, 66), (176, 186, 150)),
        "spray_bamboo": foliage(rng, 2 * size),
        "culm_dry": stems((158, 146, 96), (190, 182, 146)),
        "stone_old": picture(np.clip(mixed((138, 136, 126), (86, 92, 66), patch(broad, 0.3, 1.6) * 0.7) * (1 + 0.08 * noise(1, 1) + 0.05 * noise(5, 5)), 0, 255)),
        "timber_old": toned((86, 66, 50), (0.12, fibre), (0.1, broad), (0.04, noise(1, 1))),
        "board_dark": toned((58, 58, 60), (0.12, noise(0.9, 30)), (0.12, broad), (0.05, noise(1, 1))),
        "tile_edge": toned((84, 88, 92), (0.05, noise(1, 1)), (0.12, broad)),
        "torii_red": picture(np.clip(mixed((186, 48, 32), (126, 78, 60), patch(noise(9, 4), 1.2, 2.4)) * (1 + 0.04 * broad), 0, 255)),
        "cloth_red": toned((176, 26, 30), (0.05, noise(1, 1)), (0.1, noise(18, 3))),
        "rust_iron": picture(np.clip(mixed((126, 56, 40), (92, 50, 34), patch(noise(7, 7), 0.0, 1.6)) * (1 + 0.07 * noise(1.2, 1.2)), 0, 255)),
        "flasher_case": picture(np.clip(mixed((222, 168, 34), (150, 108, 50), patch(noise(16, 6), 1.0, 2.6) * 0.8) * (1 + 0.03 * broad), 0, 255)),
        "flasher_upper": picture(np.clip(np.array([236, 132, 30]) * glass, 0, 255)),
        "flasher_lower": picture(np.clip(np.array([236, 118, 30]) * glass, 0, 255)),
        "marker_amber": picture(np.clip(np.array([238, 128, 30]) * np.where(lens > 0.9, 0.82, 1.0)[..., None] * facet[..., None], 0, 255)),
        "awning_white": picture(np.clip(mixed((216, 214, 206), (150, 148, 138), patch(noise(30, 5), 0.4, 2.2) * 0.6) * (1 + 0.03 * noise(2, 2)), 0, 255)),
        "shutter_grey": picture(np.clip(np.array([132, 142, 148]) * (0.8 + 0.28 * np.sin(np.pi * slat) ** 0.7)[..., None] * (1 + 0.05 * noise(20, 3) + 0.05 * broad), 0, 255)),
        "fascia_white": picture(np.clip(mixed((222, 222, 216), (158, 150, 136), patch(noise(40, 3), 0.8, 2.6) * 0.6) * np.where(x % 128 < 3, 0.8, 1.0)[..., None], 0, 255)),
        "wall_mortar_old": picture(np.clip(mixed((186, 160, 128), (120, 100, 82), patch(noise(34, 9), 0.4, 2.0) * 0.7) * (1 + 0.04 * noise(1, 1)), 0, 255)),
    }


def boards(fitted, bold, black):
    out, white, ink, blue = {}, (238, 238, 234), (34, 34, 36), (26, 66, 150)
    for side, turn in (("left", -1), ("right", 1)):
        board = Image.new("RGB", (384, 528), (238, 196, 30))
        draw = ImageDraw.Draw(board)
        draw.polygon([(192 + turn * u, v) for u, v in ((-128, 34), (6, 34), (134, 264), (6, 494), (-128, 494), (0, 264))], fill=(22, 22, 22))
        draw.rectangle([4, 4, 379, 523], outline=(196, 158, 24), width=5)
        out[f"chevron_{side}"] = board
    ramp = np.linspace(0, 1, 1040)[:, None, None]
    share = np.clip((ramp - 0.38) / 0.24, 0, 1)
    quarry = Image.fromarray(np.broadcast_to((np.array(white) * (1 - share) + np.array([48, 134, 206]) * share), (1040, 1024, 3)).astype(np.uint8).copy())
    fitted(quarry, black, "多摩開石株式会社", 512, 150, 148, blue, 940)
    fitted(quarry, bold, "玉の内採石場", 512, 360, 142, blue, 800)
    fitted(quarry, black, "日向鉱業所", 512, 610, 128, white, 620)
    fitted(quarry, bold, "砕石  再生砕石  販売", 512, 780, 84, white, 860)
    fitted(quarry, bold, "コンクリート廃材受入れ", 512, 910, 80, white, 880)
    out["ad_quarry"] = quarry
    ready = Image.new("RGB", (1536, 454), (30, 92, 178))
    draw = ImageDraw.Draw(ready)
    draw.rectangle([1176, 0, 1536, 454], fill=white)
    draw.polygon([(1226, 186), (1370, 186), (1370, 104), (1494, 227), (1370, 350), (1370, 268), (1226, 268)], fill=(30, 92, 178))
    fitted(ready, black, "多摩みどり生コン", 588, 140, 150, white, 1090)
    fitted(ready, black, "日向セメント工場", 588, 318, 150, white, 1090)
    out["way_ready"] = ready
    garden = Image.new("RGB", (768, 1382), white)
    draw = ImageDraw.Draw(garden)
    draw.rectangle([400, 0, 768, 760], fill=(126, 178, 44))
    for cx, cy, r in ((560, 250, 130), (650, 370, 110), (500, 400, 120), (590, 480, 130)):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(64, 132, 44))
    draw.rectangle([570, 560, 604, 740], fill=(96, 66, 40))
    for k, letter in enumerate("植木と花"):
        fitted(garden, black, letter, 200, 140 + k * 205, 190, (20, 116, 66))
    draw.rectangle([0, 900, 768, 1140], fill=(236, 190, 40))
    fitted(garden, black, "造園・剪定", 384, 1020, 150, (180, 40, 36), 700)
    draw.rectangle([0, 1140, 768, 1382], fill=blue)
    fitted(garden, bold, "みやま緑化園", 384, 1262, 128, white, 700)
    out["ad_garden"] = garden
    poster = Image.new("RGB", (512, 704), (18, 96, 66))
    draw = ImageDraw.Draw(poster)
    draw.rectangle([26, 26, 485, 677], outline=white, width=10)
    fitted(poster, black, "秋の", 256, 130, 110, white, 420)
    fitted(poster, black, "交通安全", 256, 270, 128, (240, 206, 60), 430)
    fitted(poster, bold, "ゆずる心で", 256, 420, 80, white, 420)
    fitted(poster, bold, "事故のない町", 256, 520, 74, white, 420)
    fitted(poster, bold, "町の交通安全の会", 256, 630, 44, white, 400)
    out["poster_town"] = poster
    rule = Image.new("RGB", (640, 552), white)
    fitted(rule, bold, "ごみ置き場のきまり", 320, 84, 72, ink, 590)
    for k, text in enumerate(("燃えるごみ  月・木", "びん・かん  第二水", "古紙・古着  第四水")):
        fitted(rule, bold, text, 320, 210 + k * 96, 62, (40, 60, 120), 560)
    fitted(rule, bold, "朝八時までに出してください", 320, 494, 48, (176, 36, 36), 580)
    out["rule_plate"] = rule
    news = Image.new("RGB", (1024, 680), (92, 112, 84))
    draw = ImageDraw.Draw(news)
    for x, y, wide, tall, tone, words in ((60, 60, 260, 360, white, ("自治会", "お知らせ")), (360, 50, 220, 300, (244, 232, 190), ("防火", "週間")), (620, 70, 330, 240, (222, 236, 244), ("文化祭", "ご案内")), (360, 390, 270, 220, white, ("粗大ごみ", "回収日")), (670, 350, 260, 280, (246, 220, 214), ("健康", "体操教室"))):
        draw.rectangle([x + 5, y + 6, x + wide + 5, y + tall + 6], fill=(62, 78, 58))
        draw.rectangle([x, y, x + wide, y + tall], fill=tone)
        fitted(news, bold, words[0], x + wide / 2, y + 56, 60, blue, wide - 40)
        fitted(news, bold, words[1], x + wide / 2, y + 126, 50, ink, wide - 40)
        for k in range(int((tall - 180) // 24)):
            draw.line([x + 26, y + 176 + k * 24, x + wide - 26 - 30 * (k % 3), y + 176 + k * 24], fill=(120, 120, 120), width=4)
    out["town_news"] = news
    area = Image.new("RGB", (1280, 860), (150, 92, 66))
    draw = ImageDraw.Draw(area)
    fitted(area, black, "日の出の里 案内図", 640, 92, 110, (238, 226, 200), 1080)
    draw.rectangle([60, 180, 1219, 800], fill=(196, 150, 118), outline=(238, 226, 200), width=8)
    draw.line([(70, 700), (300, 610), (520, 640), (800, 470), (1210, 300)], fill=(238, 226, 200), width=26, joint="curve")
    draw.line([(520, 640), (600, 420), (560, 190)], fill=(238, 226, 200), width=16, joint="curve")
    draw.line([(80, 760), (420, 730), (760, 610), (1210, 470)], fill=(96, 132, 150), width=16, joint="curve")
    for x, y, text in ((330, 540, "現在地"), (700, 300, "二ツ塚峠"), (980, 420, "坂本"), (960, 690, "平井川")):
        fitted(area, bold, text, x, y, 62, (74, 38, 26), 260)
    draw.ellipse([312, 585, 348, 621], fill=(196, 40, 30))
    out["area_map"] = area
    sweets = Image.new("RGB", (1536, 280), (32, 32, 36))
    draw = ImageDraw.Draw(sweets)
    draw.rectangle([8, 8, 1527, 271], outline=(214, 212, 204), width=6)
    draw.ellipse([60, 45, 250, 235], fill=(224, 222, 214))
    fitted(sweets, black, "菓", 155, 140, 130, (32, 32, 36))
    fitted(sweets, black, "多摩屋製菓支店", 880, 140, 160, (224, 222, 214), 1160)
    out["ad_sweets"] = sweets
    ward = Image.new("RGB", (400, 1800), white)
    draw = ImageDraw.Draw(ward)
    draw.rectangle([0, 0, 400, 180], fill=(38, 140, 204))
    draw.polygon([(200, 36), (236, 90), (200, 144), (164, 90)], fill=white)
    draw.polygon([(60, 330), (180, 230), (180, 290), (340, 290), (340, 440), (280, 440), (280, 370), (180, 370), (180, 430)], fill=(206, 34, 40))
    for k, letter in enumerate("みやま病院"):
        fitted(ward, black, letter, 230, 590 + k * 225, 200, blue)
    for k, letter in enumerate("内科・整形外科・リハビリ"):
        fitted(ward, bold, "｜" if letter == "ー" else letter, 70, 540 + k * 94, 62, blue)
    out["ad_ward"] = ward
    care = Image.new("RGB", (192, 640), (40, 92, 170))
    for k, letter in enumerate("自転車注意"):
        fitted(care, black, letter, 96, 74 + k * 122, 108, white)
    out["care_plate"] = care
    narrows = Image.new("RGB", (512, 512), (240, 188, 28))
    draw = ImageDraw.Draw(narrows)
    draw.polygon([(256, 22), (490, 256), (256, 490), (22, 256)], outline=(28, 26, 24), width=14)
    for turn in (-1, 1):
        draw.line([(256 + turn * 92, 372), (256 + turn * 92, 300), (256 + turn * 38, 236), (256 + turn * 38, 142)], fill=(28, 26, 24), width=34, joint="curve")
    out["narrows"] = narrows
    return out
