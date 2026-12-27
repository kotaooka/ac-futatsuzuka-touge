from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw

from . import hardware
from .crossing import CUT, cut
from .fittings import Spot
from .hardware import UP

KINDS = ("blade", "hopper", "speakers", "crossarm", "binbox", "brigade", "housestone", "wrap", "barepost", "steps", "carport")
NOTICES = {
    "bar_long": (5.4, 0.8, False),
    "survey_name": (0.55, 2.3, True),
    "wall_note": (0.6, 0.45, False),
    "town_info": (0.7, 1.6, True),
    "cross_wait": (0.36, 1.5, True),
    "diner_red": (3.2, 0.8, False),
    "ad_hall": (1.1, 2.8, True),
    "small_shop": (0.9, 0.6, True),
    "garden_letters": (2.6, 0.5, True),
    "garden_board": (1.6, 1.3, True),
}
DOUBLE = ("ad_hall",)
BLADE = (0.55, 2.2)
STONE = (0.62, 0.42)


def put(made, name, *parts):
    for part in parts:
        made.setdefault(name, []).extend(part if isinstance(part, list) else [part])


def pillar(foot, wide=0.14, high=2.6):
    return hardware.block(foot + UP * (high / 2 - 0.25), (np.array([1.0, 0, 0]), UP, np.array([0, 0, 1.0])), (wide, high + 0.5, wide))


def blade(foot, face, low):
    s, made, (wide, tall) = Spot(foot, face), {}, BLADE
    out, y = (0.14, 0.14 + wide), (low, low + tall)
    put(made, "trim_white", s.box((-0.075, 0.075), y, out, 0.015))
    for turn in (-1, 1):
        t = Spot(s.at(0, 0, sum(out) / 2), s.side * turn)
        put(made, "sign_bar_side", t.front((-wide / 2 + 0.02, wide / 2 - 0.02), (y[0] + 0.03, y[1] - 0.03), 0.079))
    for v in (y[0] + 0.3, y[1] - 0.3):
        put(made, "steel", s.plain((-0.025, 0.025), (v - 0.025, v + 0.025), (0.0, out[0] + 0.02)), s.plain((-0.07, 0.07), (v - 0.09, v + 0.09), (0.0, 0.012)))
        put(made, "bolt", *(hardware.lathe(s.at(x, v + u, 0.012), face, [0.012, 0.012, 0.0], [0.0, 0.01, 0.012], 6) for x in (-0.05, 0.05) for u in (-0.06, 0.06)))
    return made, []


def hopper(foot, face, wide, high):
    s, made, r = Spot(foot, face), {}, wide / 2
    neck, waist, brim = high * 0.3, high * 0.56, high * 0.86
    put(made, "rust_iron", hardware.lathe(foot, UP, [0.13, 0.13, r, r + 0.03, r + 0.03, r], [neck - 0.14, neck, waist, waist, waist + 0.05, waist + 0.05], 28))
    put(made, "rust_iron", hardware.lathe(foot, UP, [r * 0.985, r * 0.985], [waist + 0.05, brim - 0.16], 28))
    put(made, "pipe_mint", hardware.lathe(foot, UP, [r, r + 0.012, r + 0.012, r * 0.42, 0.3], [brim - 0.16, brim - 0.16, brim, high - 0.09, high - 0.05], 28))
    put(made, "steel", hardware.lathe(foot, UP, [0.3, 0.32, 0.32, 0.0], [high - 0.05, high - 0.05, high, high + 0.03], 20), hardware.lathe(foot, UP, [0.09, 0.09], [neck - 0.42, neck - 0.14], 14))
    for a in np.radians((45, 135, 225, 315)):
        way = np.cos(a) * s.side + np.sin(a) * face
        top, low = foot + way * (r + 0.02), foot + way * (r + 0.09)
        put(made, "rust_iron", hardware.rod(low - UP * 0.5, top + UP * (brim - 0.2), 0.036, 10), hardware.block(low + UP * 0.02, s.axes, (0.2, 0.04, 0.2)))
        turn = np.cos(a + np.pi / 2) * s.side + np.sin(a + np.pi / 2) * face
        put(made, "rust_iron", hardware.rod(low + UP * neck * 0.4, foot + turn * (r + 0.07) + UP * neck * 1.3, 0.016, 6), hardware.rod(low + UP * neck * 1.3, foot + turn * (r + 0.07) + UP * neck * 0.4, 0.016, 6))
    rail = s.at(0, 0, r + 0.16)
    put(made, "rust_iron", *(hardware.rod(rail + s.side * x + UP * 0.3, rail + s.side * x + UP * (brim + 0.25), 0.014, 6) for x in (-0.17, 0.17)))
    put(made, "rust_iron", *(hardware.rod(rail - s.side * 0.17 + UP * v, rail + s.side * 0.17 + UP * v, 0.01, 6) for v in np.arange(0.5, brim + 0.2, 0.3)))
    return made, [pillar(foot, wide, high)]


def speakers(foot, face, high):
    s, made = Spot(foot, face), {}
    put(made, "steel", hardware.lathe(foot, UP, [0.11, 0.11, 0.09, 0.09, 0.07, 0.07, 0.0], [-0.6, high * 0.4, high * 0.4 + 0.06, high * 0.72, high * 0.72 + 0.06, high, high + 0.02], 18), s.plain((-0.2, 0.2), (0.0, 0.03), (-0.2, 0.2)))
    for k, turn in enumerate(np.radians((0, 95, 180, 265))):
        way = hardware.unit(np.cos(turn) * face + np.sin(turn) * s.side)
        root = foot + UP * (high - 0.5 - 0.5 * (k % 2))
        put(made, "steel", hardware.rod(root, root + way * 0.34, 0.022, 8))
        mouth = hardware.unit(way - UP * 0.12)
        put(made, "case_white", hardware.lathe(root + way * 0.24, mouth, [0.0, 0.075, 0.085, 0.07, 0.1, 0.17, 0.235, 0.24], [0.0, 0.0, 0.16, 0.19, 0.3, 0.42, 0.5, 0.5], 20))
        put(made, "steel", hardware.lathe(root + way * 0.24, mouth, [0.235, 0.165, 0.095, 0.0], [0.498, 0.42, 0.31, 0.24], 20, inside=True))
    put(made, "case_white", s.box((-0.22, 0.22), (1.35, 2.15), (0.1, 0.32), 0.015))
    put(made, "steel", s.plain((-0.25, 0.25), (2.15, 2.18), (0.08, 0.36)), *(s.plain((-0.13, 0.13), (v, v + 0.03), (-0.12, 0.12)) for v in (1.5, 1.98)))
    top = foot + UP * high
    put(made, "steel", hardware.rod(top, top + UP * 1.1, 0.014, 8), *(hardware.rod(top + UP * v - s.side * w, top + UP * v + s.side * w, 0.006, 6) for v, w in ((0.55, 0.32), (0.75, 0.28), (0.95, 0.24))))
    return made, [pillar(foot, 0.24)]


def crossarm(foot, face, high, reach=3.4):
    s, made = Spot(foot, face), {}
    turn = np.linspace(0, np.pi / 2, 9)[:, None]
    bend = foot + UP * (high - 0.8) + s.side * 0.8 * (1 - np.cos(turn)) + UP * 0.8 * np.sin(turn)
    line = [foot + UP * 0.05, *bend, foot + UP * high + s.side * reach]
    for a, b in pairwise(line):
        put(made, "steel", hardware.rod(a, b + hardware.unit(b - a) * 0.008, 0.057, 14))
    put(made, "steel", hardware.lathe(foot, UP, [0.09, 0.09, 0.057], [-0.5, 0.35, 0.4], 14))
    ring, wide, tall = CUT["crosswalk"]
    middle = foot + UP * (high - 0.02) + s.side * (reach - 0.4)
    for way in (1, -1):
        put(made, "sign_crosswalk", cut(middle + face * way * 0.082, face * way, ring, wide, tall))
        put(made, "steel", cut(middle + face * way * 0.07, -face * way, ring, wide, tall))
    put(made, "steel", *(s.plain((reach - 0.4 + x - 0.02, reach - 0.4 + x + 0.02), (high - 0.08, high + 0.07), (-0.07, 0.07)) for x in (-0.18, 0.18)))
    return made, [pillar(foot)]


def binbox(foot, face, wide=1.5, deep=0.85, high=1.15):
    made, hits = {}, []
    for at in foot:
        s, w, d = Spot(at, face), wide / 2, deep / 2
        put(made, "case_white", s.box((-w, w), (0.1, high - 0.32), (-d, d), 0.015))
        cheek = [(0.0 + high - 0.34, d), (high - 0.34, -d), (high, -d), (high, -d + 0.1)]
        for turn in (-1, 1):
            p = np.array([s.at(turn * w, y, z) for y, z in cheek])
            tris = np.array([[0, 1, 2], [0, 2, 3]])
            put(made, "case_white", hardware.wound(p, np.array(cheek) * 0.4, np.tile(s.side * turn, (4, 1)), tris))
        put(made, "case_white", s.plain((-w, w), (high - 0.34, high), (-d, -d + 0.02)))
        lid = hardware.unit(UP * (deep - 0.1) + face * 0.34)
        middle, slope = s.at(0, high - 0.155, 0.055), np.hypot(deep - 0.1, 0.34)
        put(made, "steel", hardware.block(middle, (s.side, np.cross(lid, s.side), lid), (wide + 0.05, slope + 0.05, 0.025)), s.plain((-w - 0.02, w + 0.02), (high - 0.01, high + 0.015), (-d - 0.02, -d + 0.13)))
        front = s.at(0, high - 0.29, d - 0.03)
        put(made, "sash_dark", hardware.block(front + lid * 0.035, (s.side, np.cross(lid, s.side), lid), (0.32, 0.03, 0.035)), *(s.plain((x - 0.05, x + 0.05), (0.0, 0.1), (z - 0.05, z + 0.05)) for x in (-w + 0.12, w - 0.12) for z in (-d + 0.1, d - 0.1)))
        put(made, "steel", *(s.plain((x - 0.012, x + 0.012), (0.14, high - 0.38), (d, d + 0.012)) for x in np.linspace(-w + 0.15, w - 0.15, 5)))
        hits.append(hardware.block(s.at(0, high / 2, 0), s.axes, (wide, high, deep)))
    return made, hits


def framed(s, x, y, d, name, made):
    put(made, "steel", s.plain(x, y, (d, d + 0.05)), *(s.plain(a, b, (d + 0.05, d + 0.08)) for a, b in (((x[0], x[0] + 0.045), y), ((x[1] - 0.045, x[1]), y), (x, (y[0], y[0] + 0.045)), (x, (y[1] - 0.045, y[1])))))
    put(made, name, s.front((x[0] + 0.045, x[1] - 0.045), (y[0] + 0.045, y[1] - 0.045), 0.055 + d))


def brigade(foot, face, high):
    a, b = foot[0], foot[-1]
    s, half, made = Spot((a + b) / 2, face), np.linalg.norm((b - a) * [1, 0, 1]) / 2, {}
    door = min(1.75, half - 1.0)
    for x in ((-half, -door), (door, half)):
        put(made, "wall_brown", *(hardware.block(s.at(sum(x) / 2, y + 0.145, 0.02), s.axes, (x[1] - x[0], 0.28, 0.06), uv=(0.1, 0.1 + 0.07 * k), spread=0.3) for k, y in enumerate(np.arange(-0.15, high, 0.3))))
    put(made, "steel", s.box((-door - 0.06, door + 0.06), (high - 0.02, high + 0.36), (0.0, 0.26), 0.02), *(s.plain((x - 0.05, x + 0.05), (-0.1, high), (0.0, 0.08)) for x in (-door, door)))
    put(made, "sign_brigade_shutter", s.front((-door + 0.05, door - 0.05), (0.06, high - 0.02), 0.035))
    put(made, "sash_dark", s.plain((-door, door), (0.0, 0.06), (0.0, 0.06)))
    put(made, "steel", *(s.plain((-door + 0.05, door - 0.05), (y, y + 0.012), (0.035, 0.044)) for y in np.arange(0.2, high - 0.1, 0.16)))
    gap = (door + half) / 2
    for x, wide in ((-gap, min(half - door - 0.2, 1.1)), (gap, min(half - door - 0.2, 1.3))):
        framed(s, (x - wide / 2, x + wide / 2), (1.0, 2.0), 0.05, "sign_brigade_case", made)
    lamp = s.at(0, high + 0.55, 0.0)
    put(made, "steel", hardware.rod(lamp, lamp + face * 0.26, 0.02, 8), hardware.lathe(lamp + face * 0.26 - UP * 0.05, UP, [0.05, 0.075, 0.075, 0.0], [-0.02, 0.0, 0.03, 0.035], 14))
    put(made, "cloth_red", hardware.lathe(lamp + face * 0.26, UP, [0.065, 0.08, 0.06, 0.0], [0.0, 0.08, 0.17, 0.2], 16))
    q = Spot(s.at(-half - 0.45, 0, 0.5), face)
    put(made, "cloth_red", q.box((-0.24, 0.24), (0.75, 1.45), (-0.12, 0.12), 0.02))
    put(made, "steel", *(q.plain((x - 0.02, x + 0.02), (-0.3, 0.76), (-0.03, 0.03)) for x in (-0.18, 0.18)), q.plain((-0.27, 0.27), (1.45, 1.47), (-0.15, 0.16)), q.plain((0.14, 0.17), (1.02, 1.18), (0.12, 0.14)))
    return made, [hardware.block(q.at(0, 0.7, 0), q.axes, (0.5, 1.5, 0.26))]


def housestone(foot, face, wide, high):
    s, made = Spot(foot, face), {}
    half, eave, deep = wide / 2, high - 0.28 * wide, 0.22
    ring = np.array([(-half, -0.3), (half, -0.3), (half, eave), (half * 0.45, high - 0.02), (0.0, high), (-half * 0.45, high - 0.02), (-half, eave)])
    fan = np.array([[0, k, k + 1] for k in range(1, len(ring) - 1)])
    for turn in (-1, 1):
        p = np.array([s.at(x, y, turn * deep / 2) for x, y in ring])
        put(made, "case_white", hardware.wound(p, ring * 0.5 + 0.3, np.tile(face * turn, (len(ring), 1)), fan.copy()))
    for p, q in zip(ring, np.roll(ring, -1, 0), strict=True):
        n = hardware.unit(s.side * (q - p)[1] - UP * (q - p)[0])
        corners = np.array([s.at(*p, deep / 2), s.at(*q, deep / 2), s.at(*q, -deep / 2), s.at(*p, -deep / 2)])
        put(made, "case_white", hardware.wound(corners, np.array([[0, 0], [0.4, 0], [0.4, 0.2], [0, 0.2]]), np.tile(n, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    x, y = (-half + 0.08, half - 0.08), (eave - (wide - 0.16) * STONE[1] / STONE[0], eave)
    put(made, "sash_dark", s.plain((x[0] - 0.02, x[1] + 0.02), (y[0] - 0.02, y[1] + 0.02), (deep / 2 - 0.01, deep / 2 + 0.012)))
    put(made, "sign_home_name", s.front(x, y, deep / 2 + 0.016))
    put(made, "wall_concrete", s.plain((-half - 0.08, half + 0.08), (-0.3, 0.06), (-deep / 2 - 0.07, deep / 2 + 0.07)))
    return made, [hardware.block(s.at(0, high / 2, 0), s.axes, (wide, high, deep))]


def wrap(foot, face, low, tall=1.5, radius=0.19):
    s, made = Spot(foot, face), {}
    a = np.linspace(-1.05, 1.05, 13)
    out = np.sin(a)[:, None] * s.side + np.cos(a)[:, None] * face
    p = np.stack([foot + UP * y + out * radius for y in (low, low + tall)])
    uv = np.stack(np.broadcast_arrays((a / 2.1 + 0.5)[None], np.array([[1.0], [0.0]])), -1)
    put(made, "sign_cross_wait", hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), np.tile(out, (2, 1)), hardware.lattice(2, len(a))))
    put(made, "steel", *(hardware.lathe(foot, UP, [radius + 0.004, radius + 0.004], [y, y + 0.02], 24) for y in (low + 0.08, low + tall - 0.1)))
    return made, []


def barepost(foot, face, high):
    made, hits = {}, []
    for at in foot:
        s = Spot(at, face)
        put(made, "post_white", hardware.lathe(at, UP, [0.038, 0.038, 0.03, 0.0], [-0.5, high, high + 0.012, high + 0.016], 16))
        put(made, "steel", *(s.plain((-0.045, 0.045), (y - 0.018, y + 0.018), (-0.045, 0.05)) for y in (high - 0.12, high - 0.5)), hardware.lathe(at, UP, [0.13, 0.13, 0.05], [-0.1, 0.012, 0.03], 18))
        hits.append(pillar(at, 0.12, min(high, 2.6)))
    return made, hits


def steps(foot, face, wide, high):
    s, made = Spot(foot, face), {}
    count = max(round(high / 0.2), 1)
    for k in range(count):
        put(made, "wall_concrete", s.plain((-wide / 2, wide / 2), (-0.3, high * (k + 1) / count), (0.0, (count - k) * 0.3)))
        put(made, "steel", s.plain((-wide / 2 + 0.04, wide / 2 - 0.04), (high * (k + 1) / count, high * (k + 1) / count + 0.004), ((count - k) * 0.3 - 0.07, (count - k) * 0.3 - 0.02)))
    return made, [hardware.block(s.at(0, high / 2, count * 0.15), s.axes, (wide, high, count * 0.3))]


def carport(foot, face, deep, high):
    a, b = foot[0], foot[-1]
    s, half, made = Spot((a + b) / 2, face), np.linalg.norm((b - a) * [1, 0, 1]) / 2, {}
    x = np.linspace(-half, half, 13)
    rise = high + 0.38 * np.sin(np.linspace(0.12, np.pi * 0.62, 13))
    slope = np.gradient(rise, x)
    for turn, gap in ((1, 0.012), (-1, 0.0)):
        p = np.stack([s.foot + x[:, None] * s.side + (rise + gap)[:, None] * UP + face * d for d in (0.0, -deep)])
        n = np.tile(hardware.unit(UP - slope[:, None] * s.side) * turn, (2, 1, 1))
        uv = np.stack(np.broadcast_arrays(x[None] / 2, np.array([[0.0], [deep / 2]])), -1)
        put(made, "roof_brown", hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(2, len(x))))
    for d in np.linspace(-0.03, -deep + 0.03, 6):
        for (u, y), (v, z) in pairwise(zip(x, rise, strict=True)):
            put(made, "sash_brown", hardware.rod(s.at(u, y - 0.03, d), s.at(v, z - 0.03, d), 0.028, 8))
    for u, y in ((x[0], rise[0]), (x[6], rise[6]), (x[-1], rise[-1])):
        put(made, "sash_brown", s.plain((u - 0.04, u + 0.04), (y - 0.06, y + 0.03), (-deep, 0.0)))
    for d in (-0.6, -deep + 0.6):
        put(made, "sash_brown", *(s.plain((u - 0.045, u + 0.045), (-0.4, y), (d - 0.045, d + 0.045)) for u, y in ((x[0] + 0.05, rise[0]), (x[-1] - 0.05, rise[-1]))))
    return made, [pillar(s.at(u, 0, d), 0.12) for u in (-half + 0.05, half - 0.05) for d in (-0.6, -deep + 0.6)]


def built(thing, foot, face):
    kind, base, high = thing.kind, thing.base, thing.high
    if kind in ("blade", "speakers", "crossarm", "wrap"):
        return {"blade": blade, "speakers": speakers, "crossarm": crossarm, "wrap": wrap}[kind](foot[0], face, high)
    if kind in ("hopper", "housestone", "steps"):
        return {"hopper": hopper, "housestone": housestone, "steps": steps}[kind](foot[0], face, base, high)
    if kind == "binbox":
        return binbox(foot, face)
    if kind == "barepost":
        return barepost(foot, face, high)
    if kind == "carport":
        return carport(foot, face, base, high)
    return brigade(foot, face, high)


def boards(fitted, bold, black, brush):
    out, white, ink = {}, (236, 235, 228), (36, 38, 42)
    navy, red, teal, yellow = (30, 66, 146), (190, 36, 40), (24, 112, 110), (238, 190, 36)

    def fresh(name, size, ground, edge=None, rim=8):
        image = Image.new("RGB", size, ground)
        draw = ImageDraw.Draw(image)
        if edge:
            draw.rectangle([0, 0, size[0] - 1, size[1] - 1], outline=edge, width=rim)
        out[name] = image
        return image, draw

    def tall(image, font, words, x, top, high, ink, step=1.08):
        for k, letter in enumerate(words):
            fitted(image, font, letter, x, top + (k + 0.5) * high * step, high, ink)

    image, _ = fresh("bar_long", (2048, 304), white, (166, 170, 172), 10)
    fitted(image, bold, "カラオケ・軽食", 470, 152, 122, navy, 720)
    fitted(image, black, "スナック やまぶき", 1400, 152, 178, navy, 1080)
    image, draw = fresh("bar_side", (256, 1024), teal, white, 8)
    draw.ellipse([58, 46, 198, 186], fill=white)
    fitted(image, brush, "酒", 128, 116, 104, teal)
    tall(image, black, "やまぶき", 128, 236, 162, white)
    image, _ = fresh("survey_name", (256, 1070), white, (150, 154, 156), 6)
    tall(image, bold, "山里設計測量", 128, 60, 146, ink)
    image, draw = fresh("wall_note", (512, 384), white, (120, 124, 126), 6)
    fitted(image, bold, "私有地につき", 256, 110, 66, ink, 440)
    fitted(image, black, "駐車ご遠慮ください", 256, 214, 58, red, 450)
    draw.line([(60, 300), (452, 300)], fill=(160, 162, 162), width=5)
    image, draw = fresh("town_info", (448, 1024), white, (120, 126, 130), 6)
    draw.rectangle([6, 6, 441, 170], fill=navy)
    fitted(image, black, "河川のご案内", 224, 88, 66, white, 400)
    draw.rectangle([44, 210, 404, 560], fill=(206, 222, 200))
    draw.line([(44, 480), (150, 430), (236, 380), (330, 300), (404, 280)], fill=(80, 140, 200), width=22, joint="curve")
    draw.line([(80, 210), (190, 360), (260, 470), (300, 560)], fill=(246, 244, 236), width=16, joint="curve")
    draw.ellipse([204, 380, 236, 412], fill=red)
    for k, text in enumerate(("川を大切にしましょう", "増水時は川に近づかない", "ごみを捨てない", "花火は禁止です")):
        fitted(image, bold, text, 224, 630 + k * 74, 38, ink, 384)
    fitted(image, bold, "日の出町", 224, 958, 46, navy, 300)
    image, draw = fresh("cross_wait", (246, 1024), yellow, (190, 146, 20), 6)
    tall(image, black, "歩行者横断", 123, 36, 172, ink, 1.1)
    image, draw = fresh("diner_red", (1536, 384), red, white, 12)
    fitted(image, brush, "お食事処 みのり屋", 768, 160, 196, white, 1360)
    fitted(image, bold, "うどん・定食・お弁当", 768, 316, 74, (246, 214, 90), 980)
    image, draw = fresh("ad_hall", (512, 1303), white, (170, 172, 172), 10)
    draw.rectangle([10, 10, 501, 330], fill=red)
    fitted(image, black, "美容室", 256, 118, 134, white, 430)
    fitted(image, bold, "ご予約優先", 256, 254, 72, white, 400)
    tall(image, black, "こもれび", 256, 380, 176, red)
    draw.rectangle([10, 1170, 501, 1292], fill=red)
    fitted(image, bold, "駐車場 3 台", 256, 1230, 74, white, 400)
    image, _ = fresh("small_shop", (768, 512), white, (86, 90, 92), 12)
    fitted(image, brush, "手づくり雑貨", 384, 176, 118, ink, 640)
    fitted(image, bold, "木のこと工房", 384, 352, 96, (46, 104, 66), 580)
    image, _ = fresh("garden_letters", (1664, 320), (52, 54, 52), (30, 31, 30), 12)
    fitted(image, brush, "たま里やすらぎの園", 832, 160, 196, (226, 224, 212), 1540)
    image, draw = fresh("garden_board", (1024, 832), (196, 176, 138), (132, 112, 80), 18)
    fitted(image, black, "ご来園のみなさまへ", 512, 150, 92, (58, 44, 30), 860)
    draw.line([(110, 232), (914, 232)], fill=(110, 90, 62), width=6)
    for k, text in enumerate(("開門  午前八時", "閉門  午後五時", "園内は徐行してください", "花やごみはお持ち帰りください")):
        fitted(image, bold, text, 512, 320 + k * 118, 70, (58, 44, 30), 820)
    image, draw = fresh("brigade_shutter", (1024, 768), (222, 224, 220))
    for y in range(0, 768, 48):
        draw.line([(0, y), (1023, y)], fill=(184, 188, 186), width=5)
    fitted(image, black, "消防団 詰所", 512, 190, 142, red, 800)
    fitted(image, bold, "消防車が出入りします", 512, 344, 74, red, 760)
    draw.ellipse([428, 440, 596, 608], outline=red, width=20)
    fitted(image, black, "駐車禁止", 512, 524, 36, red, 128)
    image, draw = fresh("brigade_case", (512, 420), (64, 92, 76))
    for x, y, w, h, tone, words in ((34, 40, 190, 250, white, ("火の用心", red)), (256, 34, 220, 180, (240, 224, 150), ("団員募集", navy)), (270, 238, 190, 150, (220, 232, 240), ("防災訓練", ink))):
        draw.rectangle([x + 4, y + 5, x + w + 4, y + h + 5], fill=(40, 60, 50))
        draw.rectangle([x, y, x + w, y + h], fill=tone)
        fitted(image, black, words[0], x + w / 2, y + 44, 44, words[1], w - 26)
        for k in range(int((h - 90) // 22)):
            draw.line([(x + 18, y + 88 + k * 22), (x + w - 20 - 24 * (k % 2), y + 88 + k * 22)], fill=(124, 124, 122), width=4)
    image, _ = fresh("home_name", (512, 347), (52, 50, 48), (164, 150, 110), 10)
    fitted(image, brush, "こもれび荘", 256, 142, 118, (236, 230, 208), 440)
    fitted(image, bold, "A 棟", 256, 268, 54, (236, 230, 208), 200)
    return out
