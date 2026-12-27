import itertools

import numpy as np
from PIL import Image, ImageDraw

from . import fittings, hardware, shop
from .forecourt import hung, walled
from .metalpaint import cloud, ramp

UP = hardware.UP
QUAD = np.array([[0, 1, 2], [0, 2, 3]])
KINDS = ("canopy", "office", "pump", "island", "sign", "boundary", "washer", "rack", "price", "kit")
SUNK = 0.5
FASCIA = {"amber": 0.52, "farm": 0.86}
BAND = {"amber": "gas_band_amber", "farm": "gas_band_farm"}
LIGHTS = {"amber": (3, 2), "farm": (3, 4)}
POSTS = {"amber": ((3.1, -9.3), (6.9, -9.3)), "farm": ((4.2, -4.9), (7.2, -4.9), (4.2, -11.4), (7.2, -11.4))}
GARAGE, DOOR, GLASS = (1.6, 7.1), (10.2, 11.0), (13.8, 17.7)
GARAGE_HIGH, GLASS_HIGH = 3.1, 2.9
PRICE = {"amber": (0.64, 1.5, 0.3), "farm": (1.0, 2.35, 0.3)}
RED, GREEN, AMBER, WHITE, INK = (196, 40, 44), (40, 146, 116), (226, 84, 40), (226, 226, 220), (28, 28, 30)


def put(made, name, *parts):
    made.setdefault(name, []).extend(parts)


def merged(*groups):
    made = {}
    for group in groups:
        for name, parts in group.items():
            put(made, name, *parts)
    return made


def facing(a, b, low, high, out, u=None, v=(0, 1)):
    if (b - a) @ np.cross(UP, out) < 0:
        a, b = b, a
    u = (0, np.linalg.norm(b - a) / 2) if u is None else u
    return fittings.sheet([a + UP * low, b + UP * low, b + UP * high, a + UP * high], out, u, v)


def lid(ring, high, turn, tile=2.0):
    q = ring * [1, 0, 1] + UP * high
    return hardware.wound(q, q[:, [0, 2]] / tile, np.tile(UP * turn, (4, 1)), QUAD.copy())


def outer(ring):
    for a, b in itertools.pairwise([*ring, ring[0]]):
        way = hardware.unit((b - a) * [1, 0, 1])
        out = np.cross(UP, way)
        yield a, b, way, out if out @ (a - ring.mean(0)) > 0 else -out


def bar(a, b, wide, high):
    way = hardware.unit(b - a)
    side = hardware.unit(np.cross(UP, way))
    return hardware.block((a + b) / 2, (way, np.cross(way, side), side), (np.linalg.norm(b - a), high, wide))


def canopy(ring, base, high, style):
    f = shop.Front(ring, 0.0)
    flat = ring * [1, 0, 1]
    tall, inside = FASCIA[style], flat + hardware.unit(flat.mean(0) - flat) * 0.17
    made = {}
    for (a, b, _, out), (c, d) in zip(outer(flat), itertools.pairwise([*inside, inside[0]]), strict=True):
        put(made, BAND[style], facing(a, b, high - tall, high, out))
        put(made, "shop_trim", facing(c, d, high - tall, high, -out))
        put(made, "steel", hardware.wound(np.array([a, b, d, c]) + UP * high, np.full((4, 2), 0.4), np.tile(UP, (4, 1)), QUAD.copy()))
        put(made, "steel", hardware.wound(np.array([a, b, d, c]) + UP * (high - tall), np.full((4, 2), 0.4), np.tile(-UP, (4, 1)), QUAD.copy()))
    ceiling = high - tall + 0.07
    put(made, "gas_ceiling", lid(inside, ceiling, -1, 2.4))
    put(made, "sill_rust" if style == "amber" else "panel_white", lid(inside, high - 0.15, 1))
    across, along = LIGHTS[style]
    for x in (np.arange(across) + 0.5) / across * f.long:
        for d in (np.arange(along) + 0.5) / along * f.deep:
            at = f.at(x, ceiling, -d)
            put(made, "case_white", *hung(at - UP * 0.04, (f.way, f.out, UP), (0.62, 0.36, 0.1), 0.03))
            put(made, "gas_light", hardware.wound(at - UP * 0.093 + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([f.way * 0.25, f.out * 0.13]), np.full((4, 2), 0.5), np.tile(-UP, (4, 1)), QUAD.copy()))
    posts = [f.at(x, 0, d) for x, d in POSTS[style]]
    hits = []
    for foot in posts:
        foot = foot * [1, 0, 1] + UP * base
        wide = 0.22 if style == "amber" else 0.5
        rise = ceiling - base
        put(made, "gas_post", *hung(foot + UP * (rise - 0.3) / 2, (f.way, UP, f.out), (wide, rise + 0.3, wide), 0.02))
        if style == "farm":
            put(made, "sash_dark", *(hardware.block(foot + UP * y, (f.way, UP, f.out), (wide + 0.004, 0.012, wide + 0.004)) for y in np.arange(0.9, rise - 0.3, 0.9)))
        hits.append(hardware.block(foot + UP * 1.5, (f.way, UP, f.out), (wide, 4.0, wide)))
    if style == "amber":
        more, extra = masted(f, base, high)
        return merged(made, more), [*hits, *extra]
    for a, b, _, out in list(outer(flat))[:4]:
        if out @ f.out < -0.5:
            continue
        near = max((a, b), key=lambda p, out=out: (p - f.at(0, 0, 0)) @ f.out + ((p - f.at(0, 0, 0)) @ f.way if out @ f.out > 0.5 else 0))
        way = hardware.unit((a if near is b else b) - near)
        put(made, "sign_gas_farm", facing(near + way * 0.05 + out * 0.012, near + way * 3.1 + out * 0.012, high - tall + 0.02, high - 0.02, out, (0, 1)))
    return made, hits


def masted(f, base, high):
    foot = f.at(4.5, base, 0.42)
    top = high + 0.72
    made = {"beam_white": [hardware.lathe(foot, UP, [0.165, 0.165, 0.0], [-0.5, top - base, top - base + 0.02], 20)]}
    head = foot * [1, 0, 1] + UP * (high + 0.42)
    tail = f.at(4.5, high + 0.42, -9.6)
    put(made, "case_white", bar(head, tail, 0.16, 0.24), bar(head, f.at(1.8, high + 0.05, -9.2), 0.09, 0.12), bar(head, f.at(7.2, high + 0.05, -9.2), 0.09, 0.12))
    for d in (-0.6, -3.4, -6.4, -9.2):
        put(made, "steel", hardware.rod(f.at(4.5, high - 0.16, d), f.at(4.5, high + 0.34, d), 0.035, 8))
    for x in np.linspace(0.7, f.long - 0.7, 4):
        put(made, "steel", bar(f.at(x, high - 0.1, -0.3), f.at(x, high - 0.1, -f.deep + 0.3), 0.1, 0.1))
    put(made, "sign_gas_mast", hardware.lathe(foot, UP, [0.168, 0.168], [1.05, 4.2], 24, u=(0.0, 3.0), v=(1.0, 0.0)))
    return made, [hardware.block(foot + UP * 1.5, (f.way, UP, f.out), (0.33, 4.0, 0.33))]


def island(foot, face, long=2.1, wide=0.95, style="amber"):
    s = fittings.Spot(foot, face)
    name = {"amber": "wall_concrete", "farm": "gas_red"}[style]
    return {name: s.box((-long / 2, long / 2), (-0.3, 0.16), (-wide / 2, wide / 2), 0.03)}


def nozzle(t, x, ink, reach):
    made = {"sash_dark": [*t.box((x - 0.062, x + 0.062), (1.0, 1.3), (reach - 0.13, reach - 0.1), 0.008), *t.box((x - 0.05, x + 0.05), (1.0, 1.05), (reach - 0.12, reach + 0.03), 0.01)]}
    grip, butt = t.at(x, 1.19, reach + 0.035), t.at(x, 1.3, reach + 0.075)
    put(made, ink, shop.swept(shop.bent(np.array([t.at(x, 1.09, reach + 0.0), grip, butt]), 0.02), 0.026, 12), hardware.dish(butt, hardware.unit(butt - grip), 0.026, 0.01, 12, 2), *t.box((x - 0.03, x + 0.03), (1.07, 1.17), (reach - 0.03, reach + 0.05), 0.012))
    put(made, "steel", hardware.rod(t.at(x, 1.09, reach + 0.0), t.at(x, 0.93, reach - 0.045), 0.0105, 10), shop.swept(shop.bent(np.array([t.at(x, 1.1, reach + 0.05), t.at(x, 1.13, reach + 0.105), t.at(x, 1.24, reach + 0.115), t.at(x, 1.285, reach + 0.08)]), 0.015), 0.005, 6))
    return made


def hose(t, x, reach, out, low):
    points = np.array([t.at(x, 1.3, reach + 0.075), t.at(x, 1.37, reach + 0.12), t.at(x + 0.03 * out, 1.2, reach + 0.21), t.at(x + 0.06 * out, 0.75, reach + 0.2), t.at(x + 0.09 * out, low, reach + 0.13), t.at(x + 0.12 * out, 0.8, reach + 0.1), t.at(x + 0.09 * out, 1.6, reach + 0.05), t.at(x + 0.05 * out, 2.18, reach - 0.06)])
    return shop.swept(shop.bent(points, 0.035), 0.0125, 10)


INKS = ("flag", "gas_yellow", "pipe_green")


def pump(foot, face, wide, style):
    s = fittings.Spot(foot + UP * 0.16, face)
    half, deep = wide / 2, 0.25
    shell, dark = ("case_white", "sash_dark") if style == "amber" else ("gas_red", "sash_dark")
    post = shell if style == "amber" else dark
    made = {shell: s.box((-half + 0.03, half - 0.03), (0.07, 0.93), (-deep, deep), 0.025), dark: [s.plain((-half + 0.06, half - 0.06), (0.0, 0.07), (-deep + 0.04, deep - 0.04)), s.plain((-half + 0.05, half - 0.05), (0.93, 1.36), (-0.12, 0.12))]}
    put(made, post, *s.box((-half, half), (2.14, 2.3), (-0.2, 0.2), 0.035), *s.box((-half + 0.02, half - 0.02), (0.92, 0.97), (-deep - 0.02, deep + 0.02), 0.012))
    for x in (-half + 0.045, half - 0.045):
        put(made, post, *s.box((x - 0.045, x + 0.045), (0.0, 2.2), (-0.13, 0.13), 0.02))
    put(made, "steel", s.plain((-half + 0.09, half - 0.09), (1.76, 1.78), (-0.17, 0.17)), hardware.block(s.at(0, 0.02, 0), s.axes, (wide + 0.06, 0.04, 2 * deep + 0.06)))
    crop = 0.5 * min(1.0, wide / 1.2)
    for turn in (1, -1):
        t = fittings.Spot(s.foot, face * turn)
        lean = 0.045
        ends = [[t.at(x, y, d) for y, d in ((1.36, 0.0), (1.36, 0.225), (1.76, 0.225 - lean), (1.76, 0.0))] for x in (-half + 0.09, half - 0.09)]
        for corner, way in zip(ends, (-1, 1), strict=True):
            put(made, post, fittings.sheet(corner, t.side * way))
        put(made, post, fittings.sheet([ends[0][0], ends[1][0], ends[1][1], ends[0][1]], -UP))
        put(made, f"sign_gas_pump_{style}", t.front((-half + 0.09, half - 0.09), (1.36, 1.76), 0.225, v=(0.0, 0.36), back=0.225 - lean), t.front((-half + 0.05, half - 0.05), (0.1, 0.9), deep + 0.004, u=(0.5 - crop, 0.5 + crop), v=(0.38, 1.0)))
        put(made, "steel", *(hardware.block(t.at(0, y, deep + 0.005), t.axes, (wide - 0.1, 0.006, 0.006)) for y in (0.1, 0.9)), hardware.lathe(t.at(half - 0.12, 0.84, deep), t.face, [0.014, 0.014, 0.0], [0.0, 0.012, 0.013], 12))
        for x, ink in zip(np.linspace(-half + 0.21, half - 0.21, 3), INKS, strict=True):
            for name, parts in nozzle(t, x, ink, deep).items():
                put(made, name, *parts)
            put(made, "wire", hose(t, x, deep, 1 if x > 0 else -1, 0.34 + 0.05 * abs(x)))
            put(made, dark, hardware.lathe(t.at(x + 0.05 * (1 if x > 0 else -1), 2.18, deep - 0.06), UP, [0.022, 0.022, 0.0], [-0.03, 0.03, 0.031], 10))
    return made, [hardware.block(foot + UP * 1.0, s.axes, (wide, 2.4, 0.56))]


def bolted(s, x, high, wide=0.045):
    return {"steel": [shop.swept(shop.bent(np.array([s.at(x, -0.1, -0.3), s.at(x, high * 0.8, -0.3), s.at(x, high, -0.22), s.at(x, high, 0.22), s.at(x, high * 0.8, 0.3), s.at(x, -0.1, 0.3)]), 0.03), wide / 2, 12)]}


def tin(s, x, d, ink, high=0.34):
    return {ink: s.box((x - 0.12, x + 0.12), (0.0, high), (d - 0.085, d + 0.085), 0.02) + s.box((x - 0.08, x + 0.08), (high + 0.035, high + 0.055), (d - 0.012, d + 0.012), 0.004) + [s.plain((x + k - 0.01, x + k + 0.01), (high, high + 0.04), (d - 0.012, d + 0.012)) for k in (-0.07, 0.07)], "sash_dark": [hardware.lathe(s.at(x + 0.07, high, d + 0.045), UP, [0.022, 0.022, 0.0], [0.0, 0.03, 0.031], 12)]}


def kit(foot, face, style):
    s = fittings.Spot(foot, face)
    solid = lambda x, y, d: [hardware.block(s.at(sum(x) / 2, sum(y) / 2, sum(d) / 2), s.axes, (x[1] - x[0], y[1] - y[0], d[1] - d[0]))]
    if style == "hoop":
        return bolted(s, 0.0, 0.62, 0.07), solid((-0.06, 0.06), (0, 0.9), (-0.32, 0.32))
    if style == "tyres":
        made = {"gas_tyre": [tyre(s.at(x, 0.11 + 0.205 * k, 0.012 * (-1) ** k), UP, 0.31, 0.2) for x, count in ((-0.36, 4), (0.36, 3)) for k in range(count)]}
        lean = hardware.unit(s.face + UP * 0.16)
        put(made, "gas_tyre", tyre(s.at(0.36, 0.31, 0.46), lean, 0.31, 0.2))
        put(made, "steel", hardware.lathe(s.at(0.36, 0.31, 0.46), lean, [0.0, 0.05, 0.13, 0.17, 0.18], [0.03, 0.035, 0.0, 0.03, 0.05], 20))
        return made, solid((-0.7, 0.7), (0, 0.9), (-0.32, 0.6))
    if style == "caps":
        made = {}
        for k, ink in enumerate(("flag", "gas_yellow", "pipe_green")):
            at = s.at(-0.75 + 0.75 * k, 0.036)
            put(made, "steel", hardware.lathe(at, UP, [0.29, 0.29, 0.25, 0.25], [-0.02, 0.012, 0.012, 0.008], 28))
            put(made, ink, hardware.lathe(at, UP, [0.25, 0.05, 0.05, 0.0], [0.008, 0.01, 0.016, 0.016], 28))
        return made, []
    if style == "vents":
        made = {"steel": [s.plain((-0.62, 0.62), (y - 0.02, y + 0.02), (-0.05, -0.02)) for y in (1.0, 2.6)]}
        for k in range(3):
            at = s.at(-0.45 + 0.45 * k, 0.0, 0.02)
            put(made, "case_white", hardware.lathe(at, UP, [0.03, 0.03], [-0.2, 4.2], 14))
            put(made, "steel", hardware.lathe(at + UP * 4.2, UP, [0.03, 0.075, 0.075, 0.0], [0.0, 0.03, 0.09, 0.14], 14), hardware.lathe(at, UP, [0.036, 0.036], [2.0, 2.06], 14))
            put(made, INKS[k], hardware.lathe(at, UP, [0.0315, 0.0315], [1.3, 1.7], 14))
        return made, solid((-0.6, 0.6), (0, 3.0), (-0.1, 0.1))
    if style == "extinguisher":
        made = {"gas_red": s.box((-0.2, 0.2), (0.12, 0.86), (-0.14, 0.12), 0.015)}
        put(made, "steel", *(s.plain((x - 0.015, x + 0.015), (-0.1, 0.12), (-0.02, 0.01)) for x in (-0.16, 0.16)), s.plain((0.13, 0.145), (0.45, 0.56), (0.12, 0.14)))
        put(made, "sign_gas_fire", s.front((-0.17, 0.17), (0.16, 0.82), 0.124))
        return made, solid((-0.2, 0.2), (0, 0.9), (-0.14, 0.14))
    if style == "air":
        made = {"gas_red": [hardware.lathe(s.at(-0.42, 0.52, 0), s.side, [0.0, 0.13, 0.2, 0.21, 0.21, 0.2, 0.13, 0.0], [0.0, 0.015, 0.07, 0.12, 0.72, 0.77, 0.825, 0.84], 24)]}
        put(made, "sash_dark", *(hardware.lathe(s.at(x, 0.09, d), s.side, [0.0, 0.09, 0.09, 0.0], [-0.025, -0.024, 0.024, 0.025], 18) for x in (-0.3, 0.3) for d in (-0.2, 0.2)), *s.box((-0.2, 0.12), (0.76, 1.0), (-0.12, 0.12), 0.03))
        put(made, "steel", *(hardware.rod(s.at(x, 0.09, d), s.at(x, 0.4, d * 0.55), 0.014, 8) for x in (-0.3, 0.3) for d in (-0.2, 0.2)), hardware.lathe(s.at(0.26, 0.83, 0.05), s.face, [0.0, 0.05, 0.055, 0.0], [-0.02, -0.02, 0.012, 0.014], 18), hardware.rod(s.at(0.26, 0.72, 0.03), s.at(0.26, 0.8, 0.03), 0.01, 8), shop.swept(shop.bent(np.array([s.at(-0.42, 0.62, 0), s.at(-0.62, 0.86, 0), s.at(-0.62, 0.95, 0.12), s.at(-0.62, 0.95, -0.12), s.at(-0.42, 0.62, -0.02)]), 0.04), 0.014, 8))
        turns = np.linspace(0, 10 * np.pi, 160)
        put(made, "gas_yellow", shop.swept(np.array([s.at(0.62 + 0.2 * np.cos(a), 0.03 + 0.0035 * a, 0.18 + 0.2 * np.sin(a)) for a in turns]), 0.009, 6))
        return made, solid((-0.6, 0.8), (0, 1.0), (-0.25, 0.3))
    if style == "trolley":
        made = {"steel": [s.plain((-0.36, 0.36), (y, y + 0.02), (-0.2, 0.2)) for y in (0.18, 0.56, 0.92)] + [hardware.rod(s.at(x, 0.06, d), s.at(x, 1.0, d), 0.012, 8) for x in (-0.35, 0.35) for d in (-0.19, 0.19)]}
        put(made, "sash_dark", *(hardware.lathe(s.at(x, 0.045, d), s.side, [0.0, 0.045, 0.045, 0.0], [-0.015, -0.014, 0.014, 0.015], 14) for x in (-0.35, 0.35) for d in (-0.19, 0.19)), hardware.rod(s.at(0.18, 1.0, 0.05), s.at(0.3, 1.5, 0.02), 0.011, 8), s.plain((0.06, 0.34), (0.99, 1.015), (0.02, 0.07)))
        put(made, "pipe_sky", hardware.lathe(s.at(0.18, 0.94, 0.02), UP, [0.1, 0.13, 0.14, 0.12], [0.0, 0.2, 0.22, 0.05], 18), *s.box((-0.32, -0.08), (0.94, 1.0), (-0.14, 0.14), 0.02))
        put(made, "case_white", *s.box((-0.31, -0.09), (1.0, 1.05), (-0.13, 0.13), 0.02))
        put(made, "gas_yellow", *(part for x in (-0.24, -0.1, 0.04) for part in s.box((x - 0.05, x + 0.05), (0.58, 0.82), (-0.1, 0.02), 0.012)))
        for x, ink in ((-0.2, "gas_tank"), (0.12, "gas_tank")):
            for name, parts in tin(fittings.Spot(s.at(0, 0.2), face), x, 0.0, ink, 0.24).items():
                put(made, name, *parts)
        return made, solid((-0.36, 0.36), (0, 1.1), (-0.2, 0.2))
    if style == "tins":
        made = {}
        for x, d, ink in ((-0.3, 0, "gas_tank"), (0.0, 0.03, "gas_tank"), (0.3, -0.02, "gas_tank"), (0.62, 0.02, "pipe_sky")):
            for name, parts in tin(s, x, d, ink).items():
                put(made, name, *parts)
        return made, solid((-0.42, 0.74), (0, 0.4), (-0.12, 0.12))
    if style == "ladder":
        made = {"steel": []}
        for d, turn in ((0.0, 1), (0.42, -1)):
            feet = [s.at(x, 0.0, d + 0.0) for x in (-0.24, 0.24)]
            tops = [s.at(x, 1.7, 0.21 - 0.02 * turn) for x in (-0.18, 0.18)]
            put(made, "steel", *(hardware.block((a + b) / 2, (hardware.unit(b - a), hardware.unit(np.cross(s.side, b - a)), s.side), (np.linalg.norm(b - a), 0.05, 0.02)) for a, b in zip(feet, tops, strict=True)))
            for k in np.linspace(0.17, 0.95, 6):
                put(made, "steel", hardware.block((feet[0] + feet[1]) / 2 * (1 - k) + (tops[0] + tops[1]) / 2 * k, s.axes, (0.46 - 0.12 * k, 0.02, 0.05)))
        return made, solid((-0.24, 0.24), (0, 1.5), (0.0, 0.42))
    made = {}
    put(made, "sash_dark", s.plain((-0.17, 0.17), (0.0, 0.03), (-0.17, 0.17)))
    put(made, "orange", hardware.lathe(foot, UP, [0.13, 0.1], [0.03, 0.24], 18), hardware.lathe(foot, UP, [0.068, 0.025, 0.0], [0.46, 0.7, 0.71], 18))
    put(made, "case_white", hardware.lathe(foot, UP, [0.1, 0.068], [0.24, 0.46], 18))
    return made, solid((-0.1, 0.1), (0, 0.6), (-0.1, 0.1))


def skinned(f, x, y, d, high, name, made, tile=2.4):
    part = f.pane(x, y, d, tile=tile)
    run = (part[0] - f.foot) @ f.way
    put(made, name, (part[0], np.c_[-run / tile, (high - (part[0] - f.foot) @ UP) / (high + SUNK)], *part[2:]))


def around(f, high, name, made, tile=2.4):
    for a, b, way, out in f.walls:
        if out @ f.out > 0.7:
            continue
        put(made, name, facing(a, b, -SUNK, high, out, (0, np.linalg.norm(b - a) / tile)))
        put(made, "steel", hardware.block((a + b) / 2 + UP * (high + 0.02), (way, UP, out), (np.linalg.norm(b - a) + 0.1, 0.08, 0.14)))


def interior(f, x, high, made, room, deep):
    a, b = x
    put(made, room, f.pane(x, (0.0, high), -deep, uv=[[0, 1], [1, 1], [1, 0], [0, 0]]))
    put(made, "shop_trim", *(f.side(k, (0.0, high), (-deep, 0.0), turn, (3.0, 3.0)) for k, turn in ((a, 1), (b, -1))))
    put(made, "gas_ceiling", f.level(x, high, (-deep, 0.0), -1, (2.4, 2.4)))
    put(made, "gas_floor", f.level(x, 0.02, (-deep, 0.0), 1, (1.8, 1.8)))
    wide = b - a
    put(made, "case_white", f.box((a + wide * 0.56, b - 0.25), (0.02, 0.96), (-1.75, -1.2)))
    put(made, "sash_dark", f.box((a + wide * 0.56 - 0.04, b - 0.21), (0.96, 1.0), (-1.8, -1.12)), f.box((a + wide * 0.72, a + wide * 0.72 + 0.36), (1.0, 1.3), (-1.62, -1.36)))
    put(made, "sign_gas_goods", f.pane((a + wide * 0.58, b - 0.27), (0.12, 0.9), -1.195, uv=[[0, 0.48], [1, 0.48], [1, 0], [0, 0]]))
    put(made, "case_white", *(f.box((a + 0.12, a + wide * 0.36), (y, y + 0.03), (-1.0, -0.55)) for y in (0.12, 0.55, 0.98, 1.41)), *(f.box((k - 0.02, k + 0.02), (0.02, 1.62), (-1.0, -0.96)) for k in (a + 0.14, a + wide * 0.36 - 0.02)))
    put(made, "sign_gas_goods", f.pane((a + 0.14, a + wide * 0.36 - 0.02), (0.15, 1.72), -0.62, uv=[[0, 1], [0.8, 1], [0.8, 0.5], [0, 0.5]]))
    for k in (0.25, 0.75):
        put(made, "gas_light", hardware.block(f.at(a + wide * k, high - 0.03, -deep * 0.5), (f.way, UP, f.out), (0.9, 0.05, 0.22)))


def glazed(f, x, high, made, count, room, knee=0.32, door=None, deep=2.6):
    interior(f, x, high, made, room, deep)
    edges = np.linspace(*x, count + 1)
    put(made, "sash_dark" if room.endswith("farm") else "steel", *(f.box((k - 0.035, k + 0.035), (0, high), (-0.05, 0.05)) for k in edges), *(f.box(x, (y - 0.04, y + 0.03), (-0.045, 0.045)) for y in (0.05, 2.08, high)))
    door = count // 2 if door is None else door
    for k, (a, b) in enumerate(itertools.pairwise(edges)):
        if k != door:
            put(made, "case_white", f.box((a, b), (0.05, knee), (-0.03, 0.03)))
        else:
            put(made, "steel", hardware.rod(f.at(a + 0.12, 0.85, 0.07), f.at(a + 0.12, 1.25, 0.07), 0.013, 8))
    return edges


def small(f, high):
    made, f.walls = {}, list(outer(np.array([f.at(0, 0, 0), f.at(f.long, 0, 0), f.at(f.long, 0, -f.deep), f.at(0, 0, -f.deep)])))
    around(f, high, "gas_wall_plain", made)
    glass = (0.35, f.long - 0.35)
    for x in ((0, glass[0]), (glass[1], f.long)):
        skinned(f, x, (-SUNK, high), 0.0, high, "gas_wall_plain", made)
    skinned(f, glass, (2.72, high), 0.0, high, "gas_wall_plain", made)
    edges = glazed(f, glass, 2.72, made, 6, "gas_room_amber", door=3)
    band = np.array([f.at(-0.25, 0, 0.62), f.at(f.long + 0.25, 0, 0.62), f.at(f.long + 0.25, 0, -0.9), f.at(-0.25, 0, -0.9)])
    for a, b, _, out in outer(band):
        put(made, "gas_band_amber", facing(a, b, 2.78, 3.42, out))
    for y, turn in ((2.78, -1), (3.42, 1)):
        put(made, "shop_trim", f.level((-0.25, f.long + 0.25), y, (-0.9, 0.62), turn, (3.0, 3.0)))
    put(made, "sign_gas_room", f.pane((f.long * 0.2, f.long * 0.8), (2.8, 3.4), 0.632))
    put(made, "roof_flat", f.level((0, f.long), high, (-f.deep, 0), 1, (3.0, 3.0)))
    for (a, b), name in zip(((edges[0], edges[1]), (edges[4], edges[5]), (edges[5], edges[6])), ("gas_poster_a", "gas_poster_b", "gas_poster_c"), strict=True):
        put(made, f"sign_{name}", f.pane((a + 0.14, b - 0.14), (0.72, 1.62), 0.052))
    put(made, "wall_concrete", f.box((0.0, f.long), (-0.3, 0.05), (0.0, 0.5)))
    return made, [hardware.slab(np.array([*[f.at(x, -1, d) for x, d in ((0, 0), (f.long, 0), (f.long, -f.deep), (0, -f.deep), (0, 0))]]), np.array([f.at(x, high, d) for x, d in ((0, 0), (f.long, 0), (f.long, -f.deep), (0, -f.deep), (0, 0))]))]


def large(f, high):
    made, wall = {}, "gas_wall_farm"
    f.walls = list(outer(f.ring))
    around(f, high, wall, made)
    for x, y in (((0, GARAGE[0]), (-SUNK, high)), (GARAGE, (GARAGE_HIGH, high)), ((GARAGE[1], DOOR[0]), (-SUNK, high)), (DOOR, (2.1, high)), ((DOOR[1], GLASS[0]), (-SUNK, high)), (GLASS, (GLASS_HIGH, high)), ((GLASS[1], f.long), (-SUNK, high))):
        skinned(f, x, y, 0.0, high, wall, made)
    for x, top, deep in ((GARAGE, GARAGE_HIGH, 3.4), (DOOR, 2.1, 0.5)):
        put(made, "gas_garage" if deep > 1 else "recess", f.pane(x, (0.0, top), -deep, uv=[[0, 1], [1, 1], [1, 0], [0, 0]]))
        put(made, "wall_concrete", *(f.side(k, (-0.2, top), (-deep, 0.0), turn, (3.0, 3.0)) for k, turn in ((x[0], 1), (x[1], -1))), f.level(x, 0.03, (-deep, 0.0), 1, (3.0, 3.0)))
        put(made, "recess", f.level(x, top, (-deep, 0.0), -1, (3.0, 3.0)))
        put(made, "steel", *(f.box((k - 0.05, k + 0.05), (0, top), (-0.08, 0.03)) for k in x), f.box(x, (top - 0.05, top + 0.05), (-0.08, 0.03)))
    put(made, "steel", f.box(GARAGE, (GARAGE_HIGH - 0.32, GARAGE_HIGH), (-0.5, -0.15)))
    glazed(f, GLASS, GLASS_HIGH, made, 5, "gas_room_farm", door=2)
    put(made, "sign_gas_letters", f.pane((GLASS[0] - 1.2, GLASS[1] - 0.6), (3.12, 3.5), 0.012))
    put(made, "sign_gas_pit", f.pane((3.4, 5.3), (3.2, 3.62), 0.012))
    n = len(f.ring)
    roof = f.ring * [1, 0, 1] + UP * (f.foot[1] + high)
    put(made, "roof_flat", hardware.wound(roof, roof[:, [0, 2]] / 3.0, np.tile(UP, (n, 1)), np.array([[0, k, k + 1] for k in range(1, n - 1)])))
    loop = np.vstack([f.ring, f.ring[:1]])
    return made, [hardware.slab(loop - UP, loop + UP * high)]


def shed(f, high):
    made, loop = {}, np.vstack([f.ring, f.ring[:1]])
    for a, b, _, out in outer(f.ring):
        put(made, "gas_wall_farm", facing(a, b, -SUNK, high, out, (0, np.linalg.norm(b - a) / 2.4)))
    put(made, "roof_flat", lid(f.ring, f.foot[1] + high, 1, 3.0))
    put(made, "sheet", f.level((-0.2, f.long + 0.2), high + 0.03, (-0.4, 0.45), 1, (3.0, 3.0)), f.level((-0.2, f.long + 0.2), high + 0.02, (-0.4, 0.45), -1, (3.0, 3.0)))
    return made, [hardware.slab(loop - UP, loop + UP * high)]


def sign(foot, high, face, style):
    s = fittings.Spot(foot, face)
    if style == "amber":
        wide, tall = 2.3, 2.2
        made = {"steel": [hardware.lathe(foot, UP, [0.13, 0.13, 0.09, 0.09, 0.0], [-0.6, 3.6, 3.7, high, high + 0.01], 16)], "case_white": s.box((-wide / 2, wide / 2), (high - tall, high), (-0.19, 0.19), 0.04)}
        for turn in (1, -1):
            t = fittings.Spot(foot, face * turn)
            put(made, "sign_gas_brand", t.front((-wide / 2 + 0.06, wide / 2 - 0.06), (high - tall + 0.06, high - 0.06), 0.196))
        return made, [hardware.block(foot + UP * 1.5, s.axes, (0.26, 4.0, 0.26))]
    made, hits = {}, []
    for x in (-1.25, 1.25):
        put(made, "gas_post", *s.box((x - 0.15, x + 0.15), (-0.5, high), (-0.15, 0.15), 0.02))
        hits.append(hardware.block(s.at(x, 1.5), s.axes, (0.3, 4.0, 0.3)))
    put(made, "case_white", *s.box((-1.1, 1.1), (3.3, 4.3), (-0.08, 0.08), 0.02))
    for turn in (1, -1):
        put(made, "sign_gas_blue", fittings.Spot(foot, face * turn).front((-1.07, 1.07), (3.33, 4.27), 0.086))
    return made, hits


def boundary(foot, high, style):
    made, run, level = {}, 0.0, foot[:, 1].max()
    for a, b in itertools.pairwise(foot * [1, 0, 1] + UP * level):
        put(made, f"gas_wall_{style}", *walled(a, b, -SUNK, high, 0.16, high + SUNK, run))
        run += np.linalg.norm(b - a)
        way = hardware.unit(b - a)
        put(made, "wall_concrete", hardware.block((a + b) / 2 + UP * (high + 0.02), (way, UP, np.cross(way, UP)), (np.linalg.norm(b - a) + 0.05, 0.05, 0.21)))
    line = foot * [1, 0, 1] + UP * level
    return made, [hardware.slab(line - UP, line + UP * high)]


def washer(foot, face):
    s = fittings.Spot(foot, face)
    made = {"steel": [], "sash_dark": []}
    for k in (-1, 1):
        x = sorted((k * 1.25, k * 1.95))
        put(made, "gas_red", *s.box(x, (0.0, 2.45), (-2.2, 0.0), 0.04))
        put(made, "sign_gas_washer", s.front((x[0] + 0.05, x[1] - 0.05), (0.15, 2.3), 0.004))
        put(made, "gas_brush", hardware.lathe(s.at(k * 0.98, 0.25, -1.1), UP, [0.0, 0.3, 0.33, 0.3, 0.33, 0.3, 0.0], [0.0, 0.02, 0.4, 0.8, 1.2, 1.75, 1.77], 18))
        put(made, "steel", hardware.rod(s.at(k * 1.35, 0.03, -4.2), s.at(k * 1.35, 0.03, 4.4), 0.03, 6))
    put(made, "case_white", *s.box((-1.95, 1.95), (2.4, 2.8), (-2.2, 0.02), 0.05))
    put(made, "sign_gas_washtop", s.front((-1.2, 1.2), (2.45, 2.75), 0.026))
    put(made, "gas_brush", hardware.lathe(s.at(-1.2, 1.95, -1.5), s.side, [0.0, 0.24, 0.27, 0.24, 0.27, 0.24, 0.0], [0.0, 0.02, 0.6, 1.2, 1.8, 2.38, 2.4], 18))
    put(made, "panel_white", s.front((-1.25, 1.25), (0.0, 2.4), -2.18, u=(0, 1.2)))
    return made, [hardware.block(s.at(k * 1.6, 1.2, -1.1), s.axes, (0.7, 3.0, 2.2)) for k in (-1, 1)] + [hardware.block(s.at(0, 1.2, -2.2), s.axes, (3.9, 3.0, 0.1))]


def tyre(at, axis, radius=0.31, wide=0.2):
    r = np.array([0.56, 0.6, 0.93, 1.0, 1.0, 0.93, 0.6, 0.56]) * radius
    z = np.array([-0.36, -0.5, -0.5, -0.32, 0.32, 0.5, 0.5, 0.36]) * wide
    return hardware.lathe(at, axis, r, z, 24)


def rack(foot, face, wide=2.5, high=2.35, deep=0.7):
    s = fittings.Spot(foot, face)
    half = wide / 2
    made = {"case_white": [s.plain((-half, half), (y - 0.05, y), (-deep, 0.0)) for y in (0.14, 0.9, 1.55, high)], "gas_tank": [], "gas_tyre": [], "flag": []}
    put(made, "case_white", *(s.plain((x - 0.04, x + 0.04), (0.0, high), (d - 0.04, d + 0.04)) for x in (-half, half) for d in (-deep, 0.0)), s.plain((-half, half), (0.14, high), (-deep - 0.02, -deep)))
    put(made, "sign_gas_tyre", s.front((-half, half), (high - 0.3, high), 0.012))
    for x in np.arange(-half + 0.3, half - 0.2, 0.33):
        put(made, "gas_tank", *s.box((x - 0.14, x + 0.14), (0.9, 1.24), (-0.34, -0.08), 0.03), *s.box((x - 0.05, x + 0.05), (1.24, 1.32), (-0.26, -0.16), 0.02))
    for k, x in enumerate((-half + 0.42, -half + 1.06, -half + 1.7)):
        put(made, "gas_tyre", *(tyre(s.at(x, 0.25 + 0.21 * n, -0.36), UP) for n in range(2 + (k == 1))))
    put(made, "gas_tank", *(part for x in (half - 0.62, half - 0.27) for part in s.box((x - 0.14, x + 0.14), (0.14, 0.5), (-0.4, -0.1), 0.03)))
    return made, [hardware.block(s.at(0, high / 2, -deep / 2), s.axes, (wide, high, deep))]


def price(foot, face, style):
    wide, tall, deep = PRICE[style]
    s = fittings.Spot(foot, face)
    made = {"orange" if style == "amber" else "sash_dark": s.box((-wide / 2, wide / 2), (0.1, tall), (-deep / 2, deep / 2), 0.03)}
    put(made, "sash_dark", s.plain((-wide / 2 - 0.05, wide / 2 + 0.05), (0.0, 0.1), (-deep / 2 - 0.12, deep / 2 + 0.12)))
    for turn in (1, -1):
        put(made, f"sign_gas_price_{style}", fittings.Spot(foot, face * turn).front((-wide / 2 + 0.02, wide / 2 - 0.02), (0.13, tall - 0.03), deep / 2 + 0.005))
    return made, [hardware.block(foot + UP * tall / 2, s.axes, (wide, tall, deep))]


def built(thing, foot, face):
    kind, style = thing.kind, thing.style
    if kind in ("canopy", "office"):
        ring = np.c_[thing.points[:, 0], np.zeros(len(thing.points)), -thing.points[:, 1]]
        if kind == "canopy":
            return canopy(ring, thing.base, thing.high, style)
        ring[:, 1] = thing.base
        f = shop.Front(ring[[0, 1, 2, -1]], thing.base)
        f.ring = ring
        return {"amber": small, "farm": large, "shed": shed}[style](f, thing.high - thing.base)
    if kind == "pump":
        return pump(foot[0], face, thing.base or 1.0, style)
    if kind == "island":
        return island(foot[0], face, thing.base or 2.1, thing.high or 0.95, style), []
    if kind == "sign":
        return sign(foot[0], thing.high, face, style)
    if kind == "boundary":
        return boundary(foot, thing.high, style)
    if kind == "kit":
        return kit(foot[0], face, style)
    return {"washer": lambda: washer(foot[0], face), "rack": lambda: rack(foot[0], face), "price": lambda: price(foot[0], face, style)}[kind]()


def lamps(thing):
    f = shop.Front(np.c_[thing.points[:, 0], np.zeros(4), -thing.points[:, 1]], 0.0)
    return [(f.at(f.long / 2, thing.high - FASCIA[thing.style] - 0.1, -f.deep * k), -UP, 165, 15, 0.06) for k in (0.27, 0.73)]


def pictures(picture, grain):
    out, rng = {}, np.random.default_rng(907)
    y, x = np.mgrid[0:256, 0:256] / 256
    rough = grain[:256, :256]
    amber = np.array(AMBER) * np.where(y < 0.36, 1.06, np.where(y < 0.4, 0.72, 0.92))[..., None] * np.where(x < 0.012, 0.8, 1.0)[..., None]
    out["gas_band_amber"] = picture(amber * (0.94 + 0.06 * rough))
    farm = np.where((y < 0.44)[..., None], RED, np.where(((y > 0.56) & (y < 0.78))[..., None], GREEN, WHITE)) * np.where(x < 0.012, 0.8, 1.0)[..., None]
    out["gas_band_farm"] = picture(farm * (0.93 + 0.07 * rough))
    y, x = np.mgrid[0:512, 0:512] / 512
    rough = grain[:512, :512]
    lath = np.where(x * 16 % 1 < 0.08, 0.6, np.where(x * 16 % 1 < 0.16, 1.05, 1.0))[..., None]
    out["gas_ceiling"] = picture(np.array([202, 200, 190]) * lath * (0.88 + 0.12 * rough))
    streak = 0.3 * ramp(cloud(rng, (512, 512), (60, 5)), 0.7, 2.4)
    for name, base in (("plain", (176, 176, 170)), ("amber", (152, 154, 150)), ("farm", (216, 214, 206))):
        wall = np.broadcast_to(np.array(base, float), (512, 512, 3)).copy()
        if name == "farm":
            wall[(y < 0.085)] = RED
            wall[(y > 0.125) & (y < 0.17)] = GREEN
        if name == "amber":
            wall[y > 0.72] = (96, 94, 88)
        worn = streak * (0.55 if name == "farm" else 1.0)
        seams = np.where(x * 4 % 1 < 0.008, 0.82, 1.0)[..., None]
        out[f"gas_wall_{name}"] = picture((wall * (1 - worn) + np.array([92, 90, 80]) * worn) * seams * (0.9 + 0.1 * rough))
    small = 0.88 + 0.12 * rough[:256, :256]
    for name, ink in (("gas_red", (178, 32, 40)), ("gas_post", (150, 152, 152)), ("gas_tank", (204, 34, 30)), ("gas_tyre", (30, 30, 32)), ("gas_yellow", (222, 176, 44))):
        out[name] = picture(np.array(ink) * small)
    hair = np.random.default_rng(5).uniform(0.6, 1.2, (256, 256, 1))
    out["gas_brush"] = picture(np.array([62, 78, 116]) * hair)
    out["gas_light"] = Image.new("RGB", (16, 16), (240, 240, 232))
    out["gas_room_amber"], out["gas_room_farm"] = room(rng, (196, 190, 176)), room(rng, (164, 160, 150))
    out["gas_garage"] = workshop(rng)
    y, x = np.mgrid[0:512, 0:512] / 512
    square = ((x * 4).astype(int) + (y * 4).astype(int)) % 2
    line = np.where((x * 4 % 1 < 0.012) | (y * 4 % 1 < 0.012), 0.7, 1.0)[..., None]
    out["gas_floor"] = picture(np.where(square[..., None], 1.0, 0.94) * np.array([150, 146, 136]) * line * (0.88 + 0.12 * rough))
    return out


def slab(concrete, rng):
    size = len(concrete)
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    shape = (size, size)

    def mist(sigma):
        return cloud(rng, shape, sigma)

    base = np.array([136, 131, 121]) * concrete * (1 + 0.05 * mist(90))[..., None]
    panel = rng.normal(1.0, 0.035, (2, 2))[(y * 2).astype(int), (x * 2).astype(int)]
    dark = 0.5 * ramp(mist(60) + 0.5 * mist(14), 0.4, 2.6)[..., 0]
    track = sum(np.exp(-(((x - at + 0.004 * np.sin(y * 2 * np.pi + at * 9)) / 0.014) ** 2)) for at in (0.17, 0.36, 0.64, 0.83)) * ramp(mist((150, 22)), -0.6, 1.8)[..., 0]
    base = base * panel[..., None] * (1 - 0.32 * np.clip(track, 0, 1))[..., None]
    base = base * (1 - dark[..., None]) + np.array([92, 87, 78]) * dark[..., None]
    drops = np.zeros(shape)
    for _ in range(90):
        cx, cy, r = *rng.uniform(0, 1, 2), float(rng.gamma(1.4, 0.0022)) + 0.0012
        dx, dy = np.abs(x - cx), np.abs(y - cy)
        dx, dy = np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy)
        drops = np.maximum(drops, rng.uniform(0.15, 0.55) * np.clip(1.6 - np.hypot(dx, dy * rng.uniform(0.6, 1.4)) / r, 0, 1))
    base = base * (1 - drops[..., None]) + np.array([48, 45, 41]) * drops[..., None]
    gap = np.minimum(np.abs((x * 2 + 0.5) % 1 - 0.5), np.abs((y * 2 + 0.5) % 1 - 0.5)) / 2 * size
    edge = np.clip(1.0 - gap / 9, 0, 1)[..., None] * 0.22 + np.clip(2.6 - gap, 0, 1)[..., None] * 0.6
    return base * (1 - np.clip(edge, 0, 0.85))


def room(rng, wall):
    image = Image.new("RGB", (2048, 1024), wall)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 2048, 26], fill=(226, 226, 220))
    draw.rectangle([0, 960, 2048, 1024], fill=(92, 88, 82))
    draw.rectangle([890, 210, 1180, 966], fill=(116, 104, 88))
    draw.rectangle([908, 228, 1162, 960], fill=(150, 140, 124))
    draw.rectangle([950, 280, 1120, 520], fill=(92, 104, 108))
    draw.ellipse([1130, 610, 1152, 632], fill=(196, 192, 180))
    draw.rectangle([1300, 200, 1760, 500], fill=(150, 152, 152))
    draw.rectangle([1312, 212, 1748, 488], fill=(236, 238, 236))
    for k in range(6):
        draw.line([(1340, 250 + k * 38), (1340 + int(rng.integers(150, 380)), 250 + k * 38)], fill=((40, 60, 130), (30, 30, 34), (180, 40, 40))[k % 3], width=5)
    draw.ellipse([1830, 170, 1960, 300], fill=(60, 60, 62))
    draw.ellipse([1842, 182, 1948, 288], fill=(240, 240, 236))
    draw.line([(1895, 235), (1895, 198)], fill=(30, 30, 30), width=6)
    draw.line([(1895, 235), (1926, 250)], fill=(30, 30, 30), width=6)
    for x, y, tone in ((60, 190, (222, 90, 44)), (300, 190, (60, 120, 186)), (560, 210, (240, 206, 80)), (1840, 360, (206, 60, 56))):
        draw.rectangle([x, y, x + 180, y + 250], fill=(238, 238, 232))
        draw.rectangle([x + 10, y + 10, x + 170, y + 120], fill=tone)
        for k in range(4):
            draw.rectangle([x + 20, y + 144 + k * 24, x + int(rng.integers(100, 160)), y + 154 + k * 24], fill=(110, 110, 112))
    for left in (60, 420):
        draw.rectangle([left, 560, left + 330, 960], fill=(168, 168, 164))
        for row in range(3):
            draw.rectangle([left + 8, 572 + row * 128, left + 322, 690 + row * 128], outline=(120, 120, 118), width=4)
            draw.rectangle([left + 130, 600 + row * 128, left + 200, 612 + row * 128], fill=(90, 90, 90))
    a = np.asarray(image, float)
    shade = 0.82 + 0.18 * np.linspace(1, 0, 1024)[:, None, None]
    return Image.fromarray(np.clip(a * 0.8 * shade, 0, 255).astype(np.uint8))


def workshop(rng):
    image = Image.new("RGB", (1024, 512), (74, 72, 66))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 1024, 80], fill=(46, 46, 44))
    for x in (180, 520, 860):
        draw.rectangle([x - 70, 60, x + 70, 70], fill=(214, 216, 206))
    draw.rectangle([0, 440, 1024, 512], fill=(60, 57, 52))
    draw.rectangle([600, 130, 880, 260], fill=(104, 118, 122))
    for left in (30, 330):
        for row in range(3):
            draw.rectangle([left, 180 + row * 84, left + 240, 188 + row * 84], fill=(120, 118, 110))
            at = left + 6
            while at < left + 220:
                wide, tall = int(rng.integers(16, 50)), int(rng.integers(24, 68))
                tone = np.array([(150, 40, 34), (180, 140, 60), (50, 70, 96), (120, 120, 118), (36, 36, 38)])[rng.integers(5)]
                draw.rectangle([at, 180 + row * 84 - tall, at + wide, 180 + row * 84], fill=tuple(int(v) for v in tone))
                at += wide + 5
    draw.rectangle([640, 310, 760, 446], fill=(166, 36, 34))
    for k in range(5):
        draw.line([(646, 330 + k * 22), (754, 330 + k * 22)], fill=(80, 22, 22), width=3)
    for x in (810, 880, 950):
        draw.ellipse([x - 44, 360, x + 44, 448], fill=(28, 28, 30))
        draw.ellipse([x - 20, 384, x + 20, 424], fill=(110, 112, 112))
    return image


RINGS = ((1.45, (214, 52, 34)), (1.24, (236, 112, 40)), (1.12, (222, 66, 36)), (0.98, (240, 132, 48)), (0.88, (190, 24, 34)), (0.62, (204, 30, 34)))


def swirl(size, centre=(0.5, 0.5), reach=0.5, lean=0.0):
    wide, tall = size
    image = Image.new("RGB", (wide * 2, tall * 2), (228, 84, 38))
    draw = ImageDraw.Draw(image)
    turn = np.linspace(0, 2 * np.pi, 361)
    for grow, ink in RINGS:
        x, y = np.cos(turn) * reach * grow * 1.12, np.sin(turn) * reach * grow * 0.86
        x, y = x * np.cos(lean) - y * np.sin(lean), x * np.sin(lean) + y * np.cos(lean)
        draw.polygon([(centre[0] * wide * 2 + a * tall * 2, centre[1] * tall * 2 + b * tall * 2) for a, b in zip(x, y, strict=True)], fill=ink)
    return image.resize(size, Image.LANCZOS)


def digits(draw, text, x, y, high, ink=(236, 40, 34), off=(44, 16, 16)):
    lit = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
    wide, thick = high * 0.52, max(high // 9, 3)
    for k, letter in enumerate(text):
        a = x + k * wide * 1.4
        ends = {"a": (a, y, a + wide, y), "g": (a, y + high / 2, a + wide, y + high / 2), "d": (a, y + high, a + wide, y + high), "f": (a, y, a, y + high / 2), "b": (a + wide, y, a + wide, y + high / 2), "e": (a, y + high / 2, a, y + high), "c": (a + wide, y + high / 2, a + wide, y + high)}
        for name, line in ends.items():
            draw.line(line, fill=ink if name in lit[letter] else off, width=int(thick))


def goods(rng):
    image = Image.new("RGB", (2048, 2048), (70, 70, 72))
    draw = ImageDraw.Draw(image)
    tones = ((190, 40, 36), (222, 168, 48), (48, 92, 156), (226, 226, 220), (40, 124, 84), (52, 52, 58), (226, 104, 40))
    draw.rectangle([0, 0, 2048, 980], fill=(196, 194, 186))
    for k in range(5):
        left = 30 + k * 404
        draw.rectangle([left, 60, left + 372, 920], fill=(238, 238, 232))
        draw.rectangle([left + 16, 80, left + 356, 420], fill=tones[k])
        draw.rectangle([left + 60, 160, left + 312, 230], fill=(244, 244, 240))
        for row in range(5):
            draw.rectangle([left + 30, 480 + row * 80, left + int(rng.integers(200, 340)), 508 + row * 80], fill=(96, 98, 102))
    for row in range(4):
        foot, at = 1290 + row * 250, 20
        draw.rectangle([0, foot, 2048, foot + 14], fill=(206, 206, 200))
        while at < 1960:
            tone, many = tones[int(rng.integers(len(tones)))], int(rng.integers(3, 7))
            wide, tall = int(rng.integers(46, 84)), int(rng.integers(130, 205))
            for _ in range(many):
                if at + wide > 2030:
                    break
                draw.rounded_rectangle([at, foot - tall, at + wide - 4, foot], 9, fill=tone)
                draw.rectangle([at + wide // 3, foot - tall - 16, at + wide * 2 // 3, foot - tall], fill=(36, 36, 38))
                draw.rectangle([at + 5, foot - tall + 40, at + wide - 9, foot - 34], fill=(238, 236, 228))
                draw.rectangle([at + 9, foot - tall + 54, at + wide - 13, foot - tall + 76], fill=tuple(int(v * 0.7) for v in tone))
                at += wide
            at += int(rng.integers(8, 30))
    return image


def signs(fitted, bold, black, narrow):
    out = {}
    brand = swirl((1024, 1024), reach=0.46, lean=-0.2)
    fitted(brand, black, "ENEON", 512, 512, 250, WHITE, 800, slant=0.1)
    out["gas_brand"] = brand
    wall = swirl((2048, 1024), (0.86, 0.62), 0.5, -0.2)
    fitted(wall, black, "ENEON", 560, 380, 300, WHITE, 900, slant=0.1)
    fitted(wall, bold, "ひのき野給油所", 560, 640, 120, WHITE, 900)
    out["gas_swirl"] = wall
    end = Image.new("RGB", (512, 1024), (196, 30, 36))
    fitted(end, black, "ENEON", 256, 300, 130, WHITE, 420, slant=0.1)
    fitted(end, bold, "ひのき野", 256, 440, 84, WHITE)
    fitted(end, bold, "給油所", 256, 540, 84, WHITE)
    out["gas_end"] = end
    band = Image.new("RGB", (1024, 128), (196, 44, 34))
    pen = ImageDraw.Draw(band)
    for x, ink in ((0, (232, 100, 44)), (880, (232, 100, 44)), (90, (214, 66, 38)), (850, (214, 66, 38))):
        pen.polygon([(x, 0), (x + 90, 0), (x + 54, 128), (x - 36, 128)], fill=ink)
    fitted(band, narrow, "Service Room", 512, 64, 92, WHITE)
    out["gas_room"] = band
    for name, ground, panel, brandname in (("amber", (222, 224, 222), (222, 78, 40), "ENEON"), ("farm", (34, 34, 36), (190, 36, 44), "NA-SS")):
        face = Image.new("RGB", (1024, 1024), ground)
        pen = ImageDraw.Draw(face)
        pen.rounded_rectangle([14, 12, 1010, 356], 26, fill=(28, 31, 36))
        for k, (word, value) in enumerate((("レギュラー", "175"), ("ハイオク", "186"), ("軽油", "154"))):
            left = 44 + k * 230
            pen.rounded_rectangle([left, 40, left + 206, 180], 8, fill=(156, 172, 152))
            digits(pen, value, left + 30, 66, 74, (22, 28, 24), (146, 163, 144))
            pen.rounded_rectangle([left, 200, left + 206, 272], 8, fill=((196, 34, 36), (222, 172, 44), (40, 128, 84))[k])
            fitted(face, bold, word, left + 103, 236, 46, WHITE, 188)
        pen.rounded_rectangle([744, 40, 980, 200], 8, fill=(58, 96, 128))
        for k in range(4):
            pen.rectangle([760, 58 + k * 34, 760 + (190, 130, 170, 90)[k], 68 + k * 34], fill=(196, 214, 224))
        for k in range(12):
            pen.rounded_rectangle([756 + k % 4 * 56, 220 + k // 4 * 42, 800 + k % 4 * 56, 252 + k // 4 * 42], 5, fill=(196, 198, 196))
        fitted(face, narrow, "PRICE / LITER", 380, 312, 42, (204, 204, 200))
        pen.rectangle([0, 389, 1024, 1024], fill=ground)
        if name == "amber":
            pen.polygon([(0, 700), *[(x, 700 - 100 * np.sin(np.pi * x / 1024 * 0.9) ** 2) for x in range(0, 1025, 16)], (1024, 1024), (0, 1024)], fill=panel)
            pen.line([(x, 688 - 100 * np.sin(np.pi * x / 1024 * 0.9) ** 2) for x in range(0, 1025, 16)], fill=(240, 150, 70), width=12)
            fitted(face, black, brandname, 512, 830, 170, WHITE, 560, slant=0.1)
        else:
            pen.rectangle([0, 600, 1024, 900], fill=panel)
            pen.rectangle([0, 900, 1024, 930], fill=WHITE)
            pen.rectangle([0, 930, 1024, 968], fill=GREEN)
            fitted(face, black, brandname, 512, 750, 190, WHITE, 600)
        warn = (180, 30, 34) if name == "amber" else (230, 226, 216)
        fitted(face, bold, "火気厳禁", 512, 446, 76, warn, 420)
        fitted(face, bold, "静電気除去シートに触れてから給油", 512, 524, 36, (120, 122, 124), 640)
        out[f"gas_pump_{name}"] = face
    post = Image.new("RGB", (128, 1024), (206, 200, 186))
    pen = ImageDraw.Draw(post)
    pen.rectangle([10, 10, 118, 560], fill=(214, 148, 160))
    for k, letter in enumerate("洗車オイルタイヤ"):
        fitted(post, bold, letter, 64, 50 + k * 66, 58, WHITE)
    for k, letter in enumerate("ポイント貯まる"):
        fitted(post, bold, letter, 64, 610 + k * 58, 50, (44, 88, 160))
    out["gas_mast"] = post
    for name, words, value, head in (("amber", "現金価格", "175", (222, 78, 40)), ("farm", "現金フリー価格", "155", (196, 40, 44))):
        board = Image.new("RGB", (512, 1024), (26, 24, 26))
        pen = ImageDraw.Draw(board)
        pen.rectangle([0, 0, 512, 170], fill=head)
        fitted(board, bold, words, 256, 84, 96, WHITE, 460)
        for k, (kind, cost) in enumerate((("レギュラー", value), ("ハイオク", str(int(value) + 11)), ("軽油", str(int(value) - 21)))):
            fitted(board, bold, kind, 130, 250 + k * 230, 48, (230, 226, 216), 210)
            digits(pen, cost, 200, 300 + k * 230, 120)
        if name == "amber":
            pen.rectangle([0, 900, 512, 1024], fill=head)
            fitted(board, black, "ENEON", 256, 960, 84, WHITE)
        out[f"gas_price_{name}"] = board
    farm = Image.new("RGB", (1024, 256), (232, 232, 226))
    fitted(farm, bold, "NA-SS", 512, 128, 224, (206, 44, 48), 860)
    out["gas_farm"] = farm
    letters = Image.new("RGB", (1024, 128), (214, 212, 204))
    fitted(letters, narrow, "SERVICE STATION", 512, 64, 92, (150, 146, 138), 940)
    out["gas_letters"] = letters
    pit = Image.new("RGB", (512, 128), (214, 212, 204))
    fitted(pit, narrow, "PIT IN", 256, 64, 96, (40, 42, 44))
    out["gas_pit"] = pit
    blue = Image.new("RGB", (1024, 512), (26, 70, 170))
    fitted(blue, bold, "NAひのき", 330, 130, 130, WHITE, 520)
    fitted(blue, bold, "ひのきSS", 560, 330, 190, WHITE, 860)
    out["gas_blue"] = blue
    out["gas_mark"] = Image.new("RGB", (512, 512), (216, 214, 206))
    pen = ImageDraw.Draw(out["gas_mark"])
    pen.polygon([(60, 330), (190, 110), (250, 330)], fill=(190, 40, 54))
    pen.polygon([(262, 330), (330, 60), (452, 330), (380, 330), (330, 200), (306, 330)], fill=(190, 40, 54))
    fitted(out["gas_mark"], bold, "NAひのきSS", 256, 420, 74, (60, 60, 60), 440)
    out["gas_washer"] = Image.new("RGB", (256, 1024), (184, 34, 42))
    pen = ImageDraw.Draw(out["gas_washer"])
    pen.rectangle([40, 330, 216, 520], fill=WHITE)
    pen.rectangle([54, 344, 202, 430], fill=(60, 90, 140))
    for k, letter in enumerate("WASH"):
        fitted(out["gas_washer"], black, letter, 128, 620 + k * 96, 92, WHITE)
    top = Image.new("RGB", (1024, 128), (222, 222, 218))
    fitted(top, bold, "ドライブスルー洗車機", 512, 64, 84, (40, 44, 60), 900)
    out["gas_washtop"] = top
    tyre = Image.new("RGB", (1024, 128), (232, 232, 228))
    fitted(tyre, black, "TIRE CENTER", 512, 64, 96, INK, 840)
    out["gas_tyre"] = tyre
    check = Image.new("RGB", (1024, 256), (36, 138, 206))
    fitted(check, bold, "お出かけ前には", 560, 74, 104, INK, 760)
    fitted(check, bold, "タイヤ点検を", 540, 186, 104, WHITE, 760)
    out["gas_check"] = check
    fair = Image.new("RGB", (1024, 256), (196, 30, 40))
    fitted(fair, black, "タイヤ点検実施中", 512, 128, 130, (246, 214, 70), 940, [(8, (90, 10, 14))])
    out["gas_fair"] = fair
    wash = Image.new("RGB", (1024, 256), (40, 150, 214))
    fitted(wash, black, "手洗い洗車", 512, 84, 128, WHITE, 900, [(6, (16, 80, 140))])
    fitted(wash, bold, "大歓迎！！", 512, 200, 86, (250, 226, 90))
    out["gas_handwash"] = wash
    fire = Image.new("RGB", (512, 1024), (196, 30, 34))
    pen = ImageDraw.Draw(fire)
    pen.rounded_rectangle([40, 40, 472, 984], 20, outline=WHITE, width=10)
    for k, letter in enumerate("消火器"):
        fitted(fire, bold, letter, 256, 220 + k * 280, 240, WHITE)
    out["gas_fire"] = fire
    out["gas_goods"] = goods(np.random.default_rng(411))
    oil = Image.new("RGB", (1024, 460), (24, 104, 190))
    pen = ImageDraw.Draw(oil)
    pen.polygon([(0, 330), *[(x, 330 - 150 * (x / 1024) ** 1.6) for x in range(0, 1025, 32)], (1024, 460), (0, 460)], fill=(20, 74, 150))
    pen.line([(x, 326 - 150 * (x / 1024) ** 1.6) for x in range(0, 1025, 16)], fill=(150, 206, 238), width=14)
    fitted(oil, black, "オイル交換", 512, 170, 178, WHITE, 940, [(8, (14, 56, 120))], slant=0.12)
    fitted(oil, bold, "お気軽にどうぞ", 600, 372, 88, (250, 226, 90), 760)
    out["gas_oil"] = oil
    leave = Image.new("RGB", (512, 1024), WHITE)
    ImageDraw.Draw(leave).rectangle([50, 90, 462, 880], fill=(206, 34, 36))
    fitted(leave, black, "出", 256, 290, 330, WHITE)
    fitted(leave, black, "口", 256, 680, 330, WHITE)
    out["gas_out"] = leave
    enter = Image.new("RGB", (1024, 256), (52, 110, 164))
    fitted(enter, black, "IN", 512, 128, 200, (222, 224, 222), 420)
    out["gas_in"] = enter.transpose(Image.ROTATE_270)
    for name, ground, first, second in (("a", (232, 184, 60), "オイル", "交換"), ("b", (60, 130, 190), "車検", "受付中"), ("c", (232, 228, 214), "アルバイト", "募集中")):
        poster = Image.new("RGB", (256, 512), ground)
        ImageDraw.Draw(poster).rectangle([24, 300, 232, 480], fill=(222, 70, 44))
        fitted(poster, black, first, 128, 100, 84, INK, 216)
        fitted(poster, black, second, 128, 206, 84, (196, 34, 36), 216)
        out[f"gas_poster_{name}"] = poster
    return out
