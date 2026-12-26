import itertools

import numpy as np
from PIL import Image, ImageDraw

from . import fittings, hardware, shop
from .forecourt import hung, walled
from .metalpaint import cloud, ramp

UP = hardware.UP
QUAD = np.array([[0, 1, 2], [0, 2, 3]])
KINDS = ("canopy", "office", "pump", "island", "sign", "boundary", "washer", "rack", "price")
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
        put(made, "trim_white", facing(c, d, high - tall, high, -out))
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


def hose(s, x, d, low, high, swing):
    points = np.array([s.at(x, high, d - 0.06), s.at(x + swing * 0.02, high - 0.14, d + 0.02), s.at(x + swing * 0.07, (low + high) / 2, d + 0.11), s.at(x + swing * 0.05, low, d + 0.14), s.at(x, low + 0.29, d + 0.12)])
    return shop.swept(shop.bent(points, 0.06), 0.016, 8)


def pump(foot, face, wide, style):
    s = fittings.Spot(foot + UP * 0.16, face)
    half, deep = wide / 2, 0.26
    made = {"case_white" if style == "amber" else "gas_red": s.box((-half, half), (0.0, 0.98), (-deep, deep), 0.02)}
    put(made, "sash_dark", *s.box((-half + 0.03, half - 0.03), (0.98, 1.1), (-0.2, 0.2), 0.01))
    put(made, "case_white" if style == "amber" else "sash_dark", *s.box((-half, half), (1.1, 1.62), (-0.24, 0.24), 0.02), *s.box((-half, half), (2.02, 2.2), (-0.2, 0.2), 0.02))
    for x in (-half + 0.05, half - 0.05):
        put(made, "case_white" if style == "amber" else "sash_dark", s.plain((x - 0.045, x + 0.045), (0.0, 2.1), (-0.12, 0.12)))
    for turn in (1, -1):
        t = fittings.Spot(s.foot, face * turn)
        put(made, f"sign_gas_pump_{style}", t.front((-half + 0.012, half - 0.012), (0.03, 0.96), deep + 0.004, v=(0.36, 1.0)), t.front((-half + 0.012, half - 0.012), (1.12, 1.6), 0.244, v=(0.0, 0.34)))
        for x, ink in zip(np.linspace(-half + 0.2, half - 0.2, 3), ("flag", "orange", "pipe_green"), strict=True):
            put(made, "sash_dark", *t.box((x - 0.05, x + 0.05), (0.72, 0.99), (deep, deep + 0.05), 0.01))
            put(made, ink, *t.box((x - 0.032, x + 0.032), (0.8, 0.98), (deep + 0.04, deep + 0.12), 0.012))
            put(made, "steel", hardware.rod(t.at(x, 0.8, deep + 0.09), t.at(x, 0.69, deep + 0.07), 0.011, 8))
            put(made, "wire", hose(t, x, 0.2, 0.42, 2.03, 1 if x > 0 else -1))
    return made, [hardware.block(foot + UP * 1.0, s.axes, (wide, 2.4, 0.56))]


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


def glazed(f, x, high, made, count, room, knee=0.32, door=None):
    put(made, room, f.pane(x, (0.0, high), -0.75, uv=[[0, 1], [1, 1], [1, 0], [0, 0]]))
    put(made, "trim_white", *(f.side(k, (0.0, high), (-0.75, 0.0), turn, (3.0, 3.0)) for k, turn in ((x[0], 1), (x[1], -1))), f.level(x, high, (-0.75, 0.0), -1, (3.0, 3.0)), f.level(x, 0.02, (-0.75, 0.0), 1, (3.0, 3.0)))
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
        put(made, "trim_white", f.level((-0.25, f.long + 0.25), y, (-0.9, 0.62), turn, (3.0, 3.0)))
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
    joints = np.where((x * 2 % 1 < 0.006) | (y * 2 % 1 < 0.006), 0.62, 1.0)[..., None]
    stain = 0.36 * ramp(cloud(rng, (512, 512), 34) + 0.4 * cloud(rng, (512, 512), 5), 0.6, 2.2)
    out["gas_slab"] = picture((np.array([118, 114, 104]) * (1 - stain) + np.array([66, 62, 56]) * stain) * joints * (0.8 + 0.2 * rough))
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
    for name, ink in (("gas_red", (178, 32, 40)), ("gas_post", (150, 152, 152)), ("gas_tank", (204, 34, 30)), ("gas_tyre", (30, 30, 32))):
        out[name] = picture(np.array(ink) * small)
    hair = np.random.default_rng(5).uniform(0.6, 1.2, (256, 256, 1))
    out["gas_brush"] = picture(np.array([62, 78, 116]) * hair)
    out["gas_light"] = Image.new("RGB", (16, 16), (240, 240, 232))
    out["gas_room_amber"], out["gas_room_farm"] = room(rng, (196, 190, 176)), room(rng, (164, 160, 150))
    out["gas_garage"] = workshop(rng)
    return out


def room(rng, wall):
    image = Image.new("RGB", (1024, 512), wall)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 1024, 40], fill=(222, 222, 216))
    for x in range(60, 1024, 230):
        draw.rectangle([x, 12, x + 130, 26], fill=(250, 250, 244))
    draw.rectangle([0, 430, 1024, 512], fill=(120, 114, 104))
    draw.rectangle([610, 250, 960, 452], fill=(112, 84, 60))
    draw.rectangle([600, 240, 970, 256], fill=(196, 192, 182))
    draw.rectangle([700, 176, 790, 240], fill=(40, 42, 46))
    draw.rectangle([850, 200, 900, 240], fill=(210, 210, 206))
    for left in (40, 230):
        draw.rectangle([left, 130, left + 160, 440], fill=(148, 148, 146))
        for row in range(5):
            top = 146 + row * 58
            draw.rectangle([left + 6, top, left + 154, top + 48], fill=(70, 70, 72))
            at = left + 10
            while at < left + 140:
                wide = int(rng.integers(10, 24))
                tint = tuple(int(v) for v in np.array([(186, 52, 40), (216, 160, 50), (52, 92, 150), (222, 220, 212), (44, 120, 84), (60, 60, 66)])[rng.integers(6)])
                draw.rectangle([at, top + int(rng.integers(4, 18)), at + wide - 2, top + 48], fill=tint)
                at += wide
    draw.rectangle([430, 110, 580, 450], fill=(92, 88, 80))
    draw.rectangle([442, 122, 568, 440], fill=(60, 58, 54))
    for x in (640, 820):
        draw.rectangle([x, 80, x + 90, 150], fill=(230, 228, 220))
        draw.rectangle([x + 10, 90, x + 80, 116], fill=(204, 70, 50))
    a = np.asarray(image, float)
    slope = np.clip((np.mgrid[0:512, 0:1024][1] - np.mgrid[0:512, 0:1024][0] * 0.8) / 1024, 0, 1)
    sheen = 0.16 * ((slope * 5) % 1 < 0.3)[..., None]
    return Image.fromarray(np.clip(a * 0.62 * (1 - sheen) + np.array([150, 164, 172]) * sheen, 0, 255).astype(np.uint8))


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


def swirl(size, centre=(0.5, 0.52), start=0.2):
    wide, tall = size
    y, x = np.mgrid[0:tall, 0:wide]
    r = np.hypot((x / wide - centre[0]) * wide / tall, (y / tall - centre[1]) * (1 + 0.25 * x / wide))
    ring = np.digitize(r + 0.05 * (x / wide), start + np.array([0.0, 0.16, 0.22, 0.34, 0.4, 0.56, 0.7]))
    return Image.fromarray(np.array([(206, 34, 34), (190, 26, 34), (238, 120, 40), (206, 44, 34), (236, 96, 36), (212, 48, 36), (240, 132, 48), (222, 70, 36)], np.uint8)[ring])


def digits(draw, text, x, y, high, ink=(236, 40, 34), off=(44, 16, 16)):
    lit = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
    wide, thick = high * 0.52, max(high // 9, 3)
    for k, letter in enumerate(text):
        a = x + k * wide * 1.4
        ends = {"a": (a, y, a + wide, y), "g": (a, y + high / 2, a + wide, y + high / 2), "d": (a, y + high, a + wide, y + high), "f": (a, y, a, y + high / 2), "b": (a + wide, y, a + wide, y + high / 2), "e": (a, y + high / 2, a, y + high), "c": (a + wide, y + high / 2, a + wide, y + high)}
        for name, line in ends.items():
            draw.line(line, fill=ink if name in lit[letter] else off, width=int(thick))


def signs(fitted, bold, black, narrow):
    out = {}
    brand = swirl((1024, 1024), start=0.3)
    fitted(brand, black, "ENEON", 512, 520, 230, WHITE, 780)
    out["gas_brand"] = brand.resize((512, 512), Image.LANCZOS)
    wall = swirl((2048, 1024), (0.95, 1.0), 0.45)
    fitted(wall, black, "ENEON", 520, 300, 250, WHITE, 820)
    fitted(wall, bold, "ひのきSS", 380, 560, 130, WHITE)
    out["gas_swirl"] = wall.resize((1024, 512), Image.LANCZOS)
    end = Image.new("RGB", (512, 1024), (196, 30, 36))
    fitted(end, black, "ENEON", 256, 300, 130, WHITE, 420)
    fitted(end, bold, "ひのきSS", 256, 450, 70, WHITE)
    out["gas_end"] = end
    band = Image.new("RGB", (1024, 128), (196, 44, 34))
    pen = ImageDraw.Draw(band)
    for x, ink in ((0, (232, 100, 44)), (880, (232, 100, 44)), (90, (214, 66, 38)), (850, (214, 66, 38))):
        pen.polygon([(x, 0), (x + 90, 0), (x + 54, 128), (x - 36, 128)], fill=ink)
    fitted(band, narrow, "Service Room", 512, 64, 92, WHITE)
    out["gas_room"] = band
    for name, ground, panel, brandname in (("amber", (214, 216, 214), (222, 78, 40), "ENEON"), ("farm", (32, 32, 34), (190, 36, 44), "NA-SS")):
        face = Image.new("RGB", (512, 1024), ground)
        pen = ImageDraw.Draw(face)
        pen.rounded_rectangle([24, 24, 488, 330], 18, fill=(30, 34, 40))
        for k, (word, value) in enumerate((("レギュラー", "175"), ("ハイオク", "186"), ("軽油", "154"))):
            left = 40 + k * 150
            pen.rectangle([left, 50, left + 134, 190], fill=(150, 168, 150))
            digits(pen, value, left + 12, 84, 66, (24, 30, 26), (140, 158, 141))
            pen.rectangle([left, 206, left + 134, 262], fill=((190, 34, 36), (222, 160, 40), (40, 122, 84))[k])
            fitted(face, bold, word, left + 67, 234, 34, WHITE, 122)
        fitted(face, narrow, "PRICE / LITER", 256, 296, 34, (200, 200, 196))
        pen.rectangle([24, 380, 488, 560], fill=(56, 58, 62))
        pen.rectangle([24, 640, 488, 880], fill=panel)
        fitted(face, black, brandname, 256, 760, 120, WHITE, 400)
        if name == "farm":
            pen.rectangle([24, 830, 488, 850], fill=WHITE)
            pen.rectangle([24, 850, 488, 880], fill=GREEN)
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
