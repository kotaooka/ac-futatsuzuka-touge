from dataclasses import replace

import numpy as np

from . import facade, hardware
from .parts import join

UP = hardware.UP
OVERHANG = 0.62
TALL = 4.7
DEEP = 0.95
RAIL = 1.05
SHELL = 0.09
MIDDLE = 0.55
NEAR_ROAD = 70.0
STRIP = 0.34
HIP_WALLS = {"siding": ("cream", "light", "greige", "ochre", "umber", "aqua"), "brown": ("mortar", "timber", "umber", "mortar")}
HIP_ROOFS = {"grey": ("kawara", "slate", "kawara"), "brown": ("kawara_brown", "slate"), "red": ("kawara_red",)}
LOWER = {"cream": ("umber", "brickface", "timber"), "light": ("navy", "umber", "brickface", "zinc"), "greige": ("umber", "brickface"), "mortar": ("timber",), "umber": ("cream", "brickface"), "navy": ("light",), "ochre": ("mortar",), "aqua": ("light",)}


def add(out, name, *parts):
    out.setdefault(name, []).extend(parts)


def gathered(out, more):
    for name, parts in more.items():
        add(out, name, *parts)


def seeded(spot, salt=0):
    return np.random.default_rng((int(abs(spot[0] * 173 + spot[2] * 97) * 10) + salt) % 2**32)


def converted(thing, centre):
    if thing.kind != "hip" or thing.style.split("/")[0] not in HIP_WALLS or len(thing.points) != 4:
        return thing
    wall, roof = thing.style.split("/")
    rng = seeded(np.r_[thing.points[0, 0], 0, thing.points[0, 1]], 5)
    points = np.array(thing.points, float)
    middle = points[:, :2].mean(0)
    away = middle - points[:, :2]
    points[:, :2] += away / np.hypot(*away.T)[:, None] * OVERHANG * 1.41
    toward = centre[np.argmin(np.hypot(*(centre - middle).T))] - middle
    facing = float(np.degrees(np.arctan2(toward[0], toward[1])) % 360)
    style = f"{rng.choice(HIP_WALLS[wall])}/{rng.choice(HIP_ROOFS.get(roof, ('kawara',)))}+hip"
    return replace(thing, kind="house", points=points, style=style, facing=facing)


class Placed:
    def __init__(self):
        self.spots = []

    def add(self, at, wide, high):
        self.spots.append((np.asarray(at, float), wide / 2, high / 2))

    def free(self, at, wide, high, gap=0.08):
        return all(np.hypot(*(at - spot)[[0, 2]]) > half + wide / 2 + gap or abs(at[1] - spot[1]) > tall + high / 2 + gap for spot, half, tall in self.spots)


def lower_wall(wall, roof, high, rng):
    if roof.startswith("kawara") and wall in ("mortar", "cream", "light") and rng.random() < 0.5:
        return "timber", 1.25
    if high >= TALL and wall in LOWER and rng.random() < 0.5:
        return str(rng.choice(LOWER[wall])), None
    return None, None


def belt(a, b, n, level, skin, proud=0.04):
    way = hardware.unit((b - a) * [1, 0, 1])
    long = np.linalg.norm((b - a) * [1, 0, 1])
    return {skin: [hardware.block((a + b) / 2 * [1, 0, 1] + UP * level + n * (proud - 0.025), (way, UP, n), (long + 0.06, 0.13, 0.05))]}


def shutters(at, way, n, wide, high, side, room, skin):
    out = {}
    axes = way, UP, n
    if side and room > wide * 0.5 + 0.2:
        middle = at + way * side * (wide * 0.76 + 0.04)
        add(out, "shutter_box", panelled(middle + n * 0.06, axes, (wide * 0.5, high + 0.06, 0.12), 1.0))
        add(out, skin, hardware.block(middle + UP * (high / 2 + 0.05) + n * 0.07, axes, (wide * 0.5 + 0.04, 0.04, 0.16)))
    else:
        add(out, "trim_white" if skin == "sash_white" else skin, hardware.block(at + UP * (high / 2 + 0.17) + n * 0.1, axes, (wide + 0.16, 0.24, 0.2)))
        add(out, skin, *(hardware.block(at + way * k * (wide / 2 + 0.05) + n * 0.06, axes, (0.06, high + 0.1, 0.08)) for k in (-1, 1)))
    return out


def grille(at, way, n, wide, high, skin):
    axes = way, UP, n
    count = max(int(wide / 0.11), 3)
    bars = [hardware.block(at + way * x + n * 0.14, axes, (0.018, high + 0.1, 0.018)) for x in np.linspace(-wide / 2, wide / 2, count)]
    rails = [hardware.block(at + UP * y * (high / 2 - 0.06) + n * 0.14, axes, (wide + 0.08, 0.03, 0.022)) for y in (-1, 1)]
    ends = [hardware.block(at + UP * y * (high / 2 - 0.06) + way * x * (wide / 2 + 0.02) + n * 0.08, axes, (0.03, 0.03, 0.12)) for x in (-1, 1) for y in (-1, 1)]
    return {skin: [*bars, *rails, *ends]}


def guard(at, way, n, wide, high, skin):
    axes = way, UP, n
    low = at - UP * (high / 2 - 0.12) + n * 0.2
    bars = [hardware.block(low + UP * y, axes, (wide + 0.12, 0.03, 0.03)) for y in (0.0, 0.18, 0.36)]
    ends = [hardware.block(low + way * x * (wide / 2 + 0.05) + UP * 0.18 - n * 0.09, axes, (0.03, 0.42, 0.2)) for x in (-1, 1)]
    return {skin: bars + ends}


def panelled(centre, axes, size, tile):
    p, uv, n, tris = hardware.block(centre, axes, size)
    long = (p - centre) @ np.array(axes).T
    for c, (u, v) in enumerate(((2, 1), (0, 2), (0, 1))):
        side = np.arange(c * 8, c * 8 + 8)
        uv[side] = np.c_[long[side, u] + size[u] / 2, size[v] / 2 - long[side, v]] / tile
    return p, uv, n, tris


def balcony(at, way, n, wide, floor, base, skin, wall, rng, posts=True):
    axes = way, UP, n
    middle = at * [1, 0, 1] + n * DEEP / 2
    out = {}
    add(out, "wall_concrete", hardware.block(middle + UP * (floor - 0.09), axes, (wide, 0.18, DEEP)))
    front = middle + n * (DEEP / 2 - SHELL / 2) + UP * (floor + RAIL / 2 - 0.09)
    solid = rng.random() < MIDDLE
    if solid:
        add(out, f"wall_{wall}", panelled(front, axes, (wide, RAIL + 0.18, SHELL), 3.0))
        for k in (-1, 1):
            add(out, f"wall_{wall}", panelled(middle + way * k * (wide / 2 - SHELL / 2) + UP * (floor + RAIL / 2 - 0.09), axes, (SHELL, RAIL + 0.18, DEEP), 3.0))
        add(out, skin, hardware.block(front + UP * (RAIL / 2 + 0.12), axes, (wide + 0.04, 0.06, SHELL + 0.05)))
        add(out, skin, *(hardware.block(middle + way * k * (wide / 2 - SHELL / 2) + UP * (floor + RAIL + 0.03), axes, (SHELL + 0.05, 0.06, DEEP)) for k in (-1, 1)))
    else:
        for y in (0.06, RAIL):
            add(out, skin, hardware.block(middle + n * (DEEP / 2 - 0.03) + UP * (floor + y), axes, (wide, 0.06, 0.06)))
            add(out, skin, *(hardware.block(middle + way * k * (wide / 2 - 0.03) + UP * (floor + y), axes, (0.05, 0.05, DEEP)) for k in (-1, 1)))
        count = max(int(wide / 0.13), 4)
        add(out, skin, *(hardware.block(middle + n * (DEEP / 2 - 0.03) + way * x + UP * (floor + RAIL / 2), axes, (0.03, RAIL, 0.022)) for x in np.linspace(-wide / 2 + 0.05, wide / 2 - 0.05, count)))
        add(out, skin, *(hardware.block(middle + way * k * (wide / 2 - 0.03) + n * z + UP * (floor + RAIL / 2), axes, (0.022, RAIL, 0.03)) for k in (-1, 1) for z in np.arange(-DEEP / 2 + 0.12, DEEP / 2 - 0.05, 0.15)))
    if posts:
        for k in (-1, 1):
            foot = middle + way * k * (wide / 2 - 0.08) + n * (DEEP / 2 - 0.07)
            add(out, skin, hardware.block(foot + UP * (floor - 0.18 + base - 0.5) / 2, axes, (0.1, floor - 0.18 - base + 0.5, 0.1)))
    for k in (-1, 1):
        root = at * [1, 0, 1] + way * k * wide * 0.36 + UP * (floor + 1.72)
        add(out, "fine_steel", hardware.rod(root, root + n * 0.72, 0.015, 6))
    for z in (0.4, 0.66):
        ends = [at * [1, 0, 1] + way * k * wide * 0.42 + n * z + UP * (floor + 1.75) for k in (-1, 1)]
        add(out, "fine_steel", hardware.rod(*ends, 0.014, 6))
    if solid and rng.random() < 0.5:
        gathered(out, facade.outdoor(middle - way * (wide / 2 - 0.65) + UP * floor - n * 0.12, way, n))
    return out


def canopy(at, way, n, level, skin):
    axes = way, UP, n
    return {
        "trim_white": [hardware.block(at * [1, 0, 1] + UP * (level + 0.02) + n * 0.4, axes, (1.55, 0.1, 0.8))],
        skin: [hardware.block(at * [1, 0, 1] + UP * (level + 0.09) + n * 0.41, axes, (1.63, 0.05, 0.86))],
        "fine_white": [hardware.block(at * [1, 0, 1] + UP * (level - 0.5) + way * 0.68 + n * 0.07, axes, (0.1, 0.18, 0.12))],
        "fine_dark": [hardware.block(at * [1, 0, 1] + UP * (level - 0.95) + way * 0.68 + n * 0.02, axes, (0.12, 0.2, 0.035)), hardware.block(at * [1, 0, 1] + UP * (level - 0.98) - way * 0.78 + n * 0.09, axes, (0.32, 0.24, 0.16))],
    }


def louver(at, way, n):
    axes = way, UP, n
    slats = [hardware.block(at + UP * y + n * 0.03, axes, (0.42, 0.03, 0.05)) for y in np.linspace(-0.13, 0.13, 5)]
    return {"fine_white": [hardware.block(at + UP * y + n * 0.02, axes, (0.52, 0.04, 0.06)) for y in (-0.19, 0.19)] + [hardware.block(at + way * x + n * 0.02, axes, (0.04, 0.42, 0.06)) for x in (-0.24, 0.24)] + slats, "fine_dark": [hardware.block(at + n * 0.004, axes, (0.46, 0.36, 0.01))]}


def underfloor(a, b, n, base):
    way, long = hardware.unit((b - a) * [1, 0, 1]), np.linalg.norm((b - a) * [1, 0, 1])
    out = {}
    for x in np.arange(1.5, long - 0.6, 3.6):
        at = a * [1, 0, 1] + way * x + UP * (base + 0.27) + n * 0.022
        add(out, "fine_dark", hardware.block(at, (way, UP, n), (0.36, 0.13, 0.012)))
        add(out, "fine_white", *(hardware.block(at + UP * y, (way, UP, n), (0.36, 0.012, 0.024)) for y in (-0.04, 0.0, 0.04)))
    return out


def fittings(a, b, n, base, eave, taken, rng, meter):
    way, long = hardware.unit((b - a) * [1, 0, 1]), np.linalg.norm((b - a) * [1, 0, 1])
    axes = way, UP, n
    root = a * [1, 0, 1]
    out = {}
    if meter:
        for x in (0.55, 0.9, 1.3, long - 0.7, long - 1.2):
            at = root + way * x + UP * (base + 1.75)
            if 0.3 < x < long - 0.3 and taken.free(at, 0.3, 0.5):
                taken.add(at, 0.3, 0.5)
                add(out, "fine_white", hardware.block(at + n * 0.08, axes, (0.2, 0.32, 0.16)))
                add(out, "fine_dark", hardware.lathe(at + n * 0.16 + UP * 0.04, n, [0.07, 0.07, 0.0], [0.0, 0.03, 0.03], 12))
                add(out, "fine_steel", hardware.rod(at + UP * 0.16 + n * 0.05, at * [1, 0, 1] + UP * (eave - 0.05) + n * 0.05, 0.016, 6), hardware.rod(at - UP * 0.16 + n * 0.05, at * [1, 0, 1] + UP * (base + 0.5) + n * 0.05, 0.012, 6))
                break
        for x in (long - 0.9, 1.9, 2.6, long - 2.2):
            at = root + way * x + UP * (base + 0.62)
            if 0.4 < x < long - 0.4 and taken.free(at, 0.4, 0.5):
                taken.add(at, 0.4, 0.5)
                add(out, "fine_white", hardware.block(at + n * 0.16, axes, (0.26, 0.3, 0.18)))
                add(out, "fine_steel", *(hardware.rod(at + way * k * 0.08 + n * 0.16 + UP * 0.15, at + way * k * 0.08 + n * 0.16 + UP * 0.3, 0.014, 6) for k in (-1, 1)), hardware.rod(at + way * 0.08 + n * 0.16 + UP * 0.3, at + way * 0.08 + UP * 0.3, 0.014, 6), hardware.rod(at - way * 0.08 + n * 0.16 + UP * 0.3, at - way * 0.3 + n * 0.16 + UP * 0.3, 0.014, 6), hardware.rod(at - way * 0.3 + n * 0.16 + UP * 0.3, at - way * 0.3 + n * 0.16 - UP * 0.7, 0.014, 6))
                break
    levels = [base + 2.25] + ([base + 4.85] if eave - base > 5.2 else [])
    for level in levels:
        for x in rng.uniform(0.6, max(long - 0.6, 0.7), 2):
            at = root + way * x + UP * min(level, eave - 0.35)
            if x < long - 0.4 and taken.free(at, 0.25, 0.25):
                taken.add(at, 0.25, 0.25)
                add(out, "fine_steel", hardware.lathe(at, n, [0.085, 0.085, 0.06, 0.0], [0.0, 0.07, 0.1, 0.1], 12), hardware.block(at + UP * 0.07 + n * 0.08, axes, (0.18, 0.02, 0.16)))
    return out


def bottles(at, way, n, ground):
    out = {}
    for k in (-0.24, 0.24):
        foot = at * [1, 0, 1] + way * k + UP * ground + n * 0.27
        add(out, "bottle", hardware.lathe(foot, UP, [0.16, 0.175, 0.18, 0.18, 0.14, 0.07, 0.07, 0.0], [0.0, 0.02, 0.06, 0.95, 1.08, 1.13, 1.17, 1.17], 14, v=[0.0, 0.02, 0.05, 0.8, 0.9, 0.96, 0.98, 1.0]))
        add(out, "fine_steel", hardware.lathe(foot + UP * 1.12, UP, [0.11, 0.11], [0.0, 0.14], 12), hardware.lathe(foot + UP * 1.12, UP, [0.105, 0.105], [0.0, 0.14], 12, inside=True))
        add(out, "fine_dark", hardware.rod(foot + UP * 1.2, at * [1, 0, 1] + UP * (ground + 1.42) + n * 0.03, 0.01, 6))
    add(out, "fine_white", hardware.block(at * [1, 0, 1] + UP * (ground + 1.45) + n * 0.05, (way, UP, n), (0.22, 0.16, 0.1)))
    return out


def antenna(foot, rng):
    aim = np.radians(rng.normal(118, 5))
    look = np.array([np.sin(aim), 0.0, -np.cos(aim)])
    side = np.cross(look, UP)
    top = foot + UP * 1.75
    parts = [hardware.rod(foot - UP * 0.1, top + UP * 0.12, 0.016, 6)]
    parts.append(hardware.rod(top - look * 0.35, top + look * 0.95, 0.011, 4))
    for k, z in enumerate(np.linspace(-0.3, 0.9, 12)):
        half = 0.2 - 0.05 * k / 11
        parts.append(hardware.rod(top + look * z - side * half, top + look * z + side * half, 0.0055, 3))
    parts += [hardware.rod(top - look * 0.33 + UP * y - side * 0.17, top - look * 0.33 + UP * y + side * 0.17, 0.006, 3) for y in (-0.16, -0.08, 0.08, 0.16)]
    return join(parts)


def stays(foot, along, across, drop):
    return join([hardware.rod(foot + UP * 1.25, foot + along * x * 1.1 + across * z * 1.0 - UP * drop * abs(z), 0.004, 3) for x in (-1, 1) for z in (-1, 1)])


def strip(ring, base):
    out = {}
    middle = ring.mean(0)
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        way = hardware.unit((b - a) * [1, 0, 1])
        n = np.cross(way, UP)
        n = n if n @ (((a + b) / 2 - middle) * [1, 0, 1]) > 0 else -n
        long = np.linalg.norm((b - a) * [1, 0, 1])
        add(out, "wall_concrete", panelled((a + b) / 2 * [1, 0, 1] + UP * (base - 0.31) + n * STRIP / 2, (way, UP, n), (long + 2 * STRIP, 0.6, STRIP), 3.0))
    return out


def solar(corners, normal):
    a, b, _, d = corners
    way, long = hardware.unit(b - a), np.linalg.norm(b - a)
    rise, deep = hardware.unit(d - a - way * ((d - a) @ way)), np.linalg.norm(d - a - way * ((d - a) @ way))
    wide, tall = 1.0, 1.6
    across, up = min(int((long - 1.6) / wide), 7), min(int((deep - 0.9) / tall), 3)
    if across < 3 or up < 1:
        return {}
    out = {}
    start = a + way * (long - across * wide) / 2 + rise * ((deep - up * tall) / 2 + 0.1) + normal * 0.13
    q = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    for i in range(across):
        for j in range(up):
            points = start + way * ((q[:, :1] * (wide - 0.03)) + i * wide) + rise * ((q[:, 1:] * (tall - 0.03)) + j * tall)
            add(out, "panel", hardware.wound(points, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(normal, (4, 1)), facade.QUAD.copy()))
    middle = start + way * across * wide / 2 + rise * up * tall / 2 - normal * 0.045
    add(out, "sash_dark", hardware.block(middle, (way, rise, normal), (across * wide + 0.03, up * tall + 0.03, 0.07)))
    return out


def pictures(picture, grain):
    from .forecourt import SOOT, eased, mixed, noise

    rng = np.random.default_rng(431)
    size = 1024
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    out = {}
    row = (y * 45).astype(int)
    column = (x * 13 + 0.5 * (row % 2)) % 13
    tone = rng.normal(1.0, 0.09, (45, 13))[row, column.astype(int) % 13]
    warm = rng.normal(0.0, 1.0, (45, 13))[row, column.astype(int) % 13]
    gap = np.minimum(np.minimum(column % 1, 1 - column % 1) * size / 13, np.minimum(y * 45 % 1, 1 - y * 45 % 1) * size / 45)
    base = (np.array([142, 104, 82]) + warm[..., None] * [5, 3, 1]) * tone[..., None] * (0.82 + 0.18 * grain)
    base = mixed(base, (150, 144, 132), 0.9 * eased(gap, 1.9, 0.7))
    out["wall_brickface"] = picture(mixed(base, SOOT, 0.2 * eased(noise(rng, (size, size), (190, 6)) + 0.7 * noise(rng, (size, size), (120, 44)), 0.9, 3.4)))
    size = 512
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    rib = np.abs(y * 14 % 1 - 0.5)
    shade = np.interp(rib, [0, 0.3, 0.42, 0.5], [1.0, 0.98, 0.7, 0.86])[..., None]
    base = np.array([152, 146, 134]) * shade * (0.88 + 0.12 * grain[:size, :size])
    out["shutter_box"] = picture(mixed(base, SOOT, 0.3 * eased(noise(rng, (size, size), (120, 5)), 0.8, 3.2)))
    base = np.array([158, 160, 156]) * (0.86 + 0.14 * grain[:size, :size])
    base = np.where((np.abs(y - 0.45) < 0.09)[..., None], np.array([146, 74, 58]) * (0.9 + 0.1 * grain[:size, :size]), base)
    out["bottle"] = picture(mixed(base, (112, 74, 50), 0.35 * eased(noise(rng, (size, size), 14) + 0.6 * noise(rng, (size, size), (60, 5)), 1.2, 3.0)))
    return out
