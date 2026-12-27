from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from . import hardware
from .fittings import Spot

UP = hardware.UP
KINDS = ("bigmirror", "crosspillar", "crosslamp", "pier", "bluefence", "barrel", "plates", "twinmirror", "railfence", "overhead", "cable", "striped")
LINES = ("bluefence", "railfence")
NOTICES = {"clinic_lot": (2.8, 1.25, True), "yard_name": (0.55, 2.0, True)}
WARNING = "安全＋第一"
GLASS = (1.0, 0.72)
SPREAD = np.radians(35)


def put(made, name, *parts):
    made.setdefault(name, []).extend(parts)


def turned(face, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([face[0] * c + face[2] * s, 0.0, -face[0] * s + face[2] * c])


def bowed(centre, axis, wide, high, bulge=0.07, count=9):
    side = hardware.unit(np.cross(UP, axis))
    rise = np.cross(axis, side)
    v, u = np.meshgrid(np.linspace(-1, 1, count), np.linspace(-1, 1, count), indexing="ij")
    out = bulge * (1 - (u**2 + v**2) / 2)
    p = centre + side * (u[..., None] * wide / 2) + rise * (v[..., None] * high / 2) + axis * out[..., None]
    n = axis + side * (u[..., None] * bulge * 2 / wide) + rise * (v[..., None] * bulge * 2 / high)
    uv = np.stack([u / 2 + 0.5, 0.5 - v / 2], -1)
    return hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), hardware.unit(n.reshape(-1, 3)), hardware.lattice(count, count))


def footing(foot, wide=0.34, high=0.09):
    return hardware.lathe(foot, UP, [wide / 2, wide / 2, wide / 2 - 0.02, 0.0], [-0.3, high - 0.02, high, high + 0.01], 16)


def framed(centre, axis, wide, high, rim=0.05, deep=0.09):
    side = hardware.unit(np.cross(UP, axis))
    rise = np.cross(axis, side)
    axes = (side, rise, axis)
    out = [hardware.block(centre + rise * s * (high + rim) / 2, axes, (wide + 2 * rim, rim, deep)) for s in (-1, 1)]
    out += [hardware.block(centre + side * s * (wide + rim) / 2, axes, (rim, high, deep)) for s in (-1, 1)]
    return [*out, hardware.block(centre - axis * deep * 0.45, axes, (wide, high, 0.012))]


def bigmirror(foot, face, wide, high, tilt=0.12):
    wide, tall = wide or GLASS[0], (wide or GLASS[0]) * GLASS[1]
    axis = hardware.unit(face - UP * tilt)
    side = np.cross(UP, face)
    rise = np.cross(axis, side)
    head = foot + UP * high + face * 0.27
    made = {"mirror": [bowed(head + axis * 0.015, axis, wide, tall)]}
    put(made, "orange", footing_post(foot, high + tall / 2 + 0.12), *framed(head, axis, wide, tall))
    ledge = head + rise * (tall / 2 + 0.08) + axis * 0.13
    put(made, "sill_rust", hardware.block(ledge, (side, rise, axis), (wide + 0.16, 0.012, 0.36)))
    put(made, "sill_rust", *(hardware.block(ledge + side * s * (wide / 2 + 0.076) - rise * 0.06, (side, rise, axis), (0.01, 0.12, 0.36)) for s in (-1, 1)))
    for drop in (-0.22, 0.22):
        put(made, "steel", hardware.rod(foot + UP * (high + drop), foot + UP * (high + drop) + face * 0.22, 0.022, 8), hardware.lathe(foot + UP * (high + drop), UP, [0.058, 0.066, 0.066, 0.058], [-0.03, -0.03, 0.03, 0.03], 14))
    put(made, "wall_concrete", footing(foot))
    return made


def footing_post(foot, high, radius=0.057):
    return hardware.lathe(foot, UP, [radius, radius, radius * 0.7, 0.0], [-0.6, high - 0.02, high, high + 0.01], 18)


def crosspillar(foot, face, high):
    high = high or 1.9
    s = Spot(foot, face)
    made = {"wayd_yellow": [*s.box((-0.15, 0.15), (0.06, high), (-0.15, 0.15), 0.02)]}
    put(made, "wall_concrete", s.plain((-0.21, 0.21), (-0.3, 0.06), (-0.21, 0.21)))
    for way in (face, -face):
        t = Spot(foot, way)
        put(made, "sign_crosser", t.front((-0.125, 0.125), (high - 1.32, high - 0.08), 0.155))
    put(made, "steel", *(s.plain((x - 0.02, x + 0.02), (0.06, 0.075), (z - 0.02, z + 0.02)) for x in (-0.18, 0.18) for z in (-0.18, 0.18)))
    pole = foot + s.side * 0.42
    head = pole + UP * 2.32 + face * 0.1
    put(made, "steel", hardware.lathe(pole, UP, [0.03, 0.03, 0.0], [-0.5, 2.5, 2.51], 12), hardware.rod(pole + UP * 2.32, head, 0.014, 6))
    put(made, "orange", *framed(head, face, 0.34, 0.46, 0.022, 0.04))
    put(made, "mirror", bowed(head + face * 0.01, face, 0.34, 0.46, 0.02, 5))
    return made


CROSSER = [(-0.045, 0.485), (0.0, 0.5), (0.045, 0.485), (0.495, -0.42), (0.49, -0.47), (0.45, -0.5), (-0.45, -0.5), (-0.49, -0.47), (-0.495, -0.42)]
TRIANGLE = [(-0.09, 0.5), (0.09, 0.5), (0.5, -0.3), (0.5, -0.5), (-0.5, -0.5), (-0.5, -0.3)]


def crosslamp(foot, face, high, style="", over=2.4, wide=1.12, tall=1.0, deep=0.34):
    from .crossing import cut

    high = high or 7.5
    skin, look_of, shape = ("wayd_dark", "sign_crosswalk", CROSSER) if style == "walker" else ("steel", "wayd_crossing", TRIANGLE)
    if style == "walker":
        over, wide, tall = 3.3, 1.0, 1.0
    way = np.cross(UP, face)
    turn = np.linspace(0, np.pi / 2.4, 9)[:, None]
    bend = foot + UP * (high - 1.1) + way * 1.1 * (1 - np.cos(turn)) + UP * 1.1 * np.sin(turn)
    path = np.concatenate([[foot + UP * 1.2], bend, [foot + UP * (high + 0.25) + way * (over + 0.06)]])
    made = {skin: [hardware.lathe(foot, UP, [0.085, 0.085, 0.057], [-0.5, 1.15, 1.22], 18), hardware.block(foot + UP * 0.015, (way, UP, face), (0.36, 0.03, 0.36))]}
    put(made, skin, *(hardware.rod(a, b, 0.052, 12) for a, b in pairwise(path)), *(hardware.lathe(p - UP * 0.001, UP, [0.0, 0.052, 0.0], [-0.052, 0.0, 0.052], 10) for p in path[1:-1]))
    middle = foot + UP * (high + 0.25 + tall * 0.4) + way * (over + wide / 2)
    for look in (1, -1):
        put(made, look_of, cut(middle + face * look * deep / 2, face * look, shape, wide, tall))
    ring = np.array([*shape, shape[0]])
    for a, b in pairwise(ring):
        q = middle + np.array([p[0] * wide * way + p[1] * tall * UP + k * deep / 2 * face for p, k in ((a, -1), (b, -1), (b, 1), (a, 1))])
        out = hardware.unit((b[1] - a[1]) * tall * -way + (b[0] - a[0]) * wide * UP)
        put(made, skin, hardware.wound(q, np.array([[0, 0], [1, 0], [1, 0.3], [0, 0.3]]), np.tile(out, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    for x in (-0.27, 0.27):
        put(made, skin, hardware.block(middle + way * x * wide - UP * (tall / 2 + 0.035), (way, UP, face), (0.26, 0.07, deep * 0.8)))
        put(made, "lamp_glow", hardware.block(middle + way * x * wide - UP * (tall / 2 + 0.073), (way, UP, face), (0.2, 0.008, deep * 0.6)))
    return made


def pier(foot, face, wide, high):
    wide, high = wide or 2.2, high or 1.6
    s = Spot(foot, face)
    made = {"wall_aged": [hardware.block(s.at(0, high / 2 - 0.2), s.axes, (wide, high + 0.4, 0.32), uv=(0.1, 0.1), spread=0.8)]}
    put(made, "wall_concrete", *s.box((-wide / 2 - 0.05, wide / 2 + 0.05), (high, high + 0.07), (-0.21, 0.21), 0.015))
    boards = ((-wide / 2 + 0.16, 0.62, 0.42, 0.0), (-wide / 2 + 0.9, 0.5, 0.7, 0.5))
    for x, w, h, v in boards:
        y = high - 0.2
        put(made, "steel", s.plain((x - 0.01, x + w + 0.01), (y - h - 0.01, y + 0.01), (0.16, 0.176)))
        put(made, "sign_pier_notes", s.front((x, x + w), (y - h, y), 0.18, u=(v, v + 0.5)))
        put(made, "bolt", *(s.plain((p - 0.01, p + 0.01), (q - 0.01, q + 0.01), (0.18, 0.187)) for p in (x + 0.03, x + w - 0.03) for q in (y - 0.03, y - h + 0.03)))
    return made


def bluefence(foot, high):
    top = foot + UP * high
    made = {"paint_blue": [hardware.rod(a - UP * 0.5, b + UP * 0.02, 0.03, 10) for a, b in zip(foot, top, strict=True)]}
    put(made, "paint_blue", *(hardware.rod(a + UP * y, b + UP * y, 0.021, 8) for y in (0.1, high * 0.55, high) for a, b in pairwise(foot)))
    from .roadside import NET_TILE, curtain

    made["net_white"] = [curtain(foot + UP * 0.1, top, NET_TILE)]
    made["wall_concrete"] = [hardware.block((a + b) / 2 - UP * 0.1, level(a, b), (np.linalg.norm(b - a), 0.32, 0.12), spread=0.3) for a, b in pairwise(foot)]
    return made


def level(a, b):
    way = hardware.unit(b - a)
    out = hardware.unit(np.cross(way, UP))
    return way, np.cross(out, way), out


def railfence(foot, high):
    made = {}
    for p in foot:
        put(made, "wayd_timber", hardware.block(p + UP * (high - 0.5) / 2, (np.array([1.0, 0, 0]), UP, np.array([0, 0, 1.0])), (0.11, high + 0.5, 0.11), uv=(0.1, 0.1), spread=0.6))
        put(made, "wayd_timber", hardware.lathe(p + UP * high, UP, [0.078, 0.0], [0.0, 0.05], 4))
    for a, b in pairwise(foot):
        axes = level(a, b)
        put(made, "wayd_timber", *(hardware.block((a + b) / 2 + UP * y + axes[2] * 0.075, axes, (np.linalg.norm(b - a) + 0.05, 0.11, 0.04), uv=(0.05, 0.3 * k), spread=0.7) for k, y in enumerate((high * 0.28, high * 0.6, high * 0.9))))
    return made


def barrel(foot, face, deep, high, sides=22):
    a, b = foot[:2]
    low = min(a[1], b[1])
    a, b = a * [1, 0, 1] + UP * low, b * [1, 0, 1] + UP * low
    side = hardware.unit(b - a)
    out = hardware.unit(np.cross(side, UP))
    face = out if out @ face > 0 else -out
    half, middle = np.linalg.norm(b - a) / 2, (a + b) / 2
    eave = high * 0.68
    t = np.linspace(0, np.pi, sides + 1)
    ring = side * (np.cos(t)[:, None] * half) + UP * (eave + (high - eave) * np.sin(t)[:, None])
    out = hardware.unit(side * (np.cos(t)[:, None] / half) + UP * (np.sin(t)[:, None] / (high - eave)))
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    made = {}
    for grow, sense in ((0.06, 1), (0.0, -1)):
        front, back = middle + ring + out * grow + face * 0.3, middle + ring + out * grow - face * (deep + 0.3)
        p = np.stack([front, back], 1).reshape(-1, 3)
        uv = np.stack([np.stack([np.zeros(sides + 1), run / 2], 1), np.stack([np.full(sides + 1, (deep + 0.6) / 2), run / 2], 1)], 1).reshape(-1, 2)
        put(made, "wayd_rib", hardware.wound(p, uv, np.repeat(out, 2, 0) * sense, hardware.lattice(sides + 1, 2)))
    for at, look in ((0.0, face), (deep, -face)):
        edge = middle + ring - face * at
        p = np.concatenate([[middle - face * at - UP * 0.5], [middle + side * half - face * at - UP * 0.5], edge, [middle - side * half - face * at - UP * 0.5]])
        flat = (p - middle) @ np.stack([side, UP], 1)
        k = np.arange(1, len(p) - 1)
        put(made, "wayd_rib", hardware.wound(p, flat * [0.5, -0.5], np.tile(look, (len(p), 1)), np.c_[np.zeros(len(k), int), k, k + 1]))
    s = Spot(middle, face)
    for sense in (-1, 1):
        wall = Spot(middle + side * sense * half - face * deep / 2, side * sense)
        put(made, "wayd_rib", wall.front((-deep / 2, deep / 2), (-0.5, eave), 0.0, u=(0, deep / 2), v=(0, (eave + 0.5) / 2)))
    trim = middle + ring + face * 0.3
    put(made, "sash_dark", *(hardware.rod(p, q, 0.04, 6) for p, q in pairwise(trim)))
    door = min(half * 1.25, 4.6)
    tall = min(eave * 0.92, 3.3)
    put(made, "wayd_shutter", s.front((-door / 2, door / 2), (0.02, tall), 0.05, u=(0, door / 2), v=(0, tall / 2)))
    put(made, "steel", s.plain((-door / 2 - 0.1, door / 2 + 0.1), (tall, tall + 0.24), (0.0, 0.2)), *(s.plain((x - 0.05, x + 0.05), (-0.1, tall), (0.0, 0.1)) for x in (-door / 2, door / 2)))
    return made, [hardware.slab(p - UP, p + UP * 3) for p in (np.array([middle + side * half * i - face * m * deep for i, m in ((-1, 0), (1, 0), (1, 1), (-1, 1), (-1, 0))]),)]


def plates(foot, face, wide, high):
    wide = wide or 6.0
    side = min(0.95, wide / len(WARNING) * 0.86)
    s = Spot(foot, face)
    made = {}
    for k in range(len(WARNING)):
        x = (k - (len(WARNING) - 1) / 2) * wide / len(WARNING)
        put(made, "steel", *s.box((x - side / 2, x + side / 2), (high, high + side), (0.0, 0.05), 0.008))
        put(made, "sign_safety", s.front((x - side / 2 + 0.01, x + side / 2 - 0.01), (high + 0.01, high + side - 0.01), 0.056, u=(k / 5, (k + 1) / 5)))
    return made


def twinmirror(foot, face, high, radius=0.4):
    side = np.cross(UP, face)
    made = {"orange": [footing_post(foot, high + 0.62, 0.0445)], "wall_concrete": [footing(foot, 0.4, 0.14)]}
    beam = foot + UP * high
    put(made, "orange", hardware.rod(beam - side * 0.5, beam + side * 0.5, 0.026, 10))
    put(made, "steel", hardware.lathe(beam, UP, [0.045, 0.062, 0.062, 0.045], [-0.05, -0.05, 0.05, 0.05], 14))
    for sense in (-1, 1):
        axis = hardware.unit(turned(face, sense * SPREAD) - UP * 0.12)
        root = beam + side * sense * 0.5
        head = root + axis * 0.16
        got = hardware.mirror_head(head, axis, radius)
        put(made, "orange", got["orange"], hardware.rod(root, head - axis * 0.1, 0.026, 8))
        put(made, "mirror", got["mirror"])
    s = Spot(foot, face)
    put(made, "steel", s.plain((-0.11, 0.11), (high - 1.05, high - 0.42), (0.05, 0.062)))
    put(made, "sign_bothways", s.front((-0.105, 0.105), (high - 1.045, high - 0.425), 0.065))
    return made


def overhead(foot, face, high, wide=2.4, tall=2.3, reach=1.9):
    side = np.cross(UP, face)
    axes = (side, UP, face)
    made = {"steel": [hardware.lathe(foot, UP, [0.135, 0.13, 0.11, 0.0], [-0.6, 1.0, high + 0.05, high + 0.1], 20), hardware.block(foot + UP * 0.02, axes, (0.55, 0.04, 0.55))]}
    centre = foot + side * reach + UP * (high - tall / 2)
    for drop in (0.42, tall - 0.42):
        y = foot + UP * (high - drop)
        put(made, "steel", hardware.rod(y, y + side * (reach + wide * 0.42), 0.057, 12), hardware.lathe(y, UP, [0.12, 0.15, 0.15, 0.12], [-0.07, -0.07, 0.07, 0.07], 18))
        put(made, "steel", *(hardware.block(centre + side * x + UP * (tall / 2 - drop) + face * 0.075, axes, (0.07, 0.17, 0.06)) for x in (-wide * 0.3, wide * 0.3)))
    put(made, "steel", hardware.block(centre + face * 0.13, axes, (wide, tall, 0.05)))
    put(made, "steel", *(hardware.block(centre + side * x + face * 0.095, axes, (0.05, tall * 0.94, 0.03)) for x in (-wide * 0.42, 0.0, wide * 0.42)))
    put(made, "sign_route_kayakubo", Spot(centre, face).front((-wide / 2, wide / 2), (-tall / 2, tall / 2), 0.16))
    return made


def cable(tops, count, sag=0.011):
    out = []
    f = np.linspace(0, 1, 9)
    for a, b in pairwise(tops):
        long = np.linalg.norm(b - a)
        side = hardware.unit(np.cross(UP, b - a))
        for k in range(int(count)):
            shift, drop = 0.18 * (-1) ** k + 0.05 * (k // 2), 0.27 * k
            line = a + (b - a) * f[:, None] + side * shift - UP * (drop + 4 * long * sag * (1 + 0.12 * k) * f * (1 - f))[:, None]
            out += [hardware.rod(p, q, (0.03, 0.022, 0.026, 0.016)[k % 4], 5) for p, q in pairwise(line)]
    return {"wire": out}


def striped(foot, face, wide, high):
    s = [Spot(p, face) for p in foot]
    return {"sign_hazard": [part for t in s for part in [hardware.block(t.at(0, high / 2 - 0.1), t.axes, (wide or 0.16, high + 0.2, wide or 0.16), uv=(0.0, 0.0), spread=0.98)]]}


def pillar(foot, wide, high):
    return hardware.block(foot + UP * (high / 2 - 0.25), (np.array([1.0, 0, 0]), UP, np.array([0, 0, 1.0])), (wide, high + 0.5, wide))


def built(thing, foot, face):
    from .roadside import barrier

    kind, wide, high = thing.kind, thing.base, thing.high
    if kind == "cable":
        return cable(foot + UP * thing.points[:, 2:], wide or 4), []
    if kind == "plates":
        return plates(foot[0], face, wide, high), []
    if kind == "barrel":
        return barrel(foot, face, wide, high)
    if kind in LINES:
        return {"bluefence": bluefence, "railfence": railfence}[kind](foot, high), [barrier(foot, high=high)]
    if kind == "striped":
        return striped(foot, face, wide, high), [pillar(p, wide or 0.16, high) for p in foot]
    if kind == "pier":
        side = np.cross(UP, face) * (wide or 2.2) / 2
        return pier(foot[0], face, wide, high), [barrier(np.array([foot[0] - side, foot[0] + side]), high=high)]
    if kind == "bigmirror":
        return bigmirror(foot[0], face, wide, high), [pillar(foot[0], 0.14, high)]
    if kind == "overhead":
        return overhead(foot[0], face, high), [pillar(foot[0], 0.28, 3.0)]
    got = {"crosspillar": crosspillar, "crosslamp": crosslamp, "twinmirror": twinmirror}[kind](foot[0], face, high, *([thing.style] if kind == "crosslamp" else []))
    return got, [pillar(foot[0], 0.3 if kind == "crosspillar" else 0.16, 1.9)]


def pictures(picture, grain, size=512):
    rng = np.random.default_rng(907)

    def noise(*wide):
        a = gaussian_filter(rng.normal(size=(size, size)), wide, mode="wrap")
        return a / a.std()

    def coat(ink, shade, worn=0.05):
        return picture(np.clip(np.array(ink) * (shade * (1 + worn * noise(30, 9) + 0.02 * noise(1, 1)))[..., None], 0, 255))

    y, x = np.mgrid[0:size, 0:size] / size
    wave = 1 + 0.2 * np.sin(x * 2 * np.pi * 26)
    streak = 1 - 0.16 * np.clip(noise(70, 2) - 0.6, 0, 2)
    slats = 1 - 0.34 * ((y * 26) % 1 < 0.16) + 0.06 * np.sin(y * 2 * np.pi * 26)
    fibre = 1 + 0.14 * noise(1.2, 60) + 0.09 * noise(4, 90)
    return {
        "wayd_rib": coat((44, 88, 66), wave * streak),
        "wayd_shutter": coat((146, 152, 148), slats * streak),
        "wayd_timber": coat((98, 68, 46), fibre, 0.12),
        "wayd_yellow": coat((222, 172, 30), np.ones((size, size)), 0.05),
        "wayd_dark": coat((52, 48, 46), np.ones((size, size)), 0.06),
        "wayd_crossing": crossing_sign(),
    }


def walker_sign(size=512):
    image = Image.new("RGB", (size, size), (238, 240, 240))
    draw = ImageDraw.Draw(image)
    white = (240, 242, 242)
    ring = np.array([(x + 0.5, 0.5 - y) for x, y in CROSSER])
    middle = np.array([0.5, 0.64])
    at = lambda points: [(x * size, y * size) for x, y in points]
    draw.polygon(at(middle + (ring - middle) * 0.925), fill=(18, 84, 178))
    draw.rectangle([0.17 * size, 0.865 * size, 0.83 * size, 0.905 * size], fill=white)
    for x in (0.215, 0.665):
        draw.rectangle([x * size, 0.735 * size, (x + 0.12) * size, 0.775 * size], fill=white)

    def limb(points, thick):
        draw.line(at(points), fill=white, width=int(thick * size), joint="curve")
        for x, y in points:
            draw.ellipse([(x - thick / 2) * size, (y - thick / 2) * size, (x + thick / 2) * size, (y + thick / 2) * size], fill=white)

    draw.ellipse([0.462 * size, 0.225 * size, 0.542 * size, 0.315 * size], fill=white)
    draw.polygon(at([(0.44, 0.262), (0.468, 0.21), (0.536, 0.21), (0.565, 0.262)]), fill=white)
    draw.polygon(at([(0.45, 0.33), (0.55, 0.33), (0.558, 0.58), (0.452, 0.58)]), fill=white)
    limb([(0.462, 0.35), (0.40, 0.45), (0.365, 0.53)], 0.034)
    limb([(0.54, 0.35), (0.60, 0.44), (0.635, 0.50)], 0.034)
    limb([(0.482, 0.57), (0.455, 0.69), (0.385, 0.815), (0.355, 0.80)], 0.052)
    limb([(0.53, 0.57), (0.585, 0.685), (0.625, 0.82), (0.66, 0.822)], 0.052)
    return image


def crossing_sign(size=1024, shape=TRIANGLE):
    image = Image.new("RGB", (size, size), (222, 226, 230))
    draw = ImageDraw.Draw(image)
    white = (240, 242, 242)

    def at(points):
        return [(x * size, y * size) for x, y in points]

    ring = np.array([(x + 0.5, 0.5 - y) for x, y in shape])
    middle = np.array([0.5, 0.62])
    draw.polygon(at(middle + (ring - middle) * 0.95), fill=(22, 72, 160))
    draw.rectangle([0.09 * size, 0.885 * size, 0.91 * size, 0.915 * size], fill=white)
    for x in (0.115, 0.79):
        draw.rectangle([x * size, 0.77 * size, (x + 0.095) * size, 0.815 * size], fill=white)

    def limb(points, thick):
        draw.line(at(points), fill=white, width=int(thick * size), joint="curve")
        for x, y in points:
            r = thick / 2
            draw.ellipse([(x - r) * size, (y - r) * size, (x + r) * size, (y + r) * size], fill=white)

    draw.ellipse([0.365 * size, 0.425 * size, 0.435 * size, 0.495 * size], fill=white)
    draw.polygon(at([(0.352, 0.445), (0.375, 0.42), (0.38, 0.46)]), fill=white)
    draw.polygon(at([(0.385, 0.505), (0.42, 0.505), (0.462, 0.695), (0.335, 0.695)]), fill=white)
    limb([(0.388, 0.52), (0.335, 0.575), (0.30, 0.565)], 0.026)
    limb([(0.38, 0.69), (0.365, 0.77), (0.325, 0.835)], 0.032)
    limb([(0.42, 0.69), (0.432, 0.765), (0.455, 0.84), (0.478, 0.838)], 0.032)
    draw.ellipse([0.535 * size, 0.325 * size, 0.615 * size, 0.405 * size], fill=white)
    draw.polygon(at([(0.53, 0.362), (0.545, 0.325), (0.605, 0.325), (0.618, 0.362)]), fill=white)
    draw.polygon(at([(0.545, 0.42), (0.61, 0.42), (0.625, 0.64), (0.54, 0.64)]), fill=white)
    draw.rounded_rectangle([0.6 * size, 0.435 * size, 0.665 * size, 0.565 * size], 0.015 * size, fill=white)
    limb([(0.552, 0.44), (0.51, 0.53), (0.455, 0.565), (0.418, 0.525)], 0.03)
    limb([(0.565, 0.63), (0.55, 0.735), (0.51, 0.835), (0.488, 0.832)], 0.04)
    limb([(0.602, 0.63), (0.645, 0.73), (0.71, 0.805), (0.725, 0.79)], 0.04)
    return image


def boards(fitted, bold, black, narrow):
    out, white, blue, ink = {}, (240, 240, 234), (22, 78, 160), (44, 44, 46)
    crosser = Image.new("RGB", (256, 1024), (224, 176, 32))
    for k, letter in enumerate("歩行者横断"):
        fitted(crosser, black, letter, 128, 108 + k * 202, 186, ink, 210)
    out["crosser"] = crosser
    safety = Image.new("RGB", (1280, 256), white)
    for k, letter in enumerate(WARNING):
        if letter in "＋一":
            draw = ImageDraw.Draw(safety)
            if letter == "＋":
                draw.rectangle([k * 256 + 98, 34, k * 256 + 158, 222], fill=(16, 132, 78))
            draw.rectangle([k * 256 + 34, 98, k * 256 + 222, 158], fill=(16, 132, 78))
        else:
            fitted(safety, black, letter, k * 256 + 128, 128, 214, (16, 116, 70), 220)
    out["safety"] = safety
    both = Image.new("RGB", (256, 768), blue)
    ImageDraw.Draw(both).rectangle([8, 8, 247, 759], outline=white, width=7)
    for k, letter in enumerate("左右確認"):
        fitted(both, bold, letter, 128, 112 + k * 182, 158, white, 190)
    out["bothways"] = both
    notes = Image.new("RGB", (1024, 512), white)
    draw = ImageDraw.Draw(notes)
    draw.rectangle([0, 0, 511, 150], fill=(196, 44, 38))
    fitted(notes, black, "関係者以外", 256, 78, 88, white, 460)
    fitted(notes, black, "立入禁止", 256, 256, 116, (196, 44, 38), 470)
    fitted(notes, bold, "工場内 徐行", 256, 420, 74, ink, 440)
    draw.rectangle([520, 8, 1015, 503], outline=blue, width=8)
    fitted(notes, bold, "ご来場の方へ", 768, 82, 74, blue, 440)
    for k, line in enumerate(("受付は事務所です", "荷下ろしは係員の", "指示に従ってください", "場内は禁煙です")):
        fitted(notes, bold, line, 768, 186 + k * 84, 54, ink, 430)
    out["pier_notes"] = notes
    lot = Image.new("RGB", (1024, 457), white)
    draw = ImageDraw.Draw(lot)
    draw.rectangle([0, 0, 1024, 96], fill=(28, 128, 84))
    draw.rounded_rectangle([40, 136, 300, 420], 30, fill=blue)
    fitted(lot, black, "P", 170, 278, 250, white)
    fitted(lot, bold, "ご来院の方へ", 512, 48, 66, white, 700)
    fitted(lot, black, "医院駐車場", 662, 216, 128, (28, 128, 84), 640)
    fitted(lot, bold, "無断駐車はご遠慮ください", 662, 366, 62, ink, 640)
    out["clinic_lot"] = lot
    name = Image.new("RGB", (256, 931), white)
    ImageDraw.Draw(name).rectangle([10, 10, 245, 920], outline=blue, width=6)
    for k, letter in enumerate("資材工場入口"):
        fitted(name, black, letter, 128, 96 + k * 148, 136, blue, 190)
    out["yard_name"] = name
    out["route_kayakubo"] = junction(fitted, bold, narrow)
    return out


def junction(fitted, bold, narrow, size=1024):
    white, blue = (240, 242, 242), (16, 92, 186)
    image = Image.new("RGB", (size, size), blue)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([10, 10, size - 11, size - 11], 26, outline=white, width=9)
    fitted(image, bold, "かやくぼ", 300, 116, 120, white, 460)
    fitted(image, narrow, "Kayakubo", 300, 222, 80, white, 380)
    draw.polygon([(512, 286), (600, 420), (552, 420), (552, 960), (472, 960), (472, 420), (424, 420)], fill=white)
    draw.polygon([(552, 640), (820, 640), (820, 596), (950, 680), (820, 764), (820, 720), (552, 720)], fill=white)
    draw.polygon([(472, 640), (204, 640), (204, 596), (74, 680), (204, 764), (204, 720), (472, 720)], fill=white)
    for x, y, number, word, roman, at in ((512, 860, "31", "秋川街道", "Akigawa-kaido", (790, 340)), (770, 680, "184", "永田橋通り", "Nagatabashi-dori", (770, 850))):
        turn = np.radians(np.arange(6) * 60 + 30)
        draw.polygon([(x + 62 * np.cos(a), y + 62 * np.sin(a)) for a in turn], fill=blue, outline=white, width=6)
        fitted(image, narrow, number, x, y, 62, white, 84)
        fitted(image, bold, word, at[0], at[1], 84, white, 380)
        fitted(image, narrow, roman, at[0], at[1] + 84, 52, white, 380)
    return image


