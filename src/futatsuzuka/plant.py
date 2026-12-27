import itertools

import numpy as np
from PIL import Image, ImageDraw

from . import hardware
from .hardware import UP

RADIUS = 1.45
RISE = 2.6
CONE = 1.9
SHEET = 1.2
CROWN = 1.05
SIZE = 1024


def skinned(foot, radius, reach, wide):
    p, uv, n, t = hardware.lathe(foot, UP, radius, reach, 28)
    return p, np.c_[uv[:, 0] * wide, (reach[-1] - (p[:, 1] - foot[1])) / 6.0], n, t


def silo(foot, high, face):
    made = {"plant_rust": [skinned(foot, [0.3, RADIUS, RADIUS, RADIUS * 0.3, 0.0], [RISE - CONE, RISE, high, high + 0.5, high + 0.55], 3)]}
    steel = made.setdefault("steel", [])
    for y in np.arange(RISE, high + 0.01, SHEET * 2):
        made["plant_rust"].append(skinned(foot, [RADIUS, RADIUS + 0.05, RADIUS + 0.05, RADIUS], [y - 0.05, y - 0.05, y + 0.05, y + 0.05], 3))
    spokes = [np.array([np.cos(a), 0, np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 13)[:-1]]
    for way in spokes[::3]:
        made["plant_rust"].append(hardware.rod(foot + way * RADIUS * 0.94 - UP * 0.4, foot + way * RADIUS * 0.94 + UP * (RISE + 0.3), 0.11, 8))
    for y in (0.55, CROWN):
        steel += [hardware.rod(foot + a * RADIUS + UP * (high + y), foot + b * RADIUS + UP * (high + y), 0.022) for a, b in zip(spokes, np.roll(spokes, -1, 0))]
    steel += [hardware.rod(foot + a * RADIUS + UP * high, foot + a * RADIUS + UP * (high + CROWN), 0.022) for a in spokes]
    side = np.cross(UP, face)
    near = foot + face * (RADIUS + 0.22)
    steel += [hardware.rod(near + side * k + UP * 0.3, near + side * k + UP * (high + CROWN), 0.025) for k in (-0.22, 0.22)]
    steel += [hardware.rod(near - side * 0.22 + UP * y, near + side * 0.22 + UP * y, 0.013, 5) for y in np.arange(0.6, high + 0.9, 0.3)]
    around = [face * 0.42 * np.sin(a) + side * 0.36 * np.cos(a) for a in np.linspace(0, np.pi, 7)]
    for y in np.arange(2.4, high + 0.9, 0.9):
        steel += [hardware.rod(near + a + UP * y, near + b + UP * y, 0.012, 5) for a, b in itertools.pairwise(around)]
    steel += [hardware.rod(near + a + UP * 2.4, near + a + UP * (high + 0.8), 0.012, 5) for a in around[1:-1:2]]
    return made


def topped(foot, high, side):
    a, b = foot + UP * high, foot + UP * (high + 2.6)
    made = {"steel": [], "pipe_sky": [], "plant_rust": []}
    corners = [a + side * i + np.cross(UP, side) * j for i, j in ((-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8))]
    for y in (0.9, 1.8, 2.6):
        made["steel"] += [hardware.rod(p + UP * y, q + UP * y, 0.04) for p, q in zip(corners, corners[1:] + corners[:1])]
    made["steel"] += [hardware.rod(p, p + UP * 2.6, 0.05) for p in corners]
    made["steel"] += [hardware.rod(p + UP * 0.9, q + UP * 1.8, 0.025) for p, q in zip(corners, corners[1:] + corners[:1])]
    made["pipe_sky"].append(hardware.lathe(a + UP * 0.4, UP, [0.0, 0.55, 0.55, 0.0], [0, 0, 1.5, 1.75], 20))
    made["plant_rust"].append(hardware.rod(a + side * 1.1 - UP * (high - 1.0), a + side * 1.1 + UP * 2.2, 0.09, 10))
    made["steel"].append(hardware.rod(b, b + UP * 1.4, 0.02, 5))
    return made


def conveyor(a, b, paint):
    way = hardware.unit(b - a)
    side = hardware.unit(np.cross(UP, way))
    rise = np.cross(way, side)
    long = np.linalg.norm(b - a)
    made = {paint: [], "steel": [], "plant_rust": []}
    made[paint].append(hardware.block((a + b) / 2, (side, rise, way), (0.75, 0.12, long)))
    for k in (-0.4, 0.4):
        made[paint] += [hardware.rod(a + side * k + rise * y, b + side * k + rise * y, 0.05) for y in (-0.35, 0.35)]
        count = round(long / 1.4)
        for i in range(count):
            p, q = a + (b - a) * i / count, a + (b - a) * (i + 1) / count
            made[paint] += [hardware.rod(p + side * k - rise * 0.35, q + side * k + rise * 0.35, 0.025, 5), hardware.rod(p + side * k - rise * 0.35, p + side * k + rise * 0.35, 0.025, 5)]
    return made


def legs(a, b, ground, side, wide):
    out = []
    for t in (0.22, 0.5, 0.78):
        top = a + (b - a) * t - UP * 0.4
        foot = top * [1, 0, 1] + UP * (ground - 0.3)
        out += [hardware.rod(foot + side * k * 1.25, top + side * k, 0.08, 8) for k in (-wide, wide)]
        for u in np.arange(0.15, 0.95, 0.4):
            p, q = foot + (top - foot) * u, foot + (top - foot) * min(u + 0.4, 1)
            out += [hardware.rod(p - side * wide * (1.25 - 0.25 * u), q + side * wide, 0.035, 5), hardware.rod(p + side * wide * (1.25 - 0.25 * u), p - side * wide * (1.25 - 0.25 * u), 0.035, 5)]
    return out


def built(thing, foot, face):
    made, hits = {}, []

    def put(parts):
        for name, pieces in parts.items():
            made.setdefault(name, []).extend(pieces)

    tall, short = thing.high, thing.high * 0.93
    side = np.cross(UP, face)
    put(silo(foot[0], tall, face))
    put(silo(foot[1], short, face))
    put(topped(foot[0], tall + 0.4, side))
    for y in (tall * 0.55, short):
        made["steel"].append(hardware.block((foot[0] + foot[1]) / 2 + UP * y, (hardware.unit(foot[1] - foot[0]), UP, np.cross(UP, hardware.unit(foot[1] - foot[0]))), (np.linalg.norm(foot[1] - foot[0]), 0.08, 0.8)))
    ends = []
    for k, paint in ((2, "case_white"), (4, "pipe_sky")):
        a, b = foot[k] + UP * 9.6, foot[k + 1] + UP * 4.6
        put(conveyor(a, b, paint))
        ends.append((a, b))
    a, b = (ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2
    across = hardware.unit(np.cross(UP, b - a))
    stilts = legs(a, b, min(foot[2:, 1]), across, 1.1)
    made["plant_rust"] += stilts
    hits += stilts
    for spot in foot[:2]:
        ring = np.array([spot + RADIUS * np.array([np.cos(t), 0, np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 9)])
        hits.append(hardware.slab(ring - UP * 0.5, ring + UP * 3.0))
    return made, hits


def workshop(front, wide, deep, face, high, seed=7):
    rng = np.random.default_rng(seed)
    side = np.cross(UP, face)
    axes = (side, UP, face)
    made = {name: [] for name in ("steel", "roof_tin_blue", "sash_dark", "wall_zinc", "gas_tyre", "porch_brown", "paint_blue", "case_white", "band_orange", "pipe_green")}

    def box(name, x, y, z, size):
        made[name].append(hardware.block(front + side * x + UP * y - face * z, axes, size))

    for z in (0.12, deep / 2, deep - 0.12):
        for x in (-wide / 2 + 0.1, wide / 2 - 0.1):
            box("steel", x, high / 2 - 0.15, z, (0.15, high + 0.1, 0.15))
        box("steel", 0, high - 0.2, z, (wide, 0.24, 0.12))
    for x in np.linspace(-wide / 2 + 0.1, wide / 2 - 0.1, 5):
        box("steel", x, high - 0.05, deep / 2, (0.06, 0.08, deep))
    box("roof_tin_blue", 0, high + 0.04, deep / 2 - 0.15, (wide + 0.3, 0.05, deep + 0.7))
    box("sash_dark", 0, high - 0.03, -0.24, (wide + 0.34, 0.3, 0.04))
    box("wall_zinc", 0, high / 2, deep - 0.02, (wide, high, 0.04))
    for x, turn in ((-wide / 2 + 0.55, 1), (wide / 2 - 0.55, -1)):
        long = deep * 0.62
        middle = deep - long / 2 - 0.4
        for y in (0.12, 0.85, 1.55, 2.2):
            box("steel", x, y, middle, (0.6, 0.035, long))
        for z in np.linspace(middle - long / 2, middle + long / 2, 4):
            for dx in (-0.29, 0.29):
                box("steel", x + dx, 1.1, z, (0.04, 2.24, 0.04))
        for y in (0.14, 0.87, 1.57):
            z = middle - long / 2 + 0.3
            while z < middle + long / 2 - 0.3:
                size = (rng.uniform(0.3, 0.5), rng.uniform(0.18, 0.5), rng.uniform(0.25, 0.55))
                box(str(rng.choice(["porch_brown", "porch_brown", "case_white", "paint_blue", "band_orange", "sash_dark"])), x + turn * rng.uniform(-0.05, 0.05), y + size[1] / 2 + 0.005, z + size[2] / 2, size)
                z += size[2] + rng.uniform(0.04, 0.3)
    for x, z, count in ((-wide / 2 + 0.55, 1.3, 5), (-wide / 2 + 0.6, 2.05, 3), (wide / 2 - 0.55, 1.2, 4)):
        for k in range(count):
            at = front + side * (x + rng.uniform(-0.03, 0.03)) + UP * k * 0.2 - face * z
            made["gas_tyre"].append(hardware.lathe(at, UP, [0.18, 0.27, 0.305, 0.305, 0.27, 0.18, 0.18], [0.02, 0.005, 0.04, 0.16, 0.195, 0.18, 0.02], 24))
    for x, name in ((wide / 2 - 0.6, "pipe_green"), (wide / 2 - 1.25, "paint_blue")):
        made[name].append(hardware.lathe(front + side * x - face * 2.1, UP, [0.0, 0.29, 0.29, 0.3, 0.3, 0.29, 0.29, 0.3, 0.3, 0.29, 0.29, 0.0], [0.0, 0.0, 0.28, 0.29, 0.31, 0.32, 0.56, 0.57, 0.59, 0.6, 0.86, 0.86], 24))
    box("band_orange", -wide / 2 + 1.6, 0.5, deep - 0.75, (0.75, 0.9, 0.5))
    for y in (0.2, 0.42, 0.64, 0.84):
        box("sash_dark", -wide / 2 + 1.6, y, deep - 1.01, (0.68, 0.02, 0.02))
    return made


def namestone(foot, face, high, wide=3.7, deep=0.6):
    side = np.cross(UP, face)
    ring = np.array([[-0.5, -0.3], [0.5, -0.3], [0.505, 0.35], [0.47, 0.72], [0.4, 0.86], [0.27, 0.9], [0.1, 0.985], [-0.12, 1.0], [-0.3, 0.95], [-0.42, 0.93], [-0.485, 0.8], [-0.51, 0.4]]) * [wide, high]
    rng = np.random.default_rng(5)
    t = np.linspace(0, len(ring), 97)[:-1]
    k, f = t.astype(int), (t % 1)[:, None]
    p = ring[k] * (1 - f) + ring[(k + 1) % len(ring)] * f
    p[p[:, 1] > 0] += rng.normal(0, 0.012, (int((p[:, 1] > 0).sum()), 2))
    middle = np.array([0.0, high * 0.45])
    inner = p + (middle - p) / np.linalg.norm(middle - p, axis=1)[:, None] * 0.06

    def at(q, z):
        return foot + np.outer(q[:, 0], side) + np.outer(q[:, 1], UP) + face * z

    def fan(q, z, way, name_uv):
        pts = np.r_[at(q, z), at(middle[None], z)]
        uv = np.r_[q, middle[None]]
        uv = np.c_[uv[:, 0] / wide + 0.5, 1 - uv[:, 1] / high] if name_uv else uv / 1.5
        i = np.arange(len(q))
        tri = np.c_[i, (i + 1) % len(q), np.full(len(q), len(q))]
        return hardware.wound(pts, uv, np.tile(way, (len(pts), 1)), tri)

    def band(a, za, b, zb, lean):
        i = np.arange(len(p))
        j = (i + 1) % len(p)
        out = hardware.unit(p - middle)
        n = np.r_[out, out] @ np.stack([side, UP]) + face * lean
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        uv = np.c_[np.r_[run, run], np.r_[np.zeros(len(p)), np.full(len(p), max(abs(za - zb), 0.06))]] / 1.5
        return hardware.wound(np.r_[at(a, za), at(b, zb)], uv, hardware.unit(n), np.r_[np.c_[i, j, j + len(p)], np.c_[i, j + len(p), i + len(p)]])

    front, back = deep / 2, -deep / 2
    return {
        "sign_name_stone": [fan(inner, front, face, True)],
        "grave": [fan(inner, back, -face, False), band(p, front - 0.05, inner, front, 1.0), band(p, back + 0.05, p, front - 0.05, 0.0), band(p, back + 0.05, inner, back, -1.0)],
    }


def booth(foot, face, wide=0.92, high=2.25):
    side = np.cross(UP, face)
    axes = (side, UP, face)
    made = {"sash_dark": [], "wall_concrete": [], "pipe_green": [], "case_white": []}

    def bar(x, y, z, size, name="sash_dark"):
        made[name].append(hardware.block(foot + side * x + UP * y + face * z, axes, size))

    half = wide / 2
    bar(0, -0.12, 0, (wide + 0.16, 0.4, wide + 0.16), "wall_concrete")
    bar(0, high - 0.07, 0, (wide + 0.12, 0.14, wide + 0.12))
    bar(0, high - 0.16, 0, (wide - 0.2, 0.03, wide - 0.2), "case_white")
    for x in (-half, half):
        for z in (-half, half):
            bar(x, 0.08 + (high - 0.15) / 2, z, (0.06, high - 0.15, 0.06))
    for y, tall in ((0.14, 0.12), (0.95, 0.05), (high - 0.2, 0.12)):
        for x in (-half, half):
            bar(x, y, 0, (0.04, tall, wide - 0.06))
        bar(0, y, -half, (wide - 0.06, tall, 0.04))
        bar(0, y, half, (wide - 0.06, tall, 0.04))
    bar(0, 0.08 + (high - 0.3) / 2, half, (0.05, high - 0.3, 0.04))
    bar(0, 0.72, -half + 0.2, (wide - 0.16, 0.04, 0.34), "case_white")
    bar(0.05, 1.2, -half + 0.16, (0.34, 0.5, 0.2), "pipe_green")
    bar(-0.2, 1.22, -half + 0.22, (0.06, 0.24, 0.08))
    return made


def hollow(a, b, radius, thick, sides=16):
    way = b - a
    long = np.linalg.norm(way)
    points, uv, normals, faces = hardware.rod(a, b, radius - thick, sides)
    ends = [hardware.lathe(at, look, [radius, radius - thick], [0.0, 0.0], sides, u=(0.0, 0.3), v=[0.0, thick / long]) for at, look in ((a, -way), (b, way))]
    return [hardware.rod(a, b, radius, sides), (points, uv, -normals, faces[:, ::-1]), *ends]


def stock(foot, wide, high, style):
    a, b = foot
    way = hardware.unit((b - a) * [1, 0, 1])
    across = np.cross(way, UP)
    level = max(a[1], b[1])
    long = np.hypot(*(b - a)[[0, 2]])
    a, b = (np.array([p[0], level, p[2]]) for p in (a, b))
    if style == "pipes":
        thick = high / 2.8
        rolls = []
        for row in range(3):
            count = int(wide / (2 * thick * 0.5)) - row
            reach = thick * 0.5
            for k in range(count):
                off = across * ((k - (count - 1) / 2) * 2 * reach) + UP * (reach + 0.08 + row * reach * 1.74)
                skew = way * (0.12 * ((k * 7 + row * 3) % 5 - 2))
                rolls += hollow(a + off + skew, b + off + skew, reach * 0.98, reach * 0.14)
        beds = [hardware.block(a + (b - a) * f + UP * 0.0, (across, UP, way), (wide, 0.16, 0.1), uv=(0.5, 0.5), spread=0.3) for f in (0.15, 0.5, 0.85)]
        return {"sash_dark": rolls, "wall_concrete": beds}
    count = max(int(long / 1.9), 1)
    made = {"case_white": [], "steel": []}
    for k in range(count):
        middle = a + (b - a) * (k + 0.5) / count
        tall = high * (0.7 + 0.3 * ((k * 5) % 3) / 2)
        for y in np.arange(0.12, tall, 0.14):
            made["case_white"].append(hardware.block(middle + UP * y + across * 0.03 * ((int(y * 50) + k) % 3 - 1), (way, UP, across), (long / count - 0.25, 0.05, wide)))
        for x in (-0.35, 0.35):
            for z in (-0.4, 0.4):
                made["steel"].append(hardware.block(middle + way * x * long / count + across * z * wide + UP * tall / 2, (way, UP, across), (0.06, tall, 0.06)))
    return made


def vending(foot, face, wide=1.0, high=1.83, deep=0.72):
    side = np.cross(UP, face)
    axes = (side, UP, face)
    made = {"band_orange": [], "steel": [], "vend_front": []}
    made["vend_body"] = [hardware.block(foot + UP * (0.06 + high / 2), axes, (wide, high, deep), uv=(0.5, 0.5), spread=0.3)]
    made["wall_concrete"] = [hardware.block(foot + UP * -0.05, axes, (wide + 0.12, 0.2, deep + 0.1), uv=(0.5, 0.5), spread=0.1)]
    del made["band_orange"], made["steel"]
    at = foot + UP * 0.06 + face * (deep / 2 + 0.012)
    corners = np.array([at + side * x + UP * y for x, y in ((-wide / 2, 0.02), (wide / 2, 0.02), (wide / 2, high - 0.02), (-wide / 2, high - 0.02))])
    made["vend_front"].append(hardware.wound(corners, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(face, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return made


def front(size=(512, 1024)):
    rng = np.random.default_rng(19)
    red, image = (196, 30, 36), Image.new("RGB", size, (196, 30, 36))
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle([26, 40, 486, 560], 14, fill=(236, 240, 240), outline=(120, 20, 26), width=6)
    inks = [(52, 110, 62), (40, 74, 140), (214, 150, 40), (120, 70, 40), (226, 226, 220), (60, 60, 66), (190, 60, 50), (96, 160, 190)]
    for row in range(3):
        floor = 196 + row * 168
        pen.rectangle([34, floor, 478, floor + 24], fill=(60, 64, 70))
        for k in range(10):
            x, tall = 44 + k * 43.5, int(rng.integers(84, 124))
            ink = inks[int(rng.integers(len(inks)))]
            pen.rounded_rectangle([x, floor - tall, x + 32, floor], 7, fill=ink)
            pen.rectangle([x + 4, floor - tall * 0.62, x + 28, floor - tall * 0.3], fill=tuple(int(c * 0.5 + 118) for c in ink))
            pen.rectangle([x + 11, floor - tall - 9, x + 21, floor - tall + 2], fill=(236, 236, 236))
            pen.rectangle([x + 4, floor + 8, x + 28, floor + 17], fill=(70, 160, 210))
    pen.rounded_rectangle([40, 590, 300, 700], 10, fill=(232, 232, 228))
    pen.rounded_rectangle([330, 590, 470, 780], 10, fill=(52, 54, 60))
    pen.rectangle([352, 612, 448, 648], fill=(26, 60, 40))
    pen.rectangle([388, 672, 412, 732], fill=(150, 152, 156))
    pen.rounded_rectangle([40, 812, 472, 936], 12, fill=(34, 34, 38), outline=(110, 18, 22), width=5)
    pen.rectangle([0, 980, 512, 1024], fill=(70, 70, 74))
    pen.line([(6, 0), (6, 980)], fill=tuple(int(c * 0.6) for c in red), width=5)
    return image


def pictures(picture, grain):
    rng = np.random.default_rng(83)
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)

    def cloud(tall, wide):
        small = rng.standard_normal((SIZE // tall, SIZE // wide)).astype(np.float32)
        big = np.asarray(Image.fromarray(np.pad(small, 1, mode="wrap")).resize((SIZE + 2 * SIZE // small.shape[1], SIZE + 2 * SIZE // small.shape[0]), Image.BICUBIC))
        return big[SIZE // small.shape[0] :, SIZE // small.shape[1] :][:SIZE, :SIZE]

    run = 0.75 * cloud(256, 16) + 0.55 * cloud(128, 32) + 0.45 * cloud(64, 64)
    seam = np.minimum(y % (SIZE / 5), SIZE / 5 - y % (SIZE / 5))
    deep = np.clip(0.62 + 0.42 * run + 0.25 * np.exp(-seam / 22), 0, 1)[..., None]
    old = np.array([176, 170, 156]) * (0.95 + 0.06 * cloud(32, 32))[..., None]
    rust = np.array([138, 82, 46]) * (0.92 + 0.13 * cloud(16, 8) + 0.1 * cloud(64, 16))[..., None]
    dark = np.clip(0.9 * cloud(128, 16) - 0.7, 0, 0.75)[..., None]
    face = old * (1 - deep) + rust * deep
    face = face * (1 - dark) + np.array([70, 42, 28]) * dark
    face *= np.where(seam < 2, 0.6, 1.0)[..., None]
    face *= np.where((np.hypot((x % 32) - 16, seam - 9) < 2.6), 0.72, 1.0)[..., None]
    return {"plant_rust": picture(np.clip(face, 0, 255)), "vend_front": front(), "vend_body": picture(np.array([188, 32, 38]) * (0.95 + 0.04 * cloud(32, 32))[..., None])}
