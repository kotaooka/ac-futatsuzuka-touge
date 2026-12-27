import itertools

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from . import hardware, premises, roadside, shop
from .hardware import UP

KINDS = ("boxsign", "clipped", "carport", "atm", "shutters", "shopfront", "civic")
SUNK = 0.5
METRE = (3.0, 3.0)
PLAIN = (0.5, 0.5)
STEP = 0.4
LEAF = {"": ("hedge", "spray"), "azalea": ("azalea", "spray_azalea")}
SHAPE = np.array([[0.02, -0.4], [0.0, 0.05], [-0.01, 0.45], [0.02, 0.8], [0.1, 0.96], [0.28, 1.0], [0.5, 1.02], [0.72, 1.0], [0.9, 0.96], [0.98, 0.8], [1.01, 0.45], [1.0, 0.05], [0.98, -0.4]])


def put(made, name, *parts):
    made.setdefault(name, []).extend(parts)


def flat(way):
    return hardware.unit(way * [1, 0, 1])


def front_of(a, b, face, level=None):
    level = min(a[1], b[1]) if level is None else level
    a, b = a * [1, 0, 1] + UP * level, b * [1, 0, 1] + UP * level
    inward = np.cross(UP, flat(b - a))
    inward = -inward if inward @ face > 0 else inward
    front = shop.Front(np.array([a, b, b + inward, a + inward]), level)
    front.axes = front.way, UP, front.out
    return front


def sides(ring):
    middle = ring.mean(0)
    return [front_of(a, b, (a + b) / 2 - middle) for a, b in itertools.pairwise([*ring, ring[0]])]


def card(centre, face, wide, high):
    right = np.cross(UP, face)
    q = centre + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([right * wide / 2, UP * high / 2])
    return hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(face, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]))


def boxsign(foot, low, high, face, wide=1.15):
    made = {}
    ways = [face, np.cross(UP, face), -np.cross(UP, face), -face]
    half = wide / 2
    for way, name in zip(ways, ("up", "right", "left"), strict=False):
        put(made, f"sign_gate_{name}", card(foot + way * (half + 0.006) + UP * (low + high / 2), way, wide - 0.07, high - 0.07))
    for way in ways:
        right = np.cross(UP, way)
        put(made, "steel", hardware.block(foot + way * (half - 0.02) + UP * (low + high / 2), (right, UP, way), (wide - 0.04, high, 0.03)))
        for y in (low + 0.018, low + high - 0.018):
            put(made, "steel", hardware.block(foot + way * half + UP * y, (right, UP, way), (wide + 0.02, 0.036, 0.04)))
    for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        corner = foot + (ways[1] * i + face * j) * (half - 0.005)
        put(made, "sash_dark", hardware.block(corner + UP * (low + high - 0.6) / 2, (ways[1], UP, face), (0.075, low + high + 0.6, 0.075)))
        put(made, "wall_concrete", hardware.block(corner - UP * 0.02, (ways[1], UP, face), (0.22, 0.12, 0.22), uv=PLAIN, spread=0.05))
    return made, [hardware.block(foot + UP * (low + high) / 2, (ways[1], UP, face), (wide, low + high + 0.5, wide))]


def dense(foot, step=STEP):
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot * [1, 0, 1], axis=0), axis=1))]
    at = np.linspace(0, run[-1], max(round(run[-1] / step), 3) + 1)
    return np.stack([gaussian_filter1d(np.interp(at, run, foot[:, k]), 1.2, mode="nearest") if k == 1 else np.interp(at, run, foot[:, k]) for k in range(3)], -1), at


def clipped(foot, wide, high, style=""):
    leaf, _, more = style.partition("+")
    body, spray = LEAF["azalea" if leaf == "azalea" else ""]
    line, run = dense(foot)
    way = hardware.unit(np.gradient(line, axis=0) * [1, 0, 1])
    side = np.cross(UP, way)
    rng = np.random.default_rng(int(abs(line[0, 0] * 31 + line[0, 2] * 17)))
    taper = np.clip(np.minimum(run, run[-1] - run) / 0.35, 0, 1) ** 0.5 * 0.22 + 0.78
    rough = gaussian_filter1d(rng.normal(size=(len(line), len(SHAPE), 2)), 0.9, axis=0) * 0.028
    bed = 0.12 if more == "bed" else 0.0
    p = np.stack([line + side * ((f - 0.5) * wide * taper + rough[:, k, 0])[:, None] + UP * (np.where(h > 0, bed + h * high * taper + rough[:, k, 1], h))[:, None] for k, (f, h) in enumerate(SHAPE)], 1)
    around = np.r_[0, np.cumsum(np.hypot(np.diff(SHAPE[:, 0]) * wide, np.diff(SHAPE[:, 1]) * high))]
    uv = np.stack(np.broadcast_arrays(run[:, None], around[None]), -1)
    normal = hardware.unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    normal *= np.sign((normal * (p - p[:, [0, -1]].mean(1, keepdims=True) - UP * 0.6)).sum(-1).mean())
    parts = [hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2]))]
    for i, turn in ((0, -1), (-1, 1)):
        k = np.arange(1, len(SHAPE) - 1)
        parts.append(hardware.wound(p[i], np.c_[around, p[i, :, 1] - line[i, 1]], np.tile(way[i] * turn, (len(SHAPE), 1)), np.c_[np.zeros(len(k), int), k, k + 1]))
    made = {body: parts, spray: [roadside.leaves(p, normal, rng)]}
    if bed:
        every = np.linspace(0, len(line) - 1, max(round(run[-1] / 2.0), 1) + 1).round().astype(int)
        for i, j in itertools.pairwise(every):
            for k in (-1, 1):
                a, b = (line[n] + side[n] * k * (wide / 2 + 0.16) for n in (i, j))
                along = b - a
                put(made, "bed_block", hardware.block((a + b) / 2 - UP * 0.1, (hardware.unit(along), hardware.unit(np.cross(np.cross(along, UP), along)), hardware.unit(np.cross(along, UP))), (np.linalg.norm(along) - 0.01, 0.5, 0.12), uv=PLAIN, spread=0.2))
        for n, turn in ((0, -1), (-1, 1)):
            put(made, "bed_block", hardware.block(line[n] + way[n] * turn * 0.14 - UP * 0.1, (side[n], UP, way[n]), (wide + 0.44, 0.5, 0.12), uv=PLAIN, spread=0.2))
        soil = line[[0, -1]]
        put(made, "soil", hardware.wound(np.array([soil[0] - side[0] * (wide / 2 + 0.12), soil[0] + side[0] * (wide / 2 + 0.12), soil[1] + side[-1] * (wide / 2 + 0.12), soil[1] - side[-1] * (wide / 2 + 0.12)]) + UP * 0.1, np.array([[0, 0], [1, 0], [1, run[-1]], [0, run[-1]]]) / 2, np.tile(UP, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return made, [roadside.barrier(line, high=high)]


def carport(a, b, deep, high, face, style=""):
    made, f = {}, front_of(a, b, face)
    frame, sheet = ("trim_white", "store_pale") if style == "white" else ("sash_dark", "sash_dark")
    rise = 0.22
    lift = lambda z: high - rise * -z / deep
    out = 0.35
    for z in (-0.35, -deep + 0.35):
        for x in (0.12, f.long - 0.12):
            put(made, frame, hardware.block(f.at(x, (lift(z) - SUNK) / 2, z), f.axes, (0.13, lift(z) + SUNK, 0.13)))
            put(made, "wall_concrete", hardware.block(f.at(x, 0.0, z), f.axes, (0.34, 0.1, 0.34), uv=PLAIN, spread=0.05))
        put(made, frame, hardware.block(f.at(f.long / 2, lift(z) - 0.09, z), f.axes, (f.long, 0.18, 0.1)))
    lean = hardware.unit(f.at(0, lift(0), 0) - f.at(0, lift(-deep), -deep))
    up = hardware.unit(np.cross(lean, f.axes[0]))
    up = up if up[1] > 0 else -up
    middle = f.at(f.long / 2, high - rise / 2 + 0.05, -deep / 2)
    put(made, sheet, hardware.block(middle, (f.axes[0], up, lean), (f.long + 0.3, 0.05, deep + 2 * out)))
    for x in np.linspace(0.0, f.long, max(round(f.long / 0.9), 2) + 1):
        put(made, frame, hardware.block(middle + f.axes[0] * (x - f.long / 2) - up * 0.055, (f.axes[0], up, lean), (0.05, 0.06, deep + 2 * out - 0.05)))
    for k in (-1, 1):
        put(made, frame, hardware.block(middle + f.axes[0] * k * (f.long / 2 + 0.17), (f.axes[0], up, lean), (0.05, 0.2, deep + 2 * out + 0.04)))
        put(made, frame, hardware.block(middle + lean * k * (deep / 2 + out + 0.02), (f.axes[0], up, lean), (f.long + 0.38, 0.2, 0.05)))
    x = f.long - 0.25
    put(made, frame, hardware.rod(f.at(x, 0.05, -deep + 0.2), f.at(x, lift(-deep), -deep + 0.2), 0.035, 8))
    hits = [hardware.block(f.at(x, 1.0, z), f.axes, (0.2, 3.0, 0.2)) for x in (0.12, f.long - 0.12) for z in (-0.35, -deep + 0.35)]
    return made, hits


def ring_of(f, deep):
    return np.array([f.at(0, 0, 0), f.at(f.long, 0, 0), f.at(f.long, 0, -deep), f.at(0, 0, -deep)])


def atm(a, b, deep, high, face):
    made, f = {}, front_of(a, b, face)
    band = 0.55
    top = high - band
    put(made, "wall_concrete", hardware.block(f.at(f.long / 2, -0.17, -deep / 2 + 0.25), f.axes, (f.long + 0.3, 0.6, deep + 0.7), uv=PLAIN, spread=0.4))
    faces = sides(ring_of(f, deep))
    for k, side in enumerate(faces):
        door = (side.long * 0.36, side.long - 0.25, 0.14, 2.05) if k == 0 else None
        put(made, "store_white", *premises.pierced(side, top, [door] if door else [], METRE))
        put(made, "gate_blue", side.box((-0.06, side.long + 0.06), (top, high), (-0.02, 0.07)))
        put(made, "trim_white", side.box((-0.08, side.long + 0.08), (high, high + 0.05), (-0.05, 0.1)))
        if door:
            premises.glazing(side, made, door[:2], door[2:], 3, "store_glass", 0.0, 1)
            put(made, "sign_atm_name", side.pane((0.5, 0.5 + (high - top) * 4 * 0.86), (top + 0.04, high - 0.04), 0.078, uv=[[0, 1], [1, 1], [1, 0], [0, 0]]))
        if k in (0, 1, 3):
            x = side.long * (0.19 if k == 0 else 0.5)
            put(made, "sign_atm_tall", side.pane((x - 0.32, x + 0.32), (0.45, 1.95), 0.02, uv=[[0, 1], [1, 1], [1, 0], [0, 0]]))
    put(made, "store_pale", hardware.block(f.at(f.long / 2, high - 0.03, -deep / 2), f.axes, (f.long, 0.05, deep)))
    put(made, "shop_light", hardware.block(f.at(f.long * 0.64, top - 0.04, 0.4), f.axes, (f.long * 0.5, 0.05, 0.12)))
    put(made, "store_white", hardware.block(f.at(f.long * 0.64, top + 0.02, 0.35), f.axes, (f.long * 0.66, 0.07, 0.72)))
    put(made, "steel", *(hardware.rod(f.at(x, 0.0, 0.62), f.at(x, 0.85, 0.62), 0.025) for x in (f.long * 0.3, f.long * 0.42)), hardware.rod(f.at(f.long * 0.3, 0.85, 0.62), f.at(f.long * 0.42, 0.85, 0.62), 0.025))
    return made, [hardware.block(f.at(f.long / 2, high / 2, -deep / 2), f.axes, (f.long, high + 1, deep))]


def slats(f, x, top, z):
    count = max(round(top / 0.077), 4)
    lift = np.array([0.0, 0.18, 0.5, 0.82, 0.97])
    y = ((np.arange(count)[:, None] + lift) * top / count).ravel()
    out = np.tile([-0.004, 0.009, 0.014, 0.009, -0.004], count) + z
    p = np.stack([np.array([f.at(side, high, far) for high, far in zip(y, out, strict=True)]) for side in x], 1)
    face, normal = f.axes[2], np.zeros_like(p)
    for k, tilt in enumerate((-0.9, -0.45, 0.0, 0.45, 0.9)):
        normal[k::5] = hardware.unit(face + UP * tilt)
    uv = np.stack(np.broadcast_arrays(np.array([[0.0, x[1] - x[0]]]), y[:, None]), -1) / 3
    return hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(len(y), 2))


def shutters(a, b, deep, high, face, doors=2):
    made, f = {}, front_of(a, b, face)
    top, pier = high - 0.42, 0.28
    edges = np.linspace(pier, f.long - pier, doors + 1)
    holes = [(x + 0.07 * (k > 0), y - 0.07 * (k < doors - 1), 0.0, top) for k, (x, y) in enumerate(itertools.pairwise(edges))]
    for k, side in enumerate(sides(ring_of(f, deep))):
        put(made, "wall_greige", *premises.pierced(side, high, holes if k == 0 else [], METRE))
        put(made, "wall_concrete", side.box((-0.02, side.long + 0.02), (-0.4, 0.12), (-0.05, 0.02)) if k else side.box((0.0, pier), (-0.4, 0.12), (-0.05, 0.02)))
    for x in holes:
        put(made, "wall_metal", slats(f, x[:2], top, -0.14))
        put(made, "wall_greige", f.side(x[0], (0.0, top), (-0.18, 0.0), 1, METRE), f.side(x[1], (0.0, top), (-0.18, 0.0), -1, METRE), f.level(x[:2], top, (-0.18, 0.0), -1, METRE))
        put(made, "steel", f.box((x[0], x[1]), (0.0, 0.06), (-0.15, -0.1)), f.box(((x[0] + x[1]) / 2 - 0.09, (x[0] + x[1]) / 2 + 0.09), (0.42, 0.47), (-0.13, -0.08)))
    put(made, "wall_concrete", f.box((0.0, f.long), (-0.35, 0.012), (-0.5, 0.3)))
    lean, reach = 0.35, 0.55
    slope = hardware.unit(f.axes[2] * (deep + 2 * reach) + UP * lean)
    up = hardware.unit(np.cross(slope, f.axes[0]))
    up = up if up[1] > 0 else -up
    middle = f.at(f.long / 2, high + 0.17, -deep / 2)
    put(made, "roof_tin_blue", hardware.block(middle, (f.axes[0], up, slope), (f.long + 0.9, 0.05, deep + 2 * reach), uv=PLAIN, spread=0.5))
    put(made, "sash_dark", hardware.block(middle - up * 0.09, (f.axes[0], up, slope), (f.long + 0.84, 0.13, deep + 2 * reach - 0.06)))
    for k, side in enumerate(sides(ring_of(f, deep))):
        put(made, "sash_dark", side.box((0.0, side.long), (high - 0.02, high + (0.28 if k == 0 else 0.06)), (-0.08, 0.0)))
    return made, [hardware.block(f.at(f.long / 2, high / 2, -deep / 2), f.axes, (f.long, high + 1, deep))]


def shopfront(a, b, high, face):
    made, f = {}, front_of(a, b, face)
    put(made, "trim_white", f.box((-0.3, f.long + 0.3), (high, high + 0.2), (-0.05, 1.15)))
    put(made, "sash_dark", f.box((-0.34, f.long + 0.34), (high + 0.02, high + 0.24), (1.15, 1.2)), f.box((-0.3, f.long + 0.3), (high + 0.2, high + 0.24), (-0.05, 1.18)))
    half = f.long * 0.47
    for lo, hi, room, count in ((0.35, half - 0.3, "store_shelves", 4), (half + 0.9, f.long - 2.2, "store_glass", 4)):
        premises.glazing(f, made, (lo, hi), (0.12, high - 0.28), count, room, 0.0, 1 if room == "store_shelves" else 2)
    put(made, "umber_band", f.box((0.0, half), (high + 0.3, high + 1.35), (0.0, 0.1)))
    for x in np.linspace(0.05, half - 0.05, 4):
        put(made, "trim_white", f.box((x - 0.07, x + 0.07), (high + 1.35, high + 2.75), (0.0, 0.1)))
    put(made, "trim_white", f.box((0.0, half), (high + 2.65, high + 2.8), (0.0, 0.1)))
    put(made, "recess", f.pane((0.1, half - 0.1), (high + 1.35, high + 2.65), 0.03, tile=(3.0, 1.3)))
    put(made, "shop_light", *(f.box((x - 0.6, x + 0.6), (high - 0.06, high - 0.01), (0.45, 0.55)) for x in np.linspace(1.5, f.long - 1.5, 5)))
    for x in (0.2, half + 0.45, f.long - 1.7):
        base = f.at(x, 0.0, 1.35)
        put(made, "steel", hardware.rod(base - UP * 0.1, base + UP * 2.35, 0.012, 6), hardware.rod(base + UP * 2.3, base + UP * 2.3 + f.axes[0] * 0.5, 0.008, 5))
        put(made, "wall_concrete", hardware.block(base + UP * 0.06, f.axes, (0.34, 0.14, 0.34), uv=PLAIN, spread=0.05))
        for turn in (-1, 1):
            put(made, "sign_shop_open", card(base + f.axes[0] * 0.26 + UP * 1.5 + f.axes[2] * 0.004 * turn, f.axes[2] * turn, 0.48, 1.5))
    return made, [roadside.barrier(np.array([f.at(0, 0, 0), f.at(f.long, 0, 0)]), high=2.5)]


def civic(ring, base, high, storey=3.3):
    made, hits = {}, []
    ring = ring * [1, 0, 1] + UP * base
    tall = high - base
    count = max(round((tall - 0.9) / storey), 1)
    step = (tall - 0.9) / count
    middle = ring.mean(0)
    for side in sides(ring):
        bays = max(round(side.long / 5.4), 1)
        edges = np.linspace(0, side.long, bays + 1)
        holes = [(x + 0.45, y - 0.45, k * step + 0.85, (k + 1) * step - 0.35) for k in range(count) for x, y in itertools.pairwise(edges)]
        put(made, "wall_civic", *premises.pierced(side, tall, holes, METRE))
        for x, y, low, top in holes:
            put(made, "store_glass", side.pane((x, y), (low, top), -0.42, tile=(12.0, 6.0)))
            put(made, "wall_civic", side.side(x, (low, top), (-0.42, 0.0), 1, METRE), side.side(y, (low, top), (-0.42, 0.0), -1, METRE), side.level((x, y), low, (-0.42, 0.0), 1, METRE), side.level((x, y), top, (-0.42, 0.0), -1, METRE))
            put(made, "sash_dark", *(side.box((v - 0.03, v + 0.03), (low, top), (-0.42, -0.35)) for v in np.linspace(x, y, 5)), side.box((x, y), ((low + top) / 2 + 0.35, (low + top) / 2 + 0.41), (-0.42, -0.36)))
        for k in range(1, count + 1):
            put(made, "wall_civic", side.box((-0.25, side.long + 0.25), (k * step - 0.22, k * step), (-0.02, 0.45)))
        put(made, "wall_concrete", side.box((-0.1, side.long + 0.1), (tall - 0.12, tall + 0.02), (-0.25, 0.1)))
        for x in edges:
            put(made, "wall_civic", side.box((x - 0.22, x + 0.22), (-SUNK, tall - 0.9), (0.0, 0.3)))
        hits.append(roadside.barrier(np.array([side.at(0, 0, 0), side.at(side.long, 0, 0)]), high=2.5))
    top = ring + UP * (tall - 0.3)
    way, across = flat(ring[1] - ring[0]), flat(ring[2] - ring[1])
    uv = np.c_[(top - top[0]) @ way, (top - top[0]) @ across] / 3
    put(made, "wall_concrete", hardware.wound(top, uv, np.tile(UP, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    box = middle + way * 3.0 + UP * (tall + 1.1)
    put(made, "wall_civic", hardware.block(box, (way, UP, across), (5.2, 2.8, 4.4), uv=PLAIN, spread=0.5))
    return made, hits


def built(thing, foot, face):
    if thing.kind == "boxsign":
        return boxsign(foot[0], thing.base or 0.8, thing.high, face)
    if thing.kind == "clipped":
        return clipped(foot, thing.base, thing.high, thing.style)
    if thing.kind == "carport":
        return carport(foot[0], foot[1], thing.base, thing.high, face, thing.style)
    if thing.kind == "atm":
        return atm(foot[0], foot[1], thing.base, thing.high, face)
    if thing.kind == "shutters":
        return shutters(foot[0], foot[1], thing.base, thing.high, face)
    if thing.kind == "shopfront":
        return shopfront(foot[0], foot[1], thing.high, face)
    return civic(foot, thing.base, thing.high)


def pictures(picture, grain):
    rough = grain[:512, :512]
    y, x = np.mgrid[0:512, 0:512]
    joint = np.where((y % 256 < 3) | (x % 256 < 3), 0.82, 1.0)[..., None]
    dots = np.where(np.hypot(y % 128 - 64, x % 128 - 64) < 4, 0.72, 1.0)[..., None]
    return {
        "wall_civic": picture(np.array([170, 158, 138]) * rough * joint * dots),
        "wall_char": picture(np.array([58, 58, 62]) * rough * np.where(x % 64 < 4, 0.7, 1.0)[..., None]),
        "umber_band": picture(np.array([78, 62, 52]) * rough),
        "gate_blue": picture(np.array([30, 72, 158]) * (0.9 + 0.1 * rough[:64, :64])),
    }


def boards(way_in, fitted, black):
    out, white, red = {}, (244, 244, 240), (204, 38, 44)
    for name, tips in (("right", ((-1, 0), (0, 0), (0, -1), (1.05, 0), (0, 1), (0, 0))), ("left", ((1, 0), (0, 0), (0, 1), (-1.05, 0), (0, -1), (0, 0))), ("up", ((0, 1), (0, 0), (-1, 0), (0, -1.05), (1, 0), (0, 0)))):
        image = way_in.copy()
        wide, high = image.size
        pen = ImageDraw.Draw(image)
        pen.rectangle([0, round(high * 0.893), wide, high], fill=(34, 104, 178))
        x, y, r = wide * 0.22, high * 0.947, wide * 0.088
        pen.ellipse([x - r, y - r, x + r, y + r], fill=white)
        tail, _, a, tip, b, _ = np.array(tips) * r * 0.76 + [x, y]
        pen.line([tuple(tail), (x, y)], fill=red, width=round(r * 0.42))
        pen.polygon([tuple(a), tuple(tip), tuple(b)], fill=red)
        fitted(image, black, "入口", wide * 0.66, y, round(high * 0.078), white, wide * 0.44)
        out[f"gate_{name}"] = image
    blue = (30, 72, 158)
    band = Image.new("RGB", (1024, 256), blue)
    fitted(band, black, "ATMコーナー", 512, 128, 150, white, 900)
    out["atm_name"] = band
    tall = Image.new("RGB", (256, 640), blue)
    pen = ImageDraw.Draw(tall)
    pen.rectangle([14, 14, 241, 625], outline=white, width=6)
    for k, letter in enumerate("ATM"):
        fitted(tall, black, letter, 128, 130 + k * 150, 140, white, 190)
    fitted(tall, black, "ご利用ください", 128, 560, 40, white, 200)
    out["atm_tall"] = tall
    flag = Image.new("RGB", (256, 800), red)
    for k, letter in enumerate("営業中"):
        fitted(flag, black, letter, 128, 160 + k * 240, 190, white, 200)
    out["shop_open"] = flag
    return out
