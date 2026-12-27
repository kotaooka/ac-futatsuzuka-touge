import itertools

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import make_interp_spline

from . import fittings, forecourt, hardware, interior
from .mesh import inside_polygon
from .parts import join

UP = hardware.UP
QUAD = np.array([[0, 1, 2], [0, 2, 3]])
WHITE, CREAM = (232, 232, 226), (214, 180, 146)
ORANGE, GREEN, RED = (226, 118, 44), (22, 112, 74), (190, 40, 36)
KNEE, HEAD, FASCIA = 0.35, 2.75, 3.4
BRICKS = 3.3
DOOR = (11.7, 14.3)
PLATE = 15.3
OUT = 0.35
BACK = 8.6
STRIPES = ((0.10, 0.25, ORANGE), (0.37, 0.62, GREEN), (0.75, 0.90, RED))
RAILS = (1.5, 4.0, 6.4, 8.8, 15.6, 17.6, 19.5)
FLAGS = (5.0, 7.4, 15.55)
POSTS = (9.45, 17.2)
PAVED = 0.06


class Front:
    def __init__(self, corners, base):
        a, b = corners[0], corners[1]
        self.way = hardware.unit((b - a) * [1, 0, 1])
        self.out = np.cross(UP, self.way)
        if self.out @ (a - corners[-1]) < 0:
            self.out = -self.out
        self.long = float(np.linalg.norm((b - a) * [1, 0, 1]))
        self.deep = float(abs((corners[-1] - a) @ self.out))
        self.foot = a * [1, 0, 1] + UP * base

    def at(self, x, y, d=0.0):
        return self.foot + self.way * x + UP * y + self.out * d

    def pane(self, x, y, d, uv=None, tile=None, face=1):
        q = np.array([self.at(x[1], y[0], d), self.at(x[0], y[0], d), self.at(x[0], y[1], d), self.at(x[1], y[1], d)])
        if tile:
            uv = np.array([[-x[1], -y[0]], [-x[0], -y[0]], [-x[0], -y[1]], [-x[1], -y[1]]]) / tile
        elif uv is None:
            uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
        return hardware.wound(q, np.asarray(uv, float), np.tile(self.out * face, (4, 1)), QUAD.copy())

    def side(self, x, y, d, face, tile):
        q = np.array([self.at(x, y[0], d[0]), self.at(x, y[0], d[1]), self.at(x, y[1], d[1]), self.at(x, y[1], d[0])])
        uv = np.array([[d[0], -y[0]], [d[1], -y[0]], [d[1], -y[1]], [d[0], -y[1]]]) / tile
        return hardware.wound(q, uv, np.tile(self.way * face, (4, 1)), QUAD.copy())

    def level(self, x, y, d, face, tile):
        q = np.array([self.at(x[0], y, d[0]), self.at(x[1], y, d[0]), self.at(x[1], y, d[1]), self.at(x[0], y, d[1])])
        uv = np.array([[x[0], d[0]], [x[1], d[0]], [x[1], d[1]], [x[0], d[1]]]) / tile
        return hardware.wound(q, uv, np.tile(UP * face, (4, 1)), QUAD.copy())

    def box(self, x, y, d):
        middle = self.at(sum(x) / 2, sum(y) / 2, sum(d) / 2)
        return hardware.block(middle, (self.way, UP, self.out), (abs(x[1] - x[0]), abs(y[1] - y[0]), abs(d[1] - d[0])))


BRICK_TILE = (0.96, 0.64)
METRE = (3.0, 3.0)
BULGE = 0.2
BACKED = 0.25
BADGE = 0.62
PANEL = 1.8
CORNER = 2.6
STEP = 1.7


def rounded(extra=0.0, count=13):
    turn = np.radians(np.linspace(80, -80, count))
    tall = FASCIA - HEAD
    share = np.where(turn > 0, 0.72, 0.28)
    rise = HEAD + 0.28 * tall + share * tall * np.sin(turn) / np.sin(np.radians(80))
    push = BULGE * np.cos(turn) ** 0.45 + extra
    lean = np.gradient(np.c_[push, rise], axis=0)
    normal = np.c_[-lean[:, 1], lean[:, 0]]
    return rise, push, (rise[0] - rise) / (rise[0] - rise[-1]), normal / np.linalg.norm(normal, axis=1)[:, None]


def rolled(f, start, stop, along, out, extra=0.0, tile=PANEL):
    rise, push, share, normal = rounded(extra)
    p = np.stack([np.array([f.at(*end(o, y)) for y, o in zip(rise, push, strict=True)]) for end in (start, stop)], 1)
    run = (p - p[len(p) // 2, 0]) @ along
    u = run / tile if tile else (run - run.min()) / np.ptp(run)
    n = np.repeat(normal[:, :1] * out + normal[:, 1:] * UP, 2, 0)
    return hardware.wound(p.reshape(-1, 3), np.c_[u.ravel(), np.repeat(share, 2)], n, hardware.lattice(len(rise), 2))


PLAIN = 0.31
RIM = 0.045


def cheek(f, spot, face, extra=0.0, plain=False):
    rise, push, share, _ = rounded(extra)
    p = np.array([f.at(*spot(o, y)) for y, o in zip(rise, push, strict=True)] + [f.at(*spot(0.0, HEAD)), f.at(*spot(0.0, FASCIA))])
    k = np.arange(len(p) - 1)
    uv = np.c_[np.full(len(p), 0.5), np.r_[share, 1.0, 0.0]]
    if plain:
        uv[:, 1] = PLAIN
    middle = np.append(p, p.mean(0)[None], 0)
    fan = np.c_[np.full(len(p), len(p)), np.r_[k, len(p) - 1], np.r_[k + 1, 0]]
    return hardware.wound(middle, np.r_[uv, [[0.5, PLAIN if plain else 0.5]]], np.tile(face, (len(middle), 1)), fan)


def canopy(f, long):
    x0, x1 = PLATE - BADGE, PLATE + BADGE
    panels = lambda run: run / max(round(run / PANEL), 1)
    front = [
        rolled(f, lambda o, y: (BRICKS, y, OUT + o), lambda o, y: (x0, y, OUT + o), f.way, f.out, tile=panels(x0 - BRICKS)),
        rolled(f, lambda o, y: (x0, y, OUT + o), lambda o, y: (x1, y, OUT + o), f.way, f.out, tile=x1 - x0),
        rolled(f, lambda o, y: (x1, y, OUT + o), lambda o, y: (long + o, y, OUT + o), f.way, f.out, tile=panels(long + BULGE - x1)),
    ]
    side = rolled(f, lambda o, y: (long + o, y, OUT + o), lambda o, y: (long + o, y, -CORNER), -f.out, f.way, tile=panels(CORNER + OUT + BULGE))
    ends = [cheek(f, lambda o, y: (BRICKS - 0.014, y, OUT + o), -f.way, plain=True), cheek(f, lambda o, y: (long + o, y, -CORNER - 0.014), -f.out, plain=True)]
    return [*front, side, *ends]


def rims(f, long):
    over = 0.012
    out = []
    for a, b, run, look in (
        (lambda o, y: (BRICKS - 0.01, y, OUT + o), lambda o, y: (BRICKS + RIM, y, OUT + o), f.way, f.out),
        (lambda o, y: (long + o, y, RIM - CORNER), lambda o, y: (long + o, y, -CORNER - 0.01), -f.out, f.way),
    ):
        first, last = (a, b) if run is f.way else (b, a)
        out += [rolled(f, a, b, run, look, over), cheek(f, first, -run if run is f.way else run, over), cheek(f, last, run if run is f.way else -run, over)]
    return out


def eaves(f, long, high):
    top = high + 0.08
    rim = rounded()[1][0]
    low = [(BRICKS, FASCIA - 0.02, OUT + rim), (long + rim, FASCIA - 0.02, OUT + rim), (long + rim, FASCIA - 0.02, -CORNER)]
    up = [(BRICKS, top, OUT - BACKED), (long - BACKED, top, OUT - BACKED), (long - BACKED, top, -CORNER)]
    out = []
    for k, face in ((0, f.out), (1, f.way)):
        q = np.array([f.at(*c) for c in (low[k], low[k + 1], up[k + 1], up[k])])
        along = np.linalg.norm(q[1] - q[0]) / 3.0
        lean = hardware.unit(face * (top - FASCIA) + UP * (BACKED + rim))
        out.append(hardware.wound(q, np.array([[0, 1], [along, 1], [along, 0], [0, 0]]), np.tile(lean, (4, 1)), QUAD.copy()))
    ends = [(low[0], (BRICKS, FASCIA, OUT - BACKED), up[0], -f.way), (low[2], (long - BACKED, FASCIA, -CORNER), up[2], -f.out)]
    out += [hardware.wound(np.array([f.at(*c) for c in end[:3]]), np.array([[0, 1], [0.1, 1], [0.1, 0]]), np.tile(end[3], (3, 1)), np.array([[0, 1, 2]])) for end in ends]
    return out


def badge(f):
    x0, x1 = PLATE - BADGE, PLATE + BADGE
    face = rolled(f, lambda o, y: (x0, y, OUT + o), lambda o, y: (x1, y, OUT + o), np.cross(UP, f.out), f.out, 0.012, None)
    return face, [cheek(f, lambda o, y: (x0, y, OUT + o), -f.way, 0.012), cheek(f, lambda o, y: (x1, y, OUT + o), f.way, 0.012)]


def store(corners, base, high):
    f = Front(corners, base)
    long, deep = f.long, f.deep
    end = long - 0.05
    glass = (BRICKS, end)
    brick = [
        f.pane((0, BRICKS), (-0.6, high), OUT, tile=BRICK_TILE), f.side(BRICKS, (-0.6, HEAD), (-0.1, OUT), 1, BRICK_TILE), f.side(0, (-0.6, high), (0, OUT), -1, BRICK_TILE),
        f.pane((BRICKS, DOOR[0]), (-0.6, KNEE), 0.02, tile=BRICK_TILE), f.pane((DOOR[1], long), (-0.6, KNEE), 0.02, tile=BRICK_TILE), f.side(long, (-0.6, KNEE), (-CORNER, 0.02), 1, BRICK_TILE),
    ]
    clad = lambda part, run: (part[0], np.c_[run(part[0]) / 5.0, (base + high - part[0][:, 1]) / (high + 0.6)], *part[2:])
    siding = [clad(f.side(x, (-0.6, high), (-deep, end), face, METRE), lambda p: (p - f.foot) @ f.out) for x, end, face in ((0, 0, -1), (long, -CORNER, 1))]
    siding.append(clad(f.pane((0, long), (-0.6, high), -deep, tile=METRE, face=-1), lambda p: (p - f.foot) @ f.way))
    edges = np.unique(np.r_[np.linspace(BRICKS, DOOR[0], 6), DOOR, np.linspace(DOOR[1], end, 4)])
    frame = [f.box((x - 0.035, x + 0.035), (0, HEAD), (-0.06, 0.06)) for x in edges]
    frame += [f.box(glass, (HEAD - 0.08, HEAD), (-0.06, 0.06)), f.box((BRICKS, DOOR[0]), (KNEE - 0.03, KNEE + 0.05), (-0.06, 0.08)), f.box((DOOR[1], end), (KNEE - 0.03, KNEE + 0.05), (-0.06, 0.08))]
    frame += [f.box(DOOR, (2.12, 2.2), (-0.06, 0.06)), f.box((sum(DOOR) / 2 - 0.05, sum(DOOR) / 2 + 0.05), (0, 2.15), (-0.05, 0.05)), f.box(DOOR, (0, 0.09), (-0.05, 0.05))]
    frame += [f.box((-0.08, BRICKS), (high - 0.06, high + 0.1), (-CORNER, OUT + 0.06)), f.box((BRICKS, long - BACKED + 0.04), (high - 0.02, high + 0.1), (-CORNER, OUT - BACKED + 0.04)), f.box((-0.08, long + 0.06), (high - 0.06, high + 0.1), (-deep - 0.08, -CORNER))]
    frame += [f.box((long - 0.05, long + 0.05), (KNEE, HEAD), (d - 0.04, d + 0.04)) for d in (-CORNER, -CORNER / 2)] + [f.box((long - 0.05, long + 0.05), y, (-CORNER, 0)) for y in ((KNEE - 0.03, KNEE + 0.05), (1.95, 2.02), (HEAD - 0.08, HEAD))]
    frame += [f.box((long - 0.02, long + 0.03), (1.15, 1.95), (-6.6, -6.1))]
    rim = rounded()[1][-1]
    band, (logo, cheeks) = canopy(f, long), badge(f)
    film = [f.pane((x, y), (1.0, 1.14), 0.012, uv=[[(y - x) / 1.2, 1], [0, 1], [0, 0], [(y - x) / 1.2, 0]][::-1]) for x, y in zip(edges[:-1] + 0.04, edges[1:] - 0.04)]
    film = [(p, np.c_[((p - f.foot) @ f.way) / 1.2, 1 - ((p - f.foot) @ UP - 1.0) / 0.14], n, t) for p, _, n, t in film]
    middle = sum(DOOR) / 2
    flags = [f.pane((x, x + 0.45), (0.55, 2.05), 0.95, face=k, uv=None if k > 0 else [[1, 1], [0, 1], [0, 0], [1, 0]]) for x in FLAGS for k in (1, -1)]
    made = {
        "wall_shop": brick, "shop_side": siding, "sash_dark": frame, "shop_band": band, "shop_film": film,
        "shop_light": [f.level((BRICKS, long - 0.02), HEAD - 0.01, (-BACK, 0.0), -1, (2.4, 1.9))],
        "shop_trim": [f.pane((BRICKS, long - 0.1), (0, HEAD), -BACK, tile=METRE), f.side(BRICKS + 0.01, (0, HEAD), (-BACK, -0.05), 1, METRE), f.side(long - 0.1, (0, HEAD), (-BACK, -CORNER), -1, METRE), f.level((BRICKS, long + rim), HEAD, (0.0, OUT + rim), -1, METRE), f.level((long, long + rim), HEAD, (-CORNER, 0.0), -1, METRE), f.level((BRICKS, long + rim), FASCIA, (0.0, OUT + rim), 1, METRE), f.level((long, long + rim), FASCIA, (-CORNER, 0.0), 1, METRE)],
        "shop_floor": [f.level((BRICKS, long - 0.02), 0.03, (-BACK, 0.0), 1, METRE)],
        "roof_flat": [f.level((0, long - BACKED), high + 0.105, (-deep, OUT - BACKED), 1, METRE)],
        "shop_eaves": eaves(f, long, high),
        "sign_shop_plate": [logo],
        "beam_white": [*cheeks, *rims(f, long)],
        "sign_shop_small": [f.pane((x - 0.2, x + 0.2), (1.14, 1.58), 0.013) for x in (middle - 0.65, middle + 0.65)],
        "sign_shop_quiet": [f.pane((0.35, 2.05), (1.0, 1.85), OUT + 0.02)],
        "sign_shop_name": [f.pane((DOOR[0] - 2.2, DOOR[1] + 0.6), (HEAD - 0.52, HEAD - 0.03), 0.075)],
        "sign_shop_pill": [f.pane((DOOR[0] - 1.35, DOOR[0] - 0.45), (1.14, 1.54), 0.013)],
        "sign_shop_flag": flags,
        "kerb_stone": fittings.border(f, long, STEP, PAVED),
        "shop_step": [f.level((-0.255, long + 0.255), PAVED, (0.0, STEP - 0.145), 1, (1.2, 1.2))],
        "shop_mat": [f.level(DOOR, 0.072, (0.15, 1.15), 1, METRE)],
    }
    made["steel"] = [part for x in RAILS for part in fittings.guard(f.at(x, PAVED, 1.35), f.way)]
    made["steel"] += [hardware.rod(f.at(x - 0.03, 0.0, 0.95), f.at(x - 0.03, 2.1, 0.95), 0.012, 6) for x in FLAGS]
    made["case_white"] = [part for x in FLAGS for part in fittings.weight(f.at(x - 0.03, PAVED, 0.95))]
    made["case_white"] += fittings.Spot(f.at(16.2, PAVED, 1.0), f.out).box((-0.25, 0.25), (0.0, 0.4), (-0.18, 0.18), 0.03)
    made["case_white"] += fittings.Spot(f.at(16.2, PAVED, 1.0), f.out).box((-0.265, 0.265), (0.4, 0.45), (-0.195, 0.195), 0.03)
    extras = [fittings.ashtray(f.at(long - 0.5, PAVED, 0.7), f.out), interior.furnished(f, BRICKS, BACK)]
    extras += [forecourt.bollard(f.at(x, PAVED, 1.2), 0.8, 0.075) for x in POSTS]
    interior.sills(f, ((BRICKS, DOOR[0]), (DOOR[1], end)), KNEE + 0.02, CORNER, made)
    interior.blinds(f, edges[edges >= DOOR[1] - 1e-6], KNEE + 0.08, HEAD, CORNER, made)
    for extra in extras:
        for name, parts in extra.items():
            made.setdefault(name, []).extend(parts)
    ring = np.array([f.at(0, 0, OUT), f.at(long, 0, OUT), f.at(long, 0, -deep), f.at(0, 0, -deep), f.at(0, 0, OUT)])
    hits = [hardware.slab(ring - UP * 2, ring + UP * high)]
    hits += [hardware.slab(np.array([f.at(x - 0.84, -0.3, 1.35), f.at(x + 0.84, -0.3, 1.35)]), np.array([f.at(x - 0.84, 1.2, 1.35), f.at(x + 0.84, 1.2, 1.35)])) for x in RAILS]
    beside, more = forecourt.flank(f, high)
    for name, parts in beside.items():
        made.setdefault(name, []).extend(parts)
    return made, hits + more


def lamps(corners, base):
    f = Front(corners, base)
    front = hardware.unit(f.at(0, 0, 1) - f.at(0, 0, 0))
    return [(f.at(x, HEAD - 0.1, OUT + 0.3), hardware.unit(front * 0.75 - UP * 0.66), 165, 26, 0.04) for x in np.linspace(BRICKS + 1.5, f.long - 1.5, 5)]


def tower_lamps(foot, high, face, turned):
    side = np.cross(UP, turned)
    return [(foot + UP * (high - 1.1) + look * k * 0.6, look * k, 170, 14, 0.02) for look in (face,) for k in (-1, 1)] + [(foot + side * 0.7 + UP * 2.45 + turned * k * 0.5, turned * k, 170, 11, 0.014) for k in (-1, 1)]


def levelled(dem, ring, base, inset=0.5, deep=0.15):
    middle = ring.mean(0)
    toward = middle - ring
    inner = ring + toward / np.hypot(*toward.T)[:, None] * inset * np.sqrt(2)
    row, col = dem.index(*ring.T)
    y, x = np.mgrid[int(row.min()) : int(row.max()) + 2, int(col.min()) : int(col.max()) + 2]
    y, x = y.ravel(), x.ravel()
    within = inside_polygon(np.c_[dem.west + (x + 0.5) * dem.cell, dem.north - (y + 0.5) * dem.cell], inner)
    out = dem.array.copy()
    out[y[within], x[within]] = np.minimum(out[y[within], x[within]], base - deep)
    return type(dem)(out, dem.west, dem.north, dem.cell)


def silhouette(wide, tall, crown, foot, inset=0.0, steps=8):
    x, y = wide / 2 - inset, tall / 2 - inset
    out = []
    for cx, cy, r, start in ((x, -y, foot, -90), (x, y, crown, 0), (-x, y, crown, 90), (-x, -y, foot, 180)):
        r = max(r - inset, 0.004)
        turn = np.radians(start + np.linspace(0, 90, steps))
        out.append(np.c_[cx - np.sign(cx) * r + r * np.cos(turn), cy - np.sign(cy) * r + r * np.sin(turn)])
    return np.concatenate(out)


def casing(centre, way, face, size, crown, foot=0.03, lip=0.035):
    wide, tall, thick = size
    lean = np.radians(np.linspace(0, 90, 5))
    loops = [(lip * (1 - np.sin(v)), thick / 2 - lip * (1 - np.cos(v))) for v in lean]
    loops += [(inset, -deep) for inset, deep in loops[::-1]]
    rings = [centre + silhouette(wide, tall, crown, foot, inset) @ np.array([way, UP]) + face * deep for inset, deep in loops]
    p = np.stack(rings)
    p = np.concatenate([p, p[:, :1]], 1)
    plan = silhouette(wide, tall, crown, foot)
    edge = np.roll(plan, -1, 0) - np.roll(plan, 1, 0)
    out = np.c_[edge[:, 1], -edge[:, 0]]
    out /= np.linalg.norm(out, axis=1)[:, None]
    out = np.r_[out, out[:1]] @ np.array([way, UP])
    tilt = np.r_[lean, np.pi - lean[::-1]]
    n = np.sin(tilt)[:, None, None] * out + np.cos(tilt)[:, None, None] * face
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[len(lean) - 1], axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(run[None] / 2, np.linspace(0, thick, len(p))[:, None] / 2), 2)
    shell = hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(*p.shape[:2]))
    caps = []
    for ring, look in ((rings[0], face), (rings[-1], -face)):
        k = np.arange(1, len(ring) - 1)
        caps.append(hardware.wound(ring, np.c_[(ring - centre) @ way, (ring - centre) @ UP] / 2, np.tile(look, (len(ring), 1)), np.c_[np.zeros(len(k), int), k, k + 1]))
    return [shell, *caps]


def lamp_sign(centre, face, size, crown, window, name):
    way = np.cross(UP, face)
    wide, tall, thick = size
    low, high, half = -tall / 2 + window[0], tall / 2 - window[1], wide / 2 - window[2]
    out = {"case_white": casing(centre, way, face, size, crown), "steel": [], f"sign_shop_{name}": []}
    body = tall - crown - 0.12
    for k in (-1, 1):
        middle = centre + way * k * (wide / 2 + 0.004) + UP * (body - tall) / 2
        out["case_white"].append(hardware.block(middle, (way, UP, face), (0.03, body, thick * 0.7)))
        for y in np.linspace(0.12, 0.88, 4):
            out["steel"].append(hardware.block(middle + UP * (y - 0.5) * body + way * k * 0.017, (way, UP, face), (0.012, 0.02, thick * 0.78)))
        look = face * k
        side = np.cross(UP, look)
        at = centre + look * (thick / 2 + 0.004)
        q = at + np.array([[-half, low], [half, low], [half, high], [-half, high]]) @ np.array([side, UP])
        out[f"sign_shop_{name}"].append(hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(look, (4, 1)), QUAD.copy()))
        for x in (-half, half):
            out["case_white"].append(hardware.block(at + side * x + UP * (low + high) / 2, (side, UP, look), (0.022, high - low + 0.022, 0.024)))
        for y in (low, high):
            out["case_white"].append(hardware.block(at + UP * y, (side, UP, look), (2 * half, 0.022, 0.024)))
    return out


def tower(foot, high, face, turned):
    tall, small = (1.32, 2.26, 0.38), (1.0, 1.18, 0.24)
    made = {"pole_cream": [hardware.rod(foot - UP * 0.5, foot + UP * (high - tall[1] + 0.1), 0.135, 20)]}
    side = np.cross(UP, turned)
    beside = foot + side * (small[0] / 2 + 0.2) + UP * 2.45
    for centre, look, size, crown, window, name in ((foot + UP * (high - tall[1] / 2), face, tall, 0.14, (0.06, 0.2, 0.06), "tall"), (beside, turned, small, 0.1, (0.05, 0.15, 0.05), "small")):
        for key, parts in lamp_sign(centre, look, size, crown, window, name).items():
            made.setdefault(key, []).extend(parts)
    for y in (-0.42, 0.0, 0.42):
        made["steel"].append(hardware.block(foot + side * 0.12 + UP * (2.45 + y), (side, UP, turned), (0.32, 0.05, 0.05)))
        made["steel"].append(hardware.lathe(foot + UP * (2.42 + y), UP, [0.142, 0.142], [0.0, 0.06], 20))
    return made


def sideways(way):
    side = np.cross(UP, way)
    size = np.linalg.norm(side, axis=1)
    lying = np.flatnonzero(size > 0.02)
    if not len(lying):
        return np.tile([1.0, 0.0, 0.0], (len(way), 1))
    upright = np.arange(len(way))
    return hardware.unit(side[lying[np.abs(upright[:, None] - lying).argmin(1)]])


def swept(points, radius, sides=10):
    way = hardware.unit(np.gradient(points, axis=0))
    side = sideways(way)
    rise = np.cross(way, side)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    spoke = side[:, None] * np.cos(a)[:, None] + rise[:, None] * np.sin(a)[:, None]
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 0.2, sides + 1)[None], run[:, None] / 2), -1)
    skin = points[:, None] + spoke * radius
    out = [hardware.wound(skin.reshape(-1, 3), uv.reshape(-1, 2), spoke.reshape(-1, 3), hardware.lattice(len(points), sides + 1))]
    if radius >= CAPPED and np.linalg.norm(points[0] - points[-1]) > radius:
        fan = np.array([[0, k, k + 1] for k in range(1, sides - 1)])
        out += [hardware.wound(skin[k, :-1], uv[k, :-1], np.tile(way[k] * sign, (sides, 1)), fan.copy()) for k, sign in ((0, -1), (-1, 1))]
    return join(out)


def bent(points, step=0.25):
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    fine = np.linspace(0, run[-1], max(round(run[-1] / step), 2) + 1)
    return make_interp_spline(run, points, k=min(3, len(points) - 1))(fine) if len(points) > 2 else points[[0]] + (points[[-1]] - points[[0]]) * (fine / run[-1])[:, None]


CAPPED = 0.015
PIPES = {"rails": ((0.25, 0.5, 0.75, 0.94), 0.02, 0.045), "black": ((0.15, 0.94), 0.026, 0.035)}


def pipes(foot, high=0.8, style=""):
    levels, thick, stout = PIPES.get(style, ((0.5, 0.92), 0.025, 0.042))
    posts, collars = [], []
    for at in foot:
        posts.append(hardware.lathe(at, UP, [stout, stout, stout * 1.12, stout * 1.12, stout * 0.7, 0.0], [-0.4, high + 0.03, high + 0.03, high + 0.05, high + 0.07, high + 0.075], 14))
        collars.append(hardware.lathe(at, UP, [stout * 1.9, stout * 1.9, stout * 1.1], [-0.3, 0.125, 0.135], 14))
    bars, clamps = [], []
    for f in levels:
        line = bent(foot + UP * high * f)
        bars.append(swept(line, thick))
        for end, way in ((line[0], line[0] - line[1]), (line[-1], line[-1] - line[-2])):
            bars.append(hardware.lathe(end, hardware.unit(way), [thick, thick, thick * 0.7, 0.0], [-0.02, stout + 0.02, stout + 0.03, stout + 0.032], 10))
        if style in ("", "white"):
            clamps += [hardware.lathe(at + UP * high * f, UP, [stout * 1.14, stout * 1.14], [-0.035, 0.035], 14) for at in foot]
    if style == "black":
        mesh, wires, run = [], [], 0.0
        for a, b in itertools.pairwise(foot):
            long, face = np.linalg.norm(b - a), hardware.unit(np.cross(b - a, UP))
            low, top = high * 0.15, high * 0.94
            q = np.array([a, b, b, a]) + UP * np.array([[low], [low], [top], [top]])
            u = np.array([0, long, long, 0]) + run
            for k in (-1, 1):
                t = np.array([[0, 1, 2], [0, 2, 3]])
                mesh.append(hardware.wound(q + face * 0.002 * k, np.c_[u, [top - low, top - low, 0, 0]] / 0.6, np.tile(face * k, (4, 1)), t))
            wires += [hardware.rod(a + UP * y, b + UP * y, 0.0035, 5) for y in np.linspace(low, top, 6)[1:-1]]
            run += long
        return {"sash_dark": posts + bars + wires, "net_black": mesh, "wall_concrete": collars}
    made = {"pipe_white": posts + bars + clamps} if style else {"pipe_white": posts + clamps, "pipe_green": bars}
    return made | {"wall_concrete": collars}


def pictures(picture, blend_noise):
    out = {}
    band = Image.new("RGB", (512, 512), WHITE)
    for low, high, ink in STRIPES:
        ImageDraw.Draw(band).rectangle([10, round(low * 512), 501, round(high * 512)], fill=ink)
    ImageDraw.Draw(band).rectangle([0, 0, 2, 512], fill=(150, 150, 146))
    out["shop_band"] = band
    film = Image.new("RGB", (512, 64), (226, 228, 224))
    pen = ImageDraw.Draw(film)
    for x in range(0, 512, 128):
        for k, ink in enumerate((ORANGE, GREEN, RED)):
            pen.line([(x + 10, 24 + k * 13), (x + 24, 18 + k * 13), (x + 34, 24 + k * 13), (x + 50, 16 + k * 13)], fill=ink, width=6)
        pen.rectangle([x + 60, 28, x + 116, 40], fill=GREEN)
    out["shop_film"] = film
    y, x = np.mgrid[0:512, 0:512]
    row = y // 64
    along = (x + 64 * (row % 2)) % 128
    rng = np.random.default_rng(12)
    tone = rng.uniform(0.9, 1.07, (8, 4))[row, ((x + 64 * (row % 2)) // 128) % 4]
    joint = (y % 64 < 6) | (along < 6)
    out["wall_shop"] = picture(np.where(joint[..., None], np.array([190, 178, 160]), np.array(CREAM) * tone[..., None]) * blend_noise[:512, :512])
    out |= interior.pictures(picture, blend_noise)
    light = np.full((128, 128, 3), 206.0)
    light[58:68] = 255
    out["shop_light"] = picture(light)
    tiles = np.array([194, 182, 164]) * (0.93 + 0.07 * blend_noise[:256, :256])
    tiles[(np.arange(256) % 64 < 2)] *= 0.84
    tiles[:, (np.arange(256) % 64 < 2)] *= 0.84
    out["shop_floor"] = picture(tiles)
    ribs = np.full((512, 512, 3), (66, 62, 58), float)
    ribs[:, np.arange(512) % 64 < 3] *= 0.8
    out["shop_eaves"] = picture(ribs * (0.85 + 0.15 * blend_noise[:512, :512]))
    out["shop_step"] = forecourt.pavers(picture, blend_noise, rng, (118, 66, 52))
    out["shop_mat"] = picture(np.array([74, 74, 76]) * blend_noise[256:320, 256:320])
    return out
