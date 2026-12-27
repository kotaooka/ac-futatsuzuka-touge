from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter1d,
    label,
)
from scipy.spatial import cKDTree

from . import hardware
from .hardware import UP
from .mesh import to_track

GAP = 2.0
CONE = 0.7
BOARD = (0.55, 1.4)
WIDE = (1.1, 1.4)
SLIM = (0.275, 1.3)
FRONT, REAR, CLEAR = 0.16, 0.5, 0.16
PIPE, CURVE = 0.025, 0.035
WALL_HIGH = 4.0
AHEAD = 0.6
WALL_DEEP = 1.5
BESIDE_ROAD = 4.0
BESIDE_JUNCTION = 2.5
CELL = 0.25
YARD = 10000.0
BRIDGE = 25.0
OVERLOOK = 35.0
BARRICADE = (1.2, 0.8, 0.5)


def cone(foot):
    square = hardware.block(foot + UP * 0.02, ([1, 0, 0], UP, [0, 0, 1]), (0.38, 0.04, 0.38), uv=(0.5, 0.97), spread=0.01)
    body = hardware.lathe(foot + UP * 0.03, UP, [0.14, 0.03, 0.0], [0.0, CONE - 0.04, CONE - 0.03], 16, v=[0.92, 0.02, 0.0])
    return [square, body]


def lamp(foot):
    return hardware.lathe(foot + UP * CONE, UP, [0.03, 0.045, 0.045, 0.03, 0.0], [0.0, 0.02, 0.1, 0.13, 0.135], 12)


def bar(a, b):
    a, b = a + UP * (CONE * 0.86), b + UP * (CONE * 0.86)
    long = np.linalg.norm(b - a)
    return hardware.lathe(a, b - a, [0.019, 0.019], [0.0, long], 8, v=[0.0, long / 0.4])


def flat(spots):
    return np.asarray(spots, float)


def tube(a, b, side, size=0.028):
    way = hardware.unit(b - a)
    side = hardware.unit(side - way * (side @ way))
    return hardware.block((a + b) / 2, (side, way, np.cross(side, way)), (size, np.linalg.norm(b - a), size))


def squared(v, power):
    return np.sign(v) * np.abs(v) ** power


def sandbag(middle, long, up, across, size=(0.46, 0.15, 0.28)):
    turn, tilt = np.linspace(0, 2 * np.pi, 25), np.linspace(-np.pi / 2, np.pi / 2, 13)
    t, k = np.meshgrid(turn, tilt)
    shape = np.stack([squared(np.cos(k), 0.6) * squared(np.cos(t), 0.6), squared(np.sin(k), 0.8), squared(np.cos(k), 0.6) * squared(np.sin(t), 0.6)], -1)
    shape[..., 1] *= 1 + 0.12 * np.cos(3 * shape[..., 0]) - 0.1 * np.abs(shape[..., 0]) ** 4
    axes = np.array([long, up, across])
    points = middle + up * size[1] / 2 + (shape * np.array(size) / 2) @ axes
    normal = hardware.unit((shape / np.array(size)) @ axes)
    uv = np.stack([shape[..., 0] * size[0], shape[..., 2] * size[2] + shape[..., 1] * size[1]], -1)
    return hardware.wound(points.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*t.shape))


class Stand:
    def __init__(self, foot, face, wide, level):
        right = np.cross(UP, face)
        corners = np.array([[-1, FRONT], [1, FRONT], [1, -REAR], [-1, -REAR]]) * [wide / 2, 1]
        ground = level(foot + corners @ np.array([right, face]))
        slope = np.linalg.lstsq(np.c_[corners, np.ones(4)], ground[:, 1], rcond=None)[0]
        self.up = hardware.unit(UP - right * slope[0] - face * slope[1])
        self.ahead = hardware.unit(face - self.up * (face @ self.up))
        self.right = np.cross(self.up, self.ahead)
        self.base = ground.mean(0) - self.ahead * (FRONT - REAR) / 2
        self.toe = self.base + self.ahead * FRONT
        self.lean = hardware.unit(self.up - self.ahead * 0.16)
        front = hardware.unit(np.cross(self.right, self.lean))
        self.front = front if front @ self.ahead > 0 else -front

    def at(self, x, y, d=0.0):
        return self.toe + self.right * x + self.lean * y + self.front * d

    def on(self, x, back, up=0.0):
        return self.base + self.right * x - self.ahead * back + self.up * up

    def plate(self, x, y, d, size):
        return hardware.block(self.at(x, y, d), (self.right, self.lean, self.front), size)

    def picture(self, picture, wide, low, high, d):
        return picture(np.array([self.at(x, y, d) for x, y in ((-wide / 2, low), (wide / 2, low), (wide / 2, high), (-wide / 2, high))]), self.front)

    def stays(self, half, hinge, thick):
        out = []
        for k in (-half, half):
            top, heel = self.at(k, hinge, -0.05), self.on(k, REAR)
            out += [tube(heel, top, self.right, thick), hardware.rod(self.at(k, 0.4, -0.03), heel + (top - heel) * 0.3, 0.005, 6)]
        return out


def iron(foot, face, style, picture, level=flat, size=BOARD):
    wide, high = size
    stand, half = Stand(foot, face, wide, level), wide / 2 + PIPE / 2
    top = CLEAR + high + PIPE / 2
    frame = [tube(stand.at(k, 0), stand.at(k, top + PIPE / 2), stand.right, PIPE) for k in (-half, half)]
    frame += [tube(stand.at(-half, y), stand.at(half, y), stand.lean, PIPE) for y in (CLEAR - PIPE / 2, top)]
    frame += stand.stays(half - PIPE, CLEAR + high * 0.84, 0.022)
    frame.append(tube(stand.on(-half + PIPE, REAR, 0.05), stand.on(half - PIPE, REAR, 0.05), stand.up, 0.022))
    back = [stand.plate(0, CLEAR + high / 2, 0.006, (wide, high, 0.004))] + [stand.plate(0, CLEAR + high * f, -0.004, (wide, 0.03, 0.016)) for f in (0.33, 0.67)]
    bag = sandbag(stand.on(0, REAR, 0.005), stand.right, stand.up, stand.ahead)
    return {f"sign_{style}": [stand.picture(picture, wide, CLEAR, CLEAR + high, 0.009)], "pipe_green": frame, "steel": back, "car_cover": [bag]}


def resin(foot, face, style, picture, level=flat, size=SLIM):
    wide, high = size
    broad, low, tall = wide + 0.05, CLEAR + 0.03, high + 0.09
    stand = Stand(foot, face, broad, level)
    ring = np.array([[-1, 0], [1, 0], [1, 1], [-1, 1]]) * [broad / 2 - CURVE, tall - 2 * CURVE] + [0, low - 0.03 + CURVE]
    turn = np.concatenate([np.linspace(a, a + np.pi / 2, 5) for a in (np.pi, 1.5 * np.pi, 0, 0.5 * np.pi)])
    edge = np.repeat(ring, 5, 0) + np.c_[np.cos(turn), np.sin(turn)] * CURVE
    faces = []
    for d, sign in ((0.02, 1), (-0.02, -1)):
        points = np.array([stand.at(x, y, d) for x, y in edge])
        k = np.arange(1, len(edge) - 1)
        faces.append(hardware.wound(points, edge.copy(), np.tile(stand.front * sign, (len(edge), 1)), np.c_[np.zeros(len(k), int), k, k + 1]))
    loop = np.r_[np.arange(len(edge)), 0]
    rim = np.stack([[stand.at(*edge[k], d) for k in loop] for d in (0.02, -0.02)], 1).reshape(-1, 3)
    out = np.repeat([stand.right * np.cos(turn[k]) + stand.lean * np.sin(turn[k]) for k in loop], 2, 0)
    faces.append(hardware.wound(rim, np.repeat(edge[loop], 2, 0), out, hardware.lattice(len(loop), 2)))
    legs = [stand.plate(k * (broad / 2 - 0.03), (low + 0.02) / 2, 0.0, (0.05, low + 0.02, 0.034)) for k in (-1, 1)]
    ribs = [stand.plate(k * broad * 0.3, low + tall / 2 - 0.03, -0.026, (0.02, tall - 0.12, 0.014)) for k in (-1, 0, 1)]
    ribs += [stand.plate(0, low + (tall - 0.12) * f, -0.026, (broad - 0.05, 0.02, 0.014)) for f in (0.06, 0.24, 0.42, 0.6, 0.78, 0.96)]
    steel = stand.stays(broad / 2 + 0.012, CLEAR + high * 0.62, 0.018)
    depth = REAR + FRONT - 0.06
    steel += [hardware.block(stand.on(0, (REAR - FRONT) / 2, 0.022), (stand.right, stand.up, stand.ahead), (broad - 0.02, 0.036, depth))]
    steel += [hardware.block(stand.on(k * broad * 0.24, (REAR - FRONT) / 2, 0.052), (stand.right, stand.up, stand.ahead), (broad * 0.36, 0.03, depth * 0.72)) for k in (-1, 1)]
    steel.append(tube(stand.on(-broad / 2 - 0.012, REAR, 0.02), stand.on(broad / 2 + 0.012, REAR, 0.02), stand.up, 0.018))
    return {f"sign_{style}": [stand.picture(picture, wide, low + 0.02, low + 0.02 + high, 0.023)], "pipe_navy": [*faces, *legs, *ribs], "steel": steel}


def folded(foot, face, way, picture, level=flat, size=(0.9, 0.52), spread=0.4):
    wide, slant = size
    stand = Stand(foot + face * (REAR - FRONT) / 2, face, wide, level)
    middle, high = (stand.on(0, FRONT * -1) + stand.on(0, REAR)) / 2, (slant**2 - (spread / 2) ** 2) ** 0.5
    made = {"steel": [], "sash_dark": []}
    for sign, side in ((1, way), (-1, {"right": "left", "left": "right"}[way])):
        out, right = stand.ahead * sign, stand.right * sign
        toe, top = middle + out * spread / 2 + stand.up * 0.03, middle + out * 0.02 + stand.up * high
        lean = hardware.unit(top - toe)
        front = hardware.unit(np.cross(right, lean))
        front = front if front @ out > 0 else -front
        q = np.array([toe - right * wide / 2, toe + right * wide / 2, top + right * wide / 2, top - right * wide / 2])
        made.setdefault(f"sign_fold_{side}", []).append(picture(q + front * 0.004, front))
        made["steel"].append(hardware.block((toe + top) / 2, (right, lean, front), (wide, np.linalg.norm(top - toe), 0.006)))
        made["steel"].append(hardware.block(toe + lean * 0.012 + front * 0.006, (right, lean, front), (wide, 0.022, 0.006)))
        made["sash_dark"].append(hardware.block(toe - stand.up * 0.012, (right, stand.up, out), (wide + 0.02, 0.036, 0.024)))
    made["steel"].append(hardware.rod(middle + stand.up * high - stand.right * wide / 2, middle + stand.up * high + stand.right * wide / 2, 0.021, 10))
    return made


def barricade(foot, face):
    wide, high, spread = BARRICADE
    right = np.cross(UP, face)
    top = foot + UP * high
    legs = [hardware.rod(foot + right * k * wide / 2 + face * j * spread / 2, top + right * k * wide / 2, 0.025, 6) for k in (-0.92, 0.92) for j in (-1, 1)]
    legs += [hardware.rod(foot + right * k * wide / 2 + face * j * spread * 0.4 + UP * 0.15, foot + right * k * wide / 2 - face * j * spread * 0.4 + UP * 0.15, 0.015, 6) for k in (-0.92, 0.92) for j in (-1,)]
    panels = []
    for side in (1, -1):
        lean = hardware.unit(UP * high - face * side * spread / 2)
        out = hardware.unit(np.cross(right, lean)) * side
        out = out if out @ face * side > 0 else -out
        half = right * wide / 2 * side
        low, high_edge = top - lean * 0.28 + out * 0.03, top + out * 0.03
        q = np.array([low - half, low + half, high_edge + half, high_edge - half])
        panels.append(hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(out, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return {"barricade": panels, "barricade_leg": legs}


def chained(foot, high=0.7, thick=0.011):
    high = high or 0.7
    posts = [hardware.lathe(at, UP, [0.038, 0.038, 0.03, 0.0], [-0.4, high, high + 0.02, high + 0.026], 14) for at in foot]
    collars = [hardware.lathe(at, UP, [0.09, 0.085, 0.045], [-0.05, 0.015, 0.03], 14) for at in foot]
    links = []
    for a, b in pairwise(foot):
        t = np.linspace(0, 1, 25)[:, None]
        path = a + (b - a) * t + UP * (high - 0.08 - 0.09 * np.linalg.norm(b - a) * 4 / 3 * t * (1 - t))
        links += [hardware.rod(p, q, thick, 6) for p, q in pairwise(path)]
    return {"beam_white": posts, "wall_concrete": collars, "steel": links}


def closure(foot, face, picture, level=flat, boards=(("closed", iron), ("works", resin)), arrow=""):
    a, b = foot[0], foot[-1]
    way = hardware.unit((b - a) * [1, 0, 1])
    made = {"cone": [part for at in foot for part in cone(at)], "bar": [bar(p, q) for p, q in pairwise(foot)], "lamp_cone": [lamp(at) for at in foot[::2]]}
    boards = boards[: len(foot) - 1]
    middle = min((len(foot) - 1) // 2, len(foot) - 1 - len(boards))
    for i, (style, make) in enumerate(boards, middle):
        at = (foot[i] + foot[i + 1]) / 2
        for name, parts in make(at + face * 0.55, face, style, picture, level).items():
            made.setdefault(name, []).extend(parts)
    if arrow and middle > 0:
        at = (foot[middle - 1] + foot[middle]) / 2 + face * 0.6
        for name, parts in folded(at, face, arrow, picture, level).items():
            made.setdefault(name, []).extend(parts)
    if middle > 1:
        at = (foot[middle - 2] + foot[middle - 1]) / 2 + face * 0.55
        for name, parts in iron(at, face, "repair", picture, level, WIDE).items():
            made.setdefault(name, []).extend(parts)
    return made, [a - way * 1.0, b + way * 1.0]


def curtain(line, low, high):
    return [hardware.slab(line - UP * low, line + UP * high)]


def outlines(road, shapes, beside_road=BESIDE_ROAD, beside_junction=BESIDE_JUNCTION, more=()):
    roads = [np.r_[one.left, one.right[::-1]] for one in (road, *more)]
    rings = [*roads, *shapes]
    lo, hi = np.min([r.min(0) for r in rings], 0) - 12, np.max([r.max(0) for r in rings], 0) + 12
    size = np.ceil((hi - lo) / CELL).astype(int)
    whole = np.zeros(size[::-1], bool)
    for k, ring in enumerate(rings):
        image = Image.new("1", tuple(int(v) for v in size))
        ImageDraw.Draw(image).polygon([tuple(p) for p in (ring - lo) / CELL], fill=1)
        reach = round((beside_road if k < len(roads) else beside_junction) / CELL)
        low = np.maximum(((ring.min(0) - lo) / CELL).astype(int) - reach - 2, 0)
        high = ((ring.max(0) - lo) / CELL).astype(int) + reach + 3
        window = slice(low[1], high[1]), slice(low[0], high[0])
        whole[window] |= distance_transform_edt(~np.asarray(image)[window]) <= reach
    parts, count = label(whole)
    whole = parts == 1 + np.argmax(np.bincount(parts.ravel())[1 : count + 1])
    filled = binary_fill_holes(whole)
    holes, count = label(filled & ~whole)
    wide = 1 + np.flatnonzero(np.bincount(holes.ravel())[1 : count + 1] * CELL**2 > YARD)
    return [softened(traced(mask)) * CELL + lo for mask in (filled, *(holes == k for k in wide))]


def softened(line):
    line = gaussian_filter1d(line, 3.0, axis=0, mode="wrap")[::4]
    return np.r_[line, line[:1]]


def traced(mask):
    m = np.pad(mask, 1)
    steps = {}
    for (dy, dx), (a, b) in {(0, 1): ((1, 1), (0, 1)), (0, -1): ((0, 0), (1, 0)), (1, 0): ((1, 0), (1, 1)), (-1, 0): ((0, 1), (0, 0))}.items():
        y, x = np.nonzero(m & ~np.roll(m, (-dy, -dx), (0, 1)))
        for i, j in zip(y.tolist(), x.tolist(), strict=True):
            steps.setdefault((i + a[0], j + a[1]), []).append((i + b[0], j + b[1]))
    start = min(steps)
    line, at = [start], steps[start].pop()
    while at != start:
        line.append(at)
        at = steps[at].pop()
    return np.array(line, float)[:, ::-1] - 1


def enclosure(road, shapes, floor, origin, more=()):
    rings = outlines(road, shapes, more=more)
    line = np.concatenate(rings)
    z = floor.sample(line[:, 0], line[:, 1])
    centre, level = (np.concatenate(parts) for parts in zip(*((one.centre, one.heights.mean(1)) for one in (road, *more)), strict=True))
    rims = [np.concatenate([np.linspace(a, b, max(int(np.hypot(*(b - a))), 2)) for a, b in zip(shape, np.roll(shape, -1, 0))]) for shape in shapes]
    if rims:
        rims = np.concatenate(rims)
        away, at = cKDTree(centre).query(rims)
        ground = floor.sample(rims[:, 0], rims[:, 1])
        ground = np.where(away < BRIDGE, np.fmax(ground, level[at]), ground)
        centre, level = np.r_[centre, rims], np.r_[level, ground]
        centre, level = centre[np.isfinite(level)], level[np.isfinite(level)]
    beside = level[cKDTree(centre).query(line)[1]]
    z = np.where(np.isfinite(z), z, beside)
    path = to_track(np.c_[line, z], origin)
    upper = np.array([level[near].max() if near else low for near, low in zip(cKDTree(centre).query_ball_point(line, OVERLOOK, workers=-1), beside, strict=True)])
    high = np.maximum(np.maximum(beside, upper) - z, 0)[:, None] + WALL_HIGH
    cuts = np.cumsum([len(ring) for ring in rings])[:-1]
    return [part for run, tall in zip(np.split(path, cuts), np.split(high, cuts), strict=True) for part in curtain(run, WALL_DEEP, tall)]
