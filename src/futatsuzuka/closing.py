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


def board(foot, face, style, picture):
    wide, high = BOARD
    right = np.cross(UP, face)
    lean = hardware.unit(UP - face * 0.16)
    front = hardware.unit(np.cross(right, lean))
    front = front if front @ face > 0 else -front
    low = foot + face * 0.16 + UP * 0.18
    centre = low + lean * high / 2
    q = centre + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([right * wide / 2, lean * high / 2])
    steel = [hardware.block(centre - front * 0.02, (right, lean, front), (wide, high, 0.02))]
    for k in (-0.5, 0.5):
        side = foot + right * k * (wide - 0.04)
        top = side + face * 0.16 + UP * 0.18 + lean * high * 0.92 - front * 0.045
        steel += [hardware.rod(side + face * 0.15 - UP * 0.15, top, 0.014, 8), hardware.rod(side - face * 0.46 - UP * 0.15, top, 0.014, 8)]
    return {f"sign_{style}": [picture(q + front * 0.004, front)], "steel": steel}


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


def closure(foot, face, picture, boards=("closed", "works")):
    a, b = foot[0], foot[-1]
    way = hardware.unit((b - a) * [1, 0, 1])
    made = {"cone": [part for at in foot for part in cone(at)], "bar": [bar(p, q) for p, q in pairwise(foot)], "lamp_cone": [lamp(at) for at in foot[::2]]}
    middle = (len(foot) - 1) // 2
    for k, style in enumerate(boards):
        i = np.clip(middle + k, 0, len(foot) - 2)
        at = (foot[i] + foot[i + 1]) / 2
        for name, parts in board(at + face * 0.55, face, style, picture).items():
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
