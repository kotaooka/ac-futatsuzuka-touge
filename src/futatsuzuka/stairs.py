from itertools import pairwise

import numpy as np

from . import hardware

UP = np.array([0.0, 1.0, 0.0])
RISE = 0.15
DEEP = 0.7
KERB = (0.18, 0.16)
RAILS = (0.45, 0.85)
POSTS = 1.6


def tread(a, b, wide, top, look=0.0):
    way = hardware.unit((b - a) * [1, 0, 1])
    long = np.hypot(*(b - a)[[0, 2]])
    middle = (a + b) / 2 * [1, 0, 1] + UP * (top - DEEP / 2)
    return hardware.block(middle, (np.cross(UP, way), UP, way), (wide, DEEP, long + look))


def stairs(nodes, wide):
    made = {"walk_plain": [], "wall_concrete": [], "beam_white": [], "gas_yellow": []}
    for a, b in pairwise(nodes):
        way = hardware.unit((b - a) * [1, 0, 1])
        side = np.cross(UP, way)
        climb = b[1] - a[1]
        count = max(round(climb / RISE), 1) if climb > RISE else 1
        cuts = np.linspace(a, b, count + 1)
        for k in range(count):
            made["walk_plain"].append(tread(cuts[k], cuts[k + 1], wide, a[1] + climb * (k + 1) / count, 0.03))
        if count == 1:
            continue
        for end, sign in ((a, -1), (b, 1)):
            strip = end * [1, 0, 1] + way * sign * 0.35 + UP * (end[1] + 0.002)
            made["gas_yellow"].append(hardware.block(strip, (side, UP, way), (wide - 0.3, 0.012, 0.3)))
        posts = max(round(np.hypot(*(b - a)[[0, 2]]) / POSTS), 1)
        for sign in (-1, 1):
            edge = side * sign * (wide / 2 + KERB[0] / 2)
            low, high = a + edge + UP * KERB[1], b + edge + UP * KERB[1]
            slope = hardware.unit(high - low)
            above = np.cross(slope, side)
            above = above * np.sign(above[1])
            made["wall_concrete"].append(hardware.block((low + high) / 2 - above * DEEP / 2, (side, above, slope), (KERB[0], DEEP, np.linalg.norm(high - low) + 0.1)))
            for foot in np.linspace(low, high, posts + 1):
                made["beam_white"].append(hardware.rod(foot - UP * 0.1, foot + UP * RAILS[-1], 0.024, 10))
            for lift in RAILS:
                made["beam_white"].append(hardware.rod(low + UP * lift - slope * 0.15, high + UP * lift + slope * 0.15, 0.021, 10))
    return made
