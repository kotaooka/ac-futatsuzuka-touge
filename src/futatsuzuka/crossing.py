from itertools import pairwise

import numpy as np

from . import hardware

UP = hardware.UP
QUAD = np.array([[0, 1, 2], [0, 2, 3]])
GUARD_LONG, GUARD_HIGH = 2.0, 0.86
GUARDS = {"beam": (1.55, 0.062, (0.09, 0.34)), "board": (1.1, 0.068, (0.11, 0.37))}
DISC = 0.3
CUT = {
    "halt": ([(-0.5, 0.5), (0.5, 0.5), (0.0, -0.5)], 0.8, 0.7),
    "crosswalk": ([(-0.045, 0.485), (0.0, 0.5), (0.045, 0.485), (0.495, -0.42), (0.49, -0.47), (0.45, -0.5), (-0.45, -0.5), (-0.49, -0.47), (-0.495, -0.42)], 0.76, 0.76),
    "within": ([(-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)], 0.6, 0.16),
}
CUT["schoolcross"] = CUT["crosswalk"]
STACK = 0.64
SHAPES = {"akigawa": (1.56, 0.42, True, True), "nagatabashi": (1.54, 0.42, False, True)}
TIP = 0.36
THICK = 0.16


def plate(centre, face, wide, high, thick=0.03):
    right = np.cross(UP, face)
    q = centre + face * thick / 2 + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([right * wide / 2, UP * high / 2])
    return hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(face, (4, 1)), QUAD.copy())


def board(centre, face, wide, high, name, back=None):
    out = {f"sign_{name}": [plate(centre, face, wide, high, 0.07)], "steel": [hardware.block(centre, (np.cross(UP, face), UP, face), (wide, high, 0.04))]}
    if back:
        out.setdefault(f"sign_{back}", []).append(plate(centre, -face, wide, high, 0.07))
    return out


def merged(*groups):
    out = {}
    for group in groups:
        for name, parts in group.items():
            out.setdefault(name, []).extend(parts)
    return out


def pointed(centre, face, style, back=False):
    wide, high, left, right = SHAPES[style]
    out = face
    if back:
        face, left, right = -face, right, left
    if style != "akigawa":
        left, right = not back, back
    side, tip = np.cross(UP, face), high * TIP
    x0, x1, h = -wide / 2, wide / 2, high / 2
    ring = [(x0 + tip * left, -h), (x1 - tip * right, -h)] + ([(x1, 0)] if right else []) + [(x1 - tip * right, h), (x0 + tip * left, h)] + ([(x0, 0)] if left else [])
    ring = np.array(ring, float)
    p = centre + face * THICK / 2 + ring[:, :1] * side + ring[:, 1:] * UP
    k = np.arange(1, len(ring) - 1)
    uv = np.c_[ring[:, 0] / wide + 0.5, 0.5 - ring[:, 1] / high]
    plate = hardware.wound(p, uv, np.tile(face, (len(p), 1)), np.c_[np.zeros(len(k), int), k, k + 1])
    if back:
        return plate, None
    a, b = p, np.roll(p, -1, 0)
    n = np.cross(b - a, out)
    n /= np.linalg.norm(n, axis=1)[:, None]
    n *= np.sign(((a + b) / 2 - p.mean(0)) @ n.T).diagonal()[:, None]
    q = np.stack([a, b, b - out * THICK, a - out * THICK], 1)
    t = (QUAD[None] + 4 * np.arange(len(p))[:, None, None]).reshape(-1, 3)
    return plate, hardware.wound(q.reshape(-1, 3), np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (len(p), 1)).astype(float), np.repeat(n, 4, 0), t)


def route(foot, high, face, style, wide=1.46, tall=1.22, reach=1.5):
    side, back = np.cross(UP, face), face * 0.13
    out = {"steel": [hardware.lathe(foot, UP, [0.085, 0.085, 0.0], [-0.6, high - 0.14, high - 0.12], 18)]}
    for drop in (0.4, 1.04):
        level = foot + UP * (high - drop) + back
        out["steel"] += [hardware.rod(level - side * 0.16, level + side * (reach + wide * 0.4), 0.03, 10), hardware.block(level - back * 0.5, (side, UP, face), (0.24, 0.09, 0.2))]
    return merged(out, board(foot + side * reach + UP * (high - tall / 2) + face * 0.19, face, wide, tall, style))


def striped(foot, high, width=0.12):
    return hardware.block(foot + UP * high / 2, (np.array([1.0, 0, 0]), UP, np.array([0, 0, 1.0])), (width, high, width))


def guide(foot, high, face, turned, style=""):
    out = {"beam_white": [hardware.rod(foot - UP * 0.5, foot + UP * (high + 0.12), 0.048, 16)]}
    out["sign_hazard"] = [hardware.lathe(foot + UP * 0.9, UP, [0.048, 0.048], [0.0, 0.85], 14, u=(0.0, 0.25), v=[1.0, 0.0])]
    for key, look, y in (("akigawa", face, high), ("nagatabashi", turned, high - 0.45))[: 1 if style == "single" else 2]:
        centre = foot + UP * y
        for back in (False, True):
            name = f"sign_guide_{key}" + ("_back" if back and key != "akigawa" else "")
            front, edge = pointed(centre, look, key, back)
            out.setdefault(name, []).append(front)
            if edge:
                out.setdefault("sash_dark", []).append(edge)
    return out


def bolts(centre, face, places, radius=0.017):
    side = np.cross(UP, face)
    return [hardware.lathe(centre + side * x + UP * y, face, [radius, radius, radius * 0.55, 0.0], [-0.02, 0.008, 0.015, 0.016], 8) for x, y in places]


def capped(foot, axes, wide, high, bury=0.35):
    side, _, face = axes
    body = hardware.block(foot + UP * (high - bury) / 2, axes, (wide, high + bury, wide))
    rings = []
    for inset, lift in ((-0.006, 0.0), (-0.006, 0.012), (0.012, 0.026)):
        half = wide / 2 - inset
        rings.append(foot + UP * (high + lift) + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([side * half, face * half]))
    parts = [body]
    for low, top in pairwise(rings):
        for k in range(4):
            q = np.array([low[k], low[(k + 1) % 4], top[(k + 1) % 4], top[k]])
            n = hardware.unit(np.cross(q[1] - q[0], q[2] - q[0]))
            n = n if n @ (q.mean(0) - foot * [1, 0, 1] - UP * q[:, 1].mean()) >= 0 else -n
            parts.append(hardware.wound(q, np.full((4, 2), 0.3), np.tile(n, (4, 1)), QUAD.copy()))
    parts.append(hardware.wound(rings[-1], np.full((4, 2), 0.3), np.tile(UP, (4, 1)), QUAD.copy()))
    return parts


def guard(foot, face, style):
    way = np.cross(UP, face)
    axes = (way, UP, face)
    if style in GUARDS:
        return bumper(foot, axes, style)
    ends = foot + way * np.array([[-1], [1]]) * (GUARD_LONG / 2 - 0.08)
    out = {"beam_white": [part for at in ends for part in capped(at, axes, 0.12, GUARD_HIGH)], "bolt": []}
    for y in (0.68, 0.36):
        out["beam_white"].append(hardware.block(foot + UP * y, axes, (GUARD_LONG - 0.2, 0.17, 0.05)))
        out.setdefault("sign_guard_planks", []).append(plate(foot + UP * y, face, GUARD_LONG - 0.24, 0.13, 0.06))
        out["bolt"] += bolts(foot + UP * y + face * 0.031, face, [(sign * (GUARD_LONG / 2 - 0.2), drop) for sign in (-1, 1) for drop in (-0.045, 0.045)])
    return out


def bumper(foot, axes, style):
    way, _, face = axes
    long, radius, columns = GUARDS[style]
    ends = foot + way * np.array([[-1], [1]]) * (long / 2 - radius - 0.008)
    lip = radius + 0.008
    shape = [radius, radius, lip, lip, radius * 0.8, 0.0], [-0.35, GUARD_HIGH - 0.016, GUARD_HIGH - 0.016, GUARD_HIGH, GUARD_HIGH + 0.014, GUARD_HIGH + 0.018]
    reach = long / 2 - 2 * radius
    path = np.linspace(foot - way * reach, foot + way * reach, 9) + face * 0.012 + UP * 0.05
    out = {
        "beam_white": [hardware.lathe(at, UP, *shape, 20) for at in ends] + [hardware.beam(path, np.tile(face, (9, 1)), np.linspace(0, reach / 2, 9))],
        "wall_concrete": [hardware.block(at + UP * 0.002, axes, (0.3, 0.012, 0.3)) for at in ends],
    }
    top = foot + UP * (0.05 + hardware.BEAM_TOP) + face * 0.012
    rows = ((0.055, 0.045), (0.175, hardware.VALLEY), (0.295, 0.045))
    if style == "beam":
        columns = (reach - 0.07, reach - 0.3)
    out["bolt"] = [part for drop, deep in rows for part in bolts(top + face * deep, face, [(sign * x, -drop) for sign in (-1, 1) for x in columns])]
    side = ends[1]
    out["sign_hazard"] = [plate(side + UP * 0.46 + way * (radius + 0.004), way, 0.07, 0.72, 0.004)]
    return out


def cut(centre, face, ring, wide, tall):
    ring = np.array(ring, float)
    p = centre + ring[:, :1] * wide * np.cross(UP, face) + ring[:, 1:] * tall * UP
    k = np.arange(1, len(ring) - 1)
    return hardware.wound(p, np.c_[ring[:, 0] + 0.5, 0.5 - ring[:, 1]], np.tile(face, (len(p), 1)), np.c_[np.zeros(len(k), int), k, k + 1])


def discs(foot, high, face, style, disc):
    names, bare = style.removesuffix("_bare").split("/"), style.endswith("_bare")
    out = {"steel": [] if bare else [hardware.rod(foot - UP * 0.5, foot + UP * (high + 0.35), 0.035, 10)]}
    y = high
    for name in names:
        centre = foot + UP * y + face * (0.13 if bare else 0.07)
        y -= STACK
        if name in CUT:
            ring, wide, tall = CUT[name]
            centre = centre + UP * (DISC - tall / 2)
            y += STACK - tall - 0.04
            out.setdefault(f"sign_{name}", []).append(cut(centre + face * 0.012, face, ring, wide, tall))
            out["steel"] += [cut(centre, -face, ring, wide, tall), hardware.rod(centre, centre - face * 0.09, 0.02, 6)]
            continue
        out.setdefault(f"sign_{name}", []).append(disc(centre + face * 0.012, face, 0, DISC))
        out["steel"].append(disc(centre, -face, 0, DISC))
        out["steel"].append(hardware.rod(centre, centre - face * 0.09, 0.02, 6))
    return out


def streetlight(foot, high, face, style):
    skin = {"brown": "sash_dark", "white": "beam_white", "grey": "steel"}[style]
    top, side = foot + UP * high, np.cross(UP, face)
    axes = (side, UP, face)
    made = {
        skin: [
            hardware.lathe(foot, UP, [0.085, 0.085, 0.062, 0.045, 0.045, 0.0], [-0.4, 1.1, 1.16, high, high + 0.03, high + 0.04], 18),
            hardware.block(foot + UP * 0.012, axes, (0.3, 0.024, 0.3)),
            hardware.lathe(foot, UP, [0.092, 0.092], [2.35, 2.41], 18),
            hardware.block(foot + UP * 0.62 + face * 0.084, axes, (0.075, 0.3, 0.012)),
            hardware.rod(top - UP * 0.06, top - UP * 0.02 + face * 0.34, 0.028, 10),
        ],
        "bolt": [hardware.lathe(foot + side * x + face * z, UP, [0.014, 0.014, 0.0], [0.0, 0.05, 0.052], 6) for x in (-0.115, 0.115) for z in (-0.115, 0.115)],
    }
    made["lamp_body"] = [hardware.block(top + face * 0.62, axes, (0.3, 0.05, 0.62)), hardware.block(top + UP * 0.035 + face * 0.56, axes, (0.2, 0.03, 0.4))]
    under = top - UP * 0.055 + face * 0.64
    q = under + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([side * 0.12, face * 0.25])
    made["lamp_glow"] = [hardware.wound(q, np.full((4, 2), 0.5), np.tile(-UP, (4, 1)), QUAD.copy())]
    made["lamp_side"] = glazed(q, UP)
    return made


def glazed(ring, up, tall=0.03):
    middle = ring.mean(0)
    return [hardware.wound(np.array([a, b, b + up * tall, a + up * tall]), np.full((4, 2), 0.5), np.tile(hardware.unit((a + b) / 2 - middle), (4, 1)), QUAD.copy()) for a, b in zip(ring, np.roll(ring, -1, 0), strict=True)]


def gantry(foot, high, face, style):
    level, reach = foot + UP * (high - 1.2), 3.6
    side = np.cross(UP, face)
    steel = [hardware.lathe(foot, UP, [0.13, 0.12, 0.1, 0.0], [-0.6, 0.0, high, high + 0.02], 16), hardware.rod(level, level + face * reach, 0.045, 10)]
    white = [hardware.block(foot + face * 0.2 + UP * 1.5, (side, UP, face), (0.42, 0.75, 0.25))]
    if style == "brace":
        steel += [hardware.rod(level - UP * 0.8, level + face * 1.1, 0.03, 8), hardware.rod(foot + UP * (high - 0.1), level + face * 2.7, 0.012, 6)]
        steel += [hardware.block(level + face * reach * 0.6 - UP * 0.16, (side, UP, face), (0.16, 0.2, 0.32))]
    else:
        for share in (0.48, 0.98):
            white.append(hardware.block(level + face * reach * share + UP * 0.24, (side, UP, face), (0.24, 0.34, 0.24)))
            steel.append(hardware.rod(level + face * reach * share, level + face * reach * share + UP * 0.1, 0.03, 8))
    return {"steel": steel, "beam_white": white}


def signal_extras(head, foot, face, words, joint=None):
    joint = head if joint is None else joint
    way = hardware.unit((foot - joint) * [1, 0, 1])
    look = hardware.unit(np.cross(way, UP))
    look = look if look @ face > 0 else -look
    line = joint * [1, 0, 1] + UP * head[1] + look * 0.09
    right = np.cross(UP, face)
    groups = []
    if "timed" in words:
        groups.append(board(line + way * 0.32 + UP * 0.02, look, 0.46, 0.62, "timed"))
    names = [word.partition("_")[2] or "kayakubo" for word in words if word.startswith("name")]
    if "above" in words:
        groups.append(board(head + UP * 0.53, face, 1.3, 0.6, f"{(names or ['kayakubo'])[0]}_tall"))
        groups.append({"steel": [hardware.rod(head + right * k - face * 0.1, head + right * k + UP * 0.8 - face * 0.05, 0.02, 6) for k in (-0.4, 0.4)]})
    else:
        groups += [board(line + way * 1.23 + UP * 0.04, look, 1.3, 0.6, f"{place}_tall") for place in names]
    if "cycle" in words:
        groups.append(board(head - UP * 0.36, face, 1.0, 0.26, "cycle"))
    return merged(*groups) if groups else {}
