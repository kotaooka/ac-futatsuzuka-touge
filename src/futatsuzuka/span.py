from itertools import pairwise

import numpy as np

from . import hardware, pavement
from .crossing import DISC
from .garden import tube
from .mesh import to_track

UP = hardware.UP
KERB = 3.35
RAIL = 3.6
PARAPET = 5.55
EDGE = 5.8
WALK = 0.2
JOINT = 1.0
PLATE = 0.012
NARROW = 0.3
TOPS = {"brick": "brick_walk", "road": "lane"}


def framed(path):
    way = hardware.unit(np.gradient(path, axis=0) * [1, 0, 1])
    return np.cross(way, UP), np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def extruded(path, ring, sheet=2.0, caps=True):
    side, run = framed(path)
    ring = np.asarray(ring, float)
    area = (ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]).sum()
    ring = ring if area > 0 else ring[::-1]
    out, along = [], 0.0
    at = lambda q: path + side * q[0] + UP * q[1]
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        wide = np.hypot(*(b - a))
        n = side * (b - a)[1] / wide - UP * (b - a)[0] / wide
        p = np.stack([at(a), at(b)], 1)
        uv = np.stack([np.repeat(run[:, None], 2, 1), np.tile([along, along + wide], (len(run), 1))], -1) / sheet
        out.append(hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), np.repeat(n, 2, 0), hardware.lattice(len(path), 2)))
        along += wide
    if caps:
        fan = np.array([[0, k, k + 1] for k in range(1, len(ring) - 1)])
        for k, sign in ((0, -1), (-1, 1)):
            p = path[k] + side[k] * ring[:, :1] + UP * ring[:, 1:]
            out.append(hardware.wound(p, ring / sheet, np.tile(np.cross(UP, side[k]) * sign, (len(ring), 1)), fan))
    return out


def box(x, y, wide, high):
    return [[x - wide / 2, y - high / 2], [x + wide / 2, y - high / 2], [x + wide / 2, y + high / 2], [x - wide / 2, y + high / 2]]


def shifted(path, x, y):
    return path + framed(path)[0] * x + UP * y


def spaced(path, step):
    run = framed(path)[1]
    at = np.linspace(0, run[-1], max(round(run[-1] / step), 1) + 1)
    return np.stack([np.interp(at, run, path[:, k]) for k in range(3)], -1)


def deck(path, wide, deep, style=""):
    if style == "under":
        return {"wall_concrete": extruded(path, box(0, -0.2 - deep / 2, wide, deep))}
    a, b = sorted((0.0, wide))
    body = extruded(path, [[a, -deep], [b, -deep], [b, 0.15], [a, 0.15]])
    top = max(range(4), key=lambda k: body[k][2][0, 1])
    return {TOPS.get(style, "walk_plain"): [body.pop(top)], "wall_concrete": body}


def outlines(things, more=0.0):
    out = []
    for thing in things:
        if thing.kind != "deck":
            continue
        path = to_track(thing.points, (0, 0))
        a, b = (-thing.base / 2, thing.base / 2) if thing.style == "under" else sorted((0.0, thing.base))
        ring = np.concatenate([shifted(path, a - more, 0), shifted(path, b + more, 0)[::-1]])
        out.append(np.c_[ring[:, 0], -ring[:, 2]])
    return out


def walks(things):
    out = []
    for thing in things:
        if thing.kind == "deck" and thing.style != "under":
            out.append((to_track(thing.points, (0, 0)), thing.base, 0.15, thing.style))
        elif thing.kind == "bridge":
            path = to_track(thing.points, (0, 0))
            out += [(shifted(path, sign * KERB, 0), sign * (EDGE - KERB), WALK, "") for sign in (1, -1)]
    return out


def joints(things, floor, origin, reach=JOINT, most=0.4):
    out, sides = {}, []
    for path, base, high, style in walks(things):
        side = framed(path)[0]
        for k, inner in ((0, 1), (-1, -2)):
            way = hardware.unit((path[k] - path[inner]) * [1, 0, 1])
            across = np.linspace(0.0, 1.0, 9)[:, None] * base * side[k]
            near = path[k] - way * 0.12 + across + UP * (high + PLATE)
            rows = [near]
            for ahead in np.arange(0.1, reach + 0.01, 0.15):
                spot = path[k] + way * ahead + across
                level = floor.sample(spot[:, 0] + origin[0], origin[1] - spot[:, 2])
                rows.append(np.c_[spot[:, 0], level + PLATE, spot[:, 2]])
            rows = np.stack(rows)
            wide = np.abs(rows[1:, :, 1] - near[:, 1]).min(0) < most
            count = len(wide) if wide.all() else int(np.argmin(wide))
            if count < 4:
                continue
            rows, near = rows[:, :count], near[:count]
            flat = np.abs(rows[1:, :, 1] - near[:, 1]).max(1) < most
            landed = np.flatnonzero(flat & (np.ptp(rows[1:, :, 1], axis=1) < 0.12))
            if not len(landed):
                continue
            level = np.abs(rows[1:, :, 1] - near[:, 1]).max(1) < 0.06
            last = landed[min(1, len(landed) - 1)] + 1 if level[landed[0]] else landed[-1] + 1
            far = rows[last]
            share = np.linspace(0, 1, 5)[:, None, None]
            p = near + (far - near) * share
            top = np.max([rows[1 : last + 1, :, 1].max(0) - far[:, 1], np.zeros(count)], axis=0)
            p[1:-1, :, 1] += np.minimum(top, PLATE)
            run = np.linalg.norm(p - p[:, :1], axis=-1)
            uv = np.stack([run, np.broadcast_to(np.linalg.norm(p[:, 0] - p[0, 0], axis=-1)[:, None], run.shape)], -1) / 2.0
            out.setdefault(TOPS.get(style, "walk_plain"), []).append(hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), np.tile(UP, (p.shape[0] * p.shape[1], 1)), hardware.lattice(5, count)))
            for edge, sign in ((0, -1), (-1, 1)):
                rim = np.stack([p[:, edge], p[:, edge] - UP * NARROW], 1).reshape(-1, 3)
                face = np.tile(side[k] * np.sign(base) * sign, (len(rim), 1))
                sides.append(hardware.wound(rim, np.c_[np.repeat(uv[:, 0, 1], 2), np.tile([0.0, NARROW / 2], len(p))], face, hardware.lattice(5, 2)))
    return out | ({"wall_concrete": sides} if sides else {})


def floors(things):
    walks = [deck(to_track(thing.points, (0, 0)), thing.base, thing.high, thing.style) for thing in things if thing.kind == "deck" and thing.style != "under"]
    return [part for made in walks for name in ("walk_plain", "brick_walk", "lane") for part in made.get(name, [])]


def balustrade(foot, high, gap=0.13):
    out = []
    for at, way in zip(foot, hardware.unit(np.gradient(foot, axis=0) * [1, 0, 1]), strict=True):
        out.append(hardware.block(at + UP * (high - 0.45) / 2, (way, UP, np.cross(way, UP)), (0.075, high + 0.35, 0.075)))
    for a, b in pairwise(foot):
        long, way = np.linalg.norm(b - a), hardware.unit(b - a)
        axes = (way, hardware.unit(np.cross(np.cross(way, UP), way)), hardware.unit(np.cross(way, UP)))
        middle = (a + b) / 2
        out += [hardware.block(middle + UP * y, axes, (long, deep, wide)) for y, deep, wide in ((high, 0.05, 0.13), (high - 0.12, 0.035, 0.04), (0.13, 0.04, 0.045))]
        count = max(round((long - 0.075) / gap), 1)
        for f in np.arange(1, count) / count:
            at = a + (b - a) * f
            out.append(hardware.block(at + UP * (high + 0.01) / 2, (way, UP, axes[2]), (0.032, high - 0.27, 0.012)))
    return {"pipe_sky": out}


def looped(foot, high, pair=0.16):
    steel = []
    ways = hardware.unit(np.gradient(foot, axis=0) * [1, 0, 1])
    turn = np.linspace(-np.pi / 2, np.pi / 2, 13)
    top, low = high - 0.1, high * 0.42
    middle, reach = (top + low) / 2, (top - low) / 2
    for at, way in zip(foot, ways, strict=True):
        for k in (-1, 1):
            post = at + way * k * pair / 2
            steel.append(hardware.rod(post - UP * 0.2, post + UP * high, 0.03, 12))
            steel.append(hardware.lathe(post, UP, [0.034, 0.038, 0.034, 0.02, 0.0], [high - 0.005, high + 0.018, high + 0.036, high + 0.048, high + 0.052], 12))
    for (a, b), (u, v) in zip(pairwise(foot), pairwise(ways), strict=True):
        a, b = a + u * (pair / 2 + 0.03), b - v * (pair / 2 + 0.03)
        way = hardware.unit(b - a)
        bow = np.stack([np.cos(turn), np.sin(turn)], -1) * reach
        left = a + way * (reach - bow[::-1, :1]) + UP * (middle + bow[::-1, 1:])
        right = b - way * (reach - bow[:, :1]) + UP * (middle + bow[:, 1:])
        steel.append(tube(np.concatenate([left, right, left[:1]]), 0.024))
    return {"pipe_sage": steel}


def bridge(path):
    out = {"walk_plain": [], "wall_concrete": [], "pipe_sage": []}
    side = framed(path)[0]
    out["wall_concrete"] += extruded(path, [[-EDGE, -0.45], [EDGE, -0.45], [EDGE, -0.2], [-EDGE, -0.2]])
    for x in (-4.5, -1.5, 1.5, 4.5):
        out["pipe_sage"] += extruded(path, box(x, -0.92, 0.03, 0.94)) + extruded(path, box(x, -1.38, 0.34, 0.04))
    for sign in (1, -1):
        a, b = sorted((sign * KERB, sign * EDGE))
        body = extruded(path, [[a, -0.2], [b, -0.2], [b, WALK], [a, WALK]])
        top = max(range(4), key=lambda k: body[k][2][0, 1])
        out["walk_plain"].append(body.pop(top))
        out["wall_concrete"] += body
        outer = spaced(shifted(path, sign * PARAPET, WALK), 2.0)
        fence = pavement.pickets(outer, 1.06, 0.125)["pipe_white"]
        out["pipe_sage"] += fence + extruded(shifted(path, sign * PARAPET, WALK), box(0, 1.06, 0.1, 0.07))
        inner = shifted(path, sign * RAIL, WALK)
        out["pipe_sage"] += extruded(inner, box(0, 0.7, 0.13, 0.1))
        for y in (0.2, 0.42):
            out["pipe_sage"] += extruded(inner, box(-sign * 0.03, y, 0.05, 0.11))
        posts = spaced(inner, 2.0)
        for at, right in zip(posts, framed(posts)[0], strict=True):
            axes = (right, UP, np.cross(right, UP))
            out["pipe_sage"].append(hardware.block(at + UP * 0.33 + right * sign * 0.05, axes, (0.12, 0.7, 0.1)))
        for k in (0, -1):
            axes = (side[k], UP, np.cross(side[k], UP))
            out["wall_concrete"].append(hardware.block(path[k] + side[k] * sign * PARAPET + UP * 0.5, axes, (0.5, 1.6, 0.5), uv=(0.5, 0.5), spread=0.25))
    for k, inward in ((0, 1), (-1, -1)):
        way = np.cross(UP, side[k])
        block = np.stack([path[k] + way * inward * f for f in (-0.6, 2.4)][::inward])
        out["wall_concrete"] += extruded(block, [[-EDGE, -9.8], [EDGE, -9.8], [EDGE, -0.45], [-EDGE, -0.45]])
    return out


def lattice(a, b, rise, count, radius):
    f = np.linspace(0, 1, count + 1)
    low = a + (b - a) * f[:, None]
    high = low + rise
    rods = [tube(np.stack([p[0], p.mean(0), p[-1]]), radius * 1.6, 8) for p in (low, high)]
    for k in range(count):
        pair = (low[k], high[k + 1]) if k % 2 else (high[k], low[k + 1])
        rods += [hardware.rod(*pair, radius, 6), hardware.rod(low[k], high[k], radius, 6)]
    return [*rods, hardware.rod(low[-1], high[-1], radius, 6)]


def plate(centre, face, name, disc, out):
    out.setdefault(f"sign_{name}", []).append(disc(centre + face * 0.014, face, 0, DISC))
    out.setdefault("steel", []).append(disc(centre, -face, 0, DISC))


def screen(centre, face, wide, tall, name, out):
    from .structures import picture

    axes = (np.cross(UP, face), UP, face)
    out.setdefault(name, []).append(picture(centre + face * 0.02, face, wide, tall))
    for across, up, size in ((0, tall / 2 + 0.02, (wide + 0.08, 0.04, 0.05)), (0, -tall / 2 - 0.02, (wide + 0.08, 0.04, 0.05)), (wide / 2 + 0.02, 0, (0.04, tall, 0.05)), (-wide / 2 - 0.02, 0, (0.04, tall, 0.05))):
        out["steel"].append(hardware.block(centre + axes[0] * across + UP * up, axes, size))


def portal(a, b, high, face, disc):
    face = hardware.unit(face * [1, 0, 1])
    way = hardware.unit((b - a) * [1, 0, 1])
    level = max(a[1], b[1])
    long = np.linalg.norm((b - a) * [1, 0, 1])
    at = lambda x, y, z: a * [1, 0, 1] + way * x + UP * (level + y) + face * z
    out = {"steel": [], "sash_dark": [], "case_white": [], "grate": []}
    under = high - 1.05
    for x, lean in ((0.0, -1), (long, 1)):
        foot = [at(x + lean * 0.12, -0.5, z) for z in (0.62, -0.62)]
        top = [at(x, high, z) for z in (0.45, -0.45)]
        out["steel"] += [tube(np.stack([p, (p + q) / 2, q]), 0.09, 12) for p, q in zip(foot, top, strict=True)]
        f = np.linspace(0.12, 0.8, 5)
        rail = [p + (q - p) * f[:, None] for p, q in zip(foot, top, strict=True)]
        for k in range(4):
            out["steel"].append(hardware.rod(rail[k % 2][k], rail[1 - k % 2][k + 1], 0.03, 6))
            out["steel"].append(hardware.rod(rail[0][k], rail[1][k], 0.03, 6))
    for z in (0.45, -0.45):
        out["steel"] += lattice(at(0, under, z), at(long, under, z), UP * 1.0, max(round(long / 1.05), 2), 0.026)
    for x in np.linspace(0, long, 6):
        out["steel"] += [hardware.rod(at(x, y, 0.45), at(x, y, -0.45), 0.026, 6) for y in (under, under + 1.0)]
    axes = (way, UP, face)
    out["sash_dark"].append(hardware.block(at(long * 0.56, high + 0.62, 0), axes, (long * 0.76, 1.0, 0.42)))
    out["sash_dark"].append(hardware.block(at(long * 0.56, high + 1.15, 0), axes, (long * 0.78, 0.05, 0.62)))
    for turn, name in ((-1, "sign_led_bends"), (1, "sign_led_deer")):
        screen(at(long * 0.56, high + 0.62, turn * 0.215), face * turn, long * 0.76 - 0.3, 0.76, name, out)
    out["steel"].append(hardware.block(at(long / 2, high + 0.03, 0), axes, (long, 0.05, 1.05)))
    for x in (0.15, long - 0.15):
        for z in (0.5, -0.5):
            out["steel"].append(hardware.rod(at(x, high, z), at(x, high + 1.05, z), 0.02, 6))
        out["steel"].append(hardware.rod(at(x, high + 1.05, 0.5), at(x, high + 1.05, -0.5), 0.02, 6))
    out["case_white"].append(hardware.block(at(-0.1, 1.7, 0.78), axes, (0.42, 0.62, 0.24)))
    out["case_white"].append(hardware.block(at(0.75, high + 0.45, 0.2), axes, (0.5, 0.7, 0.4)))
    for x, turn in ((0.3, 1), (0.7, -1)):
        for k, name in enumerate(("nopark", "nopass")):
            plate(at(long * x + (k - 0.5) * 0.74, under + 0.5, turn * 0.56), face * turn, name, disc, out)
    return {name: parts for name, parts in out.items() if parts}


def arm(foot, high, across, face, name, disc, reach=2.3):
    turn = np.linspace(0, np.pi / 2, 8)[:, None]
    bend = foot + UP * (high - 0.7) + across * 0.7 * (1 - np.cos(turn)) + UP * 0.7 * np.sin(turn)
    path = np.concatenate([[foot - UP * 0.5, foot + UP * high * 0.4], bend, [foot + UP * high + across * reach]])
    out = {"steel": [tube(path, 0.055, 12)]}
    names = name.split("/")
    for x, side, one in ((reach - 0.25, 1, names[0]), (reach - 0.95, 1 if names[1:] else -1, names[-1])):
        plate(foot + UP * high + across * x + face * side * 0.056, face * side, one, disc, out)
    return out
