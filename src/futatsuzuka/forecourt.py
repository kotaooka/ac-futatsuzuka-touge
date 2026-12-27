import itertools

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from . import crossing, hardware, lumber, roadside
from .mesh import dense_edge, to_track

UP = hardware.UP
QUAD = np.array([[0, 1, 2], [0, 2, 3]])
BLOCKS = 1.6
WALL = 0.56
CURB = 0.35
SHEET = 0.9
HOLES = 0.45
MESH = 0.6
LOCKERS = (1.0, 8.1)
LOCKER = (0.42, 1.86, 2.12)
STONE = 0.6


def quad(corners, uv, normal):
    return hardware.wound(np.asarray(corners, float), np.asarray(uv, float), np.tile(normal, (4, 1)), QUAD.copy())


def walled(a, b, low, high, deep, tile, start=0.0):
    way, long = hardware.unit(b - a), np.linalg.norm(b - a)
    out = np.cross(way, UP)
    run = np.array([start, start + long, start + long, start]) / tile
    drop = np.array([high - low, high - low, 0, 0]) / tile
    parts = [quad(np.array([a, b, b, a]) + out * k * deep / 2 + UP * np.array([[low], [low], [high], [high]]), np.c_[run, drop], out * k) for k in (-1, 1)]
    top = np.array([a - out * deep / 2, b - out * deep / 2, b + out * deep / 2, a + out * deep / 2]) + UP * high
    parts.append(quad(top, np.c_[run, np.array([0.004, 0.004, 0.05, 0.05])], UP))
    for end, turn in ((a, -1), (b, 1)):
        side = np.array([end - out * deep / 2, end + out * deep / 2, end + out * deep / 2, end - out * deep / 2]) + UP * np.array([[low], [low], [high], [high]])
        parts.append(quad(side, np.c_[np.array([0.02, 0.02 + deep / tile, 0.02 + deep / tile, 0.02]), drop], way * turn))
    return parts


def stepped(foot, course=0.2):
    need = np.maximum(foot[:-1, 1], foot[1:, 1])
    out, level = [], None
    for want in need:
        if level is None or want > level + 0.06 or want < level - 0.26:
            level = np.ceil((want - 0.06) / course) * course
        out.append(level)
    return np.array(out)


def screen(foot, high, front, style="panel"):
    out = {"wall_block": []}
    levels, run = stepped(foot), 0.0
    for a, b, level in zip(foot[:-1], foot[1:], levels, strict=True):
        a, b = a * [1, 0, 1] + UP * level, b * [1, 0, 1] + UP * level
        out["wall_block"] += walled(a, b, -0.44, WALL, 0.12, BLOCKS, run)
        way, long = hardware.unit(b - a), np.linalg.norm(b - a)
        face = hardware.unit(np.cross(way, UP))
        face = face if face @ front > 0 else -face
        axes = (way, UP, face)
        post = 0.03 if style == "panel" else -0.02
        for at in (a, b):
            stem = at + face * (post + 0.055)
            out.setdefault("pipe_white", []).append(hardware.lathe(stem, UP, [0.026, 0.026, 0.02, 0.0], [WALL - 0.24, high + 0.04, high + 0.055, high + 0.06], 12))
            for y in (WALL - 0.17, WALL - 0.06):
                out.setdefault("steel", []).append(hardware.block(at + face * 0.075 + UP * y, axes, (0.1, 0.03, 0.05)))
        if style == "mesh":
            low, top = WALL + 0.02, high
            line = np.array([0, long, long, 0]) + run
            q = np.array([a, b, b, a]) + UP * np.array([[low], [low], [top], [top]])
            for k in (-1, 1):
                out.setdefault("net_white", []).append(quad(q + face * 0.002 * k, np.c_[line, [top - low, top - low, 0, 0]] / MESH, face * k))
            for y in (low, low + 0.28, (low + top) / 2, top - 0.28, top):
                out["pipe_white"].append(hardware.rod(a + UP * y, b + UP * y, 0.005, 6))
        else:
            count = max(round(long / SHEET), 1)
            for j in range(count):
                x = np.array([j, j + 1]) * long / count + [0.012, -0.012]
                low, top = WALL + 0.035, high - 0.01
                q = a + way * x[[0, 1, 1, 0]][:, None] + UP * np.array([[low], [low], [top], [top]])
                for k in (-1, 1):
                    out.setdefault("panel_hole", []).append(quad(q + face * 0.012 * k, np.c_[x[[0, 1, 1, 0]] + run, [top - low, top - low, 0, 0]] / HOLES, face * k))
                middle = a + way * x.mean() + UP * (low + top) / 2
                size = x[1] - x[0]
                out["pipe_white"] += [hardware.block(middle + UP * k * (top - low) / 2, axes, (size, 0.028, 0.034)) for k in (-1, 1)]
                out["pipe_white"] += [hardware.block(middle + way * k * (size / 2 - 0.012), axes, (0.024, top - low, 0.034)) for k in (-1, 1)]
        run += long
    return out


def lattice(foot, high, front):
    out, run = {"wall_block": [], "pipe_white": [], "steel": [], "net_white": []}, 0.0
    for a, b, level in zip(foot[:-1], foot[1:], stepped(foot), strict=True):
        a, b = a * [1, 0, 1] + UP * level, b * [1, 0, 1] + UP * level
        out["wall_block"] += walled(a, b, -0.44, CURB, 0.12, BLOCKS, run)
        way, long = hardware.unit(b - a), np.linalg.norm(b - a)
        face = hardware.unit(np.cross(way, UP))
        face = face if face @ front > 0 else -face
        axes = (way, UP, face)
        for at in (a, b):
            out["pipe_white"].append(hardware.lathe(at + face * 0.075, UP, [0.024, 0.024, 0.027, 0.027, 0.018, 0.0], [CURB - 0.02, high + 0.02, high + 0.02, high + 0.05, high + 0.06, high + 0.062], 12))
            for y in (CURB + 0.16, high - 0.22):
                out["steel"].append(hardware.block(at + face * 0.035 + UP * y, axes, (0.05, 0.03, 0.06)))
        line = np.array([0, long, long, 0]) + run
        rows = [(CURB + 0.05, 0.0), (high - 0.16, 0.0), (high - 0.08, 0.045), (high, 0.0)]
        for (low, near), (top, far) in itertools.pairwise(rows):
            q = np.array([a, b, b, a]) + UP * np.array([[low], [low], [top], [top]]) + face * np.array([[near], [near], [far], [far]])
            normal = hardware.unit(np.cross(way, q[3] - q[0]))
            normal = normal if normal @ face > 0 else -normal
            for k in (-1, 1):
                out["net_white"].append(quad(q + normal * 0.002 * k, np.c_[line, [high - low, high - low, high - top, high - top]] / MESH, normal * k))
        for y, reach in (*rows, *((high - 0.16 - 0.15 * k, 0.0) for k in range(1, int((high - CURB - 0.26) / 0.15) + 1))):
            out["pipe_white"].append(hardware.rod(a + UP * y + face * reach, b + UP * y + face * reach, 0.004, 6))
        run += long
    return out


def conifer(foot, wide, high, style, seed=0):
    rng = np.random.default_rng(seed + int(abs(foot[0] * 31 + foot[2] * 17)))
    turn, rise = np.linspace(0, 2 * np.pi, 17), np.linspace(0, 1, 13)
    out = {"bush_core": [], "spray_gold" if style == "gold" else "spray_dark": []}
    leaf = out["spray_gold" if style == "gold" else "spray_dark"]
    for k in range(1 if style == "gold" else 2):
        middle = foot + np.array([rng.normal(0, 0.12), 0, rng.normal(0, 0.12)]) * k
        tall, reach = high * (1 - 0.2 * k * rng.random()), wide * (1 - 0.1 * k)
        lumps = 1 + 0.32 * gaussian_filter1d(gaussian_filter1d(rng.normal(size=(len(rise), len(turn))), 0.8, axis=0), 0.9, axis=1, mode="wrap")
        lumps[:, -1] = lumps[:, 0]
        body = np.interp(rise, [0, 0.08, 0.3, 0.7, 0.92, 1], [0.7, 0.92, 1.0, 0.66, 0.24, 0.02])[:, None] * reach * lumps
        p = np.stack([middle[0] + body * np.cos(turn), middle[1] + 0.1 + tall * np.repeat(rise[:, None], len(turn), 1), middle[2] + body * np.sin(turn)], -1)
        normal = hardware.unit(np.stack([np.cos(turn) * np.ones_like(body), np.full_like(body, 0.35), np.sin(turn) * np.ones_like(body)], -1))
        core = (p - middle) * [0.8, 0.94, 0.8] + middle
        uv = np.stack(np.broadcast_arrays(turn[None] * reach, (rise * tall)[:, None]), -1)
        out["bush_core"].append(hardware.wound(core.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2])))
        for _ in range(2):
            leaf.append(roadside.leaves(p.transpose(1, 0, 2), normal.transpose(1, 0, 2), rng))
    return out


def bands(foot, radius, heights):
    return [hardware.lathe(foot + UP * y, UP, [radius + 0.002, radius + 0.008, radius + 0.008, radius + 0.002], [-0.012, -0.01, 0.01, 0.012], 20) for y in heights]


def hung(centre, axes, size, corner=0.03):
    from .beacon import casing

    return casing(centre, axes, size, corner, min(0.02, size[2] / 4), min(0.012, size[2] / 4))


def meters(foot, face, radius=0.17):
    from .beacon import cable

    side = np.cross(UP, face)
    axes = (side, UP, face)
    out = {"case_white": [], "sash_dark": bands(foot, radius, (0.35, 0.95, 1.55, 2.4, 3.3, 3.55, 4.4, 5.3)), "steel": []}
    pipe = foot + face * (radius + 0.035)
    out["case_white"].append(hardware.rod(pipe + UP * 0.5, pipe + UP * 6.6, 0.032, 12))
    out["case_white"] += hung(foot - side * (radius + 0.17) + UP * 2.0, axes, (0.32, 0.92, 0.2))
    out["pole_cream"] = hung(foot - side * (radius + 0.12) + UP * 3.2, axes, (0.24, 0.5, 0.2))
    out["steel"] += [hardware.block(foot - side * (radius + 0.02) + UP * y, axes, (0.06, 0.05, 0.12)) for y in (1.7, 2.3, 3.05, 3.35)]
    lead = foot - side * (radius + 0.14)
    out["signal_black"] = [cable(lead + UP * 2.95, lead + UP * 2.45, 0.0, 0.014), cable(lead + side * 0.06 + UP * 2.95, foot - side * 0.05 + face * radius + UP * 2.75, 0.06, 0.012)]
    out["pipe_white"] = [hardware.rod(lead + UP * 0.1 - face * 0.02, lead + UP * 1.55 - face * 0.02, 0.024, 10)]
    return out


def feeder(foot, face, radius=0.1):
    from .beacon import cable
    from .crossing import plate

    side = np.cross(UP, face)
    axes = (side, UP, face)
    centre = foot + face * (radius + 0.17) + UP * 1.35
    front = centre + face * 0.156
    out = {"case_white": [*hung(centre, axes, (0.56, 1.16, 0.3), 0.015)], "sash_dark": [hardware.block(front + side * 0.06 + UP * 0.33, axes, (0.12, 0.2, 0.012)), hardware.block(front + side * 0.21 - UP * 0.12, axes, (0.025, 0.12, 0.02))]}
    out["steel"] = [*bands(foot, radius, (0.9, 1.8, 2.75, 3.5)), *[hardware.block(foot + face * (radius + 0.02) + UP * y, axes, (0.4, 0.05, 0.06)) for y in (0.92, 1.78, 2.8, 3.45)]]
    out["case_white"] += [hardware.block(front - UP * 0.57, axes, (0.54, 0.012, 0.012)), hardware.block(front - side * 0.27, axes, (0.01, 1.1, 0.01))]
    out["pole_parts_grey"] = [cable(centre + side * x - UP * 0.55, foot + side * (radius + 0.05) * k + UP * 0.05 + face * 0.05, 0.0, 0.026) for x, k in ((-0.16, -1), (0.16, 1), (0.05, 1))]
    out["steel"] += out.pop("pole_parts_grey")
    sign = foot + face * (radius + 0.05) + UP * 3.15
    out["sign_shop_ev"] = [plate(sign, face, 0.6, 0.9, 0.034), plate(sign, -face, 0.6, 0.9, 0.034)]
    out["steel"].append(hardware.block(sign, axes, (0.59, 0.89, 0.026)))
    return out


def rubble(foot, count, seed=0):
    rng = np.random.default_rng(seed + int(abs(foot[0] * 13 + foot[2] * 7)))
    out, turn, lean = [], np.linspace(0, 2 * np.pi, 8), np.linspace(-np.pi / 2, np.pi / 2, 6)
    for _ in range(count):
        size = rng.uniform(0.07, 0.15) * np.array([1.0, rng.uniform(0.55, 0.8), rng.uniform(0.7, 1.0)])
        spin, lumps = rng.uniform(0, np.pi), rng.uniform(0.78, 1.12, (len(lean), len(turn)))
        lumps[:, -1], lumps[0], lumps[-1] = lumps[:, 0], lumps[0].mean(), lumps[-1].mean()
        p = np.stack([np.cos(lean)[:, None] * np.cos(turn), np.repeat(np.sin(lean)[:, None], len(turn), 1), np.cos(lean)[:, None] * np.sin(turn)], -1) * lumps[..., None] * size
        p = p @ np.array([[np.cos(spin), 0, np.sin(spin)], [0, 1, 0], [-np.sin(spin), 0, np.cos(spin)]])
        at = foot + np.array([rng.normal(0, 0.22), size[1] * 0.7, rng.normal(0, 0.16)])
        uv = np.stack(np.broadcast_arrays(turn[None] * 0.05 + rng.random(), lean[:, None] * 0.06 + rng.random()), -1)
        out.append(hardware.wound((p + at).reshape(-1, 3), uv.reshape(-1, 2), hardware.unit(p).reshape(-1, 3), hardware.lattice(len(lean), len(turn))))
    return {"face_boulder": out}


def bollard(foot, high=0.95, radius=0.045):
    return {
        "band_orange": [hardware.lathe(foot, UP, [radius, radius, radius * 0.8, 0.0], [-0.1, high - 0.02, high, high + 0.006], 14)],
        "case_white": [hardware.lathe(foot + UP * y, UP, [radius + 0.002, radius + 0.002], [0.0, 0.055], 14) for y in (high - 0.12, high - 0.23)],
    }


def charger(foot, face):
    from .beacon import cable
    from .crossing import merged, plate

    side = np.cross(UP, face)
    axes = (side, UP, face)
    floor = foot + UP * 0.13
    base = {"kerb_plain": [], "wall_concrete": [hardware.block(foot + UP * -0.03, axes, (2.9, 0.32, 0.95))]}
    base["wall_concrete"] += [hardware.block(foot + face * 0.72 + side * x + UP * 0.05, axes, (0.86, 0.12, 0.13)) for x in (-0.48, 0.48)]
    body = floor - side * 0.38 + UP * 0.93
    big = {"case_white": hung(body, axes, (0.72, 1.82, 0.56), 0.03), "sign_shop_charger": [plate(body + UP * 0.02, face, 0.66, 1.74, 0.566)], "sash_dark": [hardware.block(floor - side * 0.38 + UP * 0.035, axes, (0.66, 0.07, 0.5))]}
    big["case_white"] += hung(body + side * 0.44 + UP * 0.36, axes, (0.16, 0.92, 0.36), 0.02)
    plug = body + side * 0.44 + face * 0.2
    big["sash_dark"] += [hardware.block(plug + UP * 0.1, axes, (0.07, 0.24, 0.1)), cable(plug, floor + side * 0.12 + face * 0.3 + UP * 0.05, 0.0, 0.022), cable(floor + side * 0.12 + face * 0.3 + UP * 0.05, floor - side * 0.02 + face * 0.31 + UP * 0.6, 0.2, 0.022)]
    slim = floor + side * 0.78 + UP * 0.72
    small = {"case_white": hung(slim, axes, (0.24, 1.44, 0.2), 0.02), "sign_shop_slim": [plate(slim + UP * 0.45, face, 0.2, 0.46, 0.206)]}
    posts = [bollard(floor + side * x + face * 0.2) for x in (-1.05, 0.4, 1.12)]
    return {name: parts for name, parts in merged(base, big, small, *posts).items() if parts}


def lamp(foot, high, face):
    side = np.cross(UP, face)
    axes = (side, hardware.unit(UP + face * 0.35), hardware.unit(face - UP * 0.35))
    top = foot + UP * high
    head = top + face * 0.42 + UP * 0.05
    under = head - axes[1] * 0.068
    q = under + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([side * 0.12, axes[2] * 0.26])
    return {
        "pole_cream": [hardware.lathe(foot, UP, [0.057, 0.057, 0.0], [-0.4, high + 0.05, high + 0.055], 16), hardware.block(foot + UP * 1.1 + face * 0.056, (side, UP, face), (0.07, 0.24, 0.012))],
        "steel": [hardware.rod(top - UP * 0.06, head - axes[2] * 0.2, 0.024, 10)],
        "lamp_body": [hardware.block(head, axes, (0.32, 0.075, 0.62))],
        "lamp_side": crossing.glazed(q, axes[1]),
        "lamp_glow": [hardware.wound(q, np.full((4, 2), 0.5), np.tile(-axes[1], (4, 1)), QUAD.copy())],
    }


def draped(line, wide, dem, origin, tile, lift=0.03, across=5, step=0.25, rim=0.0):
    line = np.asarray(line, float)
    path = dense_edge(np.c_[line[:, :2], line[:, 2] if line.shape[1] > 2 else np.full(len(line), wide)], step)
    path, share = path[:, :2], path[:, 2, None] * np.linspace(-0.5, 0.5, across)
    way = hardware.unit(np.gradient(path, axis=0))
    side = np.c_[-way[:, 1], way[:, 0]]
    at = path[:, None] + side[:, None] * share[..., None]
    z = dem.sample(at[..., 0].ravel() + origin[0], at[..., 1].ravel() + origin[1]).reshape(at.shape[:2])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if rim:
        inside = np.minimum(np.minimum(run, run[-1] - run)[:, None], np.abs(share[:, :1]) - np.abs(share))
        lift = lift * np.clip(inside / rim, 0, 1)
    p = np.stack([at[..., 0], z + lift, -at[..., 1]], -1)
    uv = np.stack(np.broadcast_arrays((np.linspace(0, 1, across))[None] * (wide / tile[0] if tile[0] else 1), (run / (tile[1] or run[-1]))[:, None]), -1)
    return hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), np.tile(UP, (p.size // 3, 1)), hardware.lattice(*p.shape[:2]))


APRON = {"grate": (0.0, STONE * 4), "paver_grey": (1.2, 1.2), "paver_red": (1.2, 1.2), "paver_band": (1.2, 1.2), "strip": (1.2, 1.2), "plain": (2.0, 2.0), "mouth": (2.0, 2.0), "evfloor": (0.0, 0.0), "gas_in": (0.0, 0.0), "gas_slab": (8.0, 8.0)}

LIFT = {"grate": 0.045, "strip": 0.045, "gas_in": 0.06, "paver_red": 0.055, "paver_band": 0.012}


def apron(line, wide, style, dem, origin):
    name = {"strip": "kerb_plain", "plain": "walk_plain", "mouth": "walk_mouth", "evfloor": "sign_shop_evfloor", "gas_in": "sign_gas_in", "paver_band": "paver_red"}.get(style, style)
    return {name: [draped(line, wide, dem, origin, APRON[style], LIFT.get(style, 0.036), across=max(5, round(wide / 0.5) + 1))]}


def treads(things, dem, origin):
    laid = [thing for thing in things if thing.kind == "apron"]
    return [draped(t.points, t.high, dem, origin, (1.0, 1.0), LIFT.get(t.style, 0.036), across=max(5, 2 * round(t.high / 0.5) + 1), rim=min(0.25, t.high / 4)) for t in laid]


def sill(line, high, dem, origin):
    from . import footpath

    path = dense_edge(np.c_[np.asarray(line, float)[:, :2], np.zeros(len(line))], 0.25)[:, :2]
    way = hardware.unit(np.gradient(path, axis=0))
    made = footpath.kerb(np.c_[path, np.full(len(path), high)], np.c_[-way[:, 1], way[:, 0]], dem, origin)
    return {"kerb_walk": made if high else made[:1]}


def flank(f, high):
    from . import facade
    from .beacon import cable
    from .crossing import merged

    near, far, top = LOCKER
    first, last = LOCKERS
    long = last - first
    face = -f.way
    axes = (f.out, UP, face)
    spot = lambda x, y, deep: f.at(-x, y, -deep)
    out = {"locker": [quad([spot(far, -0.1, first), spot(far, -0.1, last), spot(far, top, last), spot(far, top, first)], [[0, 1], [1, 1], [1, 0], [0, 0]], face)]}
    for end, turn in ((first, 1), (last, -1)):
        out["locker"].append(quad([spot(near, -0.1, end), spot(far, -0.1, end), spot(far, top, end), spot(near, top, end)], [[0.02, 1], [0.14, 1], [0.14, 0], [0.02, 0]], f.out * turn))
    middle = (first + last) / 2
    out["roof_flat"] = [hardware.block(spot((near + far) / 2 + 0.05, top + 0.035, middle), axes, (long + 0.2, 0.05, far - near + 0.2), uv=(0.1, 0.1), spread=0.6)]
    steel = [hardware.block(spot(far + 0.012, y, middle), axes, (long, 0.05, 0.03)) for y in (0.02, top - 0.09)]
    count = 7
    for k in range(count + 1):
        steel.append(hardware.block(spot(far + 0.01, top / 2, first + long * k / count), axes, (0.035, top, 0.02)))
    out["steel"] = steel
    out["sash_dark"] = [hardware.block(spot(far + 0.012, 1.02, first + long * (k + s) / count), axes, (0.07, 0.14, 0.012)) for k in range(0, count, 2) for s in (0.93, 1.07) if k + s < count]
    for deep in (1.65, 5.25, 7.0):
        out.setdefault("case_white", []).extend(hung(spot(0.09, 3.2, deep), axes, (0.17, 0.3, 0.16), 0.02))
        out["sash_dark"].append(hardware.block(spot(0.1, 3.03, deep), axes, (0.13, 0.05, 0.11)))
    out["steel"].append(hardware.rod(spot(0.03, 2.2, 2.35), spot(0.03, 3.2, 2.35), 0.014, 8))
    rails = []
    for deep in (7.62, 8.02):
        turn = np.linspace(0, np.pi, 9)
        curl = [spot(0.2 - 0.22 * (1 - np.cos(a)), high + 0.6 + 0.2 * np.sin(a), deep) for a in turn]
        path = np.array([spot(0.2, 2.2, deep), spot(0.2, high, deep), *curl, spot(-0.24, high + 0.1, deep)])
        rails.append(facade.tube(path, f.out, 0.021, 10))
    rails += [hardware.rod(spot(0.2, y, 7.62), spot(0.2, y, 8.02), 0.013, 8) for y in np.arange(2.35, high + 0.5, 0.3)]
    rails += [hardware.block(spot(0.1, y, deep), axes, (0.03, 0.03, 0.2)) for y in (2.5, high - 0.2) for deep in (7.62, 8.02)]
    out["pipe_white"] = rails
    bend = np.array([spot(-0.02, 3.22, -0.12), spot(0.2, 3.24, -0.1), spot(0.24, 3.2, 0.1), spot(0.22, 3.05, 0.42), spot(0.18, 2.86, 0.52), spot(0.17, 2.2, 0.55), spot(0.17, 0.3, 0.56)])
    out["sash_dark"].append(facade.tube(bend, f.way, 0.06))
    out["steel"] += [hardware.rod(spot(0.14, 1.95, 9.05), spot(0.14, 5.4, 9.05), 0.04, 12), *[hardware.block(spot(0.08, y, 9.05), axes, (0.14, 0.04, 0.16)) for y in (2.2, 3.5)]]
    out["case_white"] += [*hung(spot(0.08, 3.18, 8.45), axes, (0.2, 0.16, 0.1), 0.01), *hung(spot(0.08, 3.18, 8.72), axes, (0.16, 0.2, 0.1), 0.01), *hung(spot(0.14, 3.2, 9.6), axes, (0.42, 0.44, 0.24), 0.01)]
    out["signal_black"] = [cable(spot(0.13, 3.1, 8.45), spot(0.13, 3.0, 9.02), 0.12)]
    out["sash_dark"] += [hardware.rod(spot(0.14, 1.5, deep), spot(0.14, 3.0, deep), 0.03, 10) for deep in (9.53, 9.68)]
    grey = hung(spot(0.62, 0.8, 9.65), axes, (0.86, 1.62, 0.7), 0.015)
    out["locker_plain"] = grey
    out["steel"].append(hardware.block(spot(0.975, 0.8, 9.65), axes, (0.012, 1.5, 0.012)))
    out["sill_rust"] = [hardware.lathe(spot(0.75, 0.0, 8.85), UP, [0.27, 0.27, 0.28, 0.28, 0.27, 0.27, 0.25, 0.0], [0.0, 0.28, 0.29, 0.31, 0.32, 0.84, 0.82, 0.82], 20)]
    rng = np.random.default_rng(5)
    planks = []
    for k in range(7):
        lean = hardware.unit(f.way * rng.uniform(-1, 1) * 0.35 + f.out)
        planks.append(hardware.block(spot(rng.uniform(1.1, 1.7), 0.05 + 0.045 * k, rng.uniform(8.6, 9.0)), (lean, UP, np.cross(lean, UP)), (rng.uniform(0.7, 1.2), 0.035, 0.12)))
    out["wall_plank"] = planks
    out["paint_blue"] = [part for k in range(5) for part in crate(spot(3.25, 0.02 + k * 0.29, 8.4), axes)]
    out["wall_metal"] = [hardware.block(spot(2.4, 0.07 + k * 0.11, 9.3), axes, (0.8, 0.08, 0.6)) for k in range(3)]
    base = np.array([spot(near, 0, first), spot(far, 0, first), spot(far, 0, last), spot(near, 0, last), spot(near, 0, first)])
    shut = np.array([spot(0.2, 0, 9.2), spot(1.0, 0, 9.2), spot(1.0, 0, 10.1), spot(0.2, 0, 10.1), spot(0.2, 0, 9.2)])
    hits = [hardware.slab(ring - UP * 0.4, ring + UP * 2.1) for ring in (base, shut)]
    return merged({name: parts for name, parts in out.items() if parts}), hits


def crate(foot, axes, size=(0.52, 0.27, 0.36)):
    wide, high, deep = size
    a, up, b = axes
    middle = foot + up * high / 2
    walls = [hardware.block(middle + b * k * deep / 2, axes, (wide, high, 0.015)) for k in (-1, 1)] + [hardware.block(middle + a * k * wide / 2, axes, (0.015, high, deep)) for k in (-1, 1)]
    walls += [hardware.block(foot + up * y, axes, (wide + 0.03, 0.025, deep + 0.03)) for y in (0.02, high - 0.03)]
    walls += [hardware.block(middle + b * deep / 2 + a * x, axes, (0.02, high, 0.03)) for x in (-0.17, 0.0, 0.17)]
    return walls


def flared(foot, axes):
    from .beacon import outline

    way, up, face = axes
    rows, turns = [], []
    for y, wide, deep in ((0.0, 0.52, 0.42), (0.13, 0.52, 0.42), (0.17, 0.5, 0.39), (0.2, 0.48, 0.3), (0.26, 0.46, 0.21), (0.36, 0.44, 0.16), (0.5, 0.43, 0.145)):
        ring = outline(wide, deep, min(wide, deep) * 0.3, 6)
        rows.append(foot + ring[:, :1] * way + ring[:, 1:] * face + up * y)
        turns.append(ring[:, :1] * way * deep + ring[:, 1:] * face * wide)
    p = np.stack(rows)
    lean = hardware.unit(np.stack(turns)) + up * np.array([0, 0.1, 0.8, 1.0, 0.7, 0.2, 0.0])[:, None, None]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 0.6, p.shape[1])[None], np.linspace(0.1, 0.5, len(p))[:, None]), -1)
    return hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), hardware.unit(lean).reshape(-1, 3), hardware.lattice(*p.shape[:2]))


def stand(foot, face):
    from .beacon import casing
    from .crossing import plate

    way = np.cross(UP, face)
    axes = (way, UP, face)
    out = {"orange": [flared(foot, axes), *casing(foot + UP * 0.84, axes, (0.44, 1.0, 0.15), 0.07, 0.035, 0.035)]}
    out["sash_dark"] = [hardware.block(foot + UP * 0.07, axes, (0.44, 0.012, 0.424)), hardware.block(foot + UP * 0.07, axes, (0.524, 0.012, 0.34))]
    out["sign_shop_stand"] = [plate(foot + UP * 0.86, face * k, 0.36, 0.86, 0.156) for k in (-1, 1)]
    return out


def edging(ring, dem, origin, wide=0.15, high=0.2):
    ring = np.asarray(ring, float)
    path = dense_edge(np.c_[ring[:, :2], np.zeros(len(ring))], 0.3)[:, :2]
    level = gaussian_filter1d(dem.sample(*(path + origin).T), 1.0, mode="nearest")
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    way = hardware.unit(np.gradient(path, axis=0))
    side = np.c_[-way[:, 1], way[:, 0]]
    ease = 0.018
    profile = ((-wide / 2, -0.25), (-wide / 2, high - ease), (-wide / 2 + ease, high), (wide / 2 - ease, high), (wide / 2, high - ease), (wide / 2, -0.25))
    across = np.r_[0, np.cumsum([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in itertools.pairwise(profile)])]
    p = np.stack([np.c_[(path + side * x)[:, 0], level + z, -(path + side * x)[:, 1]] for x, z in profile], 1)
    out = np.c_[side[:, 0], np.zeros(len(side)), -side[:, 1]]
    looks = (-out, hardware.unit(-out + UP), np.tile(UP, (len(out), 1)), hardware.unit(out + UP), out)
    parts = []
    for k, look in enumerate(looks):
        uv = np.stack([np.tile(across[[k, k + 1]] / 1.2, len(path)), np.repeat(run / (STONE * 4), 2)], -1)
        parts.append(hardware.wound(p[:, [k, k + 1]].reshape(-1, 3), uv, np.repeat(look, 2, 0), hardware.lattice(len(path), 2)))
    return parts


def along(line, step=0.1):
    path = dense_edge(np.c_[np.asarray(line, float)[:, :2], np.zeros(len(line))], step)[:, :2]
    way = hardware.unit(np.gradient(path, axis=0))
    return path, np.c_[-way[:, 1], way[:, 0]], np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]


def bed(line, wide, high, dem, origin, seed=0):
    from .trees import shoots
    from .yard import weeds

    path, side, run = along(line)
    long = run[-1]
    rng = np.random.default_rng(seed + int(abs(path[0, 0] * 31 + path[0, 1] * 17)))
    half = wide / 2 * np.clip(np.minimum(run, long - run) / 1.3, 0.12, 1)[:, None]
    ring = np.concatenate([path - side * half, (path + side * half)[::-1]])
    ring = np.vstack([ring[::4], ring[:1]])
    made = {"bed_block": edging(ring, dem, origin), "bush_core": [], "spray_fresh": [], "spray_dark": [], "spray_gold": [], "shrub": []}
    turn, lean = np.linspace(0, 2 * np.pi, 15), np.linspace(-0.2, np.pi / 2, 9)
    swell = np.interp(run, np.linspace(0, long, max(int(long / 1.7), 2) + 1), rng.uniform(0.62, 1.2, max(int(long / 1.7), 2) + 1))
    at = 0.9
    while at < long - 0.8:
        i = min(int(at / 0.1), len(path) - 1)
        size, tall = rng.uniform(0.24, 0.5) * wide, high * swell[i] * rng.uniform(0.6, 1.15)
        middle = path[i] + side[i] * rng.normal(0, 0.13) * wide
        lumps = 1 + 0.5 * gaussian_filter1d(gaussian_filter1d(rng.normal(size=(len(lean), len(turn))), 0.75, axis=0), 0.85, axis=1, mode="wrap")
        lumps[:, -1], lumps[-1] = lumps[:, 0], lumps[-1].mean()
        reach = size * np.cos(lean)[:, None] * lumps
        level = float(dem.sample(*(middle[None] + origin).T)[0])
        p = np.stack([middle[0] + reach * np.cos(turn), level + 0.05 + tall * (0.16 + 0.84 * np.sin(lean))[:, None] * lumps, -middle[1] + reach * np.sin(turn)], -1)
        heart = np.array([middle[0], level + tall * 0.3, -middle[1]])
        normal = hardware.unit(p - heart)
        uv = np.stack(np.broadcast_arrays(turn[None] * size, np.linspace(0, tall, len(lean))[:, None]), -1)
        made["bush_core"].append(hardware.wound((p * 0.72 + heart * 0.28).reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2])))
        name = ("spray_fresh", "spray_fresh", "spray_gold", "spray_dark")[int(rng.integers(4))]
        for scale in (1.0, 0.86):
            made[name].append(roadside.leaves((p * scale + heart * (1 - scale)).transpose(1, 0, 2), normal.transpose(1, 0, 2), rng))
        crown = p[3:8, :-1].reshape(-1, 3)
        k = rng.choice(len(crown), 16, replace=False)
        made["shrub"].append(shoots(crown[k] - UP * 0.05, hardware.unit(normal[3:8, :-1].reshape(-1, 3)[k] * [1, 0, 1]), rng, 0.22, 0.5))
        at += size * rng.uniform(0.95, 1.5) + (rng.uniform(0.25, 0.7) if rng.random() < 0.28 else 0.0)
    fraction = np.linspace(-1, 1, 5)
    spots = path[::4, None] + side[::4, None] * (half[::4] * fraction)[..., None]
    ground = dem.sample(spots[..., 0] + origin[0], spots[..., 1] + origin[1]) + np.array([0.05, 0.085, 0.1, 0.085, 0.05])
    p = np.stack([spots[..., 0], ground, -spots[..., 1]], -1)
    made["planting"] = [hardware.wound(p.reshape(-1, 3), spots.reshape(-1, 2) / 1.5, np.tile(UP, (p.size // 3, 1)), hardware.lattice(*p.shape[:2]))]
    grass = [weeds(path[(run > a) & (run < b)], 34, 0.3, dem, origin, seed + k) for k, (a, b) in enumerate(((0.3, 1.5), (long - 1.5, long - 0.3)))]
    grass += [weeds((path + side * half * k * 0.8)[8:-8], 7, 0.2, dem, origin, seed + 7) for k in (-1, 1)]
    made["tuft"] = [part for group in grass for part in group["tuft"]]
    return {name: parts for name, parts in made.items() if parts}, to_track(np.c_[path[::3], dem.sample(*(path[::3] + origin).T)], (0, 0))


def noise(rng, shape, sigma):
    from scipy.ndimage import gaussian_filter

    a = gaussian_filter(rng.normal(size=shape), sigma, mode="wrap")
    return (a - a.mean()) / a.std()


def mixed(a, b, share):
    share = np.asarray(share)[..., None]
    return a * (1 - share) + np.asarray(b, float) * share


def eased(v, low, high):
    t = np.clip((v - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


SOOT, MOSS = (40, 38, 33), (52, 58, 34)


def blockwork(picture, grain, rng, size=1024):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * BLOCKS
    row = (y / 0.2).astype(int)
    col = ((x + 0.2 * (row % 2)) / 0.4).astype(int) % 4
    tone = rng.normal(1.0, 0.06, (8, 4))[row, col]
    fx, fy = (x + 0.2 * (row % 2)) % 0.4, y % 0.2
    gap = np.minimum(np.minimum(fx, 0.4 - fx), np.minimum(fy, 0.2 - fy))
    base = np.array([128, 125, 116]) * grain * tone[..., None]
    base = mixed(base, (88, 85, 78), 0.8 * eased(gap, 0.007, 0.004))
    base = mixed(base, SOOT, 0.7 * eased(noise(rng, (size, size), (120, 7)) + 0.6 * noise(rng, (size, size), 30), 0.2, 2.6))
    return picture(mixed(base, MOSS, 0.45 * eased(noise(rng, (size, size), 40) + 0.5 * noise(rng, (size, size), 5), 0.9, 2.4)))


def perforated(picture, rng, size=512):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * 30
    row = y.astype(int)
    hole = np.hypot((x + 0.5 * (row % 2)) % 1 - 0.5, y % 1 - 0.5)
    base = np.array([206, 207, 202]) * (1 + 0.02 * noise(rng, (size, size), 14))[..., None]
    base = mixed(base, (116, 116, 110), 0.75 * eased(hole, 0.3, 0.2))
    return picture(mixed(base, (150, 146, 132), 0.25 * eased(noise(rng, (size, size), (60, 8)), 0.8, 2.6)))


def wires(size=256, tone=214):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    near = lambda v, count: np.abs((v * count + 0.5) % 1 - 0.5) / count * size
    seen = (near(x, 12) < 1.7) | (near(y, 4) < 2.0)
    shade = tone - tone * 0.12 * (near(x, 12) > 0.9)
    return Image.fromarray(np.dstack([shade, shade, shade - 4, seen * 255]).astype(np.uint8), "RGBA")


def lockers(picture, grain, rng, size=2048):
    high = size // 2
    y, x = np.mgrid[0:high, 0:size]
    door = x * 7 / size
    tone = rng.normal(1.0, 0.035, 7)[door.astype(int)]
    base = np.array([124, 130, 137]) * (0.8 + 0.2 * np.resize(grain[..., :1], (high, size, 1))) * tone[..., None]
    fold = np.abs(door % 1 - 0.5) * size / 7
    base = mixed(base, (84, 90, 96), 0.55 * eased(fold, 4, 1))
    base = mixed(base, (186, 190, 192), 0.35 * eased(np.abs(fold - 7), 3, 1))
    streak = noise(rng, (high, size), (150, 4)) + 0.5 * noise(rng, (high, size), 24)
    base = mixed(base, (170, 172, 168), 0.4 * eased(streak, 0.8, 2.6))
    base = mixed(base, (70, 66, 58), 0.6 * eased(noise(rng, (high, size), (40, 14)) + 3.2 * (y / high - 0.72), 0.5, 2.2))
    rust = noise(rng, (high, size), 5) + 1.6 * np.exp(-(high - y) / 26.0) + 0.9 * np.exp(-y / 18.0)
    return picture(mixed(base, (112, 66, 42), 0.6 * eased(rust, 2.2, 3.6)))


def stained(picture, grain, rng, size=1024):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    base = np.array([186, 183, 172]) * (0.82 + 0.18 * grain)
    seam = np.abs((x * 5 + 0.5) % 1 - 0.5) / 5 * size
    run = noise(rng, (size, size), (220, 5)) + 0.5 * noise(rng, (size, size), (120, 3.5)) + 0.5 * noise(rng, (size, size), (160, 40))
    base = mixed(base, (104, 101, 92), 0.75 * eased(run + 1.5 * np.exp(-y / 0.16), 0.3, 3.0))
    base = mixed(base, SOOT, 0.4 * eased(run + 2.4 * np.exp(-y / 0.05), 1.9, 4.2))
    base = mixed(base, MOSS, 0.4 * eased(noise(rng, (size, size), 26) + 3.0 * (y - 0.82), 0.7, 2.2))
    return picture(mixed(base, (112, 108, 98), 0.8 * eased(seam, 3.2, 1.2)))


def blocks(picture, grain, rng, size=512):
    y = (np.mgrid[0:size, 0:size][0] + 0.5) / size
    tone = rng.normal(1.0, 0.09, 4)[(y * 4).astype(int)]
    joint = np.abs((y * 4 + 0.5) % 1 - 0.5) / 4 * size
    base = np.array([74, 78, 80]) * grain[:size, :size] * tone[..., None]
    base = mixed(base, (120, 120, 112), 0.4 * eased(noise(rng, (size, size), 4) + 0.6 * noise(rng, (size, size), 20), 1.0, 2.6))
    base = mixed(base, MOSS, 0.55 * eased(noise(rng, (size, size), 18), 0.5, 2.0))
    return picture(mixed(base, (26, 25, 22), eased(joint, 4.0, 1.6)))


def pavers(picture, grain, rng, tone, size=512):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    row = (y * 12).astype(int)
    along = x * 6 + 0.5 * (row % 2)
    shade = rng.normal(1.0, 0.075, (12, 6))[row, along.astype(int) % 6]
    gap = np.minimum(np.minimum(along % 1, 1 - along % 1) / 6, np.minimum(y * 12 % 1, 1 - y * 12 % 1) / 12) * size
    base = np.array(tone) * grain[:size, :size] * shade[..., None]
    base = mixed(base, (62, 57, 50), 0.35 * eased(noise(rng, (size, size), 26) + 0.4 * noise(rng, (size, size), 4), 0.1, 2.2))
    return picture(mixed(base, (52, 47, 40), 0.85 * eased(gap, 2.6, 1.0)))


def grates(picture, grain, rng, size=1024):
    wide = size // 4
    y, x = (np.mgrid[0:size, 0:wide] + 0.5) / [[[size]], [[wide]]]
    piece = (y * 4).astype(int)
    tone = np.array([[70, 71, 72], [66, 67, 68], [124, 74, 44], [76, 76, 75]], float)[piece]
    base = tone * grain[:size, :wide]
    base = mixed(base, (120, 68, 38), 0.6 * eased(noise(rng, (size, wide), 14), 0.7, 2.2))
    u, v = x * 3 % 1, y * 4 * 7 % 1
    slot = (np.abs(u - 0.5) < 0.33) & (np.abs(v - 0.5) < 0.17) & (np.abs(x - 0.5) < 0.42)
    lip = (np.abs(u - 0.5) < 0.38) & (np.abs(v - 0.5) < 0.26) & (np.abs(x - 0.5) < 0.42) & ~slot
    base = np.where(lip[..., None], base * 1.18, np.where(slot[..., None], np.array([14, 14, 14]), base))
    joint = np.abs((y * 4 + 0.5) % 1 - 0.5) / 4 * size
    return picture(mixed(base, (20, 19, 18), eased(joint, 4, 1.5)))


def pictures(picture, grain):
    from . import garden

    rng = np.random.default_rng(311)
    out = {
        "wall_block": blockwork(picture, grain, rng),
        "wall_rib": garden.ribbed(picture, grain, np.random.default_rng(77)),
        "wall_split": picture(garden.split(np.random.default_rng(78))),
        "wall_slat": picture(garden.slats(np.random.default_rng(79))),
        "panel_hole": perforated(picture, rng),
        "net_white": wires(),
        "net_black": wires(tone=44),
        "locker": lockers(picture, grain, rng),
        "shop_side": stained(picture, grain, rng),
        "bed_block": blocks(picture, grain, rng),
        "paver_grey": pavers(picture, grain, rng, (116, 110, 96)),
        "paver_red": pavers(picture, grain, rng, (124, 78, 62)),
        "grate": grates(picture, grain, rng),
    }
    out |= lumber.pictures(picture, grain)
    out["locker_plain"] = picture(np.array([158, 160, 158]) * (0.85 + 0.15 * grain[:256, :256]))
    slab = np.array([134, 128, 114]) * (0.6 + 0.4 * grain) * (1 + 0.05 * noise(rng, grain.shape[:2], (60, 30)))[..., None]
    slab = mixed(slab, (72, 67, 58), 0.55 * eased(noise(rng, grain.shape[:2], 34) + 0.5 * noise(rng, grain.shape[:2], 6), 0.1, 2.4))
    seam = np.abs((np.arange(grain.shape[0]) + 0.5) / grain.shape[0] - 0.5) * grain.shape[0]
    out["walk_mouth"] = picture(mixed(slab, (48, 45, 40), 0.85 * eased(np.repeat(seam[:, None], grain.shape[1], 1), 3.0, 1.2)))
    out["walk_plain"] = picture(mixed(np.array([92, 88, 81]) * grain, (58, 54, 48), 0.5 * eased(noise(rng, grain.shape[:2], 30) + 0.5 * noise(rng, grain.shape[:2], 5), 0.0, 2.4)))
    return out


def vehicle(draw, x, y, k, ink):
    draw.polygon([(x - 90 * k, y), (x - 82 * k, y - 34 * k), (x - 50 * k, y - 42 * k), (x - 24 * k, y - 74 * k), (x + 36 * k, y - 74 * k), (x + 64 * k, y - 40 * k), (x + 92 * k, y - 30 * k), (x + 92 * k, y)], outline=ink, width=max(int(7 * k), 2))
    for at in (-50, 52):
        draw.ellipse([x + (at - 17) * k, y - 15 * k, x + (at + 17) * k, y + 19 * k], outline=ink, width=max(int(7 * k), 2))
    draw.line([(x - 10 * k, y - 42 * k), (x + 40 * k, y - 42 * k)], fill=ink, width=max(int(6 * k), 2))
