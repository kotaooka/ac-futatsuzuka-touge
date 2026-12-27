import numpy as np

from . import hardware

UP = hardware.UP
STOREY = 3.3
BAY = 3.6
GLASS_ROWS = (161 / 512, 361 / 512)
LIT = 0.4
PANES = 8
OUT = 0.02
LEDGE = 0.76
KINDS = {
    "window": {"wide": 2.16, "sashes": 2, "frame": "steel", "hood": 0.0, "skip": 0.0, "narrow": 0.0},
    "brown": {"wide": 1.5, "sashes": 2, "frame": "sash_dark", "hood": 0.3, "skip": 0.12, "narrow": 0.3},
    "brick": {"wide": 2.9, "sashes": 4, "frame": "sash_dark", "hood": 0.0, "skip": 0.0, "narrow": 0.0},
    "siding": {"wide": 1.6, "sashes": 2, "frame": "sash_dark", "hood": 0.0, "skip": 0.35, "narrow": 0.0},
}
QUAD = np.array([[0, 1, 2], [0, 2, 3]])


def edges(ring, base):
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        low_a, low_b = a * [1, 0, 1] + UP * base, b * [1, 0, 1] + UP * base
        yield a, b, low_a, low_b, hardware.unit(np.cross(low_b - low_a, UP))


def openings(ring, base, wall):
    kind = KINDS[wall]
    rng = np.random.default_rng(int(abs(ring[0, 0] * 131 + ring[0, 2] * 71) * 10) % 2**32)
    for a, b, low_a, low_b, n in edges(ring, base):
        long, top = np.linalg.norm(low_b - low_a), max(a[1], b[1])
        bays = max(round(long / BAY), 1)
        for k in range(max(int(np.floor((top - base) / STOREY - GLASS_ROWS[1] + 1e-6)) + 1, 0)):
            high, low = (top - (k + row) * STOREY for row in GLASS_ROWS)
            for j in range(bays):
                skip, slim, lit = rng.random(3)
                wide = kind["wide"] * (0.5 if slim < kind["narrow"] else 1)
                cells = rng.integers(0, PANES, kind["sashes"])
                if skip < kind["skip"] or wide + 0.3 > long:
                    continue
                middle = low_a + (low_b - low_a) * (j + 0.5) / bays
                yield middle * [1, 0, 1] + UP * (high + low) / 2, hardware.unit(low_b - low_a), n, wide, high - low, 1 if slim < kind["narrow"] else kind["sashes"], lit < LIT, cells


def pane(centre, way, n, wide, high, cell=None):
    q = centre + n * OUT + np.array([[-wide / 2, -high / 2], [wide / 2, -high / 2], [wide / 2, high / 2], [-wide / 2, high / 2]]) @ np.array([way, UP])
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    if cell is not None:
        uv = (uv * 0.96 + 0.02 + [cell % 4, cell // 4]) / [4, 2]
    return hardware.wound(q, uv, np.tile(n, (4, 1)), QUAD.copy())


def sash(centre, way, n, wide, high, sashes, lit, cells, skin, hood=0.0):
    out = {skin: []}
    frame, each, axes = out[skin], wide / sashes, (way, UP, n)
    for k in range(sashes):
        at = centre + way * (each * (k + 0.5) - wide / 2)
        out.setdefault("window_glow" if lit else "window_pane", []).append(pane(at, way, n, each - 0.04, high, None if lit else cells[k]))
    for side in (-1, 1):
        frame.append(hardware.block(centre + way * side * (wide / 2 + 0.02) + n * 0.02, axes, (0.05, high + 0.1, 0.09)))
        frame.append(hardware.block(centre + UP * side * (high / 2 + 0.025) + n * (0.02 if side > 0 else 0.04), axes, (wide + 0.09, 0.05, 0.09 if side > 0 else 0.14)))
    frame += [hardware.block(centre + way * (each * k - wide / 2) + n * 0.015, axes, (0.05, high, 0.05)) for k in range(1, sashes)]
    if hood:
        frame.append(hardware.block(centre + UP * (high / 2 + 0.16) + n * hood / 2, axes, (wide + 0.34, 0.05, hood)))
    return out


def windows(ring, base, wall, seen=None):
    kind = KINDS[wall]
    out = {"window_glow": [], "window_pane": [], kind["frame"]: []}
    for centre, way, n, wide, high, sashes, lit, cells in openings(ring, base, wall):
        if seen and not seen(pane(centre, way, n, wide, high)[0]):
            continue
        for name, parts in sash(centre, way, n, wide, high, sashes, lit, cells, kind["frame"], kind["hood"]).items():
            out[name] += parts
    return out


def slanted(a, b, n, drop, thick, deep, shift=0.0):
    way = hardware.unit(b - a)
    up = np.cross(n, way)
    up = up if up[1] > 0 else -up
    return hardware.block((a + b) / 2 - up * drop + n * shift, (way, up, n), (np.linalg.norm(b - a) + deep * 0.9, thick, deep))


def trimmed(ring, base, wall):
    out = {}
    if wall not in ("brown", "brick"):
        return out
    for a, b, low_a, low_b, n in edges(ring, base):
        long = np.linalg.norm(low_b - low_a)
        if long < 4:
            continue
        bays = max(round(long / BAY), 1)
        way = hardware.unit(low_b - low_a)
        name, wide, deep = ("trim_dark", 0.34, 0.08) if wall == "brown" else ("trim_white", 0.5, 0.2)
        for j in sorted({*range(0, bays + 1, 2), bays}):
            f = np.clip(j / bays, wide / 2 / long, 1 - wide / 2 / long)
            foot, top = low_a + (low_b - low_a) * f, a[1] + (b[1] - a[1]) * f
            out.setdefault(name, []).append(hardware.block(foot * [1, 0, 1] + UP * (base + top) / 2, (way, UP, n), (wide, top - base - 0.05, deep * 2)))
        if wall == "brown":
            out.setdefault("sash_dark", []).append(slanted(a, b, n, -0.02, 0.16, 0.7))
        else:
            out[name].append(slanted(a, b, n, 0.3, 0.7, deep * 2 + 0.04))
    return out


def outdoor(at, way, n, flip=1):
    axes = (way, UP, n)
    body = hardware.block(at + UP * 0.36, axes, (0.8, 0.58, 0.3))
    ring = hardware.lathe(at + UP * 0.36 + n * 0.15 - way * 0.12 * flip, n, [0.23, 0.23, 0.2, 0.0], [0.0, 0.02, 0.012, 0.012], 20, v=[1.0, 0.95, 0.85, 0.0])
    feet = [hardware.block(at + UP * 0.035 + way * k, axes, (0.08, 0.07, 0.32)) for k in (-0.28, 0.28)]
    seam = hardware.block(at + UP * 0.36 + n * 0.15 + way * 0.2 * flip, axes, (0.008, 0.56, 0.006))
    return {"trim_white": [body], "grille": [ring], "sash_dark": [*feet, seam]}


def bracket(at, way, n, reach=0.5, drop=0.34):
    axes = way, UP, n
    out = []
    for k in (-0.28, 0.28):
        root = at + way * k
        out += [hardware.block(root + n * reach / 2 - UP * 0.02, axes, (0.04, 0.04, reach)), hardware.block(root + n * 0.03 - UP * drop / 2, axes, (0.04, drop, 0.04)), hardware.rod(root + n * 0.03 - UP * (drop - 0.03), root + n * (reach - 0.06) - UP * 0.04, 0.014, 6)]
    return {"steel": out}


def duct(at, n, high=0.95, reach=0.4, radius=0.09):
    turn = np.linspace(0, np.pi / 2 + 0.5, 7)
    bend = [at + UP * (high + np.sin(a) * 0.16) + n * (0.16 - np.cos(a) * 0.16) for a in turn]
    path = [at, *bend[:4], bend[3] + n * reach - UP * 0.02, bend[3] + n * (reach + 0.1) - UP * 0.16]
    return [tube(np.array(path), np.cross(UP, n), radius)]


def tube(path, side, radius, sides=12):
    way = hardware.unit(np.gradient(path, axis=0))
    rise = np.cross(way, side)
    turn = np.linspace(0, 2 * np.pi, sides + 1)
    spoke = np.cos(turn)[None, :, None] * side + np.sin(turn)[None, :, None] * rise[:, None]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(turn[None] / 20, along[:, None] * 0.3), -1)
    return hardware.wound((path[:, None] + spoke * radius).reshape(-1, 3), uv.reshape(-1, 2), spoke.reshape(-1, 3), hardware.lattice(len(path), sides + 1))


def services(a, b, floor, foot, n, wall_gap=LEDGE):
    way, long = hardware.unit(b - a), np.linalg.norm(b - a)
    n = hardware.unit(np.cross(way, UP)) * np.sign(np.cross(way, UP) @ n)
    out = {"trim_white": [], "grille": [], "sash_dark": [], "steel": [], "recess": []}
    a = a * [1, 0, 1]
    for k, at in enumerate(np.linspace(0.9, long - 1.1, max(round(long / 1.75), 2))):
        for name, parts in outdoor(a + way * at + UP * floor, way, n, 1 if k % 3 else -1).items():
            out[name] += parts
    for f in (0.4, 0.52, 0.8):
        out["steel"] += duct(a + way * long * f + UP * floor - n * 0.3, n)
    for f in (0.57, 0.61, 0.68):
        at = a + way * long * f + UP * (floor + 2.35) - n * (wall_gap / 2 - 0.22)
        out["steel"].append(hardware.block(at, (way, UP, n), (0.42, 0.42, 0.44)))
    face = n * (wall_gap / 2 + 0.03)
    for at in np.arange(1.6, long - 0.5, 2.35):
        q = a + way * at + face + np.array([[-0.17, foot], [0.17, foot], [0.17, floor - 0.12], [-0.17, floor - 0.12]]) @ np.array([way, UP])
        out["recess"].append(hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(n, (4, 1)), QUAD.copy()))
    return out
