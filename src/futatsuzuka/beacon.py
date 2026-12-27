import numpy as np

from . import crossing, hardware

UP = hardware.UP
CELL = 0.4
TALL = 0.41
DEEP = 0.17
LENS = 0.15
PIPE = 0.043
RISE = 0.07
BEHIND = 0.15
ABOVE = 1.25
LIGHTS = {"go_arrow": ("green_on", "yellow_flash", "red_off"), "go": ("green_on", "yellow_flash", "red_off"), "stop": ("green_off", "yellow_off", "red_on")}


def outline(wide, tall, corner, steps=5):
    turn = np.linspace(0, np.pi / 2, steps)
    out = []
    for k, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a = turn + k * np.pi / 2
        out.append(np.c_[x * (wide / 2 - corner) + corner * np.cos(a), y * (tall / 2 - corner) + corner * np.sin(a)])
    ring = np.concatenate(out)
    return np.vstack([ring, ring[:1]])


def casing(centre, axes, size, corner=0.05, lip=0.025, back=0.045):
    right, up, face = axes
    wide, tall, deep = size
    rows, normals = [], []
    slope = np.radians([0, 45, 90])
    for sign, ease in ((-1, back), (1, lip)):
        for a in slope if sign < 0 else slope[::-1]:
            ring = outline(wide - 2 * ease * (1 - np.sin(a)), tall - 2 * ease * (1 - np.sin(a)), max(corner - ease * (1 - np.sin(a)) * 0.6, 0.008))
            flat = outline(wide, tall, corner)
            spoke = hardware.unit(np.gradient(flat[:-1], axis=0)[:, ::-1] * [1, -1])
            spoke = np.vstack([spoke, spoke[:1]])
            z = sign * (deep / 2 - ease * (1 - np.cos(a)))
            rows.append(centre + ring[:, :1] * right + ring[:, 1:] * up + face * z)
            normals.append(hardware.unit((spoke[:, :1] * right + spoke[:, 1:] * up) * np.sin(a) + face * sign * np.cos(a)))
    p, n = np.stack(rows), np.stack(normals)
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 0.6, p.shape[1])[None], np.linspace(0.1, 0.4, len(p))[:, None]), -1)
    out = [hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(*p.shape[:2]))]
    for row, sign in ((p[0], -1), (p[-1], 1)):
        k = np.arange(len(row) - 1)
        cap = np.vstack([row.mean(0), row])
        flat = np.c_[(cap - centre) @ right, (cap - centre) @ up] * 0.5 + 0.5
        out.append(hardware.wound(cap, flat, np.tile(face * sign, (len(cap), 1)), np.c_[np.zeros(len(k), int), 1 + k, 2 + k]))
    return out


def shade(rim, spoke, face, reach):
    p = np.stack([rim, rim + face * reach[:, None] * 0.5, rim + face * reach[:, None]], 1)
    n = np.repeat(spoke[:, None], 3, 1)
    uv = np.full((p.size // 3, 2), 0.4)
    t = hardware.lattice(len(rim), 3)
    outer, inner = p + n * 0.006, p
    lip = np.stack([inner[:, -1], outer[:, -1]], 1)
    white = [hardware.wound(outer.reshape(-1, 3), uv, n.reshape(-1, 3), t.copy()), hardware.wound(lip.reshape(-1, 3), np.full((lip.size // 3, 2), 0.4), np.tile(face, (lip.size // 3, 1)), hardware.lattice(len(rim), 2))]
    return white, [hardware.wound(inner.reshape(-1, 3), uv.copy(), -n.reshape(-1, 3), t.copy())]


def visor(centre, right, face, radius=LENS + 0.022, deep=0.19):
    a = np.linspace(-0.42, np.pi + 0.42, 21)
    spoke = np.cos(a)[:, None] * right + np.sin(a)[:, None] * UP
    return shade(centre + spoke * radius, spoke, face, deep * (0.36 + 0.64 * np.clip((np.sin(a) + 0.42) / 1.42, 0, 1) ** 0.8))


def cell(centre, axes, name):
    from .structures import disc

    right, _, face = axes
    front = centre + face * DEEP / 2
    white, black = visor(front, right, face)
    return {
        "signal_white": [*casing(centre, axes, (CELL - 0.006, TALL, DEEP)), *white],
        "signal_black": [disc(front + face * 0.002, face, 0, LENS + 0.021), *black],
        f"signal_{name}": [disc(front + face * 0.005, face, 0, LENS)],
    }


def clamp(foot, high, radius, way):
    side = np.cross(UP, way)
    made = [hardware.lathe(foot + UP * (high + y), UP, [radius + 0.004, radius + 0.014, radius + 0.014, radius + 0.004], [-0.025, -0.02, 0.02, 0.025], 18) for y in (-0.075, 0.075)]
    made += [hardware.block(foot + way * (radius + 0.05) + UP * (high + y), (way, UP, side), (0.14, 0.035, 0.13)) for y in (-0.075, 0.075)]
    return [*made, hardware.block(foot + way * (radius + 0.09) + UP * high, (way, UP, side), (0.03, 0.2, 0.11))]


def cable(a, b, sag=0.12, radius=0.011):
    from .shop import swept

    t = np.linspace(0, 1, 9)[:, None]
    return swept(a + (b - a) * t - UP * sag * 4 * t * (1 - t), radius, 6)


def pole(foot, high, way, brown=False, camera=False):
    radius = 0.095 if brown else 0.1
    top = high + RISE + ABOVE
    made = {"sash_brown" if brown else "steel": [hardware.rod(foot - UP * 0.5, foot + UP * top, radius, 18, None if brown else foot[1]), hardware.lathe(foot + UP * top, UP, [radius + 0.004, radius + 0.004, 0.0], [-0.04, 0.004, 0.012], 18)]}
    side = np.cross(UP, way)
    made["signal_white"] = casing(foot - side * (radius + 0.09) + UP * (high + 0.62), (way, UP, side), (0.2, 0.34, 0.15), 0.02, 0.012, 0.012)
    bands = [hardware.lathe(foot + UP * y, UP, [radius + 0.003, radius + 0.009, radius + 0.009, radius + 0.003], [-0.016, -0.012, 0.012, 0.016], 18) for y in (high + 0.52, high + 0.74, high - 0.62, high * 0.5, 1.7)]
    lead = foot - side * (radius + 0.02)
    made["signal_black"] = [cable(lead + UP * (high + 0.45), foot + way * (radius + 0.02) + UP * (high - 0.02), 0.06, 0.013), cable(foot + way * (radius + 0.02) + UP * (high - 0.02), lead + UP * (high - 1.1), 0.0, 0.016), cable(lead + UP * (high - 1.1), lead + UP * 0.4, 0.0, 0.016)]
    if camera:
        at = foot + UP * (top - 0.22) + way * 0.62
        bands += [hardware.rod(foot + UP * (top - 0.22), at, 0.022, 8), hardware.rod(at, at + UP * 0.1, 0.015, 8)]
        made["signal_white"] += casing(at + UP * 0.16, (side, UP, way), (0.17, 0.19, 0.24), 0.02, 0.01, 0.01)
        made["signal_black"].append(cable(at + UP * 0.08, foot + UP * (top - 0.75) + way * radius, 0.05))
    made["bracket"] = bands
    return made


def signal(foot, tip, high, face, style):
    style, *words = style.split("+")
    style = style.removesuffix("_plain")
    head = np.array([tip[0], foot[1] + high, tip[2]])
    right = np.cross(UP, face)
    axes = (right, UP, face)
    way = hardware.unit((head - foot) * [1, 0, 1])
    groups = [cell(head + right * k * CELL, axes, name) for k, name in zip((-1, 0, 1), LIGHTS[style])]
    if style == "go_arrow":
        groups += [cell(head + right * k * CELL - UP * (TALL + 0.015), axes, name) for k, name in ((0, "arrow_up"), (1, "arrow_right"))]
        groups.append({"bracket": [hardware.rod(head + right * 0.2 - face * 0.12 + UP * 0.1, head + right * 0.2 - face * 0.12 - UP * 0.55, 0.016, 6)]})
    rail = head + UP * RISE - face * BEHIND
    far = 0.62
    toward = -np.sign(right @ way) if abs(right @ way) > 0.2 else 0.0
    joint = rail + right * toward * far
    steel = [hardware.rod(rail - right * far, rail + right * far, PIPE, 14)]
    steel += [hardware.lathe(rail + right * k * far, right * k, [PIPE, PIPE + 0.006, PIPE + 0.006, 0.0], [-0.02, -0.018, 0.008, 0.01], 14) for k in (-1, 1)]
    steel += [hardware.block(rail + right * k * 0.52 + face * 0.045, axes, (0.07, 0.13, 0.1)) for k in (-1, 1)]
    if "hung" not in words or "armed" in words:
        steel += [hardware.rod(foot + UP * (high + RISE), joint, PIPE, 14)]
        steel += clamp(foot, high + RISE, 0.1, way)
    groups.append({"bracket": steel})
    if "hung" not in words:
        groups.append(pole(foot, high, way, "brown" in words, "camera" in words))
        groups.append({"signal_black": [cable(foot + way * 0.12 + UP * (high - 0.02), head - face * 0.09 - way * 0.35, 0.16)]})
    groups.append(crossing.signal_extras(head, foot, face, words, joint))
    return crossing.merged(*groups)


def window(centre, right, face, wide=0.29, tall=0.33, deep=0.17):
    ring = outline(wide, tall, 0.06, 6)[:-1]
    ring = np.roll(ring, 0, axis=0)
    turn = np.arctan2(ring[:, 1] / tall, ring[:, 0] / wide)
    order = np.argsort((turn + 0.62) % (2 * np.pi))
    ring, turn = ring[order], (turn[order] + 0.62) % (2 * np.pi)
    keep = turn < np.pi + 1.24
    ring = ring[keep]
    ring = np.vstack([[wide / 2, -tall * 0.36], ring[ring[:, 1] > -tall * 0.36], [-wide / 2, -tall * 0.36]])
    spoke = hardware.unit(np.gradient(ring, axis=0)[:, ::-1] * [1, -1])
    reach = deep * (0.3 + 0.7 * np.clip(ring[:, 1] / tall + 0.5, 0, 1))
    world = ring[:, :1] * right + ring[:, 1:] * UP
    return shade(centre + world, spoke[:, :1] * right + spoke[:, 1:] * UP, face, reach)


def walk(foot, high, face, style, reach=0.8, tip=None, top=0.0):
    from . import corners
    from .structures import picture

    style, *words = style.split("+")
    side = np.cross(UP, face)
    axes = (side, UP, face)
    out = side * reach if tip is None else (tip - foot) * [1, 0, 1]
    far = np.linalg.norm(out)
    way = out / far
    head, arm = foot + out + UP * high, foot + UP * (high + 0.6)
    radius = 0.1 if "shared" in words or top > 6 else 0.07
    lit = "stop" if style.startswith("stop") else "go"
    front = head + face * 0.08
    made = {"signal_white": casing(head, axes, (0.42, 0.88, 0.16), 0.06), "signal_black": [picture(front + face * 0.002, face, 0.33, 0.8)], f"walk_{lit}_lit": [picture(front + face * 0.004, face, 0.29, 0.76)]}
    for y in (0.195, -0.195):
        white, black = window(front + UP * y, side, face)
        made["signal_white"] += white
        made["signal_black"] += black
    bracket = [hardware.rod(arm + out, head + UP * 0.42, 0.028, 10), hardware.block(arm + out - UP * 0.02, axes, (0.13, 0.1, 0.13))]
    if "hung" not in words:
        bracket += [hardware.block(foot + way * (far + 0.1) / 2 + UP * (high + 0.6), (way, UP, np.cross(way, UP)), (far + 0.1, 0.07, 0.07)), *clamp(foot, high + 0.6, radius, way)]
        made["signal_black"].append(cable(head + UP * 0.43 - face * 0.03, foot + way * 0.1 + UP * (high + 0.35), 0.12))
    made["bracket"] = bracket
    beside = (tip is None or "push" in words) and abs(way @ side) * far > 0.75
    if beside:
        plate = foot + way * 0.36 + UP * (high + 0.02)
        bracket += [hardware.rod(arm + way * 0.36, plate + UP * 0.3, 0.01, 6), hardware.block(plate - face * 0.012, axes, (0.17, 0.62, 0.015))]
        made["sign_push"] = [picture(plate, face, 0.16, 0.6)]
    groups = [made]
    if "push" in words:
        groups.append(corners.button(foot, face, picture, radius, not beside))
    if "box" in words:
        groups.append(corners.control(foot, face, way, radius))
    if "shared" not in words:
        groups.append({"steel": [hardware.rod(foot - UP * 0.5, foot + UP * (top or high + 0.9), radius, 14, foot[1])]})
    return crossing.merged(*groups)
