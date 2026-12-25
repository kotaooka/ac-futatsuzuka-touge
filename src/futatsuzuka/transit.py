import numpy as np

from . import hardware

UP = hardware.UP
STOPS = {"community": (0.42, 1.05, 1.15), "plain": (0.45, 0.9, 1.2)}
HEAD = 0.2


def panel(centre, face, wide, high):
    right = np.cross(UP, face) * wide / 2
    rise = UP * high / 2
    p = np.array([centre - right - rise, centre + right - rise, centre + right + rise, centre - right + rise])
    return hardware.wound(p, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(face, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]))


def rounded(wide, deep, turn=0.05, steps=5):
    a = np.linspace(0, np.pi / 2, steps)
    corner = np.stack([np.cos(a), np.sin(a)], 1) * turn
    x, y = wide / 2 - turn, deep / 2 - turn
    parts = [corner + [x, y], corner[:, ::-1] * [-1, 1] + [-x, y], -corner - [x, y], corner[:, ::-1] * [1, -1] + [x, -y]]
    return np.concatenate([parts[0], parts[1], parts[2], parts[3]])


def case(centre, face, wide, high, deep):
    right = np.cross(UP, face)
    ring = rounded(wide, deep)
    ring = np.r_[ring, ring[:1]]
    out = hardware.unit(np.gradient(ring, axis=0)[:, ::-1] * [1, -1])
    level = np.array([-high / 2, high / 2])
    p = centre + ring[:, None, :1] * right + ring[:, None, 1:] * face + level[None, :, None] * UP
    normal = np.repeat((out[:, :1] * right + out[:, 1:] * face)[:, None], 2, 1)
    uv = np.stack(np.meshgrid(level, np.linspace(0, 1, len(ring))), -1)
    skin = [hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(len(ring), 2))]
    for k, way in ((0, -UP), (1, UP)):
        lid = np.r_[[centre + UP * level[k]], p[:-1, k]]
        i = np.arange(1, len(lid))
        skin.append(hardware.wound(lid, lid[:, [0, 2]], np.tile(way, (len(lid), 1)), np.c_[np.zeros(len(i), int), i, np.roll(i, -1)]))
    return skin


def stop(foot, high, face, style):
    wide, tall, low = STOPS[style]
    deep = 0.14
    centre, head = foot + UP * (low + tall / 2), foot + UP * (high - HEAD)
    made = {
        "steel": [
            hardware.lathe(foot, UP, [0.03, 0.03, 0.026, 0.0], [-0.4, high - HEAD, high - HEAD + 0.02, high - HEAD + 0.03], 16),
            hardware.lathe(foot, UP, [0.17, 0.17, 0.15, 0.05, 0.045], [-0.1, 0.035, 0.05, 0.06, 0.12], 24),
            hardware.lathe(head - face * 0.022, face, [HEAD, HEAD + 0.012, HEAD + 0.012, HEAD], [0.0, 0.0, 0.044, 0.044], 36),
        ],
        "sash_white" if style == "community" else "sash_dark": case(centre, face, wide, tall, deep),
    }
    for way in (face, -face):
        made.setdefault(f"sign_bus_{style}", []).append(panel(centre + way * (deep / 2 + 0.004), way, wide - 0.07, tall - 0.07))
        made.setdefault("sign_bus_head", []).append(hardware.dish(head + way * 0.016, way, HEAD, 0.004))
    return made
