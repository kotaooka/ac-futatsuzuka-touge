import numpy as np

from . import hardware

UP = np.array([0.0, 1.0, 0.0])
COVER = (0.12, 2.1)


def stay(foot, pole, high):
    top = pole * [1, 0, 1] + UP * (pole[1] + high)
    way = hardware.unit(top - foot)
    long = np.linalg.norm(top - foot)
    low, tall = foot + way * COVER[0], foot + way * COVER[1]
    grip = foot + way * long * 0.62
    return {
        "wire": [hardware.rod(foot + way * 1.2, top, 0.008, 6)],
        "steel": [hardware.rod(foot - way * 0.4, low, 0.012, 8), hardware.rod(top - way * 0.05, top + way * 0.12, 0.02, 8)],
        "gas_yellow": [hardware.rod(low, tall, 0.038, 12)],
        "sash_dark": [hardware.rod(tall - way * 0.02, tall + way * 0.13, 0.044, 12), hardware.rod(low + way * 1.0, low + way * 1.16, 0.0395, 12)],
        "case_white": [hardware.rod(grip, grip + way * 0.16, 0.05, 10)],
    }


def solar(foot, high, face):
    side = np.cross(UP, face)
    axes = (side, UP, face)
    tilt = np.radians(30)
    normal, slope = UP * np.cos(tilt) + face * np.sin(tilt), UP * np.sin(tilt) - face * np.cos(tilt)
    head = foot + UP * high
    box = foot + UP * (high - 1.25) + face * 0.16
    return {
        "sash_dark": [
            hardware.rod(foot - UP * 0.5, head, 0.045, 14),
            hardware.block(box, axes, (0.34, 1.1, 0.24)),
            hardware.block(box + UP * 0.59 + face * 0.03, axes, (0.42, 0.05, 0.34)),
            hardware.block(head + normal * 0.03, (side, slope, normal), (0.74, 0.56, 0.035)),
            *(hardware.block(box + UP * y - face * 0.13, axes, (0.4, 0.05, 0.05)) for y in (-0.4, 0.4)),
        ],
        "window_pane": [hardware.block(head + normal * 0.052, (side, slope, normal), (0.68, 0.5, 0.006))],
        "steel": [hardware.block(foot + UP * 0.015, axes, (0.26, 0.03, 0.26)), hardware.rod(head - UP * 0.35 + face * 0.02, head + slope * 0.2, 0.014, 6), hardware.rod(box - UP * 0.55, foot + UP * 0.2 + face * 0.04, 0.012, 6)],
    }
