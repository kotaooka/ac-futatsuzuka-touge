from itertools import pairwise

import numpy as np

from . import crossing, hardware

UP = hardware.UP
KINDS = ("clipboard", "townsign", "namepillar", "bareframe", "crossrail", "platepole")
NOTICES = {"ad_graveyard": (1.9, 3.2, True), "flag_rest": (0.6, 2.2, True)}
DOUBLE = ("flag_rest",)
SIZES = {"shop_rear": (1.14, 0.76), "shop_quiet": (0.96, 0.6)}
STAND = 0.118
CORD = 0.045


def put(made, name, *parts):
    made.setdefault(name, []).extend(parts)


def across(face):
    return np.cross(UP, face), UP, face


def control(foot, face, way, radius=0.1):
    from .beacon import casing

    aside = np.cross(UP, way)
    aside = aside if aside @ face <= 0 else -aside
    axes = np.cross(UP, aside), UP, aside
    box = foot + aside * (radius + 0.1) + UP * 1.75
    made = {"signal_white": casing(box, axes, (0.3, 0.46, 0.17), 0.02, 0.012, 0.012)}
    made["bracket"] = [hardware.lathe(foot + UP * (1.75 + y), UP, [radius + 0.003, radius + 0.01, radius + 0.01, radius + 0.003], [-0.02, -0.015, 0.015, 0.02], 18) for y in (-0.15, 0.15)]
    return made


def button(foot, face, picture, radius=0.1, plate=False):
    axes = across(face)
    made = {"gas_yellow": [hardware.block(foot + face * (radius + 0.035) + UP * 1.05, axes, (0.12, 0.2, 0.08))]}
    made["signal_black"] = [hardware.lathe(foot + face * (radius + 0.074) + UP * 1.03, face, [0.024, 0.024, 0.0], [0.0, 0.012, 0.014], 12)]
    if plate:
        centre = foot + face * (radius + 0.03) + UP * 1.62
        put(made, "bracket", hardware.block(centre - face * 0.012, axes, (0.17, 0.62, 0.015)))
        made["sign_push"] = [picture(centre, face, 0.16, 0.6)]
    return made


def clipboard(foot, low, face, style):
    wide, high = SIZES[style]
    axes = side, _, _ = across(face)
    centre = foot + face * STAND + UP * (low + high / 2)
    made = {f"sign_{style}": [crossing.plate(centre, face, wide, high, 0.02)], "steel": [hardware.block(centre, axes, (wide, high, 0.012))]}
    spots = [(x * wide * 0.4, y * high * 0.36) for x in (-1, 1) for y in (-1, 1)]
    for x, y in spots:
        at = centre + side * x + UP * y
        put(made, "steel", hardware.block(at - face * STAND / 2, axes, (0.035, 0.035, STAND)), hardware.block(at - face * (STAND + 0.008), axes, (0.09, 0.05, 0.012)))
    made["bolt"] = crossing.bolts(centre + face * 0.012, face, spots, 0.011)
    return made, []


def townsign(foot, face, picture):
    from . import lumber, roadside

    return lumber.stand(foot, face, picture), [roadside.barrier(foot + np.cross(UP, face) * np.array([[-0.85], [0.85]]), high=2.7)]


def namepillar(foot, high, face, wide=0.42):
    axes = across(face)
    made = {"wall_concrete": [], "sign_name_pillar": [crossing.plate(foot + UP * (0.3 + (high - 0.42) / 2), face, wide * 0.66, high - 0.62, wide + 0.012)]}
    put(made, "wall_concrete", hardware.block(foot - UP * 0.1, axes, (wide + 0.36, 0.5, wide + 0.36)))
    put(made, "wall_concrete", hardware.block(foot + UP * (0.15 + (high - 0.27) / 2), axes, (wide, high - 0.27, wide)))
    put(made, "wall_concrete", hardware.block(foot + UP * (high - 0.09), axes, (wide - 0.05, 0.06, wide - 0.05)), hardware.block(foot + UP * (high - 0.04), axes, (wide - 0.14, 0.08, wide - 0.14)))
    return made, [hardware.block(foot + UP * high / 2, axes, (wide, high, wide))]


def bareframe(foot, high, face, wide=1.7, low=0.7):
    axes = side, _, _ = across(face)
    made = {"steel": []}
    for k in (-1, 1):
        put(made, "steel", hardware.rod(foot + side * k * wide / 2 - UP * 0.5, foot + side * k * wide / 2 + UP * high, 0.035, 12))
    for y in (low, (low + high) / 2, high - 0.03):
        put(made, "steel", hardware.block(foot + UP * y, axes, (wide, 0.045, 0.045)))
    return made, [hardware.block(foot + side * k * wide / 2 + UP, axes, (0.1, 2.5, 0.1)) for k in (-1, 1)]


def crossrail(foot, high):
    from . import roadside

    made = {"wall_plank_old": []}
    for a, b in pairwise(foot):
        a, b = a.copy(), b.copy()
        whole = np.linalg.norm((b - a) * [1, 0, 1])
        count = max(round(whole / 1.5), 1)
        posts = a + (b - a) * np.linspace(0, 1, count + 1)[:, None]
        way = hardware.unit((b - a) * [1, 0, 1])
        axes = way, UP, np.cross(way, UP)
        for at in posts:
            put(made, "wall_plank_old", hardware.block(at + UP * (high / 2 - 0.2), axes, (0.09, high + 0.4, 0.09)))
        for at, to in pairwise(posts):
            lean = hardware.unit(to - at)
            middle, long = (at + to) / 2, np.linalg.norm(to - at)
            rise = hardware.unit(np.cross(axes[2], lean))
            rise = rise if rise[1] > 0 else -rise
            for y, thick in ((high - 0.03, 0.07), (0.14, 0.06)):
                put(made, "wall_plank_old", hardware.block(middle + UP * y, (lean, rise, axes[2]), (long, thick, 0.07 if y > 0.5 else CORD)))
            for k in (-1, 1):
                p, q = at + UP * (0.17 if k > 0 else high - 0.07), to + UP * (high - 0.07 if k > 0 else 0.17)
                slant = hardware.unit(q - p)
                over = hardware.unit(np.cross(axes[2], slant))
                put(made, "wall_plank_old", hardware.block((p + q) / 2 + axes[2] * 0.012 * k, (slant, over if over[1] > 0 else -over, axes[2]), (np.linalg.norm(q - p) - 0.08, 0.05, 0.022)))
    return made, [roadside.barrier(foot, high=high)]


def platepole(foot, high, face, wide=0.95):
    axes = side, _, _ = across(face)
    made = {"steel": [hardware.rod(foot - UP * 0.5, foot + UP * high, 0.04, 12)]}
    level = high - 0.05
    for name, tall in (("sign_way_grave", 0.68), ("panel_white", 0.52)):
        centre = foot - side * (wide / 2 - 0.12) + face * 0.07 + UP * (level - tall / 2)
        put(made, name, crossing.plate(centre, face, wide, tall, 0.03))
        put(made, "steel", hardware.block(centre, axes, (wide, tall, 0.02)), hardware.block(foot + face * 0.045 + UP * (level - tall / 2), axes, (0.1, 0.05, 0.05)))
        level -= tall + 0.05
    return made, [hardware.block(foot + UP, axes, (0.1, 2.5, 0.1))]


def built(thing, foot, face, picture):
    if thing.kind == "clipboard":
        return clipboard(foot[0], thing.high, face, thing.style)
    if thing.kind == "townsign":
        return townsign(foot[0], face, picture)
    if thing.kind == "crossrail":
        return crossrail(foot, thing.high)
    return {"namepillar": namepillar, "bareframe": bareframe, "platepole": platepole}[thing.kind](foot[0], thing.high, face)


def boards(plate, black, brush):
    flat = {"upright": False}
    leaf, gold, stone, ink, plum, white = (22, 74, 46), (232, 196, 66), (150, 148, 140), (44, 42, 40), (92, 44, 122), (232, 232, 226)
    out = {"ad_graveyard": plate(brush, (1024, 2048), leaf, [("みどり霊園", 720, 110, 290, gold), ("緑の丘墓苑", 320, 110, 290, gold), ("駐車場", 380, 1860, 190, white, flat)])}
    from PIL import ImageDraw

    draw = ImageDraw.Draw(out["ad_graveyard"])
    draw.rectangle([10, 10, 1013, 2037], outline=white, width=12)
    draw.rounded_rectangle([690, 1755, 865, 1965], 24, fill=(30, 84, 168))
    draw.text((777, 1860), "P", font=sized(black, 170), fill=white, anchor="mm")
    draw.polygon([(975, 1860), (905, 1790), (905, 1930)], fill=white)
    out["flag_rest"] = plate(brush, (256, 1024), plum, [("墓所ご案内", 128, 70, 170, white)])
    out["name_pillar"] = plate(brush, (256, 2048), stone, [("みどり霊園", 128, 150, 210, ink), ("入口", 128, 1480, 170, ink)])
    out["way_grave"] = plate(black, (1024, 512), white, [("入口", 512, 130, 150, (40, 96, 160), flat), ("みどり霊園", 512, 350, 160, (40, 96, 160), flat)], (40, 96, 160))
    return out


def sized(font, size):
    from PIL import ImageFont

    return ImageFont.truetype(str(font), size)
