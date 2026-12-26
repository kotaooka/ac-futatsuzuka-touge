import itertools

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import closing, hardware

UP = hardware.UP
MIDDLE = 0.17


def cut(at, way, radius):
    axis, side, rise = hardware.frame(way)
    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    ring = np.cos(a)[:, None] * side + np.sin(a)[:, None] * rise
    p = np.vstack([at, at + ring * radius])
    uv = np.vstack([[0.5, 0.5], np.c_[0.5 + np.cos(a) * 0.48, 0.5 + np.sin(a) * 0.48]])
    k = np.arange(12)
    return hardware.wound(p, uv, np.tile(axis, (13, 1)), np.c_[np.zeros(12, int), 1 + k, 1 + (k + 1) % 12])


def logs(foot, face, long, wide, high, seed=0):
    rng = np.random.default_rng(seed + int(abs(foot[0] * 31 + foot[2] * 17)))
    way = np.cross(UP, face)
    made = {"bark_leafy": [], "log_end": []}
    level, count = 0.0, int(wide / (2 * MIDDLE))
    while level + MIDDLE * 1.2 < high and count > 0:
        for k in range(count):
            radius = MIDDLE * rng.uniform(0.72, 1.0)
            across = (k - (count - 1) / 2) * 2 * MIDDLE + rng.normal(0, 0.02)
            tall = level + radius
            reach = long / 2 * rng.uniform(0.86, 1.0)
            lean = hardware.unit(way + face * rng.normal(0, 0.012) + UP * rng.normal(0, 0.004))
            centre = foot + face * across + UP * tall + way * rng.normal(0, 0.12)
            taper = radius * rng.uniform(0.8, 0.97)
            made["bark_leafy"].append(hardware.lathe(centre - lean * reach, lean, [radius, (radius + taper) / 2, taper], [0.0, reach, 2 * reach], 12, u=(0.0, 0.8), v=[0.0, reach / 1.4, 2 * reach / 1.4]))
            made["log_end"] += [cut(centre - lean * reach, -lean, radius), cut(centre + lean * reach, lean, taper)]
        level += MIDDLE * 1.66
        count -= 1 if rng.random() < 0.8 else 2
    return made


def crate(foot, face, wide, high, deep=1.2):
    way = np.cross(UP, face)
    axes = (way, UP, face)
    bar = 0.07
    frame, sides = [], []
    for x in (-1, 1):
        for z in (-1, 1):
            frame.append(hardware.block(foot + way * x * (wide - bar) / 2 + face * z * (deep - bar) / 2 + UP * high / 2, axes, (bar, high, bar)))
    for y in (0.13, high * 0.55, high - bar / 2):
        for k in (-1, 1):
            frame.append(hardware.block(foot + UP * y + face * k * (deep - bar) / 2, axes, (wide, bar, bar)))
            frame.append(hardware.block(foot + UP * y + way * k * (wide - bar) / 2, axes, (bar, bar, deep)))
    for k in (-1, 1):
        frame.append(hardware.block(foot + UP * high / 2 + face * k * (deep - bar) / 2, axes, (bar, high - 0.1, bar * 0.9)))
        sides.append(hardware.block(foot + UP * (high * 0.5 + 0.03) + face * k * (deep / 2 - bar), axes, (wide - bar * 2, high - 0.2, 0.03)))
        sides.append(hardware.block(foot + UP * (high * 0.5 + 0.03) + way * k * (wide / 2 - bar), axes, (0.03, high - 0.2, deep - bar * 2)))
    sides.append(hardware.block(foot + UP * high * 0.72, axes, (wide - bar * 2, 0.03, deep - bar * 2)))
    return {"sill_rust": frame, "wall_plank_old": sides}


def cones(foot):
    made = {"cone": [part for at in foot for part in closing.cone(at)]}
    if len(foot) > 1:
        made["bar"] = [closing.bar(a, b) for a, b in itertools.pairwise(foot)]
    return made


def stand(foot, face, picture):
    way = np.cross(UP, face)
    axes = (way, UP, face)
    timber = [hardware.block(foot + way * x + UP * (tall - 0.5) / 2, axes, (0.18, tall + 0.5, 0.18)) for x, tall in ((-0.82, 2.72), (0.82, 3.6))]
    board = foot + UP * 1.62
    mark = foot + UP * 3.18 + way * 0.45
    return {
        "wall_plank_old": timber,
        "steel": [hardware.block(board, axes, (1.46, 2.06, 0.04)), hardware.block(mark, axes, (0.52, 0.66, 0.04))],
        "sign_info_board": [picture(board + face * 0.026, face, 1.46, 2.06)],
        "sign_info_mark": [picture(mark + face * 0.026, face, 0.52, 0.66), picture(mark - face * 0.026, -face, 0.52, 0.66)],
    }


def pictures(picture, grain):
    rng = np.random.default_rng(907)
    y, x = (np.mgrid[0:256, 0:256] + 0.5) / 256 - 0.5
    far = np.hypot(x * 1.03, y) + 0.012 * np.sin(3 * np.arctan2(y, x) + 1)
    rings = 0.9 + 0.1 * np.sin(far * 210)
    crack = np.exp(-((np.abs((np.arctan2(y, x) * 5 / np.pi) % 2 - 1) / 0.035) ** 2)) * (far > 0.12)
    wood = np.array([150, 120, 86]) * (rings * (1 - 0.45 * crack))[..., None] * (0.75 + 0.25 * grain[:256, :256])
    wood = np.where((far > 0.44)[..., None], np.array([62, 48, 38]), wood * np.where(far < 0.16, 0.8, 1.0)[..., None])
    y, x = np.mgrid[0:512, 0:512]
    board = (y // 64).astype(int)
    fibre = np.repeat(rng.normal(1, 0.06, (512, 32)), 16, axis=1)
    seam = np.where(y % 64 < 4, 0.35, 1.0)
    old = np.array([112, 104, 94]) * (rng.normal(1, 0.1, 8)[board] * fibre * seam)[..., None] * (0.7 + 0.3 * grain[:512, :512])
    return {"log_end": picture(wood), "wall_plank_old": picture(old)}


def signs(bold, narrow):
    blue, green, white = (26, 82, 156), (24, 52, 48), (236, 238, 234)
    image = Image.new("RGB", (728, 1024), green)
    draw = ImageDraw.Draw(image)
    put = lambda text, x, y, size, ink, font=bold: draw.text((x, y), text, font=ImageFont.truetype(str(font), size), fill=ink, anchor="mm")
    for k, (title, roman, far) in enumerate((("日の出町役場", "Hinode Town Office", "1980m"), ("みどり温泉入口", "Midori Onsen Ent.", "420m"))):
        top = 6 + k * 196
        draw.rectangle([0, top - 6, 728, top + 186], fill=white)
        draw.rounded_rectangle([10, top + 4, 718, top + 180], 60, outline=blue, width=6)
        side = 110 if k == 0 else 628
        put(title, 440 if k == 0 else 290, top + 70, 68 if k == 0 else 62, blue)
        put(roman, 440 if k == 0 else 290, top + 142, 50, blue, narrow)
        put(far, side, top + 148, 44, blue, narrow)
        tip = [(0, -54), (40, -14), (24, 0), (9, -15), (9, 52), (-9, 52), (-9, -15), (-24, 0), (-40, -14)]
        draw.polygon([(side + (x if k == 0 else -y), top + 68 + (y if k == 0 else x)) for x, y in tip], fill=blue)
    draw.ellipse([36, 432, 186, 582], fill=white)
    draw.ellipse([98, 448, 124, 474], fill=green)
    draw.polygon([(88, 488), (124, 488), (124, 552), (138, 552), (138, 564), (84, 564), (84, 552), (98, 552), (98, 500), (88, 500)], fill=green)
    put("日の出町エリアマップ", 456, 478, 50, white)
    put("Hinode Town Area Map", 456, 546, 48, white, narrow)
    put("日の出町大久野", 400, 690, 56, white)
    put("Oguno, Hinode Town", 400, 762, 48, white, narrow)
    draw.polygon([(196, 906), (236, 842), (580, 842), (620, 906), (580, 970), (236, 970)], fill=blue, outline=white, width=6)
    draw.regular_polygon((284, 906, 50), 6, fill=white)
    put("31", 284, 906, 54, blue, narrow)
    put("秋川街道", 450, 886, 58, white)
    put("Akigawa-kaido Ave.", 450, 942, 34, white, narrow)
    mark = Image.new("RGB", (400, 512), green)
    pen = ImageDraw.Draw(mark)
    pen.ellipse([60, 30, 340, 310], fill=white)
    pen.ellipse([176, 62, 226, 112], fill=green)
    pen.polygon([(158, 136), (226, 136), (226, 256), (250, 256), (250, 278), (150, 278), (150, 256), (176, 256), (176, 158), (158, 158)], fill=green)
    pen.text((200, 380), "日の出町エリアマップ", font=ImageFont.truetype(str(bold), 38), fill=white, anchor="mm")
    pen.text((200, 436), "Hinode Town Area Map", font=ImageFont.truetype(str(narrow), 42), fill=white, anchor="mm")
    return {"info_board": image.resize((1024, 1024), Image.LANCZOS), "info_mark": mark.resize((512, 512), Image.LANCZOS)}
