from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from . import hardware, roadside
from .fittings import Spot
from .hardware import UP
from .premium import quad

KINDS = ("gabled", "beamsign", "whiterail", "tealfence", "cabinet", "discpole", "slimmark")
LINES = ("whiterail", "tealfence")
NOTICES = {"wayg_litter": (0.55, 0.95, True)}
GAP = 0.42
SIZES = {"end": (0.36, 0.36), "limit": (0.44, 0.44), "nopass": (0.44, 0.44), "nopark": (0.44, 0.44), "arrow": (0.42, 0.13), "curve": (0.34, 1.74)}
ROUND = ("end", "limit", "nopass", "nopark")
LEAF = np.array([[-0.8, -0.335], [0.45, -0.335], [0.8, 0.335], [-0.8, 0.335]])
PANEL = (1.95, 3.0)
STRIP = 0.45


def put(made, name, *parts):
    for part in parts:
        made.setdefault(name, []).extend(part if isinstance(part, list) else [part])


def plate(s, x, y, d):
    return quad([s.at(x[0], y[0], d), s.at(x[1], y[0], d), s.at(x[1], y[1], d), s.at(x[0], y[1], d)], [[0, 1], [1, 1], [1, 0], [0, 0]], s.face)


def shaped(centre, face, ring, wide, high):
    ring = np.asarray(ring, float)
    area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - ring[:, 1] * np.roll(ring[:, 0], -1))
    ring = ring if area > 0 else ring[::-1]
    p = centre + ring[:, :1] * np.cross(UP, face) + ring[:, 1:] * UP
    k = np.arange(1, len(ring) - 1)
    return hardware.wound(p, np.c_[ring[:, 0] / wide + 0.5, 0.5 - ring[:, 1] / high], np.tile(face, (len(p), 1)), np.c_[np.zeros(len(k), int), k, k + 1])


def edged(centre, face, ring, deep):
    side, out = np.cross(UP, face), []
    p = centre + ring[:, :1] * side + ring[:, 1:] * UP
    middle = p.mean(0)
    for a, b in zip(p, np.roll(p, -1, 0), strict=True):
        n = hardware.unit(np.cross(b - a, face))
        n = n if n @ ((a + b) / 2 - middle) > 0 else -n
        out.append(quad([a, b, b - face * deep, a - face * deep], [[0.1, 0.1], [0.5, 0.1], [0.5, 0.15], [0.1, 0.15]], n))
    return out


def beam(a, b, up, wide, deep, spread=0.5):
    way = hardware.unit(b - a)
    out = hardware.unit(np.cross(way, up))
    return hardware.block((a + b) / 2, (way, np.cross(out, way), out), (np.linalg.norm(b - a), wide, deep), uv=(0.1, 0.15), spread=spread)


def gabled(foot, face, high):
    s, made = Spot(foot, face), {}
    half, eave = PANEL[0] / 2, high - 0.58
    low = eave - PANEL[1]
    put(made, "sign_wayg_spring", plate(s, (-half, half), (low, eave), 0.045))
    put(made, "sign_wayg_rest", plate(s, (-half, half), (low - 0.08 - STRIP, low - 0.08), 0.045))
    put(made, "steel", s.plain((-half, half), (low, eave), (-0.03, 0.04)), s.plain((-half, half), (low - 0.08 - STRIP, low - 0.08), (-0.03, 0.04)))
    for k in (-1, 1):
        put(made, "wayg_black", s.plain((k * (half + 0.05) - 0.05, k * (half + 0.05) + 0.05), (-0.6, eave + 0.02), (-0.05, 0.06)))
    put(made, "wayg_black", *(s.plain((-half, half), (y - 0.035, y + 0.035), (-0.05, 0.055)) for y in (low - 0.04, low - 0.12 - STRIP)), s.plain((-half - 0.22, half + 0.22), (eave - 0.01, eave + 0.07), (-0.06, 0.07)))
    base, peak, reach = eave + 0.07, high, half + 0.16
    gable = np.array([[-reach, base], [reach, base], [0.0, peak]]) - [0, (base + peak) / 2]
    put(made, "trim_white", shaped(s.at(0, (base + peak) / 2, 0.0), face, gable, 2 * reach, peak - base), shaped(s.at(0, (base + peak) / 2, -0.012), -face, gable, 2 * reach, peak - base))
    rise = (peak - base) / reach
    for x in np.arange(-reach + 0.17, reach - 0.1, 0.17):
        put(made, "wayg_black", s.plain((x - 0.014, x + 0.014), (base, peak - abs(x) * rise), (0.0, 0.03)))
    for y in np.arange(base + 0.13, peak - 0.06, 0.13):
        across = (peak - y) / rise
        put(made, "wayg_black", s.plain((-across, across), (y - 0.014, y + 0.014), (0.002, 0.034)))
    for k in (-1, 1):
        put(made, "wayg_black", beam(s.at(k * (reach + 0.1), base - 0.1 * rise, 0.0), s.at(0, peak + 0.03, 0.0), UP, 0.07, 0.16))
        put(made, "wayg_eave", beam(s.at(k * (reach + 0.02), base - 0.02 * rise - 0.045, 0.02), s.at(0, peak - 0.015, 0.02), UP, 0.02, 0.1))
        put(made, "case_white", s.box((k * (reach + 0.1) - 0.06, k * (reach + 0.1) + 0.06), (base - 0.07, base + 0.07), (-0.09, 0.1)))
    put(made, "case_white", s.box((-0.065, 0.065), (peak - 0.02, peak + 0.12), (-0.09, 0.1)))
    put(made, "wayg_black", *(s.plain((-half, half), (y - 0.03, y + 0.03), (-0.08, -0.03)) for y in (low + 0.5, low + 1.5, low + 2.5)))
    return made, [hardware.block(foot + UP * high / 2, s.axes, (PANEL[0] + 0.3, high, 0.16))]


def leaf(made, edge, face, sign, name):
    side = np.cross(UP, face)
    ring = LEAF * [sign, 1]
    centre = edge - side * 0.8
    put(made, f"sign_{name}", shaped(centre + face * 0.024, face, ring, 1.6, 0.67))
    put(made, "wayg_olive", shaped(centre - face * 0.024, -face, LEAF * [-sign, 1], 1.6, 0.67), *edged(centre + face * 0.024, face, ring, 0.048))
    for y in (-0.2, 0.2):
        put(made, "wayg_olive", hardware.block(centre - side * sign * 0.14 + UP * y - face * 0.045, (side, UP, face), (1.25, 0.05, 0.04)))


def beamsign(foot, face, low):
    s, made = Spot(foot, face), {}
    middle, top = low + 0.335, low + 0.95
    edge = s.at(0.8, middle, 0.1)
    leaf(made, edge, face, 1, "wayg_hall_left")
    a = np.radians(24)
    leaf(made, edge - s.side * 0.3 - face * 0.08, -(s.side * np.cos(a) + face * np.sin(a)), -1, "wayg_hall_right")
    put(made, "wayg_timber", beam(s.at(-0.82, -0.6, 0.0), s.at(-0.72, top, 0.0), face, 0.17, 0.19), beam(s.at(-0.3, -0.6, 0.0), s.at(0.2, top, 0.0), face, 0.17, 0.19), beam(s.at(-0.9, top + 0.075, 0.0), s.at(0.38, top + 0.075, 0.0), face, 0.15, 0.22))
    for x in (-0.6, 0.12):
        head = s.at(x, top + 0.3, 0.26)
        aim = hardware.unit(face * 0.55 - UP)
        put(made, "wayg_black", hardware.rod(s.at(x, top + 0.13, 0.0), s.at(x, top + 0.33, 0.08), 0.014, 8), hardware.rod(s.at(x, top + 0.33, 0.08), head, 0.014, 8), hardware.lathe(head - aim * 0.05, aim, [0.0, 0.05, 0.09, 0.1, 0.1, 0.0], [0.0, 0.0, 0.09, 0.15, 0.156, 0.156], 16))
        put(made, "trim_white", hardware.lathe(head + aim * 0.107, aim, [0.086, 0.0], [0.0, 0.003], 16))
    return made, [hardware.block(foot + UP * top / 2, s.axes, (1.7, top, 0.25))]


def whiterail(foot, high):
    way = np.gradient(foot, axis=0) * [1, 0, 1]
    face = hardware.unit(np.cross(UP, way))
    got = hardware.rail(foot, face, 2.0)
    made = {"beam_white": list(got["rail"]), "post_white": list(got["rail_post"])}
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))]
    for d in hardware.post_places(along[-1], 2.0, (True, True))[0]:
        at, out, run = (np.array([np.interp(d, along, line[:, k]) for k in range(3)]) for line in (foot, face, way))
        out, run = hardware.unit(out), hardware.unit(run)
        stem = at - out * hardware.POST_BACK
        put(made, "wayg_yellow", hardware.lathe(stem + UP * 0.3, UP, [hardware.POST_RADIUS + 0.003] * 2, [0.0, 0.025], 16))
        put(made, "steel", hardware.rod(stem + UP * (hardware.POST_TOP - 0.02), stem + UP * (high - 0.04), 0.016, 8), hardware.lathe(stem + UP * high - run * 0.016, run, [0.0, 0.056, 0.056, 0.0], [0.0, 0.0, 0.032, 0.032], 20))
        for k in (-1, 1):
            put(made, "wayg_glass", hardware.lathe(stem + UP * high + run * k * 0.016, run * k, [0.046, 0.034, 0.0], [0.001, 0.007, 0.01], 20))
    return made, [roadside.barrier(foot)]


def tealfence(foot, high):
    top = foot + UP * high
    made = {"wayg_teal": [hardware.rod(a - UP * 0.5, b + UP * 0.03, 0.03, 10) for a, b in zip(foot, top, strict=True)]}
    for y, r in ((0.1, 0.018), (high * 0.72, 0.018), (high, 0.026)):
        put(made, "wayg_teal", *(hardware.rod(a + UP * y, b + UP * y, r, 8) for a, b in pairwise(foot)))
    made["net"] = [roadside.curtain(foot + UP * 0.1, top, roadside.NET_TILE)]
    return made, [roadside.barrier(foot, high=high)]


def cabinet(foot, face, wide, high):
    s, made, deep = Spot(foot, face), {}, 0.42
    put(made, "wall_concrete", s.box((-wide / 2 - 0.05, wide / 2 + 0.05), (-0.5, 0.1), (-deep / 2 - 0.05, deep / 2 + 0.05), 0.02))
    put(made, "wayg_box", s.box((-wide / 2, wide / 2), (0.1, high), (-deep / 2, deep / 2), 0.015), s.box((-wide / 2 - 0.03, wide / 2 + 0.03), (high, high + 0.04), (-deep / 2 - 0.03, deep / 2 + 0.04), 0.012), s.box((-wide / 2 + 0.04, wide / 2 - 0.04), (0.16, high - 0.06), (deep / 2, deep / 2 + 0.015), 0.006))
    put(made, "wayg_black", *(s.plain((-wide * 0.3, wide * 0.3), (y, y + 0.012), (deep / 2 + 0.014, deep / 2 + 0.019)) for y in np.arange(0.24, 0.42, 0.035)))
    put(made, "steel", s.plain((wide * 0.3, wide * 0.3 + 0.03), (high * 0.52, high * 0.52 + 0.16), (deep / 2 + 0.015, deep / 2 + 0.04)))
    return made, [hardware.block(foot + UP * high / 2, s.axes, (wide, high, deep))]


def discpole(foot, face, high, style):
    s, names = Spot(foot, face), style.split("/")
    made, y = {}, high + SIZES[names[0]][1] / 2
    put(made, "post_white", hardware.rod(foot - UP * 0.5, foot + UP * (y - 0.03), 0.03, 14))
    for name in names:
        if name == "gap":
            y -= GAP
            continue
        wide, tall = SIZES[name]
        y -= tall
        middle, look = y + tall / 2, "wayg_arrow" if name == "arrow" else name
        if name in ROUND:
            a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            ring = np.c_[np.cos(a), np.sin(a)] * wide / 2
            put(made, f"sign_{look}", shaped(s.at(0, middle, 0.058), face, ring, wide, tall))
            put(made, "steel", hardware.lathe(s.at(0, middle, 0.044), face, [0.0, wide / 2, wide / 2, wide / 2 - 0.004], [0.0, 0.0, 0.012, 0.012], 32))
        else:
            put(made, f"sign_{look}", plate(s, (-wide / 2, wide / 2), (y, y + tall), 0.058))
            put(made, "steel", s.plain((-wide / 2, wide / 2), (y, y + tall), (0.044, 0.056)))
        for part in (-0.25, 0.25) if tall > 0.6 else (0.0,):
            put(made, "steel", s.plain((-0.045, 0.045), (middle + part * tall - 0.02, middle + part * tall + 0.02), (-0.036, 0.044)))
        y -= 0.02
    return made, [hardware.block(foot + UP * high / 2, s.axes, (0.12, high, 0.12))]


def slimmark(foot, face, high):
    s, made = Spot(foot, face), {}
    put(made, "post_white", hardware.rod(foot - UP * 0.4, foot + UP * (high - 0.03), 0.024, 10))
    put(made, "band_orange", s.plain((-0.06, 0.06), (high - 0.72, high), (0.024, 0.04)))
    put(made, "wayg_eave", *(s.plain((-0.061, 0.061), (high - y, high - y + 0.1), (0.023, 0.042)) for y in (0.26, 0.52)))
    return made, [hardware.block(foot + UP * high / 2, s.axes, (0.1, high, 0.1))]


def built(thing, foot, face):
    if thing.kind in LINES:
        return {"whiterail": whiterail, "tealfence": tealfence}[thing.kind](foot, thing.high)
    at = foot[0]
    if thing.kind == "cabinet":
        return cabinet(at, face, thing.base, thing.high)
    if thing.kind == "discpole":
        return discpole(at, face, thing.high, thing.style)
    return {"gabled": gabled, "beamsign": beamsign, "slimmark": slimmark}[thing.kind](at, face, thing.high)


def pictures(picture, grain, size=512):
    rng = np.random.default_rng(733)

    def noise(*wide):
        a = gaussian_filter(rng.normal(size=(size, size)), wide, mode="wrap")
        return (a / a.std())[..., None]

    def toned(ink, *waves):
        return picture(np.clip(np.array(ink) * (1 + sum(share * wave for share, wave in waves)), 0, 255))

    broad, fine = noise(26, 26), noise(1, 1)
    moss = np.clip(noise(30, 10) * 0.35 + 0.45, 0, 1)
    fibre = np.clip(1 + 0.1 * noise(1, 24) + 0.05 * noise(1, 5), 0.6, 1.3)
    return {
        "wayg_timber": picture(np.clip((np.array([176, 172, 146]) * (1 - moss) + np.array([142, 146, 84]) * moss) * fibre, 0, 255)),
        "wayg_olive": toned((126, 112, 70), (0.08, broad), (0.04, fine)),
        "wayg_black": toned((40, 40, 42), (0.08, broad), (0.05, fine)),
        "wayg_eave": toned((134, 56, 44), (0.08, broad), (0.04, fine)),
        "wayg_yellow": toned((226, 178, 44), (0.05, broad), (0.03, fine)),
        "wayg_glass": toned((222, 220, 196), (0.05, noise(3, 3)), (0.03, fine)),
        "wayg_teal": toned((44, 132, 122), (0.07, broad), (0.03, fine)),
        "wayg_box": toned((74, 84, 80), (0.08, broad), (0.04, fine)),
    }


def boards(fitted, bold, black, brush, hall):
    white, ink, red, green, blue = (232, 234, 228), (34, 34, 36), (206, 58, 58), (24, 142, 84), (28, 116, 184)
    out = {}
    spring = Image.new("RGB", (1024, 1576), white)
    draw = ImageDraw.Draw(spring)
    draw.rectangle([0, 0, 1023, 1575], outline=(46, 120, 84), width=22)
    fitted(spring, bold, "日の出の山あいの湯", 420, 90, 52, (96, 70, 60), 420)
    fitted(spring, brush, "するする温泉", 600, 220, 176, ink, 780)
    fitted(spring, bold, "ひので", 512, 470, 92, ink, 330)
    fitted(spring, black, "寛容の里", 600, 640, 170, ink, 700)
    draw.rectangle([422, 1010, 602, 1552], fill=green)
    draw.polygon([(512, 850), (334, 1030), (690, 1030)], fill=green)
    draw.rectangle([24, 1140, 999, 1400], fill=white)
    fitted(spring, black, "直進", 180, 1272, 180, red, 270)
    fitted(spring, black, "3", 388, 1262, 250, red, 130)
    fitted(spring, black, "KM", 538, 1290, 150, red, 150)
    fitted(spring, black, "先右折", 806, 1272, 180, red, 360)
    out["wayg_spring"] = spring
    rest = Image.new("RGB", (1024, 236), (222, 220, 212))
    ImageDraw.Draw(rest).rectangle([0, 0, 1023, 235], outline=(74, 76, 74), width=10)
    fitted(rest, black, "火 曜 定 休", 480, 118, 150, (142, 72, 62), 800)
    out["wayg_rest"] = rest
    for name, turn in (("wayg_hall_left", 1), ("wayg_hall_right", -1)):
        face = Image.new("RGB", (1024, 429), blue)
        draw = ImageDraw.Draw(face)

        def x(v, turn=turn):
            return v if turn > 0 else 1023 - v

        draw.line([(x(66), 130), (x(166), 130)], fill=white, width=24)
        draw.line([(x(118), 74), (x(62), 130), (x(118), 186)], fill=white, width=24, joint="curve")
        fitted(face, black, hall, x(560), 130, 158, white, 720)
        draw.rectangle([min(x(180), x(700)), 246, max(x(180), x(700)), 378], fill=white)
        for letter, at in (("入", 300), ("口", 580)):
            fitted(face, bold, letter, at if turn > 0 else 1023 - (880 - at), 312, 104, (206, 52, 46))
        out[name] = face
    aside = Image.new("RGB", (512, 158), white)
    draw = ImageDraw.Draw(aside)
    draw.rectangle([4, 4, 507, 153], outline=(150, 152, 150), width=6)
    draw.polygon([(60, 62), (330, 62), (330, 28), (456, 79), (330, 130), (330, 96), (60, 96)], fill=(200, 40, 40))
    out["wayg_arrow"] = aside
    litter = Image.new("RGB", (512, 884), (232, 226, 176))
    draw = ImageDraw.Draw(litter)
    draw.rectangle([0, 0, 511, 190], fill=(196, 44, 40))
    fitted(litter, black, "不法投棄禁止", 256, 96, 88, white, 470)
    fitted(litter, bold, "この山と沢を", 256, 290, 70, ink, 420)
    fitted(litter, bold, "よごさないで", 256, 390, 70, ink, 420)
    fitted(litter, black, "巡回中", 256, 560, 150, (196, 44, 40), 430)
    draw.rectangle([0, 730, 511, 883], fill=(60, 116, 72))
    fitted(litter, bold, "日の出町", 256, 806, 84, white, 340)
    draw.rectangle([0, 0, 511, 883], outline=(140, 60, 44), width=8)
    out["wayg_litter"] = litter
    return out
