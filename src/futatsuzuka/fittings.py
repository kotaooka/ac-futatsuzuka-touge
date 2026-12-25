import numpy as np
from PIL import Image, ImageDraw

from . import facade, hardware
from .forecourt import hung

UP = hardware.UP
QUAD = np.array([[0, 1, 2], [0, 2, 3]])
INK, GREY, SILVER = (34, 36, 40), (188, 190, 190), (208, 210, 210)
BINS = (("もえるごみ", (196, 60, 48)), ("ペットボトル", (44, 110, 176)), ("ビン・カン", (52, 132, 84)), ("プラスチック", (214, 138, 40)))
KERB = 0.996
CHAMFER = 0.02


def sheet(corners, face, u=(0, 1), v=(0, 1)):
    uv = np.array([[u[0], v[1]], [u[1], v[1]], [u[1], v[0]], [u[0], v[0]]], float)
    return hardware.wound(np.array(corners), uv, np.tile(hardware.unit(face), (4, 1)), QUAD.copy())


class Spot:
    def __init__(self, foot, face):
        self.foot, self.face, self.side = foot, face, np.cross(UP, face)
        self.axes = (self.side, UP, face)

    def at(self, x, y, d=0.0):
        return self.foot + self.side * x + UP * y + self.face * d

    def box(self, x, y, d, corner=0.012):
        return hung(self.at(sum(x) / 2, sum(y) / 2, sum(d) / 2), self.axes, (x[1] - x[0], y[1] - y[0], d[1] - d[0]), corner)

    def plain(self, x, y, d):
        return hardware.block(self.at(sum(x) / 2, sum(y) / 2, sum(d) / 2), self.axes, (x[1] - x[0], y[1] - y[0], d[1] - d[0]))

    def front(self, x, y, d, u=(0, 1), v=(0, 1), back=None):
        back = d if back is None else back
        q = [self.at(x[0], y[0], d), self.at(x[1], y[0], d), self.at(x[1], y[1], back), self.at(x[0], y[1], back)]
        return sheet(q, self.face * (y[1] - y[0]) + UP * (d - back), u, v)


def bins(foot, face):
    s = Spot(foot, face)
    made = {"case_white": s.box((-0.86, 0.86), (0.05, 1.06), (-0.23, 0.23)), "sash_dark": [s.plain((-0.83, 0.83), (0.0, 0.05), (-0.2, 0.2))]}
    made["sign_shop_bins"] = [s.front((-0.84, 0.84), (0.08, 1.03), 0.234)]
    made["steel"] = [s.plain((-0.87, 0.87), (1.06, 1.075), (-0.24, 0.24))]
    for k in range(4):
        x = -0.63 + 0.42 * k
        made["sash_dark"] += [s.plain((x - 0.12, x + 0.12), (0.955, 0.967), (0.234, 0.262)), s.plain((x + 0.15, x + 0.165), (0.42, 0.54), (0.234, 0.25))]
    return made


def teller(foot, face):
    s = Spot(foot, face)
    made = {"case_white": [*s.box((-0.3, 0.3), (0.04, 0.8), (-0.32, 0.32)), *s.box((-0.3, 0.3), (0.8, 1.52), (-0.32, 0.04)), *s.box((-0.3, 0.3), (1.54, 1.78), (-0.3, 0.06))]}
    made["sash_dark"] = [s.plain((-0.28, 0.28), (0.0, 0.04), (-0.3, 0.28)), s.plain((-0.29, 0.29), (1.52, 1.54), (-0.28, 0.0))]
    made["sign_shop_atm"] = [
        s.front((-0.285, 0.285), (1.55, 1.77), 0.064, v=(0.0, 0.16)),
        s.front((-0.285, 0.285), (1.0, 1.5), 0.046, v=(0.18, 0.52)),
        s.front((-0.285, 0.285), (0.806, 0.98), 0.31, v=(0.54, 0.74), back=0.046),
        s.front((-0.285, 0.285), (0.08, 0.78), 0.324, v=(0.76, 1.0)),
    ]
    cheek = [[s.at(x, 0.8, 0.31), s.at(x, 0.8, 0.04), s.at(x, 0.98, 0.04)] for x in (-0.288, 0.288)]
    made["case_white"] += [hardware.wound(np.array(q), np.full((3, 2), 0.3), np.tile(s.side * k, (3, 1)), np.array([[0, 1, 2]])) for q, k in zip(cheek, (-1, 1), strict=True)]
    made["case_white"] += [s.plain((x - 0.012, x + 0.012), (0.8, 1.42), (0.04, 0.24)) for x in (-0.312, 0.312)]
    return made


def copier(foot, face):
    s = Spot(foot, face)
    made = {"case_white": [*s.box((-0.32, 0.32), (0.05, 0.74), (-0.32, 0.3)), *s.box((-0.32, 0.32), (0.92, 1.06), (-0.32, 0.27)), *s.box((-0.32, 0.32), (1.065, 1.17), (-0.32, 0.22), 0.03)]}
    made["case_white"] += [s.plain((-0.32, -0.27), (0.74, 0.92), (-0.32, 0.25)), s.plain((-0.32, 0.32), (0.74, 0.92), (-0.32, -0.16))]
    made["case_white"] += s.box((0.37, 0.6), (0.05, 1.22), (-0.26, 0.16))
    made["sash_dark"] = [s.plain((-0.3, 0.3), (0.0, 0.05), (-0.28, 0.27)), s.plain((-0.27, 0.32), (0.742, 0.752), (-0.16, 0.26)), s.plain((0.38, 0.59), (0.0, 0.05), (-0.24, 0.14)), s.plain((-0.31, 0.31), (1.06, 1.066), (-0.3, 0.2))]
    made["sign_shop_copier"] = [s.front((-0.31, 0.31), (0.07, 0.72), 0.304, u=(0, 0.62), v=(0.3, 1.0)), s.front((0.38, 0.59), (0.4, 1.2), 0.164, u=(0.66, 1.0), v=(0.0, 1.0))]
    made["sign_shop_copier"].append(s.front((-0.24, 0.2), (0.95, 1.13), 0.42, u=(0, 0.62), v=(0.0, 0.28), back=0.29))
    lid = hardware.unit(UP * 0.18 - s.face * 0.13)
    made["sash_dark"].append(hardware.block(s.at(-0.02, 1.035, 0.343), (s.side, lid, np.cross(s.side, lid)), (0.47, 0.25, 0.022)))
    paper = s.at(0.02, 0.762, 0.05)
    made["trim_white"] = [hardware.block(paper, s.axes, (0.21, 0.012, 0.297))]
    return made


def ashtray(foot, face, count=32):
    s = Spot(foot, face)
    a = np.linspace(0, 2 * np.pi, count + 1)
    way = np.cos(a)[:, None] * s.side + np.sin(a)[:, None] * face
    level = lambda r, lift=0.0: UP * (0.655 + lift) - UP * 0.36 * r * np.sin(a)[:, None]
    lean = hardware.unit(UP + face * 0.36)
    rings = [(0.127, UP * 0.52), (0.138, UP * 0.535), (0.138, level(0.138)), (0.13, level(0.13, 0.008)), (0.12, level(0.12, 0.006)), (0.118, level(0.118, -0.006))]
    p = np.stack([foot + way * r + y for r, y in rings])
    n = np.stack([hardware.unit(way * k + lean * (1 - k)) for k in (0.8, 1.0, 1.0, 0.4, 0.0, 0.3)])
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, count + 1)[None], np.linspace(0, 0.2, len(rings))[:, None]), -1)
    collar = hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), hardware.lattice(len(rings), count + 1))
    lid = np.r_[[foot + UP * 0.649], foot + way * 0.118 + level(0.118, -0.006)]
    spread = np.r_[[[0.5, 0.5]], np.c_[0.5 - 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)]]
    spread[:, 0] = 0.5 + ((lid - foot) @ s.side) / 0.236
    fan = np.c_[np.zeros(count, int), np.arange(1, count + 1), np.arange(2, count + 2)]
    made = {"steel": [hardware.lathe(foot, UP, [0.125, 0.125], [0.02, 0.53], count), collar]}
    made["steel"].append(hardware.lathe(foot, UP, [0.168, 0.168, 0.16, 0.128, 0.126], [0.0, 0.012, 0.02, 0.03, 0.06], count))
    made["steel"] += [hardware.lathe(foot + s.side * 0.148 * np.cos(b) + face * 0.148 * np.sin(b), UP, [0.008, 0.008, 0.0], [0.015, 0.028, 0.03], 6) for b in np.radians((45, 135, 225, 315))]
    made["sign_shop_ashtop"] = [hardware.wound(lid, spread, np.tile(lean, (len(lid), 1)), fan)]
    made["sign_shop_ash"] = [curved(foot, face, 0.1262, (0.2, 0.46), 1.25)]
    return made


def curved(foot, face, radius, high, wide, steps=9):
    side = np.cross(UP, face)
    a = np.linspace(-wide / 2, wide / 2, steps)
    way = np.sin(a)[:, None] * side + np.cos(a)[:, None] * face
    p = np.stack([foot + way * radius + UP * y for y in high], 1).reshape(-1, 3)
    uv = np.c_[np.repeat(np.linspace(0, 1, steps), 2), np.tile([1.0, 0.0], steps)]
    return hardware.wound(p, uv, np.repeat(way, 2, 0), hardware.lattice(steps, 2))


def guard(foot, side, wide=1.6, high=0.76, bend=0.16, radius=0.038):
    turn = np.linspace(0, np.pi / 2, 9)
    left = [foot - side * (wide / 2 - bend + bend * np.cos(a)) + UP * (high - bend + bend * np.sin(a)) for a in turn]
    right = [foot + side * (wide / 2 - bend + bend * np.cos(a)) + UP * (high - bend + bend * np.sin(a)) for a in turn[::-1]]
    ends = [foot + side * k * wide / 2 for k in (-1, 1)]
    path = np.array([ends[0] - UP * 0.2, ends[0] + UP * 0.3, *left, *right, ends[1] + UP * 0.3, ends[1] - UP * 0.2])
    face = np.cross(side, UP)
    parts = [facade.tube(path, face, radius, 16)]
    parts += [hardware.lathe(end, UP, [0.066, 0.066, 0.06, radius], [-0.02, 0.012, 0.018, 0.022], 20) for end in ends]
    parts += [hardware.lathe(end + side * 0.052 * np.cos(a) + face * 0.052 * np.sin(a), UP, [0.007, 0.007, 0.0], [0.01, 0.026, 0.028], 6) for end in ends for a in np.radians((45, 135, 225, 315))]
    return parts


def weight(foot):
    return [hardware.lathe(foot, UP, [0.2, 0.215, 0.21, 0.17, 0.06, 0.035, 0.035, 0.0], [0.0, 0.03, 0.085, 0.125, 0.145, 0.15, 0.2, 0.205], 24)]


def kerb(a, b, out, top, corners=(False, False), wide=0.15, deep=0.3):
    way = hardware.unit(b - a)
    long = float(np.linalg.norm(b - a))
    count = max(round(long), 1)
    profile = np.array([[-wide, top], [-CHAMFER, top], [-CHAMFER * 0.3, top - CHAMFER * 0.3], [0.0, top - CHAMFER], [0.0, top - deep]])
    look = np.array([[0.0, 1.0], [0.25, 0.97], [0.707, 0.707], [0.97, 0.25], [1.0, 0.0]])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    made = []
    for k in range(count):
        ends = [a + way * long * (k + t) / count for t in (1 - KERB, KERB)]
        cut = [-profile[:, :1] * way * turned for turned in (corners[0] and k == 0, -1 * (corners[1] and k == count - 1))]
        p = np.concatenate([e + profile[:, :1] * out + profile[:, 1:] * UP + c for e, c in zip(ends, cut, strict=True)])
        uv = np.concatenate([np.c_[np.full(len(profile), 0.06 + 0.88 * t + k * 1.0), run / 0.5] for t in (0, 1)])
        made.append(hardware.wound(p, uv, np.tile(look[:, :1] * out + look[:, 1:] * UP, (2, 1)), hardware.lattice(2, len(profile))))
    return made


def border(f, long, step, top=0.06, wide=0.15, over=0.4):
    left, right = -over, long + over
    corner = [f.at(left, 0, 0), f.at(left, 0, step), f.at(right, 0, step), f.at(right, 0, 0)]
    made = kerb(corner[0], corner[1], -f.way, top, (False, True), wide)
    made += kerb(corner[1], corner[2], f.out, top, (True, True), wide)
    made += kerb(corner[2], corner[3], f.way, top, (True, False), wide)
    return [*made, f.box((left + 0.004, right - 0.004), (-0.3, top - 0.004), (0.0, step - 0.004))]


def pictures(write, bold, black):
    out = {}
    image = Image.new("RGB", (1024, 512), (222, 222, 218))
    pen = ImageDraw.Draw(image)
    for k, (word, ink) in enumerate(BINS):
        x = 256 * k
        pen.rectangle([x, 0, x + 3, 511], fill=(128, 130, 130))
        pen.rectangle([x + 14, 14, x + 242, 210], fill=ink)
        pen.rounded_rectangle([x + 46, 96, x + 210, 188], 40, fill=(206, 208, 208))
        pen.rounded_rectangle([x + 56, 104, x + 200, 180], 34, fill=(18, 18, 20))
        write(image, bold, word, x + 128, 54, 40, (250, 250, 248), upright=False, width=206)
        pen.rectangle([x + 14, 228, x + 242, 496], outline=(166, 168, 168), width=3)
        write(image, bold, word, x + 128, 290, 30, ink, upright=False, width=170)
        pen.ellipse([x + 98, 330, x + 158, 390], outline=ink, width=7)
        pen.line([x + 112, 360, x + 144, 360], fill=ink, width=6)
    out["shop_bins"] = image
    image = Image.new("RGB", (512, 1024), (204, 208, 210))
    pen = ImageDraw.Draw(image)
    pen.rectangle([0, 0, 512, 164], fill=(24, 84, 150))
    write(image, black, "ATM", 256, 84, 124, (250, 250, 250), upright=False, width=330)
    pen.rectangle([24, 196, 488, 520], fill=(44, 48, 54))
    pen.rectangle([48, 214, 464, 460], fill=(36, 104, 168))
    write(image, bold, "いらっしゃいませ", 256, 252, 40, (250, 250, 250), upright=False, width=380)
    for k, word in enumerate(("お引出し", "お預入れ", "残高照会", "お振込み")):
        x, y = 66 + 196 * (k % 2), 292 + 82 * (k // 2)
        pen.rounded_rectangle([x, y, x + 184, y + 68], 10, fill=(236, 240, 244))
        write(image, bold, word, x + 92, y + 34, 34, (24, 60, 110), upright=False, width=160)
    pen.rectangle([0, 553, 512, 758], fill=(150, 154, 158))
    for k in range(12):
        x, y = 60 + 62 * (k % 3), 578 + 42 * (k // 3)
        pen.rounded_rectangle([x, y, x + 50, y + 32], 5, fill=(232, 234, 234), outline=(96, 98, 102))
        write(image, bold, "123456789*0#"[k], x + 25, y + 16, 24, INK, upright=False)
    pen.rounded_rectangle([282, 580, 470, 650], 8, fill=(26, 28, 32))
    pen.rounded_rectangle([282, 684, 380, 716], 6, fill=(28, 120, 78))
    pen.rounded_rectangle([392, 684, 470, 716], 6, fill=(26, 28, 32))
    pen.rectangle([20, 796, 492, 1004], outline=(150, 154, 156), width=4)
    pen.rectangle([420, 880, 450, 912], fill=(96, 98, 100))
    out["shop_atm"] = image
    image = Image.new("RGB", (512, 512), SILVER)
    pen = ImageDraw.Draw(image)
    pen.rectangle([0, 0, 318, 144], fill=(38, 40, 46))
    pen.rectangle([14, 12, 304, 132], fill=(230, 238, 244))
    for k, (word, ink) in enumerate((("コピー", (40, 120, 190)), ("プリント", (46, 146, 92)), ("写真", (214, 120, 44)), ("スキャン", (150, 80, 150)))):
        x, y = 24 + 140 * (k % 2), 20 + 54 * (k // 2)
        pen.rounded_rectangle([x, y, x + 130, y + 48], 8, fill=ink)
        write(image, bold, word, x + 65, y + 24, 28, (250, 250, 250), upright=False, width=116)
    for k in range(4):
        y = 166 + 86 * k
        pen.rectangle([8, y, 310, y + 76], fill=(196, 199, 201), outline=(140, 143, 146), width=3)
        pen.rounded_rectangle([110, y + 14, 208, y + 32], 7, fill=(74, 78, 84))
        pen.rectangle([276, y + 46, 300, y + 64], fill=(240, 240, 236))
    pen.rectangle([338, 0, 512, 512], fill=(214, 216, 216))
    pen.rectangle([350, 16, 500, 96], fill=(30, 98, 60))
    write(image, bold, "料金投入口", 425, 56, 30, (250, 250, 250), upright=False, width=132)
    pen.rounded_rectangle([366, 120, 484, 178], 6, fill=(28, 30, 34))
    pen.rounded_rectangle([416, 206, 434, 262], 6, fill=(28, 30, 34))
    pen.rectangle([366, 300, 484, 344], fill=(24, 42, 34))
    write(image, bold, "0000", 425, 322, 34, (236, 90, 60), upright=False)
    pen.rounded_rectangle([376, 392, 474, 468], 10, fill=(40, 42, 46))
    out["shop_copier"] = image
    image = Image.new("RGB", (256, 256), (236, 238, 234))
    pen = ImageDraw.Draw(image)
    write(image, bold, "灰皿", 128, 40, 50, (28, 104, 70), upright=False)
    for k, words in enumerate(("たばこの火は", "かならず消してから", "お入れください。", "歩きながらの喫煙は", "ごえんりょください。")):
        write(image, bold, words, 128, 92 + 27 * k, 20, (44, 92, 70), upright=False, width=190)
    pen.rectangle([24, 226, 232, 229], fill=(28, 104, 70))
    out["shop_ash"] = image
    tone = 176 + 22 * np.sin(np.arange(256) / 9.0) * np.sin(np.arange(256) / 3.1)
    image = Image.fromarray(np.repeat(np.repeat(tone[:, None], 256, 1)[..., None], 3, 2).astype(np.uint8))
    pen = ImageDraw.Draw(image)
    for y, xs in ((46, (104, 152)), (76, (74, 128, 182))):
        for x in xs:
            pen.ellipse([x - 17, y - 9, x + 17, y + 9], fill=(16, 16, 18), outline=(226, 228, 228), width=2)
    pen.rounded_rectangle([34, 104, 222, 132], 6, fill=(120, 122, 124))
    for x in range(40, 220, 9):
        pen.line([x, 106, x + 10, 130], fill=(70, 72, 74), width=2)
    for y, w in ((156, 68), (194, 54)):
        for k in (-1, 1):
            pen.rounded_rectangle([128 + k * (w / 2 + 12) - w / 2, y - 9, 128 + k * (w / 2 + 12) + w / 2, y + 9], 9, fill=(16, 16, 18), outline=(226, 228, 228), width=2)
    out["shop_ashtop"] = image
    return out
