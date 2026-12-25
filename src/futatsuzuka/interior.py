import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import fittings, hardware

UP = hardware.UP
FLOOR = 0.03
ROWS = (2.35, 4.2, 6.05)
SHELF = (5.4, 12.4)
HIGH = 1.5
CASE = (4.3, 13.4)
FROZEN = (13.5, 15.9)
RACK = (3.75, 11.35)
COUNTER = (3.3, 8.1)
DESK = 1.75
PACKS = ((196, 58, 46), (232, 172, 58), (54, 122, 80), (62, 98, 162), (236, 232, 222), (138, 86, 54), (218, 132, 152), (76, 78, 86), (240, 206, 96), (120, 168, 200))


def put(made, name, *parts):
    made.setdefault(name, []).extend(parts)


def run(spot, wide, high, deep, name, made, tile):
    put(made, name, spot.front((-wide / 2, wide / 2), high, deep, u=(0, wide / tile)))


def gondola(f, x, deep, made, high=HIGH):
    middle, long = sum(x) / 2, x[1] - x[0]
    for face in (f.out, -f.out):
        s = fittings.Spot(f.at(middle, FLOOR, -deep), face)
        run(s, long, (0.14, high), 0.22, "shop_shelf", made, 2.4)
        put(made, "trim_white", *(s.plain((-long / 2, long / 2), (y - 0.03, y), (0.0, 0.42 - 0.03 * k)) for k, y in enumerate(np.linspace(0.14, high, 6)[:-1])))
        put(made, "sash_dark", s.plain((-long / 2, long / 2), (0.0, 0.1), (0.0, 0.38)))
    put(made, "trim_white", f.box(x, (FLOOR, high + FLOOR), (-deep - 0.02, -deep + 0.02)))
    for end, way in ((x[0], -f.way), (x[1], f.way)):
        s = fittings.Spot(f.at(end, FLOOR, -deep), way)
        put(made, "trim_white", s.plain((-0.44, 0.44), (0.0, high), (0.0, 0.03)))
        run(s, 0.8, (0.14, high - 0.06), 0.1, "shop_shelf", made, 2.4)
        put(made, "trim_white", *(s.plain((-0.42, 0.42), (y - 0.03, y), (0.03, 0.32)) for y in np.linspace(0.14, high - 0.06, 6)[:-1]))


def chilled(f, x, back, made):
    middle, long = sum(x) / 2, x[1] - x[0]
    s = fittings.Spot(f.at(middle, FLOOR, -back), f.out)
    put(made, "trim_white", s.plain((-long / 2, long / 2), (0.06, 0.42), (0.0, 0.86)), s.plain((-long / 2, long / 2), (1.98, 2.2), (0.0, 0.74)))
    put(made, "trim_white", *(s.plain((k * long / 2 - 0.03, k * long / 2 + 0.03), (0.0, 2.2), (0.0, 0.84)) for k in (-1, 1)))
    put(made, "sash_dark", s.plain((-long / 2, long / 2), (0.0, 0.06), (0.0, 0.8)), s.plain((-long / 2, long / 2), (0.14, 0.2), (0.86, 0.865)))
    run(s, long, (0.42, 1.98), 0.3, "shop_room", made, 3.12)
    put(made, "trim_white", *(s.plain((-long / 2, long / 2), (y - 0.025, y), (0.0, d)) for y, d in ((0.81, 0.68), (1.2, 0.62), (1.59, 0.56))))
    put(made, "shop_light", s.plain((-long / 2, long / 2), (1.955, 1.98), (0.6, 0.72)))


def doors(spot, wide, name, made, high=2.05):
    count = round(wide / 0.75)
    run(spot, wide, (0.2, high), 0.42, name, made, 1.5)
    put(made, "trim_white", spot.plain((-wide / 2, wide / 2), (0.0, 0.18), (0.0, 0.5)), spot.plain((-wide / 2, wide / 2), (high + 0.02, high + 0.26), (0.0, 0.5)))
    edges = np.linspace(-wide / 2, wide / 2, count + 1)
    put(made, "sash_dark", *(spot.plain((x - 0.03, x + 0.03), (0.18, high + 0.02), (0.0, 0.5)) for x in edges))
    put(made, "sash_dark", *(spot.plain((-wide / 2, wide / 2), (y, y + 0.03), (0.4, 0.5)) for y in (0.18, high - 0.01)))
    put(made, "steel", *(spot.plain((x - 0.075, x - 0.055), (0.85, 1.45), (0.5, 0.53)) for x in edges[1:]))


def magazines(f, made):
    middle, long = sum(RACK) / 2, RACK[1] - RACK[0]
    s = fittings.Spot(f.at(middle, FLOOR, -0.14), -f.out)
    put(made, "trim_white", s.plain((-long / 2, long / 2), (0.0, 1.28), (0.0, 0.02)), s.plain((-long / 2, long / 2), (0.0, 0.2), (0.0, 0.5)))
    for k, (low, deep) in enumerate(((0.2, 0.46), (0.56, 0.34), (0.92, 0.22))):
        put(made, "shop_mags", s.front((-long / 2, long / 2), (low, low + 0.34), deep, u=(0.13 * k, 0.13 * k + long / 2.4), v=(k / 3, (k + 1) / 3), back=deep - 0.09))
        put(made, "trim_white", s.plain((-long / 2, long / 2), (low - 0.02, low), (0.0, deep + 0.03)), s.plain((-long / 2, long / 2), (low, low + 0.05), (deep + 0.02, deep + 0.03)))


def till(s, x, made):
    put(made, "trim_white", *s.box((x - 0.17, x + 0.17), (0.9, 1.0), (-0.2, 0.2)))
    put(made, "sash_dark", s.plain((x - 0.02, x + 0.02), (1.0, 1.12), (-0.02, 0.02)))
    put(made, "shop_till", s.front((x - 0.16, x + 0.16), (1.09, 1.34), 0.07, back=-0.01))
    put(made, "trim_white", hardware.block(s.at(x, 1.215, 0.012), (s.side, hardware.unit(UP * 0.25 - s.face * 0.08), hardware.unit(s.face * 0.25 + UP * 0.08)), (0.35, 0.28, 0.025)))


def counter(f, made):
    middle, long = -sum(COUNTER) / 2, COUNTER[1] - COUNTER[0]
    wall = f.long - 0.1
    s = fittings.Spot(f.at(wall - 1.65, FLOOR, middle), -f.way)
    put(made, "shop_wood", s.front((-long / 2, long / 2), (0.06, 0.86), 0.36, u=(0, long / 1.6)), *(end.front((-0.36, 0.36), (0.06, 0.86), 0.0, u=(0, 0.45)) for end in (fittings.Spot(f.at(wall - 1.65, FLOOR, middle + k * long / 2), f.out * k) for k in (-1, 1))))
    put(made, "trim_white", s.plain((-long / 2 - 0.03, long / 2 + 0.03), (0.86, 0.9), (-0.4, 0.42)), s.plain((-long / 2 + 0.01, long / 2 - 0.01), (0.0, 0.86), (-0.36, 0.35)))
    put(made, "sash_dark", s.plain((-long / 2, long / 2), (0.0, 0.06), (-0.3, 0.355)))
    toward = np.sign(s.side @ f.out)
    for x in (0.55, -0.75):
        till(s, x * toward, made)
    hot = -1.85 * toward
    put(made, "shop_hot", s.front((hot - 0.42, hot + 0.42), (0.96, 1.5), 0.3))
    put(made, "sash_dark", s.plain((hot - 0.45, hot + 0.45), (0.9, 0.96), (-0.25, 0.32)), s.plain((hot - 0.45, hot + 0.45), (1.5, 1.56), (-0.25, 0.32)), s.plain((hot - 0.42, hot + 0.42), (0.96, 1.5), (-0.24, 0.29)))
    for x in (2.0, 1.55):
        at = x * toward
        put(made, "sash_dark", *s.box((at - 0.16, at + 0.16), (0.9, 1.66), (-0.24, 0.22)))
        put(made, "shop_cafe", s.front((at - 0.15, at + 0.15), (0.92, 1.64), 0.224))
    back = fittings.Spot(f.at(wall, FLOOR, middle), -f.way)
    put(made, "trim_white", back.plain((-long / 2, long / 2), (0.0, 0.95), (0.0, 0.4)))
    run(back, 3.2, (1.02, 2.1), 0.16, "shop_tobacco", made, 1.6)
    put(made, "sash_dark", back.plain((-1.63, 1.63), (2.1, 2.14), (0.0, 0.2)), *(back.plain((x - 0.02, x + 0.02), (0.95, 2.1), (0.0, 0.18)) for x in np.linspace(-1.61, 1.61, 5)))
    put(made, "shop_menu", back.front((-2.2, 2.2), (2.18, 2.62), 0.03, u=(0, 2)))


def baskets(f, x, deep, made, count=14):
    for k in range(count):
        low = FLOOR + 0.1 + 0.055 * k
        put(made, "orange", f.box((x - 0.24, x + 0.24), (low + 0.03, low + 0.05), (-deep - 0.17, -deep + 0.17)), f.box((x - 0.215, x + 0.215), (low, low + 0.03), (-deep - 0.15, -deep + 0.15)))
    put(made, "steel", f.box((x - 0.22, x + 0.22), (FLOOR, FLOOR + 0.1), (-deep - 0.15, -deep + 0.15)))


def blinds(f, edges, low, high, corner, made):
    top = high - 0.08
    for a, b in zip(edges[:-1] + 0.05, edges[1:] - 0.05):
        put(made, "shop_blind", *(f.pane((a, b), (low, top), -0.075 - 0.002 * (k < 0), face=k) for k in (1, -1)))
        put(made, "trim_white", f.box((a, b), (low - 0.02, low + 0.01), (-0.088, -0.066)), f.box((a, b), (top - 0.07, top), (-0.13, -0.066)))
    x = f.long - 0.075
    for a, b in ((-corner + 0.05, -corner / 2 - 0.05), (-corner / 2 + 0.05, -0.08)):
        put(made, "shop_blind", *(f.side(x - 0.002 * (k < 0), (low, top), (a, b), k, 1.0) for k in (1, -1)))
        put(made, "trim_white", f.box((x - 0.012, x + 0.01), (low - 0.02, low + 0.01), (a, b)), f.box((x - 0.06, x + 0.01), (top - 0.07, top), (a, b)))


def sills(f, runs, high, corner, made):
    put(made, "trim_white", *(f.pane(x, (0.0, high), -0.05, tile=(3.0, 3.0), face=-1) for x in runs))
    put(made, "trim_white", f.side(f.long - 0.055, (0.0, high), (-corner, 0.0), -1, (3.0, 3.0)))


def furnished(f, start, back):
    made = {}
    for deep in ROWS:
        gondola(f, SHELF, deep, made)
    chilled(f, CASE, back, made)
    doors(fittings.Spot(f.at(sum(FROZEN) / 2, FLOOR, -back), f.out), FROZEN[1] - FROZEN[0], "shop_frozen", made)
    long = back - 2.9
    doors(fittings.Spot(f.at(start, FLOOR, -2.0 - long / 2), f.way), long, "shop_drink", made)
    leaf = fittings.Spot(f.at(start + 0.01, FLOOR, -1.25), f.way)
    put(made, "steel", leaf.plain((-0.42, 0.42), (0.0, 2.05), (0.0, 0.05)), leaf.plain((-0.36, -0.33), (0.9, 1.1), (0.05, 0.09)))
    put(made, "sash_dark", leaf.plain((-0.48, 0.48), (2.05, 2.1), (0.0, 0.06)), *(leaf.plain((x - 0.03, x + 0.03), (0.0, 2.1), (0.0, 0.06)) for x in (-0.45, 0.45)))
    magazines(f, made)
    counter(f, made)
    baskets(f, SHELF[1] + 0.75, ROWS[0], made)
    for make, x, deep, face in ((fittings.bins, 15.6, 0.45, -f.out), (fittings.copier, 17.7, 0.55, -f.out), (fittings.teller, f.long - 0.5, DESK, -f.way)):
        for name, parts in make(f.at(x, FLOOR, -deep), face).items():
            put(made, "trim_white" if name == "case_white" else name, *parts)
    return made


def shaded(draw, box, ink, rng, label=True):
    x0, y0, x1, y1 = box
    wide = max(x1 - x0, 2)
    for x in range(int(x0), int(x1)):
        t = (x - x0) / wide
        draw.line([x, y0, x, y1], fill=tuple(int(np.clip(v * (0.68 + 0.5 * np.sin(np.pi * (0.12 + 0.76 * t))), 0, 255)) for v in ink))
    if label:
        tall = y1 - y0
        band = tuple(int(v) for v in PACKS[rng.integers(len(PACKS))])
        draw.rectangle([x0 + 2, y0 + tall * 0.18, x1 - 3, y0 + tall * 0.36], fill=band)
        draw.rectangle([x0 + wide * 0.2, y0 + tall * 0.5, x1 - wide * 0.2, y0 + tall * 0.78], fill=tuple(int(v * 0.5 + 110) for v in band))


def goods(rng, size, rows, kind):
    wide, tall = size
    image = Image.new("RGB", size, (74, 74, 72))
    draw = ImageDraw.Draw(image)
    row = tall / rows
    for k in range(rows):
        base, x = (k + 1) * row, 0
        for y in range(int(base - row), int(base)):
            t = (y - base + row) / row
            draw.line([0, y, wide, y], fill=(int(46 + 90 * t),) * 3)
        while x < wide - 6:
            ink, count = PACKS[rng.integers(len(PACKS))], int(rng.integers(2, 6))
            if kind == "chill":
                size_ = int(rng.integers(56, 68)) if rng.random() < 0.45 else int(rng.integers(104, 150))
                high = size_ * 1.02 if size_ < 80 else row * rng.uniform(0.26, 0.42)
            elif kind == "drink":
                size_, high = int(rng.integers(38, 50)), row * rng.uniform(0.66, 0.86)
            else:
                size_, high = int(rng.integers(26, 64)), row * rng.uniform(0.5, 0.82)
            for _ in range(count):
                if x + size_ > wide:
                    x = wide
                    break
                box = (x + 1, base - 12 - high, x + size_ - 2, base - 12)
                if kind == "drink":
                    shaded(draw, (box[0], box[1] + high * 0.22, box[2], box[3]), ink, rng)
                    neck = size_ * 0.3
                    draw.polygon([(box[0], box[1] + high * 0.23), (x + neck, box[1] + 6), (x + size_ - neck, box[1] + 6), (box[2], box[1] + high * 0.23)], fill=tuple(int(v * 0.8) for v in ink))
                    draw.rectangle([x + neck, box[1], x + size_ - neck, box[1] + 7], fill=(236, 236, 232))
                elif kind == "chill" and size_ < 80:
                    draw.polygon([(box[0], box[3]), (box[2], box[3]), ((box[0] + box[2]) / 2, box[1])], fill=(238, 238, 232))
                    draw.polygon([(box[0] + 7, box[3]), (box[2] - 7, box[3]), ((box[0] + box[2]) / 2, box[1] + high * 0.45)], fill=(34, 44, 38))
                    draw.rectangle([box[0] + size_ * 0.36, box[1] + high * 0.42, box[2] - size_ * 0.36, box[3]], fill=ink)
                elif kind == "chill":
                    draw.rounded_rectangle(box, 5, fill=(30, 28, 28))
                    draw.rounded_rectangle([box[0] + 4, box[1] + 4, box[2] - 4, box[3] - 8], 4, fill=(226, 210, 176))
                    draw.ellipse([box[0] + 10, box[1] + 8, box[0] + size_ * 0.55, box[3] - 14], fill=(164, 96, 48))
                    draw.rectangle([box[2] - size_ * 0.34, box[1] + 7, box[2] - 7, box[1] + high * 0.5], fill=ink)
                else:
                    shaded(draw, box, ink, rng)
                x += size_
        draw.rectangle([0, base - 12, wide, base], fill=(238, 238, 234))
        for x in range(6, wide, 46):
            draw.rectangle([x, base - 10, x + 26, base - 2], fill=(250, 250, 246), outline=(196, 60, 48) if rng.random() < 0.2 else (150, 152, 150))
    return image


def covers(rng, size=(1024, 512), rows=3):
    image = Image.new("RGB", size, (150, 150, 146))
    draw = ImageDraw.Draw(image)
    tall = size[1] / rows
    for k in range(rows):
        x = 0
        while x < size[0] - 20:
            wide = int(rng.integers(76, 100))
            ink, other = (PACKS[i] for i in rng.integers(len(PACKS), size=2))
            y = k * tall + 6
            draw.rectangle([x + 2, y, x + wide - 3, (k + 1) * tall], fill=ink)
            draw.rectangle([x + 8, y + 8, x + wide - 10, y + 34], fill=tuple(int(v * 0.4 + 140) for v in other))
            draw.ellipse([x + wide * 0.25, y + 46, x + wide * 0.75, y + 46 + wide * 0.5], fill=(214, 176, 146))
            draw.polygon([(x + wide * 0.12, (k + 1) * tall), (x + wide * 0.34, y + 88), (x + wide * 0.66, y + 88), (x + wide * 0.88, (k + 1) * tall)], fill=other)
            for j in range(3):
                draw.rectangle([x + 8, y + 52 + 24 * j, x + 26 + 8 * (j % 2), y + 60 + 24 * j], fill=(248, 246, 236))
            x += wide
    return image


def packets(rng, size=(1024, 512), rows=9):
    image = Image.new("RGB", size, (60, 60, 62))
    draw = ImageDraw.Draw(image)
    tall = size[1] / rows
    inks = ((236, 236, 232), (198, 44, 42), (30, 74, 146), (222, 224, 226), (24, 96, 70), (188, 160, 92), (40, 42, 48), (120, 174, 214))
    for k in range(rows):
        x, base = 0, (k + 1) * tall
        while x < size[0]:
            ink, other = (inks[i] for i in rng.integers(len(inks), size=2))
            for _ in range(int(rng.integers(1, 4))):
                draw.rectangle([x + 2, base - tall + 7, x + 27, base - 9], fill=ink)
                draw.rectangle([x + 2, base - tall + 22, x + 27, base - tall + 32], fill=other)
                x += 30
        draw.rectangle([0, base - 8, size[0], base], fill=(214, 216, 216))
    return image


def glazed(image, doors=2):
    wide, tall = image.size
    y, x = np.mgrid[0:tall, 0:wide]
    a = np.asarray(image, float)
    gleam = np.exp(-((((x % (wide / doors)) - 0.3 * wide / doors + 0.18 * y) / 26.0) ** 2)) * 34
    return Image.fromarray(np.clip(a * 1.04 + gleam[..., None], 0, 255).astype(np.uint8))


def pictures(picture, blend_noise):
    rng = np.random.default_rng(31)
    out = {"shop_shelf": goods(rng, (1024, 1024), 5, "packs"), "shop_room": goods(rng, (2048, 1024), 4, "chill")}
    out["shop_drink"] = glazed(goods(rng, (1024, 1024), 6, "drink"))
    out["shop_frozen"] = glazed(goods(rng, (1024, 1024), 6, "packs"))
    out["shop_mags"], out["shop_tobacco"] = covers(rng), packets(rng)
    grain = np.tile(blend_noise[:512, :64].repeat(8, 1)[:, :512], (1, 1, 1))
    wood = np.array([78, 56, 44]) * (0.72 + 0.28 * grain)
    wood[:, np.arange(512) % 256 < 3] *= 0.55
    out["shop_wood"] = picture(wood)
    weave = np.full((256, 256, 3), (196, 196, 186), float) * (0.94 + 0.06 * blend_noise[:256, :256])
    weave[np.arange(256) % 4 == 0] *= 0.97
    out["shop_blind"] = picture(weave)
    till = Image.new("RGB", (256, 256), (28, 30, 34))
    draw = ImageDraw.Draw(till)
    draw.rectangle([12, 12, 244, 244], fill=(236, 240, 242))
    draw.rectangle([12, 12, 244, 56], fill=(24, 110, 74))
    for k in range(6):
        x, y = 24 + 74 * (k % 3), 74 + 84 * (k // 3)
        draw.rounded_rectangle([x, y, x + 62, y + 68], 8, fill=((226, 118, 44), (70, 130, 190), (22, 112, 74))[k % 3])
    out["shop_till"] = till
    hot = Image.new("RGB", (512, 256), (70, 44, 28))
    draw = ImageDraw.Draw(hot)
    for k in range(3):
        base = 80 * (k + 1)
        draw.rectangle([0, base - 78, 512, base - 60], fill=(250, 214, 150))
        for x in range(10, 500, 44):
            ink = (int(rng.integers(168, 214)), int(rng.integers(96, 132)), int(rng.integers(36, 62)))
            draw.ellipse([x, base - 40, x + 40, base - 8], fill=ink)
            draw.ellipse([x + 8, base - 36, x + 28, base - 24], fill=tuple(min(v + 34, 255) for v in ink))
        draw.rectangle([0, base - 8, 512, base], fill=(206, 208, 208))
    out["shop_hot"] = hot
    cafe = Image.new("RGB", (256, 512), (30, 30, 32))
    draw = ImageDraw.Draw(cafe)
    draw.rectangle([16, 20, 240, 150], fill=(196, 198, 198))
    draw.rounded_rectangle([44, 40, 212, 130], 10, fill=(66, 38, 26))
    for x, ink in ((78, (232, 170, 90)), (128, (240, 236, 226)), (178, (120, 170, 210))):
        draw.ellipse([x - 18, 62, x + 18, 98], fill=ink)
    draw.rectangle([36, 200, 220, 440], fill=(12, 12, 13))
    draw.rectangle([108, 200, 148, 246], fill=(170, 172, 172))
    draw.polygon([(88, 320), (168, 320), (156, 430), (100, 430)], fill=(238, 238, 232))
    draw.rectangle([94, 350, 162, 386], fill=(150, 96, 60))
    draw.rectangle([28, 440, 228, 456], fill=(150, 152, 152))
    out["shop_cafe"] = cafe
    menu = Image.new("RGB", (1024, 256), (92, 58, 40))
    draw = ImageDraw.Draw(menu)
    for k in range(4):
        x = 256 * k
        draw.rectangle([x + 8, 10, x + 248, 246], fill=((226, 118, 44), (240, 232, 214), (150, 40, 36), (244, 214, 130))[k])
        draw.ellipse([x + 40, 60, x + 190, 210], fill=(246, 244, 238))
        for _ in range(7):
            a, b = rng.uniform(70, 150), rng.uniform(90, 170)
            draw.ellipse([x + a, b, x + a + 34, b + 26], fill=(int(rng.integers(150, 214)), int(rng.integers(80, 130)), int(rng.integers(30, 70))))
        draw.rectangle([x + 170, 26, x + 236, 52], fill=(40, 34, 30))
    out["shop_menu"] = menu
    return {name: image.filter(ImageFilter.GaussianBlur(0.4)) for name, image in out.items()}
