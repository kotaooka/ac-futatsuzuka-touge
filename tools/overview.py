import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    zoom,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import land, track
from futatsuzuka.grid import ORIGIN

CACHE = ROOT / "cache"
WEST, EAST, SOUTH, NORTH = -1800, 800, -1960, 760
WIDE, STRIP = 1600, 330
BIG = 2
INK, NIGHT, LIGHT, DIM = (13, 20, 23), (9, 14, 17), (238, 243, 240), (160, 178, 177)
PASS, BACK, MAIN = (255, 92, 46), (255, 196, 61), (214, 232, 236)
SOURCE = "Terrain: Tokyo Digital Twin Project point cloud data (Tokyo Metropolitan Government, CC BY 4.0) and GSI Tiles. Road position: © OpenStreetMap contributors (ODbL)"
JUNCTIONS = (
    ("二ツ塚峠", "T-junction / Downhill start", (3, 530), (1, 0)),
    ("Y-junction", "Uphill start", (24, -556), (1, 0)),
    ("かやくぼ", "Kayakubo", (-1400, -1372), (1, -1.1)),
    ("坂本", "Sakamoto", (-1171, -704), (1, 0)),
    ("玉の内", "Tamanouchi", (-767, -420), (1, -1.1)),
    ("西平井", "Nishihirai", (147, -1684), (0, -1)),
    ("文化の森入口", "Bunkanomori", (281, -1658), (1, -0.8)),
)
SHOPS = (("Convenience store", (-1452, -1408), (-1, -1)), ("Fuel", (236, -1640), (0, 1)), ("Fuel", (-20, -1680), (0, 1)), ("Pharmacy", (-318, -1606), (0, -1)))


def face(size, name="ZenKakuGothicNew-Bold.ttf"):
    return ImageFont.truetype(str(CACHE / "fonts" / name), size * BIG)


def ground(step):
    x = np.arange(WEST, EAST, step)
    y = np.arange(NORTH, SOUTH, -step)
    grid = np.stack(np.meshgrid(x, y), -1) + ORIGIN
    level = land.wide(CACHE, area=(WEST - 60, SOUTH - 60, EAST + 60, NORTH + 60))
    z = np.asarray(level.sample(grid[..., 0].ravel(), grid[..., 1].ravel()), float).reshape(grid.shape[:2])
    rough = np.asarray(land.around(CACHE, reach=max(EAST, NORTH, -WEST, -SOUTH))(grid[..., 0].ravel(), grid[..., 1].ravel()), float).reshape(z.shape)
    away, (row, column) = distance_transform_edt(~np.isfinite(z), return_indices=True)
    gap = gaussian_filter((z - rough)[row, column], 12)
    whole = np.where(np.isfinite(z), z, gaussian_filter(rough, 5) + gap * np.exp(-away * step / 200))
    sharp = np.clip(distance_transform_edt(np.isfinite(z)) * step / 110, 0, 1)
    return whole * sharp + gaussian_filter(whole, 7) * (1 - sharp)


def even(road, gap=3.0, soft=3.0):
    road = np.asarray(road, float)[:, :2]
    walked = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(road, axis=0).T))])
    at = np.linspace(0, walked[-1], int(walked[-1] / gap) + 1)
    return gaussian_filter1d(np.stack([np.interp(at, walked, road[:, k]) for k in (0, 1)], 1), soft, axis=0, mode="nearest")


def length(road):
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(road, axis=0).T))])


def contours(z, step, every, wide):
    dy, dx = np.gradient(z, step)
    off = np.abs((z / every + 0.5) % 1 - 0.5) * every
    return np.clip(wide - off / np.maximum(np.hypot(dx, dy), 0.05) / step + 0.5, 0, 1)


def terrain(z, step, roads):
    dy, dx = np.gradient(gaussian_filter(z, 1.2), step)
    light = (1 + 0.9 * dx + 0.9 * dy) / np.sqrt(1 + dx**2 + dy**2) / np.sqrt(2.62)
    tall = np.clip((z - 165) / 190, 0, 1)[..., None]
    base = np.array([20, 35, 38]) * (1 - tall) + np.array([42, 74, 68]) * tall
    picture = base * (0.3 + 1.25 * np.clip(light, 0, 1.1))[..., None]
    picture = np.stack([zoom(picture[..., k], BIG, order=1) for k in range(3)], -1)
    fine = zoom(gaussian_filter(z, 2.5), BIG, order=1)
    lines = np.maximum(0.20 * contours(fine, step / BIG, 10, 0.7), 0.42 * contours(fine, step / BIG, 50, 1.1))[..., None]
    picture = picture * (1 - lines) + np.array([150, 205, 190]) * lines
    mask = Image.new("L", picture.shape[1::-1], 255)
    pen = ImageDraw.Draw(mask)
    for road in roads:
        pen.line([((x - WEST) / step * BIG, (NORTH - y) / step * BIG) for x, y in road], fill=0, width=3)
    away = distance_transform_edt(np.asarray(mask) > 0) * step / BIG
    keep = (0.42 + 0.58 * np.exp(-((away / 420) ** 2)))[..., None]
    return picture * keep + np.array(INK) * (1 - keep)


def heads(road, gap=430.0):
    walked = length(road)
    for s in np.arange(gap / 2, walked[-1], gap):
        a, b = (np.array([np.interp(q, walked, road[:, k]) for k in (0, 1)]) for q in (s - 8, s + 8))
        yield (a + b) / 2, (b - a) / np.hypot(*(b - a))


def words(draw, spot, text, font, fill, anchor="la", edge=3):
    draw.text(spot, text, font=font, fill=fill, anchor=anchor, stroke_width=edge * BIG, stroke_fill=INK)


def tagged(draw, x, y, top, under, side, big, small):
    right, down = side
    left = {1: x + 17 * BIG, 0: x, -1: x - 17 * BIG}[right]
    anchor = {1: "l", 0: "m", -1: "r"}[right]
    high = y - 21 * BIG - down * 27 * BIG
    if right == 0:
        high = y + 13 * BIG
    words(draw, (left, high), top, big, LIGHT, anchor + "a")
    words(draw, (left, high + 27 * BIG), under, small, DIM, anchor + "a", 2)


def profile(draw, parts, heights, box):
    left, top, right, bottom = box
    whole = sum(length(p)[-1] for p, _ in parts)
    low, high = 160, 320
    put = lambda s, h: (left + s / whole * (right - left), bottom - (h - low) / (high - low) * (bottom - top))
    small = face(15)
    for h in (180, 220, 260, 300):
        y = put(0, h)[1]
        draw.line([(left, y), (right, y)], fill=(38, 52, 55), width=BIG)
        draw.text((left - 10 * BIG, y), f"{h}", font=small, fill=DIM, anchor="rm")
    start = 0.0
    for (road, colour), z in zip(parts, heights, strict=True):
        s = length(road) + start
        line = [put(a, b) for a, b in zip(s, z, strict=True)]
        draw.polygon([(line[0][0], bottom), *line, (line[-1][0], bottom)], fill=tuple(int(c * 0.30 + n * 0.70) for c, n in zip(colour, NIGHT, strict=True)))
        draw.line(line, fill=colour, width=5 * BIG, joint="curve")
        start = s[-1]
    for k in range(int(whole / 1000) + 1):
        x = put(k * 1000, low)[0]
        draw.line([(x, bottom), (x, bottom + 7 * BIG)], fill=DIM, width=BIG)
        draw.text((x, bottom + 11 * BIG), f"{k} km", font=small, fill=DIM, anchor="ma")
    return whole


def stroke(draw, line, colour, wide):
    r = wide / 2
    draw.line(line, fill=colour, width=wide)
    for x, y in line:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)


def main(out):
    step = (EAST - WEST) / WIDE
    z = ground(step)
    home, akigawa, loop = (pickle.loads((CACHE / f"{name}.pkl").read_bytes())["road"].centre - ORIGIN for name in ("road", "akigawa", "circuit"))
    town = np.array(track.TOWN_IN)
    loop = np.concatenate([town[::-1], loop, [(33.6, -573.5), (29.5, -566.0), home[-1]]])
    near = lambda a, b: np.hypot(*(np.asarray(a) - np.asarray(b)))
    up = even(akigawa[::-1] if near(akigawa[0], home[0]) < near(akigawa[-1], home[0]) else akigawa)
    down = even(home if near(home[0], up[-1]) < near(home[-1], up[-1]) else home[::-1])
    back = even(loop[::-1] if near(loop[-1], down[-1]) < near(loop[0], down[-1]) else loop)
    join = int(np.argmin(np.hypot(*(up - back[-1]).T)))
    parts = ((up[join:], MAIN), (down, PASS), (back, BACK))
    picture = terrain(z, step, (up, down, back))
    high = picture.shape[0]
    image = Image.new("RGB", (WIDE * BIG, high + STRIP * BIG), NIGHT)
    image.paste(Image.fromarray(picture.clip(0, 255).astype(np.uint8)), (0, 0))
    at = lambda p: [((x - WEST) / step * BIG, (NORTH - y) / step * BIG) for x, y in p]
    glow = Image.new("RGB", image.size)
    pen = ImageDraw.Draw(glow)
    for road, colour in parts:
        pen.line(at(road), fill=tuple(int(c * (0.75 if colour == PASS else 0.42)) for c in colour), width=30 * BIG, joint="curve")
    glow = glow.resize((image.size[0] // 4, image.size[1] // 4)).filter(ImageFilter.GaussianBlur(7 * BIG)).resize(image.size, Image.BILINEAR)
    image = Image.fromarray((255 - (255 - np.asarray(image, np.uint16)) * (255 - np.asarray(glow, np.uint16)) // 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, high, image.size[0], image.size[1]], fill=NIGHT)
    stroke(draw, at(up[: join + 1]), INK, 14 * BIG)
    stroke(draw, at(up[: join + 1]), (120, 140, 143), 6 * BIG)
    for road, _ in parts:
        stroke(draw, at(road), INK, 17 * BIG)
    for road, colour in parts:
        stroke(draw, at(road), colour, (12 if colour == PASS else 9) * BIG)
    for road, colour in parts:
        for spot, way in heads(road):
            side = np.array([-way[1], way[0]])
            draw.polygon(at([spot + way * 25, spot - way * 17 + side * 22, spot - way * 7, spot - way * 17 - side * 22]), fill=LIGHT, outline=INK, width=2 * BIG)
    big, small, shop = face(24), face(17), face(17)
    for name, spot, side in SHOPS:
        (x, y), = at([spot])
        draw.rounded_rectangle([x - 6 * BIG, y - 6 * BIG, x + 6 * BIG, y + 6 * BIG], 2 * BIG, fill=(120, 205, 190), outline=INK, width=2 * BIG)
        spot = {1: (x + 14 * BIG, y), 0: (x, y - side[1] * 20 * BIG), -1: (x - 14 * BIG, y + 4 * BIG)}[side[0]]
        words(draw, spot, name, shop, (150, 218, 205), {1: "lm", 0: "mm", -1: "rm"}[side[0]], 2)
    for name, under, spot, side in JUNCTIONS:
        (x, y), = at([spot])
        r = 9 * BIG
        draw.ellipse([x - r, y - r, x + r, y + r], fill=INK, outline=LIGHT, width=4 * BIG)
        tagged(draw, x, y, name, under, side, big, small)
    left = 56 * BIG
    words(draw, (left - 3 * BIG, 40 * BIG), "二ツ塚峠", face(92), LIGHT)
    words(draw, (left, 158 * BIG), "FUTATSUZUKA PASS", face(37), PASS)
    draw.text((left, 210 * BIG), "Hinode, Tokyo", font=face(21), fill=DIM)
    lengths = {MAIN: "3.1 km", PASS: "1.4 km", BACK: "3.3 km"}
    for k, (name, colour) in enumerate((("Futatsuzuka Pass", PASS), ("Nagatabashi-dori and the climb back", BACK), ("Main road (Akigawa-kaido)", MAIN))):
        y = (276 + k * 38) * BIG
        draw.line([(left, y), (left + 44 * BIG, y)], fill=colour, width=9 * BIG)
        words(draw, (left + 60 * BIG, y), lengths[colour], face(20), LIGHT, "lm", 2)
        words(draw, (left + 134 * BIG, y), name, face(20), (190, 204, 202), "lm", 2)
    y = (276 + 3 * 38) * BIG
    draw.polygon([(left + 32 * BIG, y), (left + 10 * BIG, y - 10 * BIG), (left + 16 * BIG, y), (left + 10 * BIG, y + 10 * BIG)], fill=LIGHT)
    words(draw, (left + 60 * BIG, y), "Direction of Full Lap", face(20), (190, 204, 202), "lm", 2)
    x, y = image.size[0] - 62 * BIG, 72 * BIG
    draw.polygon([(x, y - 30 * BIG), (x + 13 * BIG, y + 14 * BIG), (x, y + 5 * BIG), (x - 13 * BIG, y + 14 * BIG)], fill=LIGHT)
    draw.text((x, y + 20 * BIG), "N", font=face(20), fill=LIGHT, anchor="ma")
    long = 500 / step * BIG
    x, y = image.size[0] - 56 * BIG, high - 34 * BIG
    draw.line([(x - long, y - 8 * BIG), (x - long, y), (x, y), (x, y - 8 * BIG)], fill=LIGHT, width=3 * BIG)
    words(draw, (x - long / 2, y - 12 * BIG), "500 m", face(17), LIGHT, "ms", 2)
    heights = []
    for road, _ in parts:
        r, c = ((NORTH - road[:, 1]) / step).astype(int), ((road[:, 0] - WEST) / step).astype(int)
        heights.append(gaussian_filter1d(gaussian_filter(z, 1)[r, c], 8, mode="nearest"))
    draw.line([(0, high), (image.size[0], high)], fill=(45, 62, 65), width=2 * BIG)
    draw.text((left, high + 26 * BIG), "FULL LAP  7.6 km", font=face(26), fill=LIGHT)
    draw.text((left + 250 * BIG, high + 32 * BIG), "Elevation (m), from Kayakubo", font=face(18), fill=DIM)
    box = (left + 44 * BIG, high + 88 * BIG, image.size[0] - left, high + 252 * BIG)
    whole = profile(draw, parts, heights, box)
    print("lap", round(whole), "m", [round(length(road)[-1]) for road, _ in parts], [(round(float(h.min())), round(float(h.max()))) for h in heights])
    draw.text((left, image.size[1] - 20 * BIG), SOURCE, font=face(12), fill=DIM, anchor="ls")
    image.resize((WIDE, image.size[1] // BIG), Image.LANCZOS).save(out, quality=90)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "images" / "course-map.jpg")
