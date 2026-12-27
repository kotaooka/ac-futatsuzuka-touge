import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    zoom,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import land, track
from futatsuzuka.grid import ORIGIN, to_plane

CACHE = ROOT / "cache"
WEST, EAST, SOUTH, NORTH = -1780, 720, -1900, 680
WIDE, RIM, FOOT = 1520, 40, 350
BIG = 2
PAPER, INK, GREY = (252, 251, 246), (34, 34, 34), (110, 110, 106)
BROWN, WATER, WOOD, HOUSE, ROAD = (186, 146, 104), (132, 178, 206), (226, 234, 212), (190, 186, 178), (168, 166, 160)
RED = (208, 38, 32)
SOURCE = "Terrain: Tokyo Digital Twin Project point cloud data (Tokyo Metropolitan Government, CC BY 4.0) and GSI Tiles. Roads, rivers and buildings: © OpenStreetMap contributors (ODbL)"
JUNCTIONS = (
    ("Futatsuzuka Pass", "二ツ塚峠  T-junction, Downhill start", (3, 530), (1, 0)),
    ("Y-junction", "Uphill start", (24, -556), (1, 0)),
    ("Kayakubo", "かやくぼ", (-1400, -1372), (1, -1)),
    ("Sakamoto", "坂本", (-1171, -704), (1, 0)),
    ("Tamanouchi", "玉の内", (-767, -420), (1, -1)),
    ("Nishihirai", "西平井", (147, -1684), (0, -1)),
    ("Bunkanomori", "文化の森入口", (281, -1658), (1, -1)),
)
SHOPS = (("Convenience store", (-1452, -1408), (-1, -1)), ("Fuel", (236, -1640), (0, 1)), ("Fuel", (-20, -1680), (0, 1.4)), ("Pharmacy", (-318, -1606), (0, -1)))
NAMES = (("Akigawa-kaido", (-1238, -935), -80), ("Nagatabashi-dori", (-775, -1602), 9), ("Hirai River", (-1025, -1690), 0))
MINOR = {"secondary": 7, "primary": 7, "tertiary": 6, "unclassified": 4, "residential": 4, "service": 3}


def face(size, weight="Medium"):
    return ImageFont.truetype(str(CACHE / "fonts" / f"ZenKakuGothicNew-{weight}.ttf"), int(size * BIG))


def ways():
    out = {}
    for name in ("osm.json", "osm_akigawa.json"):
        found = json.loads((CACHE / name).read_text(encoding="utf-8"))["elements"]
        spots = {e["id"]: (e["lat"], e["lon"]) for e in found if e["type"] == "node"}
        for e in found:
            if e["type"] == "way" and e.get("tags"):
                at = np.array([spots[n] for n in e["nodes"] if n in spots])
                if len(at) > 1:
                    out[e["id"]] = (e["tags"], np.stack(to_plane(at[:, 0], at[:, 1]), -1).reshape(-1, 2) - ORIGIN)
    return list(out.values())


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


def relief(z, step):
    dy, dx = np.gradient(gaussian_filter(z, 2), step)
    light = (1 + 0.6 * dx + 0.6 * dy) / np.sqrt(1 + dx**2 + dy**2) / np.sqrt(1.72)
    steep = np.clip((gaussian_filter(np.hypot(dx, dy), 14) - 0.16) / 0.16, 0, 1)[..., None]
    picture = np.array(PAPER) * (1 - steep) + np.array(WOOD) * steep
    picture = picture * (0.80 + 0.20 * np.clip(light / 0.76, 0, 1.0))[..., None]
    picture = np.stack([zoom(picture[..., k], BIG, order=1) for k in range(3)], -1)
    fine = zoom(gaussian_filter(z, 3), BIG, order=1)
    lines = np.maximum(0.5 * contours(fine, step / BIG, 10, 0.6), 0.85 * contours(fine, step / BIG, 50, 1.2))[..., None]
    return picture * (1 - lines) + np.array(BROWN) * lines


def stroke(draw, line, colour, wide):
    draw.line(line, fill=colour, width=int(wide))
    for x, y in line:
        draw.ellipse([x - wide / 2, y - wide / 2, x + wide / 2, y + wide / 2], fill=colour)


def words(draw, spot, text, font, fill=INK, anchor="la", edge=3):
    draw.text(spot, text, font=font, fill=fill, anchor=anchor, stroke_width=edge * BIG, stroke_fill=PAPER)


def turned(image, spot, text, font, angle, fill):
    wide, high = (int(v) + 16 * BIG for v in font.getbbox(text)[2:])
    label = Image.new("RGBA", (wide, high), (*PAPER, 0))
    ImageDraw.Draw(label).text((wide / 2, high / 2), text, font=font, fill=fill, anchor="mm", stroke_width=3 * BIG, stroke_fill=PAPER)
    label = label.rotate(angle, Image.BICUBIC, expand=True)
    image.paste(label, (int(spot[0] - label.width / 2), int(spot[1] - label.height / 2)), label)


def heads(road, gap=520.0):
    walked = length(road)
    for s in np.arange(gap / 2, walked[-1] - 120, gap):
        a, b = (np.array([np.interp(q, walked, road[:, k]) for k in (0, 1)]) for q in (s - 8, s + 8))
        yield (a + b) / 2, (b - a) / np.hypot(*(b - a))


def profile(draw, parts, heights, box):
    left, top, right, bottom = box
    whole = sum(length(p)[-1] for p, _ in parts)
    low, high = 160, 310
    put = lambda s, h: (left + s / whole * (right - left), bottom - (h - low) / (high - low) * (bottom - top))
    small = face(21)
    for h in (200, 250, 300):
        y = put(0, h)[1]
        draw.line([(left, y), (right, y)], fill=(214, 211, 202), width=BIG)
        draw.text((left - 8 * BIG, y), f"{h}", font=small, fill=GREY, anchor="rm")
    start, joins = 0.0, []
    for (road, colour), z in zip(parts, heights, strict=True):
        s = length(road) + start
        draw.line([put(a, b) for a, b in zip(s, z, strict=True)], fill=colour, width=(5 if colour == RED else 3) * BIG, joint="curve")
        joins.append((start, z[0]))
        start = s[-1]
    for (s, h), name in zip(joins, ("Kayakubo", "Futatsuzuka Pass", "Y-junction"), strict=True):
        x, y = put(s, h)
        draw.line([(x, y), (x, bottom)], fill=GREY, width=BIG)
        middle = name == "Futatsuzuka Pass"
        words(draw, (x + (0 if middle else 4 * BIG), y - (18 if s == 0 else 9) * BIG), f"{name} {h:.0f} m", face(23), INK, "ms" if middle else "ls", 2)
    draw.line([(left, bottom), (right, bottom)], fill=INK, width=BIG)
    for k in range(int(whole / 1000) + 1):
        x = put(k * 1000, low)[0]
        draw.line([(x, bottom), (x, bottom + 6 * BIG)], fill=INK, width=BIG)
        draw.text((x, bottom + 9 * BIG), f"{k} km" if k else "0", font=small, fill=GREY, anchor="ma")
    return whole


def surroundings(draw, at):
    found = ways()
    for tags, line in found:
        if "building" in tags and len(line) > 2:
            draw.polygon(at(line), fill=HOUSE)
        elif tags.get("natural") == "water" and len(line) > 2:
            draw.polygon(at(line), fill=WATER)
    for tags, line in found:
        wide = {"river": 7, "stream": 3}.get(tags.get("waterway"))
        if wide:
            stroke(draw, at(even(line, 6.0, 1.0)), WATER, wide * BIG)
    for edge, colour in ((2, ROAD), (0, (255, 255, 255))):
        for tags, line in found:
            wide = MINOR.get(tags.get("highway"))
            if wide:
                stroke(draw, at(line), colour, (wide + edge) * BIG)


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
    parts = ((up[join:], INK), (down, RED), (back, INK))
    sheet = Image.fromarray(relief(z, step).clip(0, 255).astype(np.uint8))
    at = lambda p: [((x - WEST) / step * BIG, (NORTH - y) / step * BIG) for x, y in p]
    draw = ImageDraw.Draw(sheet)
    surroundings(draw, at)
    for road, colour in (*parts, (up[: join + 1], INK)):
        stroke(draw, at(road), PAPER, (16 if colour == RED else 13) * BIG)
    stroke(draw, at(up[: join + 1]), GREY, 4 * BIG)
    for road, colour in parts:
        stroke(draw, at(road), colour, (10 if colour == RED else 7) * BIG)
    for road, colour in parts:
        for spot, way in heads(road):
            side = np.array([-way[1], way[0]])
            room = [min(np.hypot(*(road - (spot + side * 34 * k + way * 30 * e)).T).min() for e in (-1, 0, 1)) for k in (1, -1)]
            spot = spot + side * (34 if room[0] >= room[1] - 1 else -34)
            draw.line(at([spot - way * 30, spot + way * 24]), fill=colour, width=3 * BIG)
            draw.polygon(at([spot + way * 40, spot + way * 12 + side * 11, spot + way * 12 - side * 11]), fill=colour)
    for text, spot, angle in NAMES:
        turned(sheet, at([spot])[0], text, face(27), angle, (70, 120, 156) if text.endswith("River") else INK)
    for name, spot, side in SHOPS:
        (x, y), = at([spot])
        draw.rectangle([x - 5 * BIG, y - 5 * BIG, x + 5 * BIG, y + 5 * BIG], fill=INK, outline=PAPER, width=BIG)
        words(draw, (x + side[0] * 4 * BIG, y - side[1] * 24 * BIG), name, face(22), INK, "rm" if side[0] else "mm", 2)
    for name, under, spot, (right, down_) in JUNCTIONS:
        (x, y), = at([spot])
        r = 7 * BIG
        draw.ellipse([x - r, y - r, x + r, y + r], fill=PAPER, outline=INK, width=3 * BIG)
        left, high = x + 15 * BIG * right, y - 27 * BIG - down_ * 32 * BIG
        anchor = "la" if right else "ma"
        words(draw, (left, high), name, face(31, "Bold"), INK, anchor)
        words(draw, (left, high + 36 * BIG), under, face(22), GREY, anchor, 2)
    wide, tall = sheet.size
    x, y, right, low = 18 * BIG, 18 * BIG, 548 * BIG, 306 * BIG
    draw.rectangle([x, y, right, low], fill=PAPER, outline=INK, width=BIG)
    draw.text((x + 20 * BIG, y + 12 * BIG), "Futatsuzuka Pass", font=face(42, "Bold"), fill=INK)
    draw.text((x + 20 * BIG, y + 68 * BIG), "二ツ塚峠  Course map, Hinode, Tokyo", font=face(23), fill=GREY)
    for k, (text, colour) in enumerate((("Futatsuzuka Pass  1.4 km", RED), ("Rest of the Full Lap  6.2 km", INK), ("Direction of Full Lap  (7.6 km a lap)", None))):
        line = y + (130 + k * 41) * BIG
        if colour:
            draw.line([(x + 20 * BIG, line), (x + 68 * BIG, line)], fill=colour, width=(11 if colour == RED else 8) * BIG)
        else:
            draw.line([(x + 20 * BIG, line), (x + 54 * BIG, line)], fill=INK, width=4 * BIG)
            draw.polygon([(x + 70 * BIG, line), (x + 50 * BIG, line - 9 * BIG), (x + 50 * BIG, line + 9 * BIG)], fill=INK)
        draw.text((x + 84 * BIG, line), text, font=face(24), fill=INK, anchor="lm")
    draw.text((x + 20 * BIG, y + 244 * BIG), "Contour interval 10 m", font=face(20), fill=GREY)
    x, y = wide - 40 * BIG, 34 * BIG
    draw.line([(x, y), (x, y + 56 * BIG)], fill=INK, width=2 * BIG)
    draw.polygon([(x, y - 4 * BIG), (x, y + 22 * BIG), (x - 9 * BIG, y + 22 * BIG)], fill=INK)
    words(draw, (x, y + 58 * BIG), "N", face(26, "Bold"), INK, "ma", 2)
    long = 100 / step * BIG
    x, y = 24 * BIG, tall - 30 * BIG
    draw.rectangle([x - 8 * BIG, y - 38 * BIG, x + long * 5 + 44 * BIG, y + 16 * BIG], fill=PAPER)
    for k in range(5):
        draw.rectangle([x + k * long, y, x + (k + 1) * long, y + 7 * BIG], fill=INK if k % 2 == 0 else PAPER, outline=INK, width=BIG)
    for k, text in ((0, "0"), (5, "500 m")):
        draw.text((x + k * long, y - 5 * BIG), text, font=face(21), fill=INK, anchor="ms" if k else "ls")
    heights = []
    for road, _ in parts:
        r, c = ((NORTH - road[:, 1]) / step).astype(int), ((road[:, 0] - WEST) / step).astype(int)
        heights.append(gaussian_filter1d(gaussian_filter(z, 1)[r, c], 8, mode="nearest"))
    image = Image.new("RGB", (wide + 2 * RIM * BIG, tall + (RIM + FOOT) * BIG), PAPER)
    image.paste(sheet, (RIM * BIG, RIM * BIG))
    draw = ImageDraw.Draw(image)
    draw.rectangle([RIM * BIG, RIM * BIG, RIM * BIG + wide, RIM * BIG + tall], outline=INK, width=2 * BIG)
    base = RIM * BIG + tall
    draw.text((RIM * BIG, base + 22 * BIG), "Elevation of the Full Lap (m)", font=face(27, "Bold"), fill=INK)
    whole = profile(draw, parts, heights, ((RIM + 50) * BIG, base + 98 * BIG, RIM * BIG + wide, base + 250 * BIG))
    print("lap", round(whole), "m", [round(length(road)[-1]) for road, _ in parts], [(round(float(h.min())), round(float(h.max()))) for h in heights])
    draw.text((RIM * BIG, image.size[1] - 16 * BIG), SOURCE, font=face(17), fill=GREY, anchor="ls")
    image.resize((image.size[0] // BIG, image.size[1] // BIG), Image.LANCZOS).save(out, quality=90)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "images" / "course-map.jpg")
