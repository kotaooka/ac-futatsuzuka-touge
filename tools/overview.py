import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import land, track
from futatsuzuka.grid import ORIGIN

CACHE = ROOT / "cache"
WEST, EAST, SOUTH, NORTH = -1780, 740, -1880, 700
WIDE = 1500
PAPER = (238, 241, 234)
NEAR, FAR, LEAST = 230, 420, 0.8
FONT = CACHE / "fonts" / "ZenKakuGothicNew-Bold.ttf"
SOURCE = "Terrain: Tokyo Digital Twin Project point cloud data (Tokyo Metropolitan Government, CC BY 4.0) and GSI Tiles. Road position: © OpenStreetMap contributors (ODbL)"
PLACES = (
    ("二ツ塚峠 T-junction (start of Downhill)", (3, 530), (1, 0)),
    ("Y-junction (start of Uphill)", (24, -556), (1, 0)),
    ("Convenience store", (-1452, -1408), (-1, -1)),
    ("かやくぼ Kayakubo", (-1400, -1372), (1, 1)),
    ("坂本 Sakamoto", (-1171, -704), (1, 0)),
    ("玉の内 Tamanouchi", (-767, -420), (1, -1)),
    ("西平井 Nishihirai", (147, -1684), (0, -1)),
    ("文化の森入口 Bunkanomori", (281, -1658), (1, -1)),
    ("Fuel station", (236, -1640), (0, 1)),
    ("Fuel station", (-20, -1680), (0, 1.5)),
    ("Pharmacy", (-318, -1606), (0, -1)),
)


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
    deep = distance_transform_edt(np.isfinite(z)) * step
    sharp = np.clip(deep / 110, 0, 1)
    return whole * sharp + gaussian_filter(whole, 7) * (1 - sharp)


def shaded(z, step):
    dy, dx = np.gradient(gaussian_filter(z, 1.0), step)
    light = (1 + 0.7 * dx + 0.7 * dy) / np.sqrt(1 + dx**2 + dy**2) / np.sqrt(1.98)
    tall = np.clip((z - np.percentile(z, 2)) / np.ptp(np.percentile(z, [2, 98])), 0, 1)[..., None]
    base = np.array([196, 208, 182]) * (1 - tall) + np.array([128, 154, 120]) * tall
    return np.clip(base * (0.35 + 0.75 * np.clip(light, 0, 1.2))[..., None], 0, 255)


def faded(picture, roads, step):
    line = Image.new("L", picture.shape[1::-1], 255)
    pen = ImageDraw.Draw(line)
    for road in roads:
        pen.line([((x - WEST) / step, (NORTH - y) / step) for x, y in road], fill=0, width=3)
    away = distance_transform_edt(np.asarray(line) > 0) * step
    keep = np.clip((FAR - away) / (FAR - NEAR), 0, 1)
    keep = (LEAST + (1 - LEAST) * keep * keep * (3 - 2 * keep))[..., None]
    return picture * keep + np.array(PAPER) * (1 - keep)


def heads(road, gap=330.0):
    road = np.asarray(road, float)
    walked = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(road, axis=0).T))])
    for s in np.arange(gap / 2, walked[-1], gap):
        a, b = (np.array([np.interp(q, walked, road[:, k]) for k in (0, 1)]) for q in (s - 8, s + 8))
        yield (a + b) / 2, (b - a) / np.hypot(*(b - a))


def main(out):
    step = (EAST - WEST) / WIDE
    z = ground(step)
    picture = shaded(z, step)
    home, akigawa, loop = (pickle.loads((CACHE / f"{name}.pkl").read_bytes())["road"].centre - ORIGIN for name in ("road", "akigawa", "circuit"))
    town = np.array(track.TOWN_IN)
    loop = np.concatenate([town[::-1], loop, [(33.6, -573.5), (29.5, -566.0), home[-1]]])
    picture = faded(picture, (home, akigawa, loop), step)
    image = Image.fromarray(picture.astype(np.uint8)).resize((WIDE * 2, picture.shape[0] * 2), Image.LANCZOS)
    draw = ImageDraw.Draw(image)
    at = lambda p: [((x - WEST) / step * 2, (NORTH - y) / step * 2) for x, y in p]
    roads = ((akigawa, "Main road (Akigawa-kaido)  3.1 km", "#ffffff"), (loop, "Nagatabashi-dori and the climb back  3.0 km", "#ffd34d"), (home, "Futatsuzuka Pass  1.4 km", "#ff6a3d"))
    for road, _, _ in roads:
        draw.line(at(road), fill="#25302a", width=26, joint="curve")
    for road, _, colour in roads:
        draw.line(at(road), fill=colour, width=15, joint="curve")
    up = akigawa[::-1] if np.hypot(*(akigawa[0] - home[0])) < np.hypot(*(akigawa[-1] - home[0])) else akigawa
    down = home if np.hypot(*(home[0] - up[-1])) < np.hypot(*(home[-1] - up[-1])) else home[::-1]
    back = loop[::-1] if np.hypot(*(loop[-1] - down[-1])) < np.hypot(*(loop[0] - down[-1])) else loop
    for road in (up, down, back):
        for spot, way in heads(road):
            side = np.array([-way[1], way[0]])
            draw.polygon(at([spot + way * 17, spot - way * 11 + side * 15, spot - way * 5, spot - way * 11 - side * 15]), fill="#25302a")
    font, small, tiny = (ImageFont.truetype(str(FONT), size) for size in (46, 40, 26))
    for name, spot, (right, down) in PLACES:
        (x, y), = at([spot])
        draw.ellipse([x - 15, y - 15, x + 15, y + 15], fill="#ffffff", outline="#25302a", width=6)
        box = draw.textbbox((0, 0), name, font=small)
        left = {1: x + 32, 0: x - box[2] / 2, -1: x - 32 - box[2]}[right]
        top = y - 26 - down * 44 if right else y + 24 - max(down, 0) * 100
        draw.text((left, top), name, font=small, fill="#17201b", stroke_width=6, stroke_fill="#f4f6ee")
    for k, (_, name, colour) in enumerate(reversed(roads)):
        y = 60 + k * 74
        draw.line([(60, y + 30), (170, y + 30)], fill="#25302a", width=26)
        draw.line([(60, y + 30), (170, y + 30)], fill=colour, width=15)
        draw.text((200, y), name, font=font, fill="#17201b", stroke_width=6, stroke_fill="#f4f6ee")
    draw.polygon([(145, 312), (90, 290), (103, 312), (90, 334)], fill="#25302a")
    draw.text((200, 282), "Direction of Full Lap", font=font, fill="#17201b", stroke_width=6, stroke_fill="#f4f6ee")
    high = image.size[1]
    long = 500 / step * 2
    draw.line([(60, high - 100), (60 + long, high - 100)], fill="#17201b", width=10)
    draw.text((60, high - 170), "500 m", font=small, fill="#17201b", stroke_width=6, stroke_fill="#f4f6ee")
    draw.text((60, high - 62), SOURCE, font=tiny, fill="#17201b", stroke_width=5, stroke_fill="#f4f6ee")
    image.resize((WIDE, high // 2), Image.LANCZOS).save(out, quality=90)


if __name__ == "__main__":
    main(ROOT / "docs" / "images" / "course-map.jpg")
