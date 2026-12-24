import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SANS = Path("C:/Windows/Fonts")
MIST = (38, 48, 48)
NIGHT = (12, 14, 18)
TITLE = (
    (59, 415, 100, "Black", (255, 255, 255), "Futatsuzuka Pass"),
    (68, 462, 36, "Bold", (232, 238, 234), "for Assetto Corsa  ·  二ツ塚峠（日の出町）"),
    (68, 506, 27, "Medium", (190, 200, 196), "Built from Tokyo's public point cloud data"),
)


def framed(path, size):
    image = Image.open(path).convert("RGB")
    scale = max(size[0] / image.width, size[1] / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    left, top = (image.width - size[0]) // 2, (image.height - size[1]) // 2
    return image.crop((left, top, left + size[0], top + size[1]))


def course(size, box, wide):
    line = pickle.loads((ROOT / "cache" / "road.pkl").read_bytes())["road"].centre
    west, south, east, north = *line.min(0), *line.max(0)
    x0, y0, x1, y1 = box
    scale = min((x1 - x0) / (east - west), (y1 - y0) / (north - south))
    middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    p = middle + (line - [(west + east) / 2, (south + north) / 2]) * [scale, -scale]
    out = Image.new("L", (size[0] * 4, size[1] * 4), 0)
    draw = ImageDraw.Draw(out)
    for x, y in p * 4:
        draw.ellipse((x - wide * 2, y - wide * 2, x + wide * 2, y + wide * 2), fill=255)
    return out.resize(size, Image.LANCZOS)


def icon(photo, out):
    size = (512, 512)
    ground = ImageEnhance.Color(framed(photo, size).filter(ImageFilter.GaussianBlur(5))).enhance(0.5)
    ground = Image.blend(ground, Image.new("RGB", size, MIST), 0.62)
    line = course(size, (96, 36, 416, 476), 8)
    ground.paste((14, 20, 20), (0, 0), line.filter(ImageFilter.GaussianBlur(4)))
    ground.paste((255, 255, 255), (0, 0), line)
    ground.save(out)


def card(photo, out):
    ground = ImageEnhance.Color(framed(photo, (1280, 640))).enhance(0.8)
    down, across = np.linspace(0, 1, 640)[:, None], np.linspace(1, 0, 1280)[None]
    shade = Image.fromarray((255 * (0.56 + 0.16 * down + 0.14 * across)).clip(0, 255).astype(np.uint8))
    ground.paste(Image.new("RGB", (1280, 640), NIGHT), (0, 0), shade)
    draw = ImageDraw.Draw(ground)
    for x, y, size, weight, colour, text in TITLE:
        draw.text((x, y), text, font=ImageFont.truetype(str(SANS / f"NotoSansJP-{weight}.otf"), size), fill=colour, anchor="ls")
    ground.save(out, quality=92)


def main():
    parser = argparse.ArgumentParser(description="投稿サイトのアイコンと、GitHub のソーシャルプレビューを作る")
    parser.add_argument("icon", help="アイコンの写真")
    parser.add_argument("card", help="ソーシャルプレビューの写真")
    parser.add_argument("--out", default=str(ROOT / "docs" / "images"))
    args = parser.parse_args()
    icon(args.icon, Path(args.out) / "icon.png")
    card(args.card, Path(args.out) / "social-preview.jpg")


if __name__ == "__main__":
    main()
