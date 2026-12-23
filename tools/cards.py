import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "cache" / "fonts" / "ZenMaruGothic-Bold.ttf"
MIST = (38, 48, 48)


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
    ground = framed(photo, (1280, 640))
    shade = Image.fromarray((np.linspace(215, 0, 1280) * np.ones((640, 1))).clip(0, 190).astype(np.uint8))
    ground.paste(Image.new("RGB", (1280, 640), (12, 20, 14)), (0, 0), shade)
    draw = ImageDraw.Draw(ground)
    for y, size, text in ((190, 84, "Futatsuzuka Pass"), (300, 44, "二ツ塚峠  Hinode, Tokyo"), (400, 32, "Assetto Corsa track from public point cloud data")):
        draw.text((80, y), text, font=ImageFont.truetype(str(FONT), size), fill="white")
    ground.save(out, quality=90)


def main():
    parser = argparse.ArgumentParser(description="投稿サイトのアイコンと、GitHub のソーシャルプレビューを作る")
    parser.add_argument("photo")
    parser.add_argument("--out", default=str(ROOT / "docs" / "images"))
    args = parser.parse_args()
    icon(args.photo, Path(args.out) / "icon.png")
    card(args.photo, Path(args.out) / "social-preview.jpg")


if __name__ == "__main__":
    main()
