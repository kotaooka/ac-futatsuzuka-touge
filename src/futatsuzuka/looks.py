from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, maximum_filter

from . import metalpaint
from .metalpaint import ALGAE, GRIME, RUST, blend, cloud, picture, ramp

DETAILS = {
    "litter": ("forest_leaves_04", 0.55, 0.42, (0.88, 0.9, 0.9)),
    "moss": ("concrete_moss", 0.9, 0.4, (0.74, 0.84, 0.92)),
    "grass": ("leafy_grass", 1.0, 0.45, (0.72, 0.98, 0.72)),
    "rock": ("mossy_rock", 0.9, 0.45, (1.0, 1.0, 1.0)),
    "soil": ("forest_ground_04", 1.0, 0.36, (0.9, 0.92, 0.92)),
}
LEAF = (0.52, 0.6, 0.56)


def photo(folder, name, size=1024, part="Diffuse"):
    return np.asarray(Image.open(Path(folder) / name / f"{part}.jpg").convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32)


def detail(folder, name, keep, level, tint=(1, 1, 1)):
    a = photo(folder, name)
    mean = a.mean((0, 1))
    return picture(a / mean * (mean / mean.mean() * keep + 1 - keep) * level * 255 * np.array(tint))


def toned(image, tint, gamma=1.0):
    a = np.asarray(image, float).copy()
    a[..., :3] = 255 * (a[..., :3] / 255) ** gamma * tint
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), image.mode)


def asphalt(folder, size=2048, level=0.5, keep=0.3):
    colour = photo(folder, "asphalt_02", size) / 255
    relief = photo(folder, "asphalt_02", size, "nor_dx")
    scale = size / 2048
    shade = gaussian_filter(colour.mean(-1), 70 * scale, mode="wrap")
    colour = colour * ((shade.mean() / shade) ** 0.9)[..., None]
    steps = [(dy, dx) for dy in range(size // 8, size, size // 8) for dx in range(size // 8, size, size // 8)]
    sound, flat = colour, relief
    for _ in range(3):
        grey = sound.mean(-1)
        dark = gaussian_filter(grey, 2.5 * scale, mode="wrap") < 0.76 * gaussian_filter(grey, 40 * scale, mode="wrap")
        crack = gaussian_filter(maximum_filter(dark.astype(np.float32), int(30 * scale), mode="wrap"), 6 * scale, mode="wrap")
        crack = np.clip(crack * 1.7, 0, 1)
        move = min(steps, key=lambda step: float((crack * np.roll(crack, step, (0, 1))).sum()))
        k = crack[..., None]
        sound = sound * (1 - k) + np.roll(sound, move, (0, 1)) * k
        flat = flat * (1 - k) + np.roll(flat, move, (0, 1)) * k
    mean = sound.mean((0, 1))
    tint = mean / mean.mean() * keep + (1 - keep)

    def tuned(a, gain=1.0):
        return Image.fromarray((np.clip(a / mean * tint * level * gain, 0, 1) * 255).astype(np.uint8))

    return {"asphalt": tuned(sound), "asphalt_old": tuned(colour, 0.96), "asphalt_nm": Image.fromarray(np.clip(flat, 0, 255).astype(np.uint8))}


def foliage(branches, size=1024, seed=61):
    rng = np.random.default_rng(seed)
    out = Image.new("RGB", (size, size), (38, 56, 26))
    source = [Image.open(Path(branches) / f"leaf_{k}.png").convert("RGBA") for k in "abc"]
    for depth in np.linspace(0.72, 1.0, 5):
        for _ in range(26):
            wide = int(size * rng.uniform(0.34, 0.48))
            spray = source[rng.integers(3)].resize((wide, wide), Image.LANCZOS).rotate(rng.uniform(0, 360), Image.BICUBIC)
            spray = toned(spray, np.array(LEAF) * depth * rng.uniform(0.85, 1.12))
            x, y = rng.integers(0, size, 2)
            for dx in (0, -size):
                for dy in (0, -size):
                    out.paste(spray, (int(x) + dx, int(y) + dy), spray)
    return out


def sprays(branches):
    out = Image.new("RGBA", (1024, 1024))
    for i, k in enumerate("abc"):
        out.paste(Image.open(Path(branches) / f"leaf_{k}.png").convert("RGBA").resize((512, 512), Image.LANCZOS), (512 * (i % 2), 512 * (i // 2)))
    return toned(out, LEAF, 1.05)


def paint_line(colour, seed, shape=(1024, 128)):
    rng = np.random.default_rng(seed)
    a = np.array(colour) * (1 + 0.04 * cloud(rng, shape, (30, 6)) + 0.03 * cloud(rng, shape, 1.2))[..., None]
    a = blend(a, GRIME + 40, 0.45 * ramp(cloud(rng, shape, (40, 3)) + 0.5 * cloud(rng, shape, 8), 0.6, 2.4))
    x = np.abs((np.arange(shape[1]) + 0.5) / shape[1] * 2 - 1)[None]
    worn = cloud(rng, shape, 2.2) + 0.7 * cloud(rng, shape, (60, 14)) + 2.2 * np.clip(x - 0.86, 0, 1) / 0.14
    return Image.fromarray(np.dstack([np.clip(a, 0, 255), 255 * (worn < 2.0)]).astype(np.uint8), "RGBA")


def weathered(image, seed, fade=0.12):
    a = np.asarray(image.convert("RGB"), float)
    rng = np.random.default_rng(seed)
    shape = a.shape[:2]
    a = blend(a, np.array([190, 190, 180]), fade * ramp(cloud(rng, shape, 60), -0.5, 1.5))
    a = blend(a, GRIME, 0.4 * ramp(cloud(rng, shape, (90, 5)) + 0.5 * cloud(rng, shape, 20), 0.8, 2.6))
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    edge = np.minimum.reduce([x, y, shape[1] - 1 - x, shape[0] - 1 - y]) / shape[1]
    return picture(blend(a, RUST, 0.7 * ramp(cloud(rng, shape, 5) + 2.0 * np.exp(-edge / 0.015), 2.4, 3.6)))


def notice(font, size, ground, ink, columns, high):
    image = Image.new("RGB", size, ground)
    draw = ImageDraw.Draw(image)
    draw.rectangle([12, 12, size[0] - 13, size[1] - 13], outline=ink, width=8)
    face = ImageFont.truetype(str(font), high)
    for k, text in enumerate(columns):
        x = size[0] * (1 - (k + 0.5) / len(columns))
        for i, letter in enumerate(text):
            y = size[1] / 2 + (i - (len(text) - 1) / 2) * high * 1.02
            if letter == "ー":
                draw.line([(x, y - high * 0.36), (x, y + high * 0.36)], fill=ink, width=high // 9)
            else:
                draw.text((x, y), letter, font=face, fill=ink, anchor="mm")
    return image


def signs(font):
    yellow, ink, white, red, blue = (228, 170, 26), (26, 26, 28), (226, 226, 220), (190, 34, 38), (28, 66, 150)
    out = {}
    turn = Image.new("RGB", (512, 1024), yellow)
    draw = ImageDraw.Draw(turn)
    draw.rounded_rectangle([14, 14, 497, 1009], 26, outline=ink, width=12)
    draw.line([(330, 900), (330, 640), (318, 540), (280, 455), (215, 390)], fill=ink, width=84, joint="curve")
    draw.polygon([(70, 270), (300, 290), (150, 470)], fill=ink)
    out["curve_left"], out["curve_right"] = turn, turn.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    arrow = Image.new("RGB", (512, 1024), white)
    draw = ImageDraw.Draw(arrow)
    for y in (90, 380, 670):
        draw.polygon([(410, y), (240, y), (90, y + 130), (240, y + 260), (410, y + 260), (260, y + 130)], fill=red)
    out["arrow"] = arrow
    for name in ("limit", "nopass"):
        disc = Image.new("RGB", (512, 512), white)
        draw = ImageDraw.Draw(disc)
        draw.ellipse([8, 8, 503, 503], fill=red)
        draw.ellipse([64, 64, 447, 447], fill=white)
        if name == "limit":
            draw.text((256, 250), "40", font=ImageFont.truetype(str(font), 270), fill=blue, anchor="mm")
        else:
            draw.line([(185, 410), (185, 170)], fill=blue, width=30)
            draw.polygon([(185, 100), (145, 190), (225, 190)], fill=blue)
            draw.line([(300, 410), (300, 330), (225, 250)], fill=blue, width=30, joint="curve")
            draw.line([(118, 118), (394, 394)], fill=red, width=44)
        out[name] = disc
    disc = Image.new("RGB", (512, 512), red)
    draw = ImageDraw.Draw(disc)
    draw.ellipse([60, 60, 451, 451], fill=blue)
    draw.line([(118, 118), (394, 394)], fill=red, width=52)
    out["nopark"] = disc
    out["notice_yellow"] = notice(font, (512, 1024), yellow, ink, ["この先急カーブ", "速度を落とせ"], 128)
    out["notice_white"] = notice(font, (512, 512), white, (30, 60, 120), ["ごみを", "捨てない", "で下さい"], 112)
    return {f"sign_{name}": weathered(image, 80 + k) for k, (name, image) in enumerate(out.items())}


def pictures(cache):
    cache = Path(cache)
    stock, branches = cache / "cc0", cache / "branches"
    rng = np.random.default_rng(7)
    shape = (512, 512)
    out = {name: detail(stock, *row) for name, row in DETAILS.items()}
    out |= asphalt(stock) | metalpaint.pictures() | signs(cache / "fonts" / "ZenMaruGothic-Bold.ttf")
    out["ground_nm"] = picture(photo(stock, "forest_leaves_04", 1024, "nor_dx"))
    out["far"] = detail(stock, "leafy_grass", 1.0, 0.2, (0.7, 0.92, 0.6))
    concrete = photo(stock, "concrete_wall_006")
    grey = concrete.mean(-1, keepdims=True)
    out["pole"] = picture((grey + (concrete - grey) * 0.2) / concrete.mean() * 128)
    sheet = photo(stock, "box_profile_metal_sheet")
    tone = sheet.mean(-1, keepdims=True) / sheet.mean()
    out["panel"] = picture(blend(np.array([62, 128, 104]) * tone, GRIME, 0.35 * ramp(cloud(rng, (1024, 1024), (90, 5)), 0.6, 2.4)))
    link = np.asarray(metalpaint.chain_link(count=20)).astype(float)
    light = link[..., :3].mean(-1, keepdims=True) / 120
    out["net"] = Image.fromarray(np.dstack([np.clip(np.array([38, 92, 66]) * light, 0, 255), link[..., 3]]).astype(np.uint8), "RGBA")
    green = np.array([46, 100, 74]) * (1 + 0.07 * cloud(rng, shape, (30, 4)))[..., None]
    out["fence"] = picture(blend(green, RUST, 0.7 * ramp(cloud(rng, shape, 8) + 0.6 * cloud(rng, shape, 2), 1.9, 3.0)))
    zinc = np.array([142, 145, 142]) * (1 + 0.05 * cloud(rng, shape, 12) + 0.03 * cloud(rng, shape, 2))[..., None]
    zinc = blend(zinc, GRIME, 0.35 * ramp(cloud(rng, shape, (40, 5)), 0.6, 2.4))
    out["steel"] = picture(blend(zinc, ALGAE, 0.15 * ramp(cloud(rng, shape, 30), 1.0, 2.2)))
    out["wire"] = Image.new("RGB", (16, 16), (22, 22, 24))
    out["lamp_glow"] = Image.new("RGB", (16, 16), (236, 240, 246))
    out["hedge"], out["spray"] = foliage(branches), sprays(branches)
    out["tuft"] = toned(Image.open(branches / "grass.png").convert("RGBA"), (0.7, 0.87, 0.58), 1.1)
    out["white"], out["yellow"] = paint_line((214, 214, 206), 3), paint_line((206, 146, 48), 4)
    return out
