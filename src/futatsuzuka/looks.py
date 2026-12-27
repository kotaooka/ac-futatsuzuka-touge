from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, maximum_filter

from . import (
    boulders,
    crossroads,
    footpath,
    forecourt,
    fx,
    metalpaint,
    pavement,
    plant,
    premises,
    premium,
    shop,
    signboards,
    station,
    wayside_d,
    wayside_e,
    wayside_g,
)
from . import houses as dwellings
from .metalpaint import ALGAE, GRIME, RUST, blend, cloud, picture, ramp

DETAILS = {
    "litter": ("forest_leaves_04", 0.55, 0.42, (0.88, 0.9, 0.9)),
    "moss": ("concrete_moss", 0.9, 0.4, (0.74, 0.84, 0.92)),
    "grass": ("leafy_grass", 1.0, 0.45, (0.72, 0.98, 0.72)),
    "rock": ("mossy_rock", 0.9, 0.45, (1.0, 1.0, 1.0)),
    "soil": ("forest_ground_04", 1.0, 0.36, (0.9, 0.92, 0.92)),
}
HEDGE = (0.52, 0.58, 0.5)


AGED = 3.0


def photo(folder, name, size=1024, part="Diffuse"):
    return np.asarray(Image.open(Path(folder) / name / f"{part}.jpg").convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32)


def model_photo(folder, model, part):
    return np.asarray(Image.open(Path(folder) / model / "textures" / f"{model}{part and f'_{part}'}_diff_1k.jpg").convert("RGB")).astype(np.float32)


def detail(folder, name, keep, level, tint=(1, 1, 1)):
    a = photo(folder, name)
    mean = a.mean((0, 1))
    return picture(a / mean * (mean / mean.mean() * keep + 1 - keep) * level * 255 * np.array(tint))


def toned(image, tint, gamma=1.0):
    a = np.asarray(image, float).copy()
    a[..., :3] = 255 * (a[..., :3] / 255) ** gamma * tint
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), image.mode)


def mended(colour, relief, scale):
    size = len(colour)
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
    return sound, flat


def plain_road(folder, size=1024):
    face = photo(folder, "asphalt_02", size)
    face = mended(face, face, size / 2048)[0]
    return face / face.mean((0, 1))


def asphalt(folder, size=2048, level=0.5, keep=0.3):
    colour = photo(folder, "asphalt_02", size) / 255
    relief = photo(folder, "asphalt_02", size, "nor_dx")
    scale = size / 2048
    shade = gaussian_filter(colour.mean(-1), 70 * scale, mode="wrap")
    colour = colour * ((shade.mean() / shade) ** 0.9)[..., None]
    sound, flat = mended(colour, relief, scale)
    mean = sound.mean((0, 1))
    tint = mean / mean.mean() * keep + (1 - keep)

    def tuned(a, gain=1.0):
        return Image.fromarray((np.clip(a / mean * tint * level * gain, 0, 1) * 255).astype(np.uint8))

    return {"asphalt": tuned(sound), "asphalt_old": tuned(colour, 0.96), "asphalt_nm": Image.fromarray(np.clip(flat, 0, 255).astype(np.uint8))}


AZALEA = (1.02, 0.86, 0.72)
FRESH = (1.18, 1.1, 0.8)


def foliage(branches):
    return toned(Image.open(Path(branches) / "mat_0.png").convert("RGB"), HEDGE)


def sprays(branches):
    out = Image.new("RGBA", (1024, 1024))
    for k in range(4):
        out.paste(Image.open(Path(branches) / f"tuft_{k}.png").convert("RGBA").resize((512, 512), Image.LANCZOS), (512 * (k % 2), 512 * (k // 2)))
    return toned(out, np.array(HEDGE) * 1.05)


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


def signs(font):
    return {f"sign_{name}": image if name.startswith(("shop_", "gas_", "ad_", "guide_", "kayakubo", "timed", "led_", "gate_", "atm_")) else weathered(image, 80 + k) for k, (name, image) in enumerate(signboards.boards(font).items())}


def stones(grain, rng, size=1024, count=7, stock=None):
    y, x = np.mgrid[0:size, 0:size] / size * count
    a, b = x + y, x - y
    i, j = np.floor(a).astype(int) % count, np.floor(b).astype(int) % count
    edge = np.minimum.reduce([a % 1, 1 - a % 1, b % 1, 1 - b % 1])
    tone = rng.uniform(0.85, 1.1, (count, count))[i, j]
    if stock is not None:
        face = photo(stock, "concrete_moss", size)
        grain = (face.mean(-1, keepdims=True) / face.mean()).clip(0.4, 1.8)
    body = np.array([100, 98, 86]) * tone[..., None] * (0.75 + 0.25 * ramp(edge, 0.02, 0.16)) * grain
    moss = cloud(rng, (size, size), 70) + 0.5 * cloud(rng, (size, size), 10)
    lush = rng.uniform(0, 1, (count, count))[i, j]
    body = blend(body, np.array([78, 84, 50]) * grain, 0.6 * ramp(moss + 0.6 * lush, 0.6, 1.9))
    body = blend(body, np.array([56, 62, 36]), 0.35 * ramp(cloud(rng, (size, size), 25), 0.6, 1.8))
    if stock is not None:
        body = body * surface(stock, "worn_mossy_plasterwall", size=size, keep=0.6, gain=0.7)
    streak = cloud(rng, (size, size), (90, 4))
    body = blend(body, np.array([52, 50, 40]), 0.3 * ramp(streak, 0.4, 1.5))
    return picture(blend(body, np.array([30, 32, 22]), 0.85 * (1 - ramp(edge, 0.01, 0.035))))


def rocks(stock, rng, size=1024):
    y, x = np.mgrid[0:size, 0:size] / size
    height, cell = boulders.field(x, y)
    rock = photo(stock, "mossy_rock", size)
    grain = 0.45 + 0.55 * rock.mean(-1, keepdims=True) / rock.mean()
    tone = rng.uniform(0.85, 1.1, boulders.COUNT ** 2)[cell][..., None]
    body = np.array([104, 103, 99]) * tone * grain
    lit = 0.85 + np.clip(np.gradient(gaussian_filter(height, 4), axis=0) * size * 0.035 - np.gradient(gaussian_filter(height, 4), axis=1) * size * 0.015, -0.35, 0.25)
    body = body * lit[..., None]
    body = blend(body, np.array([104, 62, 36]), 0.7 * ramp(cloud(rng, (size, size), 45), 0.7, 2.6))
    body = blend(body, np.array([52, 54, 44]), 0.4 * ramp(cloud(rng, (size, size), 110), 0.5, 2.0))
    return picture(blend(body, np.array([22, 21, 19]), 0.95 * (1 - ramp(height, 0.05, 0.35))))


def stream(rng, size=512):
    body = np.full((size, size, 3), (46, 54, 42), float)
    body = blend(body, np.array([66, 68, 48]), 0.5 * ramp(cloud(rng, (size, size), 60), 0.0, 1.8))
    return picture(blend(body, np.array([30, 40, 36]), 0.5 * ramp(cloud(rng, (size, size), 25), 0.2, 2.0)))


def river(stock, size=2048, seed=31):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    height, cell = boulders.cobbles(x, y)
    rock = np.tile(photo(stock, "mossy_rock", size // 2), (2, 2, 1))
    grain = 0.55 + 0.45 * rock.mean(-1, keepdims=True) / rock.mean()
    count = boulders.ROUND**2
    tone = rng.uniform(0.72, 1.18, count)[cell][..., None]
    warm = rng.normal(0, 0.05, count)[cell][..., None]
    body = np.array([70, 67, 60]) * tone * grain * (1 + warm * np.array([1.0, 0.1, -1.0]))
    soft = gaussian_filter(height, 3, mode="wrap")
    light = np.clip(np.gradient(soft, axis=0) * size * 0.022 - np.gradient(soft, axis=1) * size * 0.009, -0.4, 0.28)
    body = body * (0.86 + light)[..., None]
    body = blend(body, np.array([50, 54, 30]), 0.62 * ramp(cloud(rng, (size, size), 120), -0.2, 1.6))
    body = blend(body, np.array([46, 44, 38]), 0.35 * ramp(cloud(rng, (size, size), (160, 40)), 0.4, 2.0))
    return picture(blend(body, np.array([24, 23, 19]), 0.96 * (1 - ramp(height, 0.24, 0.68))))


def gravel(rng, size=512):
    stones = gaussian_filter(rng.normal(0, 1, (size, size)), 1.2, mode="wrap")
    coarse = gaussian_filter(rng.normal(0, 1, (size, size)), 6, mode="wrap")
    grey = 72 + 15 * stones / stones.std() + 5 * coarse / coarse.std()
    grey -= 18 * (rng.random((size, size)) < 0.04)
    grey = gaussian_filter(grey, 0.6, mode="wrap")
    tint = np.array([1.0, 0.985, 0.95])
    return Image.fromarray(np.clip(grey[..., None] * tint, 0, 255).astype(np.uint8), "RGB")


def soil(stock, rng, size=1024, rows=8):
    clods = gaussian_filter(rng.normal(0, 1, (size, size)), 2.2, mode="wrap") + 0.9 * gaussian_filter(rng.normal(0, 1, (size, size)), 0.7, mode="wrap") * 0.4
    clods /= clods.std()
    wave = gaussian_filter(rng.normal(0, 1, (size, size)), 40, mode="wrap")
    x = (np.arange(size)[None] / size * rows + 0.1 * wave / wave.std()) % 1
    ridge = 0.5 + 0.5 * np.cos(2 * np.pi * x)
    tone = np.clip(0.74 + 0.3 * ridge + 0.13 * clods, 0.3, 1.4)
    green = ramp(cloud(rng, (size, size), 14) + 0.5 * (ridge < 0.35), 1.1, 2.2)
    return picture(blend(np.array([92, 76, 58]) * tone[..., None], np.array([70, 82, 44]) * tone[..., None], 0.7 * green))


def yard_concrete(stock, rng, size=1024):
    grain = photo(stock, "asphalt_02", size).mean(-1, keepdims=True)
    grain = 0.45 + 0.55 * grain / grain.mean()
    y, x = np.mgrid[0:size, 0:size] / size
    joint = np.where(np.minimum(np.abs(x - 0.5), np.abs(y - 0.5)) < 0.0025, 0.6, 1.0)[..., None]
    stain = 0.4 * ramp(cloud(rng, (size, size), 70) + 0.4 * cloud(rng, (size, size), 9), 0.4, 2.2)
    return picture(blend(np.array([134, 132, 124]) * grain, np.array([84, 80, 70]), stain) * joint)


def gutters(grain, rng):
    y, x = np.mgrid[0:1024, 0:256] / np.array([1024, 256])[:, None, None]
    grain = grain[:, :256]
    base = np.array([92, 90, 81]) * grain
    dirt = ramp(cloud(rng, (1024, 256), (60, 20)) + 1.6 * ramp(x, 0.55, 1.0)[..., 0], 0.2, 2.2)
    base = blend(base, np.array([62, 58, 42]), 0.75 * dirt)

    def cut(a, where, tone=(24, 24, 20)):
        return blend(a, np.array(tone), where.astype(float)[..., None])

    plain = cut(base, np.abs((y * 2 + 0.5) % 1 - 0.5) < 0.004)
    lid = cut(base, np.abs((y * 4 + 0.5) % 1 - 0.5) < 0.01)
    lid = cut(lid, (np.abs((y * 4 + 0.5) % 1 - 0.5) < 0.035) & (np.abs(x - 0.5) < 0.16))
    bars = (y * 32 % 1 < 0.36) | (np.abs(x * 4 % 1 - 0.5) < 0.05)
    steel = np.array([120, 122, 118]) * grain
    grate = np.where((bars & (x > 0.06) & (x < 0.94))[..., None], steel, np.where(((x <= 0.06) | (x >= 0.94))[..., None], steel * 0.8, np.array([16, 16, 14])))
    return {"gutter_plain": picture(plain), "gutter_lid": picture(lid), "gutter_grate": picture(grate)}


def cover(rng, size=512):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * 2 - 1
    r, a = np.hypot(x, y), np.arctan2(y, x)
    iron = np.array([70, 66, 60]) * (1 + 0.08 * cloud(rng, (size, size), 3))[..., None]
    studs = (np.sin(x * 38) * np.sin(y * 38) > 0.25) & (r < 0.7)
    iron = blend(iron, np.array([104, 100, 92]), 0.7 * studs[..., None])
    iron = blend(iron, np.array([26, 25, 23]), ((np.abs(r - 0.77) < 0.02) | ((r > 0.62) & (r < 0.72) & (np.abs(np.sin(a * 2)) < 0.05))).astype(float)[..., None])
    ring = np.array([150, 148, 138]) * (1 + 0.05 * cloud(rng, (size, size), 6))[..., None]
    return picture(blend(np.where((r > 0.8)[..., None], ring, iron), GRIME, 0.3 * ramp(cloud(rng, (size, size), 30), 0.4, 2.2)))


LENSES = {"green": (70, 255, 190), "yellow": (255, 190, 40), "red": (255, 46, 40)}


def lens(colour, on, size=256):
    image = Image.new("RGB", (size, size), (34, 35, 34))
    draw = ImageDraw.Draw(image)
    c = size / 2
    dim = tuple(int(v * 0.28) for v in colour)
    draw.ellipse([4, 4, size - 5, size - 5], fill=tuple(int(v * 0.12) + 20 for v in colour))
    dot = colour if on else dim
    for i in range(-11, 12):
        for j in range(-12, 13):
            a, b = c + (j + (i % 2) / 2) * size / 23, c + i * size / 25.5
            if np.hypot(a - c, b - c) < size * 0.44:
                r = size / 60
                draw.ellipse([a - r, b - r, a + r, b + r], fill=dot)
    return image


def pointer(turn):
    image = Image.new("RGB", (256, 256), (34, 35, 34))
    draw = ImageDraw.Draw(image)
    draw.ellipse([4, 4, 251, 251], fill=(20, 28, 25))
    shape = Image.new("L", (256, 256))
    pen = ImageDraw.Draw(shape)
    pen.polygon([(128, 34), (190, 104), (66, 104)], fill=255)
    pen.rectangle([110, 96, 146, 218], fill=255)
    shape = np.asarray(shape.rotate(-turn))
    for x in range(8, 256, 11):
        for y in range(8, 256, 11):
            if shape[y, x]:
                draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=LENSES["green"])
    return image


def walker(lit):
    image = Image.new("RGB", (128, 288), (26, 27, 26))
    draw = ImageDraw.Draw(image)
    for k, (dark, bright) in enumerate((((52, 24, 24), (255, 60, 46)), ((22, 44, 38), (80, 255, 190)))):
        y, colour = 8 + k * 140, bright if k == lit else dark
        draw.rectangle([8, y, 119, y + 131], fill=tuple(v // 6 for v in colour))
        draw.ellipse([54, y + 12, 74, y + 32], fill=colour)
        draw.rounded_rectangle([48, y + 36, 80, y + 82], 6, fill=colour)
        spread = 4 if k == 0 else 16
        for sign in (-1, 1):
            draw.line([(64 + sign * 6, y + 78), (64 + sign * (6 + spread), y + 122)], fill=colour, width=11)
    return image.resize((128, 256), Image.LANCZOS)


def surface(stock, name, across=1, down=1, size=1024, keep=0.0, gain=1.0):
    a = photo(stock, name, size)
    a = a / a.mean((0, 1)) * keep + a.mean(-1, keepdims=True) / a.mean() * (1 - keep)
    a = np.clip(1 + (a - 1) * gain, 0.2, 2.2)
    picked = np.linspace(0, across, size, endpoint=False) % 1, np.linspace(0, down, size, endpoint=False) % 1
    return a[(picked[1] * size).astype(int)][:, (picked[0] * size).astype(int)]


def birds(size=1024):
    ink = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(ink)
    at = lambda points: [(x * size, y * size) for x, y in points]

    def branch(points, thick):
        points = np.array(points, float)
        t = np.linspace(0, 1, 160)[:, None]
        a, b, c = points
        path = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t**2 * c
        for (x, y), r in zip(path, np.linspace(thick, thick * 0.6, len(path))):
            draw.ellipse(at([(x - r, y - r), (x + r, y + r)]), fill=255)

    def bloom(x, y, r=0.034):
        for k in range(5):
            a = 2 * np.pi * k / 5 - np.pi / 2
            u, v = x + r * np.cos(a), y + r * np.sin(a)
            draw.ellipse(at([(u - r * 0.8, v - r * 0.8), (u + r * 0.8, v + r * 0.8)]), fill=255)

    def bird(x, y, turn, long=0.3):
        body = np.array([(-0.5, -0.16), (-0.42, -0.2), (-0.34, -0.23), (-0.24, -0.2), (-0.1, -0.13), (0.1, -0.08), (0.3, -0.05), (0.55, -0.02), (0.55, 0.05), (0.28, 0.06), (0.12, 0.12), (-0.06, 0.15), (-0.22, 0.08), (-0.31, -0.04), (-0.38, -0.12)])
        draw.polygon(at([(x + turn * u * long, y + v * long) for u, v in body]), fill=255)

    for points, thick in (
        ([(0.06, 1.0), (0.12, 0.6), (0.42, 0.28)], 0.02), ([(0.14, 0.72), (0.05, 0.45), (0.12, 0.1)], 0.014), ([(0.26, 0.44), (0.3, 0.2), (0.24, 0.0)], 0.013),
        ([(0.42, 0.28), (0.6, 0.16), (0.9, 0.2)], 0.013), ([(0.5, 1.0), (0.52, 0.72), (0.96, 0.5)], 0.02), ([(0.6, 0.72), (0.72, 0.42), (0.68, 0.18)], 0.013),
        ([(0.16, 0.62), (0.36, 0.66), (0.54, 0.74)], 0.013), ([(0.74, 0.62), (0.86, 0.8), (1.0, 0.84)], 0.013), ([(0.06, 0.9), (0.24, 0.84), (0.36, 1.0)], 0.012), ([(0.9, 0.2), (0.95, 0.1), (1.0, 0.06)], 0.011),
    ):
        branch(points, thick)
    for spot in ((0.12, 0.12), (0.24, 0.05), (0.06, 0.4), (0.42, 0.26), (0.62, 0.17), (0.9, 0.2), (0.96, 0.5), (0.34, 0.66), (0.9, 0.82), (0.3, 0.88), (0.5, 0.9), (0.05, 0.66)):
        bloom(*spot)
    bird(0.34, 0.5, 1)
    bird(0.74, 0.36, -1, 0.27)
    seen = np.asarray(ink.filter(ImageFilter.GaussianBlur(0.8)), float)
    edge = np.asarray(ink.filter(ImageFilter.GaussianBlur(5)), float) / 255
    tone = (0.78 + 0.26 * edge)[..., None] * [82, 164, 146]
    return Image.fromarray(np.dstack([tone, seen]).clip(0, 255).astype(np.uint8), "RGBA")


def walks(stock, size=1024):
    stone = surface(stock, "brushed_concrete_04", gain=1.0)
    y = np.arange(size)[:, None, None] / size
    joint = np.abs((y * 6 + 0.5) % 1 - 0.5) < 0.012
    paint = surface(stock, "green_metal_rust", size=512, gain=1.4)
    grey = np.asarray(footpath.pavers(np.asarray(Image.open(Path(stock) / "brick_pavement_04" / "Diffuse.jpg").convert("RGB")), np.random.default_rng(85)), float).mean(-1, keepdims=True)
    return {
        "gas_slab": picture(station.slab(surface(stock, "brushed_concrete_04", 4, 4, size=2048, gain=1.1), np.random.default_rng(733))),
        "walk_grey": picture(grey / grey.mean() * np.array([112, 107, 98])),
        "brick_walk": footpath.pavers(np.asarray(Image.open(Path(stock) / "brick_pavement_04" / "Diffuse.jpg").convert("RGB")), np.random.default_rng(81)),
        "walk_brick": footpath.reddened(footpath.pavers(np.asarray(Image.open(Path(stock) / "brick_pavement_04" / "Diffuse.jpg").convert("RGB")), np.random.default_rng(83))),
        "kerb_walk": footpath.kerbstones(np.asarray(Image.open(Path(stock) / "brushed_concrete_04" / "Diffuse.jpg").convert("RGB")), np.random.default_rng(82)),
        "kerb_plain": picture(np.array([92, 87, 78]) * stone),
        "planting": picture(surface(stock, "forest_leaves_04", keep=0.8) * [58, 48, 36]),
        "kerb_stone": picture(np.where(joint, 52.0, np.array([128, 126, 118]) * stone)),
        "pipe_green": picture(np.array([78, 146, 66]) * paint),
        "pipe_sage": picture(np.array([172, 184, 138]) * paint),
        "pipe_sky": picture(np.array([128, 178, 204]) * paint),
        "pipe_navy": picture(np.array([38, 66, 138]) * paint),
        "pipe_teal": picture(np.array([82, 164, 146]) * paint),
        "pipe_mint": picture(np.array([160, 192, 172]) * paint),
        "net_birds": birds(),
        "pipe_forest": picture(np.array([84, 108, 94]) * paint),
        "pipe_white": picture(np.array([204, 206, 202]) * paint),
    }


def rusted(rng, size=2048):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    row = size / 7
    face = np.array([176, 184, 190]) * (0.97 + 0.05 * np.cos(x * 2 * np.pi / 16))[..., None] * (1 + 0.05 * cloud(rng, (size, size), (300, 14)))[..., None]
    face *= np.where(y % row < 5, 0.72, 1.0)[..., None] * np.where((x + size / 8 * (y // row % 2)) % (size / 4) < 4, 0.84, 1.0)[..., None]
    rust = np.zeros((size, size), np.float32)
    for _ in range(170):
        at, seam = int(rng.integers(12, size - 12)), int(rng.integers(0, 7))
        long, wide, deep = int(rng.gamma(2.0, 45) + 12), rng.uniform(1.5, 6), rng.uniform(0.35, 0.95)
        top = int(seam * row)
        rows, cols = np.arange(top, min(top + long, size)), np.arange(max(at - 20, 0), min(at + 20, size))
        run = (rows - top) / long
        rust[np.ix_(rows, cols)] = np.maximum(rust[np.ix_(rows, cols)], deep * (1 - run[:, None]) ** 0.7 * np.exp(-(((cols - at) / (wide * (1 - 0.5 * run[:, None]))) ** 2)))
    face = blend(face, np.array([112, 66, 40]), rust[..., None])
    return picture(blend(face, GRIME, 0.22 * ramp(cloud(rng, (size, size), (260, 10)), 0.4, 2.6)))


def houses(stock, concrete, rng):
    out, shape = {}, (1024, 1024)
    stain = cloud(rng, shape, (220, 12))
    grain, plaster = surface(stock, "concrete_wall_008", gain=0.9), surface(stock, "beige_wall_001", 2, 2, keep=0.4)
    y, x = np.mgrid[0:1024, 0:1024] / 2

    def aged(base, amount=0.3):
        return blend(base, GRIME, 0.55 * amount * ramp(stain, 0.5, 2.6))

    siding = np.array([212, 208, 198]) * grain * np.where(y % 64 < 3, 0.72, 1.0)[..., None]
    out["wall_siding"] = picture(aged(siding, 0.2))
    tile = np.array([168, 160, 146]) * grain * np.where((y % 32 < 2) | ((x + 32 * (y // 32 % 2)) % 64 < 2), 0.8, 1.0)[..., None]
    out["wall_tile"] = picture(aged(tile, 0.25))
    out["wall_concrete"] = picture(aged(np.array([172, 170, 161]) * grain, 0.5))
    bricks = surface(stock, "red_brick_03", 4, 3, keep=0.8)
    out["face_brick"] = picture(surface(stock, "red_brick_03", 2, 2, keep=0.55) * [104, 74, 62])
    out |= crossroads.pictures(picture, grain) | shop.pictures(picture, grain) | station.pictures(picture, grain) | premises.pictures(picture, grain) | plant.pictures(picture, grain) | premium.pictures(picture, grain) | wayside_d.pictures(picture, grain) | wayside_e.pictures(picture, grain) | wayside_g.pictures(picture, grain) | walks(stock) | forecourt.pictures(picture, grain) | dwellings.pictures(picture, grain, bricks) | pavement.pictures(picture, grain)
    rib = np.where(x * 24 / 512 % 1 < 0.1, 0.72, np.where(x * 24 / 512 % 1 > 0.88, 1.06, 1.0))[..., None] * np.where(y < 3, 0.7, 1.0)[..., None]
    out["wall_plank"] = picture(aged(np.array([168, 124, 102]) * grain * rib, 0.25))
    out["trim_white"], out["trim_dark"] = picture(aged(np.array([206, 204, 194]) * grain, 0.35)), picture(aged(np.array([92, 68, 60]) * grain, 0.2))
    out["shop_trim"] = out["trim_white"]
    out["sash_dark"] = Image.new("RGB", (16, 16), (46, 38, 34))
    out["recess"] = picture(blend(np.array([74, 68, 58]) * grain, np.array([34, 30, 26]), ramp(stain, 0.2, 2.2) * 0.8)).crop((0, 0, 256, 1024)).resize((128, 512))
    turn, far = np.meshgrid(np.arange(512) / 512, np.arange(64) / 64)
    out["grille"] = picture((np.where((turn * 28 % 1 < 0.3) | (far * 9 % 1 < 0.3), 104, 34) * np.where(far > 0.86, 1.6, 1.0))[..., None] * np.array([1.0, 1.0, 0.97]))
    out["window_pane"] = sashes(rng)
    out["wall_metal"] = picture(aged(np.array([176, 170, 150]) * grain * np.where(x % 32 < 4, 0.8, 1.0)[..., None], 0.3))
    for name, colour in (("window", (176, 170, 156)), ("brown", (238, 190, 166)), ("brick", (174, 92, 66))):
        face = np.array(colour) * {"brick": bricks, "brown": plaster * rib}.get(name, grain)
        out[f"wall_{name}"] = picture(aged(face, 0.25))
    glass = np.array([[54, 64, 68]]) * (1.25 - np.arange(64)[:, None] / 64 * 200 / 380)
    out["window_glow"] = Image.fromarray(np.repeat(glass[:, None], 16, 1).clip(0, 255).astype(np.uint8))
    ribs = surface(stock, "corrugated_iron_02")
    for name, colour in (("red", (54, 29, 25)), ("brown", (78, 57, 50)), ("grey", (98, 90, 82))):
        out[f"roof_{name}"] = picture(aged(np.array(colour) * ribs, 0.3))
    out["roof_flat"] = picture(aged(np.array([158, 162, 162]) * grain, 0.35))
    out["roof_concrete"] = out["wall_concrete"]
    out["grave"] = picture(aged(np.array([126, 128, 128]) * grain, 0.25))
    panel = np.where((x % 64 < 2) | (y % 128 < 3), 118, 26)[..., None] * np.array([0.9, 1.0, 1.35])
    out["panel"] = picture(panel)
    out["signal"] = picture(np.array([112, 116, 112]) * grain)
    out["signal_white"], out["signal_black"] = picture(aged(np.array([206, 208, 206]) * grain, 0.12)), Image.new("RGB", (16, 16), (20, 21, 22))
    out["bracket"], out["sash_brown"] = picture(aged(np.array([146, 150, 146]) * grain, 0.2)), picture(aged(np.array([92, 54, 40]) * grain, 0.2))
    out |= {f"signal_{name}_{state}": lens(colour, state == "on") for name, colour in LENSES.items() for state in ("on", "off", "flash")}
    out |= {f"signal_{name}_lit": out[f"signal_{name}_on"] for name in LENSES}
    out |= {"signal_arrow_up": pointer(0), "signal_arrow_right": pointer(90)}
    out |= {"walk_stop": walker(0), "walk_go": walker(1), "walk_stop_lit": walker(0), "walk_go_lit": walker(1)}
    return out


def crusted(stock, rng, size=1024):
    grey = surface(stock, "mossy_rock", 2, 2, size=size).mean(-1)
    return 0.55 * (grey.mean() - grey) / grey.std() + 0.45 * cloud(rng, (size, size), 1.5) + 0.5 * cloud(rng, (size, size), 5)


def formwork(stock, rng, size=1024, tall=3.2):
    y, x = np.mgrid[0:size, 0:size] / size * tall
    shape = (size, size)
    base = np.array([128, 125, 114]) * surface(stock, "concrete_wall_008", size=size, gain=0.8)
    base = base * (1 + 0.1 * cloud(rng, shape, (110, 60)))[..., None]
    streak = cloud(rng, shape, (170, 5)) + 0.6 * cloud(rng, shape, (60, 14))
    soot, rough = np.array([30, 31, 27]), crusted(stock, rng)
    base = blend(base, soot, 0.75 * ramp(0.55 * streak + 0.4 * rough + 1.9 * np.exp(-y / 0.45) - 0.5 * np.clip(y - 0.8, 0, 1), 0.1, 1.9))
    base = blend(base, soot, 0.5 * ramp(0.8 * cloud(rng, shape, (46, 30)) + 0.7 * rough, 0.7, 2.0))
    base = blend(base, np.array([134, 132, 122]), 0.3 * ramp(streak, -1.2, -2.6) * ramp(y, 0.3, 1.0))
    base = blend(base, ALGAE * 0.7, 0.5 * ramp(0.7 * cloud(rng, shape, 45) + 0.7 * rough + 1.2 * np.clip(y - 2.2, 0, 1), 0.9, 2.2))
    hole = np.hypot((x % 0.4) - 0.2, ((y - 0.25) % 0.6) - 0.3)
    base = blend(base, np.array([26, 26, 24]), ramp(hole, 0.014, 0.009))
    base = blend(base, base * 1.25, 0.8 * ramp(np.abs(hole - 0.017), 0.005, 0.001))
    seam = np.minimum(np.abs(y - 1.5 - 0.004 * np.sin(x * 9)), 9)
    return picture(blend(base, np.array([44, 44, 40]), 0.8 * ramp(seam, 0.007, 0.002)))


def cribs(stock, rng, wide=2048, tall=1024):
    shape = (tall, wide)
    low = (np.arange(tall)[:, None] % (tall // 2)) / (tall // 2)
    rock = np.tile(surface(stock, "mossy_rock", gain=1.25), (1, 2, 1))
    fine = np.tile(surface(stock, "concrete_wall_008", gain=1.1), (1, 2, 1))
    base = np.array([74, 77, 77]) * rock * (0.7 + 0.3 * fine)
    base = blend(base, np.array([36, 38, 36]), 0.55 * ramp(cloud(rng, shape, (70, 9)) + 1.2 * np.exp(-low / 0.12), 0.3, 2.2))
    base = blend(base, ALGAE * 0.8, 0.5 * ramp(0.8 * cloud(rng, shape, 40) + 0.6 * np.tile(crusted(stock, rng), (1, 2)), 1.0, 2.2))
    leaves = np.tile(photo(stock, "forest_leaves_04"), (1, 2, 1))
    leaves = blend(leaves, leaves.mean(-1, keepdims=True) * np.array([1.06, 0.98, 0.86]), 0.7) * 0.58
    edge = 0.62 + 0.11 * cloud(rng, shape, (40, 90)) + 0.05 * cloud(rng, shape, 7)
    base = base * (1 - 0.45 * ramp(low, edge - 0.12, edge) * (1 - ramp(low, edge, edge + 0.02)))
    face = blend(base, leaves * (0.62 + 0.38 * ramp(low, edge, edge + 0.12)), ramp(low, edge - 0.012, edge + 0.012))
    face = blend(face, leaves, 0.85 * ramp(cloud(rng, shape, 6) + 0.6 * cloud(rng, shape, 30), 2.2, 2.6))
    size = (1024, 512)
    u = np.arange(size[1])[None] / size[1]
    rough = crusted(stock, rng)[:, ::2]
    bar = np.array([86, 88, 82]) * surface(stock, "concrete_wall_008", gain=0.9)[:, ::2]
    bar = blend(bar, np.array([42, 43, 38]), 0.75 * ramp(0.8 * cloud(rng, size, (70, 30)) + 0.4 * cloud(rng, size, (120, 7)) + 0.6 * rough, 0.0, 2.0))
    bar = blend(bar, np.array([98, 78, 44]), 0.45 * ramp(rough + 0.8 * cloud(rng, size, 40), 1.7, 2.8))
    bar = blend(bar, np.array([150, 150, 142]), 0.35 * ramp(cloud(rng, size, (150, 5)) - 0.4 * rough, 1.6, 2.8))
    bar = blend(bar, ALGAE * 0.8, 0.5 * ramp(0.8 * cloud(rng, size, 40) + 0.6 * rough, 1.1, 2.3))
    bar = blend(bar, bar * 1.22, 0.7 * np.maximum(ramp(np.abs(u - 0.26), 0.014, 0.004), ramp(np.abs(u - 0.74), 0.014, 0.004)))
    return {"face_frame": picture(face), "rib_concrete": picture(bar)}


def sashes(rng, size=256):
    y, x = np.mgrid[0:size, 0:size] / size
    room = np.array([40, 46, 48]) * (1.25 - 0.6 * y)[..., None]
    room = blend(room, np.array([96, 90, 78]), 0.35 * ((y > 0.72) & (x > 0.2) & (x < 0.7))[..., None])
    out = Image.new("RGB", (4 * size, 2 * size))
    for k, (colour, low, high) in enumerate(((None, 0, 0), ((178, 178, 170), 0, 1), (None, 0, 0), ((178, 178, 170), 0, 0.42), ((178, 178, 170), 0.55, 1), ((156, 136, 108), 0, 1), ("blind", 0, 1), ((150, 152, 146), 0, 1))):
        face = room.copy()
        if colour == "blind":
            face = np.array([164, 164, 156]) * np.where(y * 26 % 1 < 0.24, 0.55, 1.0)[..., None]
        elif colour:
            folds = 1 + 0.13 * np.sin(x * rng.uniform(50, 80) + 2 * np.sin(x * 9 + k)) - 0.12 * y
            face = np.where(((x >= low) & (x <= high))[..., None], np.array(colour) * folds[..., None], face)
        face = face * np.where(y < 0.07, 0.55, 0.86)[..., None] + np.array([10, 14, 18]) * (1 - y)[..., None]
        out.paste(picture(face), (size * (k % 4), size * (k // 4)))
    return out


def prefab(stock, rng):
    shape = (512, 256)
    grain, stain = surface(stock, "concrete_wall_008", size=512, gain=0.4)[:, :256], cloud(rng, shape, (90, 8))
    y, x = np.mgrid[0:512, 0:256]
    seam = (x < 7) | (x > 248)
    face = np.array([168, 169, 165]) * grain * np.where(seam, 0.55, np.where((x > 248 - 5) | (x < 12), 1.08, 1.0) * np.where(x % 32 < 3, 0.93, 1.0))[..., None]
    out = {"prefab": picture(blend(face, GRIME, 0.35 * ramp(stain + 1.6 * np.clip(y / 512 - 0.8, 0, 1) * 5, 0.8, 3.0)))}
    out["paint_blue"] = picture(np.array([24, 62, 132]) * grain)
    window = Image.new("RGB", (512, 320), (146, 148, 148))
    draw = ImageDraw.Draw(window)
    for left, tint in ((16, 1.0), (262, 0.88)):
        for row in range(288):
            shade = (0.75 if row < 10 else 1.15 - row / 900) * tint
            draw.line([(left, 16 + row), (left + 234, 16 + row)], fill=tuple(int(v * shade) for v in (118, 122, 122)))
        draw.rectangle([left, 16, left + 234, 304], outline=(92, 94, 94), width=5)
    draw.rectangle([250, 10, 262, 310], fill=(128, 130, 130))
    draw.rectangle([0, 0, 511, 319], outline=(84, 86, 86), width=6)
    out["prefab_window"] = window.resize((512, 256), Image.LANCZOS)
    door = Image.new("RGB", (256, 512), (138, 140, 138))
    draw = ImageDraw.Draw(door)
    draw.rectangle([0, 0, 255, 511], outline=(78, 80, 80), width=10)
    draw.rectangle([44, 50, 212, 250], fill=(72, 80, 82), outline=(96, 98, 98), width=6)
    draw.rectangle([204, 280, 232, 296], fill=(60, 60, 58))
    out["prefab_door"] = door
    return out


BOUGH = ((0.4, 0.47, 0.36), (0.42, 0.47, 0.34), (0.47, 0.52, 0.36), (0.44, 0.46, 0.33))
SHRUB = ((0.42, 0.5, 0.4), (0.4, 0.45, 0.33), (0.47, 0.51, 0.37), (0.45, 0.47, 0.34))


def shrub_sheet(branches):
    out = Image.new("RGBA", (1024 * len(SHRUB), 2048))
    for k, tint in enumerate(SHRUB):
        for row, name, box in ((0, "clump", (0, 300, 1024, 1024)), (1, "sprig", (100, 200, 924, 1024))):
            plant = Image.open(Path(branches) / f"{name}_{k}.png").convert("RGBA").crop(box).resize((1024, 1024), Image.LANCZOS)
            out.paste(toned(plant, tint, 1.1), (1024 * k, 1024 * row))
    return out


def creepers(branches):
    out = Image.new("RGBA", (2048, 2048))
    for k, tint in enumerate(SHRUB):
        out.paste(toned(Image.open(Path(branches) / f"patch_{k}.png").convert("RGBA"), np.array(tint) * 1.2, 1.1), (1024 * (k % 2), 1024 * (k // 2)))
    return out


def quiet(image, floor=26.0, keep=0.62, hue=(0.96, 1.24, 0.62)):
    a = np.asarray(image.convert("RGBA"), float)
    solid = (a[..., 3] > 100).astype(float)
    share = np.maximum(gaussian_filter(solid, 1.6), 1e-3)[..., None]
    even = gaussian_filter(a[..., :3] * solid[..., None], (1.6, 1.6, 0)) / share
    calm = np.median([np.roll(a[..., :3], (y, x), (0, 1)) * np.roll(solid, (y, x), (0, 1))[..., None] + even * (1 - np.roll(solid, (y, x), (0, 1))[..., None]) for y in (-1, 0, 1) for x in (-1, 0, 1)], axis=0)
    calm = 0.6 * calm + 0.4 * even
    light = calm.mean(-1, keepdims=True)
    own = even / np.maximum(even.mean(-1, keepdims=True), 1.0)
    dark = np.clip(1 - light / 40, 0, 1)
    colour = (own * (1 - dark) + np.array(hue) * dark) * (floor + keep * light)
    return Image.fromarray(np.dstack([np.clip(colour, 0, 255), a[..., 3]]).astype(np.uint8), "RGBA")


def foliage_sheets(cache):
    branches, stock = Path(cache) / "branches", Path(cache) / "cc0"
    needles, leaves = Image.new("RGBA", (2048, 1024)), Image.new("RGBA", (2048, 2048))
    for k, name in enumerate(("cedar_a", "cedar_b")):
        needles.paste(Image.open(branches / f"{name}.png").convert("RGBA"), (1024 * k, 0))
    for k, tint in enumerate(BOUGH):
        leaves.paste(toned(Image.open(branches / f"bough_{k}.png").convert("RGBA"), tint, 1.1), (1024 * (k % 2), 1024 * (k // 2)))
    out = {"conifer": toned(needles, (0.92, 0.96, 0.7)), "leafy": leaves}
    for name, source, tint in (("bark_conifer", "japanese_cedar_bark", (0.76, 0.86, 1.0)), ("bark_leafy", "jolcham_oak_bark_01", (0.78, 0.8, 0.84))):
        bark = Image.open(stock / source / "Diffuse.jpg").convert("RGB").resize((512, 1024), Image.LANCZOS)
        out[name] = toned(bark, tint)
    return out


def stand(conifers, leaves, size=(2048, 512), count=46, seed=61):
    rng = np.random.default_rng(seed)
    wide, high = size
    out = Image.new("RGBA", size)
    cell = conifers.width // 4
    order = np.linspace(0, 1, count)
    for k, near in enumerate(order):
        sheet = conifers if rng.random() < 0.7 else leaves
        pick = int(rng.integers(0, 4))
        tree = sheet.crop((cell * pick, 0, cell * (pick + 1), sheet.height))
        tall = int(high * rng.uniform(0.72, 0.98) * (1.0 - 0.22 * near))
        tree = tree.resize((int(tall * (0.36 if sheet is conifers else 0.6)), int(tall * 1.35)), Image.LANCZOS).crop((0, 0, int(tall * (0.36 if sheet is conifers else 0.6)), tall))
        tree = toned(tree, rng.uniform(0.86, 1.14) * (0.8 + 0.25 * near) * np.array([1.0, 1.0, 1.0]))
        x = int((k * 0.618034 % 1) * wide)
        for shift in (0, -wide):
            out.alpha_composite(tree, (max(x + shift, 0), high - tall), (max(-(x + shift), 0), 0)) if x + shift + tree.width > 0 else None
    return out


def speckled(stock):
    face = plain_road(stock).mean(-1, keepdims=True)
    return face / face.mean()


def tarred(speck, rng):
    shape = speck.shape[:2]
    face = np.array([66, 65, 61]) * (0.45 + 0.55 * speck) * (1 + 0.035 * np.clip(cloud(rng, shape, 60), -2, 2) + 0.03 * np.clip(cloud(rng, shape, 9), -2, 2))[..., None]
    return picture(blend(face, np.array([74, 66, 48]), 0.2 * ramp(cloud(rng, shape, 5), 1.6, 2.6)))


def rained(stock, rng, tint=(116, 113, 105), wet=1.0):
    face = photo(stock, "concrete_wall_006")
    shape, dull = face.shape[:2], face.mean(-1, keepdims=True)
    face = (dull + (face - dull) * 0.45) / dull.mean() * np.array(tint)
    down = (np.arange(shape[0])[:, None] + 0.5) / shape[0] * AGED
    runs = np.clip(cloud(rng, shape, (150, 5)), -2, 2)
    damp = np.exp(-down / 0.16) * 0.75 + np.exp(-down / 0.55) * 0.35 * np.clip(0.6 + 0.6 * runs, 0, 1.6)
    face = blend(face, np.array([52, 50, 43]), wet * np.clip(damp, 0, 0.85)[..., None])
    moss = np.exp(-down / 0.12) * np.clip(cloud(rng, shape, 28) + 0.8 * cloud(rng, shape, 5) + 0.1, 0, 1)
    return picture(blend(face, np.array([72, 82, 40]), 0.75 * wet * moss[..., None]))


def pictures(cache):
    cache = Path(cache)
    stock, branches = cache / "cc0", cache / "branches"
    rng = np.random.default_rng(7)
    shape = (512, 512)
    out = {name: detail(stock, *row) for name, row in DETAILS.items()}
    sound = plain_road(stock)
    warm = photo(stock, "asphalt_02").mean((0, 1))
    out["lane"] = picture(sound * (warm / warm.mean() * 0.3 + 0.7) * 0.16 * 255)
    out["walk_tar"] = tarred(speckled(stock), np.random.default_rng(313))
    out["gravel"] = gravel(rng)
    out["soil"], out["yard_concrete"] = soil(stock, np.random.default_rng(311)), yard_concrete(stock, np.random.default_rng(312))
    out["slat_brown"] = picture(np.clip(photo(stock, "asphalt_02").mean(-1, keepdims=True) / photo(stock, "asphalt_02").mean() * 0.25 + 0.75, 0, 2) * [104, 72, 50])
    speck = photo(stock, "asphalt_02").mean(-1, keepdims=True) / photo(stock, "asphalt_02").mean()
    own = np.random.default_rng(71)
    out["beam_white"] = picture(blend(np.array([206, 208, 204]) * (0.94 + 0.06 * speck), np.array([128, 122, 104]), 0.3 * ramp(cloud(own, speck.shape[:2], (60, 14)), 0.9, 2.6)))
    for name, tone, stain in (("case_white", (214, 217, 220), (150, 150, 144)), ("pole_cream", (196, 190, 172), (132, 124, 106))):
        out[name] = picture(blend(np.array(tone) * (0.96 + 0.04 * speck), np.array(stain), 0.22 * ramp(cloud(own, speck.shape[:2], (90, 10)), 1.0, 2.8)))
    out["band_orange"] = picture(np.array([226, 116, 34]) * (0.9 + 0.1 * speck))
    out["sill_rust"] = picture(blend(np.array([112, 54, 42]) * (0.8 + 0.2 * speck), np.array([66, 40, 34]), 0.55 * ramp(cloud(own, speck.shape[:2], 45), 0.2, 1.8)))
    out["road_green"] = picture(sound.mean(-1, keepdims=True) * [58, 70, 59])
    out["road_pale"] = picture(sound.mean(-1, keepdims=True) * 0.6 * [67, 64, 56] + 0.4 * np.array([67, 64, 56]))
    lemon = 0.32 * ramp(cloud(own, speck.shape[:2], 5) + 0.8 * cloud(own, speck.shape[:2], 40), 0.4, 1.9)
    out["road_lemon"] = picture(blend(np.array([182, 173, 126]) * (0.72 + 0.28 * speck), np.array([92, 88, 78]), lemon))
    out["bolt"] = picture(blend(np.array([88, 84, 78]) * speck, np.array([74, 44, 30]), 0.6 * ramp(cloud(own, speck.shape[:2], 60), 0.0, 1.5)))
    ribbed = np.abs(((np.arange(speck.shape[1]) + 0.5) / speck.shape[1] * 20) % 1 - 0.5)[None, :, None]
    streak = 0.35 * ramp(cloud(own, speck.shape[:2], (130, 5)), 0.5, 2.6)
    out["panel_white"] = picture(blend(np.array([168, 170, 168]) * (0.97 + 0.03 * speck) * np.where(ribbed < 0.06, 0.72, np.where(ribbed < 0.12, 1.08, 1.0)), np.array([112, 106, 92]), streak))
    out["road_worn"] = picture(sound.mean(-1, keepdims=True) * [50, 44, 41])
    out["road_red"] = picture(sound.mean(-1, keepdims=True) * [67, 35, 32])
    out |= asphalt(stock) | metalpaint.pictures() | signs(cache / "fonts" / "ZenMaruGothic-Bold.ttf")
    out["ground_nm"] = picture(photo(stock, "forest_leaves_04", 1024, "nor_dx"))
    out["far"] = detail(stock, "leafy_grass", 1.0, 0.2, (0.7, 0.92, 0.6))
    concrete = photo(stock, "concrete_wall_006")
    out["wall_aged"] = rained(stock, np.random.default_rng(83))
    out["face_salmon"] = rained(stock, np.random.default_rng(85), (196, 148, 126), 0.4)
    out["face_white"] = rained(stock, np.random.default_rng(86), (204, 201, 193), 0.45)
    grey = concrete.mean(-1, keepdims=True)
    out |= houses(stock, concrete, rng)
    out["pole"] = picture((grey + (concrete - grey) * 0.2) / concrete.mean() * 128)
    tone = photo(stock, "box_profile_metal_sheet").mean(-1, keepdims=True)
    out["wall_works"] = rusted(np.random.default_rng(71))
    out["sheet"] = picture(blend(np.array([176, 178, 174]) * tone / tone.mean(), GRIME, 0.3 * ramp(cloud(rng, (1024, 1024), (90, 5)), 0.8, 2.6)))
    grain = 0.35 + 0.65 * grey / grey.mean()
    out |= gutters(grain, rng) | {"face_stone": stones(grain, rng, stock=stock), "face_boulder": rocks(stock, rng), "face_cobble": river(stock), "water": stream(np.random.default_rng(47)), "manhole": cover(rng)}
    out["face_dark"] = picture(np.asarray(stones(grain, np.random.default_rng(84), stock=stock)).astype(float) * [0.5, 0.49, 0.5])
    out["face_concrete"] = picture(blend(np.array([150, 148, 140]) * grain, np.array([96, 92, 70]), 0.35 * ramp(cloud(rng, (1024, 1024), 60), 0.4, 1.8)))
    out["face_mortar"] = picture(blend(np.array([92, 88, 77]) * grain, np.array([60, 56, 38]), 0.7 * ramp(cloud(rng, (1024, 1024), 70), 0.2, 1.8)))
    lumps = surface(stock, "mossy_rock", 2, 2, gain=1.1)
    crag = surface(stock, "mossy_rock", gain=1.3)
    out["crag"] = picture(blend(np.array([112, 108, 98]) * crag, np.array([58, 66, 40]), 0.5 * ramp(cloud(np.random.default_rng(83), (1024, 1024), 90), 0.5, 1.9)))
    out["face_black"] = picture(blend(np.array([62, 62, 58]) * lumps, np.array([40, 42, 32]), 0.5 * ramp(cloud(rng, (1024, 1024), (90, 20)), 0.2, 1.8)))
    out |= cribs(stock, np.random.default_rng(61)) | {"wall_post": formwork(stock, np.random.default_rng(62))}
    out["flag"] = Image.new("RGB", (16, 16), (214, 46, 30))
    link = model_photo(stock, "modular_chainlink_fence", "wire")
    seen = np.clip((link.max(-1) - 14) / 26, 0, 1) * 255
    out["net"] = Image.fromarray(np.dstack([np.clip(link * [0.62, 0.86, 0.68], 0, 255), seen]).astype(np.uint8), "RGBA")
    bracket = model_photo(stock, "modular_chainlink_fence", "posts")
    coat = np.asarray(Image.fromarray(bracket[660:980, 20:480].astype(np.uint8)).resize(shape[::-1], Image.LANCZOS)).astype(float).mean(-1, keepdims=True)
    green = np.array([46, 100, 74]) * coat / coat.mean()
    out["fence_parts"] = picture(bracket.mean(-1, keepdims=True) / 150 * [66, 118, 92])
    cloth = model_photo(stock, "covered_car", "")
    out["car_cover"] = picture(cloth * 1.25)
    out["car_cover_silver"] = picture(cloth.mean(-1, keepdims=True) / 52 * [158, 162, 166])
    out["pole_parts"] = picture(model_photo(stock, "modular_electricity_poles", "pieces") * 0.82)
    out["fence"] = picture(blend(green, RUST, 0.7 * ramp(cloud(rng, shape, 8) + 0.6 * cloud(rng, shape, 2), 1.9, 3.0)))
    zinc = np.array([142, 145, 142]) * (1 + 0.05 * cloud(rng, shape, 12) + 0.03 * cloud(rng, shape, 2))[..., None]
    zinc = blend(zinc, GRIME, 0.35 * ramp(cloud(rng, shape, (40, 5)), 0.6, 2.4))
    out["steel"] = picture(blend(zinc, ALGAE, 0.15 * ramp(cloud(rng, shape, 30), 1.0, 2.2)))
    out["wire"] = Image.new("RGB", (16, 16), (22, 22, 24))
    out["lamp_glow"] = Image.new("RGB", (16, 16), (236, 240, 246))
    out |= fx.pictures()
    out["hedge"], out["spray"] = foliage(branches), sprays(branches)
    out["spray_fresh"] = toned(out["spray"], FRESH)
    out["spray_gold"], out["spray_dark"] = toned(out["spray"], (1.5, 1.28, 0.6)), toned(out["spray"], (0.72, 0.74, 0.66))
    out["azalea"], out["spray_azalea"] = (toned(out[name], AZALEA) for name in ("hedge", "spray"))
    out |= prefab(stock, rng)
    out |= foliage_sheets(cache)
    out["shrub"], out["creeper"] = shrub_sheet(branches), creepers(branches)
    for name in ("far_conifer", "far_leafy"):
        out[name] = Image.open(branches / f"{name}.png").convert("RGBA")
    out["far_conifer"] = quiet(out["far_conifer"])
    out["far_leafy"] = quiet(out["far_leafy"], 18.0, 0.95, (0.98, 1.22, 0.7))
    out["far_stand"] = stand(out["far_conifer"], out["far_leafy"])
    out["tuft"] = toned(Image.open(branches / "grass.png").convert("RGBA"), (0.7, 0.87, 0.58), 1.1)
    out["white"], out["yellow"] = paint_line((214, 214, 206), 3), paint_line((206, 124, 44), 4)
    out["yellow_deep"] = paint_line((206, 92, 30), 4)
    return out
