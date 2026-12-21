import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from . import hardware

RUST = np.array([104, 62, 38])
DARK_RUST = np.array([62, 40, 28])
ALGAE = np.array([70, 80, 50])
GRIME = np.array([58, 58, 50])
ZINC = np.array([156, 158, 154])
WHITE = np.array([226, 226, 218])
ORANGE = np.array([208, 88, 24])


def cloud(rng, shape, scale):
    f = gaussian_filter(rng.standard_normal(shape), scale, mode="wrap")
    return f / f.std()


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return (t * t * (3 - 2 * t))[..., None]


def blend(base, colour, weight):
    return base * (1 - weight) + np.asarray(colour) * weight


def picture(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def beam_rows(high):
    v = (np.arange(high) + 0.5) / (2 * high)
    f = np.clip((v - hardware.BEAM_BAND[0]) / (hardware.BEAM_BAND[1] - hardware.BEAM_BAND[0]), 0, 1)
    fine = hardware.section(16)
    drop = np.interp(f, hardware.across(fine[:, 0]), fine[:, 0])
    return drop, np.interp(drop, fine[:, 0], fine[:, 1])


def rusty(base, rng, field, low, high, strength=0.85):
    fine = 1 + 0.18 * cloud(rng, field.shape, 1.2)[..., None]
    out = blend(base, RUST * 1.15, 0.3 * ramp(field, low - 0.9, low))
    out = blend(out, RUST * fine, strength * ramp(field, low, high))
    return blend(out, DARK_RUST * fine, 0.7 * ramp(field, high, high + 0.9))


def bolt(out, x, y, radius, rng):
    high, wide = out.shape[:2]
    yy, xx = np.mgrid[-radius - 3 : radius + 4, -radius - 3 : radius + 4]
    d = np.hypot(xx, yy)
    rows, cols = np.clip(y + yy, 0, high - 1), (x + xx) % wide
    shadow = 0.5 * np.clip(1 - np.hypot(xx - 1, yy - 2) / (radius + 2.5), 0, 1)[..., None] ** 0.5
    out[rows, cols] = out[rows, cols] * (1 - shadow * (d > radius - 0.5)[..., None])
    head = np.clip(radius + 0.5 - d, 0, 1)[..., None]
    lit = 0.78 + 0.3 * np.clip(1 - np.hypot(xx + radius * 0.3, yy + radius * 0.35) / radius, 0, 1) - 0.2 * np.clip(d / radius - 0.6, 0, 1)
    out[rows, cols] = blend(out[rows, cols], blend(ZINC * lit[..., None], RUST, rng.uniform(0.15, 0.55)), head)
    long = int(rng.uniform(4, 10) * radius)
    run = np.arange(long)
    fade = (0.45 * rng.uniform(0.3, 1.0) * (1 - run / long) ** 1.5)[:, None, None]
    across = np.exp(-((np.arange(-radius, radius + 1) / (radius * 0.55)) ** 2))[None, :, None]
    rows = np.clip(y + radius + run, 0, high - 1)[:, None]
    cols = (x + np.arange(-radius, radius + 1))[None] % wide
    out[rows, cols] = blend(out[rows, cols], RUST, fade * across)


def beam_band(rng, high=256, wide=2048):
    shape = (high, wide)
    drop, out = beam_rows(high)
    depth = (out / hardware.BEAM_DEEP)[:, None]
    down = (drop / hardware.BEAM_HIGH)[:, None]
    slope = np.clip(np.gradient(out) / np.maximum(np.gradient(drop), 1e-5), -1.5, 1.5)[:, None]
    face = 0.74 + 0.26 * depth**0.7 + 0.07 * np.clip(slope, 0, 1) - 0.1 * np.clip(-slope, 0, 1)
    mottle = 0.03 * cloud(rng, shape, 1.0) + 0.045 * cloud(rng, shape, (6, 14)) + 0.05 * cloud(rng, shape, (40, 160))
    a = ZINC * (face * (1 + mottle))[..., None]
    a = blend(a, np.array([196, 198, 194]), 0.35 * ramp(cloud(rng, shape, (10, 30)) + 0.5 * cloud(rng, shape, 3), 0.8, 2.4))
    streak = 0.3 * ramp(cloud(rng, shape, (70, 1.6)) + 0.5 * cloud(rng, shape, (12, 30)) + 0.4 * down, 1.2, 3.0)
    a = blend(a, GRIME, streak)
    pooled = 0.45 * ramp(cloud(rng, shape, (3, 60)) * 0.6 + 1.5 * (1 - depth) + 0.4 * np.clip(slope, 0, 1), 1.2, 2.6)
    a = blend(a, GRIME * 1.1, pooled)
    green = 0.5 * ramp(cloud(rng, shape, (8, 70)) * 0.9 + cloud(rng, shape, 2.5) * 0.3 + 0.9 * down + 0.6 * np.clip(slope, 0, 1), 1.7, 2.9)
    a = blend(a, ALGAE, green)
    edge = np.exp(-np.minimum(drop, hardware.BEAM_HIGH - drop) / 0.01)[:, None]
    a = rusty(a, rng, cloud(rng, shape, (9, 14)) + 0.7 * cloud(rng, shape, 2.5) + 1.2 * edge, 2.3, 3.1)
    x = np.arange(wide)
    near = np.minimum(x, wide - x)[None]
    lap = (x[None] < 0.3 / hardware.SPLICE * wide) * np.ones((high, 1))
    a = a * (1 - 0.07 * lap)[..., None]
    for column, tone in ((0, 0.75), (int(0.3 / hardware.SPLICE * wide), 0.35)):
        a = a * (1 - tone * np.exp(-(((x - column) / 1.5) ** 2)))[None, :, None]
        a = a * (1 + 0.5 * tone * np.exp(-(((x - column - 3) / 1.5) ** 2)))[None, :, None]
    a = rusty(a, rng, cloud(rng, shape, (30, 3)) + 0.5 * cloud(rng, shape, 2) - near / 30, 0.6, 1.8, 0.5)
    for d in (0.03, 0.12, 0.23, 0.32):
        y = int(np.argmin(abs(drop - d)))
        for c in (0.06, 0.2):
            bolt(a, int(c / hardware.SPLICE * wide), y, 7, rng)
    middle = int(np.argmin(abs(drop - hardware.BEAM_HIGH / 2)))
    for c in (0, wide // 2):
        bolt(a, c, middle, 3, rng)
    a[high - 9 :] = ZINC * 0.8
    return a


def post_tile(rng, high=256, wide=512):
    shape = (high, wide)
    v = 0.5 + (np.arange(high) + 0.5) / (2 * high)
    top, ground = hardware.POST_BAND
    t = ((v - top) / (ground - top))[:, None]
    a = WHITE * (1 + 0.025 * cloud(rng, shape, (3, 12)) - 0.06 * np.clip(t, 0, 1))[..., None]
    a = blend(a, GRIME + 50, 0.35 * ramp(cloud(rng, shape, (50, 5)) + 0.4 * cloud(rng, shape, (6, 30)) + 0.6 * t, 1.0, 2.8))
    chips = cloud(rng, shape, (5, 18)) + 0.7 * cloud(rng, shape, (1.5, 5))
    a = rusty(a, rng, chips + 2.8 * (t - 0.72) + 1.0 * np.exp(-((t / 0.05) ** 2)), 1.7, 2.6)
    a = blend(a, ALGAE, 0.5 * ramp(cloud(rng, shape, (10, 50)) + 3.0 * (t - 0.8), 0.8, 2.2))
    a = blend(a, DARK_RUST, ramp(t, 1.0, 1.06))
    a[:14] = ZINC * 0.8
    return a


def rail_atlas(seed=5):
    rng = np.random.default_rng(seed)
    return picture(np.vstack([beam_band(rng), np.hstack([post_tile(rng) for _ in range(4)])]))


def orange_paint(seed=31, size=256):
    rng = np.random.default_rng(seed)
    shape = (size, size)
    a = ORANGE * (1 + 0.04 * cloud(rng, shape, (20, 8)) + 0.02 * cloud(rng, shape, 1.5))[..., None]
    a = blend(a, np.array([226, 150, 96]), 0.3 * ramp(cloud(rng, shape, 30), 0.3, 2.0))
    a = blend(a, GRIME, 0.3 * ramp(cloud(rng, shape, (50, 3)) + 0.4 * cloud(rng, shape, 12), 1.1, 2.6))
    return picture(blend(a, RUST, 0.6 * ramp(cloud(rng, shape, 5) + 0.6 * cloud(rng, shape, 1.5), 2.2, 3.0)))


def mirror_glass(seed=37, size=256):
    rng = np.random.default_rng(seed)
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * 2 - 1
    r = np.hypot(x, y)
    sky = ramp(-y - 0.25 * x * x, -0.35, 0.25)
    a = blend(np.array([92, 102, 94]) * np.ones((size, size, 3)), np.array([186, 200, 210]), sky)
    a = blend(a, np.array([70, 76, 72]), 0.5 * ramp(-abs(y + 0.1 + 0.2 * x * x), -0.12, 0.0))
    a = a * (1 - 0.25 * ramp(r, 0.55, 1.0))
    a = blend(a, GRIME + 30, 0.35 * ramp(cloud(rng, (size, size), (30, 3)) + 1.5 * r, 1.6, 3.2))
    return picture(blend(a, GRIME, 0.6 * ramp(r, 0.93, 1.0)))


def chain_link(seed=41, size=1024, count=16, wire=4.6):
    rng = np.random.default_rng(seed)
    big = size * 2
    step = big // count
    mask, shine = Image.new("L", (big, big), 0), Image.new("L", (big, big), 0)
    for image, wide, tone in ((mask, wire * 2, 255), (shine, wire * 0.7, 255)):
        draw = ImageDraw.Draw(image)
        for c in range(-big, big * 2, step):
            draw.line([(c, 0), (c + big, big)], fill=tone, width=round(wide))
            draw.line([(c, big), (c + big, 0)], fill=tone, width=round(wide))
    alpha = np.asarray(mask.resize((size, size), Image.BOX)).astype(float)
    light = np.asarray(shine.resize((size, size), Image.BOX)).astype(float)[..., None] / 255
    shape = (size, size)
    a = ZINC * (0.62 + 0.3 * light) * (1 + 0.08 * cloud(rng, shape, 20))[..., None]
    a = blend(a, RUST, 0.7 * ramp(cloud(rng, shape, 40) + 0.5 * cloud(rng, shape, 6), 0.9, 2.2))
    a = blend(a, ALGAE * 0.8, 0.4 * ramp(cloud(rng, shape, 50), 1.0, 2.2))
    return Image.fromarray(np.dstack([np.clip(a, 0, 255), alpha]).astype(np.uint8), "RGBA")


def pictures():
    return {"rail": rail_atlas(), "orange": orange_paint(), "mirror": mirror_glass()}
