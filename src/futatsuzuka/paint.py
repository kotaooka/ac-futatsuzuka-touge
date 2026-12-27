from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

EXTENT = 102.4
STRIDE = 96.0
MARGIN = (EXTENT - STRIDE) / 2


@lru_cache(maxsize=32)
def swatch(seed):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal((1024, 1024)).astype(np.float32), 4, mode="wrap")
    return f / f.std()


def noise(east, north, size, seed):
    k = 4 / size
    turn = 0.3 + seed
    x = (east * np.cos(turn) - north * np.sin(turn)) * k
    y = (east * np.sin(turn) + north * np.cos(turn)) * k
    return map_coordinates(swatch(seed), [np.mod(y, 1024), np.mod(x, 1024)], order=1, mode="grid-wrap").astype(np.float32)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def weeds(east, north):
    east, north = np.asarray(east, float), np.asarray(north, float)
    return smooth(noise(east, north, 1.3, 21) + 0.7 * noise(east, north, 5.0, 22), -0.3, 0.9)


class Field:
    def __init__(self, road, dem, lines, rows, shapes):
        self.road, self.dem, self.rows, self.shapes = road, dem, rows, shapes
        self.lines = {name: self.offsets(lines[name]) for name in ("centre", "left")}
        self.tree = cKDTree(road.centre)
        t = np.gradient(road.centre, axis=0)
        self.t = t / np.linalg.norm(t, axis=1, keepdims=True)

    def offsets(self, line):
        _, i = cKDTree(line).query(self.road.centre)
        across = self.road.left - self.road.right
        return ((line[i] - self.road.centre) * across).sum(1) / np.linalg.norm(across, axis=1)

    def at(self, east, north):
        p = np.stack([east.ravel(), north.ravel()], 1)
        _, i = self.tree.query(p)
        d = p - self.road.centre[i]
        along = (d * self.t[i]).sum(1)
        off = self.t[i, 0] * d[:, 1] - self.t[i, 1] * d[:, 0]
        shape = east.shape
        return (self.road.s[i] + along).reshape(shape), off.reshape(shape), (self.road.width[i] / 2).reshape(shape)

    def slope(self, east, north, step=0.75):
        z = self.dem.sample
        gx = (z(east + step, north) - z(east - step, north)) / (2 * step)
        gy = (z(east, north + step) - z(east, north - step)) / (2 * step)
        return np.nan_to_num(np.hypot(gx, gy))


def tile_keys(points):
    return np.floor(np.asarray(points)[:, :2] / STRIDE).astype(int)


def tile_uv(points, key):
    u = (points[:, 0] - key[0] * STRIDE + MARGIN) / EXTENT
    v = 1 - (points[:, 1] - key[1] * STRIDE + MARGIN) / EXTENT
    return np.c_[u, v]


def grids(key, n):
    c = (np.arange(n) + 0.5) / n * EXTENT - MARGIN
    return np.meshgrid(key[0] * STRIDE + c, key[1] * STRIDE + STRIDE - c)


def crack_lines(s, off, east, north):
    warp = noise(east, north, 0.7, 11) * 0.10 + noise(east, north, 0.2, 12) * 0.03
    out = np.zeros(s.shape, np.float32)
    for centre, gain in ((0.05, 1.0), (1.35, 0.6), (-1.3, 0.6)):
        wander = 0.22 * np.sin(s / 7.3 + centre * 9) + 0.12 * np.sin(s / 2.9 + centre * 4)
        out = np.maximum(out, gain * np.exp(-(((off - centre - wander + warp) / 0.022) ** 2)))
    broken = smooth(noise(east, north, 2.2, 13), -0.1, 0.9)
    return out * broken * smooth(noise(east, north, 9.0, 15), 0.2, 1.2)


def band(x, low, high, soft):
    return smooth(x, low - soft, low + soft) * smooth(x, high + soft, high - soft)


def inside(shapes, key, pixels):
    image = Image.new("L", (pixels, pixels))
    draw = ImageDraw.Draw(image)
    corner = np.array(key) * STRIDE - MARGIN
    for shape in shapes:
        p = (np.asarray(shape) - corner) / EXTENT * pixels
        draw.polygon([(x, pixels - y) for x, y in p], fill=255)
    return np.asarray(image) > 0


def repairs(field, s, off, half, rough):
    red, cover, patch, seam = (np.zeros(s.shape, np.float32) for _ in range(4))
    centre, left = (np.interp(s, field.road.s, field.lines[name]) for name in ("centre", "left"))
    for kind, start, end, knots in field.rows:
        if kind in ("red", "red_cut"):
            lane = band(s, start, end, 0.06) * band(off, centre + 0.1, left - 0.08, 0.03)
            red = np.maximum(red, lane)
            if kind == "red":
                cover = np.maximum(cover, lane)
            continue
        if kind == "across":
            x, wide, along = s - start, 0.4, band(off, -half, half, 0.05)
        else:
            x, wide, along = off - PchipInterpolator(*np.array(knots).T)(np.clip(s, start, end)), 0.45, band(s, start, end, 0.05)
        x = x + 0.005 * rough
        patch = np.maximum(patch, band(x, -wide, wide, 0.02) * along)
        seam = np.maximum(seam, np.exp(-(((np.abs(x) - wide) / 0.016) ** 2)) * along)
    return red, patch * (1 - cover), seam * (1 - cover)


def paint(field, key, pixels=2048, coarse=256):
    e, n = grids(key, coarse)
    s, off, half = field.at(e, n)
    slope = field.slope(e, n)
    k = pixels // coarse

    def fine(a, order=1):
        y = (np.arange(pixels) + 0.5) / k - 0.5
        return map_coordinates(a, np.meshgrid(y, y, indexing="ij"), order=order, mode="nearest").astype(np.float32)

    jump = np.maximum(np.abs(np.diff(s, axis=0, append=s[-1:])), np.abs(np.diff(s, axis=1, append=s[:, -1:]))) > 6
    s, off, half, slope = fine(s), fine(off), fine(half), fine(slope)
    trusted = 1 - np.clip(fine(jump.astype(float)) * 3, 0, 1)
    east, north = grids(key, pixels)
    big, mid, small, grain = (noise(east, north, m, i) for i, m in enumerate((4.5, 1.1, 0.25, 0.06)))
    gap = np.abs(off) - half
    yard = inside(field.shapes, key, pixels) & (gap > -0.2)
    gap = np.where(yard, -2.5, gap)

    litter = smooth(-gap + 0.10 * mid + 0.06 * small, 0.5, 0.0)
    litter = 0.45 * litter * ~yard
    moss = 0.3 * smooth(-gap + 0.08 * mid + 0.05 * small, 0.24, 0.0) * (0.45 + 0.55 * smooth(big, -0.6, 1.3)) * ~yard
    lane = np.abs(np.abs(off) - 0.5 * half)
    wheel = np.exp(-(((lane - 0.75) / 0.33) ** 2)) * ~yard
    middle = 0.3 * np.exp(-((off / 0.3) ** 2)) * smooth(mid + big * 0.5, 0.2, 1.4) * ~yard
    red, patch, seam = (layer * trusted * ~yard for layer in repairs(field, s, off, half, small))
    cracks = 0.45 * crack_lines(s, off, east, north) * trusted * (1 - patch) * ~yard
    tone = 0.43 + 0.018 * big + 0.016 * mid + 0.014 * small + 0.014 * grain - 0.024 * wheel - 0.035 * patch
    tone = tone * (1 - 0.35 * cracks) * (1 - 0.4 * seam)
    stain = smooth(noise(east, north, 1.5, 14) + 0.6 * small, 1.2, 2.2)
    tone = tone * (1 - 0.18 * stain)
    damp = smooth(noise(east, north, 3.2, 16) + 0.35 * mid, 0.5, 1.3) * smooth(-gap, 0.1, 0.9)
    tone = tone * (1 - 0.12 * damp) * (1 - 0.1 * smooth(-gap + 0.2 * mid, 0.7, 0.1))
    road = np.stack([tone * 1.01, tone * 1.0, tone * 0.98], -1)
    faded = (red * (1 - patch) * (0.95 - 0.05 * wheel + 0.03 * mid))[..., None]
    road = road * (1 - faded) + road * np.array([1.30, 0.66, 0.62]) * faded
    dirt = np.clip(litter * 0.75 + middle * 0.12, 0, 1)[..., None]
    road = road * (1 - dirt) + np.array([0.34, 0.31, 0.26]) * (0.85 + 0.12 * mid[..., None]) * dirt
    road = road * (1 - 0.6 * moss[..., None]) + np.array([0.27, 0.33, 0.16]) * 0.6 * moss[..., None]
    old = 0.35 * smooth(noise(east, north, 7.0, 17) + 0.3 * mid, 0.1, 0.9) * (1 - patch)
    road_mask = np.stack([
        (1 - litter) * (1 - old) * (1 - moss), old * (1 - litter) * (1 - moss),
        litter * (1 - moss * 0.6) + middle * 0.12, moss,
    ], -1)

    steep = smooth(slope + 0.18 * mid + 0.08 * small, 0.95, 1.55)
    verge = smooth(gap + 0.35 * mid, 3.2, 0.9)
    open_grass = smooth(big + 0.5 * mid, 0.5, 1.6) * 0.5
    weedy = weeds(east, north)
    strip = smooth(gap, 0.85, 0.55)
    grass = np.clip(verge * (0.15 + 0.85 * weedy) * smooth(mid + 0.6 * small, -1.4, 0.4) + open_grass * (1 - strip), 0, 1) * (1 - steep)
    dirt2 = np.maximum(smooth(small + 0.6 * mid, 0.7, 1.8), 0.55 * strip * smooth(small + 0.4 * mid, -0.8, 0.6)) * (1 - steep) * (1 - grass)
    cover = smooth(mid + 0.5 * big + 0.3 * small, -0.7, 0.9)
    ground_mask = np.stack([(1 - steep) * (1 - grass) * (1 - dirt2) + 0.2 * steep * (1 - cover), grass + 0.6 * steep * cover, 0.3 * steep, dirt2 + steep * (0.1 + 0.4 * (1 - cover))], -1)
    shade = 0.5 * (1 + 0.10 * big + 0.09 * mid + 0.05 * small)
    ground = np.stack([shade * 0.84, shade * 0.98, shade * 0.78], -1)
    ground = ground * (1 + 0.45 * steep[..., None])
    green = (0.25 * smooth(mid + small * 0.5, 0.1, 1.5) * steep)[..., None]
    ground = ground * (1 - green) + np.array([0.36, 0.50, 0.24]) * green

    def picture(a):
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

    def weights(m):
        m = np.clip(m, 0, 1)
        m = m / np.maximum(m.sum(-1, keepdims=True), 1e-4)
        return picture(m.reshape(pixels // 4, 4, pixels // 4, 4, 4).mean((1, 3)))

    return {"road": picture(road), "road_mask": weights(road_mask), "ground": picture(ground).resize((pixels // 2,) * 2, Image.BOX), "ground_mask": weights(ground_mask)}


