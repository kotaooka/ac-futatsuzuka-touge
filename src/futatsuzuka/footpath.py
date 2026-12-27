import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import hardware
from .grid import ORIGIN
from .land import LIFT, lot_parts
from .mesh import dense_edge

HIGH = 0.11
LOW = 0.02
STONE = 0.15
EDGE = 0.09
GUTTER = 0.36
ROUND = 0.03
SLOPE = 1.3
LEVEL = 0.005
TOUCH = 0.12
STEP = 0.25
JOINT = 0.6
REPEAT = 4
PAVED = 2.0
BANDS = {"gutter": (0.0, 0.34), "face": (0.34, 0.5), "top": (0.5, 0.66), "edge": (0.68, 0.78), "back": (0.8, 1.0)}


def counterclockwise(ring):
    x, y = ring[:, 0], ring[:, 1]
    return ring if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else ring[::-1]


def rims(ring):
    ring = counterclockwise(np.asarray(ring, float))
    front = ring[:, 2] > 0
    start = int(np.flatnonzero(front & ~np.roll(front, 1))[0]) if front.any() and not front.all() else 0
    ring = np.roll(ring, -start, axis=0)
    return ring, int((ring[:, 2] > 0).sum())


def inward(line):
    way = np.gradient(line[:, :2], axis=0)
    return np.c_[-way[:, 1], way[:, 0]] / np.maximum(np.hypot(*way.T), 1e-9)[:, None]


def swept(line, side, profile, bands, ground, origin):
    off, up = profile[..., 0], profile[..., 1]
    at = line[:, None, :2] + side[:, None] * off[..., None]
    z = ground.sample((at[..., 0] + origin[0]).ravel(), (at[..., 1] + origin[1]).ravel()).reshape(off.shape)
    base = np.where(off <= -0.02, z, z[:, np.abs(off[0]).argmin(), None])
    p = np.stack([at[..., 0], base + up, -at[..., 1]], -1)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    uv = np.stack(np.broadcast_arrays(np.asarray(bands)[None], run[:, None] / (JOINT * REPEAT)), -1)
    normal = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    normal = hardware.unit(normal)
    if normal[..., 1].sum() < 0:
        normal = -normal
    return hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2]))


def band(name, count):
    return np.linspace(*BANDS[name], count)


def kerb(line, side, ground, origin):
    high = line[:, 2] + LIFT
    turn = np.radians(np.linspace(0, 90, 5))
    flat = np.ones(len(line))[:, None]
    gutter = np.stack([flat * [-GUTTER, -GUTTER / 2, -0.012], flat * [0.012, 0.014, 0.018]], -1)
    small = np.minimum(ROUND, line[:, 2] * 0.9)[:, None]
    x = np.concatenate([flat * -0.012, small * (1 - np.cos(turn)), flat * STONE], 1)
    y = np.concatenate([flat * 0.0, high[:, None] - small * (1 - np.sin(turn)), high[:, None]], 1)
    bands = np.r_[BANDS["face"][0], np.linspace(BANDS["face"][1] - 0.03, BANDS["top"][0] + 0.02, 5), BANDS["top"][1]]
    return [swept(line, side, gutter, band("gutter", 3), ground, origin), swept(line, side, np.stack([x, y], -1), bands, ground, origin)]


def edging(line, side, rise, ground, origin):
    flat = np.ones(len(line))[:, None]
    high = rise(line[:, :2])[:, None] + LIFT + 0.006
    top = np.stack([flat * [0.0, EDGE], high * [1.0, 1.0]], -1)
    back = np.stack([flat * [0.0, 0.0], np.c_[np.full(len(line), -0.3), high]], -1)
    out = swept(line, side, back, band("back", 2), ground, origin)
    normal = np.repeat(np.c_[-side[:, 0], np.zeros(len(side)), side[:, 1]], 2, 0)
    return [swept(line, side, top, band("edge", 2), ground, origin), hardware.wound(out[0], out[1], normal, hardware.lattice(len(line), 2))]


class Raised:
    def __init__(self, ground, rise, origin):
        self.ground, self.rise, self.origin = ground, rise, origin

    def sample(self, east, north, order=1):
        return self.ground.sample(east, north) + self.rise(np.c_[np.ravel(east), np.ravel(north)] - self.origin).reshape(np.shape(east)) - 0.004


def beside(spots, a, b):
    way = b - a
    share = np.clip((spots - a) @ way / max(way @ way, 1e-9), 0, 1)
    return np.hypot(*(spots - a - share[:, None] * way).T)


def risen(front, ends=()):
    tree = cKDTree(front[:, :2])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(front[:, :2], axis=0).T))]
    first, last = (np.clip(gap / SLOPE, 0, 1) for gap in (run, run[-1] - run))
    crown = np.minimum(front[0, 2] + (HIGH - front[0, 2]) * first, front[-1, 2] + (HIGH - front[-1, 2]) * last)

    def rise(spots):
        gap, near = tree.query(np.atleast_2d(spots))
        share = np.clip((gap - STONE) / SLOPE, 0, 1)
        low = front[near, 2]
        level = low + (np.maximum(crown[near], low) - low) * share * share * (3 - 2 * share)
        for start, corner, foot in ends:
            level = np.minimum(level, foot + LEVEL + (HIGH - foot) * np.clip(beside(np.atleast_2d(spots), start, corner) / SLOPE, 0, 1))
        return level

    return rise


def stitched(shape, a, b, step=0.25):
    away = np.abs((b[1] - a[1]) * (shape[:, 0] - a[0]) - (b[0] - a[0]) * (shape[:, 1] - a[1])) / np.hypot(*(b - a))
    out = []
    for k, p in enumerate(shape):
        q, on = shape[(k + 1) % len(shape)], away[k] < 1e-6 and away[(k + 1) % len(shape)] < 1e-6
        out.append(p)
        if on:
            count = max(round(np.hypot(*(q - p)) / step), 1)
            low, high = (p, q) if tuple(p) < tuple(q) else (q, p)
            inner = low + (high - low) * np.arange(1, count)[:, None] / count
            out += list(inner if low is p else inner[::-1])
    return np.array(out)


def halved(ring, a, b):
    side = (b[1] - a[1]) * (ring[:, 0] - a[0]) - (b[0] - a[0]) * (ring[:, 1] - a[1])
    halves = []
    for sign in (1, -1):
        out = []
        for p, q, s, t in zip(ring, np.roll(ring, -1, 0), side * sign, np.roll(side, -1) * sign, strict=True):
            if s >= 0:
                out.append(p)
            if s * t < 0:
                out.append(p + (q - p) * s / (s - t))
        halves.append(stitched(np.array(out), a, b) if out else np.zeros((0, 2)))
    return halves


def continued(knots, others):
    middle = (knots[0, :2] + knots[1, :2]) / 2
    return any(beside(middle[None], a, b)[0] < TOUCH for ring in others for a, b in zip(ring, np.roll(ring, -1, 0), strict=True))


def heading(line, spread=0.985):
    step = np.diff(line, axis=0)
    long = np.hypot(*step.T)
    step, long = step[long > 1e-6], long[long > 1e-6]
    turn = step / long[:, None]
    alike = turn[:: max(1, len(turn) // 200)] @ turn.T > spread
    way = (step * alike[(alike * long).sum(1).argmax(), :, None]).sum(0)
    return way / np.hypot(*way)


def parts(ring, ground, origin=ORIGIN, plain=None, others=()):
    ring, count = rims(ring)
    front = dense_edge(np.c_[ring[:count, :2], np.zeros(count)], STEP)[:, :2]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(ring[:count, :2], axis=0).T))]
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(front, axis=0).T))]
    front = np.c_[front, np.interp(run, along, ring[:count, 2])]
    knots = np.vstack([ring[count - 1 :], ring[:1]])
    back = dense_edge(np.c_[knots[:, :2], np.zeros(len(knots))], STEP)[:, :2]
    ends = [(line[0, :2], line[1, :2], foot) for line, foot in ((knots, front[-1, 2]), (knots[::-1], front[0, 2])) if foot < HIGH / 2]
    rise = risen(front, ends)
    ahead, behind = inward(front), inward(back)
    sides = [len(knots) > 3 and foot < HIGH / 2 for foot in (front[-1, 2], front[0, 2])]
    sides = [side or (len(knots) > 3 and continued(line, others)) for side, line in zip(sides, (knots, knots[::-1]), strict=True)]
    if any(sides):
        kept = knots[1 if sides[0] else 0 : -1 if sides[1] else None]
        back = dense_edge(np.c_[kept[:, :2], np.zeros(len(kept))], STEP)[:, :2]
        behind = inward(back)
    made = [*kerb(front, ahead, ground, origin), *edging(back, behind, rise, ground, origin)]
    inner = np.vstack([front[:, :2] + ahead * STONE, (back + behind * EDGE)[0 if sides[0] else 2 : None if sides[1] else -2]])
    way = heading(front[:, :2])
    out = {"kerb": made}
    for name, shape in zip(("brickwalk", "plainwalk"), [inner] if plain is None else halved(inner, *plain), strict=False):
        if len(shape) > 2:
            p, uv, n, t = lot_parts(shape + origin, Raised(ground, rise, origin), origin, step=0.45)
            plan = uv * 4.0 / PAVED
            out[name] = [(p, np.c_[plan @ way, plan @ [-way[1], way[0]]], n, t)]
    return out


def noise(rng, shape, sigma):
    a = gaussian_filter(rng.normal(size=shape), sigma, mode="wrap")
    return (a - a.mean()) / a.std()


def reddened(image, tint=(1.25, 1.12, 1.05), even=0.45):
    face = np.asarray(image).astype(float)
    grey = face.mean(-1, keepdims=True)
    faded = grey + (face - grey) * 0.66
    flat = faded.mean((0, 1))
    return Image.fromarray(np.clip((faded + (flat - faded) * even) * tint, 0, 255).astype(np.uint8))


def pavers(photo, rng, size=2048, across=10, down=20):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    row = (y * down).astype(int)
    shifted = x * across + (row % 2) * 0.5
    col = shifted.astype(int) % across
    fx, fy = shifted % 1, y * down % 1
    tone = rng.normal(1.0, 0.11, (down, across))[row, col]
    red = rng.normal(0.02, 0.025, (down, across))[row, col]
    base = np.array([78.0, 66.0, 58.0]) * np.stack([tone * (1 + red), tone, tone * (1 - red)], -1)
    grain = np.asarray(Image.fromarray(photo).resize((size, size), Image.LANCZOS)).astype(float).mean(-1)
    grain = grain / gaussian_filter(grain, 40, mode="wrap")
    base *= (0.55 + 0.45 * grain)[..., None] * (1 + 0.07 * noise(rng, (size, size), 2.0))[..., None]
    gap = np.minimum(np.minimum(fx, 1 - fx) * size / across, np.minimum(fy, 1 - fy) * size / down)
    gap = gap + 1.4 * noise(rng, (size, size), 5.0)
    base *= (0.72 + 0.28 * np.clip((gap - 4) / 9, 0, 1))[..., None]
    moss = np.clip(noise(rng, (size, size), 90) * 0.5 + 0.2, 0, 1)[..., None]
    joint = np.array([34.0, 31.0, 27.0]) * (1 - moss) + np.array([36.0, 42.0, 22.0]) * moss
    share = np.clip((5.5 - gap) / 3, 0, 1)[..., None]
    dirt = np.clip(noise(rng, (size, size), 60) * 0.35 + noise(rng, (size, size), 14) * 0.15, 0, 0.45)[..., None]
    base = base * (1 - dirt * 0.5) + np.array([46.0, 42.0, 35.0]) * dirt * 0.5
    return Image.fromarray(np.clip(base * (1 - share) + joint * share, 0, 255).astype(np.uint8))


def kerbstones(photo, rng, size=1024):
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    grey = photo.astype(float).mean(-1)
    grey = np.asarray(Image.fromarray(np.clip(grey / gaussian_filter(grey, 60, mode="wrap") * 128, 0, 255).astype(np.uint8)).resize((size, size))).astype(float) / 128
    blocks = rng.normal(1.0, 0.045, REPEAT)[(y * REPEAT).astype(int)]
    base = np.array([112.0, 105.0, 94.0]) * (blocks * grey * (1 + 0.05 * noise(rng, (size, size), 1.5)))[..., None]
    dirt = np.zeros((size, size))
    foot, lip = BANDS["face"][0], BANDS["top"][0]
    dirt += np.exp(-np.abs(x - foot) / 0.012) * 0.5 + np.exp(-np.abs(x - 0.0) / 0.012) * 0.6
    dirt += np.exp(-np.abs(x - BANDS["top"][1]) / 0.012) * 0.8
    dirt += np.where((x > foot) & (x < lip), 0.05, 0.0) + np.where(x > BANDS["edge"][0] - 0.01, 0.2, 0.0)
    dirt *= 0.75 + 0.35 * noise(rng, (size, size), (40, 6))
    dirt += np.clip(noise(rng, (size, size), (24, 8)) * 0.22, 0, 0.5) + np.clip(noise(rng, (size, size), 5) - 1.6, 0, 1) * 0.3
    joint = np.abs((y * REPEAT + 0.5) % 1 - 0.5) / REPEAT * size
    dirt = np.maximum(dirt, np.exp(-joint / 4.0) * 0.45)
    dirt = np.clip(dirt, 0, 0.9)[..., None]
    moss = np.clip(noise(rng, (size, size), 30) * 0.6, 0, 1)[..., None] * 0.6
    grime = np.array([40.0, 37.0, 31.0]) * (1 - moss) + np.array([44.0, 50.0, 27.0]) * moss
    out = base * (1 - dirt) + grime * dirt
    out[joint < 1.5] = (34, 31, 28)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
