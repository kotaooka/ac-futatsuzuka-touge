import itertools

import numpy as np
from PIL import Image, ImageDraw

from . import facade, hardware, shop, station
from .metalpaint import cloud, ramp

UP = hardware.UP
SUNK = 0.6
METRE = (3.0, 3.0)
FLUSH = {"store_white": METRE, "store_glass": (12.0, 6.0)}
STYLES = {
    "drug": {
        "wall": "store_pale", "band": ("store_green", 1.0, 0.28),
        "sides": {
            0: (("glass", 4.6, 17.6, 2.9, 8, "store_shelves", 0.3, 5), ("eave", 4.0, 18.2, 3.05, 1.3), ("board", "drug_name", 5.4, 13.6, -0.92, -0.14), ("board", "drug_mark", 14.2, 15.0, -0.93, -0.13), ("board", "drug_poster", 0.9, 2.9, -3.7, -2.0)),
            1: (("glass", 1.0, 10.6, 2.9, 6, "store_shelves", 0.3, 1), ("eave", 0.4, 11.2, 3.05, 1.3), ("board", "drug_name", 3.0, 11.0, -0.92, -0.14), ("board", "drug_poster", 12.6, 14.6, -3.7, -2.0)),
            2: (("shutter", 21.0, 24.4, 3.0), ("door", 27.0, 27.95, 2.1)),
            4: (("shutter", 1.5, 5.0, 3.0), ("board", "drug_mark", 5.9, 6.7, -0.93, -0.13)),
            5: (("board", "drug_name", 0.6, 5.6, -0.8, -0.26),),
        },
        "plant": ((-319.0, -1611.5, 2.2, 1.1, 1.3), (-316.0, -1614.4, 2.2, 1.1, 1.3), (-326.0, -1612.0, 1.1, 1.1, 1.1)),
    },
    "lime": {
        "wall": "store_lime", "low": ("store_ivory", 3.2),
        "sides": {
            0: (("glass", 1.0, 6.65, 2.45, 4, "store_lobby", 0.35, 2), ("board", "lime_name", 2.9, 6.4, 2.62, 3.06), ("board", "lime_plate", 6.8, 7.6, 2.3, 2.95), ("ledge", 0.15, 7.6, 6.3, 1.0, "pipe_navy"), ("ledge", 0.15, 7.6, 8.85, 1.0, "pipe_navy"), ("window", 1.7, 4.0, 1.6, 1.25), ("window", 1.7, 7.1, 1.6, 1.25)),
            1: (("stair", 1.0, 6.4, 3.3, "pipe_navy"), ("door", 7.0, 7.9, 5.35, 3.3), ("window", 3.0, 4.8, 1.6, 1.1)),
            2: (("window", 2.6, 4.6, 1.6, 1.1), ("window", 6.6, 7.6, 1.6, 1.1)),
            3: (("window", 3.0, 4.6, 1.6, 1.1), ("window", 6.0, 4.6, 1.6, 1.1), ("window", 3.0, 7.6, 1.6, 1.1), ("window", 6.0, 7.6, 1.6, 1.1)),
        },
    },
    "teal": {
        "wall": "store_teal", "rail": "store_teal",
        "sides": {
            0: (("window", 1.9, 1.9, 1.7, 1.0), ("window", 5.3, 1.9, 1.7, 1.0), ("window", 1.9, 5.8, 1.7, 1.0), ("window", 5.3, 5.8, 1.7, 1.0)),
            1: (("stair", 0.9, 7.2, 3.9, "store_teal"), ("door", 7.6, 8.45, 5.95, 3.9), ("window", 2.4, 5.8, 1.2, 0.9)),
            2: (("window", 2.2, 1.9, 1.7, 1.0), ("window", 5.0, 5.8, 1.7, 1.0)),
            3: (("door", 1.2, 2.1, 2.1), ("window", 4.4, 1.9, 1.7, 1.0), ("window", 7.2, 1.9, 1.7, 1.0), ("window", 2.6, 5.8, 1.7, 1.0), ("window", 6.6, 5.8, 1.7, 1.0)),
        },
    },
    "bank": {
        "wall": "store_white", "eave": ("store_soffit", 1.5, 1.4, 0.32),
        "sides": {
            0: (("glass", 0.25, -0.25, 3.05, 6, "store_lobby", 0.0, 1), ("glass", 0.25, -0.25, 4.35, 6, "store_white", 0.0, None, 3.05), ("glass", 0.25, -0.25, 9.0, 6, "store_glass", 0.0, None, 4.35), ("rail", 0.25, -0.25, 6.7), ("board", "bank_mark", 1.0, 3.0, 6.3, 7.5)),
            1: (),
            2: (("window", 3.0, 5.6, 1.7, 1.1), ("window", 7.2, 5.6, 1.7, 1.1), ("window", 3.0, 1.5, 1.7, 1.1)),
            3: (("glass", 2.4, -0.25, 3.3, 7, "store_lobby", 0.0, None), ("fins", 2.4, -0.25, 3.5, 9.2)),
        },
    },
    "wing": {
        "wall": "store_white", "eave": ("store_soffit", (1.7, 0.4, 1.0, 0.0), 0.9, 0.35),
        "sides": {
            0: (("glass", 0.0, -0.4, 2.35, 10, "store_lobby", 0.0, 1), ("glass", 0.0, -0.4, 3.6, 10, "store_glass", 0.0, None, 2.35), ("glass", 0.0, -0.4, 5.3, 10, "store_glass", 0.0, None, 3.6)),
            1: (("door", 4.6, 6.2, 2.4), ("board", "bank_atm", 1.4, 3.6, 1.0, 2.2)),
            2: (("window", 4.0, 2.0, 1.7, 1.0), ("window", 11.0, 2.0, 1.7, 1.0)),
        },
    },
}


def put(made, name, *parts):
    made.setdefault(name, []).extend(parts)


def sides(ring):
    out = []
    for a, b in itertools.pairwise([*ring, ring[0]]):
        inward = -np.cross(UP, hardware.unit((b - a) * [1, 0, 1]))
        out.append(shop.Front(np.array([a, b, b + inward, a + inward]), a[1]))
    return out


def pierced(front, high, holes, tile, low=-SUNK):
    xs = np.unique(np.clip([0.0, front.long, *(v for hole in holes for v in hole[:2])], 0, front.long))
    ys = np.unique(np.clip([low, high, *(v for hole in holes for v in hole[2:4])], low, high))
    parts = []
    for y in itertools.pairwise(ys):
        row = []
        for x in itertools.pairwise(xs):
            at = sum(x) / 2, sum(y) / 2
            if any(a < at[0] < b and c < at[1] < d for a, b, c, d in holes):
                continue
            if row and abs(row[-1][1] - x[0]) < 1e-9:
                row[-1] = (row[-1][0], x[1])
            else:
                row.append(x)
        parts += [front.pane(x, y, 0.0, tile=tile) for x in row]
    return parts


def glazing(front, made, x, y, count, room, knee, door):
    deep = 0.0 if room in FLUSH else 1.1
    if deep:
        across = (x[1] - x[0]) / 7.5
        put(made, room, front.pane(x, y, -deep, uv=[[0, 1], [across, 1], [across, 0], [0, 0]]))
        put(made, "shop_trim", front.side(x[0], y, (-deep, 0.0), 1, METRE), front.side(x[1], y, (-deep, 0.0), -1, METRE), front.level(x, y[1], (-deep, 0.0), -1, METRE))
        put(made, "walk_plain", front.level(x, y[0] + 0.02, (-deep, 0.0), 1, METRE))
    else:
        put(made, room, front.pane(x, y, 0.01, tile=FLUSH[room]))
    edges = np.linspace(*x, count + 1)
    put(made, "steel", *(front.box((k - 0.035, k + 0.035), y, (-0.05, 0.06)) for k in edges), *(front.box(x, (v - 0.035, v + 0.035), (-0.05, 0.06)) for v in y))
    if knee and deep:
        for k, (a, b) in enumerate(itertools.pairwise(edges)):
            if k != door:
                put(made, "store_white", front.pane((a, b), (y[0], y[0] + knee), 0.02, tile=METRE))
    if door is not None:
        a, b = edges[door], edges[door + 1]
        put(made, "steel", front.box(((a + b) / 2 - 0.03, (a + b) / 2 + 0.03), (y[0], min(y[1], y[0] + 2.4)), (-0.05, 0.05)), front.box((a, b), (min(y[1], y[0] + 2.4) - 0.04, min(y[1], y[0] + 2.4) + 0.04), (-0.06, 0.07)))
        for turn in (-1, 1):
            at = (a + b) / 2 + turn * 0.12
            put(made, "steel", hardware.rod(front.at(at, y[0] + 0.85, 0.09), front.at(at, y[0] + 1.35, 0.09), 0.014, 8))


def guarded(front, made, x, y, deep, rail):
    put(made, "store_white", *slab(front, x, (y - 0.16, y), (0.0, deep)))
    corners = [front.at(x[0], y, 0.05), front.at(x[0], y, deep - 0.05), front.at(x[1], y, deep - 0.05), front.at(x[1], y, 0.05)]
    for a, b in itertools.pairwise(corners):
        put(made, rail, hardware.rod(a + UP * 1.1, b + UP * 1.1, 0.025, 8), hardware.rod(a + UP * 0.12, b + UP * 0.12, 0.016, 6))
        count = max(round(np.linalg.norm(b - a) / 0.14), 2)
        put(made, rail, *(hardware.rod(a + (b - a) * k / count, a + (b - a) * k / count + UP * 1.1, 0.024 if k % 8 == 0 else 0.009, 6 if k % 8 == 0 else 4) for k in range(count + 1)))


def slab(front, x, y, d):
    return [front.pane(x, y, d[1], tile=METRE), front.level(x, y[1], d, 1, METRE), front.level(x, y[0], d, -1, METRE), front.side(x[0], y, d, -1, METRE), front.side(x[1], y, d, 1, METRE)]


def flight(front, made, x, top, rail, wide=0.85):
    count = max(round(top / 0.2), 2)
    run = np.linspace(x[0], x[1], count + 1)
    for k in range(count):
        put(made, "steel", front.box((run[k], run[k + 1] + 0.03), (top * (k + 1) / count - 0.035, top * (k + 1) / count), (0.12, 0.12 + wide)))
    put(made, "steel", front.box((x[1], x[1] + 2.2), (top - 0.12, top), (0.0, 0.12 + wide)))
    for d in (0.1, 0.14 + wide):
        a, b, c = front.at(x[0], 0, d), front.at(x[1], top, d), front.at(x[1] + 2.2, top, d)
        put(made, rail, station.bar(a, b, 0.05, 0.22))
        if d > 0.5:
            for start, end in ((a, b), (b, c)):
                put(made, rail, *(hardware.rod(start + UP * lift, end + UP * lift, 0.022, 8) for lift in (0.55, 1.05)))
                steps = max(round(np.linalg.norm(end - start) / 0.9), 1)
                put(made, rail, *(hardware.rod(start + (end - start) * k / steps, start + (end - start) * k / steps + UP * 1.05, 0.02, 6) for k in range(steps + 1)))
            put(made, "steel", *(hardware.rod(front.at(k, -SUNK, d), front.at(k, top - 0.1, d), 0.05, 8) for k in (x[1] + 0.1, x[1] + 2.1)))


def feature(front, made, row, high, holes):
    kind, *rest = row
    if kind == "glass":
        a, b, top, count, room, knee, door = rest[:7]
        x, y = (max(a, 0.0), front.long + b if b <= 0 else min(b, front.long)), (rest[7] if len(rest) > 7 else 0.0, top)
        if room not in FLUSH:
            holes.append((*x, *y))
        glazing(front, made, x, y, count, room, knee, door)
    elif kind == "rail":
        a, b, y = rest
        put(made, "steel", front.box((a, front.long + b), (y - 0.035, y + 0.035), (-0.05, 0.06)))
    elif kind == "eave":
        a, b, y, deep = rest
        put(made, "store_white", *slab(front, (a, b), (y, y + 0.14), (0.0, deep)))
    elif kind == "board":
        name, a, b, low, top = rest
        y = (low + high, top + high) if top < 0 else (low, top)
        out = 0.31 if top < 0 and top > -1 else 0.03
        put(made, "steel", front.box((a, b), y, (0.0, out)))
        put(made, f"sign_{name}", front.pane((a, b), y, out + 0.012))
    elif kind == "window":
        x, y, wide, tall = rest
        lit = (round(abs(front.foot[0]) + x + y) % 3) == 0
        for name, parts in facade.sash(front.at(x, y, 0.0), -front.way, front.out, wide, tall, 2, lit, (1, 4), "sash_dark", 0.12).items():
            put(made, name, *parts)
    elif kind == "shutter":
        a, b, top = rest
        put(made, "sheet", front.pane((a, b), (0.0, top), 0.03, tile=(1.2, 1.2)))
        put(made, "steel", front.box((a - 0.08, a), (0.0, top + 0.3), (0.0, 0.12)), front.box((b, b + 0.08), (0.0, top + 0.3), (0.0, 0.12)), front.box((a, b), (top, top + 0.3), (0.0, 0.26)))
    elif kind == "door":
        a, b, top = rest[:3]
        low = rest[3] if len(rest) > 3 else 0.0
        put(made, "locker_plain", front.pane((a, b), (low, top), 0.025, tile=METRE))
        put(made, "steel", front.box((a - 0.06, a), (low, top + 0.06), (0.0, 0.07)), front.box((b, b + 0.06), (low, top + 0.06), (0.0, 0.07)), front.box((a, b), (top, top + 0.06), (0.0, 0.07)), front.box((b - 0.14, b - 0.08), (low + 0.95, low + 1.1), (0.02, 0.09)))
        put(made, "store_white", *slab(front, (a - 0.2, b + 0.2), (top + 0.18, top + 0.24), (0.0, 0.7)))
    elif kind == "ledge":
        a, b, y, deep, rail = rest
        guarded(front, made, (a, min(b, front.long - 0.1)), y, deep, rail)
    elif kind == "stair":
        a, b, top, rail = rest
        flight(front, made, (a, b), top, rail)
    elif kind == "fins":
        a, b, low, top = rest
        end = b if b > 0 else front.long + b
        put(made, "store_louvre", front.pane((a, end), (low, top), 0.02, tile=(2.4, 6.0)))
        for k, x in enumerate(np.arange(a, end + 0.01, (end - a) / 8)):
            put(made, "store_white" if k % 2 else "sash_brown", front.box((x - 0.06, x + 0.06), (low, top), (0.0, 0.32)))


def topped(ring, y, face, tile=3.0):
    from .structures import clipped

    flat = ring * [1, 0, 1] + UP * y
    p, uv, n, t = clipped(flat, tile)
    n = n * face
    turn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1] * face < 0
    t = np.where(turn[:, None], t[:, ::-1], t)
    return p, uv, n, t


def grown(ring, reach):
    fronts = sides(ring)
    reach = np.broadcast_to(reach, len(ring))
    out = []
    for k in range(len(ring)):
        a, b = fronts[k - 1].out, fronts[k].out
        shift = np.linalg.solve(np.array([a[[0, 2]], b[[0, 2]]]), [reach[k - 1], reach[k]])
        out.append(ring[k] + [shift[0], 0.0, shift[1]])
    return np.array(out)


def upright(a, b, tops, face):
    q = np.array([a, b, tops[1], tops[0]])
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    if np.cross(q[1] - q[0], q[2] - q[0]) @ face < 0:
        tri = tri[:, ::-1]
    wide = np.linalg.norm(b - a) / 3
    return q, np.array([[0, 1], [wide, 1], [wide, 0], [0, 0]], float), np.tile(face, (4, 1)), tri


def roofed(ring, high, style, made):
    name, out, rise, thick = style
    fronts, rim = sides(ring), grown(ring, out)
    reach = np.broadcast_to(out, len(ring))
    spread = fronts[1].long + reach[0] + reach[2]
    fall = lambda p: rise * np.clip(1 + ((p - fronts[0].foot) @ fronts[0].out - reach[0]) / spread, 0, 1)
    under = rim + UP * (high + fall(rim))[:, None]
    for shift, face, skin in ((0.0, -1, name), (thick, 1, "roof_white")):
        _, uv, n, t = topped(under, 0.0, face)
        put(made, skin, (under + UP * shift, uv, n, t))
    for front, a, b in zip(sides(rim), under, np.roll(under, -1, 0), strict=True):
        put(made, "store_white", upright(a, b, (a + UP * thick, b + UP * thick), front.out))
    for front, a, b in zip(fronts, ring, np.roll(ring, -1, 0), strict=True):
        put(made, "store_white", upright(a + UP * high, b + UP * high, (a + UP * (high + fall(a) + 0.02), b + UP * (high + fall(b) + 0.02)), front.out))


def built(thing):
    style = STYLES[thing.style]
    ring = np.c_[thing.points[:, 0], np.full(len(thing.points), thing.base), -thing.points[:, 1]]
    high, made = thing.high - thing.base, {}
    for k, front in enumerate(sides(ring)):
        holes = []
        for row in style["sides"].get(k, ()):
            feature(front, made, row, high, holes)
        if "low" in style:
            name, rise = style["low"]
            put(made, name, *pierced(front, rise, holes, METRE))
            put(made, style["wall"], *pierced(front, high, holes, METRE, rise))
        else:
            put(made, style["wall"], *pierced(front, high, holes, METRE))
        put(made, "steel", front.box((0.0, front.long), (high, high + 0.06), (-0.22, 0.05)))
    roof = topped(ring, thing.base + high - 0.02, 1)
    if "band" in style:
        name, tall, out = style["band"]
        rim = grown(ring, out)
        for front in sides(rim):
            put(made, name, front.pane((0, front.long), (high - tall, high + 0.05), 0.0, uv=[[0, 1], [front.long / 4, 1], [front.long / 4, 0], [0, 0]]))
        put(made, "store_white", topped(rim, thing.base + high - tall, -1), topped(rim, thing.base + high + 0.05, 1))
    elif "eave" in style:
        roofed(ring, high, style["eave"], made)
    put(made, "roof_flat", roof)
    if "rail" in style:
        rim = grown(ring, -0.15) * [1, 0, 1] + UP * thing.base + UP * high
        for a, b in itertools.pairwise([*rim, rim[0]]):
            count = max(round(np.linalg.norm(b - a) / 1.5), 1)
            put(made, style["rail"], *(hardware.rod(a + UP * y, b + UP * y, 0.022, 8) for y in (0.55, 1.05)), *(hardware.rod(a + (b - a) * k / count, a + (b - a) * k / count + UP * 1.05, 0.022, 6) for k in range(count)))
    for x, y, wide, deep, tall in style.get("plant", ()):
        put(made, "case_white", hardware.block(np.array([x, thing.base + high + 0.15 + tall / 2, -y]), (hardware.unit(ring[1] - ring[0]), UP, np.cross(UP, hardware.unit(ring[1] - ring[0]))), (wide, tall, deep)))
    loop = np.vstack([ring, ring[:1]])
    return made, [hardware.slab(loop - UP, loop + UP * high)]


def lamps(thing):
    rows = {"drug": ((0, 7.0, 2.95), (0, 11.0, 2.95), (0, 15.5, 2.95), (1, 5.8, 2.95)), "bank": ((0, 5.0, 3.0), (3, 7.5, 3.2)), "wing": ((0, 4.5, 4.6), (0, 13.5, 4.6)), "lime": ((0, 5.0, 3.0),)}.get(thing.style, ())
    ring = np.c_[thing.points[:, 0], np.full(len(thing.points), thing.base), -thing.points[:, 1]]
    fronts = sides(ring)
    return [(fronts[k].at(x, y, 0.9), hardware.unit(fronts[k].out * 0.5 - UP), 150, 11, 0.045) for k, x, y in rows]


def pictures(picture, grain):
    rng = np.random.default_rng(1409)
    size = 512
    y, x = np.mgrid[0:size, 0:size] / size
    rough = grain[:size, :size]
    out = {}
    streak = 0.28 * ramp(cloud(rng, (size, size), (70, 5)), 0.6, 2.4)
    joint = np.where((x * 3 % 1 < 0.014) | (y * 1 % 1 < 0.006), 0.8, 1.0)[..., None]
    ribs = 1 - 0.16 * (np.abs(x * 24 % 1 - 0.5) < 0.12)[..., None] + 0.05 * (np.abs(x * 24 % 1 - 0.75) < 0.08)[..., None]
    for name, base, worn, shape in (("pale", (196, 198, 194), 0.8, joint), ("white", (214, 214, 209), 0.22, joint), ("ivory", (206, 208, 178), 0.9, joint), ("lime", (150, 184, 92), 0.9, joint), ("teal", (34, 122, 112), 0.8, ribs)):
        out[f"store_{name}"] = picture((np.array(base) * (1 - streak * worn) + np.array([104, 100, 88]) * streak * worn) * shape * (0.92 + 0.08 * rough))
    green = np.where((y < 0.86)[..., None], (22, 92, 62), np.where((y < 0.94)[..., None], (214, 112, 140), (210, 212, 206))) * np.where(x * 4 % 1 < 0.008, 0.78, 1.0)[..., None]
    out["store_green"] = picture(green * (0.93 + 0.07 * rough))
    plank = np.floor(x * 14).astype(int)
    tone = rng.uniform(0.82, 1.1, 14)[plank][..., None] * np.where(x * 14 % 1 < 0.05, 0.5, 1.0)[..., None]
    fibre = 1 + 0.06 * cloud(rng, (size, size), (40, 1.5))[..., None]
    out["store_soffit"] = picture(np.array([158, 128, 96]) * tone * fibre)
    slat = np.floor(x * 6).astype(int) % 3
    out["store_louvre"] = picture(np.where((slat == 0)[..., None], (208, 206, 198), (138, 104, 74)) * np.where(x * 24 % 1 < 0.12, 0.62, 1.0)[..., None] * fibre)
    hills = 0.62 + 0.06 * np.sin(x * 2 * np.pi * 2 + 0.6) + 0.035 * np.sin(x * 2 * np.pi * 5)
    glass = np.where((y < hills)[..., None], np.array([112, 134, 150]) * (1.12 - 0.35 * y[..., None]), np.array([44, 56, 52]))
    out["store_glass"] = picture(glass * (0.97 + 0.03 * rough))
    out["store_shelves"] = shelves(rng)
    out["store_lobby"] = lobby()
    return out


def shaded(image):
    a = np.asarray(image, float)
    y, x = np.mgrid[0 : a.shape[0], 0 : a.shape[1]]
    slope = ((x - y * 0.8) / a.shape[1] * 4) % 1
    sheen = 0.15 * (slope < 0.28)[..., None]
    return Image.fromarray(np.clip(a * 0.66 * (1 - sheen) + np.array([150, 166, 174]) * sheen, 0, 255).astype(np.uint8))


def shelves(rng):
    image = Image.new("RGB", (1024, 512), (206, 206, 200))
    draw = ImageDraw.Draw(image)
    for k in range(6):
        draw.rectangle([40 + k * 170, 14, 160 + k * 170, 30], fill=(252, 252, 246))
    draw.rectangle([0, 452, 1024, 512], fill=(150, 146, 136))
    tints = [(206, 92, 120), (240, 236, 226), (84, 150, 196), (232, 190, 84), (90, 160, 110), (180, 120, 180), (236, 140, 70)]
    for rack in range(5):
        left = 14 + rack * 204
        draw.rectangle([left, 120, left + 182, 456], fill=(232, 232, 228))
        draw.rectangle([left, 120, left + 182, 150], fill=[(22, 92, 62), (200, 70, 90)][rack % 2])
        for row in range(5):
            top = 158 + row * 58
            draw.rectangle([left + 4, top, left + 178, top + 50], fill=(120, 118, 114))
            at = left + 7
            while at < left + 170:
                wide, tall = int(rng.integers(8, 18)), int(rng.integers(22, 44))
                tint = tints[rng.integers(len(tints))]
                draw.rectangle([at, top + 50 - tall, at + wide - 2, top + 50], fill=tint)
                draw.rectangle([at + 1, top + 50 - tall // 2, at + wide - 3, top + 56 - tall // 2], fill=(244, 242, 236))
                at += wide
    return shaded(image)


def lobby():
    image = Image.new("RGB", (1024, 512), (186, 184, 174))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 1024, 60], fill=(224, 222, 214))
    for k in range(8):
        draw.ellipse([40 + k * 128, 22, 74 + k * 128, 34], fill=(255, 252, 238))
    draw.rectangle([0, 440, 1024, 512], fill=(136, 130, 118))
    draw.rectangle([0, 60, 1024, 300], fill=(168, 144, 114))
    for k in range(0, 1024, 32):
        draw.line([(k, 60), (k, 300)], fill=(146, 122, 94), width=3)
    draw.rectangle([90, 300, 760, 440], fill=(206, 200, 186))
    draw.rectangle([80, 288, 770, 304], fill=(120, 92, 66))
    for k in range(5):
        draw.rectangle([140 + k * 130, 236, 200 + k * 130, 288], fill=(48, 52, 56))
        draw.rectangle([146 + k * 130, 242, 194 + k * 130, 280], fill=(110, 150, 170))
    for k in range(3):
        draw.rounded_rectangle([800 + k * 74, 380, 860 + k * 74, 440], 8, fill=(74, 122, 96))
    draw.rectangle([850, 130, 960, 280], fill=(236, 234, 226))
    return shaded(image)


def leaf(draw, x, y, r, ink):
    for turn in (-0.62, 0.0, 0.62):
        k = np.linspace(0, np.pi, 24)
        blade = np.c_[np.r_[0.3 * np.sin(k), -0.3 * np.sin(k[::-1])], np.r_[1 - np.cos(k), 1 - np.cos(k[::-1])] / 2] * r * 1.5
        spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        draw.polygon([(x + a, y + r * 0.7 - b) for a, b in blade @ spin.T], fill=ink)


def engraved(fitted, brush, text, size=(1024, 512)):
    rng = np.random.default_rng(71)
    shape = size[::-1]
    face = np.array([150, 146, 136]) * (1 + 0.05 * cloud(rng, shape, (3, 3)) + 0.05 * cloud(rng, shape, (40, 60)))[..., None]
    streak = ramp(cloud(rng, shape, (110, 7)), 0.5, 2.2) * np.linspace(1, 0.4, shape[0])[:, None, None]
    face = face * (1 - 0.42 * streak) + np.array([52, 54, 46]) * 0.42 * streak
    ink = Image.new("RGB", size, (0, 0, 0))
    fitted(ink, brush, text, size[0] // 2, int(size[1] * 0.46), 215, (255, 255, 255), int(size[0] * 0.78))
    cut = np.asarray(ink, float)[..., 0] / 255
    rim = np.clip(np.roll(cut, (4, 4), (0, 1)) - cut, 0, 1)[..., None]
    face = face * (1 - 0.7 * cut[..., None]) + np.array([46, 44, 40]) * 0.7 * cut[..., None]
    return Image.fromarray(np.clip(face * (1 + 0.22 * rim), 0, 255).astype(np.uint8))


def boards(fitted, bold, black, narrow, brush):
    out, white, deep = {}, (240, 240, 234), (22, 92, 62)
    name = Image.new("RGB", (2048, 256), deep)
    pen = ImageDraw.Draw(name)
    pen.ellipse([30, 34, 330, 222], fill=(196, 34, 44), outline=white, width=12)
    fitted(name, black, "ひの", 180, 128, 104, white, 230)
    fitted(name, black, "ドラッグひのき野", 1210, 130, 176, white, 1560)
    out["drug_name"] = name
    mark = Image.new("RGB", (256, 256), white)
    fitted(mark, black, "薬", 128, 128, 196, (200, 30, 40), 220)
    out["drug_mark"] = mark
    poster = Image.new("RGB", (512, 512), (246, 214, 78))
    pen = ImageDraw.Draw(poster)
    pen.rectangle([0, 0, 512, 150], fill=(206, 42, 50))
    fitted(poster, black, "お買得", 256, 78, 104, white, 460)
    fitted(poster, bold, "毎日の日用品", 256, 230, 66, (40, 40, 40), 460)
    fitted(poster, black, "ポイント2倍", 256, 350, 84, (200, 30, 40), 460)
    fitted(poster, bold, "毎週 火・土", 256, 452, 58, (40, 40, 40), 460)
    out["drug_poster"] = poster
    firm = Image.new("RGB", (1024, 128), (204, 206, 178))
    fitted(firm, black, "わかば設備工業", 512, 66, 88, (96, 60, 38), 960)
    out["lime_name"] = firm
    plate = Image.new("RGB", (256, 128), (34, 84, 160))
    fitted(plate, bold, "事務所", 128, 66, 60, white, 220)
    out["lime_plate"] = plate
    badge = Image.new("RGB", (512, 256), (92, 112, 126))
    leaf(ImageDraw.Draw(badge), 256, 150, 104, (40, 150, 98))
    out["bank_mark"] = badge
    teller = Image.new("RGB", (512, 256), (40, 132, 88))
    fitted(teller, black, "現金コーナー", 256, 96, 66, white, 460)
    fitted(teller, narrow, "8:00 - 21:00", 256, 186, 52, white)
    out["bank_atm"] = teller
    market = Image.new("RGB", (1024, 1024), (30, 128, 70))
    pen = ImageDraw.Draw(market)
    pen.rectangle([24, 24, 1000, 1000], outline=white, width=12)
    fitted(market, bold, "ひのき野", 512, 150, 150, white, 900)
    fitted(market, black, "野菜", 512, 430, 340, white, 900)
    fitted(market, black, "直売所", 512, 790, 270, white, 900)
    out["ad_market"] = market
    out["farm_name"] = Image.new("RGB", (2048, 256), (226, 224, 212))
    fitted(out["farm_name"], black, "ひのき野 農産物直売所", 1024, 130, 170, (150, 74, 34), 1900)
    cafe = Image.new("RGB", (512, 1024), (74, 50, 36))
    fitted(cafe, bold, "花と珈琲", 256, 240, 110, (236, 226, 204), 440)
    fitted(cafe, narrow, "OPEN 10:00", 256, 420, 74, (236, 226, 204), 440)
    leaf(ImageDraw.Draw(cafe), 256, 700, 120, (150, 180, 110))
    out["cafe_stand"] = cafe
    clinic = Image.new("RGB", (512, 1024), (238, 238, 234))
    ImageDraw.Draw(clinic).rectangle([0, 640, 512, 1024], fill=(54, 122, 176))
    fitted(clinic, black, "内科", 256, 190, 170, (40, 80, 140), 440)
    fitted(clinic, bold, "小児科", 256, 420, 120, (40, 80, 140), 440)
    fitted(clinic, black, "P", 256, 760, 190, white)
    fitted(clinic, bold, "専用駐車場", 256, 930, 80, white, 460)
    out["clinic_sign"] = clinic
    way = Image.new("RGB", (512, 2048), (246, 206, 24))
    for k, letter in enumerate("通学路あり"):
        fitted(way, black, letter, 256, 190 + 250 * k, 240, (24, 60, 150))
    for k, letter in enumerate("速度落とせ"):
        fitted(way, black, letter, 256, 1460 + 125 * k, 120, (206, 36, 40))
    out["school_way"] = way
    stop = Image.new("RGB", (1024, 512), (234, 234, 228))
    fitted(stop, bold, "無断駐車・無断進入", 512, 110, 96, (30, 30, 34), 940)
    fitted(stop, black, "立入禁止", 512, 310, 230, (196, 32, 36), 940)
    out["lot_closed"] = stop
    garage = Image.new("RGB", (1024, 256), (226, 230, 228))
    ImageDraw.Draw(garage).rectangle([0, 214, 1024, 256], fill=(40, 96, 160))
    fitted(garage, black, "ひのき野 整備工場", 512, 106, 118, (32, 74, 132), 960)
    out["garage_board"] = garage
    out["name_stone"] = engraved(fitted, brush, "文化の杜")
    return out
