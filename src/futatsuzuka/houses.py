import numpy as np

from . import facade, forecourt, hardware
from .mesh import to_track

UP = hardware.UP
SIDE, GABLE = 0.55, 0.42
THICK = 0.13
STOREY = 2.75
SHEET = 3.0
TILES = 2.4
FOOT = 0.42
BLIND = "blind"
FRAMES = {"navy": "sash_white", "umber": "sash_dark", "greige": "sash_dark", "timber": "sash_dark", "light": "sash_white", "mortar": "sash_dark", "cream": "sash_white"}
FINISH = {"wall_navy": "sash_dark", "wall_umber": "sash_dark"}


def polygon(points, uv, normal):
    k = np.arange(1, len(points) - 1)
    return hardware.wound(np.asarray(points, float), np.asarray(uv, float), np.tile(normal, (len(points), 1)), np.c_[np.zeros(len(k), int), k, k + 1])


def upright(points, normal, tile, top):
    points = np.asarray(points, float)
    way = np.cross(UP, normal)
    return polygon(points, np.c_[(points @ way) / tile, (top - points[:, 1]) / tile], normal)


def pitched(points, eave, normal, tile):
    points = np.asarray(points, float)
    way = hardware.unit(eave)
    down = hardware.unit(np.cross(normal, way))
    down = down if down[1] < 0 else -down
    return polygon(points, np.c_[(points @ way) / tile, (points @ down) / tile], normal)


def slope(corners, tile, roof, trim):
    corners = np.asarray(corners, float)
    normal = hardware.unit(np.cross(corners[1] - corners[0], corners[-1] - corners[0]))
    normal = normal if normal[1] > 0 else -normal
    drop = normal * THICK
    out = {roof: [pitched(corners, corners[1] - corners[0], normal, tile)], "eave_board": [pitched(corners - drop, corners[1] - corners[0], -normal, SHEET)]}
    middle = corners.mean(0)
    for a, b in zip(corners, np.roll(corners, -1, 0), strict=True):
        look = np.cross(b - a, normal)
        look = hardware.unit(look if look @ ((a + b) / 2 - middle) > 0 else -look)
        long = np.linalg.norm(b - a) / SHEET
        out.setdefault(trim, []).append(polygon([a - drop, b - drop, b, a], [[0, 0.06], [long, 0.06], [long, 0], [0, 0]], look))
    return out


def merged(out, more):
    for name, parts in more.items():
        out.setdefault(name, []).extend(parts)


def gutter(a, b, drop, base, skin):
    out = np.cross(hardware.unit(b - a), UP)
    out = out if out @ drop > 0 else -out
    shift = out * 0.05 - UP * 0.1
    pipe = [hardware.rod(a + shift, b + shift, 0.055, 10)]
    for end, k in ((a, 1), (b, -1)):
        inner = end + hardware.unit(b - a) * k * (GABLE + 0.12)
        wall = inner - out * (SIDE - 0.06)
        pipe += [hardware.rod(inner + shift, wall - UP * 0.42, 0.028, 8), hardware.rod(wall - UP * 0.42, wall * [1, 0, 1] + UP * (base + 0.1), 0.028, 8)]
    return {skin: pipe}


def wall_windows(a, b, base, top, wall, rng, front, seen):
    flat = (b - a) * [1, 0, 1]
    long, way = np.linalg.norm(flat), hardware.unit(flat)
    n = np.cross(way, UP)
    storeys = max(int((top - base + 0.35) / STOREY), 1)
    rise = (top - base) / storeys
    out = {}
    bays = max(int(long / 3.0), 1)
    for level in range(storeys):
        foot = base + rise * level
        for k in range(bays):
            pick, lit, shift = rng.random(3)
            cells = rng.integers(0, facade.PANES, 2)
            if long < 1.8 or pick < (0.12 if front else 0.34):
                continue
            if level == 0 and front and pick > 0.55 and long / bays > 2.3:
                wide, high, sill = 1.72, 1.95, 0.42
            elif pick < 0.55:
                wide, high, sill = 0.74, 0.86, 1.2
            else:
                wide, high, sill = 1.66, 1.12, 0.92
            if sill + high > rise - 0.1:
                sill = max(rise - high - 0.15, 0.3)
            at = a * [1, 0, 1] + way * long * (k + 0.5 + (shift - 0.5) * 0.24) / bays + UP * (foot + sill + high / 2)
            if seen and not seen(facade.pane(at, way, n, wide, high)[0]):
                continue
            merged(out, facade.sash(at, way, n, wide, high, 1 if wide < 1 else 2, lit < facade.LIT, cells, FRAMES.get(wall, "sash_dark"), 0.16 if wide > 1 else 0.0))
    return out


def body(ring, tops, base, wall, rng, seen):
    out, skin = {}, []
    middle = ring.mean(0)
    faces = []
    for k, (a, b) in enumerate(zip(ring, np.roll(ring, -1, 0), strict=True)):
        n = hardware.unit(np.cross(b - a, UP) * [1, 0, 1])
        if n @ (((a + b) / 2 - middle) * [1, 0, 1]) < 0:
            n = -n
        faces.append((a, b, n, tops[k]))
    long = [np.linalg.norm((b - a) * [1, 0, 1]) for a, b, _, _ in faces]
    for (a, b, n, crown), size in zip(faces, long, strict=True):
        low = [a * [1, 0, 1] + UP * (base + FOOT), b * [1, 0, 1] + UP * (base + FOOT)]
        points = np.array([low[0], low[1], b, *([crown] if crown is not None else []), a])
        out.setdefault(f"wall_{wall}", []).append(upright(points, n, SHEET, ring[:, 1].max()))
        foot = np.array([low[0] - UP * (FOOT + 1.2), low[1] - UP * (FOOT + 1.2), low[1], low[0]]) + n * 0.02
        out.setdefault("wall_concrete", []).append(upright(foot, n, SHEET, base + FOOT))
        out["wall_concrete"].append(polygon([low[0], low[1], low[1] + n * 0.02, low[0] + n * 0.02], np.full((4, 2), 0.3), UP))
        skin.append(upright(np.array([low[0] - UP * 1.6, low[1] - UP * 1.6, b, a]), n, SHEET, 0))
        order = (a, b) if np.cross(hardware.unit(b - a), UP) @ n > 0 else (b, a)
        if seen is not BLIND:
            merged(out, wall_windows(*order, base, min(a[1], b[1]), wall, rng, size >= max(long) - 0.4, seen))
        way = hardware.unit((order[1] - order[0]) * [1, 0, 1])
        for end in order:
            corner = end * [1, 0, 1] + UP * (base + FOOT + min(a[1], b[1])) / 2 + n * 0.012
            corner += way * (0.05 if end is order[0] else -0.05)
            if wall not in ("timber", "plank_old"):
                out.setdefault(FINISH.get(f"wall_{wall}", "trim_white"), []).append(hardware.block(corner, (way, UP, n), (0.1, min(a[1], b[1]) - base - FOOT, 0.03)))
    return out, skin, faces


def clothes_deck(a, b, n, floor, base, skin):
    way, long = hardware.unit(b - a), np.linalg.norm(b - a)
    deep = 1.15
    axes = (way, UP, n)
    middle = (a + b) / 2 * [1, 0, 1] + n * deep / 2
    out = {"wall_concrete": [hardware.block(middle + UP * (floor - 0.08), axes, (long, 0.16, deep))], skin: []}
    out[skin].append(hardware.block(middle + n * deep / 2 + UP * (floor + 1.06), axes, (long, 0.06, 0.06)))
    out[skin].append(hardware.block(middle + n * deep / 2 + UP * (floor + 0.08), axes, (long, 0.05, 0.05)))
    out[skin] += [hardware.block(middle + n * deep / 2 + way * x + UP * (floor + 0.56), axes, (0.02, 1.0, 0.02)) for x in np.arange(-long / 2 + 0.06, long / 2, 0.12)]
    for k in (-1, 1):
        out[skin] += [hardware.block(middle + way * k * (long / 2 - 0.03) + UP * (floor + y), axes, (0.05, 0.05, deep)) for y in (0.08, 1.06)]
        out[skin].append(hardware.block(middle + way * k * (long / 2 - 0.05) + n * (deep / 2 - 0.05) + UP * (floor + base - 0.6) / 2, axes, (0.09, floor - base + 0.6, 0.09)))
        out[skin] += [hardware.block(middle + way * k * (long / 2 - 0.03) + n * z + UP * (floor + 0.56), axes, (0.02, 1.0, 0.02)) for z in np.arange(-deep / 2 + 0.1, deep / 2, 0.14)]
    out["steel"] = [hardware.rod(middle + way * k * long * 0.42 + n * z + UP * (floor + 1.75), middle - way * k * long * 0.42 * -1 + n * z + UP * (floor + 1.75), 0.014, 6) for k in (1,) for z in (0.1, 0.35)]
    out["steel"] = [hardware.rod(middle - way * long * 0.42 + n * z + UP * (floor + 1.75), middle + way * long * 0.42 + n * z + UP * (floor + 1.75), 0.014, 8) for z in (0.1, 0.35)]
    out["steel"] += [hardware.rod(middle + way * k * long * 0.36 - n * deep / 2 + UP * (floor + 1.8), middle + way * k * long * 0.36 + n * 0.4 + UP * (floor + 1.74), 0.016, 6) for k in (-1, 1)]
    return out


def awning(a, b, n, high, reach, roof):
    long = np.linalg.norm(b - a) + 0.4
    way = hardware.unit(b - a)
    middle = (a + b) / 2 * [1, 0, 1]
    top = [middle - way * long / 2 + UP * high, middle + way * long / 2 + UP * high]
    low = [p + n * reach - UP * reach * 0.22 for p in top]
    return slope([low[0], low[1], top[1], top[0]], TILES, roof, "sash_dark")


def ordered(points):
    ring = np.asarray(points, float)
    x, y = ring[:, 0], ring[:, 1]
    return ring if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else ring[::-1]


def house(thing, seen=None):
    (wall, roof), extras = thing.style.split("+")[0].split("/"), thing.style.split("+")[1:]
    seen = BLIND if BLIND in extras else seen
    ring = to_track(ordered(thing.points), (0, 0))
    base, ridge = thing.base, thing.high
    sides = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)
    turned = sides[0] + sides[2] < sides[1] + sides[3]
    if turned != ("cross" in extras):
        ring = np.roll(ring, -1, 0)
    rng = np.random.default_rng(int(abs(ring[0, 0] * 131 + ring[0, 2] * 71) * 10) % 2**32)
    tile = TILES
    name = f"roof_{roof}"
    ends = [(ring[1] + ring[2]) / 2 * [1, 0, 1] + UP * ridge, (ring[3] + ring[0]) / 2 * [1, 0, 1] + UP * ridge]
    along = hardware.unit(ends[0] - ends[1])
    trim = "sash_dark" if roof != "white" else "trim_white"
    if "lean" in extras:
        ring = ring.copy()
        ring[[2, 3], 1] = ridge
        out, skin, faces = body(ring, [None] * 4, base, wall, rng, seen)
        rise = hardware.unit(ring[3] - ring[0])
        corners = [ring[0] - along * GABLE - rise * SIDE, ring[1] + along * GABLE - rise * SIDE, ring[2] + along * GABLE + rise * SIDE, ring[3] - along * GABLE + rise * SIDE]
        merged(out, slope(np.array(corners) + UP * THICK, tile, name, trim))
        merged(out, gutter(corners[0] + UP * THICK, corners[1] + UP * THICK, -rise * [1, 0, 1], base, "sash_dark"))
    elif "hip" in extras:
        out, skin, faces = body(ring, [None] * 4, base, wall, rng, seen)
        half = min(np.linalg.norm(ring[1] - ring[2]) / 2, np.linalg.norm(ends[0] - ends[1]) / 2 - 0.3)
        a, b = ends[1] + along * half, ends[0] - along * half
        lean = (ridge - ring[0, 1]) / max(np.linalg.norm(ring[1] - ring[2]) / 2, 0.1)
        middle = ring.mean(0) * [1, 0, 1]
        across = hardware.unit((ring[3] - ring[0]) * [1, 0, 1])
        grown = np.array([p + along * np.sign((p - middle) @ along) * SIDE + across * np.sign((p - middle) @ across) * SIDE - UP * SIDE * lean for p in ring]) + UP * THICK
        a, b = a + UP * THICK, b + UP * THICK
        for face in ([grown[0], grown[1], b, a], [grown[1], grown[2], b], [grown[2], grown[3], a, b], [grown[3], grown[0], a]):
            merged(out, slope(face, tile, name, trim))
        for p, q in ((a, b), (grown[0], a), (grown[1], b), (grown[2], b), (grown[3], a)):
            out.setdefault("ridge_cap", []).append(hardware.rod(p + UP * 0.03, q + UP * 0.03, 0.09, 8))
        for p, q, side in ((grown[0], grown[1], -across), (grown[2], grown[3], across)):
            merged(out, gutter(p, q, side, base, "sash_dark"))
    else:
        out, skin, faces = body(ring, [None, ends[0], None, ends[1]], base, wall, rng, seen)
        for k, (p, q) in enumerate(((ring[0], ring[1]), (ring[2], ring[3]))):
            top_p, top_q = (ends[1], ends[0]) if k == 0 else (ends[0], ends[1])
            fall = hardware.unit(p - top_p)
            way = hardware.unit(q - p)
            corners = np.array([p - way * GABLE + fall * SIDE, q + way * GABLE + fall * SIDE, top_q + way * GABLE, top_p - way * GABLE]) + UP * THICK
            merged(out, slope(corners, tile, name, trim))
            merged(out, gutter(corners[0], corners[1], fall * [1, 0, 1], base, "sash_dark"))
        out.setdefault("ridge_cap", []).append(hardware.rod(ends[0] + along * GABLE + UP * (THICK + 0.03), ends[1] - along * GABLE + UP * (THICK + 0.03), 0.09, 8))
    toward = facing(thing.facing)
    look = int(np.argmax([n @ toward for _, _, n, _ in faces]))
    a, b, n, _ = faces[look]
    a, b = (a, b) if np.cross(hardware.unit((b - a) * [1, 0, 1]), UP) @ n > 0 else (b, a)
    way, long = hardware.unit((b - a) * [1, 0, 1]), np.linalg.norm((b - a) * [1, 0, 1])
    if "deck" in extras:
        merged(out, clothes_deck(a, a + way * long * 0.7, n, base + (min(a[1], b[1]) - base) * 0.5 + 0.05, base, FRAMES.get(wall, "sash_dark")))
    if "awning" in extras:
        merged(out, awning(a * [1, 0, 1], b * [1, 0, 1], n, base + (min(a[1], b[1]) - base) * 0.5 - 0.05, 1.5, name))
    if "open" in extras:
        hollow = (a + b) / 2 * [1, 0, 1] + UP * (base + 1.15) + n * 0.035
        out.setdefault("recess", []).append(forecourt.quad([hollow - way * long * 0.4 - UP * 1.15, hollow + way * long * 0.4 - UP * 1.15, hollow + way * long * 0.4 + UP * 1.15, hollow - way * long * 0.4 + UP * 1.15], [[0, 1], [2, 1], [2, 0.3], [0, 0.3]], n))
        out.setdefault("wall_timber", []).extend(hardware.block(hollow + way * long * x + n * 0.06, (way, UP, n), (0.14, 2.3, 0.14)) for x in (-0.4, 0.0, 0.4))
    elif long > 3 and seen is not BLIND:
        spot = a * [1, 0, 1] + way * (long - 0.9) + UP * (base + 1.02) + n * 0.03
        out.setdefault("door_house", []).append(forecourt.quad([spot - way * 0.45 - UP * 1.02, spot + way * 0.45 - UP * 1.02, spot + way * 0.45 + UP * 1.03, spot - way * 0.45 + UP * 1.03], [[0, 1], [1, 1], [1, 0], [0, 0]], n))
        out["wall_concrete"].append(hardware.block(spot * [1, 0, 1] + n * 0.55 + UP * (base - 0.12), (way, UP, n), (1.5, 0.34, 1.1)))
    if seen is BLIND:
        return out, skin
    merged(out, facade.outdoor(a * [1, 0, 1] + way * long * 0.32 + n * 0.32 + UP * base, way, n))
    return out, skin


def facing(degrees):
    turn = np.radians(degrees)
    return np.array([np.sin(turn), 0.0, -np.cos(turn)])


def fresh(picture, grain):
    from .forecourt import SOOT, eased, mixed, noise

    rng = np.random.default_rng(978)
    size = 1024
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    out = {}

    def aged(base, share):
        cloudy = 1 + 0.012 * noise(rng, (size, size), 90)[..., None]
        run = noise(rng, (size, size), (210, 4)) + 0.8 * noise(rng, (size, size), (130, 50))
        return mixed(base * cloudy, SOOT, share * eased(run, 1.3, 3.8))

    for name, tone, rows, share in (("greige", (184, 177, 163), 20, 0.12), ("light", (204, 205, 200), 13, 0.14), ("cream", (209, 200, 177), 13, 0.14)):
        course = (y * rows).astype(int)
        edge = np.interp(y * rows % 1, [0, 0.05, 0.1, 0.9, 1], [0.66, 0.84, 1.04, 1.0, 0.96]) * rng.normal(1.0, 0.012, rows)[course]
        joint = 1 - 0.25 * (np.abs((x + 0.37 * (course % 3)) % 1 - 0.5) < 0.0016)
        out[f"wall_{name}_fresh"] = picture(aged(np.array(tone) * (edge * joint)[..., None] * (0.9 + 0.1 * grain), share))
    board = (x * 16).astype(int)
    seam = np.abs(x * 16 % 1 - 0.5)
    fibre = 1 + 0.08 * noise(rng, (size, size), (90, 1.2)) + 0.04 * noise(rng, (size, size), (30, 3))
    out["wall_timber_fresh"] = picture(aged(np.array([112, 80, 56]) * (rng.normal(1, 0.07, 16)[board] * fibre * np.where(seam > 0.46, 0.5, 1))[..., None], 0.22))
    rib = np.abs(x * 26 % 1 - 0.5)
    shade = np.interp(rib, [0, 0.1, 0.18, 0.32, 0.4, 0.5], [0.74, 0.82, 1.0, 1.0, 1.1, 1.08])[..., None]
    out["wall_aqua"] = picture(aged(np.array([128, 172, 190]) * shade * (0.92 + 0.08 * grain), 0.2))
    out["wall_zinc"] = picture(aged(np.array([112, 117, 122]) * (0.86 + 0.14 * grain), 0.24))
    out["wall_mortar_fresh"] = picture(aged(np.array([196, 189, 173]) * (0.82 + 0.18 * grain) * (1 + 0.03 * noise(rng, (size, size), 1.4))[..., None], 0.2))
    return out


def pictures(picture, grain, bricks):
    from .forecourt import MOSS, SOOT, eased, mixed, noise

    rng = np.random.default_rng(977)
    size = 1024
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    out = {}

    def weather(base, share, moss=0.0):
        run = noise(rng, (size, size), (170, 5)) + 0.7 * noise(rng, (size, size), (110, 36))
        base = mixed(base, SOOT, share * 0.8 * eased(run, 0.9, 3.4))
        return mixed(base, MOSS, moss * 0.6 * eased(noise(rng, (size, size), 60) + 0.5 * noise(rng, (size, size), 6), 1.0, 2.8)) if moss else base

    rib = np.abs(x * 30 % 1 - 0.5)
    shade = np.interp(rib, [0, 0.08, 0.14, 0.3, 0.38, 0.5], [0.72, 0.8, 1.0, 1.0, 1.14, 1.12])[..., None]
    out["wall_navy"] = picture(weather(np.array([44, 58, 84]) * shade * (0.9 + 0.1 * grain), 0.2))
    for name, tone, rows, share in (("umber", (88, 76, 68), 20, 0.22), ("greige", (176, 168, 152), 20, 0.25), ("light", (186, 188, 184), 13, 0.32), ("cream", (196, 186, 160), 13, 0.35)):
        lap = y * rows % 1
        course = rng.normal(1.0, 0.02, rows)[(y * rows).astype(int)]
        edge = np.interp(lap, [0, 0.05, 0.1, 0.9, 1], [0.66, 0.84, 1.05, 1.0, 0.95])
        joint = 1 - 0.25 * (np.abs((x * 1 + 0.37 * ((y * rows).astype(int) % 3)) % 1 - 0.5) < 0.0016)
        out[f"wall_{name}"] = picture(weather(np.array(tone) * (edge * course * joint)[..., None] * (0.84 + 0.16 * grain), share))
    board = (x * 16).astype(int)
    seam = np.abs(x * 16 % 1 - 0.5)
    fibre = 1 + 0.09 * noise(rng, (size, size), (90, 1.2)) + 0.05 * noise(rng, (size, size), (30, 3))
    out["wall_timber"] = picture(weather(np.array([98, 72, 52]) * (rng.normal(1, 0.1, 16)[board] * fibre * np.where(seam > 0.46, 0.45, 1))[..., None], 0.45))
    out["wall_mortar"] = picture(weather(np.array([164, 156, 138]) * (0.7 + 0.3 * grain) * (1 + 0.035 * noise(rng, (size, size), 1.4))[..., None], 0.5, 0.3))
    wave, step = x * 9, y * 10
    row = step.astype(int)
    roll = np.sin(wave * 2 * np.pi)
    face = (0.8 + 0.26 * roll) * np.interp(step % 1, [0, 0.72, 0.9, 1], [1.06, 1.0, 0.86, 0.36]) * rng.normal(1, 0.05, (10, 9))[row, wave.astype(int) % 9]
    for name, tone, share in (("kawara", (92, 95, 98), 0.4), ("kawara_red", (140, 66, 46), 0.35), ("kawara_brown", (112, 76, 66), 0.45)):
        out[f"roof_{name}"] = picture(weather(np.array(tone) * face[..., None] * (0.85 + 0.15 * grain), share, 0.25))
    course = y * 12
    cut = (x * 6 + 0.5 * (course.astype(int) % 2)) % 1
    slate = np.interp(course % 1, [0, 0.88, 1], [1.05, 0.94, 0.5]) * np.where(np.minimum(cut, 1 - cut) < 0.012, 0.7, 1) * rng.normal(1, 0.06, (12, 6))[course.astype(int), (x * 6).astype(int)]
    out["roof_slate"] = picture(weather(np.array([84, 84, 84]) * slate[..., None] * (0.75 + 0.25 * grain), 0.35, 0.35))
    pan = np.abs(x * 6 % 1 - 0.5)
    sheet = np.interp(pan, [0, 0.42, 0.46, 0.5], [1, 0.98, 0.7, 1.15])[..., None]
    for name, tone, share in (("white", (206, 208, 206), 0.25), ("tin_red", (132, 62, 48), 0.3), ("tin_blue", (92, 128, 142), 0.35), ("tin_green", (74, 104, 100), 0.35)):
        base = np.array(tone) * sheet * (0.88 + 0.12 * grain)
        if name != "white":
            base = mixed(base, (110, 70, 46), 0.5 * eased(noise(rng, (size, size), 16) + 0.6 * noise(rng, (size, size), (80, 6)), 1.0, 2.8))
        out[f"roof_{name}"] = picture(weather(base, share))
    out["eave_board"] = picture(np.array([150, 144, 132]) * np.where(np.abs(x * 10 % 1 - 0.5) > 0.48, 0.7, 1.0)[..., None] * (0.85 + 0.15 * grain))
    out["ridge_cap"] = picture(np.array([80, 80, 80]) * (0.8 + 0.2 * grain[:256, :256]))
    out["sash_white"] = picture(np.array([198, 200, 198]) * (0.94 + 0.06 * grain[:64, :64]))
    door = np.full((512, 256, 3), (74, 56, 44), float) * (1 + 0.08 * noise(rng, (512, 256), (60, 1.5)))[..., None]
    door[:10], door[:, :10], door[:, -10:] = (120, 116, 108), (120, 116, 108), (120, 116, 108)
    door[60:430, 96:104] *= 0.5
    door[60:430, 104:160] = (128, 140, 144)
    door[230:310, 206:216] = (170, 168, 160)
    out["door_house"] = picture(door)
    return out | fresh(picture, grain)
