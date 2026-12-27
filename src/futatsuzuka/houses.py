import numpy as np

from . import dwelling, facade, forecourt, hardware
from .mesh import to_track

UP = hardware.UP
SIDE, GABLE = 0.55, 0.42
THICK = 0.13
STOREY = 2.75
SHEET = 3.0
TILES = 2.4
FOOT = 0.42
CLEAR = FOOT + 0.06
HUNG = 0.3
TAKEN = 9999.0
SHORT = 0.28
TREAD = 0.045
DOOR = 2.05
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
        pipe += [hardware.rod(inner + shift, wall - UP * 0.42, 0.028, 8), hardware.rod(wall - UP * 0.42, wall * [1, 0, 1] + UP * (base - 0.3), 0.028, 8)]
    return {skin: pipe}


def wall_windows(a, b, base, top, wall, rng, front, seen, taken=None):
    flat = (b - a) * [1, 0, 1]
    long, way = np.linalg.norm(flat), hardware.unit(flat)
    n = np.cross(way, UP)
    storeys = max(int((top - base + 0.9) / STOREY), 1)
    rise = (top - base) / storeys
    out = {}
    bays = max(int(long / 3.0), 1)
    for level in range(storeys):
        foot = base + rise * level
        for k in range(bays):
            pick, lit, shift = rng.random(3)
            cells = rng.integers(0, facade.PANES, 2)
            dress = rng.random()
            if long < 1.8 or pick < (0.05 if front else 0.2):
                continue
            if level == 0 and front and pick > 0.4 and long / bays > 2.3:
                wide, high, sill = 1.72, 1.95, CLEAR
            elif pick < (0.36 if front else 0.55):
                wide, high, sill = 0.74, 0.86, 1.2
            else:
                wide, high, sill = 1.66, 1.12, 0.92
            if sill + high > rise - 0.1:
                sill = max(rise - high - 0.15, 0.3 if level else CLEAR)
                high = min(high, rise - sill - 0.12)
            at = a * [1, 0, 1] + way * long * (k + 0.5 + (shift - 0.5) * 0.24) / bays + UP * (foot + sill + high / 2)
            if seen and not seen(facade.pane(at, way, n, wide, high)[0]):
                continue
            skin = FRAMES.get(wall, "sash_dark")
            roomy = wide > 1 and sill + high + 0.34 < rise
            boxed = roomy and dress < 0.62
            merged(out, facade.sash(at, way, n, wide, high, 1 if wide < 1 else 2, lit < facade.LIT, cells, skin, 0.16 if roomy and not boxed else 0.0))
            if taken is not None:
                taken.add(at + UP * 0.15, wide * (2.1 if boxed else 1), high + 0.5)
            if boxed:
                left, right = ((at - a * [1, 0, 1]) @ way) - wide / 2, long - ((at - a * [1, 0, 1]) @ way) - wide / 2
                spare = min(left, right, (long / bays - wide) / 2 - 0.36 * long / bays * 0.24)
                merged(out, dwelling.shutters(at, way, n, wide, high, 1 if dress < 0.3 else 0, spare if dress < 0.3 else 0, skin))
            elif wide < 1 and level == 0 and dress < 0.5:
                merged(out, dwelling.grille(at, way, n, wide, high, "fine_white" if skin == "sash_white" else "fine_dark"))
            elif wide > 1 and level and dress > 0.8:
                merged(out, dwelling.guard(at, way, n, wide, high, "fine_white" if skin == "sash_white" else "fine_dark"))
    return out


def body(ring, tops, base, wall, rng, seen, taken=None, lower=(None, None)):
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
        under, split = lower
        if under:
            line = [p * [1, 0, 1] + UP * (base + split) for p in (a, b)]
            out.setdefault(f"wall_{under}", []).append(upright(np.array([low[0], low[1], line[1], line[0]]), n, SHEET, base + split))
            merged(out, dwelling.belt(a, b, n, base + split, "trim_white" if under not in ("timber", "navy") else "sash_dark", 0.04 if split > 2 else 0.014))
        else:
            line = low
        points = np.array([line[0], line[1], b, *([crown] if crown is not None else []), a])
        out.setdefault(f"wall_{wall}", []).append(upright(points, n, SHEET, ring[:, 1].max()))
        foot = np.array([low[0] - UP * (FOOT + 1.2), low[1] - UP * (FOOT + 1.2), low[1], low[0]]) + n * 0.02
        out.setdefault("wall_concrete", []).append(upright(foot, n, SHEET, base + FOOT))
        out["wall_concrete"].append(polygon([low[0], low[1], low[1] + n * 0.02, low[0] + n * 0.02], np.full((4, 2), 0.3), UP))
        skin.append(upright(np.array([low[0] - UP * 1.6, low[1] - UP * 1.6, b, a]), n, SHEET, 0))
        order = (a, b) if np.cross(hardware.unit(b - a), UP) @ n > 0 else (b, a)
        if seen is not BLIND:
            merged(out, wall_windows(*order, base, min(a[1], b[1]), wall, rng, size >= max(long) - 0.4, seen, taken))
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


def walled(ring):
    middle = ring.mean(0)
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        n = hardware.unit(np.cross(b - a, UP) * [1, 0, 1])
        n = n if n @ (((a + b) / 2 - middle) * [1, 0, 1]) > 0 else -n
        yield (a, b, n) if np.cross(hardware.unit((b - a) * [1, 0, 1]), UP) @ n > 0 else (b, a, n)


def entrances(thing, out=0.7):
    ring = to_track(ordered(thing.points), (0, 0))
    toward = facing(thing.facing)
    a, b, n = max(walled(ring), key=lambda wall: round(wall[2] @ toward, 6))
    way, long = hardware.unit((b - a) * [1, 0, 1]), np.linalg.norm((b - a) * [1, 0, 1])
    at = np.array([long - 0.9, long / 2, 0.9, long * 0.32])
    return a * [1, 0, 1] + at[:, None] * way + n * out, at


def footings(thing, reach):
    spots, _ = entrances(thing, 0.0)
    way = hardware.unit(spots[0] - spots[2])
    n = np.cross(way, UP)
    across, out = np.meshgrid(np.linspace(-0.75, 0.75, 5), np.linspace(0.05, reach, 6))
    long, deep = np.meshgrid(np.linspace(-0.5, 0.5, 4), np.linspace(0.05, 0.6, 4))
    for k, (a, b) in enumerate([(across, out)] * 3 + [(long, deep)]):
        p = spots[k] + a.ravel()[:, None] * way + b.ravel()[:, None] * n
        yield np.c_[p[:, 0], -p[:, 2]]


def cased(centre, axes, size, across, shift=0.0):
    p, uv, n, tris = hardware.block(centre, axes, size)
    long = (p - centre) @ np.array(axes).T
    for c in range(3):
        side = np.arange(c * 8, c * 8 + 8)
        u, v = {0: (2, 1), 1: (0, 2), 2: (0, 1)}[c]
        uv[side] = np.c_[long[side, u] + size[u] / 2, size[v] / 2 - long[side, v]] / across + shift
    return p, uv, n, tris


def climbs(base, level):
    return max(int(np.ceil((base + 0.03 - level) / 0.2)) - 1, 0)


def reach_of(base, level):
    return 1.35 + 0.3 * climbs(base, min(level, base))


def porch(spot, way, n, base, level, short=False):
    axes = (way, UP, n)
    drop = base + 0.03 - level
    deep = SHORT - 0.06 if short else 1.1
    count = 0 if short else climbs(base, level)
    shift = float(abs(spot[0] * 0.37 + spot[2] * 0.61) % 1)
    tile = f"porch_{('brown', 'grey', 'beige', 'slate')[int(shift * 40) % 4]}"
    out = {"porch_side": [], tile: []}
    treads = [(0.0, deep, 1.5, base + 0.03)] + [(deep + 0.3 * k, 0.3, 1.5, base + 0.03 - drop * (k + 1) / (count + 1)) for k in range(count)]
    for start, reach, wide, top in treads:
        middle = spot + n * (start + reach / 2)
        out["porch_side"].append(cased(middle + UP * (top - TREAD + level - 0.25) / 2, axes, (wide - 0.04, top - TREAD - level + 0.25, reach), 2.0, shift))
        out[tile].append(cased(middle + UP * (top - TREAD / 2) + n * 0.012, axes, (wide, TREAD, reach + 0.024), 1.2))
    return out


def door_place(thing, base, seen):
    spots, at = entrances(thing)
    if at[0] < 2.1 or thing.points[:, 2].min() - base < DOOR + 0.08:
        return None
    levels = thing.extra.get("steps", [base - 0.29] * 4)
    way = hardware.unit(spots[0] - spots[2])
    n = np.cross(way, UP)
    choices = []
    for k in range(3):
        if levels[k] is not None and levels[k] > base + 0.08:
            continue
        level = base - 0.29 if levels[k] is None else min(levels[k], base)
        foot = spots[k] * [1, 0, 1] - n * 0.67 + UP * base
        quad = np.array([foot - way * 0.45 + UP * 0.4, foot + way * 0.45 + UP * 0.4, foot + way * 0.45 + UP * DOOR, foot - way * 0.45 + UP * DOOR])
        if seen is None or seen(quad):
            choices.append((max(base - level - 0.35, 0), k, (at[k], level, foot, bool(thing.extra.get("short", [0, 0, 0])[k]))))
    return min(choices)[2] if choices else None


def clear_of(doorway, base, seen):
    if doorway is None:
        return seen
    foot = doorway[2]

    def look(quad):
        middle = quad.mean(0)
        half = np.linalg.norm((quad[1] - quad[0]) * [1, 0, 1]) / 2
        return not (np.hypot(*(middle - foot)[[0, 2]]) < half + 0.6 and quad[:, 1].min() < base + DOOR + 0.1) and (seen is None or seen(quad))

    return look


class Dressing:
    def __init__(self):
        self.taken, self.lower, self.seen, self.out = dwelling.Placed(), (None, None), None, {}
        self.rich = False

    def finished(self, faces, ridge, along, hipped, leaning):
        out = self.out
        if not self.rich:
            return out
        rng, base, thing = self.rng, self.base, self.thing
        sides = [k for k in range(4) if k != self.look]
        meter = max(sides, key=lambda k: np.linalg.norm(faces[k][1] - faces[k][0]))
        for k, (a, b, n, crown) in enumerate(faces):
            a, b = (a, b) if np.cross(hardware.unit((b - a) * [1, 0, 1]), UP) @ n > 0 else (b, a)
            if k != self.look:
                merged(out, dwelling.fittings(a, b, n, base, min(a[1], b[1]), self.taken, rng, k == meter))
            merged(out, dwelling.underfloor(a, b, n, base))
            if crown is not None and crown[1] - max(a[1], b[1]) > 1.15:
                merged(out, dwelling.louver(crown - UP * 0.72, hardware.unit((b - a) * [1, 0, 1]), n))
        level = thing.extra.get("steps", [None] * 4)[3]
        if level is not None and base - 0.3 < level < base + 0.02 and not any(thing.extra.get("short", [])):
            merged(out, dwelling.strip(np.array([a for a, *_ in faces]), base))
        if self.bottle is not None:
            merged(out, dwelling.bottles(*self.bottle))
        eave = faces[0][0][1]
        span = np.linalg.norm((faces[1][1] - faces[1][0]) * [1, 0, 1])
        if not leaning and ridge - base > 4.5 and rng.random() < 0.62:
            middle = np.mean([a for a, *_ in faces], 0) * [1, 0, 1] + UP * (ridge + THICK)
            long = np.linalg.norm((faces[0][1] - faces[0][0]) * [1, 0, 1])
            foot = middle + along * (0.0 if hipped else rng.uniform(-0.3, 0.3) * long)
            across = np.cross(along, UP)
            out.setdefault("antenna", []).append(dwelling.antenna(foot, rng))
            out["antenna"].append(dwelling.stays(foot, along, across, (ridge - eave) / max(span / 2, 0.5)))
        return out


def dressing(thing, ring, base, wall, roof, extras, doorway, seen):
    made = Dressing()
    made.seen = seen
    if seen is BLIND or "open" in extras or thing.extra.get("far"):
        return made
    made.rich, made.base, made.thing = True, base, thing
    made.rng = rng = dwelling.seeded(ring[0], 3)
    toward = facing(thing.facing)
    middle = ring.mean(0)
    sides = []
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        n = hardware.unit(np.cross(b - a, UP) * [1, 0, 1])
        sides.append((a, b, n if n @ (((a + b) / 2 - middle) * [1, 0, 1]) > 0 else -n))
    made.look = int(np.argmax([n @ toward for _, _, n in sides]))
    a, b, n = sides[made.look]
    a, b = (a, b) if np.cross(hardware.unit((b - a) * [1, 0, 1]), UP) @ n > 0 else (b, a)
    way, long, eave = hardware.unit((b - a) * [1, 0, 1]), np.linalg.norm((b - a) * [1, 0, 1]), min(a[1], b[1])
    lowest = ring[:, 1].min() if "lean" not in extras else min(ring[:, 1])
    storeys = max(int((lowest - base + 0.9) / STOREY), 1)
    under, split = dwelling.lower_wall(wall, roof, lowest - base, rng)
    if "plain" in extras:
        under, split = None, None
    if under and split is None:
        split = (lowest - base) / storeys - 0.03
    if under and (split < FOOT + 0.3 or split > lowest - base - 0.4):
        under, split = None, None
    made.lower = under, split
    skin = FRAMES.get(wall, "sash_dark")
    tight = any(thing.extra.get("short", []))
    covered = False
    rise = (eave - base) / max(int((eave - base + 0.9) / STOREY), 1)
    double = eave - base >= dwelling.TALL
    if double and long > 4.6 and not tight and "deck" not in extras and "awning" not in extras:
        floor = base + rise
        wide = min(long - 0.5, rng.uniform(3.2, 5.4))
        at = a * [1, 0, 1] + way * (rng.uniform(wide / 2 + 0.2, long - wide / 2 - 0.2) if long > wide + 0.4 else long / 2)
        outer = at + n * (dwelling.DEEP + 0.1)
        quad = np.array([outer - way * wide / 2 + UP * (floor - 0.2), outer + way * wide / 2 + UP * (floor - 0.2), outer + way * wide / 2 + UP * (floor + 1.1), outer - way * wide / 2 + UP * (floor + 1.1)])
        clear = seen is None or seen(quad)
        if clear and rng.random() < (0.35 if roof.startswith("kawara") else 0.7):
            posts = doorway is None or abs(np.dot(doorway[2] - at, way)) > wide / 2 + 0.6
            merged(made.out, dwelling.balcony(at, way, n, wide, floor, base, skin, made.lower[0] if made.lower[0] and split > 2 else wall, rng, posts))
            pane = at + UP * (floor + 1.12)
            high = min(1.95, eave - floor - 0.35)
            for shift in ((-0.95, 0.95) if wide > 4.3 else (0.0,)):
                spot = pane * [1, 0, 1] + way * shift + UP * (floor + 0.12 + high / 2)
                merged(made.out, facade.sash(spot, way, n, 1.7, high, 2, rng.random() < facade.LIT, rng.integers(0, facade.PANES, 2), skin))
            covered = doorway is not None and not posts
            before = seen

            def look(quad, before=before):
                centre, half = quad.mean(0), np.linalg.norm((quad[1] - quad[0]) * [1, 0, 1]) / 2
                off = (centre - at) * [1, 0, 1]
                blocked = abs(off @ way) < wide / 2 + half + 0.1 and abs(off @ n) < 0.5 and quad[:, 1].max() > floor - 0.15 and quad[:, 1].min() < floor + 2.4
                return not blocked and (before is None or before(quad))

            made.seen = look
        elif clear and roof.startswith("kawara"):
            pent = base + rise - 0.02
            merged(made.out, awning(a * [1, 0, 1] + way * 0.3, b * [1, 0, 1] - way * 0.3, n, pent, 0.8, f"roof_{roof}"))
            covered = True

            def look(quad, before=seen):
                off = (quad.mean(0) - a) @ n
                blocked = abs(off) < 0.3 and quad[:, 1].max() > pent - 0.22 and quad[:, 1].min() < pent + 0.12
                return not blocked and (before is None or before(quad))

            made.seen = look
    if doorway is not None:
        made.taken.add(doorway[2] + UP * 1.0, 1.4, 2.2)
        if not covered and not tight and base + 2.45 < eave:
            merged(made.out, dwelling.canopy(doorway[2], way, n, base + 2.3, "sash_dark"))
    level = thing.extra.get("steps", [None] * 4)[3]
    made.bottle = None
    if level is not None and level != TAKEN and not tight and long > 6 and rng.random() < 0.7:
        bays = max(int(long / 3.0), 1)
        for x in (*(long * k / bays for k in range(bays - 1, 0, -1)), long - 0.55, 0.55):
            if 0.5 < x < long - 0.5 and abs(x - long * 0.32) > 1.0 and (doorway is None or abs(x - doorway[0]) > 1.5):
                spot = a * [1, 0, 1] + way * x
                made.bottle = spot, way, n, min(level + 0.02, base)
                made.taken.add(spot + UP * (base + 0.7), 0.9, 1.6)
                break
    return made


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
    doorway = None if seen is BLIND or "open" in extras else door_place(thing, base, seen)
    seen = clear_of(doorway, base, seen)
    plan = dressing(thing, ring, base, wall, roof, extras, doorway, seen)
    seen = plan.seen
    taken, lower = plan.taken, plan.lower
    ends = [(ring[1] + ring[2]) / 2 * [1, 0, 1] + UP * ridge, (ring[3] + ring[0]) / 2 * [1, 0, 1] + UP * ridge]
    along = hardware.unit(ends[0] - ends[1])
    trim = "sash_dark" if roof != "white" else "trim_white"
    if "lean" in extras:
        ring = ring.copy()
        ring[[2, 3], 1] = ridge
        out, skin, faces = body(ring, [None] * 4, base, wall, rng, seen, taken, lower)
        rise = hardware.unit(ring[3] - ring[0])
        corners = [ring[0] - along * GABLE - rise * SIDE, ring[1] + along * GABLE - rise * SIDE, ring[2] + along * GABLE + rise * SIDE, ring[3] - along * GABLE + rise * SIDE]
        merged(out, slope(np.array(corners) + UP * THICK, tile, name, trim))
        merged(out, gutter(corners[0] + UP * THICK, corners[1] + UP * THICK, -rise * [1, 0, 1], base, "sash_dark"))
    elif "hip" in extras:
        out, skin, faces = body(ring, [None] * 4, base, wall, rng, seen, taken, lower)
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
        out, skin, faces = body(ring, [None, ends[0], None, ends[1]], base, wall, rng, seen, taken, lower)
        for k, (p, q) in enumerate(((ring[0], ring[1]), (ring[2], ring[3]))):
            top_p, top_q = (ends[1], ends[0]) if k == 0 else (ends[0], ends[1])
            fall = hardware.unit(p - top_p)
            way = hardware.unit(q - p)
            corners = np.array([p - way * GABLE + fall * SIDE, q + way * GABLE + fall * SIDE, top_q + way * GABLE, top_p - way * GABLE]) + UP * THICK
            merged(out, slope(corners, tile, name, trim))
            normal = hardware.unit(np.cross(corners[1] - corners[0], corners[3] - corners[0]))
            normal = normal if normal[1] > 0 else -normal
            if plan.rich and normal[2] > 0.2 and plan.rng.random() < 0.22:
                merged(out, dwelling.solar(corners, normal))
            merged(out, gutter(corners[0], corners[1], fall * [1, 0, 1], base, "sash_dark"))
        out.setdefault("ridge_cap", []).append(hardware.rod(ends[0] + along * GABLE + UP * (THICK + 0.03), ends[1] - along * GABLE + UP * (THICK + 0.03), 0.09, 8))
    merged(out, plan.finished(faces, ridge, along, "hip" in extras, "lean" in extras))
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
    elif doorway is not None:
        spot = a * [1, 0, 1] + way * doorway[0] + UP * (base + 1.02) + n * 0.03
        out.setdefault("door_house", []).append(forecourt.quad([spot - way * 0.45 - UP * 1.02, spot + way * 0.45 - UP * 1.02, spot + way * 0.45 + UP * 1.03, spot - way * 0.45 + UP * 1.03], [[0, 1], [1, 1], [1, 0], [0, 0]], n))
        step = porch(spot * [1, 0, 1], way, n, base, doorway[1], doorway[3])
        merged(out, step)
        skin.extend(step["porch_side"])
    if seen is BLIND:
        return out, skin
    ground = thing.extra.get("steps", [None] * 4)[3]
    if ground == TAKEN:
        return out, skin
    spot = a * [1, 0, 1] + way * long * 0.32
    hung = ground is not None and ground < base - HUNG
    merged(out, facade.outdoor(spot + n * 0.32 + UP * (base if ground is None or hung else min(ground + 0.02, base)), way, n))
    if hung:
        merged(out, facade.bracket(spot + UP * base, way, n))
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
    out["wall_ochre"] = picture(aged(np.array([188, 134, 76]) * (0.86 + 0.14 * grain) * (1 + 0.03 * noise(rng, (size, size), 1.4))[..., None], 0.18))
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
    size = 512
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * 8
    gap = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)) * size / 8
    for name, tone in (("brown", (112, 74, 56)), ("grey", (104, 104, 100)), ("beige", (138, 124, 102)), ("slate", (70, 72, 74))):
        shade = rng.normal(1.0, 0.07, (8, 8))[y.astype(int), x.astype(int)]
        base = np.array(tone) * shade[..., None] * (0.8 + 0.2 * grain[:size, :size]) * (1 + 0.05 * noise(rng, (size, size), 1.5))[..., None]
        base = mixed(base, SOOT, 0.4 * eased(noise(rng, (size, size), 40) + 0.5 * noise(rng, (size, size), 6), 0.2, 2.4))
        out[f"porch_{name}"] = picture(mixed(base, (112, 108, 98), 0.8 * eased(gap, 2.6, 1.2)))
    size = 1024
    base = np.array([118, 114, 104]) * (0.55 + 0.45 * grain) * (1 + 0.06 * noise(rng, (size, size), (30, 90)))[..., None]
    base = mixed(base, SOOT, 0.6 * eased(noise(rng, (size, size), (90, 9)) + 0.6 * noise(rng, (size, size), 24), 0.2, 2.6))
    out["porch_side"] = picture(mixed(base, MOSS, 0.4 * eased(noise(rng, (size, size), 34) + 0.5 * noise(rng, (size, size), 5), 0.8, 2.4)))
    door = np.full((512, 256, 3), (74, 56, 44), float) * (1 + 0.08 * noise(rng, (512, 256), (60, 1.5)))[..., None]
    door[:10], door[:, :10], door[:, -10:] = (120, 116, 108), (120, 116, 108), (120, 116, 108)
    door[60:430, 96:104] *= 0.5
    door[60:430, 104:160] = (128, 140, 144)
    door[230:310, 206:216] = (170, 168, 160)
    out["door_house"] = picture(door)
    return out | fresh(picture, grain) | dwelling.pictures(picture, grain)
