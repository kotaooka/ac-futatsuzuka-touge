import csv
from dataclasses import dataclass, field, replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import (
    beacon,
    boulders,
    closing,
    corners,
    crossing,
    crossroads,
    facade,
    forecourt,
    garden,
    hardware,
    houses,
    lumber,
    pavement,
    plant,
    premises,
    premium,
    roadside,
    shop,
    span,
    stairs,
    station,
    stays,
    traffic,
    transit,
    wayside_d,
    wayside_e,
    wayside_f,
    wayside_g,
    yard,
)
from . import kit as kits
from .facade import BAY, STOREY
from .grid import ORIGIN
from .mesh import inside_polygon, to_track
from .parts import join

UP = hardware.UP
EAVES = 0.7
FOOTING = 4.0
NET_POST = 2.5
FINE = 0.5
COARSE = 3.2
FRONT = 1.2
CAPPED = 0.35
STEEP = 0.22
BURIED = 0.3
PANEL = 3.6
PILLAR = 0.32
NOTICES = {"market_round": (1.7, 1.3, False), "tour_board": (2.4, 0.4, False), "garage_board": (2.0, 0.5, False), "lot_closed": (1.2, 0.6, False), "school_way": (0.5, 1.09, True), "walk_care": (0.5, 1.09, True), "shop_quiet": (0.96, 0.6, False), "shop_rear": (1.14, 0.76, False), "arrow_both": (0.78, 0.56, True), "hall_right": (0.82, 0.27, False), "freeze": (0.4, 1.2, True), "road_notice": (0.5, 1.0, True), "large_permit": (0.5, 1.0, True), "keep_out": (0.9, 1.2, False), "slow_in": (0.6, 0.9, False), "road_closed": (0.55, 1.4, True), "hall_stand": (0.6, 1.8, False), "cemetery_board": (1.8, 2.7, True), "landfill": (2.8, 1.5, True), "landfill_plate": (0.32, 1.6, False), "parking": (2.4, 1.2, True), "parking3": (1.8, 0.9, True), "camera_home": (0.5, 1.0, True), "ad_teeth": (5.3, 2.8, True), "ad_paint": (5.4, 2.5, True), "ad_clinic": (2.0, 4.6, True), "ad_stone": (2.6, 2.3, True), "ad_hospital": (3.0, 4.4, True), "ad_hill": (1.6, 4.0, True), "ad_food": (3.4, 4.0, True), "ad_garage": (1.4, 3.6, True), "ad_snack": (0.9, 1.9, False), "shop_in": (0.55, 1.2, True), "poster_lights": (0.34, 1.4, False), "ad_grave": (1.0, 4.0, True), "ad_grill": (2.7, 4.2, True), "flag_veg": (0.6, 2.2, True), "flag_lunch": (0.6, 2.2, True), "ad_guard": (1.8, 2.7, True), "ad_forest": (1.8, 1.35, True), "ad_lumber": (4.8, 1.3, False), "ad_woods": (3.6, 1.0, False), "ad_craft": (0.62, 2.3, True), "bend_left": (0.5, 0.67, True), "bend_right": (0.5, 0.67, True), "rockfall": (0.36, 1.44, True), "ad_panel": (0.8, 2.4, True), "ad_pump": (0.75, 3.4, True), "ad_tower": (0.85, 4.6, True), "ad_drug": (1.7, 1.15, True), "ad_care": (1.5, 1.5, True), "ad_pledge": (2.0, 4.0, True), "ad_town": (2.0, 1.25, True), "fire_watch": (0.96, 0.32, False), "ad_kei": (0.9, 4.4, True), "flag_safe": (0.45, 1.5, True), "flag_tour": (0.45, 1.7, True), "gas_swirl": (4.4, 2.0, False), "gas_end": (1.1, 1.9, False), "gas_handwash": (3.2, 0.8, False), "gas_check": (4.0, 0.95, False), "gas_fair": (2.6, 0.7, False), "gas_mark": (1.1, 1.1, False), "gas_oil": (2.0, 0.9, False), "gas_out": (0.55, 1.05, False), "yard_ahead": (0.6, 1.5, True), "way_in": (1.6, 2.8, True), "care_home": (1.4, 1.1, True), "hill_green": (1.5, 1.0, True), "yard_pale": (0.8, 1.6, False), "yard_banner": (2.6, 1.3, False), "memorial": (1.6, 1.5, True), "slogan": (0.95, 3.6, True), "ad_market": (2.6, 3.6, True), "farm_name": (7.2, 0.9, False), "cafe_stand": (0.6, 1.2, True), "clinic_sign": (1.2, 2.4, True)}
PLACED = ("road_closed",)
DOUBLE = ("school_way", "walk_care", "ad_market", "cafe_stand", "clinic_sign", "flag_safe", "flag_tour", "ad_kei", "flag_veg", "flag_lunch", "ad_panel", "ad_pump", "ad_tower", "ad_drug", "ad_hospital", "shop_in", "gas_end", "gas_out", "slogan")
TILE = {"red": (2.7, 2.7), "brown": (2.7, 2.7), "grey": (2.7, 2.7), "flat": (3.0, 3.0), "concrete": (2.0, 2.0)}
NOTICES |= premium.NOTICES | corners.NOTICES
DOUBLE += corners.DOUBLE
NOTICES |= wayside_d.NOTICES | wayside_e.NOTICES | wayside_f.NOTICES | wayside_g.NOTICES
DOUBLE += wayside_f.DOUBLE
FLAGS = tuple(name for name in NOTICES if name.startswith("flag_"))
HUNG = ("ad_pump", "ad_kei")
TURNED = ("ad_tower", "ad_hospital")


@dataclass
class Thing:
    kind: str
    points: np.ndarray
    base: float = 0.0
    high: float = 0.0
    style: str = ""
    facing: float = 0.0
    extra: dict = field(default_factory=dict)


def load(path):
    with open(path, encoding="utf-8", newline="") as file:
        return [
            Thing(r["kind"], np.array([[float(v) for v in p.split(":")] for p in r["points"].split(";")]), float(r["base"] or 0), float(r["high"] or 0), r["style"], float(r["facing"] or 0))
            for r in csv.DictReader(file)
        ]


def heading(degrees):
    a = np.radians(degrees)
    return np.array([np.sin(a), 0.0, -np.cos(a)])


def grounded(points, dem, origin):
    at = np.asarray(points, float)[:, :2] + origin
    return to_track(np.c_[at, dem.sample(at[:, 0], at[:, 1])], origin)


def on_ground(dem, origin):
    return lambda spots: grounded(spots[:, [0, 2]] * [1, -1], dem, origin)


def standing(points, step, dem, origin):
    return span.spaced(to_track(points, (0, 0)), step) if points.shape[1] == 3 else settled(points, step, dem, origin)


def sheet(corners, tile, up=True):
    corners = np.asarray(corners, float)
    n = hardware.unit(np.cross(corners[1:-1] - corners[0], corners[2:] - corners[0]).sum(0))
    n = n if (n[1] > 0) == up else -n
    down = n * n[1] - UP
    down = hardware.unit(down) if np.linalg.norm(down) > 1e-3 else hardware.unit(corners[1] - corners[0])
    uv = np.c_[corners @ np.cross(n, down), corners @ down] / tile
    k = np.arange(1, len(corners) - 1)
    return hardware.wound(corners, uv - np.floor(uv.min(0)), np.tile(n, (len(corners), 1)), np.c_[np.zeros(len(k), int), k, k + 1])


def clipped(corners, tile):
    flat, left, tris = corners[:, [0, 2]], list(range(len(corners))), []
    spin = np.sign((flat[:, 0] * np.roll(flat[:, 1], -1) - np.roll(flat[:, 0], -1) * flat[:, 1]).sum())

    def cross(a, b, c):
        return spin * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    while len(left) > 3:
        for k in range(len(left)):
            i, j, m = left[k - 1], left[k], left[(k + 1) % len(left)]
            a, b, c = flat[i], flat[j], flat[m]
            if cross(a, b, c) > 1e-9 and not any(cross(a, b, q) >= 0 and cross(b, c, q) >= 0 and cross(c, a, q) >= 0 for q in flat[[n for n in left if n not in (i, j, m)]]):
                break
        tris.append((i, j, m))
        left.pop(k)
    return hardware.wound(corners, flat / tile, np.tile(UP, (len(corners), 1)), np.array([*tris, left]))


def turned(ring):
    x, y = ring[:, 0], ring[:, 1]
    return ring if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else ring[::-1]


def walls(ring, base):
    out = []
    for a, b in zip(ring, np.roll(ring, -1, 0)):
        low_a, low_b = a * [1, 0, 1] + UP * base, b * [1, 0, 1] + UP * base
        long = np.linalg.norm(low_b - low_a)
        bays, top = max(round(long / BAY), 1), max(a[1], b[1])
        q = np.array([low_a, low_b, b, a])
        uv = np.c_[[0, bays, bays, 0], (top - q[:, 1]) / STOREY]
        n = hardware.unit(np.cross(low_b - low_a, UP))
        out.append(hardware.wound(q, uv, np.tile(n, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return out


def dressed(ring, base, wall, seen=None):
    if wall == "works":
        return {"wall_works": [(p, uv / [6, 4], *rest) for p, uv, *rest in walls(ring, base - 1.0)]}
    if wall not in facade.KINDS:
        return {f"wall_{wall}": walls(ring, base)}
    tall = ring[:, 1].min() - base >= STOREY * 0.95
    line = base + np.floor((ring[:, 1].min() - base) / STOREY + 0.05) * STOREY if tall else ring[:, 1].min()
    level = ring * [1, 0, 1] + UP * min(line, ring[:, 1].min())
    if wall == "window" and tall:
        made = {"wall_window": walls(level, base), "wall_tile": walls(ring, level[0, 1]) + walls(ring * [1, 0, 1] + UP * base, base - FOOTING)}
    else:
        made = {f"wall_{wall}": walls(ring, base - (0 if wall == "siding" else FOOTING))}
    return made | facade.windows(level, base, wall, seen)


def block(thing, seen=None):
    wall, roof = thing.style.split("/")
    ring = to_track(turned(thing.points), (0, 0))
    skin = walls(ring, thing.base - FOOTING)
    if wall.startswith("prefab"):
        return yard.hut(ring, thing.base, heading(thing.facing), banded=wall.endswith("_blue")), skin
    made = {**dressed(ring, thing.base, wall, seen), f"roof_{roof}": [clipped(ring, TILE[roof]) if np.ptp(ring[:, 1]) < 0.05 else sheet(ring, TILE[roof])]}
    for name, parts in facade.trimmed(ring, thing.base, wall).items():
        made.setdefault(name, []).extend(parts)
    return made, skin


def hip(thing, seen=None):
    wall, roof = thing.style.split("/")
    eaves = to_track(turned(thing.points), (0, 0))
    middle = eaves.mean(0)
    inset = eaves + hardware.unit((middle - eaves) * [1, 0, 1]) * EAVES * 1.41
    sides = np.linalg.norm(np.roll(eaves, -1, 0) - eaves, axis=1)
    if sides[0] + sides[2] < sides[1] + sides[3]:
        eaves, sides = np.roll(eaves, -1, 0), np.roll(sides, -1)
    along = hardware.unit(eaves[1] - eaves[0] + eaves[2] - eaves[3])
    half = max((sides[0] + sides[2] - sides[1] - sides[3]) / 4, 0.6)
    top = middle * [1, 0, 1] + UP * thing.high
    a, b = top - along * half, top + along * half
    faces = [(eaves[0], eaves[1], b, a), (eaves[1], eaves[2], b), (eaves[2], eaves[3], a, b), (eaves[3], eaves[0], a)]
    skin = walls(inset, thing.base - FOOTING)
    under = sheet(eaves - UP * 0.02, (3.0, 3.0), up=False)
    return {**dressed(inset, thing.base, wall, seen), f"roof_{roof}": [sheet(f, TILE[roof]) for f in faces], "wall_concrete": [under]}, skin


def gate(foot, high, style=""):
    a, b = foot
    if style == "slats":
        way = hardware.unit(b - a)
        across = np.cross(way, UP)
        count = max(round(np.linalg.norm(b - a) / 0.11), 2)
        slats = [hardware.block(a + (b - a) * f + UP * (high + 0.05) / 2, (way, UP, across), (0.07, high - 0.05, 0.025)) for f in np.linspace(0.02, 0.98, count)]
        rails = [hardware.block((a + b) / 2 + UP * h - across * 0.03, (way, UP, across), (np.linalg.norm(b - a), 0.05, 0.03)) for h in (0.15, high - 0.1)]
        return {"slat_brown": slats + rails}
    if style == "mesh":
        posts = [hardware.rod(end - UP * 0.6, end + UP * high, 0.04, 10) for end in (a, b)]
        middle = [hardware.rod((a + b) / 2 + UP * 0.05, (a + b) / 2 + UP * high, 0.02, 6)]
        rails = [hardware.rod(a + UP * h, b + UP * h, 0.02, 6) for h in (0.05, high)]
        return {"fence": posts + middle + rails, "net": [roadside.curtain(np.stack([a, b]) + UP * 0.05, np.stack([a, b]) + UP * high, roadside.NET_TILE)]}
    if style == "green":
        way = hardware.unit(b - a)
        middle = (a + b) / 2
        bars = [hardware.rod(p + UP * 0.08, p + UP * (high - 0.03), 0.013, 6) for p in [a + (b - a) * f for f in np.linspace(0.02, 0.98, max(round(np.linalg.norm(b - a) / 0.13), 2) + 1)] if np.linalg.norm(p - middle) > 0.08]
        rails = [hardware.block(middle + UP * h, (way, UP, np.cross(way, UP)), (np.linalg.norm(b - a), 0.06, 0.05)) for h in (0.08, high * 0.6, high)]
        posts = [hardware.block(p + UP * (high - 0.54) / 2, (way, UP, np.cross(way, UP)), (0.1, high + 0.66, 0.1)) for p in (a, b, middle)]
        return {"fence": bars + rails + posts}
    way = hardware.unit(b - a)
    count = max(round(np.linalg.norm(b - a) / 0.14), 2)
    bars = [hardware.rod(a + (b - a) * f + UP * 0.12, a + (b - a) * f + UP * high, 0.012, 6) for f in np.linspace(0, 1, count + 1)]
    rails = [hardware.block((a + b) / 2 + UP * h, (way, UP, np.cross(way, UP)), (np.linalg.norm(b - a), 0.07, 0.05)) for h in (0.12, high * 0.55, high)]
    posts = [hardware.rod(end - UP * 0.6, end + UP * (high + 0.06), 0.045, 10) for end in (a, b)]
    return {"steel": bars + rails + posts}


def evened(path, step):
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    at = np.linspace(0, along[-1], max(round(along[-1] / step), 1) + 1)
    return np.stack([np.interp(at, along, path[:, k]) for k in range(2)], -1)


def cornered(path, step, sharp=0.8):
    path = np.asarray(path, float)[:, :2]
    way = hardware.unit(np.diff(path, axis=0))
    turns = [k for k in range(1, len(path) - 1) if way[k - 1] @ way[k] < sharp]
    legs = [evened(path[a : b + 1], step) for a, b in pairwise([0, *turns, len(path) - 1])]
    return np.concatenate([legs[0], *(leg[1:] for leg in legs[1:])])


def trend(along, height, reach):
    good = np.isfinite(height)
    gap = along[:, None] - along[good][None]
    share = np.exp(-0.5 * (gap / reach) ** 2)
    total, first, second = share.sum(1), (share * gap).sum(1), (share * gap**2).sum(1)
    level, tilt = share @ height[good], (share * gap) @ height[good]
    spread = total * second - first**2
    return np.where(spread > 1e-6 * total**2, (level * second - tilt * first) / np.maximum(spread, 1e-9), level / total)


def settled(points, step, dem, origin, reach=4.0, sway=3.0):
    path = cornered(points, FINE)
    way = hardware.unit(np.diff(path, axis=0))
    bends = [0, *(k for k in range(1, len(path) - 1) if way[k - 1] @ way[k] < 0.8), len(path) - 1]
    legs = []
    for a, b in pairwise(bends):
        leg = path[a : b + 1]
        line = leg[0] + (leg[-1] - leg[0]) * np.linspace(0, 1, len(leg))[:, None]
        off = leg - line
        sheet = np.concatenate([-off[:0:-1], off, -off[-2::-1]])
        ease = gaussian_filter1d(sheet, sway / FINE, axis=0, mode="nearest")[len(off) - 1 : 2 * len(off) - 1] if sway and len(leg) > 2 else off
        legs.append(evened(line + ease, step))
    spots = np.concatenate([legs[0], *(leg[1:] for leg in legs[1:])])
    fine = np.concatenate([evened(np.array(pair), FINE)[1:] for pair in pairwise(spots)])
    fine = np.r_[spots[:1], fine]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    ground = dem.sample(*(fine + origin).T)
    for near in (reach, reach / 2, reach / 4):
        level = trend(along, ground, near)
        if np.nanmax(ground - level) < BURIED:
            break
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spots, axis=0), axis=1))]
    return to_track(np.c_[spots + origin, np.interp(at, along, level)], origin)


def net(path, high, dem, origin, kit=None, style=""):
    foot = settled(path, NET_POST, dem, origin, sway=0)
    top = foot + UP * high
    thick = 0.03 if high < 2 else 0.05
    posts = [hardware.rod(a - UP * 1.2, b, thick, 8) for a, b in zip(foot, top)]
    heights = np.linspace(0.08, 1, 2 if high < 2 else 4)
    bars = [hardware.rod(p, q, 0.02, 6) for f in heights for p, q in pairwise(foot + UP * high * f)]
    out = {"fence": posts + bars, "net": [roadside.curtain(foot + UP * 0.08, top, roadside.NET_TILE)]}
    if style == "barbed":
        way = np.gradient(foot, axis=0)
        right = np.cross(way, UP)
        right /= np.linalg.norm(right, axis=1)[:, None]
        tip = top + right * 0.32 + UP * 0.32
        out["fence"] += [hardware.rod(a, b, 0.022, 6) for a, b in zip(top, tip)]
        out["wire"] = [hardware.rod(p, q, 0.007, 3) for f in (0.33, 0.66, 1.0) for p, q in pairwise(top + (tip - top) * f)]
    if kit:
        out["fence_parts"] = roadside.clamps(kit, foot, foot[:, 1:2] + high * heights)
    return out, foot


def rail(path, dem, origin):
    foot = grounded(evened(path, 1.0), dem, origin)
    way = np.gradient(foot, axis=0) * [1, 0, 1]
    made = hardware.rail(foot, np.cross(UP, way), 2.0)
    return {"rail": made["rail"] + made["rail_post"]}, foot


def picture(centre, face, wide, high):
    right = np.cross(UP, face)
    q = centre + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.array([right * wide / 2, UP * high / 2])
    return hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(face, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]))


def facing_picture(q, face):
    return hardware.wound(q, np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.tile(face, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]))


LENS_GAP = 0.4
LENS = 0.15
HOOD = 0.11
LIGHTS = {"go_arrow": ("green_on", "yellow_flash", "red_off"), "go": ("green_on", "yellow_flash", "red_off"), "stop": ("green_off", "yellow_off", "red_on")}


def disc(centre, face, inner, outer, count=24):
    right = np.cross(UP, face)
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    ring = np.cos(a)[:, None] * right + np.sin(a)[:, None] * UP
    if inner == 0:
        p = np.concatenate([centre[None], centre + ring * outer])
        uv = np.r_[[[0.5, 0.5]], np.c_[0.5 + np.cos(a) / 2, 0.5 - np.sin(a) / 2]]
        k = np.arange(count)
        t = np.c_[np.zeros(count, int), 1 + k, 1 + (k + 1) % count]
    else:
        p = np.concatenate([centre + ring * inner, centre + ring * outer])
        uv = np.zeros((len(p), 2))
        k = np.arange(count)
        n = (k + 1) % count
        t = np.concatenate([np.c_[k, count + k, count + n], np.c_[k, count + n, n]])
    q = hardware.wound(p, uv, np.tile(face, (len(p), 1)), t)
    turn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) @ face
    return q if (turn > 0).all() else hardware.wound(p, uv, np.tile(face, (len(p), 1)), t[:, ::-1])


def hood(centre, face, radius=LENS + 0.015, deep=HOOD, count=11):
    right = np.cross(UP, face)
    a = np.linspace(-0.15, np.pi + 0.15, count)
    rim = centre + np.cos(a)[:, None] * right * radius + np.sin(a)[:, None] * UP * radius
    p = np.stack([rim, rim + face * deep - UP * 0.015], 1).reshape(-1, 3)
    n = np.repeat(np.cos(a)[:, None] * right + np.sin(a)[:, None] * UP, 2, 0)
    uv = np.full((len(p), 2), 0.4)
    t = hardware.lattice(count, 2)
    return [hardware.wound(p, uv, n, t.copy()), hardware.wound(p, uv, -n, t[:, ::-1].copy())]


STEADY = {"signal_green_on": "signal_green_lit", "signal_red_on": "signal_red_lit", "signal_yellow_flash": "signal_yellow_off"}


def signal(foot, tip, high, face, style):
    made = signal_head(foot, tip, high, face, style.replace("+lit", ""))
    if "+lit" in style:
        made = crossing.merged(*({STEADY.get(name, name): parts} for name, parts in made.items()))
    return made


def signal_head(foot, tip, high, face, style):
    if "_plain" in style:
        return beacon.signal(foot, tip, high, face, style)
    style = style.split("+")[0]
    head = np.array([tip[0], foot[1] + high, tip[2]])
    right = np.cross(UP, face)
    axes = (right, UP, face)
    top = foot + UP * (high + 0.9)
    back = head - face * 0.2
    shell = [hardware.block(head, axes, (1.26, 0.40, 0.1))]
    shell += [hardware.lathe(head + right * k * 0.63, UP, [0.05, 0.05], [-0.2, 0.2], 10) for k in (-1, 1)]
    shell += [hardware.block(head - face * 0.06 + UP * y, axes, (1.1, 0.025, 0.02)) for y in (-0.13, 0.0, 0.13)]
    made = {}
    for k, name in zip((-1, 0, 1), LIGHTS[style]):
        centre = head + right * k * LENS_GAP + face * 0.051
        shell += [disc(centre + face * 0.002, face, LENS, LENS + 0.022), *hood(centre, face)]
        made[f"signal_{name}"] = [disc(centre + face * 0.003, face, 0, LENS)]
    band = [hardware.block(head + UP * 0.2 + right * k * 0.3 - face * 0.02, axes, (0.06, 0.05, 0.14)) for k in (-1, 1)]
    arm = [hardware.rod(foot + UP * (high + h), back * [1, 0, 1] + UP * (head[1] + h * 0.4), 0.035, 8) for h in (0.1, 0.55)]
    steel = [hardware.rod(foot - UP * 0.5, top, 0.09, 12, ground=foot[1]), *arm]
    steel += [ hardware.rod(back - UP * 0.1, back + UP * 0.3, 0.03, 8), hardware.rod(back, head, 0.03, 8)]
    steel += band + [hardware.rod(head + UP * 0.2 + right * k * 0.3 - face * 0.05, back * [1, 0, 1] + right * k * 0.3 + UP * (head[1] + 0.32), 0.015, 6) for k in (-1, 1)]
    made |= {"steel": steel, "signal": shell}
    way = hardware.unit((foot - head) * [1, 0, 1])
    for k, name in enumerate(("night", "apart")):
        spot = head + way * (0.95 + 0.45 * k) + UP * 0.05
        made[f"sign_{name}"] = [picture(spot + face * 0.01, face, 0.34, 1.35)]
        steel.append(picture(spot, -face, 0.34, 1.35))
        share = (0.95 + 0.45 * k) / np.linalg.norm((foot - back) * [1, 0, 1])
        for h in (0.1, 0.55):
            at = spot * [1, 0, 1] + UP * (head[1] + h * (0.4 + 0.6 * share))
            steel.append(hardware.rod(at, at - face * 0.22, 0.02, 6))
    if style == "stop":
        made["sign_name"] = [picture(head + UP * 0.6 + face * 0.02, face, 1.5, 0.42)]
        steel += [picture(head + UP * 0.6, -face, 1.5, 0.42), hardware.rod(back + UP * 0.25, back + UP * 0.7, 0.03, 8), hardware.rod(back + UP * 0.6, head + UP * 0.6, 0.02, 6)]
    return made


def delineator(foot, high, style="", face=None):
    if style == "round":
        steel = [hardware.rod(a - UP * 0.4, a + UP * high, 0.02, 8) for a in foot]
        plates = [disc(a + UP * high + face * k * 0.03, face * k, 0, 0.05, 16) for a in foot for k in (-1, 1)]
        return {"steel": steel + [disc(a + UP * high + face * k * 0.024, face * k, 0, 0.065, 16) for a in foot for k in (-1, 1)], "sheet": plates}
    if style == "white":
        posts = [hardware.lathe(a, UP, [0.05, 0.05, 0.03, 0.0], [-0.1, high - 0.02, high, high + 0.004], 14) for a in foot]
        return {"post_white": posts, "band_orange": [hardware.lathe(a + UP * (high - drop), UP, [0.052, 0.052], [0.0, tall], 14) for a in foot for drop, tall in ((0.1, 0.07), (0.27, 0.03))]}
    red = [hardware.lathe(a, UP, [0.1, 0.1, 0.04, 0.04, 0.0], [0.0, 0.03, 0.06, high, high + 0.01], 12) for a in foot]
    white = [hardware.lathe(a + UP * h, UP, [0.043, 0.043], [0.0, 0.09], 12) for a in foot for h in (high - 0.2, high - 0.4)]
    return {"flag": red, "sheet": white}


def walk(foot, high, face, style, reach=0.8):
    side = np.cross(UP, face)
    arm = foot + UP * (high + 0.55)
    head = foot + side * reach + UP * high
    plate = foot + side * 0.36 + UP * (high + 0.02)
    steel = [hardware.rod(foot - UP * 0.5, foot + UP * (high + 0.9), 0.06, 12), hardware.rod(arm, arm + side * (reach + 0.25), 0.024, 8)]
    steel += [hardware.rod(foot + UP * (high + 1.25), arm + side * (reach + 0.2), 0.012, 6)]
    steel += [hardware.rod(arm + side * (reach + k), head + side * k + UP * 0.41, 0.012, 6) for k in (-0.1, 0.1)]
    steel += [hardware.rod(arm + side * 0.36, plate + UP * 0.3, 0.01, 6), hardware.block(plate - face * 0.012, (side, UP, face), (0.17, 0.62, 0.015))]
    housing = hardware.block(head, (side, UP, face), (0.36, 0.82, 0.12))
    return {"steel": steel, "signal": [housing], f"walk_{style}": [picture(head + face * 0.065, face, 0.31, 0.76)], "sign_push": [picture(plate, face, 0.16, 0.6)]}


def post(foot, wide, high=3.0):
    return hardware.block(foot + UP * high / 2, ([1, 0, 0], UP, [0, 0, 1]), (wide, high + 1, wide))


def formed(foot, high, right, face, wide, deep, chamfer=0.025, bury=0.6):
    a, b, c = wide / 2, deep / 2, chamfer
    ring = np.array([[-a + c, b], [a - c, b], [a, b - c], [a, c - b], [a - c, -b], [c - a, -b], [-a, c - b], [-a, b - c], [-a + c, b]])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(ring, axis=0).T))] / POST_SHEET
    levels = np.array([-bury, high * 0.3, high * 0.65, high - c])
    parts = []
    for k in range(8):
        p, q = (right * x + face * y for x, y in ring[k : k + 2])
        out = hardware.unit(np.cross(UP, q - p))
        out = out * np.sign(out @ (p + q))
        spots = np.stack([foot + p + UP * levels[:, None], foot + q + UP * levels[:, None]], 1).reshape(-1, 3)
        uv = np.stack([np.tile(run[k : k + 2], len(levels)), np.repeat((high - levels) / POST_SHEET, 2)], -1)
        parts.append(hardware.wound(spots, uv, np.tile(out, (len(spots), 1)), hardware.lattice(len(levels), 2)))
    small = ring[:-1] * [(a - c) / a, (b - c) / b]
    rim = np.concatenate([foot + right * r[:, :1] + face * r[:, 1:] + UP * h for r, h in ((ring[:-1], high - c), (small, high))])
    t = np.array([[k, (k + 1) % 8, 8 + (k + 1) % 8] for k in range(8)] + [[k, 8 + (k + 1) % 8, 8 + k] for k in range(8)] + [[8, 8 + k, 9 + k] for k in range(1, 7)])
    flat = np.r_[ring[:-1], small]
    parts.append(hardware.wound(rim, np.c_[flat[:, 0] / POST_SHEET + 0.5, np.full(16, 0.004) + 0.01 * (flat[:, 1] / deep + 0.5)], np.tile(UP, (16, 1)), t))
    return join(parts)


def gatepost(foot, high, face, style, wide=0.85, deep=0.55):
    right = np.cross(UP, face)
    axes = (right, UP, face)
    made = {"wall_post": [formed(foot, high, right, face, wide, deep)]}
    if high > 2.5:
        made["trim_white"] = [hardware.block(foot + UP * (high - 0.55) + face * (deep / 2 + 0.03), axes, (0.13, 0.1, 0.06))]
    if style == "intercom":
        pipe = foot + face * (deep / 2 + 0.02) - right * wide * 0.34
        made["trim_white"] = [hardware.block(foot + UP * (high - 0.55) + face * (deep / 2 + 0.05) - right * wide * 0.3, axes, (0.24, 0.32, 0.1))]
        made["steel"] = [hardware.rod(pipe - UP * 0.3, pipe + UP * (high - 0.7), 0.014, 8)]
    elif style:
        made[f"sign_{style}"] = [picture(foot + UP * (high - 1.6) + face * (deep / 2 + 0.02), face, 0.45, 1.2)]
    return made


POST_SHEET = 3.2
RIBBED = np.array([[0.05, 0.95], [0.085, 0.93], [0.085, 0.845], [0.015, 0.805], [0.015, 0.76], [0.085, 0.68], [0.085, 0.595], [0.05, 0.58]])
SLEEVE = np.array([[0.05, 0.96], [0.1, 0.94], [0.1, 0.85], [0.1, 0.81], [0.1, 0.765], [0.1, 0.68], [0.1, 0.575], [0.05, 0.56]])
SLEEVE_LONG = 0.55
SLEEVE_ROUND = 0.1
SLEEVE_DROP = 0.03


def capped_beam(middle, way, long):
    across = np.cross(way, UP)
    half = long / 2
    turn = np.sin(np.linspace(0, np.pi / 2, 8))
    end = [(half - SLEEVE_LONG - 0.02, RIBBED, 1.0, 0.0), (half - SLEEVE_LONG, SLEEVE, 1.0, 0.0), (half - 0.3, SLEEVE, 1.0, 0.0), (half - 0.2, SLEEVE, 1.0, SLEEVE_DROP)]
    end += [(half - SLEEVE_ROUND * (1 - t), SLEEVE, np.sqrt(1 - t**2), SLEEVE_DROP) for t in turn]
    rings = []
    for u, shape, deep, drop in [(-u, *rest) for u, *rest in end[::-1]] + end:
        low = np.clip((0.7 - shape[:, 1]) / 0.12, 0, 1) * drop
        side = np.c_[shape[:, 0] * deep, shape[:, 1] - low]
        loop = np.r_[side, side[::-1] * [-1, 1], side[:1]]
        rings.append(middle + way * u + loop[:, :1] * across + loop[:, 1:] * UP)
    p = np.stack(rings)
    along = np.array([(q.mean(0) - middle) @ way for q in p]) + half
    around = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[len(p) // 2], axis=0), axis=1))]
    quads = np.stack([p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]], 2).reshape(-1, 4, 3)
    uv = np.stack(np.broadcast_arrays(along[:, None], around[None]), -1)
    uv = np.stack([uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]], 2).reshape(-1, 2)
    normal = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    size = np.linalg.norm(normal, axis=1)
    quads, uv, normal = quads[size > 1e-9], uv[np.repeat(size > 1e-9, 4)], normal[size > 1e-9] / size[size > 1e-9, None]
    if (normal * (quads.mean(1) - middle - UP * 0.765)).sum() < 0:
        normal = -normal
    base = np.arange(len(quads))[:, None] * 4
    return hardware.wound(quads.reshape(-1, 3), uv, np.repeat(normal, 4, 0), np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]))


def kerbstone(path, high, dem, origin, wide=0.35, ramp=0.45):
    long = np.linalg.norm(path[-1, :2] - path[0, :2])
    at = np.unique(np.r_[0, ramp, np.arange(ramp, long - ramp, 0.4), long - ramp, long]) / long
    foot = grounded(path[0, :2] + (path[-1, :2] - path[0, :2]) * at[:, None], dem, origin)
    tall = np.where((at == 0) | (at == 1), 0.01, high)
    across = hardware.unit(np.cross(foot[-1] - foot[0], UP)) * wide / 2
    top = foot + UP * tall[:, None]
    along = at * long / 4
    out = []
    for low, up, normal, v in ((top - across, top + across, UP, (0.0, 1.0)), (foot - UP * 0.1 - across, top - across, -across, (0.0, 0.1)), (foot - UP * 0.1 + across, top + across, across, (0.9, 1.0))):
        p = np.stack([low, up], 1).reshape(-1, 3)
        uv = np.stack([np.tile(v, len(low)), np.repeat(along, 2)], -1)
        out.append(hardware.wound(p, uv, np.tile(hardware.unit(normal), (len(p), 1)), hardware.lattice(len(low), 2)))
    return {"gutter_plain": out}


def movable(a, b, face, style):
    way = hardware.unit(b - a)
    across = np.cross(way, UP)
    axes = (way, UP, across)
    long = np.linalg.norm(b - a)
    middle = (a + b) / 2
    beam = long - 0.1
    made = {"sill_rust": [hardware.block(middle + across * k * 0.15 + UP * 0.14, axes, (long, 0.32, 0.02)) for k in (-1, 1)] + [hardware.block(middle + UP * 0.14, axes, (long, 0.02, 0.28))]}
    made["beam_white"] = [capped_beam(middle, way, beam)]
    feet = [middle + way * k * (long / 2 - 0.45) for k in ((-1, 0, 1) if long > 3 else (-1, 1))]
    made["post_white"] = [hardware.rod(foot + UP * 0.14, foot + UP * 0.62, 0.057, 14) for foot in feet]
    made["steel"] = [
        hardware.lathe(middle + way * end * (beam / 2 - far) + across * side * 0.1 + UP * high, across * side, [0.016, 0.014, 0.0], [0.0, 0.008, 0.011], 6)
        for end in (-1, 1) for far in (0.24, 0.46) for side in (-1, 1) for high in (0.9, 0.62)
    ]
    if style:
        at = middle + way * (-1 if style == "left" else 1) * (long / 2 - 0.35)
        made["pole_white"] = [hardware.rod(at + UP * 0.93, at + UP * 1.55, 0.02, 8)]
        made[f"sign_chevron_{style}"] = [picture(at + UP * 1.32 + face * 0.04, face, 0.3, 0.42)]
    elif long > 3:
        at = middle - face * 0.13
        made["pole_white"] = [hardware.rod(at + UP * 0.15, at + UP * 1.14, 0.022, 8)]
        made["band_orange"] = [hardware.rod(at + UP * 1.14, at + UP * 1.22, 0.03, 8)]
    return made


REACH = 1.5


def cloth(centre, face, wide, high, wave=0.045, over=10):
    right = np.cross(UP, face)
    u = np.linspace(0, 1, over + 1)
    sway, slope = wave * (1 - np.cos(3 * np.pi * u)), wave * 3 * np.pi * np.sin(3 * np.pi * u) / wide
    p = np.stack([centre + right * wide * (at - 0.5) + face * (0.006 + bend) + UP * high * (0.5 - v) for at, bend in zip(u, sway) for v in (0.0, 1.0)])
    n = hardware.unit(np.repeat(face - np.outer(slope, right), 2, 0))
    uv = np.stack([np.repeat(u, 2), np.tile([0.0, 1.0], over + 1)], 1)
    return hardware.wound(p, uv, n, hardware.lattice(over + 1, 2))


def nobori(foot, low, face, style):
    wide, high, _ = NOTICES[style]
    right, centre = np.cross(UP, face), foot + UP * (low + high / 2)
    hem, top = foot - right * (wide / 2 + 0.03), low + high + 0.06
    p, uv, n, tris = cloth(centre, face, wide, high)
    made = {f"sign_{style}": [(p, uv, n, tris), hardware.wound(p - face * 0.012, uv * [-1, 1] + [1, 0], -n, tris.copy())]}
    rings = [hardware.block(hem + UP * (low + high * k) + right * 0.018, (right, UP, face), (0.05, 0.045, 0.034)) for k in (0.03, 0.28, 0.53, 0.78, 0.97)]
    made["trim_white"] = [hardware.rod(hem - UP * 0.4, hem + UP * (top + 0.03), 0.014, 10), hardware.rod(hem + UP * top, hem + UP * top + right * (wide + 0.05), 0.008, 8), *rings]
    return made


def hung(foot, low, face, style):
    wide, high, _ = NOTICES[style]
    right, centre = np.cross(UP, face), foot + UP * (low + high / 2)
    axes, post_at = (right, UP, face), foot - right * (wide / 2 + 0.1)
    made = {f"sign_{style}": [picture(centre + face * 0.075, face, wide, high), picture(centre - face * 0.075, -face, wide, high)]}
    made["trim_white"] = [hardware.block(centre, axes, (wide + 0.05, high + 0.05, 0.14)), hardware.rod(post_at - UP * 0.6, post_at + UP * (low + high + 0.1), 0.057, 16)]
    made["steel"] = [hardware.block(post_at + right * 0.05 + UP * (low + high * k), axes, (0.13, 0.07, 0.13)) for k in (0.1, 0.5, 0.9)]
    made["steel"] += [hardware.block(post_at + UP * 0.01, axes, (0.24, 0.03, 0.24))]
    return made


def notice(foot, low, face, style):
    if style in FLAGS:
        return nobori(foot, low, face, style)
    if style in HUNG:
        return hung(foot, low, face, style)
    wide, high, legs = NOTICES[style]
    right = np.cross(UP, face)
    centre = foot + UP * (low + high / 2)
    double, held = style in DOUBLE, legs or low < 0.5
    deep = 0.11 if double and held else 0.05 if double else 0.03
    made = {f"sign_{style}": [picture(centre + face * (deep / 2 + 0.005), face, wide, high)], "steel": [hardware.block(centre, (right, UP, face), (wide, high, deep))]}
    if double:
        made.setdefault(f"sign_{style}" + "_back" * (style in TURNED), []).append(picture(centre - face * (deep / 2 + 0.005), -face, wide, high))
    back = 0.0 if double else deep / 2 + 0.045
    if held:
        made["steel"] += [hardware.rod(foot + right * k * wide * 0.38 - UP * 0.6 - face * back, centre + right * k * wide * 0.38 + UP * high * 0.4 - face * back, 0.04, 12) for k in (-1, 1)]
        if not double:
            made["steel"] += [hardware.block(centre + UP * high * k - face * (deep / 2 + 0.012), (right, UP, face), (wide * 0.92, 0.04, 0.024)) for k in (-0.32, 0.32)]
    return made


def arched(foot, high, face, style, wide=3.0, thick=0.4, rise=0.35):
    right = np.cross(UP, face)
    a = np.linspace(-1, 1, 21)
    top = np.c_[a * wide / 2, high - rise * a**2]
    ring = np.r_[[[-wide / 2, 0.0]], top, [[wide / 2, 0.0]]]
    p = foot + UP * 0.25 + ring[:, :1] * right + ring[:, 1:] * UP
    uv = np.c_[ring[:, 0] / wide + 0.5, 1 - ring[:, 1] / high]
    k = np.arange(1, len(ring) - 1)
    fan = np.c_[np.zeros(len(k), int), k, k + 1]
    front, back = p + face * thick / 2, p - face * thick / 2
    rim = np.stack([front, back], 1).reshape(-1, 3)
    out = np.gradient(ring, axis=0)
    out = hardware.unit(np.c_[-out[:, 1], out[:, 0]])
    n = np.repeat(out[:, :1] * right + out[:, 1:] * UP, 2, 0)
    stone = [hardware.wound(back, uv, np.tile(-face, (len(p), 1)), fan.copy()), hardware.wound(rim, rim[:, [0, 1]] * 0.5, n, hardware.lattice(len(ring), 2))]
    stone.append(hardware.block(foot, (right, UP, face), (wide + 0.8, 0.5, thick + 0.7)))
    return {f"sign_{style}": [hardware.wound(front, uv, np.tile(face, (len(p), 1)), fan)], "grave": stone}


def column(foot, high, face, style, wide=0.8):
    right = np.cross(UP, face)
    axes = (right, UP, face)
    count = max(round(high / 0.45), 1)
    tall = high / count
    made = {"grave": [hardware.block(foot + UP * (k + 0.5) * tall, axes, (wide - 0.06 * (k % 2), tall - 0.02, wide - 0.06 * (k % 2))) for k in range(count)]}
    made["grave"] += [hardware.block(foot - UP * 0.3, axes, (wide, 0.7, wide)), hardware.block(foot + UP * (high + 0.06), axes, (wide + 0.12, 0.12, wide + 0.12))]
    if style:
        made["grave"].append(hardware.block(foot + UP * (high + 0.3), axes, (0.95, 0.36, 0.2)))
        made[f"sign_{style}"] = [picture(foot + UP * (high + 0.3) + face * 0.105, face, 0.93, 0.34)]
    return made


def seen(foot, face, wide, reach=7.0):
    out, along = np.array([face[0], -face[2]]), np.array([-face[2], -face[0]])
    return foot + np.array([along * k * wide / 2 + out * d for d, k in ((-0.3, -1), (-0.3, 1), (reach, 1.4), (reach, -1.4))])


def yards(things, origin):
    out = [yard.outline(thing.points[:, :2], thing.high, 0.3) + origin for thing in things if thing.kind == "apron"]
    return out + [thing.points[:, :2] + origin for thing in things if thing.kind == "office"]


def forecourts(things):
    return [yard.outline(thing.points[:, :2], thing.high) for thing in things if thing.kind == "apron" and thing.style == "gas_slab"]


def views(things, road, rows, origin, crown=4.0):
    wide = {"monument": 3.4, "column": 1.2, "infoboard": 3.0}
    signs = [seen(t.points[0, :2] + origin, heading(t.facing), wide.get(t.kind) or NOTICES[t.style][0] + (crown if t.style.startswith("ad_") else 1.0), 10.0 if t.style.startswith("ad_") else 7.0) for t in things if t.kind in ("notice", *wide)]
    for row in rows:
        if row.kind == "sign":
            at = roadside.beside(road, row.side, np.array([row.start]), row.offsets[:1])[0][0]
            signs.append(seen(at, roadside.oncoming(road, row), 2.0))
    return signs


def graves(path, high, dem, origin):
    foot = grounded(evened(path, 1.3), dem, origin)
    way = hardware.unit((foot[-1] - foot[0]) * [1, 0, 1])
    axes = (way, UP, np.cross(way, UP))
    parts = []
    for k, at in enumerate(foot):
        tall = high * (0.85 + 0.3 * (k * 7 % 5) / 4)
        parts += [hardware.block(at + UP * 0.12, axes, (1.0, 0.5, 1.1)), hardware.block(at + UP * 0.45, axes, (0.55, 0.25, 0.55)), hardware.block(at + UP * (0.55 + tall / 4), axes, (0.3, tall / 2, 0.3))]
    return {"grave": parts}


def rims(foot):
    side = np.cross(hardware.unit((foot[-1] - foot[0]) * [1, 0, 1]), UP) * PANEL / 2
    return side, -side


def solar(path, high, dem, origin):
    foot = grounded(evened(path, 4.0), dem, origin)
    way = hardware.unit(foot[-1] - foot[0])
    side = np.cross(way, UP) * PANEL / 2
    side = side if side[2] > 0 else -side
    low, top = foot + side + UP * 0.7, foot - side + UP * high
    faces = [np.array([a, b, c, d]) for a, b, c, d in zip(low[:-1], low[1:], top[1:], top[:-1])]
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    n = hardware.unit(np.cross(way, top[0] - low[0]))
    n = n if n[1] > 0 else -n
    quad = np.array([[0, 1, 2], [0, 2, 3]])
    legs = [hardware.rod(a - UP * 0.4, b, 0.03, 6) for a, b in zip(foot + side, low)]
    tall = [hardware.rod(a - UP * 0.4, b, 0.03, 6) for a, b in zip(foot - side, top)]
    return {"panel": [hardware.wound(f, uv, np.tile(n, (4, 1)), quad.copy()) for f in faces], "steel": legs + tall + [hardware.wound(f - UP * 0.04, uv, np.tile(-n, (4, 1)), quad.copy()) for f in faces]}


@dataclass(frozen=True)
class Slab:
    foot: np.ndarray
    crest: np.ndarray
    back: np.ndarray
    along: np.ndarray
    fixed: bool = False


def slabbed(path, reach, dem, origin):
    path = np.asarray(path, float)
    foot = settled(path[:, :2], 1.0, dem, origin)
    way = hardware.unit(np.gradient(foot, axis=0) * [1, 0, 1])
    back = hardware.unit(np.cross(UP, way))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))]

    def levels(turn, out):
        spots = foot[:, None, [0, 2]] + turn * back[:, None, [0, 2]] * out[None, :, None]
        return dem.sample(spots[..., 0].ravel() + origin[0], origin[1] - spots[..., 1].ravel()).reshape(len(foot), -1)

    out = np.arange(0.0, reach + 0.01, 0.25)
    behind = [levels(turn, out) for turn in (1, -1)]
    back = back * (1, -1)[int(np.nanmedian(behind[1][:, -1]) > np.nanmedian(behind[0][:, -1]))]
    front = levels(1, -np.arange(0.0, FRONT, 0.2))
    foot[:, 1] = trend(along, np.nanmin(np.c_[front, foot[:, 1]], axis=1), 4.0)
    if path.shape[1] > 2:
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))]
        top = np.interp(along / along[-1], run / run[-1], path[:, 2])
        return Slab(foot, foot + UP * top[:, None] + back * STEEP * top[:, None], back, along, True)
    bank = np.nan_to_num(levels(1, out), nan=-1e3) - foot[:, 1:2]
    top = np.maximum(bank.max(1), 0.4)
    lean = out[np.argmax(bank >= top[:, None] - np.maximum(0.15, 0.08 * top[:, None]), axis=1)]
    top, lean = trend(along, top, 3.0) + 0.1, np.maximum(trend(along, lean, 3.0), top * 0.2)
    return Slab(foot, foot + UP * top[:, None] + back * lean[:, None], back, along)


def strip(slab, front, behind, origin):
    low, high = slab.foot - slab.back * front, slab.crest + slab.back * behind
    ring = np.concatenate([low, high[::-1]])
    return np.c_[ring[:, 0] + origin[0], origin[1] - ring[:, 2]]


def cells(raster, ring, origin):
    row, col = raster.index(ring[:, 0], ring[:, 1])
    y, x = np.mgrid[int(row.min()) : int(row.max()) + 2, int(col.min()) : int(col.max()) + 2].reshape(2, -1)
    at = np.c_[raster.west + (x + 0.5) * raster.cell, raster.north - (y + 0.5) * raster.cell]
    held = inside_polygon(at, ring)
    return y[held], x[held], np.c_[at[:, 0] - origin[0], origin[1] - at[:, 1]][held]


def backed(raster, things, origin=ORIGIN, rise=0.15):
    array = raster.array.copy()
    for thing in things:
        slab = thing.extra.get("slab") if thing.kind == "masonry" else None
        if slab is None:
            continue
        for front, behind, more in ((0.5, -np.linalg.norm((slab.crest - slab.foot) * [1, 0, 1], axis=1)[:, None], rise), (0.0, CAPPED, -0.25)):
            y, x, at = cells(raster, strip(slab, front, behind, origin), origin)
            array[y, x] = np.fmin(array[y, x], slab.foot[cKDTree(slab.foot[:, [0, 2]]).query(at)[1], 1] + more)
    return type(raster)(array, raster.west, raster.north, raster.cell)


def terraced(raster, things, origin=ORIGIN):
    array, out = raster.array.copy(), []

    def within(ring):
        return cells(raster, ring, origin)

    for thing in things:
        if thing.kind != "masonry":
            out.append(thing)
            continue
        slab = slabbed(thing.points, thing.base, raster, origin)
        out.append(replace(thing, extra={**thing.extra, "slab": slab}))
        for front, behind, sink in ((FRONT, -np.linalg.norm((slab.crest - slab.foot) * [1, 0, 1], axis=1)[:, None], 0.0), (0.0, 0.05, 0.25)):
            y, x, at = within(strip(slab, front, behind, origin))
            array[y, x] = np.fmin(array[y, x], slab.foot[cKDTree(slab.foot[:, [0, 2]]).query(at)[1], 1] - sink)
        if slab.fixed:
            y, x, at = within(strip(replace(slab, foot=slab.crest), -0.05, max(2.0, 1.1 * float(np.ptp(np.c_[slab.foot[:, 1], slab.crest[:, 1]], axis=1).max())), origin))
            array[y, x] = np.fmax(array[y, x], slab.crest[cKDTree(slab.crest[:, [0, 2]]).query(at)[1], 1] - 0.06)
    return type(raster)(array, raster.west, raster.north, raster.cell), out


def stoned(low, high, along, sheet, step=0.07, proud=0.06):
    s = np.linspace(0, along[-1], max(round(along[-1] / step), 2))
    low, high = (np.stack([np.interp(s, along, line[:, k]) for k in range(3)], -1) for line in (low, high))
    slant = np.linalg.norm(high - low, axis=1)
    share = np.linspace(0, 1, max(round(slant.max() / step), 3))
    p = low[:, None] + (high - low)[:, None] * share[None, :, None]
    uv = np.stack(np.broadcast_arrays(s[:, None], slant[:, None] * (1 - share)), -1) / sheet
    normal = hardware.unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    normal = normal * np.sign((normal * ((low - high) * [1, 0, 1])[:, None]).sum(-1, keepdims=True))
    height, _ = boulders.cobbles(uv[..., 0], uv[..., 1])
    p = p + normal * (proud * height * np.clip((1 - share) / 0.06, 0, 1))[..., None]
    return hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3), hardware.lattice(*p.shape[:2]))


def masonry(path, reach, style, dem, origin, slab=None, sheet=None):
    skin, *more = style.split("+")
    sheet = sheet or {"cobble": 2.2}.get(skin, COARSE)
    slab = slab or slabbed(path, reach, dem, origin)
    foot, crest, back, along = slab.foot, slab.crest, slab.back, slab.along
    way = hardware.unit(np.gradient(foot, axis=0) * [1, 0, 1])
    top, lean = crest[:, 1] - foot[:, 1], np.linalg.norm((crest - foot) * [1, 0, 1], axis=1)
    p = np.stack([foot - UP * 0.5, foot, crest, crest + back * 0.35, crest + back * 0.35 - UP * 0.6], 1)
    slant = np.hypot(top, lean)
    v = np.stack([slant + 0.5, slant, np.zeros(len(foot)), np.full(len(foot), -0.35), np.full(len(foot), -0.95)], 1)
    uv = np.stack([np.repeat(along[:, None], 5, 1), v], -1) / sheet
    n = hardware.unit(-back * top[:, None] + UP * lean[:, None])
    normals = np.stack([n, n, hardware.unit(n + UP), np.tile(UP, (len(foot), 1)), back], 1)
    if skin == "cobble":
        parts = [stoned(p[:, 0], crest, along, sheet), hardware.wound(p[:, 2:].reshape(-1, 3), uv[:, 2:].reshape(-1, 2), normals[:, 2:].reshape(-1, 3), hardware.lattice(len(p), 3))]
    else:
        parts = [hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), normals.reshape(-1, 3), hardware.lattice(len(p), 5))]
    for i, turn in ((0, -1), (-1, 1)):
        ring = np.r_[p[i], [[p[i, 4, 0], p[i, 0, 1], p[i, 4, 2]]]]
        flat = np.c_[(ring - ring[0]) @ back[i], ring[2, 1] - ring[:, 1]] / sheet
        parts.append(hardware.wound(ring, flat, np.tile(way[i] * turn, (6, 1)), np.array([[0, 1, 5], [1, 4, 5], [1, 2, 4], [2, 3, 4]])))
    made = {f"face_{skin}": parts}
    line = crest + back * 0.16
    if "cap" in more:
        made["wall_aged"] = [part for a, b, run in zip(line[:-1], line[1:], along, strict=False) for part in forecourt.walled(a, b, -0.06, 0.12, 0.42, garden.AGED, run)]
    if "pickets" in more:
        made["sash_dark"] = pavement.pickets(line[::2])["pipe_white"]
    if "ivy" in more:
        made |= hanging(foot, crest, n, along)
    return made, foot


def hanging(foot, crest, n, along):
    rng = np.random.default_rng(int(abs(foot[0, 0] * 31 + foot[0, 2] * 17)))
    out = {"spray_dark": [], "spray_fresh": []}
    at = 0.6
    while at < along[-1] - 0.6:
        wide, share = rng.uniform(1.0, 2.6), rng.uniform(0.25, 1.0) ** 1.3
        x = np.clip(np.linspace(at - wide / 2, at + wide / 2, 9), 0, along[-1])
        low, high, face = (np.stack([np.interp(x, along, line[:, k]) for k in range(3)], -1) for line in (foot, crest, n))
        edge = share * np.clip(np.sin(np.linspace(0.12, 0.88, 9) * np.pi) + gaussian_filter1d(rng.normal(size=9), 0.8) * 0.35, 0.12, 1.0)
        down = np.linspace(-0.06, 1, 9)[:, None] * edge[None]
        p = high + (low - high) * down[..., None] + face * 0.1
        out["spray_dark" if rng.random() < 0.6 else "spray_fresh"].append(roadside.leaves(p.transpose(1, 0, 2)[:, ::-1], np.tile(face[:, None], (1, 9, 1)), rng))
        at += wide * rng.uniform(0.3, 1.0)
    return {name: parts for name, parts in out.items() if parts}


def retaining(path, high, style, dem, origin):
    foot = settled(path, 1.0, dem, origin)
    way = np.gradient(foot, axis=0) * [1, 0, 1]
    back = hardware.unit(np.cross(UP, way))
    centre = dem.sample(foot[:, 0] + origin[0] + back[:, 0] * 2.5, origin[1] - foot[:, 2] - back[:, 2] * 2.5)
    other = dem.sample(foot[:, 0] + origin[0] - back[:, 0] * 2.5, origin[1] - foot[:, 2] + back[:, 2] * 2.5)
    if np.median(other) > np.median(centre):
        back, centre = -back, other
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))]
    rise = trend(along, np.clip(centre - foot[:, 1] + 0.25, 0.4, high), 4.0)
    base, top = foot - UP * 0.5, foot + UP * rise[:, None] + back * 0.3 * rise[:, None]
    end = top + back * 1.6 - UP * 0.1
    end[:, 1] = np.minimum(end[:, 1], dem.sample(end[:, 0] + origin[0], origin[1] - end[:, 2]) - 0.1)
    p = np.stack([base, top, end], 1)
    uv = np.stack([np.stack([along, np.full(len(p), v)], 1) / (COARSE if style == "dark" else 2.0) for v in (0.0, -high, -high - 1.6)], 1)
    n = np.repeat(-back, 3, 0) + np.tile([[0, 0.2, 0], [0, 0.6, 0], [0, 3, 0]], (len(p), 1))
    ends = []
    for i, turn in ((0, -1), (-1, 1)):
        ring = np.r_[p[i], [[p[i, 2, 0], min(p[i, 0, 1], p[i, 2, 1]) - 0.5, p[i, 2, 2]]]]
        flat = np.c_[np.linalg.norm((ring - ring[0])[:, [0, 2]], axis=1), -ring[:, 1]] / 2.0
        ends.append(hardware.wound(ring, flat, np.tile(hardware.unit(way[i]) * turn, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])))
    return {f"face_{style}": [hardware.wound(p.reshape(-1, 3), uv.reshape(-1, 2), hardware.unit(n), hardware.lattice(len(p), 3)), *ends]}, foot + back * 0.3


def above(quad, dem, origin, clear=0.3):
    corner = quad[:, [0, 2]] * [1, -1] + origin
    return quad[:, 1].min() > dem.sample(corner[:, 0], corner[:, 1]).max() + clear


def covered(thing):
    ring = thing.points[:, :2]
    if thing.kind in ("hip", "house"):
        way = ring.mean(0) - ring
        ring = ring + way / np.linalg.norm(way, axis=1)[:, None] * EAVES * 1.41
    return thing, ring, thing.points[:, 2].min()


def port(thing, dem, origin, deep=1.2, over=0.35):
    foot = grounded(thing.points[:2], dem, origin)
    a, b = thing.points[0, :2], thing.points[1, :2]
    way = (b - a) / np.linalg.norm(b - a)
    side = np.array([-way[1], way[0]]) * deep
    a, b = a - way * 0.35, b + way * 0.35
    return np.array([a - side, b - side, b + side, a + side]), foot[:, 1].min() + thing.high + over


def hidden(quad, tops):
    middle = quad.mean(0) + hardware.unit(np.cross(quad[1] - quad[0], UP)) * 0.3
    return any(quad[:, 1].min() < top and inside_polygon(middle[None, [0, 2]] * [1, -1], ring)[0] for ring, top in tops)


def lamps(things, dem, origin):
    out = []
    for thing in things:
        if thing.kind == "store":
            out += shop.lamps(to_track(np.c_[thing.points[:, :2], np.zeros(len(thing.points))], (0, 0)), thing.base)
        elif thing.kind == "tower":
            out += shop.tower_lamps(grounded(thing.points, dem, origin)[0], thing.high, heading(thing.facing), heading(thing.base))
        elif thing.kind == "canopy":
            out += station.lamps(thing)
        elif thing.kind == "premises":
            out += premises.lamps(thing)
        elif thing.kind == "booth":
            out.append((grounded(thing.points, dem, origin)[0] + UP * 2.05, -UP, 170, 4, 0.03))
    return out


def gathered(things, dem, origin, kit=None):
    made, hits = {}, []
    tops = [covered(thing) for thing in things if thing.kind in ("block", "hip", "house")]
    fronts = [port(thing, dem, origin) for thing in things if thing.kind == "garage"] + [port(thing, dem, origin, over=1.1) for thing in things if thing.kind == "oldshop"]
    for thing in things:
        face = heading(thing.facing)
        foot = None if thing.kind in ("block", "hip", "house") else to_track(thing.points, (0, 0)) if thing.kind in ("signal", "walk") and thing.points.shape[1] == 3 else grounded(thing.points, dem, origin)
        if thing.kind in ("block", "hip", "house"):
            others = [(ring, top) for other, ring, top in tops if other is not thing] + fronts
            got, skin = {"block": block, "hip": hip, "house": houses.house}[thing.kind](thing, lambda quad, others=others: above(quad, dem, origin) and not hidden(quad, others))
            hits += skin
        elif thing.kind == "gate":
            got = gate(foot, thing.high, thing.style)
            hits.append(roadside.barrier(foot))
        elif thing.kind in ("net", "rail"):
            got, line = net(thing.points, thing.high, dem, origin, kit, thing.style) if thing.kind == "net" else rail(thing.points, dem, origin)
            hits.append(roadside.barrier(line))
        elif thing.kind in ("graves", "solar"):
            got = {"graves": graves, "solar": solar}[thing.kind](thing.points, thing.high, dem, origin)
            hits += got["grave"] if thing.kind == "graves" else [roadside.barrier(foot + side, high=thing.high) for side in rims(foot)]
        elif thing.kind == "retaining":
            got, line = retaining(thing.points, thing.high, thing.style, dem, origin)
            hits.append(roadside.barrier(line))
        elif thing.kind == "masonry":
            got, line = masonry(thing.points, thing.base, thing.style, dem, origin, thing.extra.get("slab"))
            hits.append(roadside.barrier(line, high=2.0))
        elif thing.kind == "signal":
            style, plan = traffic.split(thing.style)
            got = traffic.wired(signal(foot[0], foot[1], thing.high, face, style), plan, style)
            hits += [] if "hung" in thing.style else [post(foot[0], 0.2)]
        elif thing.kind == "walk":
            style, plan = traffic.split(thing.style)
            got = beacon.walk(foot[0], thing.high, face, style, tip=foot[1], top=thing.base) if len(foot) > 1 else (beacon.walk if "_lit" in style else walk)(foot[0], thing.high, face, style)
            got = traffic.wired(got, plan, style)
            hits += [] if "shared" in thing.style else [post(foot[0], 0.15)]
        elif thing.kind == "notice" and thing.style in PLACED:
            wide, tall, _ = NOTICES[thing.style]
            got = closing.iron(foot[0], face, thing.style, facing_picture, on_ground(dem, origin), (wide, tall))
            hits.append(hardware.block(foot[0] + UP * tall / 2, (np.cross(UP, face), UP, face), (wide, tall + 1.0, 0.6)))
        elif thing.kind == "notice":
            got = notice(foot[0], thing.high, face, thing.style)
            legs = NOTICES[thing.style][2] or thing.high < 0.5
            right = np.cross(UP, face) * NOTICES[thing.style][0] * 0.38
            if thing.style in FLAGS or thing.style in HUNG:
                hits.append(post(foot[0] - right * 1.4, 0.12, 2.0))
            elif legs:
                hits += [post(foot[0] + right * k, 0.12, 2.0) for k in (-1, 1)]
            if thing.style not in (*FLAGS, *HUNG) and (legs or thing.high < REACH):
                wide, tall, _ = NOTICES[thing.style]
                hits.append(hardware.block(foot[0] + UP * (thing.high + tall - 0.5) / 2, (hardware.unit(right), UP, face), (wide, thing.high + tall + 0.5, 0.1)))
        elif thing.kind == "monument":
            got = arched(foot[0], thing.high, face, thing.style)
            hits.append(roadside.barrier(foot[0] + np.cross(UP, face) * np.array([[-1.5], [1.5]])))
        elif thing.kind == "column":
            got = column(foot[0], thing.high, face, thing.style)
            hits.append(post(foot[0], 0.8))
        elif thing.kind == "chain":
            foot = grounded(evened(thing.points, 3.5), dem, origin)
            got = closing.chained(foot, thing.high)
            hits.append(roadside.barrier(foot))
        elif thing.kind == "closure":
            foot = grounded(evened(thing.points, closing.GAP), dem, origin)
            got, ends = closing.closure(foot, face, facing_picture, on_ground(dem, origin), arrow=thing.style)
            for ahead in (0.0, closing.AHEAD):
                hits += closing.curtain(np.array(ends) + face * ahead, 1.0, 2.5)
        elif thing.kind == "barricade":
            right = np.cross(UP, face) * closing.BARRICADE[0] / 2
            got = {}
            for at in foot:
                for name, parts in closing.barricade(at, face).items():
                    got.setdefault(name, []).extend(parts)
                hits.append(roadside.barrier(np.array([at - right, at + right])))
            got["cone"] = [part for a, b in pairwise(foot) for part in closing.cone((a + b) / 2)]
        elif thing.kind == "movable":
            got = movable(foot[0], foot[1], face, thing.style)
            hits.append(roadside.barrier(foot[:2]))
        elif thing.kind == "store":
            got, walls_ = shop.store(to_track(np.c_[thing.points[:, :2], np.zeros(len(thing.points))], (0, 0)), thing.base, thing.high)
            hits += walls_
        elif thing.kind == "tower":
            got = shop.tower(foot[0], thing.high, face, heading(thing.base))
            hits.append(post(foot[0], 0.3))
        elif thing.kind == "deck":
            got = span.deck(to_track(thing.points, (0, 0)), thing.base, thing.high, thing.style)
        elif thing.kind == "parapet":
            foot = standing(thing.points, 2.35, dem, origin)
            got = garden.ornate(foot, thing.high)
            hits.append(roadside.barrier(foot, high=thing.high))
        elif thing.kind == "beams":
            foot = standing(thing.points, 2.0 if thing.style in ("slim", "loop") else 4.0, dem, origin)
            got = {"slim": garden.slim, "loop": span.looped}.get(thing.style, garden.beams)(foot, thing.high)
            hits.append(roadside.barrier(foot))
        elif thing.kind == "pipes":
            foot = settled(thing.points, 2.0, dem, origin)
            got = garden.railing(span.spaced(foot, 3.0), thing.high) if thing.style == "green" else shop.pipes(foot, thing.high, thing.style)
            hits.append(roadside.barrier(foot))
        elif thing.kind == "garden":
            foot = settled(thing.points, 2.0, dem, origin)
            got = garden.wall(foot, thing.high, thing.style)
            hits.append(roadside.barrier(foot, high=max(thing.high, 1.0)))
        elif thing.kind == "bridge":
            path = to_track(thing.points, (0, 0))
            got = span.bridge(path)
            hits += [roadside.barrier(span.shifted(path, x, span.WALK)) for x in (-span.RAIL, span.RAIL)]
        elif thing.kind == "portal":
            got = span.portal(foot[0], foot[1], thing.high, face, disc)
            hits += [post(at, 0.5) for at in foot[:2]]
        elif thing.kind == "arm":
            got = span.arm(foot[0], thing.high, heading(thing.base), face, thing.style, disc)
            hits.append(post(foot[0], 0.12))
        elif thing.kind == "topiary":
            got = {}
            for at in foot:
                for name, parts in garden.topiary(at, thing.base or 1.0, thing.high, thing.style).items():
                    got.setdefault(name, []).extend(parts)
                hits.append(post(at, (thing.base or 1.0) * 1.2, thing.high))
        elif thing.kind == "rock":
            got = garden.rock(foot[0], thing.base or 1.0, thing.high)
            hits.append(post(foot[0], (thing.base or 1.0) * 1.3, thing.high))
        elif thing.kind == "mirror":
            got = {name: part if isinstance(part, list) else [part] for name, part in hardware.curve_mirror(foot[0], face, thing.high).items()}
            hits.append(post(foot[0], 0.12))
        elif thing.kind == "garage":
            got = garden.garage(foot, thing.high, face, 0.0 if thing.style == "flush" else 0.35)
            hits += [roadside.barrier(foot, high=thing.high), *got["wall_concrete"]]
        elif thing.kind == "pickets":
            foot = standing(thing.points, 2.0, dem, origin)
            got = span.balustrade(foot, thing.high) if thing.style == "sky" else pavement.pickets(foot, thing.high)
            if thing.style == "black":
                got = {"sash_dark": got["pipe_white"]}
            hits.append(roadside.barrier(foot))
        elif thing.kind == "guide":
            got = crossing.guide(foot[0], thing.high, face, heading(thing.base), thing.style)
            hits.append(post(foot[0], 0.1))
        elif thing.kind == "guard":
            got = crossing.guard(foot[0], face, thing.style)
            hits.append(roadside.barrier(foot[0] + np.cross(UP, face) * np.array([[-1.15], [1.15]])))
        elif thing.kind == "discs":
            got = crossing.discs(foot[0], thing.high, face, thing.style, disc)
            hits += [] if thing.style.endswith("_bare") else [post(foot[0], 0.1)]
        elif thing.kind == "streetlight":
            got = crossing.streetlight(foot[0], thing.high, face, thing.style)
            hits.append(post(foot[0], 0.2))
        elif thing.kind == "route":
            got = crossing.route(foot[0], thing.high, face, thing.style)
            hits.append(post(foot[0], 0.17))
        elif thing.kind == "gantry":
            got = crossing.gantry(foot[0], thing.high, face, thing.style)
            hits.append(post(foot[0], 0.25))
        elif thing.kind == "stand":
            got = forecourt.stand(foot[0], face)
            hits.append(post(foot[0], 0.4, 1.2))
        elif thing.kind == "screen":
            foot = settled(thing.points, 2.0 if thing.style == "lattice" else 1.8, dem, origin)
            got = forecourt.lattice(foot, thing.high, face) if thing.style == "lattice" else forecourt.screen(foot, thing.high, face, thing.style or "panel")
            hits.append(roadside.barrier(foot))
        elif thing.kind == "cypress":
            got = {}
            for at in foot:
                for name, parts in forecourt.conifer(at, thing.base, thing.high, thing.style).items():
                    got.setdefault(name, []).extend(parts)
                hits.append(post(at, 0.3))
        elif thing.kind in ("meters", "feeder"):
            got = getattr(forecourt, thing.kind)(foot[0], face)
            hits += [post(foot[0] + face * 0.2, 0.4, 2.2)] if thing.kind == "feeder" else []
        elif thing.kind == "busstop":
            got = transit.stop(foot[0], thing.high, face, thing.style)
            hits.append(post(foot[0], 0.2, 2.0))
        elif thing.kind == "rubble":
            got = forecourt.rubble(foot[0], int(thing.base))
        elif thing.kind == "hose":
            got = {"orange": [hardware.rod(foot[0] + UP * 0.05, foot[1] + UP * 0.05, 0.03, 10)]}
        elif thing.kind == "charger":
            got = forecourt.charger(foot[0], face)
            right = np.cross(UP, face)
            hits.append(roadside.barrier(foot[0] + right * np.array([[-1.2], [1.2]]) + face * 0.2, high=1.6))
        elif thing.kind == "floodlight":
            got = forecourt.lamp(foot[0], thing.high, face)
            hits.append(post(foot[0], 0.14))
        elif thing.kind == "apron":
            got = forecourt.apron(thing.points, thing.high, thing.style, dem, origin)
        elif thing.kind in corners.KINDS:
            got, more = corners.built(thing, foot, face, picture)
            hits += more
        elif thing.kind == "logs":
            long, wide = (float(v) for v in thing.style.split("x"))
            got = lumber.logs(foot[0], face, long, wide, thing.high)
            hits.append(hardware.block(foot[0] + UP * thing.high / 2, (np.cross(UP, face), UP, face), (long, thing.high, wide * 0.8)))
        elif thing.kind == "oldpump":
            got = station.pump(foot[0] - UP * 0.16, face, thing.base, thing.style)[0]
            hits.append(hardware.block(foot[0] + UP * 1.1, (np.cross(UP, face), UP, face), (thing.base, 2.2, 0.55)))
        elif thing.kind == "crate":
            got = lumber.crate(foot[0], face, thing.base, thing.high)
            hits.append(hardware.block(foot[0] + UP * thing.high / 2, (np.cross(UP, face), UP, face), (thing.base, thing.high, 1.2)))
        elif thing.kind == "cones":
            got = lumber.cones(foot)
        elif thing.kind == "sill":
            got = forecourt.sill(thing.points, thing.high, dem, origin)
        elif thing.kind == "ivy":
            got, _ = yard.ivy(thing.points, thing.base, thing.high, dem, origin)
        elif thing.kind == "bed":
            got, line = forecourt.bed(thing.points, thing.base, thing.high, dem, origin)
            hits.append(roadside.barrier(line, high=thing.high))
        elif thing.kind == "gatepost":
            got = gatepost(foot[0], thing.high, face, thing.style)
            hits.append(post(foot[0], 0.85))
        elif thing.kind == "pillar":
            got = {"fence": [hardware.block(foot[0] + UP * (thing.high - 0.6) / 2, ([1, 0, 0], UP, [0, 0, 1]), (PILLAR, thing.high + 0.6, PILLAR))]}
            hits.append(post(foot[0], PILLAR))
        elif thing.kind == "ditch":
            got, lips = yard.ditch(thing.points, thing.high, dem, origin, thing.extra.get("levels"))
            hits += [roadside.barrier(lip, low=-2.2) for lip in lips]
        elif thing.kind == "mound":
            got, line = (yard.bushes if thing.style == "bushes" else yard.mound)(thing.points, thing.base, thing.high, dem, origin)
            hits.append(roadside.barrier(line, high=thing.high))
        elif thing.kind == "weeds":
            got = yard.weeds(thing.points, thing.base, thing.high, dem, origin)
        elif thing.kind == "cover":
            got = yard.laid(yard.cover(foot[0], face, thing.style), foot[0][1], dem, origin)
        elif thing.kind == "delineator":
            got = delineator(foot, thing.high, thing.style, face)
        elif thing.kind == "kerbstone":
            got = kerbstone(thing.points, thing.high, dem, origin)
        elif thing.kind in premium.KINDS:
            foot = settled(thing.points, 2.0, dem, origin) if thing.kind == "parting" else foot
            got, more = premium.built(thing, foot, face)
            hits += more
        elif thing.kind in wayside_d.KINDS:
            foot = settled(thing.points, 2.0, dem, origin) if thing.kind in wayside_d.LINES else foot
            got, more = wayside_d.built(thing, foot, face)
            hits += more
        elif thing.kind in wayside_g.KINDS:
            foot = settled(thing.points, 1.0 if thing.kind == "whiterail" else 2.0, dem, origin) if thing.kind in wayside_g.LINES else foot
            got, more = wayside_g.built(thing, foot, face)
            hits += more
        elif thing.kind in wayside_f.KINDS:
            got, more = wayside_f.built(thing, foot, face)
            hits += more
        elif thing.kind in wayside_e.KINDS:
            got, more = wayside_e.built(thing, foot, face)
            hits += more
        elif thing.kind in crossroads.KINDS:
            got, more = crossroads.built(thing, foot, face)
            hits += more
        elif thing.kind == "plant":
            got, more = plant.built(thing, foot, face)
            hits += more
        elif thing.kind == "stock":
            got = plant.stock(foot, thing.base, thing.high, thing.style)
            way = foot[1] - foot[0]
            hits.append(hardware.block(foot.mean(0) + UP * thing.high / 2, (hardware.unit(way * [1, 0, 1]), UP, hardware.unit(np.cross(way, UP))), (np.linalg.norm(way), thing.high, thing.base)))
        elif thing.kind == "workshop":
            long = np.linalg.norm(foot[1] - foot[0])
            at = (foot[0] + foot[1]) / 2
            got = plant.workshop(at, long, thing.base, face, thing.high)
            for x in (-0.5, 0.5):
                line = at + np.cross(np.array([0.0, 1.0, 0.0]), face) * x * long
                hits.append(roadside.barrier(np.array([line, line - face * thing.base]), high=2.2))
            hits.append(roadside.barrier(at - face * thing.base + np.cross(UP, face) * np.array([[-0.5], [0.5]]) * long, high=2.2))
        elif thing.kind == "namestone":
            got = plant.namestone(foot[0], face, thing.high)
            hits.append(roadside.barrier(foot[0] + np.cross(np.array([0.0, 1.0, 0.0]), face) * np.array([[-1.8], [0.0], [1.8]]), high=thing.high))
        elif thing.kind == "covered":
            got = kits.covered(kit, foot[0], foot[1], thing.style) if kit else {}
            hits += [post(foot[0] * (1 - k) + foot[1] * k, 0.85, 1.4) for k in (0.1, 0.5, 0.9)]
        elif thing.kind == "vending":
            got = plant.vending(foot[0], face)
            hits.append(post(foot[0], 0.95, 1.9))
        elif thing.kind == "booth":
            got = plant.booth(foot[0], face)
            hits.append(post(foot[0], 0.9, 2.2))
        elif thing.kind == "premises":
            got, more = premises.built(thing)
            hits += more
        elif thing.kind in station.KINDS:
            got, more = station.built(thing, foot, face)
            hits += more
        elif thing.kind == "services":
            a, b = to_track(np.c_[thing.points[:, :2], np.zeros(2)], (0, 0)) - face * facade.LEDGE / 2
            got = facade.services(a, b, thing.base, thing.high, face)
        elif thing.kind == "pole":
            got = roadside.mast(foot[0], face, foot[0][1], thing.high, thing.style, kit)
            hits.append(post(foot[0], 0.3))
        elif thing.kind == "stairs":
            got = stairs.stairs(foot * [1, 0, 1] + UP * thing.points[:, 2:], thing.high)
            level = foot * [1, 0, 1] + UP * thing.points[:, 2:]
            across = np.cross(UP, hardware.unit((level[1] - level[0]) * [1, 0, 1])) * thing.high / 2
            hits += closing.curtain(np.array([level[0] - across, level[0] + across]), 0.5, 2.5)
        elif thing.kind == "stay":
            got = stays.stay(foot[0], foot[1], thing.high)
            hits.append(post(foot[0], 0.15, 1.6))
        elif thing.kind == "solarpost":
            got = stays.solar(foot[0], thing.high, face)
            hits.append(post(foot[0], 0.12))
        elif thing.kind == "wire":
            got = {"wire": roadside.wires(foot + UP * thing.points[:, 2:])}
        else:
            raise ValueError(f"unknown structure: {thing.kind}")
        for name, group in got.items():
            made.setdefault(name, []).extend(group)
    return made, hits
