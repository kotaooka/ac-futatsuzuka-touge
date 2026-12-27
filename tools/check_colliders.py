import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from check_objects import BATCH, Report, cast, family, sampled, scene, timed
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]

from futatsuzuka import akigawa, hardware, junction, structures
from futatsuzuka.grid import ORIGIN
from futatsuzuka.kn5 import SOLID, read_kn5
from futatsuzuka.mesh import inside_polygon, inside_road

SOFT = ("OBJ_wire", "OBJ_net", "OBJ_spray", "OBJ_tuft", "OBJ_white", "OBJ_yellow", "OBJ_manhole", "OBJ_gutter", "OBJ_flag", "OBJ_fence_parts", "OBJ_pole_parts", "OBJ_arm", "OBJ_lamp")


def stretched(mesh, high=400.0):
    points = mesh.points.astype(float).copy()
    points[::2, 1] -= high
    points[1::2, 1] += high
    return SimpleNamespace(name=mesh.name, points=points, triangles=mesh.triangles)


def land_across(thing, half=None):
    a = np.radians(thing.facing)
    wide = half or structures.NOTICES[thing.style][0] / 2
    return thing.points[0, :2] + np.linspace(-wide, wide, 60)[:, None] * [np.cos(a), -np.sin(a)]


def clipped(road, use):
    return SimpleNamespace(**{name: getattr(road, name)[use] for name in ("centre", "left", "right", "heights", "s")})


def beside(mesh, line, reach):
    points, tris = mesh.points.astype(float), mesh.triangles.astype(int)
    flat = np.c_[points[:, 0] + ORIGIN[0], ORIGIN[1] - points[:, 2]]
    middle = flat[tris].mean(1)
    size = np.linalg.norm(flat[tris] - middle[:, None], axis=2).max(1)
    return points, tris[line.query(middle)[0] < size + reach]


def tenths(points):
    cell = np.rint(points * 10).astype(np.int64) + (1 << 20)
    key = np.unique((cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2])
    return (np.stack([key >> 42, (key >> 21) & 0x1FFFFF, key & 0x1FFFFF], 1) - (1 << 20)) / 10


def nearest(points, spots, reach):
    around = cKDTree(spots)
    some = [points[first : first + BATCH] for first in range(0, len(points), BATCH)]
    kept = [part[np.isfinite(around.query(part, distance_upper_bound=reach, workers=-1)[0])] for part in some]
    return cKDTree(np.concatenate(kept)).query(spots)[0]


def unshown(spots, meshes, reach=0.6, cell=2.0):
    if not len(spots):
        return np.zeros(0, bool)
    cells = np.unique(np.floor(spots[:, [0, 2]] / cell).astype(int), axis=0)
    centres = cKDTree((cells + 0.5) * cell * [1, -1] + ORIGIN)
    left = np.ones(len(spots), bool)
    for m in meshes:
        flat = m.points[:, [0, 2]] * [1, -1] + ORIGIN
        half = np.hypot(*np.ptp(flat, axis=0)) / 2
        if centres.query((flat.max(0) + flat.min(0)) / 2)[0] > half + 2 * cell:
            continue
        points, tris = beside(m, centres, 2 * cell)
        some = np.flatnonzero(left)
        if not len(tris) or not len(some):
            continue
        q = sampled(points, tris, 0.25)[0]
        left[some[cKDTree(q).query(spots[some], distance_upper_bound=reach)[0] < reach]] = False
    return left


def main():
    parts = [(read_kn5(next((ROOT / "build").glob(f"*/*_{name}.kn5"))), pickle.loads((ROOT / "cache" / f"{kept}.pkl").read_bytes())["road"], junction.load(ROOT / folder / "junctions.json").values()) for name, kept, folder in (("ground", "road", "data"), ("akigawa", "akigawa", "data/akigawa"), ("circuit", "circuit", "data/circuit"))]
    branches = [clipped(part[1], (part[1].s > low) & (part[1].s < high)) for part, low, high in zip(parts[1:], (40, 20), (akigawa.END, parts[2][1].s[-1] - 30), strict=True)]
    model = SimpleNamespace(meshes=[m for part, _, _ in parts for m in part.meshes])
    solid = [m for m in model.meshes if m.name.startswith("1")]
    walls = [m for m in solid if m.name.startswith("1WALL")]
    road = parts[0][1]
    shapes = [shape for _, _, some in parts for shape in some]
    whole = SimpleNamespace(**{name: np.concatenate([getattr(road, name), *(getattr(branch, name) for branch in branches)]) for name in ("centre", "left", "right")}, s=np.concatenate([road.s, *(branch.s + 10000 * k for k, branch in enumerate(branches, 1))]))
    report = Report(whole, 8)
    began = time.time()
    print("（10000 を足した距離は秋川街道の a、20000 は 1 周の道の c）")
    floor, rim = scene([m for m in solid if not m.name.startswith("1WALL")]), scene([m for m in walls if m.name.startswith("1WALL_RIM")])

    def level(p):
        return 900.0 - cast(floor, np.c_[p[:, 0], np.full(len(p), 900.0), p[:, 1]], (0, -1, 0))

    rows = np.arange(0, len(whole.s), 4)
    spots = np.concatenate([whole.right[rows] + (whole.left - whole.right)[rows] * f for f in (0.1, 0.5, 0.9)])
    for shape in shapes:
        g = np.stack(np.meshgrid(*[np.arange(a, b, 1.5) for a, b in zip(shape.min(0), shape.max(0), strict=True)]), -1).reshape(-1, 2)
        spots = np.concatenate([spots, g[inside_polygon(g, shape)]])
    at = np.c_[spots[:, 0] - ORIGIN[0], ORIGIN[1] - spots[:, 1]]
    y = level(at)
    report.tell("ゲームが感じない面（1 つの形で 65,535 面を超えた分）", [(float(len(m.triangles)), m.name, m.points[0]) for m in model.meshes if m.name.startswith("1") and len(m.triangles) > SOLID])
    report.tell("路面に穴がある所", [(1.0, "1ROAD", np.array([p[0], 0.0, p[1]])) for p in at[~np.isfinite(y)]])
    tall = scene([stretched(m) for m in walls if m.name.startswith("1WALL_RIM")])
    origin = np.c_[at[:, 0], y + 0.6, at[:, 1]]
    turns = np.radians(np.arange(0, 360, 5.0))
    ways = np.c_[np.cos(turns), np.zeros(len(turns)), np.sin(turns)]
    gone, open_ways = [], 0

    def looked(way):
        flat = np.min([cast(some, origin + [0, up, 0], way, 1600.0) for some in (rim, floor) for up in (0.0, 0.3)], axis=0)
        high = cast(tall, origin, way, 1600.0)
        return [(1600.0, "外周", p) for p in origin[~np.isfinite(flat) & (high < 40)]], int((~np.isfinite(high)).sum())

    with ThreadPoolExecutor(8) as pool:
        for found, count in pool.map(looked, ways):
            gone += found
            open_ways += count
    twins = [m.points[m.triangles[hardware.doubled(m.points, m.triangles)]].mean(1) for m in walls]
    report.tell("同じ位置に重なった当たりの面", [(1.0, "1WALL", p) for p in np.concatenate(twins)])
    began = timed("rays", began)
    report.tell("外へ抜けられる向き", gone)
    report.tell("外周の壁の切れ目", [(1.0, "外周", origin[0])] * open_ways)
    line = cKDTree(np.concatenate([whole.centre, *shapes]))

    def kept(m):
        points, tris = beside(m, line, 25.1)
        if not len(tris):
            return np.zeros((0, 3))
        p = sampled(points, tris, 0.2)[0]
        return p[line.query(np.c_[p[:, 0] + ORIGIN[0], ORIGIN[1] - p[:, 2]], distance_upper_bound=26)[0] < 25]

    with ThreadPoolExecutor(8) as pool:
        p = np.concatenate(list(pool.map(kept, walls)))
    plan = np.c_[p[:, 0] + ORIGIN[0], ORIGIN[1] - p[:, 2]]
    began = timed("samples", began)
    high = p[:, 1] - level(p[:, [0, 2]])
    far = [thing for name in ("akigawa", "circuit") for thing in structures.load(ROOT / "data" / name / "structures.csv")]
    gates = [structures.evened(t.points, 0.05) + ORIGIN for t in structures.load(ROOT / "data" / "structures.csv") if t.kind == "gate"]
    gates += [structures.evened(t.points[:, :2], 0.05) + ORIGIN if len(t.points) > 1 else t.points[:, :2] + ORIGIN for t in far if t.kind in ("pipes", "pickets", "garden", "mound", "tower", "signal", "walk", "pole", "guide", "discs", "streetlight", "gantry", "stand", "screen", "closure")]
    gates += [land_across(t) + ORIGIN for t in far if t.kind == "notice"]
    gates += [land_across(t, 1.15) + ORIGIN for t in far if t.kind == "guard"]
    inner = [t.points[:, :2] + ORIGIN for t in far if t.kind == "store"]
    leaves, low = cKDTree(np.concatenate(gates)), np.flatnonzero((high > 0.05) & (high < 2.0))

    def paved(first):
        spots = plan[low[first : first + BATCH]]
        on = np.any([inside_road(one, spots) for one in (road, *branches)], axis=0) | np.any([inside_polygon(spots, s) for s in shapes], axis=0)
        on &= ~np.any([inside_polygon((spots - ring.mean(0)) * 0.7 + ring.mean(0), ring) for ring in inner], axis=0)
        return on, leaves.query(spots, distance_upper_bound=1)[0] < 0.35

    with ThreadPoolExecutor(6) as pool:
        over, hung = (np.concatenate(some) for some in zip(*pool.map(paved, range(0, len(low), BATCH)), strict=True))
    print("      門の扉と札の所（高さ 0.05〜2 m）：", int((over & hung).sum()))
    held = low[over & ~hung]
    unseen = held[unshown(p[held], [m for m in model.meshes if m.renderable and not m.name.startswith("1")])]
    print("      舗装の上にある当たりのうち、見える物が近くにある所：", len(held) - len(unseen))
    report.tell("舗装の上に出た見えない壁", [(high[k], "1WALL", p[k]) for k in unseen])
    began = timed("over", began)
    edges = cKDTree(np.concatenate([whole.left, whole.right, *shapes]))
    held, ghosts = cKDTree(p[(high > -0.5) & (high < 2.0)]), []

    def bare(m):
        if not m.renderable or not m.name.startswith(("OBJ_", "TREE_bark")) or m.name.startswith(SOFT):
            return []
        middle, half = (m.points.max(0) + m.points.min(0)) / 2.0, np.hypot(*np.ptp(m.points, axis=0)[[0, 2]]) / 2
        if edges.query([middle[0] + ORIGIN[0], ORIGIN[1] - middle[2]])[0] > half + 4:
            return []
        points, tris = beside(m, edges, 4.0)
        if not len(tris):
            return []
        q = tenths(sampled(points, tris, 0.2)[0])
        near = edges.query(np.c_[q[:, 0] + ORIGIN[0], ORIGIN[1] - q[:, 2]], distance_upper_bound=4)[0] < 3.0
        q = q[near]
        high = q[:, 1] - level(q[:, [0, 2]])
        q = q[(high > 0.35) & (high < 1.0)]
        far = q[held.query(q, distance_upper_bound=0.6)[0] > 0.5] if len(q) else q
        return [(family(m.name), spot) for spot in far]

    with ThreadPoolExecutor(12) as pool:
        for found in pool.map(bare, model.meshes):
            ghosts += found
        if ghosts:
            alone = np.array([spot for _, spot in ghosts])
            gaps = nearest(p, alone, held.query(alone)[0].max() + 0.01)
            ghosts = [(gap, *ghost) for gap, ghost in zip(gaps, ghosts, strict=True) if gap > 0.5]
    began = timed("bare", began)
    kinds = {}
    for _, name, _ in ghosts:
        kinds[name] = kinds.get(name, 0) + 1
    print("     ", kinds)
    report.tell("道から 3 m 以内で当たり判定の無い物", ghosts)
    step = np.abs(np.diff(y[: len(rows)])) * (np.diff(whole.s[rows]) < 50)
    report.tell("路面の急な段", [(step[k], "1ROAD", origin[k]) for k in np.flatnonzero(step > 0.6)])
    print("合計", report.bad)
    raise SystemExit(1 if report.bad else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
