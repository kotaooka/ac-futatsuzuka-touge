import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from check_objects import Report, cast, family, sampled, scene
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]

from futatsuzuka import hardware, junction, structures
from futatsuzuka.grid import ORIGIN
from futatsuzuka.kn5 import read_kn5
from futatsuzuka.mesh import inside_polygon, inside_road

SOFT = ("OBJ_wire", "OBJ_net", "OBJ_spray", "OBJ_tuft", "OBJ_white", "OBJ_yellow", "OBJ_manhole", "OBJ_gutter", "OBJ_flag", "OBJ_fence_parts", "OBJ_pole_parts", "OBJ_arm", "OBJ_lamp")


def stretched(mesh, high=400.0):
    points = mesh.points.astype(float).copy()
    points[::2, 1] -= high
    points[1::2, 1] += high
    return SimpleNamespace(name=mesh.name, points=points, triangles=mesh.triangles)


def main():
    model = read_kn5(next((ROOT / "build").glob("*/*_ground.kn5")))
    solid = [m for m in model.meshes if m.name.startswith("1")]
    walls = [m for m in solid if m.name.startswith("1WALL")]
    road = pickle.loads((ROOT / "cache" / "road.pkl").read_bytes())["road"]
    shapes = list(junction.load(ROOT / "data" / "junctions.json").values())
    report = Report(road, 8)
    floor, rim = scene([m for m in solid if not m.name.startswith("1WALL")]), scene([m for m in walls if m.name.startswith("1WALL_RIM")])

    def level(p):
        return 900.0 - cast(floor, np.c_[p[:, 0], np.full(len(p), 900.0), p[:, 1]], (0, -1, 0))

    rows = np.arange(0, len(road.s), 4)
    spots = np.concatenate([road.right[rows] + (road.left - road.right)[rows] * f for f in (0.1, 0.5, 0.9)])
    for shape in shapes:
        g = np.stack(np.meshgrid(*[np.arange(a, b, 1.5) for a, b in zip(shape.min(0), shape.max(0), strict=True)]), -1).reshape(-1, 2)
        spots = np.concatenate([spots, g[inside_polygon(g, shape)]])
    at = np.c_[spots[:, 0] - ORIGIN[0], ORIGIN[1] - spots[:, 1]]
    y = level(at)
    report.tell("路面に穴がある所", [(1.0, "1ROAD", np.array([p[0], 0.0, p[1]])) for p in at[~np.isfinite(y)]])
    tall = scene([stretched(m) for m in walls if m.name.startswith("1WALL_RIM")])
    origin = np.c_[at[:, 0], y + 0.6, at[:, 1]]
    turns = np.radians(np.arange(0, 360, 5.0))
    ways = np.c_[np.cos(turns), np.zeros(len(turns)), np.sin(turns)]
    gone, open_ways = [], 0
    for way in ways:
        flat = np.minimum(cast(rim, origin, way, 1600.0), cast(floor, origin, way, 1600.0))
        gone += [(1600.0, "外周", p) for p in origin[~np.isfinite(flat) & (cast(tall, origin, way, 1600.0) < 40)]]
        open_ways += int((~np.isfinite(cast(tall, origin, way, 1600.0))).sum())
    twins = [m.points[m.triangles[hardware.doubled(m.points, m.triangles)]].mean(1) for m in walls]
    report.tell("同じ位置に重なった当たりの面", [(1.0, "1WALL", p) for p in np.concatenate(twins)])
    report.tell("外へ抜けられる向き", gone)
    report.tell("外周の壁の切れ目", [(1.0, "外周", origin[0])] * open_ways)
    p = np.concatenate([sampled(m.points.astype(float), m.triangles.astype(int), 0.2)[0] for m in walls])
    plan = np.c_[p[:, 0] + ORIGIN[0], ORIGIN[1] - p[:, 2]]
    close = np.flatnonzero(cKDTree(np.concatenate([road.centre, *shapes])).query(plan)[0] < 25)
    p, plan = p[close], plan[close]
    over = inside_road(road, plan) | np.any([inside_polygon(plan, s) for s in shapes], axis=0)
    high = p[:, 1] - level(p[:, [0, 2]])
    gates = [structures.evened(t.points, 0.05) + ORIGIN for t in structures.load(ROOT / "data" / "structures.csv") if t.kind == "gate"]
    hung = cKDTree(np.concatenate(gates)).query(plan)[0] < 0.35
    print("      門の扉と札の所：", int((over & hung).sum()))
    report.tell("舗装の上に出た見えない壁", [(high[k], "1WALL", p[k]) for k in np.flatnonzero(over & ~hung & (high > 0.05) & (high < 2.0))])
    edges = cKDTree(np.concatenate([road.left, road.right, *shapes]))
    held, ghosts = cKDTree(p), []
    for m in model.meshes:
        if not m.renderable or not m.name.startswith(("OBJ_", "TREE_bark")) or m.name.startswith(SOFT):
            continue
        q = np.unique(np.round(sampled(m.points.astype(float), m.triangles.astype(int), 0.2)[0], 1), axis=0)
        near = edges.query(np.c_[q[:, 0] + ORIGIN[0], ORIGIN[1] - q[:, 2]])[0] < 3.0
        q = q[near]
        high = q[:, 1] - level(q[:, [0, 2]])
        q = q[(high > 0.35) & (high < 1.0)]
        if len(q):
            gap = held.query(q)[0]
            ghosts += [(gap[k], family(m.name), q[k]) for k in np.flatnonzero(gap > 0.5)]
    kinds = {}
    for _, name, _ in ghosts:
        kinds[name] = kinds.get(name, 0) + 1
    print("     ", kinds)
    report.tell("道から 3 m 以内で当たり判定の無い物", ghosts)
    step = np.abs(np.diff(y[: len(rows)]))
    report.tell("路面の急な段", [(step[k], "1ROAD", origin[k]) for k in np.flatnonzero(step > 0.6)])
    print("合計", report.bad)
    raise SystemExit(1 if report.bad else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
