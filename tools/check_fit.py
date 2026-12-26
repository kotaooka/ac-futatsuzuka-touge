import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import land
from futatsuzuka.grid import ORIGIN
from futatsuzuka.kn5 import read_kn5
from futatsuzuka.mesh import inside_polygon

PARTS = ("ground", "akigawa", "circuit")
BUILDING = re.compile(r"OBJ_(wall_(?!concrete|block|rib|post|plank)|roof_|door_house|door_step|porch_|gas_wall|shop_|window_)")
PAVED = {"1ROAD_J": "交差点・脇道", "1ROAD_SIDE": "脇道・敷地", "1ROAD_BRICK": "歩道", "1ROAD_PLAIN": "歩道", "1KERB_WALK": "縁石", "1ROAD_DECK": "橋の歩道", "1ROAD_GRAVEL": "砂利", "1ROAD_CONCRETE": "コンクリートの庭", "1ROAD_SOIL": "畑"}
WALK = ("歩道", "縁石", "橋の歩道")
SPACING = 0.15
CLEAR = 4.5
OVER_WALK = 2.5


def kind(name):
    return next((label for key, label in PAVED.items() if name.startswith(key)), "道" if re.match(r"1ROAD_?\d", name) or name == "1ROAD" else "地面" if name.startswith("1GROUND") else None)


def gathered(models, wanted):
    points, tris, labels, names, n = [], [], [], [], 0
    for model in models:
        for mesh in model.meshes:
            label = wanted(mesh)
            if label is None:
                continue
            points.append(np.asarray(mesh.points, float))
            t = np.asarray(mesh.triangles, np.int64).reshape(-1, 3)
            tris.append(t + n)
            n += len(points[-1])
            labels.append(np.full(len(t), len(names)))
            names.append(label)
    return np.concatenate(points), np.concatenate(tris), np.concatenate(labels), names


def scene(points, tris):
    made = EmbreeScene()
    TriangleMesh(made, points[tris].astype(np.float32))
    return made


def dropped(floor, spots, up=0.0):
    start = (spots + [0, up, 0]).astype(np.float32)
    got = floor.run(start, np.tile([0, -1, 0], (len(spots), 1)).astype(np.float32), output=1)
    return got["primID"].astype(int), np.where(got["primID"] >= 0, got["tfar"] - up, np.inf)


def sprinkled(points, tris):
    a, b, c = (points[tris[:, k]] for k in range(3))
    count = np.clip(np.ceil(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1)) / SPACING), 1, 60).astype(int)
    out, owner = [], []
    for n in np.unique(count):
        i = np.flatnonzero(count == n)
        u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n)
        keep = u + v <= 1.0001
        u, v = u[keep][:, None, None], v[keep][:, None, None]
        spots = a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i])
        out.append(spots.reshape(-1, 3))
        owner.append(np.tile(i, len(u)))
    return np.concatenate(out), np.concatenate(owner)


def grouped(spots, reach):
    pairs = cKDTree(spots).query_pairs(reach, output_type="ndarray")
    return connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (len(spots),) * 2))[1]


def leaning(models, floor, floors, labels):
    points, tris, owner, names = gathered(models, lambda mesh: mesh.name if mesh.renderable and BUILDING.match(mesh.name) else None)
    spots, tri = sprinkled(points, tris)
    hit, deep = dropped(floor, spots, 0.05)
    ok = hit >= 0
    what = np.full(len(spots), "", object)
    what[ok] = np.array(floors, object)[labels[hit[ok]]]
    bad = ok & (deep > -0.05) & (((what == "道") & (deep < CLEAR)) | (np.isin(what, WALK) & (deep < OVER_WALK)))
    spots, what, deep, tri = spots[bad], what[bad], deep[bad], tri[bad]
    rows = []
    if len(spots):
        _, first, back = np.unique(np.round(spots / 0.2).astype(int), axis=0, return_index=True, return_inverse=True)
        group = grouped(spots[first], 0.6)[back.ravel()]
        for k in np.unique(group):
            s = group == k
            area = len(np.unique(np.round(spots[s][:, [0, 2]] / 0.2).astype(int), axis=0)) * 0.04
            rows.append((area, spots[s, 0].mean(), -spots[s, 2].mean(), sorted(set(what[s])), deep[s].min(), sorted({re.sub(r"^OBJ_|_\d+.*$", "", names[owner[t]]) for t in np.unique(tri[s])})))
    return sorted(rows, key=lambda row: -row[0])


def walks():
    for folder in ("akigawa", "circuit"):
        for name, style, knots in land.load(ROOT / "data" / folder / "paved.csv"):
            if style == "brickwalk" or style.startswith("kerbwalk"):
                yield f"{folder}/{name}", style, np.asarray(knots, float)


def joints(floor, floors, labels, top):
    rows, ends = [], []
    for name, style, knots in walks():
        if style == "brickwalk":
            front = knots[knots[:, 2] > 0, :2]
            tree = cKDTree(land.dense_edge(np.c_[knots[knots[:, 2] <= 0, :2], np.zeros((knots[:, 2] <= 0).sum())], 0.2)[:, :2])
            back = tree.data[tree.query(front)[1]]
        else:
            half = len(knots) // 2
            front, back = knots[:half, :2], knots[half:][::-1][:, :2]
        ends += [(name, "始", front[0], back[0]), (name, "終", front[-1], back[-1])]
        for share in (0.3, 0.5, 0.7):
            line = land.dense_edge(np.c_[front + (back - front) * share, np.zeros(len(front))], 0.1)[:, :2]
            hit, deep = dropped(floor, np.c_[line[:, 0], np.full(len(line), top), -line[:, 1]])
            z = top - deep
            what = np.where(hit >= 0, np.array(floors, object)[labels[hit]], "無")
            jump = np.abs(np.diff(z))
            for i in np.flatnonzero((jump > 0.035) & np.isfinite(jump)):
                rows.append((name, share, line[i, 0], line[i, 1], jump[i], what[i], what[i + 1]))
            lost = ~np.isin(what, (*WALK, "交差点・脇道", "脇道・敷地"))
            for i in np.flatnonzero(lost & ~np.r_[False, lost[:-1]]):
                rows.append((name, share, line[i, 0], line[i, 1], 9.0, what[i], "歩道でない"))
    pairs = []
    for i, (name, end, a, b) in enumerate(ends):
        for other, side, c, d in ends[i + 1 :]:
            near = min(np.hypot(*(p - q)) for p in (a, b) for q in (c, d))
            if near < 4 and (name, end) != (other, side):
                pairs.append((name, end, other, side, *((a + b) / 2), np.hypot(*(a - c)), np.hypot(*(b - d)), np.hypot(*(a - b)), np.hypot(*(c - d))))
    return rows, pairs


def across(line):
    way = np.gradient(line, axis=0)
    way /= np.hypot(*way.T)[:, None]
    return np.c_[-way[:, 1], way[:, 0]]


def seams(floor, floors, labels, top, step=0.03, reach=0.6, cell=0.05):
    rows, count = [], 0
    offsets = np.arange(-reach, reach + cell / 2, cell) + 0.017
    kinds = np.array(["無", *floors], object)
    for folder, saved in (("", "road"), ("akigawa", "akigawa"), ("circuit", "circuit")):
        table = ROOT / "data" / folder / "junctions.json"
        file = ROOT / "cache" / f"{saved}.pkl"
        if not table.exists() or not file.exists():
            continue
        held = pickle.loads(file.read_bytes())
        road = held["road"] if isinstance(held, dict) else held
        edges = [land.dense_edge(np.c_[line - ORIGIN, np.zeros(len(line))], 0.25)[:, :2] for line in (road.left, road.right)]
        for name, ring in json.loads(table.read_text(encoding="utf-8")).items():
            ring = np.array(ring, float)
            rim = land.dense_edge(np.c_[np.vstack([ring, ring[:1]]), np.zeros(len(ring) + 1)], 0.25)[:, :2]
            for where, line in (("本線の端", edges[0]), ("本線の端", edges[1]), ("脇道の縁", rim)):
                out = across(line)
                if where == "本線の端":
                    keep = inside_polygon(line, ring)
                    line, out = line[keep], out[keep]
                if not len(line):
                    continue
                spots = line[:, None] + out[:, None] * offsets[:, None]
                flat = spots.reshape(-1, 2)
                hit, deep = dropped(floor, np.c_[flat[:, 0], np.full(len(flat), top), -flat[:, 1]])
                what = kinds[np.where(hit >= 0, labels[hit] + 1, 0)].reshape(spots.shape[:2])
                z = (top - deep).reshape(spots.shape[:2])
                paved = np.isin(what, ("道", "交差点・脇道", "脇道・敷地"))
                both = paved[:, 0] & paved[:, -1]
                count += int(both.sum())
                jump = np.abs(np.diff(z, axis=1)).max(1)
                for i in np.flatnonzero(both & ((jump > step) | (~paved).any(1))):
                    rows.append((f"{folder}/{name}", where, *line[i], jump[i], sorted(set(what[i]))))
    return rows, count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    models = [read_kn5(next(args.build.glob(f"*/*_{part}.kn5"))) for part in PARTS]
    points, tris, labels, floors = gathered(models, lambda mesh: kind(mesh.name))
    floor = scene(points, tris)
    over = leaning(models, floor, floors, labels)
    print(f"道と歩道の上に出た建物：{len(over)} か所")
    for area, x, y, what, low, names in over:
        print(f"  {area:6.2f} m2  ({x:.1f},{y:.1f})  {'・'.join(what)}  下端の高さ {low:.2f} m  {names}")
    torn, count = seams(floor, floors, labels, points[:, 1].max() + 5)
    print(f"脇道と本線の舗装のつなぎ目：{count} か所を測り、段差 3 cm 超か切れ目が {len(torn)} か所")
    seen = set()
    for name, where, x, y, high, what in torn:
        key = (name, round(x / 2), round(y / 2))
        if key not in seen:
            seen.add(key)
            print(f"  {name}  {where}  ({x:.1f},{y:.1f})  {high:.3f} m  {'・'.join(what)}")
    rows, pairs = joints(floor, floors, labels, points[:, 1].max() + 5)
    seen = set()
    print("歩道の途中の段差と切れ目")
    for name, _, x, y, high, a, b in rows:
        key = (name, round(x / 1.5), round(y / 1.5))
        if key not in seen:
            seen.add(key)
            print(f"  {name}  ({x:.1f},{y:.1f})  {high:.3f} m  {a} → {b}")
    print("隣り合う歩道の端（縁石側のずれ、奥側のずれ、それぞれの幅）")
    for name, end, other, side, x, y, *size in pairs:
        print(f"  {name}{end} - {other}{side}  ({x:.1f},{y:.1f})  " + "  ".join(f"{v:.2f}" for v in size))
    return 1 if over or torn else 0


if __name__ == "__main__":
    sys.exit(main())
