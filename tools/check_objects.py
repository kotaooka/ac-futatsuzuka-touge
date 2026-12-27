import argparse
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka.grid import ORIGIN
from futatsuzuka.kn5 import read_kn5
from futatsuzuka.mesh import inside_polygon

FLOOR = ("1ROAD", "1GROUND")
LONG = re.compile("OBJ_(wall_|face_|gutter_|rib_|hedge|sheet|grave)")
HOLLOW = re.compile("OBJ_(face_|hedge)")
LEAVES = ("TREE_leafy", "TREE_conifer", "BUSH", "VINE", "FAR_", "OBJ_spray", "OBJ_shrub", "OBJ_tuft")
PAINT = ("LINE_", "OBJ_white", "OBJ_yellow", "OBJ_manhole")
TOUCH = 0.06
STEP = 0.1
GRAIN = 0.05
BATCH = 1 << 18


def family(name):
    return re.sub(r"(_-?\d+)+$", "", name)


def scene(meshes):
    base = np.cumsum([0] + [len(m.points) for m in meshes[:-1]])
    points = np.concatenate([m.points for m in meshes]).astype(np.float32)
    tris = np.concatenate([m.triangles.astype(np.int32) + b for m, b in zip(meshes, base, strict=True)]).astype(np.int32)
    out = EmbreeScene()
    TriangleMesh(out, points, tris)
    cast(out, points[:1], (0, 1, 0))
    return out


def cast(target, origin, way, reach=1e4):
    o = np.ascontiguousarray(origin, np.float32)
    d = np.broadcast_to(np.asarray(way, np.float32), o.shape)

    def some(first):
        use = slice(first, first + BATCH)
        got = target.run(o[use], np.ascontiguousarray(d[use]), dists=np.full(len(o[use]), reach, np.float32), output=1)
        return np.where(got["primID"].astype(np.int64) >= 0, got["tfar"], np.inf)

    if len(o) <= BATCH:
        return some(0)
    with ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(some, range(0, len(o), BATCH))))


def above(floor, points):
    top = np.c_[points[:, 0], np.full(len(points), 900.0), points[:, 2]]
    return points[:, 1] - (900.0 - cast(floor, top, (0, -1, 0)))


def pieces(meshes):
    base = np.cumsum([0] + [len(m.points) for m in meshes[:-1]])
    p = np.concatenate([m.points for m in meshes]).astype(float)
    t = np.concatenate([m.triangles.astype(int) + b for m, b in zip(meshes, base, strict=True)])
    _, same = np.unique(np.round(p * 500).astype(np.int64), axis=0, return_inverse=True)
    same = same.ravel()
    links = np.concatenate([t[:, :2], t[:, 1:]])
    graph = coo_matrix((np.ones(len(links)), (same[links[:, 0]], same[links[:, 1]])), shape=(same.max() + 1,) * 2)
    return p, t, connected_components(graph, directed=False)[1][same]


def sampled(p, t, step=STEP):
    a, b, c = (p[t[:, k]] for k in range(3))
    longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1)], axis=0)
    count = np.clip(np.ceil(longest / step), 1, 220).astype(int)
    points, owner = [], []
    for n in np.unique(count):
        k = np.flatnonzero(count == n)
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        f, g = i[keep] / n, j[keep] / n
        points.append((a[k, None] + (b - a)[k, None] * f[None, :, None] + (c - a)[k, None] * g[None, :, None]).reshape(-1, 3))
        owner.append(np.repeat(k, len(f)))
    return np.concatenate(points), np.concatenate(owner)


class Report:
    def __init__(self, road, shown):
        self.tree, self.s, self.shown, self.bad = cKDTree(road.centre), road.s, shown, 0
        self.left = road.left

    def where(self, at):
        plan = np.array([at[0] + ORIGIN[0], ORIGIN[1] - at[2]])
        gap, i = self.tree.query(plan)
        return f"s={self.s[i]:6.0f} 道から{gap:5.1f} m ({at[0]:.1f}:{-at[2]:.1f})"

    def tell(self, title, found):
        self.bad += len(found)
        print(f"{'OK  ' if not found else 'FAIL'} {title}：{len(found)}")
        for size, name, at in sorted(found, key=lambda f: -abs(f[0]))[: self.shown]:
            print(f"       {size:7.2f}  {name:26s} {self.where(at)}")


def touching(spots, label):
    cell = np.floor(spots / TOUCH).astype(np.int64)
    cell -= cell.min(0) - 1
    size = cell.max(0) + 2
    key = np.ravel_multi_index(cell.T, size)
    order = np.lexsort((label, key))
    key, label = key[order], label[order]
    fresh = np.r_[True, (key[1:] != key[:-1]) | (label[1:] != label[:-1])]
    key, label = key[fresh], label[fresh]

    def beside(shift):
        step = shift @ np.array([size[1] * size[2], size[2], 1])
        low, high = np.searchsorted(key, key + step), np.searchsorted(key, key + step, side="right")
        count = high - low
        i = np.repeat(np.arange(len(key)), count)
        j = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + np.repeat(low, count)
        pair = np.c_[label[i], label[j]]
        return np.unique(pair[pair[:, 0] != pair[:, 1]], axis=0)

    half = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)[:14]
    with ThreadPoolExecutor(5) as pool:
        found = np.concatenate(list(pool.map(beside, half)))
    return np.unique(np.concatenate([found, found[:, ::-1]]), axis=0)


def close_to(spots, loose, most):
    cell = lambda p: np.floor(p / most).astype(np.int64) + (1 << 20)
    key = lambda c: (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
    around = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    wanted = np.unique(cell(loose), axis=0)
    return np.isin(key(cell(spots)), np.unique(key((wanted[:, None] + around).reshape(-1, 3))))


def apart(groups):
    for name, meshes in groups.items():
        if not name.startswith("OBJ_wall_"):
            yield name, meshes
            continue
        for label, flat in ((name, False), ("OBJ_eaves", True)):
            some = []
            for m in meshes:
                p, t = m.points, m.triangles.astype(int)
                n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
                keep = (np.abs(n[:, 1]) > 0.9 * np.linalg.norm(n, axis=1)) == flat
                if keep.any():
                    some.append(SimpleNamespace(name=m.name, points=p, triangles=t[keep]))
            if some:
                yield label, some


def solids(groups, floor, report):
    parts, base = [], 0
    kinds = [(name, meshes) for name, meshes in apart(groups) if name.startswith(("OBJ_", "TREE_bark")) and not name.startswith((*LEAVES, *PAINT))]

    def thinned(kind):
        name, meshes = kind
        p, t, label = pieces(meshes)
        if name.endswith("_parts"):
            spots, own = p, label
        else:
            spots, owner = sampled(p, t, STEP if name.startswith("OBJ") else 0.3)
            own = label[t[owner, 0]]
        cell = np.floor(spots / GRAIN).astype(np.int64)
        cell -= cell.min(0)
        size = cell.max(0) + 1
        key = np.ravel_multi_index(cell.T, size)
        order = np.lexsort((key, own))
        first = order[np.r_[True, (np.diff(key[order]) != 0) | (np.diff(own[order]) != 0)]]
        used, own = np.unique(own, return_inverse=True)
        return name, spots[first], own[first], len(used)

    with ThreadPoolExecutor(6) as pool:
        for name, some, own, count in pool.map(thinned, kinds):
            parts.append((name, some, own + base))
            base += count
    names = np.empty(base, object)
    for name, _, label in parts:
        names[np.unique(label)] = name
    spots, label = np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
    high = above(floor, spots)
    low, top = np.full(base, np.inf), np.full(base, -np.inf)
    np.minimum.at(low, label, high)
    np.maximum.at(top, label, high)
    pairs = touching(spots, label)
    links = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(base, base))
    whole = connected_components(links, directed=False)[1]
    rooted = np.zeros(whole.max() + 1, bool)
    rooted[whole[low < 0.03]] = True
    first = np.full(base, -1)
    first[label[::-1]] = np.arange(len(label))[::-1]
    wood = np.char.startswith(names.astype(str), "TREE")
    for name, mine, reach in (("OBJ", ~wood, 0.3), ("TREE", wood, 0.4)):
        for _ in range(4):
            lost = mine & ~rooted[whole]
            held = np.flatnonzero(mine[label] & ~lost[label])
            loose = np.flatnonzero(lost[label])
            if not len(loose):
                break
            limit = reach if name == "TREE" else np.where(np.isin(names[label[loose]].astype(str), ("OBJ_pole_parts", "OBJ_fence_parts", "OBJ_wire")), reach, TOUCH)
            held = held[close_to(spots[held], spots[loose], reach)]
            near = cKDTree(spots[held]).query(spots[loose], distance_upper_bound=2 * reach, workers=-1)[0] < limit if len(held) else np.zeros(len(loose), bool)
            if not near.any():
                break
            rooted[whole[label[loose[near]]]] = True
        if name == "TREE":
            report.tell("幹につながらない枝", [(low[k], names[k], spots[first[k]]) for k in np.flatnonzero(wood & ~rooted[whole])])
    report.tell("どこにもつながらず浮いている物", [(low[k], names[k], spots[first[k]]) for k in np.flatnonzero(~rooted[whole]) if not names[k].startswith("TREE")])
    report.tell("全部が地面の下にある物", [(top[k], names[k], spots[first[k]]) for k in np.flatnonzero(top < 0.0) if not names[k].startswith(("TREE", "OBJ_wall"))])
    return spots, label, high, names, pairs


def rims(p, t):
    _, same = np.unique(np.round(p * 500).astype(np.int64), axis=0, return_inverse=True)
    edge = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    welded = np.sort(same.ravel()[edge], axis=1)
    edge, welded = edge[welded[:, 0] != welded[:, 1]], welded[welded[:, 0] != welded[:, 1]]
    _, first, count = np.unique(welded, axis=0, return_index=True, return_counts=True)
    return p[edge[first[count == 1]]]


def gaping(name, meshes, floor):
    base = np.cumsum([0] + [len(m.points) for m in meshes[:-1]])
    points = np.concatenate([m.points for m in meshes]).astype(float)
    ends = rims(points, np.concatenate([m.triangles.astype(int) + b for m, b in zip(meshes, base, strict=True)]))
    if not len(ends):
        return []
    f = np.linspace(0, 1, 5)[None, :, None]
    spots = (ends[:, :1] * (1 - f) + ends[:, 1:] * f).reshape(-1, 3)
    high = above(floor, spots)
    return [(high[k], name, spots[k]) for k in np.flatnonzero(high > 0.05)]


def bases(spots, label, high, names, roofs, report, groups, floor):
    found = []
    level = np.full(len(names), np.inf)
    np.minimum.at(level, label, spots[:, 1])
    down = spots[:, 1] < level[label] + 0.02
    worst = np.full(len(names), -np.inf)
    lowest = np.full(len(names), np.inf)
    np.maximum.at(worst, label[down], high[down])
    np.minimum.at(lowest, label[down], high[down])
    first = np.zeros(len(names), int)
    order = np.argsort(high)
    order = order[down[order]]
    first[label[order]] = order
    for k in np.flatnonzero((lowest < 0.03) & (worst > 0.04)):
        if not LONG.match(names[k]) and names[k].startswith(("TREE_bark", "OBJ_pole", "OBJ_steel", "OBJ_orange", "OBJ_fence")):
            found.append((worst[k], names[k], spots[first[k]]))
    report.tell("根元の一部が地面から離れている物", found)
    found = []
    kind = np.array([re.sub("OBJ_wall_.*", "OBJ_wall_", n) for n in names], object)
    for name in {k for n, k in zip(names, kind, strict=True) if LONG.match(n) and not HOLLOW.match(n)}:
        mine = kind[label] == name
        p, h = spots[mine], high[mine]
        cell = np.floor(p[:, [0, 2]] / 0.4).astype(int)
        key, where = np.unique(cell, axis=0, return_inverse=True)
        low = np.full(len(key), np.inf)
        np.minimum.at(low, where.ravel(), h)
        at = np.zeros(len(key), int)
        order = np.argsort(-h)
        at[where.ravel()[order]] = order
        held = cKDTree(p[h < 0.05][:, [0, 2]])
        found += [(low[k], name, p[at[k]]) for k in np.flatnonzero(low > 0.05) if held.query(p[at[k]][[0, 2]])[0] > 0.35]
    if found:
        rest = cast(roofs, np.array([f[2] for f in found]) + [0, 0.4, 0], (0, -1, 0)) - 0.4
        eaves = cast(roofs, np.array([f[2] for f in found]) - [0, 0.05, 0], (0, 1, 0))
        rest = np.where(eaves < 0.4, 0, rest)
        found = [f for f, gap in zip(found, rest, strict=True) if gap > 0.25]
    report.tell("長い物の下が空いている所", found)
    report.tell("生け垣と石垣の縁の下の隙間", [f for name, meshes in groups.items() if HOLLOW.match(name) for f in gaping(name, meshes, floor)])


def signs(groups, floor, others, report):
    under, hidden, names = [], [], np.repeat([family(m.name)[4:] for m in others], [len(m.triangles) for m in others])
    others = scene(others)
    for name, meshes in groups.items():
        if not name.startswith(("OBJ_sign_", "OBJ_signal_", "OBJ_walk_", "OBJ_mirror")):
            continue
        p, t, label = pieces(meshes)
        normal = np.concatenate([m.normals() for m in meshes])
        spots, owner = sampled(p, t)
        way, own = normal[t[owner, 0]].astype(float), label[t[owner, 0]]
        high = above(floor, spots)
        got = others.run((spots + way * 0.012).astype(np.float32), way.astype(np.float32), dists=np.full(len(spots), 4.0, np.float32), output=1)
        prim = got["primID"].astype(np.int64)
        near = prim >= 0
        for k in np.unique(own):
            mine = own == k
            if (high[mine] < 0).any():
                under.append((high[mine].min(), name, spots[mine][0]))
            if near[mine].mean() > 0.12:
                hidden.append((near[mine].mean(), f"{name[4:]}←{names[prim[mine & near][0]]}", spots[mine].mean(0)))
    report.tell("地面に入っている看板", under)
    report.tell("前 4 m に物があって隠れる看板（割合）", hidden)


def leaves(groups, floor, trunks, report):
    trunk = cKDTree(trunks)
    for name, (low, high, reach) in {"TREE_leafy": (None, None, 1.2), "TREE_conifer": (None, None, 1.2), "BUSH": (-0.5, 1.8, None), "VINE": (-0.9, 0.35, None), "OBJ_tuft": (-0.25, 0.1, None), "FAR_conifer": (-3.0, 0.05, None), "FAR_leafy": (-3.0, 0.05, None)}.items():
        if name not in groups:
            continue
        p, _, label = pieces(groups[name])
        count = label.max() + 1
        middle = np.stack([np.bincount(label, p[:, k], count) for k in range(3)], 1) / np.bincount(label, minlength=count)[:, None]
        if reach:
            away = np.full(count, np.inf)
            gap, i = cKDTree(p).query(p, k=13, workers=-1, distance_upper_bound=2.0)
            gap[(i == len(p)) | (label[np.minimum(i, len(p) - 1)] == label[:, None])] = np.inf
            np.minimum.at(away, label, np.minimum(gap.min(1), trunk.query(p, workers=-1)[0]))
            wrong = [(away[k], name, middle[k]) for k in np.flatnonzero(away > reach)]
            report.tell(f"{name}：枝から離れた葉", wrong)
            continue
        if name == "VINE":
            card = np.concatenate([m.points.reshape(-1, 4, 3).mean(1) for m in groups[name]])
            ways = np.array([(0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (1, -1, 0), (-1, -1, 0), (0, -1, 1), (0, -1, -1)], float)
            gap = np.min([cast(floor, card, np.tile(way / np.linalg.norm(way), (len(card), 1))) for way in ways], axis=0)
            report.tell("VINE：崖から離れている", [(gap[k], name, card[k]) for k in np.flatnonzero(gap > 0.6)])
            continue
        if name == "BUSH":
            card = np.concatenate([m.points.reshape(-1, 6, 3) for key in ("BUSH", "BUSH_LOW") for m in groups.get(key, [])]).astype(float)
            foot, at = above(floor, card.reshape(-1, 3)).reshape(-1, 6).min(1), card.mean(1)
            gap = cKDTree(at[foot < 0.3][:, [0, 2]]).query(at[:, [0, 2]])[0]
            report.tell("BUSH：下に葉の無い葉", [(foot[k], name, at[k]) for k in np.flatnonzero((foot > 0.6) & (gap > 0.75))])
        h = above(floor, p)
        bottom, top = np.full(count, np.inf), np.full(count, -np.inf)
        np.minimum.at(bottom, label, h)
        np.maximum.at(top, label, h)
        report.tell(f"{name}：浮いている", [(bottom[k], name, middle[k]) for k in np.flatnonzero((bottom > high) & np.isfinite(bottom))])
        if name not in ("BUSH", "OBJ_tuft"):
            report.tell(f"{name}：埋まっている", [(top[k], name, middle[k]) for k in np.flatnonzero(top < 0.02)])


def crossings(spots, high, names, label, pairs, report):
    first = np.zeros(len(names), int)
    first[label] = np.arange(len(label))
    size = np.zeros(len(names))
    np.maximum.at(size, label, high)
    trunk, found = np.array([str(n).startswith("TREE_bark") for n in names]), []
    low = np.full(len(names), np.inf)
    np.minimum.at(low, label, high)
    trunk &= low < 0.05
    twig = np.array([str(n).startswith("TREE_bark") for n in names]) & ~trunk
    near = [(a, b) for a, b in pairs if twig[a] and str(names[b]).startswith(("OBJ_pole", "OBJ_wall", "OBJ_roof", "OBJ_sign"))]
    report.tell("枝が刺さっている電柱・建物・看板", [(size[b], f"{names[b][4:]}×枝", spots[first[b]]) for a, b in near])
    for a, b in pairs:
        if trunk[a] and not trunk[b] and not str(names[b]).startswith(("OBJ_wire", "TREE")):
            found.append((size[b], f"{names[b][4:]}×木", spots[first[b]]))
    report.tell("木の幹が刺さっている物", found)
    found = []
    post = np.array([str(n) == "OBJ_pole" for n in names])
    for a, b in pairs:
        if post[a] and str(names[b]) in ("OBJ_rail", "OBJ_fence", "OBJ_hedge", "OBJ_net", "OBJ_orange") or (post[a] and str(names[b]).startswith(("OBJ_wall", "OBJ_face"))):
            found.append((size[b], f"{names[b][4:]}×電柱", spots[first[a]]))
    report.tell("電柱と重なっている物", found)


def paint(groups, floor, report):
    for name, meshes in groups.items():
        if name.startswith(PAINT):
            p, t, _ = pieces(meshes)
            spots, _ = sampled(p, t)
            h = above(floor, spots)
            low, up = h < 0.002, h > 0.05
            low, up = (k & (k.sum() > 20) for k in (low, up))
            report.tell(f"{name}：路面に隠れる線（点の数）", [(h[k], name, spots[k]) for k in np.flatnonzero(low)][:4000])
            report.tell(f"{name}：路面から浮く線（点の数）", [(h[k], name, spots[k]) for k in np.flatnonzero(up)][:4000])


def seams(meshes, report):
    side = [m for m in meshes if m.name.startswith(("1ROAD_SIDE", "1ROAD_GRAVEL", "1ROAD_CONCRETE", "1ROAD_SOIL"))]
    every = scene([m for m in meshes if m.name.startswith(FLOOR)])
    earth = scene([m for m in meshes if m.name.startswith("1GROUND")])
    if not side:
        return
    p, t, _ = pieces(side)
    spots, _ = sampled(p, t, 0.3)
    h = above(earth, spots)
    report.tell("脇道と駐車場の上に出た地面", [(h[k], "1ROAD_SIDE", spots[k]) for k in np.flatnonzero((h < 0.0) & (h < above(every, spots) + 0.001))])
    _, same = np.unique(np.round(p * 500).astype(np.int64), axis=0, return_inverse=True)
    edges = np.sort(same.ravel()[np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])], axis=1)
    where = np.concatenate([p[t[:, [0, 1]]], p[t[:, [1, 2]]], p[t[:, [2, 0]]]]).mean(1)
    _, first, count = np.unique(edges, axis=0, return_index=True, return_counts=True)
    rim = where[first[count == 1]]
    turn = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    beside = rim[:, None] + 0.05 * np.stack([np.cos(turn), np.zeros(16), np.sin(turn)], -1)
    gap = above(every, beside.reshape(-1, 3)).reshape(-1, 16)
    gap = np.where(np.isfinite(gap), gap, -np.inf).max(1)
    report.tell("脇道と駐車場の縁の段（8 cm より上）", [(gap[k], "1ROAD_SIDE", rim[k]) for k in np.flatnonzero(gap > 0.08)])


def rooms(groups, things, report):
    found = []
    for name in ("TREE_leafy", "TREE_conifer", "TREE_bark_leafy", "TREE_bark_conifer", "BUSH"):
        parts = [m.points for key in (name, f"{name}_ak", f"{name}_ci") for m in groups.get(key, [])]
        if not parts:
            continue
        p = np.concatenate(parts)
        for thing in things:
            ring = thing.points[:, :2]
            plan = np.c_[p[:, 0], -p[:, 2]]
            box = ((plan > ring.min(0)) & (plan < ring.max(0))).all(1) & (p[:, 1] < thing.points[:, 2].min() - 0.3)
            k = np.flatnonzero(box)
            if len(k) and (inside := inside_polygon(plan[k], ring)).sum() > 10:
                found.append((inside.sum(), name, p[k[inside][0]]))
    report.tell("建物の中に入っている木（頂点の数）", found)


def timed(name, began):
    print(f"  ({name} {time.time() - began:.0f} s)", flush=True)
    return time.time()


def main():
    parser = argparse.ArgumentParser(description="浮き・埋まり・はみ出しを、書き出したコースの全部の物で調べる")
    parser.add_argument("--show", type=int, default=6)
    parser.add_argument("--part", choices=["ground", "akigawa", "circuit"], default="ground", help="ground：二ツ塚峠、akigawa：秋川街道、circuit：1 周の道")
    args = parser.parse_args()
    from futatsuzuka import structures

    kept, folder = {"ground": ("road", "data")}.get(args.part, (args.part, f"data/{args.part}"))
    model = read_kn5(next((ROOT / "build").glob(f"*/*_{args.part}.kn5")))
    beside = [m for other in {"ground", "akigawa", "circuit"} - {args.part} for m in read_kn5(next((ROOT / "build").glob(f"*/*_{other}.kn5"))).meshes if m.renderable and m.name.startswith((*FLOOR, "FAR_canopy", "FAR_meadow"))]
    shown = [m for m in model.meshes if m.renderable]
    groups = {}
    for m in shown:
        groups.setdefault(family(m.name), []).append(m)
    floor = scene([m for m in shown if m.name.startswith(FLOOR)] + beside)
    others = [m for m in shown if m.name.startswith(("OBJ_", "BUSH", "VINE", "TREE_", "1GROUND")) and not m.name.startswith(("OBJ_sign", "OBJ_walk", "OBJ_tuft"))]
    report = Report(pickle.loads((ROOT / "cache" / f"{kept}.pkl").read_bytes())["road"], args.show)
    began = time.time()
    spots, label, high, names, pairs = solids(groups, floor, report)
    began = timed("solids", began)
    bases(spots, label, high, names, scene([m for m in shown if m.name.startswith((*FLOOR, "OBJ_roof", "OBJ_face_"))]), report, groups, floor)
    began = timed("bases", began)
    signs(groups, floor, others, report)
    began = timed("signs", began)
    leaves(groups, floor, spots[np.char.startswith(names.astype(str), "TREE")[label]], report)
    began = timed("leaves", began)
    crossings(spots, high, names, label, pairs, report)
    began = timed("crossings", began)
    paint(groups, floor, report)
    began = timed("paint", began)
    seams(shown, report)
    began = timed("seams", began)
    rooms(groups, [t for t in structures.load(ROOT / folder / "structures.csv") if t.kind in ("block", "hip", "house")], report)
    began = timed("rooms", began)
    print("合計", report.bad)
    raise SystemExit(1 if report.bad else 0)


if __name__ == "__main__":
    main()
