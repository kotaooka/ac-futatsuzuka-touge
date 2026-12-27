from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .mesh import to_track

VOXEL = 0.4
REACH = 60.0
LEAF_REACH = 35.0
SKIP = ("FAR_meadow", "LINE")
LEAVES = ("TREE_leafy", "TREE_conifer", "BUSH", "FAR")
THIN = ("wire", "net", "tuft", "spray", "spray_azalea", "spray_fresh", "spray_bamboo", "spray_gold", "spray_dark", "net_white", "net_black", "net_birds", "navi", "kerb_orange", "creeper", "flag", "white", "yellow", "road_red", "road_worn", "road_green", "road_pale")
VEILS = ("net", "net_white", "net_black", "net_birds", "spray", "spray_azalea", "spray_fresh", "spray_bamboo", "spray_gold", "spray_dark", "creeper")
FLOOR = ("1GROUND", "1ROAD", "1GRAVEL", "1SHOULDER")
PAVED = ("1ROAD",)
SHIFT = 1 << 20
SUBJECT = 0.9
STRIDE = 2
TIGHT = 20.0
BEND = 60.0
NEAR = 30.0
CLIMB = 5.0
CLEAR = 1.4
SEEN = 0.9
FRAME = 7.0
OVERHEAD = 6.0
OPEN = 9.0
CROWD = 60.0
SIGHTS = (0.0, 1366.0)


@dataclass
class Look:
    name: str
    anchors: tuple
    offsets: tuple
    heights: tuple
    long: float
    short: float
    far: float
    least: float = 20.0


TV = Look("TV 1", (15.0, 30.0, 45.0, 60.0, 80.0, 100.0), (1.2, 2.5, 4.0, 6.0), (1.7, 2.8, 4.0), 90.0, 55.0, 130.0)
CLOSE = Look("TV 2", (8.0, 16.0, 26.0, 38.0, 52.0), (0.8, 1.5, 2.5), (1.3, 1.7), 60.0, 40.0, 80.0, 15.0)
WIDER = {"anchors": (0.0, 7.5, 22.5, 37.5, 52.5, 70.0, 90.0, 115.0), "offsets": (0.6, 1.8, 3.2, 5.0, 8.0, 10.0), "heights": (1.5, 2.2, 3.4, 5.0, 6.5)}

ABOVE = {"anchors": (0.0, 15.0, 30.0, 45.0, 60.0, 80.0), "offsets": (-2.5, -1.0, 0.6), "heights": (4.2, 5.5, 7.0), "above": True}


def scatter(points, triangles, gap, most=2_000_000):
    p = np.asarray(points, float)
    t = np.asarray(triangles, np.int64)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    longest = np.sqrt(np.maximum(np.maximum(((a - b) ** 2).sum(1), ((b - c) ** 2).sum(1)), ((c - a) ** 2).sum(1)))
    count = np.clip(np.ceil(longest / gap), 1, 600).astype(int)
    for n in np.unique(count):
        pick = np.flatnonzero(count == n)
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = i[keep] / n, j[keep] / n
        w = 1 - u - v
        size = max(1, most // len(u))
        for start in range(0, len(pick), size):
            k = pick[start : start + size]
            yield (w[None, :, None] * a[k][:, None] + u[None, :, None] * b[k][:, None] + v[None, :, None] * c[k][:, None]).reshape(-1, 3)


def tallest(columns, heights):
    if not len(columns):
        return np.zeros(0, np.int64), np.zeros(0)
    order = np.lexsort((heights, columns))
    columns, heights = columns[order], heights[order]
    last = np.r_[columns[1:] != columns[:-1], True]
    return columns[last], heights[last]


class Scene:
    def __init__(self, meshes=(), around=None, reach=REACH, size=VOXEL):
        self.size = size
        solid, paved, columns, heights, veils = [], [], [], [], []
        tree = None if around is None else cKDTree(np.asarray(around, float)[:, [0, 2]])

        def read(m):
            solid, paved, columns, heights, veils = [], [], [], [], []
            if not m.renderable or m.name.startswith(SKIP) or (m.material in THIN and m.material not in VEILS) or not len(m.triangles):
                return solid, paved, columns, heights, veils
            p = np.asarray(m.points, float)
            t = np.asarray(m.triangles, np.int64)
            leafy = m.name.startswith(LEAVES)
            if tree is not None:
                corners = p[t]
                middle = corners.mean(1)
                spread = np.abs(corners - middle[:, None]).max((1, 2))
                far = (min(reach, LEAF_REACH) if leafy else reach) + spread
                t = t[tree.query(middle[:, [0, 2]], distance_upper_bound=far.max() + 1)[0] <= far]
                if not len(t):
                    return solid, paved, columns, heights, veils
            floor = m.name.startswith(FLOOR)
            for q in scatter(p, t, size * (1.0 if leafy else 0.7)):
                cell = np.floor(q / size).astype(np.int64) + SHIFT
                (veils if m.material in VEILS else solid).append(np.unique((cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]))
                if floor:
                    column = (cell[:, 0] << 21) | cell[:, 2]
                    top = tallest(column, q[:, 1])
                    columns.append(top[0])
                    heights.append(top[1])
                    if m.name.startswith(PAVED):
                        paved.append(top[0])
            return solid, paved, columns, heights, veils

        with ThreadPoolExecutor(8) as pool:
            for found in pool.map(read, meshes):
                for kept, more in zip((solid, paved, columns, heights, veils), found, strict=True):
                    kept += more
        self.solid = np.unique(np.concatenate(solid)) if solid else np.zeros(0, np.int64)
        self.veils = np.unique(np.concatenate(veils)) if veils else np.zeros(0, np.int64)
        self.paved = np.unique(np.concatenate(paved)) if paved else np.zeros(0, np.int64)
        self.columns, self.heights = tallest(
            np.concatenate(columns) if columns else np.zeros(0, np.int64), np.concatenate(heights) if heights else np.zeros(0)
        )

    def cells(self, points):
        return np.floor(np.asarray(points, float) / self.size).astype(np.int64) + SHIFT

    def held(self, table, keys):
        if not len(table):
            return np.zeros(keys.shape, bool)
        return table[np.minimum(np.searchsorted(table, keys), len(table) - 1)] == keys

    def blocked(self, points):
        cell = self.cells(points)
        return self.held(self.solid, (cell[..., 0] << 42) | (cell[..., 1] << 21) | cell[..., 2])

    def veiled(self, points):
        cell = self.cells(points)
        return self.held(self.veils, (cell[..., 0] << 42) | (cell[..., 1] << 21) | cell[..., 2])

    def on_road(self, points):
        cell = self.cells(points)
        return self.held(self.paved, (cell[..., 0] << 21) | cell[..., 2])

    def ground(self, points):
        cell = self.cells(points)
        keys = (cell[..., 0] << 21) | cell[..., 2]
        if not len(self.columns):
            return np.full(keys.shape, np.nan)
        at = np.minimum(np.searchsorted(self.columns, keys), len(self.columns) - 1)
        return np.where(self.columns[at] == keys, self.heights[at], np.nan)

    def free(self, points):
        p = np.asarray(points, float)
        out = np.ones(len(p), bool)
        for x in (-1, 0, 1):
            for y in (0, 1):
                for z in (-1, 0, 1):
                    out &= ~self.blocked(p + np.array([x, y, z]) * self.size)
        return out

    def sees(self, eyes, targets, step=0.3, most=3_000_000):
        eyes = np.asarray(eyes, float)
        targets = np.asarray(targets, float)
        out = np.ones((len(eyes), len(targets)), bool)
        if not len(self.solid) or not out.size:
            return out
        span = np.linalg.norm(targets[None] - eyes[:, None], axis=2)
        count = np.maximum(np.ceil(span / step).astype(np.int64), 1).ravel()
        ends = np.cumsum(count)
        first = 0
        while first < len(count):
            base = ends[first - 1] if first else 0
            last = max(first + 1, int(np.searchsorted(ends, base + most)))
            n = count[first:last]
            start = np.r_[0, np.cumsum(n)[:-1]]
            pair = np.repeat(np.arange(first, last), n)
            part = (np.arange(n.sum()) - np.repeat(start, n) + 0.5) / np.repeat(n, n)
            e, t = eyes[pair // len(targets)], targets[pair % len(targets)]
            hit = self.blocked(e + part[:, None] * (t - e))
            out.ravel()[first:last] = ~np.logical_or.reduceat(hit, start)
            first = last
        return out


def sights(road, origin, where=SIGHTS):
    s = np.array([x for x in where if road.s[0] <= x <= road.s[-1]])
    if not len(s):
        return np.zeros((0, 3))
    middle = road.heights.shape[1] // 2
    plane = np.stack([np.interp(s, road.s, road.centre[:, i]) for i in (0, 1)], 1)
    return to_track(np.c_[plane, np.interp(s, road.s, road.heights[:, middle])], origin)


def scene_of(road, meshes, origin):
    middle = road.heights.shape[1] // 2
    return Scene(meshes, to_track(np.c_[road.centre, road.heights[:, middle]], origin))


def zoom(distance, low=8.0, high=60.0):
    return float(np.clip(np.degrees(2 * np.arctan(FRAME / 2 / max(distance, 0.5))), low, high))


def candidates(course, scene, a, look):
    p, s, left, side = course["p"], course["s"], course["left"], course["side"]
    j = np.unique(np.minimum(np.searchsorted(s, s[a] + np.array(look["anchors"])), len(s) - 1))
    sign = np.array([1.0, -1.0])
    offset = np.array(look["offsets"])
    j, sign, offset = (x.ravel() for x in np.meshgrid(j, sign, offset, indexing="ij"))
    reach = np.where(sign > 0, side[0][j], side[1][j]) + offset
    base = p[j] + sign[:, None] * left[j] * reach[:, None]
    ground = scene.ground(base)
    if not len(scene.columns):
        ground = p[j, 1].copy()
    keep = np.isfinite(ground) & (np.abs(ground - p[j, 1]) <= CLIMB)
    if not look.get("above"):
        keep &= ~scene.on_road(base)
        keep &= course["tree"].query(base[:, [0, 2]])[0] >= np.minimum(CLEAR, reach - 0.05)
    j, sign, base, ground = j[keep], sign[keep], base[keep], ground[keep]
    height = np.array(look["heights"])
    eye = np.repeat(base, len(height), 0)
    eye[:, 1] = np.repeat(ground, len(height)) + np.tile(height, len(base))
    j, sign, height = np.repeat(j, len(height)), np.repeat(sign, len(height)), np.tile(height, len(base))
    keep = scene.free(eye)
    return eye[keep], j[keep], sign[keep], height[keep]


def crowded(scene, eyes, aims, gap=0.35):
    way = aims - eyes
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    right = np.cross(way, [0.0, 1.0, 0.0])
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-9)
    up = np.cross(right, way)
    across, rise = (x.ravel() for x in np.meshgrid(np.linspace(-0.45, 0.45, 7), (-0.08, 0.06, 0.2), indexing="ij"))
    rays = way[:, None] + right[:, None] * across[:, None] + up[:, None] * rise[:, None]
    steps = np.arange(gap * 2, OPEN, gap)
    at = eyes[:, None, None] + rays[:, :, None] * steps[:, None]
    return (scene.blocked(at) | scene.veiled(at)).any(2).mean(1)


def pick(course, scene, a, cap, look, least, far):
    s, n = course["s"], len(course["s"])
    eye, j, sign, height = candidates(course, scene, a, look)
    if not len(eye):
        return None
    end = min(int(np.searchsorted(s, s[a] + cap)), n - 1)
    idx = np.unique(np.r_[np.arange(a, end, STRIDE), end])
    target = course["target"][idx]
    distance = np.linalg.norm(target[None] - eye[:, None], axis=2)
    seen = scene.sees(eye, target) & (distance <= far)
    share = np.cumsum(seen, 1) / (np.arange(len(idx)) + 1)
    good = seen & (share >= SEEN)
    last = np.where(good.any(1), len(idx) - 1 - np.argmax(good[:, ::-1], 1), 0)
    span = s[idx[last]] - s[a]
    outside = (course["radius"][j] < BEND) & (-course["direction"][j] * sign > 0)
    score = span + 6.0 * outside + 5.0 * course["busy"][j] - height - 0.05 * np.abs(s[j] - s[a] - 0.75 * cap) - CROWD * np.maximum(crowded(scene, eye, course["target"][a]), crowded(scene, eye, course["target"][(a + idx[last]) // 2]))
    best = int(np.argmax(score))
    if span[best] >= least:
        return eye[best], int(idx[last[best]]), float(share[best, last[best]])
    count = min(len(idx), max(2, int(np.searchsorted(s[idx], s[a] + least)) + 1))
    best = int(np.argmax(share[:, count - 1] - 0.01 * height - 0.4 * crowded(scene, eye, course["target"][(a + idx[count - 1]) // 2])))
    return eye[best], int(idx[count - 1]), float(share[best, count - 1])


def course_of(lane, marks=()):
    p = lane.points["position"].astype(float)
    ahead = np.gradient(p, axis=0)
    ahead[:, 1] = 0
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    radius = lane.extra["radius"].astype(float)
    radius = np.where(radius > 0, radius, 9000.0)
    busy = radius < TIGHT
    if len(marks):
        busy |= cKDTree(np.asarray(marks, float)).query(p)[0] < NEAR
    return {
        "p": p,
        "s": lane.points["length"].astype(float),
        "left": np.stack([ahead[:, 2], np.zeros(len(p)), -ahead[:, 0]], 1),
        "side": (lane.extra["side_left"].astype(float), lane.extra["side_right"].astype(float)),
        "radius": radius,
        "direction": lane.extra["direction"].astype(float),
        "target": p + np.array([0.0, SUBJECT, 0.0]),
        "tree": cKDTree(p[:, [0, 2]]),
        "busy": busy,
    }


def place(lane, scene=None, marks=(), look=TV):
    scene = scene or Scene()
    course = course_of(lane, marks)
    s, n, target = course["s"], len(course["s"]), course["target"]
    plain = {"anchors": look.anchors, "offsets": look.offsets, "heights": look.heights}
    out = []
    a = 0
    while a < n - 1:
        reach = int(np.searchsorted(s, s[a] + look.short))
        cap = look.short if course["busy"][a:reach].any() else look.long
        if s[-1] - s[a] < cap + look.least:
            cap = s[-1] - s[a] + 1.0
        found = pick(course, scene, a, cap, plain, look.least, look.far)
        for more in (WIDER, ABOVE):
            if found is not None and found[2] >= SEEN and s[found[1]] - s[a] >= look.least:
                break
            again = pick(course, scene, a, cap, more, look.least, look.far)
            if again is not None and (found is None or (again[2] >= SEEN) > (found[2] >= SEEN) or (s[again[1]], again[2]) > (s[found[1]], found[2])):
                found = again
        if found is None:
            b = min(int(np.searchsorted(s, s[a] + look.least)), n - 1)
            found = course["p"][(a + b) // 2] + np.array([0.0, OVERHEAD, 0.0]), max(b, a + 1), 1.0
        eye, b, share = found
        if n - 1 - b <= STRIDE:
            b = n - 1
        distance = np.linalg.norm(target[a : b + 1] - eye, axis=1)
        aim = target[(a + b) // 2] - eye
        out.append(
            {
                "position": eye,
                "forward": aim / np.linalg.norm(aim),
                "start": a,
                "end": b,
                "enter": 0.0 if a == 0 else float(s[a] / s[-1]),
                "leave": 1.0 if b == n - 1 else float(s[b] / s[-1]),
                "min_fov": zoom(distance.max(), high=40.0),
                "max_fov": max(zoom(distance.min()), zoom(distance.max(), high=40.0) + 2.0),
                "far": float(distance.max()),
                "seen": share,
            }
        )
        a = b
    return out


def text(cameras, name="TV 1"):
    rows = [f"[HEADER]\nVERSION=3\nCAMERA_COUNT={len(cameras)}\nSET_NAME={name}\n"]
    for i, c in enumerate(cameras):
        x, y, z = c["position"]
        fx, fy, fz = c["forward"]
        near = max(20.0, 0.6 * c["far"])
        rows.append(
            f"[CAMERA_{i}]\nNAME=Camera {i + 1}\nPOSITION={x:.3f} ,{y:.3f} ,{z:.3f}\nFORWARD={fx:.5f} ,{fy:.5f} ,{fz:.5f}\nUP=0 ,1 ,0\n"
            f"MIN_FOV={c['min_fov']:.1f}\nMAX_FOV={c['max_fov']:.1f}\nIN_POINT={c['enter']:.6f}\nOUT_POINT={c['leave']:.6f}\n"
            f"SHADOW_SPLIT0={near:.0f}\nSHADOW_SPLIT1={2.5 * near:.0f}\nSHADOW_SPLIT2={6 * near:.0f}\n"
            "NEAR_PLANE=0.3\nFAR_PLANE=6000\nMIN_EXPOSURE=0.3\nMAX_EXPOSURE=0.6\n"
            "DOF_FACTOR=5\nDOF_RANGE=5000\nDOF_FOCUS=0\nDOF_MANUAL=0\nSPLINE=\nSPLINE_ROTATION=0\nFOV_GAMMA=0.5\n"
            "SPLINE_ANIMATION_LENGTH=15\nIS_FIXED=0\n"
        )
    return "\n".join(rows)


def write_cameras(folder, lane, scene=None, marks=(), looks=(TV, CLOSE)):
    made = []
    for i, look in enumerate(looks):
        cameras = place(lane, scene, marks, look)
        (folder / ("cameras.ini" if i == 0 else f"cameras_{i}.ini")).write_text(text(cameras, look.name), encoding="ascii")
        made.append(cameras)
    return made
