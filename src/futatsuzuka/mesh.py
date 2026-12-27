import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

from .kn5 import LIMIT, Mesh

SHOULDER = 0.55
SAG = 0.02
FALL = 1.4
RISE = 2.2
RINGS = ((12, 0.5), (35, 1.0), (90, 2.5), (290, 8.0))


def to_track(points, origin):
    p = np.asarray(points, float)
    return np.stack([p[..., 0] - origin[0], p[..., 2], -(p[..., 1] - origin[1])], axis=-1)


def road_meshes(road, origin, length=50.0, name="1ROAD", material="asphalt"):
    n, k = road.heights.shape
    f = np.linspace(0, 1, k)
    xy = road.position(f)
    p = to_track(np.concatenate([xy, road.heights[..., None]], -1), origin)
    s = road.s
    off = (f - 0.5) * road.width[:, None]
    uv = np.stack([off / 4.0, np.repeat(s[:, None] / 4.0, k, 1)], -1)
    out = []
    step = max(round(length / (s[-1] / (n - 1))), 1)
    for c, a in enumerate(range(0, n - 1, step)):
        b = min(a + step, n - 1) + 1
        rows = b - a
        i = np.arange(rows * k).reshape(rows, k)
        q = [i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]]
        t = np.concatenate([np.stack([q[0], q[2], q[1]], -1), np.stack([q[0], q[3], q[2]], -1)])
        t = t.reshape(-1, 3)
        m = Mesh(f"{name}_{c:03d}", p[a:b].reshape(-1, 3), uv[a:b].reshape(-1, 2), t, material)
        if m.normals()[:, 1].mean() < 0:
            m.triangles = t[:, ::-1]
        out.append(m)
    smooth = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    smooth /= np.linalg.norm(smooth, axis=-1, keepdims=True)
    smooth *= np.sign(smooth[..., 1:2])
    for c, a in enumerate(range(0, n - 1, step)):
        b = min(a + step, n - 1) + 1
        out[c].normal = smooth[a:b].reshape(-1, 3)
    return out


def inside_road(road, points, reach=16.0, near=12):
    n = len(road.centre) - 1
    quad = np.stack([road.right[:-1], road.right[1:], road.left[1:], road.left[:-1]], 1)
    mid = quad.mean(1)
    size = np.append(np.linalg.norm(quad - mid[:, None], axis=2).max(1) + 0.01, 0.0)
    d, i = cKDTree(mid).query(points, k=min(near, n), distance_upper_bound=reach, workers=-1)
    hit = np.zeros(len(points), bool)
    for j in range(d.shape[1]):
        k = np.nonzero((d[:, j] <= size[i[:, j]]) & ~hit)[0]
        q, p = quad[i[k, j]], points[k]
        for tri in ((0, 1, 2), (0, 2, 3)):
            side = []
            for m in range(3):
                u, v = q[:, tri[m]], q[:, tri[(m + 1) % 3]]
                side.append((v[:, 0] - u[:, 0]) * (p[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (p[:, 0] - u[:, 0]))
            side = np.stack(side)
            hit[k] |= (side > 1e-9).all(0) | (side < -1e-9).all(0)
    return hit


def dense_edge(points, longest=0.45):
    d = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    parts = []
    for a, b, n in zip(points[:-1], points[1:], np.ceil(d / longest).astype(int)):
        t = np.arange(max(n, 1))[:, None] / max(n, 1)
        parts.append(a + (b - a) * t)
    return np.concatenate([*parts, points[-1:]])


class Pile:
    def __init__(self, rows):
        self.rows, self.count = np.array(rows), len(rows)

    def add(self, more):
        end = self.count + len(more)
        if end > len(self.rows):
            grown = np.empty((max(end, 2 * len(self.rows)), *self.rows.shape[1:]), self.rows.dtype)
            grown[: self.count] = self.rows[: self.count]
            self.rows = grown
        self.rows[self.count : end] = more
        self.count = end

    def __array__(self, dtype=None, copy=None):
        return self.rows[: self.count]


class Sheet:
    def __init__(self, points, tris):
        self.points, self.tris, self.box = Pile(points), Pile(np.asarray(tris, np.int64)), Pile(self.boxes(points, tris))

    def boxes(self, points, tris):
        spots = points[tris, :2]
        return np.concatenate([spots.min(1), spots.max(1)], 1).reshape(-1, 4)

    def touched(self, low, high):
        box = np.asarray(self.box)
        return np.flatnonzero((box[:, 0] <= high[0]) & (box[:, 1] <= high[1]) & (box[:, 2] >= low[0]) & (box[:, 3] >= low[1]))

    def swap(self, gone, fresh):
        self.box.rows[gone] = np.nan
        self.tris.add(fresh)
        self.box.add(self.boxes(self.points.rows, fresh))

    def done(self):
        return np.asarray(self.points).copy(), np.asarray(self.tris)[~np.isnan(np.asarray(self.box)[:, 0])]


def cornered(sheet, spots, near):
    for spot in spots:
        around = sheet.touched(spot, spot)
        points, tris = np.asarray(sheet.points), np.asarray(sheet.tris)
        corners = points[tris[around], :2]
        ahead = np.roll(corners, -1, 1)
        long = np.hypot(*(ahead - corners).transpose(2, 0, 1))
        off = ((ahead - corners)[..., 0] * (spot - corners)[..., 1] - (ahead - corners)[..., 1] * (spot - corners)[..., 0]) / np.maximum(long, 1e-9)
        deep = np.where((off > 0).all(1) | (off < 0).all(1), np.abs(off).min(1), 0)
        if not len(deep) or deep.max() < near:
            continue
        k = around[deep.argmax()]
        a, b, c = tris[k]
        share = np.linalg.solve(np.c_[points[[a, b, c], :2], np.ones(3)].T, np.r_[spot, 1.0])
        m = len(points)
        sheet.points.add(np.r_[spot, share @ points[[a, b, c], 2]][None])
        sheet.swap([k], np.array([[a, b, m], [b, c, m], [c, a, m]]))


def cut(points, tris, polygons, near=0.02):
    sheet = Sheet(np.asarray(points, float), np.asarray(tris))
    for polygon in polygons:
        mine = sheet.touched(polygon.min(0), polygon.max(0))
        points = np.asarray(sheet.points)
        used, own = np.unique(np.asarray(sheet.tris)[mine], return_inverse=True)
        few, fresh = parted(points[used], own.reshape(-1, 3), polygon, near)
        names = np.r_[used, len(points) + np.arange(len(few) - len(used))]
        sheet.points.add(few[len(used) :])
        sheet.swap(mine, names[fresh])
    return sheet.done()


def parted(points, tris, polygon, near):
    sheet = Sheet(points, tris)
    cornered(sheet, polygon, near)
    for a, b in zip(polygon, np.roll(polygon, -1, 0)):
        long = np.hypot(*(b - a))
        if long < 1e-6:
            continue
        way = (b - a) / long
        low, high = np.minimum(a, b), np.maximum(a, b)
        mine = sheet.touched(low, high)
        points, t = np.asarray(sheet.points), np.asarray(sheet.tris)[mine]
        off = (points[t, :2] - a) @ np.array([-way[1], way[0]])
        off = np.where(np.abs(off) < near, 0.0, off)
        next_off, u = np.roll(off, -1, 1), np.roll(t, -1, 1)
        over = off * next_off < 0
        share = np.divide(off, off - next_off, out=np.zeros_like(off), where=over)
        at = points[t] + (points[u] - points[t]) * share[..., None]
        along = (at[..., :2] - a) @ way
        over &= (along > -1e-6) & (along < long + 1e-6)
        if not over.any():
            continue
        _, first, back = np.unique(np.sort(np.stack([t[over], u[over]], 1), 1), axis=0, return_index=True, return_inverse=True)
        made = np.full(t.shape, -1)
        made[over] = len(points) + back.ravel()
        sheet.points.add(at[over][first])
        count, fresh = over.sum(1), []
        one = np.flatnonzero(count == 1)
        k = over[one].argmax(1)
        v = [t[one, (k + i) % 3] for i in range(3)]
        q = made[one, k]
        fresh += [np.c_[v[0], q, v[2]], np.c_[q, v[1], v[2]]]
        two = np.flatnonzero(count == 2)
        k = ((~over[two]).argmax(1) + 2) % 3
        top, left, right = (t[two, (k + i) % 3] for i in range(3))
        p, q = made[two, k], made[two, (k + 2) % 3]
        fresh += [np.c_[top, p, q], np.c_[p, left, right], np.c_[p, right, q]]
        sheet.swap(mine[count > 0], np.concatenate(fresh))
    return sheet.done()


def inside_polygon(points, polygon):
    p, q = np.asarray(points, float), np.asarray(polygon, float)
    hit = np.zeros(len(p), bool)
    boxed = np.flatnonzero(((p >= q.min(0)) & (p <= q.max(0))).all(1))
    boxed = boxed[np.argsort(p[boxed, 1], kind="stable")]
    x, y = p[boxed].T
    odd = np.zeros(len(boxed), bool)
    ends = np.searchsorted(y, q[:, 1])
    for a, b, i, j in zip(q, np.roll(q, -1, 0), ends, np.roll(ends, -1)):
        if i != j:
            span = slice(min(i, j), max(i, j))
            odd[span] ^= x[span] < (b[0] - a[0]) / (b[1] - a[1]) * (y[span] - a[1]) + a[0]
    hit[boxed] = odd
    return hit


def banked(verge, bank, spots, reach=4.0):
    fill, cut = np.full(len(spots), -np.inf), np.full(len(spots), np.inf)
    gap, _ = verge.query(spots, distance_upper_bound=reach)
    close = np.flatnonzero(np.isfinite(gap))
    pairs = verge.sparse_distance_matrix(cKDTree(spots[close]), reach, output_type="coo_matrix")
    beyond = np.maximum(pairs.data - SHOULDER, 0)
    np.maximum.at(fill, close[pairs.col], bank[pairs.row] - SAG - beyond * FALL)
    np.minimum.at(cut, close[pairs.col], bank[pairs.row] - SAG + beyond * RISE)
    return fill, cut


def shaped(ground, fill, cut):
    return np.maximum(np.minimum(ground, cut), fill)


def pinned(road, points, free=None, reach=0.004):
    out = np.array(points, float)
    line = np.concatenate([dense_edge(np.c_[road.left, road.heights[:, -1]], 0.005), dense_edge(np.c_[road.right, road.heights[:, 0]], 0.005)])
    gap, i = cKDTree(line[:, :2]).query(out[:, :2], distance_upper_bound=0.05)
    on = gap < reach if free is None else (gap < reach) & free
    out[on, 2] = line[i[on], 2]
    return out


def apart(road, fine, spots, reach=np.inf, close=14.0):
    gap = cKDTree(road.centre).query(spots, distance_upper_bound=reach)[0]
    return gap if fine is None else np.minimum(gap, cKDTree(fine).query(spots, distance_upper_bound=reach)[0] + close)


def gridded(lo, hi, cell, road, fine, reach, block=60.0):
    tree = cKDTree(road.centre if fine is None else np.vstack([road.centre, fine]))
    e, n = np.arange(lo[0], hi[0], cell), np.arange(lo[1], hi[1], cell)
    count = max(round(block / cell), 1)
    for i in range(0, len(n), count):
        for j in range(0, len(e), count):
            x, y = e[j : j + count], n[i : i + count]
            middle = np.array([x[0] + x[-1], y[0] + y[-1]]) / 2
            if tree.query(middle)[0] <= reach + np.hypot(x[-1] - x[0], y[-1] - y[0]) / 2 + 1e-6:
                yield np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)


def terrain(dem, road, rings=RINGS, pads=(), shelves=(), fine=None):
    lo, hi = road.centre.min(0) - rings[-1][0], road.centre.max(0) + rings[-1][0]
    clouds = []
    inner = 0.0
    for reach, cell in rings:
        g = np.concatenate(list(gridded(lo, hi, cell, road, fine, reach)))
        d = apart(road, fine, g, reach)
        g = g[(d < reach) & (d >= inner)]
        clouds.append(g)
        inner = reach
    g = np.concatenate(clouds)
    across = np.linspace(0, 1, road.heights.shape[1])
    sides = [
        dense_edge(np.c_[road.left, road.heights[:, -1]]),
        dense_edge(np.c_[road.right, road.heights[:, 0]]),
        dense_edge(np.c_[road.position(across)[0], road.heights[0]]),
        dense_edge(np.c_[road.position(across)[-1], road.heights[-1]]),
    ]
    edges3 = np.concatenate([sides[0], sides[1], *(x[1:-1] for x in sides[2:])])
    for line in shelves:
        near, _ = cKDTree(edges3[:, :2]).query(line[:, :2])
        edges3 = np.concatenate([edges3, line[(near > 0.1) & ~inside_road(road, line[:, :2])]])
    verge, bank = cKDTree(np.concatenate(sides[:2])[:, :2]), np.concatenate(sides[:2])[:, 2]
    for side in sides[:2]:
        way = np.gradient(side[:, :2], axis=0)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        for turn in (1.0, -1.0):
            line = side[:, :2] + np.c_[-way[:, 1], way[:, 0]] * turn * SHOULDER
            gap, _ = verge.query(line)
            flat = np.isfinite(dem.sample(line[:, 0], line[:, 1])) & (gap > SHOULDER - 0.05) & ~inside_road(road, line)
            for pad in pads:
                if pad["z"] is not None:
                    flat &= ~inside_polygon(line, pad["polygon"])
            line = np.c_[line, side[:, 2] - SAG][flat]
            near, _ = cKDTree(edges3[:, :2]).query(line[:, :2])
            edges3 = np.concatenate([edges3, line[near > 0.2]])
    for pad in pads:
        rim = dense_edge(np.c_[np.vstack([pad["polygon"], pad["polygon"][:1]]), np.zeros(len(pad["polygon"]) + 1)])
        rim[:, 2] = dem.sample(rim[:, 0], rim[:, 1]) if pad["z"] is None else pad["z"]
        rim = rim[np.isfinite(rim[:, 2])]
        near, _ = cKDTree(edges3[:, :2]).query(rim[:, :2])
        edges3 = np.concatenate([edges3, rim[(near > 0.35) & ~inside_road(road, rim[:, :2])]])
    edges3 = edges3[np.unique(np.round(edges3[:, :2], 4), axis=0, return_index=True)[1]]
    edges = edges3[:, :2]
    d, _ = cKDTree(edges).query(g, distance_upper_bound=0.35)
    g = g[~np.isfinite(d)]
    g = g[~inside_road(road, g)]
    z = dem.sample(g[:, 0], g[:, 1])
    z = np.where(np.isfinite(z), shaped(np.nan_to_num(z), *banked(verge, bank, g)), z)
    for pad in pads:
        if pad["z"] is None:
            continue
        z[inside_polygon(g, pad["polygon"])] = pad["z"]
    keep = np.isfinite(z)
    g, z = g[keep], z[keep]
    xy = np.concatenate([edges, g])
    pts = np.c_[xy, np.r_[edges3[:, 2], z]]
    return pts, knitted(road, pts, rings, fine)


def knitted(road, points, rings=RINGS, fine=None):
    xy = points[:, :2]
    tri = Delaunay(xy - xy.mean(0)).simplices
    cen = xy[tri].mean(1)
    on_road = inside_road(road, cen)
    size = np.max([np.hypot(*(xy[tri[:, i]] - xy[tri[:, i - 1]]).T) for i in range(3)], axis=0)
    dist = apart(road, fine, cen)
    cells = np.array([c for _, c in rings])
    allowed = cells[np.minimum(np.searchsorted([r for r, _ in rings], dist), len(rings) - 1)]
    tri = mended(road, points, tri, ~on_road & (size < np.maximum(allowed * 4, 3.0)))
    a, b, c = (xy[tri[:, i]] for i in range(3))
    ccw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri[ccw < 0] = tri[ccw < 0][:, ::-1]
    return tri


def mended(road, points, tris, keep, reach=14.0, near=64):
    middle = points[:, :2][tris].mean(1)
    gap, _ = cKDTree(road.centre).query(middle, distance_upper_bound=reach + 1, workers=-1)
    under = np.flatnonzero(gap < reach)
    under = under[inside_road(road, middle[under], near=near)]
    keep = np.array(keep, bool)
    keep[under] = pocketed(road, points, tris[under])
    return tris[keep]


def pocketed(road, points, tris, reach=0.004):
    out = np.zeros(len(tris), bool)
    spots = points[tris, :2]
    for edge, turn in ((road.left, 1.0), (road.right, -1.0)):
        line = dense_edge(np.c_[edge, np.zeros(len(edge))], 0.01)
        gap, k = cKDTree(line[:, :2]).query(spots.reshape(-1, 2), distance_upper_bound=reach)
        on = np.isfinite(gap).reshape(-1, 3).all(1)
        order = np.argsort(k.reshape(-1, 3)[on], axis=1)
        a, b, c = (np.take_along_axis(spots[on], order[:, i, None, None], 1)[:, 0] for i in range(3))
        cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        out[on] |= cross * turn > 0
    return out


def settle(tris, label, least=12):
    edges = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(tris)), 3)
    order = np.lexsort(edges.T)
    same = (edges[order][1:] == edges[order][:-1]).all(1)
    a, b = owner[order][:-1][same], owner[order][1:][same]
    kinds, code = np.unique(label, return_inverse=True)
    inside = code[a] == code[b]
    graph = coo_matrix((np.ones(inside.sum()), (a[inside], b[inside])), shape=(len(tris),) * 2)
    _, patch = connected_components(graph, directed=False)
    small = np.bincount(patch)[patch] < least
    votes = np.zeros((patch.max() + 1, len(kinds)))
    for x, y in ((a, b), (b, a)):
        use = small[x] & ~small[y]
        np.add.at(votes, (patch[x[use]], code[y[use]]), 1)
    change = small & (votes[patch].sum(1) > 0)
    out = code.copy()
    out[change] = votes[patch[change]].argmax(1)
    return kinds[out]


def split_by_chunk(points, tris, chunk):
    out = []
    for c in np.unique(chunk):
        todo = [tris[chunk == c]]
        while todo:
            t = todo.pop()
            used, inv = np.unique(t, return_inverse=True)
            if len(used) > LIMIT:
                half = len(t) // 2
                todo += [t[half:], t[:half]]
                continue
            out.append((int(c), used, inv.reshape(-1, 3)))
    return out


def facing_up(p, tris):
    turn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])[:, 1].sum()
    return tris if turn > 0 else tris[:, ::-1]
