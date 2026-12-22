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
    d, i = cKDTree(mid).query(points, k=min(near, n), distance_upper_bound=reach)
    hit = np.zeros(len(points), bool)
    for j in range(d.shape[1]):
        k = np.nonzero(np.isfinite(d[:, j]) & ~hit)[0]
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


def inside_polygon(points, polygon):
    p, q = np.asarray(points, float), np.asarray(polygon, float)
    hit = np.zeros(len(p), bool)
    for a, b in zip(q, np.roll(q, -1, 0)):
        cross = (a[1] > p[:, 1]) != (b[1] > p[:, 1])
        run = np.divide(b[0] - a[0], b[1] - a[1]) if a[1] != b[1] else 0.0
        hit ^= cross & (p[:, 0] < run * (p[:, 1] - a[1]) + a[0])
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


def terrain(dem, road, rings=RINGS, pads=(), shelves=(), fine=None):
    lo, hi = road.centre.min(0) - rings[-1][0], road.centre.max(0) + rings[-1][0]
    clouds = []
    inner = 0.0
    for reach, cell in rings:
        e, n = np.arange(lo[0], hi[0], cell), np.arange(lo[1], hi[1], cell)
        g = np.stack(np.meshgrid(e, n), -1).reshape(-1, 2)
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
    gap, _ = cKDTree(road.centre).query(middle)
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
