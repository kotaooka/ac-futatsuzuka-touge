import numpy as np
import pytest
from test_road import synthetic

from futatsuzuka.mesh import (
    FALL,
    SAG,
    SHOULDER,
    cut,
    inside_polygon,
    mended,
    pinned,
    pocketed,
    road_meshes,
    settle,
    split_by_chunk,
    terrain,
)
from futatsuzuka.road import extract_road


def heights_below(points, tris, xz):
    out = np.full(len(xz), np.nan)
    a, b, c = (points[tris[:, i]] for i in range(3))
    v0, v1 = (b - a)[:, [0, 2]], (c - a)[:, [0, 2]]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    for i, q in enumerate(xz):
        w = q - a[:, [0, 2]]
        u = (w[:, 0] * v1[:, 1] - v1[:, 0] * w[:, 1]) / den
        v = (v0[:, 0] * w[:, 1] - w[:, 0] * v0[:, 1]) / den
        hit = np.nonzero((u >= -1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5))[0]
        if len(hit):
            k = hit[0]
            out[i] = a[k, 1] + u[k] * (b - a)[k, 1] + v[k] * (c - a)[k, 1]
    return out


def test_road_has_no_holes_steps_or_flipped_faces():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    meshes = road_meshes(road, (0.0, 0.0))
    p, t = [], []
    n = 0
    for m in meshes:
        p.append(m.points)
        t.append(m.triangles + n)
        n += len(m.points)
        assert (m.normals()[:, 1] > 0).all()
    p, t = np.concatenate(p), np.concatenate(t)
    for f in (0.05, 0.5, 0.95):
        q = road.position(np.array([f]))[5:-5, 0]
        y = heights_below(p, t, np.c_[q[:, 0], -q[:, 1]])
        assert np.isfinite(y).all()
        assert np.abs(np.diff(y)).max() < 0.15


def test_terrain_meets_the_road_edge_without_covering_the_road():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    pts, tris = terrain(dem, road, rings=((6, 0.5), (20, 1.0)))
    cen = pts[tris].mean(1)
    k = np.argmin(np.hypot(*(cen[:, None, :2] - road.centre[None, 20:-20:4]).transpose(2, 0, 1)), 1)
    d = np.hypot(*(cen[:, :2] - road.centre[20:-20:4][k]).T)
    assert d.min() > 1.6
    edge = {tuple(v) for v in np.round(road.left[5:-5], 3)}
    used = {tuple(v) for v in np.round(pts[np.unique(tris)][:, :2], 3)}
    assert len(edge - used) == 0


def test_chunks_stay_under_the_vertex_limit_and_keep_every_triangle():
    rng = np.random.default_rng(0)
    pts = rng.random((90000, 3))
    tris = rng.integers(0, 90000, (120000, 3))
    parts = split_by_chunk(pts, tris, np.zeros(len(tris), int))
    assert sum(len(t) for _, _, t in parts) == len(tris)
    assert max(len(i) for _, i, _ in parts) <= 65535


def layby_road():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    n = np.gradient(road.centre, axis=0)
    n = np.c_[-n[:, 1], n[:, 0]] / np.hypot(*n.T)[:, None]
    bump = np.zeros(len(road.centre))
    bump[200:212] = 4.0
    bump[300:304] = 3.0
    road.left = road.left + n * bump[:, None]
    road.right = road.right - n * np.roll(bump, 150)[:, None]
    return dem, road


def test_terrain_leaves_no_gap_beside_a_layby():
    dem, road = layby_road()
    pts, tris = terrain(dem, road, rings=((8, 0.5), (20, 1.0)))
    xyz = np.c_[pts[:, 0], pts[:, 2], -pts[:, 1]]
    n = np.gradient(road.centre, axis=0)
    n = np.c_[-n[:, 1], n[:, 0]] / np.hypot(*n.T)[:, None]
    miss = 0
    for edge, side in ((road.left, 1), (road.right, -1)):
        for gap in (0.12, 0.6):
            q = edge[180:420] + side * gap * n[180:420]
            y = heights_below(xyz, tris, np.c_[q[:, 0], -q[:, 1]])
            miss += np.isnan(y).sum()
    assert miss == 0


def test_lone_faces_take_the_label_around_them():
    n = 12
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    tris = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    label = np.full(len(tris), "cliff", dtype="<U12")
    column = np.r_[np.arange(len(a)), np.arange(len(a))] % (n - 1)
    label[column >= 6] = "ground"
    clean = label.copy()
    label[[25, 25 + len(a)]] = "ground"
    assert (settle(tris, label) == clean).all()


class Ledge:
    def sample(self, east, north, order=1):
        return np.where(np.abs(np.asarray(north, float)) < 2.05, 10.0, 7.0) + 0 * np.asarray(east, float)


def test_the_ground_keeps_a_shoulder_before_it_falls_away():
    from futatsuzuka.road import Road

    x = np.arange(0, 40.25, 0.5)
    centre = np.c_[x, 0 * x]
    road = Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.full((len(x), 17), 10.0), np.zeros(len(x), bool), along=x)
    pts, _ = terrain(Ledge(), road, rings=((6, 0.5), (20, 1.0)))
    inner = (pts[:, 0] > 5) & (pts[:, 0] < 35)
    away = np.abs(pts[:, 1]) - 2.0
    beside = inner & (away > 0.05) & (away < SHOULDER + 0.02)
    assert beside.sum() > 50
    assert pts[beside, 2].min() > 9.9
    slope = inner & (away > SHOULDER + 0.05) & (away < 2.5)
    assert (pts[slope, 2] >= 10.0 - SAG - (away[slope] - SHOULDER) * FALL - 1e-6).all()
    assert pts[inner & (away > 4), 2].max() < 7.01


class Rise:
    def sample(self, east, north, order=1):
        return 10.0 + 3.0 * np.clip(np.abs(np.asarray(north, float)) - 2.0, 0, None) + 0 * np.asarray(east, float)


def test_a_bank_starts_behind_a_level_verge_and_the_road_edge_is_put_back():
    from futatsuzuka.road import Road

    x = np.arange(0, 40.25, 0.5)
    centre = np.c_[x, 0 * x]
    road = Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.full((len(x), 17), 10.0), np.zeros(len(x), bool), along=x)
    pts, _ = terrain(Rise(), road, rings=((6, 0.5), (20, 1.0)))
    inner = (pts[:, 0] > 5) & (pts[:, 0] < 35)
    away = np.abs(pts[:, 1]) - 2.0
    verge = inner & (away > 0.05) & (away < SHOULDER + 0.02)
    assert verge.sum() > 50
    assert np.abs(pts[verge, 2] - (10.0 - SAG)).max() < 1e-6
    assert pts[inner & (away > 2.0), 2].min() > 12.0
    edge = inner & (np.abs(away) < 1e-6)
    sunk = pts.copy()
    sunk[edge, 2] -= 0.4
    fixed = pinned(road, sunk)
    assert np.abs(fixed[edge, 2] - 10.0).max() < 1e-9
    assert (fixed[~edge] == sunk[~edge]).all()


def test_ground_inside_a_fold_of_the_road_edge_is_kept_and_ground_under_the_road_is_dropped():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    i = len(road.s) // 2
    out = (road.left[i] - road.right[i]) / road.width[i]
    points = np.c_[np.vstack([road.left[i : i + 3], road.right[i : i + 3], road.left[i] + out * 2.0, road.left[i + 2] + out * 2.0]), np.zeros(8)]
    a, b = road.left[i + 1] - road.left[i], road.left[i + 2] - road.left[i]
    bend = a[0] * b[1] - a[1] * b[0]
    assert pocketed(road, points, np.array([[0, 1, 2]])).tolist() == [bend > 0]
    assert pocketed(road, points, np.array([[3, 4, 5]])).tolist() == [bend < 0]
    assert pocketed(road, points, np.array([[0, 1, 4]])).tolist() == [False]
    tris = np.array([[0, 1, 4], [0, 4, 3], [0, 6, 7], [0, 7, 2]])
    kept = mended(road, points, tris, np.ones(4, bool))
    assert kept.tolist() == tris[2:].tolist()


def test_the_ground_meets_the_end_of_a_crowned_road_without_a_lip():
    from scipy.spatial import cKDTree

    from futatsuzuka.mesh import terrain
    from futatsuzuka.road import Road

    s = np.arange(0.0, 60.5, 0.5)
    centre = np.c_[np.zeros(len(s)), -s]
    crowned = Road(centre, centre + [4, 0], centre - [4, 0], np.tile([0.0, 0.03, 0.05, 0.03, 0.0], (len(s), 1)), np.zeros(len(s), bool))

    class Level:
        def sample(self, east, north, order=1):
            return np.zeros(np.broadcast_shapes(np.shape(east), np.shape(north)))

    points, _ = terrain(Level(), crowned)
    for end in (0, -1):
        rim = crowned.position(np.linspace(0, 1, 5))[end]
        gap, i = cKDTree(points[:, :2]).query(rim)
        assert gap.max() < 0.02
        assert points[i, 2] == pytest.approx(crowned.heights[end], abs=0.002)


def area(points, tris):
    a, b, c = (points[tris[:, i], :2] for i in range(3))
    return ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2


@pytest.mark.parametrize("shape", [[[2.13, 1.9], [7.31, 2.7], [6.2, 7.77], [1.4, 6.1]], [[-3, 4.21], [13, 4.9], [13, 20], [-3, 20]]])
def test_the_ground_is_parted_along_the_rim_of_a_pavement(shape):
    from scipy.spatial import Delaunay

    shape = np.array(shape, float)
    rng = np.random.default_rng(3)
    xy = np.r_[rng.uniform(0, 10, (300, 2)), [[0, 0], [10, 0], [10, 10], [0, 10]]]
    points = np.c_[xy, 0.1 * xy[:, 0] - 0.05 * xy[:, 1]]
    tris = Delaunay(xy).simplices
    p, t = cut(points, tris, [shape])
    assert area(p, t).sum() == pytest.approx(area(points, tris).sum()) and area(p, t).min() > -1e-9
    assert p[:, 2] == pytest.approx(0.1 * p[:, 0] - 0.05 * p[:, 1])
    mine = inside_polygon(p[t][:, :, :2].mean(1), shape)
    spots = rng.uniform(0, 10, (20000, 2))
    truth = inside_polygon(spots, shape).mean() * 100
    assert abs(area(p, t)[mine].sum() - truth) < 1.2
    a, b = shape, np.roll(shape, -1, 0)
    far = np.full(len(p), np.inf)
    for u, v in zip(a, b):
        k = np.clip(((p[:, :2] - u) @ (v - u)) / ((v - u) @ (v - u)), 0, 1)[:, None]
        far = np.minimum(far, np.hypot(*(p[:, :2] - u - k * (v - u)).T))
    off = np.where(inside_polygon(p[:, :2], shape), 1, -1) * far
    assert not ((off[t].max(1) > 0.03) & (off[t].min(1) < -0.03)).any()
