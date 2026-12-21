import numpy as np

from futatsuzuka.edges import corrected, laid, trace, traced
from futatsuzuka.grid import Raster


def test_trace_follows_the_cheapest_line_across_a_gap():
    want = (20 + 8 * np.sin(np.arange(200) / 30)).round().astype(int)
    cost = np.ones((50, 200))
    cost[want, np.arange(200)] = 0
    cost[:, 90:100] = 1
    found = trace(cost, 1, 0.1)
    assert np.abs(found - want).max() <= 2


def painted(left, right, middle, n=600):
    offsets = np.arange(10, -10.01, -0.1)
    rng = np.random.default_rng(2)
    inside = (offsets < left) & (offsets > right)
    shine = np.where(inside, 1000.0, 2600.0)
    shine[np.abs(offsets - middle) < 0.12] = 1900
    rgb = np.where(inside, 110.0, 80.0)
    many = np.repeat(shine[:, None], n, 1) + rng.normal(0, 60, (len(offsets), n))
    many[:, 250:300][offsets > 1] = 0
    look = np.repeat(np.repeat(rgb[:, None], n, 1)[..., None], 3, 2)
    return offsets, look, many, np.zeros((len(offsets), n))


def test_pavement_edges_and_centre_line_are_found_under_a_tree():
    middle, left, right = traced(*painted(3.6, -3.9, 0.2))
    inner = slice(10, -10)
    assert np.abs(middle[inner] - 0.2).max() < 0.25
    assert np.abs(left[inner] - 3.6).max() < 0.35
    assert np.abs(right[inner] + 3.9).max() < 0.35


def test_corrections_replace_the_edge_only_inside_their_span():
    s = np.arange(0, 100, 0.5)
    out = corrected(s, {"left": np.full(200, 3.0), "right": np.full(200, -3.0)}, [("left", 40.0, 5.0), ("left", 60.0, 6.0)])
    assert abs(out["left"][100] - 5.5) < 0.05
    assert abs(out["left"][20] - 3.0) < 1e-6 and abs(out["left"][-1] - 3.0) < 1e-6
    assert (out["right"] == -3.0).all()


def test_the_surface_is_laid_between_the_edges_at_the_measured_height():
    east, north = np.meshgrid(np.arange(0, 100, 0.25) + 0.125, np.arange(20, 0, -0.25) - 0.125)
    dem = Raster((0.05 * east + 0.02 * north).astype(np.float32), 0.0, 20.0, 0.25)
    x = np.arange(5, 95, 0.5)
    road = laid(dem, np.c_[x, np.full(len(x), 13.5)], np.c_[x, np.full(len(x), 6.5)])
    assert np.abs(road.width - 7).max() < 0.02
    flat = road.position(np.linspace(0, 1, road.heights.shape[1]))
    assert np.abs(road.heights - 0.05 * flat[..., 0] - 0.02 * flat[..., 1])[10:-10].max() < 0.03
