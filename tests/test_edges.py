from pathlib import Path

import numpy as np

from futatsuzuka.edges import drawn, laid, load_marks, trace, traced, widened
from futatsuzuka.grid import Raster

DATA = Path(__file__).resolve().parents[1] / "data"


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


def test_marks_make_smooth_lines_at_the_measured_offsets():
    x = np.arange(0, 200, 0.5)
    marks = {"left": np.array([[0, 3.0], [100, 3.4], [200, 3.4]]), "right": np.array([[0, -3.2], [200, -3.2]])}
    lines = drawn(np.c_[x, np.zeros(len(x))], marks)
    at = np.searchsorted(lines["left"][:, 0], [10, 150])
    assert np.abs(lines["left"][at, 1] - [3.0, 3.4]).max() < 0.06
    assert np.abs(lines["right"][:, 1] + 3.2).max() < 0.01
    assert np.abs(np.diff(lines["left"][:, 1]) / 0.1).max() < 0.02
    left, right = widened(lines)
    assert np.abs(left[:, 1] - lines["left"][:, 1] - 0.4).max() < 0.01 and np.abs(right[:, 1] + 3.6).max() < 0.01


def test_the_real_marks_never_change_the_width_abruptly():
    marks = load_marks(DATA / "lanes.csv")
    for rows in marks.values():
        assert (np.diff(rows[:, 0]) > 0).all()
        assert np.abs(np.diff(rows[:, 1]) / np.diff(rows[:, 0])).max() < 0.075


def test_measured_pavement_edges_are_used_where_they_are_given():
    x = np.arange(0, 50, 0.5)
    lines = {name: np.c_[x, np.full(len(x), y)] for name, y in (("left", 3.0), ("right", -3.0), ("left_edge", 5.0))}
    left, right = widened(lines)
    assert np.allclose(left[:, 1], 5.0) and np.allclose(right[:, 1], -3.4)


def test_the_surface_crosses_a_bridge_from_bank_to_bank():
    x = np.arange(0.5, 60, 0.5)
    z = np.full((80, 280), 10.0)
    z[:, 100:140] = 4.0
    road = laid(Raster(z, -5.0, 20.0, 0.25), np.c_[x, np.full(len(x), 13.5)], np.c_[x, np.full(len(x), 6.5)], gaps=[(18, 32)])
    assert np.allclose(road.heights, 10.0, atol=0.02)
    assert road.filled[(road.s > 20) & (road.s < 30)].all()


def test_the_surface_is_laid_between_the_edges_at_the_measured_height():
    east, north = np.meshgrid(np.arange(0, 100, 0.25) + 0.125, np.arange(20, 0, -0.25) - 0.125)
    dem = Raster((0.05 * east + 0.02 * north).astype(np.float32), 0.0, 20.0, 0.25)
    x = np.arange(5, 95, 0.5)
    road = laid(dem, np.c_[x, np.full(len(x), 13.5)], np.c_[x, np.full(len(x), 6.5)])
    assert np.abs(road.width - 7).max() < 0.02
    flat = road.position(np.linspace(0, 1, road.heights.shape[1]))
    assert np.abs(road.heights - 0.05 * flat[..., 0] - 0.02 * flat[..., 1])[10:-10].max() < 0.03
