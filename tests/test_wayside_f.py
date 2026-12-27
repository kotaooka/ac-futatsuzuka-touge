import numpy as np
import pytest
from PIL import Image, ImageDraw

from futatsuzuka import structures, wayside_f

NORTH = structures.heading(0)
WALL = [[-3.5, 0, 0], [3.5, 0.05, 0]]
SAMPLES = {
    "blade": ({"high": 2.6}, [[0, 0, 0]]),
    "hopper": ({"base": 1.9, "high": 3.6}, [[0, 0, 0]]),
    "speakers": ({"high": 10.0}, [[0, 0, 0]]),
    "crossarm": ({"high": 5.2}, [[0, 0, 0]]),
    "binbox": ({}, [[0, 0, 0], [1.6, 0.02, 0]]),
    "brigade": ({"high": 2.7}, WALL),
    "housestone": ({"base": 0.8, "high": 1.15}, [[0, 0, 0]]),
    "wrap": ({"high": 0.6}, [[0, 0, 0]]),
    "barepost": ({"high": 2.6}, [[0, 0, 0]]),
    "carport": ({"base": 4.8, "high": 2.2}, [[-1.8, 0, 0], [1.8, 0.05, 0]]),
    "steps": ({"base": 1.8, "high": 0.9}, [[0, 0, 0]]),
}
HUNG = ("blade", "wrap")


def made(kind):
    more, foot = SAMPLES[kind]
    return wayside_f.built(structures.Thing(kind, np.zeros((1, 2)), **more), np.array(foot, float), NORTH)


def spots(parts):
    return np.concatenate([part[0] for part in parts])


def drawn():
    def fitted(image, font, text, x, y, high, ink, width=None, rims=(), slant=0.0):
        ImageDraw.Draw(image).rectangle([x - 4, y - 4, x + 4, y + 4], fill=ink)

    return wayside_f.boards(fitted, None, None, None)


@pytest.mark.parametrize("kind", wayside_f.KINDS)
def test_every_part_is_sound_and_stands_or_hangs_where_it_should(kind):
    got, hits = made(kind)
    for parts in got.values():
        for p, uv, n, t in parts:
            assert len(p) == len(uv) == len(n) and t.max() < len(p)
            assert np.isfinite(p).all() and np.isfinite(uv).all()
            assert np.linalg.norm(n, axis=1) == pytest.approx(1.0, abs=1e-3)
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((face * n[t].mean(1)).sum(1) >= -1e-6).all()
    low = spots([part for parts in got.values() for part in parts])[:, 1].min()
    assert low > 0.5 if kind in HUNG else low < 0.05
    assert bool(hits) != (kind in HUNG)


def test_every_new_sign_has_a_picture_and_every_picture_is_used():
    used = {name.removeprefix("sign_") for kind in SAMPLES for name in made(kind)[0] if name.startswith("sign_")}
    assert used - {"crosswalk"} | set(wayside_f.NOTICES) == set(drawn())


@pytest.mark.parametrize(("name", "size"), [*((name, size[:2]) for name, size in wayside_f.NOTICES.items()), ("bar_side", wayside_f.BLADE), ("home_name", wayside_f.STONE), ("brigade_shutter", (3.4, 2.6))])
def test_a_picture_keeps_the_shape_of_its_board(name, size):
    image = drawn()[name]
    assert isinstance(image, Image.Image)
    assert image.width / image.height == pytest.approx(size[0] / size[1], rel=0.04)


def test_the_crossing_sign_hangs_over_the_road_above_a_lorry():
    sign = spots(made("crossarm")[0]["sign_crosswalk"])
    assert sign[:, 1].min() > 4.5
    assert abs(sign[:, 0]).min() > 2.0


def test_the_projecting_sign_can_be_read_from_both_ways_along_the_road():
    turns = [part[2][0] for part in made("blade")[0]["sign_bar_side"]]
    assert np.dot(*turns) == pytest.approx(-1)
    assert all(abs(turn @ NORTH) < 1e-6 for turn in turns)


def test_the_boxes_for_rubbish_do_not_overlap():
    boxes = made("binbox")[1]
    assert boxes[0][0][:, 0].max() < boxes[1][0][:, 0].min()
