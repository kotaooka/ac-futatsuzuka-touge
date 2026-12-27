
import numpy as np
import pytest
from PIL import Image, ImageDraw

from futatsuzuka import structures, wayside_g

NORTH = structures.heading(0)
LINE = [[k * 1.0, 0.01 * k, 0.0] for k in range(9)]
SAMPLES = {
    "gabled": ({"high": 5.0}, [[0, 0, 0]]),
    "beamsign": ({"high": 1.5}, [[0, 0, 0]]),
    "whiterail": ({"high": 0.95}, LINE),
    "tealfence": ({"high": 1.2}, LINE),
    "cabinet": ({"base": 0.65, "high": 1.45}, [[0, 0, 0]]),
    "discpole": ({"high": 4.1, "style": "limit/arrow/nopark/arrow/gap/curve"}, [[0, 0, 0]]),
    "slimmark": ({"high": 0.95}, [[0, 0, 0]]),
}


def made(kind):
    more, foot = SAMPLES[kind]
    return wayside_g.built(structures.Thing(kind, np.zeros((1, 2)), **more), np.array(foot, float), NORTH)


@pytest.mark.parametrize("kind", wayside_g.KINDS)
def test_every_part_is_sound_and_stands_on_the_ground(kind):
    got, hits = made(kind)
    for parts in got.values():
        for p, uv, n, t in parts:
            assert len(p) == len(uv) == len(n) and t.max() < len(p)
            assert np.isfinite(p).all() and np.isfinite(uv).all()
            assert np.linalg.norm(n, axis=1) == pytest.approx(1.0, abs=1e-3)
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((face * n[t].mean(1)).sum(1) >= -1e-6).all()
    assert min(part[0][:, 1].min() for parts in got.values() for part in parts) < 0.0
    assert hits


def drawn():
    def fitted(image, font, text, x, y, high, ink, width=None, rims=(), slant=0.0):
        assert 0 <= x < image.width and 0 <= y < image.height
        ImageDraw.Draw(image).rectangle([x - 4, y - 4, x + 4, y + 4], fill=ink)

    return wayside_g.boards(fitted, None, None, None, "名")


def test_every_new_sign_has_a_picture_and_every_picture_is_used():
    used = {name.removeprefix("sign_") for kind in SAMPLES for name in made(kind)[0] if name.startswith("sign_wayg")}
    assert used | set(wayside_g.NOTICES) == set(drawn())


@pytest.mark.parametrize(("name", "size"), [("wayg_spring", wayside_g.PANEL), ("wayg_rest", (wayside_g.PANEL[0], wayside_g.STRIP)), ("wayg_hall_left", (1.6, 0.67)), ("wayg_hall_right", (1.6, 0.67)), ("wayg_arrow", wayside_g.SIZES["arrow"]), ("wayg_litter", wayside_g.NOTICES["wayg_litter"][:2])])
def test_a_picture_keeps_the_shape_of_its_board(name, size):
    image = drawn()[name]
    assert image.width / image.height == pytest.approx(size[0] / size[1], rel=0.04)


def test_new_materials_are_all_used():
    got = wayside_g.pictures(lambda a: Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), None, 128)
    used = {name for kind in SAMPLES for name in made(kind)[0] if name.startswith("wayg_")}
    assert set(got) == used


def test_the_two_faces_of_the_blue_sign_look_different_ways():
    got = made("beamsign")[0]
    left, right = (got[f"sign_wayg_hall_{name}"][0][2][0] for name in ("left", "right"))
    assert left @ NORTH == pytest.approx(1.0)
    assert right @ NORTH < 0


def test_the_signs_on_a_pole_go_down_in_the_order_of_the_style():
    got = made("discpole")[0]
    middle = [got[f"sign_{name}"][0][0][:, 1].mean() for name in ("limit", "nopark", "curve")]
    assert middle[0] == pytest.approx(4.1, abs=0.02)
    assert middle == sorted(middle, reverse=True)


def test_the_new_rail_carries_a_reflector_on_every_post():
    got = made("whiterail")[0]
    assert len(got["wayg_glass"]) == 2 * len(got["post_white"])
    assert max(part[0][:, 1].max() for part in got["wayg_glass"]) > 0.9
