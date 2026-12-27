from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from futatsuzuka import structures, wayside_e

NORTH = structures.heading(0)
WALL = [[0, 0, 0], [8, 0.1, 0]]
SAMPLES = {
    "flasher": ({"high": 1.95}, [[0, 0, 0]]),
    "chevron": ({"high": 1.0, "style": "right"}, [[0, 0, 0]]),
    "bamboo": ({"high": 11.0}, [[k * 1.4, 0.0, k % 3] for k in range(60)]),
    "lagging": ({"high": 0.62}, [[0, 0, 0], [1.6, 0.05, 0], [3.2, 0.1, 0.1]]),
    "jizo": ({"base": 2.9, "high": 2.6}, [[0, 0, 0]]),
    "torii": ({"base": 1.75, "high": 2.6}, [[0, 0, 0]]),
    "vboard": ({"base": 62.0, "high": 0.85}, [[0, 0, 0]]),
    "lantern": ({"high": 1.5}, [[0, 0, 0]]),
    "endmark": ({"high": 1.15}, [[0, 0, 0]]),
    "noticecase": ({"base": 1.7, "high": 2.0}, [[0, 0, 0]]),
    "infoboard": ({"base": 2.0, "high": 2.3}, [[0, 0, 0]]),
    "oldshop": ({"high": 2.7}, WALL),
    "openbay": ({"base": 9.0, "high": 3.1}, WALL),
    "mirrors": ({"high": 2.75}, [[0, 0, 0]]),
    "pylon": ({"base": 2.2, "high": 5.9}, [[0, 0, 0]]),
    "diamond": ({"high": 3.3}, [[0, 0, 0]]),
}


def made(kind):
    more, foot = SAMPLES[kind]
    return wayside_e.built(structures.Thing(kind, np.zeros((1, 2)), **more), np.array(foot, float), NORTH)


def spots(parts):
    return np.concatenate([part[0] for part in parts])


@pytest.mark.parametrize("kind", wayside_e.KINDS)
def test_every_part_is_sound_and_stands_on_the_ground(kind):
    got, hits = made(kind)
    for name, parts in got.items():
        for p, uv, n, t in parts:
            assert len(p) == len(uv) == len(n) and t.max() < len(p)
            assert np.isfinite(p).all() and np.isfinite(uv).all()
            assert np.linalg.norm(n, axis=1) == pytest.approx(1.0, abs=1e-3)
            if name.startswith("spray"):
                continue
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((face * n[t].mean(1)).sum(1) >= -1e-6).all()
    assert spots([part for parts in got.values() for part in parts])[:, 1].min() < 0.05
    assert hits


def drawn():
    def fitted(image, font, text, x, y, high, ink, width=None, rims=(), slant=0.0):
        ImageDraw.Draw(image).rectangle([x - 4, y - 4, x + 4, y + 4], fill=ink)

    return wayside_e.boards(fitted, None, None)


def test_every_new_sign_has_a_picture_and_every_picture_is_used():
    boards = drawn()
    used = {name.removeprefix("sign_") for kind in SAMPLES for name in made(kind)[0] if name.startswith("sign_")}
    used |= {name.removeprefix("sign_") for name in wayside_e.chevron(np.zeros(3), NORTH, 1.0, "left")[0] if name.startswith("sign_")}
    assert used | set(wayside_e.NOTICES) == set(boards)


@pytest.mark.parametrize(("name", "size"), [(name, size[:2]) for name, size in wayside_e.NOTICES.items()] + [("chevron_right", wayside_e.CHEVRON), ("ad_quarry", (2.0, 2.05))])
def test_a_picture_keeps_the_shape_of_its_board(name, size):
    image = drawn()[name]
    assert image.width / image.height == pytest.approx(size[0] / size[1], rel=0.04)


def test_new_materials_have_a_picture_that_repeats():
    got = wayside_e.pictures(lambda a: Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), None, 128)
    used = {name for kind in SAMPLES for name in made(kind)[0]}
    assert set(got) <= used
    leaf = np.asarray(got.pop("spray_bamboo"))[..., 3] > 128
    assert all(0.15 < part.mean() < 0.7 for half in np.split(leaf, 2) for part in np.split(half, 2, 1))
    assert all(image.size == (128, 128) for image in got.values())


def test_the_two_lamps_take_turns_and_glow_softly():
    text = wayside_e.config()
    assert {"flasher_upper", "flasher_lower"} <= set(made("flasher")[0])
    assert text.count("MATERIALS=flasher_upper") == text.count("MATERIALS=flasher_lower") == 2
    glow = [float(line.rsplit(",", 1)[1]) for line in text.splitlines() if line.startswith("VALUE_0=255")]
    assert glow and max(glow) <= 0.01


def test_the_arrow_points_the_way_the_board_says():
    boards = drawn()
    for side, turn in (("left", -1), ("right", 1)):
        dark = np.asarray(boards[f"chevron_{side}"].convert("L")) < 60
        middle, edge = np.nonzero(dark[264])[0].mean(), np.nonzero(dark[60])[0].mean()
        assert (middle - edge) * turn > 60


def test_the_row_of_statues_stays_under_its_roof():
    got, _ = made("jizo")
    roof, stone = spots(got["roof_kawara"]), spots([*got["cloth_red"], *got["stone_old"]])
    assert stone[:, 1].max() < roof[:, 1].min()
    assert roof[:, 0].min() < stone[:, 0].min() and roof[:, 0].max() > stone[:, 0].max()


def test_the_warning_lamps_do_not_share_a_number_with_other_settings():
    text = (Path(__file__).parents[1] / "src" / "futatsuzuka" / "fx.py").read_text(encoding="utf-8")
    assert not any(f"_{spot}]" in text for spot in range(380, 384))
