import numpy as np
import pytest
from PIL import Image

from futatsuzuka import crossroads
from futatsuzuka.structures import Thing, heading

LEVEL = 172.0
ROWS = {
    "boxsign": Thing("boxsign", np.array([[0.0, 0.0]]), 0.8, 2.45, "", 178),
    "clipped": Thing("clipped", np.array([[-3.0, 0.0], [0.0, 0.2], [3.0, 0.0]]), 1.2, 0.6, "azalea+bed", 0),
    "carport": Thing("carport", np.array([[-2.8, 0.0], [2.8, 0.0]]), 6.6, 2.5, "", 180),
    "atm": Thing("atm", np.array([[-2.2, 0.0], [2.2, 0.0]]), 2.3, 2.75, "", 0),
    "shutters": Thing("shutters", np.array([[-3.0, 0.0], [3.0, 0.0]]), 5.6, 2.75, "", 0),
    "shopfront": Thing("shopfront", np.array([[-8.0, 0.0], [8.0, 0.0]]), 0.0, 2.9, "", 180),
    "civic": Thing("civic", np.array([[-11.0, 0.0], [11.0, 0.0], [11.0, -20.0], [-11.0, -20.0]]), LEVEL, LEVEL + 9.3, "", 0),
}


def shapes(kind):
    thing = ROWS[kind]
    foot = np.c_[thing.points[:, 0], np.full(len(thing.points), LEVEL), -thing.points[:, 1]]
    return crossroads.built(thing, foot, heading(thing.facing))


def test_every_kind_has_a_row_here():
    assert set(ROWS) == set(crossroads.KINDS)


@pytest.mark.parametrize("kind", crossroads.KINDS)
def test_every_part_has_an_area_and_faces_the_way_it_says(kind):
    made, hits = shapes(kind)
    assert hits
    for name, parts in made.items():
        for p, uv, n, t in parts:
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert np.linalg.norm(face, axis=1).min() > 0, name
            assert np.isfinite(uv).all() and np.isfinite(n).all(), name
            if not name.startswith("spray"):
                assert ((face * n[t].mean(1)).sum(1) > 0).mean() > 0.97, name


@pytest.mark.parametrize("kind", crossroads.KINDS)
def test_everything_starts_below_the_ground_and_ends_at_its_height(kind):
    made, _ = shapes(kind)
    y = np.concatenate([part[0][:, 1] for name, parts in made.items() if not name.startswith("spray") for part in parts])
    assert y.min() < LEVEL
    top = {"boxsign": 3.25, "clipped": 0.75, "shopfront": 5.7, "civic": 11.8, "shutters": 3.2}.get(kind, ROWS[kind].high)
    assert y.max() == pytest.approx(LEVEL + top, abs=0.25)


def test_the_box_sign_shows_a_different_arrow_on_each_side():
    made, _ = shapes("boxsign")
    for name, way in (("up", 178), ("right", 88), ("left", 268)):
        p, _, n, _ = made[f"sign_gate_{name}"][0]
        assert n[0] @ heading(way) > 0.999
        assert (p.mean(0) - [0, p[:, 1].mean(), 0]) @ heading(way) == pytest.approx(0.581, abs=0.01)


def test_the_shutters_and_the_hut_open_to_the_road():
    for kind, name in (("shutters", "wall_metal"), ("atm", "sign_atm_name")):
        made, _ = shapes(kind)
        p, _, n, _ = made[name][0]
        assert n.mean(0) @ heading(0) > 0.5
        assert abs(p[:, 2]).max() < 0.3


def test_the_faces_differ_and_name_no_bank():
    words = []

    def fitted(image, font, text, x, y, high, ink, width=None):
        words.append(text)

    out = crossroads.boards(Image.new("RGB", (512, 1024)), fitted, None)
    assert {"gate_up", "gate_right", "gate_left", "atm_name", "atm_tall", "shop_open"} == set(out)
    assert len({out[f"gate_{name}"].tobytes() for name in ("up", "right", "left")}) == 3
    assert set("".join(words)) <= set("入口ATMコーナーご利用ください営業中")


def test_the_walls_have_pictures():
    out = crossroads.pictures(lambda a: a, np.ones((1024, 1024, 1)))
    assert {"wall_civic", "wall_char", "umber_band", "gate_blue"} == set(out)
    assert out["wall_char"].mean() < 70 < out["wall_civic"].mean()
