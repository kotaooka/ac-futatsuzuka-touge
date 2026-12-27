from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import premises, structures
from futatsuzuka.mesh import inside_polygon

ROWS = [thing for thing in structures.load(Path(__file__).resolve().parents[1] / "data" / "circuit" / "structures.csv") if thing.kind == "premises"]


def ring_of(corners, base):
    return np.array([[x, base, -y] for x, y in corners], float)


SQUARE = ring_of(((12, 0), (0, 0), (0, 9), (12, 9)), 5.0)


def test_the_shops_seen_from_the_street_are_all_there():
    assert {thing.style for thing in ROWS} == set(premises.STYLES)


@pytest.mark.parametrize("thing", ROWS, ids=lambda thing: thing.style)
def test_every_piece_is_whole_and_faces_outwards(thing):
    made, hits = premises.built(thing)
    assert hits
    for name, parts in made.items():
        for p, uv, n, t in parts:
            assert len(t) and np.isfinite(p).all() and len(p) == len(uv) == len(n), name
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((face * n[t].mean(1)).sum(1) > 0).all(), name


def test_a_wall_is_open_exactly_where_the_glass_is():
    front = premises.sides(SQUARE)[0]
    parts = premises.pierced(front, 4.0, [(2.0, 5.0, 0.3, 2.6)], (3.0, 3.0))
    area = sum(np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1).sum() / 2 for p, _, _, t in parts)
    assert area == pytest.approx(12 * (4.0 + premises.SUNK) - 3.0 * 2.3, abs=1e-6)


def test_the_outside_of_every_side_points_away_from_the_middle():
    for front in premises.sides(SQUARE):
        middle = front.at(front.long / 2, 0, 0)
        assert (middle - SQUARE.mean(0)) @ front.out > 0


def test_every_material_has_a_picture_of_a_size_the_game_can_read():
    from futatsuzuka.metalpaint import picture

    made = premises.pictures(picture, np.ones((1024, 1024, 1)))
    names = {name for thing in ROWS for name in premises.built(thing)[0] if name.startswith("store_")}
    assert names <= set(made)
    assert all(np.log2(side) % 1 == 0 for image in made.values() for side in image.size)


def test_the_lamps_hang_outside_the_glass_and_shine_down():
    for thing in ROWS:
        ring = np.c_[thing.points[:, 0], np.zeros(len(thing.points)), -thing.points[:, 1]]
        for at, way, *_ in premises.lamps(thing):
            assert way[1] < 0 and 2.5 < at[1] - thing.base < 5
            assert min((at - front.foot) @ front.out for front in premises.sides(ring)) < 1.0
            assert not inside_polygon(at[None, [0, 2]], ring[:, [0, 2]])[0]
