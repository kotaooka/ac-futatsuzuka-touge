import numpy as np
import pytest

from futatsuzuka import cover, garden, kn5, parts, pavement, structures
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.kn5 import Mesh


def plate(name, size, count, high):
    x, z = np.meshgrid(np.linspace(0, size, count), np.linspace(0, size, count))
    i = np.arange(count * count).reshape(count, count)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    y = high(x, z) if callable(high) else np.full(x.shape, high)
    return Mesh(name, np.stack([x, y, z], -1).reshape(-1, 3), np.zeros((count * count, 2)), np.concatenate([np.c_[a, c, b], np.c_[a, d, c]]), "m")


def test_solid_meshes_are_split_until_the_game_can_feel_every_triangle():
    whole = plate("1WALL_SIDE_000", 100.0, 251, 0.0)
    pieces = parts.tiled([whole])
    assert len(whole.triangles) > kn5.SOLID
    assert sum(len(p.triangles) for p in pieces) == len(whole.triangles)
    assert max(len(p.triangles) for p in pieces) <= parts.BODY
    assert len({p.name for p in pieces}) == len(pieces)
    middle = lambda meshes: np.sort(np.concatenate([p.points[p.triangles].mean(1) for p in meshes]).round(4).view("f8,f8,f8"), axis=0)
    assert (middle(pieces) == middle([whole])).all()


def test_a_solid_mesh_past_the_limit_is_refused(tmp_path):
    whole = plate("1WALL_SIDE_000", 100.0, 200, 0.0)
    whole.triangles = np.repeat(whole.triangles, 2, axis=0)
    with pytest.raises(ValueError, match="only feels"):
        kn5.write_kn5(tmp_path / "x.kn5", kn5.Kn5({}, [kn5.Material("m", "ksPerPixel")], [whole], []))


def test_ground_does_not_show_through_a_walk():
    walk = plate("1ROAD_PLAIN_000", 4.0, 9, 1.0)
    ground = plate("1GROUND_000", 10.0, 41, lambda x, z: 0.9 + 0.2 * (x < 2))
    out = {mesh.name: mesh for mesh in cover.cleared([walk, ground])}
    p, t = out["1GROUND_000"].points, out["1GROUND_000"].triangles
    middle = p[t].mean(1)
    under = (middle[:, [0, 2]] < 3.9).all(1)
    assert (middle[under, 1] < 1.0).all()
    assert out["1ROAD_PLAIN_000"] is walk
    beyond = (middle[:, 2] > 5) & (middle[:, 0] < 1.5)
    assert np.allclose(middle[beyond, 1], 1.1)


def test_ground_outside_a_walk_rises_to_its_edge_and_is_never_dug():
    knots = np.array([[x, 0.0, 0.15] for x in np.arange(0, 21.0)] + [[x, 2.0, 0.15] for x in np.arange(20.0, -1, -1)])
    ground = Raster(np.full((80, 120), 10.0), ORIGIN[0] - 5, ORIGIN[1] + 12, 0.25)
    out = pavement.bermed(ground, [knots])
    at = lambda north: float(out.sample(np.array([ORIGIN[0] + 10.0]), np.array([ORIGIN[1] + north]))[0])
    assert 10.05 < at(2.2) < 10.16
    assert at(5.5) == pytest.approx(10.0, abs=0.005)
    assert (out.array >= ground.array - 1e-9).all()


def test_railing_panel_fills_the_span_between_its_posts():
    made = garden.railing(np.array([[0.0, 0, 0], [2.9, 0, 0], [5.8, 0, 0]]))
    p = np.concatenate([part[0] for part in made["pipe_forest"]])
    assert p[:, 1].max() < 0.86
    centre = p[(np.abs(p[:, 0] - 1.45) < 0.03) & (p[:, 1] > 0.3)]
    assert centre[:, 1].min() < 0.72


def test_one_sided_notice_has_nothing_in_front_of_its_picture():
    face = np.array([0.0, 0, 1])
    made = structures.notice(np.zeros(3), 0.75, face, "yard_ahead")
    assert len(made["sign_yard_ahead"]) == 1
    picture = made["sign_yard_ahead"][0][0][:, 2].max()
    assert all(part[0][:, 2].max() < picture for part in made["steel"])


def test_two_sided_notice_hides_its_posts_between_the_panels():
    face = np.array([0.0, 0, 1])
    made = structures.notice(np.zeros(3), 0.75, face, "school_way")
    front, back = (part[0][:, 2] for part in made["sign_school_way"])
    assert all(back.min() < part[0][:, 2].min() and part[0][:, 2].max() < front.max() for part in made["steel"])


class Flat:
    def sample(self, e, n, order=1):
        return np.zeros(np.shape(e))


@pytest.mark.parametrize("row", [("solar", [[0, 0], [12, 0]], 0.0, 1.9, "", 180.0), ("notice", [[0, 0]], 0.0, 0.7, "gas_mark", 0.0), ("workshop", [[0, 0], [9, 0]], 5.0, 4.0, "", 180.0), ("topiary", [[0, 0]], 1.2, 1.3, "round", 0.0)])
def test_a_car_stops_at_everything_it_can_reach(row):
    kind, points, base, high, style, facing = row
    made, hits = structures.gathered([structures.Thing(kind, np.array(points, float), base, high, style, facing)], Flat(), (0, 0))
    seen, felt = (np.concatenate([part[0] for part in parts])[:, [0, 2]] for parts in ([p for group in made.values() for p in group], hits))
    assert (np.abs(seen.min(0) - felt.min(0)) < 0.75).all() and (np.abs(seen.max(0) - felt.max(0)) < 0.75).all()


def corner(name, ring, high=1.0):
    ring = np.array(ring, float)
    k = np.arange(1, len(ring) - 1)
    return Mesh(name, np.c_[ring[:, 0], np.full(len(ring), high), ring[:, 1]], np.zeros((len(ring), 2)), np.c_[np.zeros(len(k), int), k, k + 1], "m")


def area(meshes):
    return sum(np.linalg.norm(np.cross(m.points[m.triangles][:, 1] - m.points[m.triangles][:, 0], m.points[m.triangles][:, 2] - m.points[m.triangles][:, 0]), axis=1).sum() / 2 for m in meshes)


def test_a_narrowing_sliver_between_a_yard_and_a_walk_is_paved():
    walk = corner("1ROAD_PLAIN_000", [[0, 0], [10, 0], [10, 2], [0, 2]])
    yard = corner("1ROAD_SIDE_000", [[0, 2], [10, 2.7], [10, 8], [0, 8]], 1.02)
    ground = plate("1GROUND_000", 12.0, 13, 1.03)
    made = cover.joined([walk, yard, ground])
    assert 3.2 < area(made) < 6.6
    points = np.concatenate([m.points for m in made])
    points = points[(points[:, 0] > 0) & (points[:, 0] < 10)]
    assert (points[:, 1] > 1.03).all() and points[:, 1].max() < 1.05


def test_an_even_strip_of_grass_and_a_steep_bank_stay_as_they_are():
    walk = corner("1ROAD_PLAIN_000", [[0, 0], [10, 0], [10, 2], [0, 2]])
    assert cover.joined([walk, corner("1ROAD_SIDE_000", [[0, 2.6], [10, 2.6], [10, 8], [0, 8]])]) == []
    assert cover.joined([walk, corner("1ROAD_SIDE_000", [[0, 2], [10, 2.7], [10, 8], [0, 8]], 2.5)]) == []


def test_clearing_the_ground_never_opens_a_hole_beside_the_paving():
    yard = corner("1ROAD_SIDE_000", [[1.03, 1.03], [6.97, 1.03], [6.97, 6.97], [1.03, 6.97]])
    ground = plate("1GROUND_000", 10.0, 41, 1.05)
    out = cover.Floor(cover.cleared([yard, ground]), None)
    x, z = np.meshgrid(np.arange(0.51, 9.5, 0.037), np.arange(0.51, 9.5, 0.037))
    assert np.isfinite(out.sample(x + ORIGIN[0], ORIGIN[1] - z)).all()


def square(size, inner):
    paved = np.ones((size, size), bool)
    middle = slice((size - inner) // 2, (size + inner) // 2)
    paved[middle, middle] = False
    return paved


@pytest.mark.parametrize(("wide", "filled"), [(3.0, True), (5.0, False)])
def test_only_a_small_bare_patch_in_the_paving_is_filled(wide, filled):
    cells = round(12 / cover.FINE)
    paved = square(cells, round(wide / cover.FINE))
    middle = cells // 2
    assert bool(cover.hollow(paved, paved)[middle, middle]) == filled


def test_a_patch_beside_a_road_with_no_yard_stays_bare():
    paved = square(round(12 / cover.FINE), round(3 / cover.FINE))
    assert not cover.hollow(paved, np.zeros_like(paved)).any()
