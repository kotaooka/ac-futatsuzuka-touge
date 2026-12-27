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
