import configparser
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from futatsuzuka import cameras
from futatsuzuka.kn5 import Mesh

KEYS = ["NAME", "POSITION", "FORWARD", "UP", "MIN_FOV", "MAX_FOV", "IN_POINT", "OUT_POINT", "SHADOW_SPLIT0", "SHADOW_SPLIT1", "SHADOW_SPLIT2", "NEAR_PLANE", "FAR_PLANE", "MIN_EXPOSURE", "MAX_EXPOSURE", "DOF_FACTOR", "DOF_RANGE", "DOF_FOCUS", "DOF_MANUAL", "SPLINE", "SPLINE_ROTATION", "FOV_GAMMA", "SPLINE_ANIMATION_LENGTH", "IS_FIXED"]


def flat(name, size):
    return Mesh(name, np.array([[-size, 0, -20.0], [size, 0, -20], [size, 0, 420], [-size, 0, 420]]), np.zeros((4, 2)), np.array([[0, 2, 1], [0, 3, 2]]), "x")


@pytest.fixture(scope="module")
def world():
    wall = Mesh("WALL", np.array([[-6.0, 0, 150], [-6, 0, 230], [-6, 6, 230], [-6, 6, 150]]), np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]), "x")
    return [flat("1ROAD_0", 4.0), flat("1GROUND_0", 30.0), wall]


@pytest.fixture(scope="module")
def lane():
    z = np.arange(0.0, 400.0, 2.0)
    points = np.zeros(len(z), [("position", "<f4", 3), ("length", "<f4")])
    points["position"] = np.c_[np.zeros(len(z)), np.full(len(z), 0.02), z]
    points["length"] = z
    extra = {"radius": np.full(len(z), 9000.0), "side_left": np.full(len(z), 4.0), "side_right": np.full(len(z), 4.0), "direction": np.ones(len(z))}
    return SimpleNamespace(points=points, extra=extra)


@pytest.fixture(scope="module")
def scene(world, lane):
    return cameras.Scene(world, lane.points["position"])


def tiled(rows):
    edges = [(row["IN_POINT"], row["OUT_POINT"]) for row in rows]
    assert float(edges[0][0]) == 0.0 and float(edges[-1][1]) == 1.0
    assert all(before[1] == after[0] for before, after in pairwise(edges))
    assert all(float(a) < float(b) for a, b in edges)


def test_scatter_leaves_no_gap_wider_than_asked():
    points = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    made = np.concatenate(list(cameras.scatter(points, np.array([[0, 1, 2]]), 0.25)))
    rng = np.random.default_rng(2)
    w = rng.dirichlet((1, 1, 1), 400)
    inside = w @ points
    gap = np.linalg.norm(inside[:, None] - made[None], axis=2).min(1)
    assert gap.max() < 0.25


def test_a_wall_blocks_the_view_and_open_ground_does_not():
    wall = Mesh("WALL", np.array([[0.0, 0, -5], [0, 0, 5], [0, 4, 5], [0, 4, -5]]), np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]), "x")
    floor = Mesh("1GROUND", np.array([[-9.0, 0, -9], [9, 0, -9], [9, 0, 9], [-9, 0, 9]]), np.zeros((4, 2)), np.array([[0, 2, 1], [0, 3, 2]]), "x")
    scene = cameras.Scene([wall, floor])
    eye = np.array([[-6.0, 1.7, 0.0]])
    targets = np.array([[6.0, 0.9, 0.0], [-2.0, 0.9, 3.0], [6.0, 0.9, 14.0], [6.0, 5.5, 0.0]])
    assert scene.sees(eye, targets).tolist() == [[False, True, True, False]]
    assert scene.sees(np.array([[-6.0, 9.0, 0.0]]), targets[:1]).tolist() == [[True]]
    assert np.allclose(scene.ground(np.array([[3.0, 7.0, 3.0]])), 0.0)
    assert np.isnan(scene.ground(np.array([[30.0, 0.0, 3.0]]))).all()
    assert scene.free(np.array([[-6.0, 1.7, 0.0], [0.1, 1.7, 0.0]])).tolist() == [True, False]


def test_grass_wires_and_unseen_walls_do_not_hide_the_car():
    points = np.array([[0.0, 0, -5], [0, 0, 5], [0, 4, 5], [0, 4, -5]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    made = [
        Mesh("OBJ_tuft_1", points, np.zeros((4, 2)), triangles, "tuft"),
        Mesh("OBJ_wire_1", points, np.zeros((4, 2)), triangles, "wire"),
        Mesh("1WALL_UNSEEN", points, np.zeros((4, 2)), triangles, "x", renderable=False),
    ]
    assert not len(cameras.Scene(made).solid)


@pytest.mark.parametrize(("name", "material"), [("TREE_leafy_1", "leafy"), ("TREE_conifer_1", "conifer"), ("BUSH_1", "shrub"), ("FAR_leafy_1_2", "far_leafy")])
def test_leaves_hide_the_car_and_leave_no_room_for_a_camera(name, material):
    points = np.array([[0.0, 0, -5], [0, 0, 5], [0, 4, 5], [0, 4, -5]])
    leaves = cameras.Scene([Mesh(name, points, np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]), material)], [[0.0, 0.0, 0.0]])
    assert not leaves.sees(np.array([[-6.0, 1.7, 0.0]]), np.array([[6.0, 0.9, 0.0]]))[0, 0]
    assert not leaves.free(np.array([[0.1, 1.7, 0.0]]))[0]


@pytest.mark.parametrize("look", [cameras.TV, cameras.CLOSE])
@pytest.mark.parametrize("side", [-4.7, 4.7])
def test_a_row_of_trees_beside_the_road_does_not_cover_the_car(world, lane, look, side):
    def crowns(name):
        return [Mesh(f"{name}_0", np.array([[side, 0, 60.0], [side, 0, 330], [side, 7, 330], [side, 7, 60]]), np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]), "leafy")]

    woods = cameras.Scene([*world, *crowns("TREE_leafy")], lane.points["position"])
    truth = cameras.Scene([*world, *crowns("SOLID")], lane.points["position"])
    target = lane.points["position"] + [0, cameras.SUBJECT, 0]
    for c in cameras.place(lane, woods, look=look):
        assert truth.sees(c["position"][None], target[c["start"] : c["end"] + 1])[0].mean() >= cameras.SEEN - 0.05


def test_text_has_every_key_and_the_count_in_the_header(lane, scene):
    made = cameras.place(lane, scene)
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read_string(cameras.text(made, "TV 1"))
    assert dict(parser["HEADER"]) == {"VERSION": "3", "CAMERA_COUNT": str(len(made)), "SET_NAME": "TV 1"}
    for i in range(len(made)):
        row = parser[f"CAMERA_{i}"]
        assert list(row) == KEYS
        assert 5 <= float(row["MIN_FOV"]) < float(row["MAX_FOV"]) <= 60
    tiled([parser[f"CAMERA_{i}"] for i in range(len(made))])


@pytest.mark.parametrize("look", [cameras.TV, cameras.CLOSE])
def test_every_camera_stands_off_the_road_and_out_of_the_wall(lane, scene, look):
    made = cameras.place(lane, scene, look=look)
    assert len(made) >= 3
    for c in made:
        x, y, z = c["position"]
        assert abs(x) > 4.0 and y > 1.0
        assert not (x < -5.5 and 150 <= z <= 230 and abs(x + 6) < 0.6)
        assert c["seen"] >= cameras.SEEN


def test_a_camera_hangs_over_the_road_where_both_sides_are_hidden(lane):
    walls = [Mesh("WALL", np.array([[x, 0, 0.0], [x, 0, 420], [x, 9, 420], [x, 9, 0]]), np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]), "x") for x in (-4.2, 4.2)]
    scene = cameras.Scene([flat("1ROAD_0", 4.1), flat("1GROUND_0", 30.0), *walls])
    placed = cameras.place(lane, scene)
    assert min(c["seen"] for c in placed) >= cameras.SEEN
    assert min(c["position"][1] for c in placed) > 4.0


def test_a_bush_in_front_of_the_lens_counts_as_crowding():
    bush = Mesh("HEDGE", np.array([[3.0, 0, -2], [3, 0, 0.2], [3, 4, 0.2], [3, 4, -2]]), np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]), "x")
    eye, aim = np.array([[0.0, 1.7, 0.0], [0.0, 1.7, 8.0]]), np.array([[40.0, 1.0, 0.0], [40.0, 1.0, 8.0]])
    beside, clear = cameras.crowded(cameras.Scene([bush]), eye, aim)
    assert beside > 0.3 and clear == 0
