import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from futatsuzuka import branch, drawn
from futatsuzuka.kn5 import Material, Mesh, read_kn5


def floor(high=1.0):
    p = np.array([[0.0, high, 0.0], [9.0, high, 0.0], [0.0, high, 9.0], [9.0, high, 9.0]])
    return drawn.Floor([Mesh("1GROUND", p, p[:, [0, 2]], np.array([[0, 2, 1], [1, 2, 3]]), "soil")], None, (0.0, 0.0))


class Area:
    def __init__(self, wide):
        self.name, self.wide = "akigawa", wide

    def built(self, home, everywhere):
        self.asked = True
        p = np.array([[0.0, 0, 0], [self.wide, 0, 0], [0, 0, 1.0]])
        return {"a.dds": b"picture"}, [Material("soil", "ksPerPixel", {}, {"txDiffuse": "a.dds"})], [Mesh("OBJ_x", p, p[:, [0, 2]], np.array([[0, 2, 1]]), "soil")]


@pytest.fixture
def cache(tmp_path):
    (tmp_path / "ortho").mkdir()
    (tmp_path / "ortho" / "one.zip").write_bytes(b"1")
    return tmp_path


def test_a_floor_sent_to_another_process_gives_the_same_heights():
    here = floor(3.5)
    there = pickle.loads(pickle.dumps(here))
    assert np.array_equal(here.sample([1.0, 5.0, 20.0], [-1.0, -5.0, -1.0]), there.sample([1.0, 5.0, 20.0], [-1.0, -5.0, -1.0]), equal_nan=True)


def test_an_unchanged_area_is_not_built_again(cache):
    first, second = Area(2.0), Area(2.0)
    kept = branch.grown(first, floor(), None, cache)
    assert branch.grown(second, floor(), None, cache) == kept
    assert hasattr(first, "asked") and not hasattr(second, "asked")
    assert read_kn5(kept.with_suffix(".kn5")).meshes[0].name == branch.read(kept)[0].name == "OBJ_x"


@pytest.mark.parametrize("change", ["data", "ground beside it", "survey file"])
def test_an_area_is_built_again_when_anything_it_uses_changes(cache, change):
    old = branch.grown(Area(2.0), floor(), None, cache)
    if change == "survey file":
        (cache / "ortho" / "one.zip").write_bytes(b"22")
    area = Area(2.5 if change == "data" else 2.0)
    new = branch.grown(area, floor(1.01 if change == "ground beside it" else 1.0), None, cache)
    assert new != old and hasattr(area, "asked")
    assert not old.exists() and not old.with_suffix(".kn5").exists()


def test_the_stamp_changes_with_the_program_and_the_tables(tmp_path):
    for name in ("src/futatsuzuka/branch.py", "src/futatsuzuka/near.py", "src/futatsuzuka/far.py", "data/akigawa/marks.csv", "cache/x"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("from . import near\n" if name.endswith("branch.py") else "a = 1\n", encoding="ascii")
    seen = {branch.stamp(SimpleNamespace(a=1), root=tmp_path, cache=tmp_path / "cache")}
    (tmp_path / "src/futatsuzuka/far.py").write_text("a = 2\n", encoding="ascii")
    assert branch.stamp(SimpleNamespace(a=1), root=tmp_path, cache=tmp_path / "cache") in seen
    for name in ("src/futatsuzuka/near.py", "data/akigawa/marks.csv"):
        (tmp_path / name).write_text("a = 3\n", encoding="ascii")
        seen.add(branch.stamp(SimpleNamespace(a=1), root=tmp_path, cache=tmp_path / "cache"))
    assert len(seen) == 3


def test_a_tree_on_the_felled_list_is_kept_out_of_the_woods():
    from types import SimpleNamespace

    from futatsuzuka import forest

    rings = branch.Extension.felled.fget(SimpleNamespace(name="circuit"))
    assert len(rings) > 5
    middle = rings[0].mean(0)
    left = forest.off(np.array([[*middle, 6.0], [*(middle + [0.9, -0.6]), 6.0], [*(middle + [9.0, 0.0]), 6.0]]), rings)
    assert left[:, 0].tolist() == [middle[0] + 9.0]


def test_a_strip_lies_under_the_joint_of_two_roads():
    class Step:
        def sample(self, east, north, order=1):
            return np.where(np.asarray(north) > 0, 5.0, 5.02)

    made = branch.seams(Step(), [((-3, 0), (3, 0))], origin=(0, 0))[0]
    assert made.points[:, 1].max() < 5.0
    turn = np.cross(made.points[made.triangles[:, 1]] - made.points[made.triangles[:, 0]], made.points[made.triangles[:, 2]] - made.points[made.triangles[:, 0]])
    assert (turn[:, 1] > 0).all()
    assert made.points[:, 2].min() < -0.3 and made.points[:, 2].max() > 0.3


def test_the_ground_of_a_branch_is_worked_out_once_and_again_after_a_change(tmp_path, monkeypatch):
    made = []

    def survey(name, crossing, ends):
        made.append(name)
        return SimpleNamespace(name=name, crossing=crossing)

    monkeypatch.setattr(branch, "Extension", survey)
    for one in branch.BRANCHES:
        (tmp_path / f"{one}.pkl").write_bytes(b"1")
    ring = np.zeros((3, 2))
    first = branch.surveyed("akigawa", [ring], cache=tmp_path)
    again = branch.surveyed("akigawa", [ring], cache=tmp_path)
    assert made == ["akigawa"] and np.array_equal(first.crossing[0], again.crossing[0])
    branch.surveyed("akigawa", [ring + 1], cache=tmp_path)
    (tmp_path / "circuit.pkl").write_bytes(b"2")
    branch.surveyed("akigawa", [ring], cache=tmp_path)
    assert len(made) == 3
