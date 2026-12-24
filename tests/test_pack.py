import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import distance, pack, track
from futatsuzuka.road import Road

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def built(tmp_path):
    folder = tmp_path / "build" / track.TRACK_ID
    for path in pack.needed():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(b"x")
    for name in track.LAYOUTS:
        (folder / "ui" / name / "ui_track.json").write_text(json.dumps({"version": track.version()}), encoding="utf-8")
    return folder


def test_the_zip_unpacks_over_the_game_folder_and_is_named_with_the_version(built, tmp_path):
    made = pack.pack(built, tmp_path / "dist")
    assert made.name == f"{track.TRACK_ID}-{track.version()}.zip"
    with zipfile.ZipFile(made) as archive:
        names = set(archive.namelist())
        assert archive.read(f"content/tracks/{track.TRACK_ID}/uphill/map.png") == b"x"
    assert {"README.md", "README.ja.md", "LICENSE"} < names
    assert all(name.startswith(f"content/tracks/{track.TRACK_ID}/") for name in names - {"README.md", "README.ja.md", "LICENSE"})
    assert not list((tmp_path / "dist").glob("*.part"))


def test_nothing_is_packed_when_a_file_is_missing(built, tmp_path):
    (built / "uphill" / "ai" / "fast_lane.ai").unlink()
    with pytest.raises(FileNotFoundError, match="uphill/ai/fast_lane.ai"):
        pack.pack(built, tmp_path / "dist")
    assert not list((tmp_path / "dist").glob("*"))


def test_a_track_built_with_another_version_is_not_packed(built, tmp_path):
    (built / "ui" / "downhill" / "ui_track.json").write_text('{"version": "0.0.9"}', encoding="utf-8")
    with pytest.raises(ValueError, match="0.0.9"):
        pack.pack(built, tmp_path / "dist")


def test_a_file_that_does_not_belong_to_the_track_is_not_packed(built, tmp_path):
    (built / "loop").mkdir()
    (built / "loop" / "map.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="loop/map.png"):
        pack.pack(built, tmp_path / "dist")


def test_the_distance_app_has_its_own_zip_with_the_line_of_the_road(tmp_path):
    s = np.arange(0, 100, 0.5)
    centre = np.c_[np.zeros(len(s)), -s]
    road = Road(centre, centre + [4, 0], centre - [4, 0], np.zeros((len(s), 3)), np.zeros(len(s), bool))
    made = pack.pack_app(road, tmp_path / "dist")
    assert made.name == f"{distance.NAME}-{track.version()}.zip"
    folder = f"apps/python/{distance.NAME}/"
    with zipfile.ZipFile(made) as archive:
        assert set(archive.namelist()) == {folder + f"{distance.NAME}.py", folder + "centre.txt", "LICENSE"}
        assert archive.read(folder + f"{distance.NAME}.py") == (ROOT / "tools" / distance.NAME / f"{distance.NAME}.py").read_bytes()
        assert archive.read(folder + "centre.txt").decode("ascii") == distance.centre_text(road)
    assert not list((tmp_path / "dist").glob("*.part"))


@pytest.mark.parametrize("name", ["README.md", "README.ja.md"])
def test_no_link_in_the_packed_readme_points_to_a_file_outside_the_zip(name):
    text = pack.readme(ROOT / name)
    links = re.findall(r"\]\(([^)]+)\)|src=\"([^\"]+)\"", text)
    inside = {a or b for a, b in links if not (a or b).startswith("https://")}
    assert links and inside <= {"README.md", "README.ja.md", "LICENSE"}
