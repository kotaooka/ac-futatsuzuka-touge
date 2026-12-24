import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import make


@pytest.fixture
def built(monkeypatch):
    asked = []
    monkeypatch.setattr(sys, "argv", ["make.py", "track", "--install"])
    monkeypatch.setattr(make, "make_track", lambda out: asked.append(out))
    return asked


def tree(folder):
    return sorted((p.relative_to(folder).as_posix(), p.is_file() and p.read_bytes()) for p in folder.rglob("*"))


def test_installing_while_the_game_runs_stops_before_the_build_and_changes_nothing(built, tmp_path, monkeypatch):
    old = tmp_path / "content" / "tracks" / make.track.TRACK_ID
    old.mkdir(parents=True)
    (old / "a.kn5").write_bytes(b"old")
    before = tree(tmp_path)
    monkeypatch.setenv("AC_GAME", str(tmp_path))
    monkeypatch.setattr(make.track, "game_running", lambda: True)
    with pytest.raises(SystemExit, match="Assetto Corsa"):
        make.main()
    assert built == [] and tree(tmp_path) == before


@pytest.mark.parametrize("game", [None, "", "elsewhere"])
def test_installing_without_a_game_folder_stops_before_the_build(built, tmp_path, monkeypatch, game):
    monkeypatch.setattr(make.track, "game_running", lambda: False)
    if game is None:
        monkeypatch.delenv("AC_GAME", raising=False)
    else:
        monkeypatch.setenv("AC_GAME", game and str(tmp_path / game))
    with pytest.raises(SystemExit) as stopped:
        make.main()
    assert isinstance(stopped.value.code, str) and built == []


def test_the_track_is_not_built_while_a_sheet_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(make, "CACHE", tmp_path)
    for kind, sheet in make.fetch.PLAN[:-1]:
        path = make.fetch.place(tmp_path, kind, sheet)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    kind, sheet = make.fetch.PLAN[-1]
    with pytest.raises(make.fetch.Incomplete, match=f"{kind}/{sheet}"):
        make.make_track(tmp_path / "build")
