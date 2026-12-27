import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).parent.parent / "tools"
RACE = "[RACE]\nTRACK=monza\n[CAR_0]\nSKIN=a\n[LIGHTING]\nSUN_ANGLE=0\n[WEATHER]\nNAME=x\n"


@pytest.fixture
def game(tmp_path, monkeypatch):
    import subprocess

    folder, docs = tmp_path / "game", tmp_path / "docs"
    (folder / "apps" / "lua" / "other").mkdir(parents=True)
    (folder / "content" / "cars" / "car" / "skins" / "a").mkdir(parents=True)
    (folder / "content" / "tracks" / "t" / "ui" / "downhill").mkdir(parents=True)
    (folder / "content" / "tracks" / "t" / "ui" / "downhill" / "ui_track.json").write_text('{"pitboxes": "4"}', encoding="utf-8")
    (docs / "cfg").mkdir(parents=True)
    (docs / "cfg" / "race.ini").write_text(RACE, encoding="utf-8")
    monkeypatch.setenv("AC_GAME", str(folder))
    monkeypatch.setenv("AC_DOCS", str(docs))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b""))

    def broken(*args, **kwargs):
        raise OSError("acs.exe does not start")

    monkeypatch.setattr(subprocess, "Popen", broken)
    return folder, docs, tmp_path / "out"


def left(folder, docs):
    return [p.name for p in (folder / "apps" / "lua").iterdir()], (docs / "cfg" / "race.ini").read_text(encoding="utf-8")


def test_the_camera_app_is_taken_out_when_the_game_does_not_start(game):
    folder, docs, out = game
    tool = runpy.run_path(str(TOOLS / "ac_run.py"))
    with pytest.raises(OSError, match="does not start"):
        tool["run"](docs, "t", "downhill", [], out, "car", "a")
    assert left(folder, docs) == (["other"], RACE)


def test_the_log_app_is_taken_out_when_the_game_does_not_start(game, monkeypatch):
    folder, docs, out = game
    monkeypatch.setattr(sys, "argv", ["ai_run.py", "t", "downhill", "car", "1", "5", str(out)])
    with pytest.raises(OSError, match="does not start"):
        runpy.run_path(str(TOOLS / "ai_run.py"))
    assert left(folder, docs) == (["other"], RACE)


def test_no_race_is_run_with_more_cars_than_pit_boxes(game, monkeypatch):
    folder, docs, out = game
    monkeypatch.setattr(sys, "argv", ["ai_run.py", "t", "downhill", "car", "5", "5", str(out)])
    with pytest.raises(SystemExit, match="5 cars, 4 pit boxes"):
        runpy.run_path(str(TOOLS / "ai_run.py"))
    assert left(folder, docs) == (["other"], RACE)
