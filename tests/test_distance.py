import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from futatsuzuka.distance import centre_text
from futatsuzuka.road import Road

APP = Path(__file__).resolve().parents[1] / "tools" / "futatsuzuka_distance" / "futatsuzuka_distance.py"


def test_the_app_shows_the_distance_and_the_side(tmp_path, monkeypatch):
    s = np.arange(0, 200, 0.5)
    centre = np.c_[np.zeros(len(s)), -s]
    road = Road(centre, centre + [4, 0], centre - [4, 0], np.zeros((len(s), 3)), np.zeros(len(s), bool))
    (tmp_path / "centre.txt").write_text(centre_text(road, (0, 0)))
    (tmp_path / APP.name).write_text(APP.read_text(encoding="utf-8"), encoding="utf-8")
    shown, spot = {}, [1.5, 0, 120.2]
    fake = SimpleNamespace(
        newApp=lambda name: 0, setSize=lambda *a: None, addLabel=lambda app, text: "big" if text else "small", setPosition=lambda *a: None,
        setFontSize=lambda *a: None, getTrackName=lambda i: "ko_futatsuzuka_pass", log=print, getCarState=lambda *a: spot, setText=shown.__setitem__,
    )
    monkeypatch.setitem(sys.modules, "ac", fake)
    monkeypatch.setitem(sys.modules, "acsys", SimpleNamespace(CS=SimpleNamespace(WorldPosition=0)))
    spec = importlib.util.spec_from_file_location("app", tmp_path / APP.name)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.acMain(1)
    app.acUpdate(0.2)
    assert shown == {"big": "120 m", "small": "L 1.5 m from centre"}
    spot[0] = -2.0
    app.acUpdate(0.2)
    assert shown["small"].startswith("R 2.0")
