import configparser
import fnmatch
import re
from pathlib import Path

import numpy as np
import pytest
from test_roadside import Flat, straight

from futatsuzuka import fx

ROOT = Path(__file__).resolve().parents[1]


def read():
    text = fx.config(np.array([[1.0, 2.0, 3.0]]))
    ini = configparser.ConfigParser(strict=False)
    ini.optionxform = str
    ini.read_string(text)
    return text, ini


def test_no_section_is_written_twice():
    text, _ = read()
    found = re.findall(r"^\[.+\]$", text, re.MULTILINE)
    assert len(found) == len(set(found))


def test_every_condition_used_is_defined():
    text, _ = read()
    used = set(re.findall(r"^CONDITION=(\w+)", text, re.MULTILINE)) | set(re.findall(r"FUTATSUZUKA_MIST_\w+", text))
    assert used <= {"NIGHT_SMOOTH", *re.findall(r"^NAME=(\w+)", text, re.MULTILINE)}


def test_street_lamps_reach_half_way_to_the_next_one_and_windows_light_the_garden():
    _, ini = read()
    series = {ini[name]["MATERIALS"]: ini[name] for name in ini.sections() if name.startswith("LIGHT_SERIES")}
    lamp, window = series["lamp_glow"], series["window_glow"]
    assert float(lamp["RANGE"]) >= 45
    assert 4 <= float(window["RANGE"]) < 15
    power = [float(part["COLOR"].split(",")[-1]) for part in (lamp, window)]
    assert power[0] > 2 * power[1] > 0


def test_mist_starts_beside_the_road_and_above_the_ground():
    spots = fx.mists(straight(), Flat(), (0, 0), count=3)
    assert (np.abs(spots[:, 1] - Flat().sample(0, 0) - 1.2) < 0.01).all()


@pytest.mark.data
def test_every_material_named_is_on_the_track():
    made = [*(ROOT / "build").glob("*/*_ground.kn5"), *(ROOT / "build").glob("*/*_akigawa.kn5"), *(ROOT / "build").glob("*/*_circuit.kn5")]
    if len(made) < 2:
        pytest.skip("needs a built track")
    from futatsuzuka.kn5 import read_kn5

    have = [m.name for part in made for m in read_kn5(part).materials]
    named = {*fx.ROADS, *fx.LINES, *fx.GRASS, *fx.STONE, *fx.SMOOTH, *fx.ROUGH, *fx.COVERED}
    assert not [n for n in named if not fnmatch.filter(have, n.replace("?", "*"))]


@pytest.mark.data
def test_rain_treats_every_material_in_one_way_only():
    made = [*(ROOT / "build").glob("*/*_ground.kn5"), *(ROOT / "build").glob("*/*_akigawa.kn5"), *(ROOT / "build").glob("*/*_circuit.kn5")]
    if len(made) < 3:
        pytest.skip("needs a built track")
    from futatsuzuka.kn5 import read_kn5

    have = {m.name for part in made for m in read_kn5(part).materials}
    ways = {name: sum(any(fnmatch.fnmatch(name, n.replace("?", "*")) for n in group) for group in (fx.SOAKED, fx.SMOOTH, fx.ROUGH, fx.LINES)) for name in have}
    assert not sorted(name for name, count in ways.items() if count != 1 and name != "wire")


def test_nothing_on_a_house_is_lit_with_the_shops():
    lit = set(re.split(r", |\n", "\n".join(re.findall(r"^MATERIALS=(.+)$", fx.LIGHTS, re.MULTILINE))))
    source = (ROOT / "src" / "futatsuzuka")
    for name in ("houses.py", "facade.py"):
        assert set(re.findall(r'"([a-z]+_[a-z_]+)"', (source / name).read_text(encoding="utf-8"))) & lit <= {"window_glow"}
