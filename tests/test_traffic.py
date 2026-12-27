import re
from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import build, fx, looks, structures, traffic

DATA = Path(__file__).resolve().parents[1] / "data"
TIMES = np.arange(0.05, 120, 0.1)


class Flat:
    def sample(self, east, north, order=1):
        return np.zeros(np.shape(east))


def on(plan, side, lens):
    return np.array([traffic.lit(plan, side, lens, at) for at in TIMES])


@pytest.mark.parametrize("plan", traffic.SHIFT)
def test_only_one_road_may_go_at_a_time(plan):
    moving = [on(plan, side, "green") | on(plan, side, "yellow") for side in ("m", "s")]
    turning = on(plan, "m", "arrow_right")
    assert not (moving[0] & moving[1]).any() and not (turning & (moving[0] | moving[1])).any()
    waiting = np.diff(np.flatnonzero(np.diff(np.r_[0, ~(moving[0] | moving[1] | turning), 0].astype(int))))[::2] * 0.1
    assert len(waiting) >= 4 and (waiting[1:-1] > 1.0).all() and (waiting <= 2.05).all()


@pytest.mark.parametrize("plan", traffic.SHIFT)
@pytest.mark.parametrize("side", ("m", "s"))
def test_each_head_shows_one_colour_and_people_walk_only_with_their_green(plan, side):
    assert (sum(on(plan, side, lens).astype(int) for lens in ("green", "yellow", "red")) == 1).all()
    walking, waiting = on(plan, side, "go"), on(plan, side, "stop")
    assert not (walking & waiting).any() and walking.any()
    assert (on(plan, side, "green") | ~walking).all()
    assert (np.diff(walking.astype(int)) == 1).sum() >= 9


@pytest.mark.parametrize("lamp", traffic.lamps())
def test_the_curve_for_csp_says_the_same_as_the_plan(lamp):
    knots = np.array([[float(v) for v in knot.split("=")] for knot in traffic.curve(*lamp).strip("()|").split("|")])
    assert knots[0, 0] == 0 and knots[-1, 0] == 1 and (np.diff(knots[:, 0]) > 0).all()
    drawn = np.interp(TIMES % traffic.cycle(lamp[0]) / traffic.cycle(lamp[0]), *knots.T)
    clear = np.abs(drawn - 0.5) > 0.49
    assert clear.mean() > 0.95 and (on(*lamp)[clear] == (drawn[clear] > 0.5)).all()


def test_every_signal_and_every_walk_signal_has_a_plan_and_its_own_lenses():
    used = set()
    for table in ("structures.csv", "akigawa/structures.csv", "circuit/structures.csv"):
        for thing in structures.load(DATA / table):
            if thing.kind in ("signal", "walk"):
                assert traffic.split(thing.style)[1] in traffic.SHIFT, thing
                made, _ = structures.gathered([thing], Flat(), (0, 0))
                used |= {name for name in made if traffic.lamp(name)}
                assert not [name for name in made if re.match(r"signal_(green|yellow|red|arrow)|walk_", name)]
    assert used == {f"signal_{plan}_{side}_{lens}" for plan, side, lens in traffic.lamps()}


def test_without_csp_the_main_road_is_green_and_the_side_road_red():
    bright = {name for name in ("green", "yellow", "red", "go", "stop") for side in "m" if build.material(f"signal_a_{side}_{name}").values["ksAmbient"] > 0.1}
    assert bright == {"green", "go"}
    assert build.material("signal_a_s_red").values["ksAmbient"] > 0.1 > build.material("signal_a_s_green").values["ksAmbient"]


def test_a_walk_signal_is_cut_into_a_red_half_above_and_a_green_half_below():
    face = np.array([0.0, 0, 1])
    made = traffic.wired({"walk_stop": [structures.picture(np.array([0.0, 3, 0]), face, 0.3, 0.8)]}, "a", "stop")
    (red, red_uv, *_), (green, green_uv, *_) = made["signal_a_s_stop"][0], made["signal_a_s_go"][0]
    assert red[:, 1].min() == pytest.approx(3) and green[:, 1].max() == pytest.approx(3)
    assert red_uv[:, 1].max() == green_uv[:, 1].min() == 0.5


def test_the_settings_name_every_lens_once_by_day_and_number_nothing_twice():
    text = fx.config()
    heads = re.findall(r"^\[(\w+)\]", text, re.MULTILINE)
    assert len(heads) == len(set(heads))
    names = set(re.findall(r"^NAME=(\w+)", text, re.MULTILINE)) | {"NIGHT_SMOOTH"}
    assert set(re.findall(r"^CONDITION=(\w+)", text, re.MULTILINE)) <= names
    for plan, side, lens in traffic.lamps():
        assert len(re.findall(rf"^MATERIALS=signal_{plan}_{side}_{lens}\nKEY_0=ksAmbient", text, re.MULTILINE)) == 1


def test_an_arrow_points_up_or_to_the_right():
    up, right = (np.asarray(looks.pointer(turn))[..., 1] > 200 for turn in (0, 90))
    assert up[:128].sum() > up[128:].sum() and right[:, 128:].sum() > right[:, :128].sum()
