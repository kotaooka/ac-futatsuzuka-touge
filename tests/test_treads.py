import numpy as np
import pytest
from test_roadside import Flat

from futatsuzuka import build, footpath, forecourt, structures


@pytest.mark.parametrize(("style", "wide"), [("gas_slab", 13.0), ("grate", 0.45), ("paver_red", 0.9)])
def test_a_car_stands_on_the_concrete_that_is_seen_and_not_below_it(style, wide):
    thing = structures.Thing("apron", np.array([[0.0, 0.0], [20.0, 0.0]]), high=wide, style=style)
    seen = next(iter(forecourt.apron(thing.points, wide, style, Flat(), (0, 0)).values()))[0][0]
    tread, = forecourt.treads([thing], Flat(), (0, 0))
    floor = float(Flat().sample(0, 0))
    assert tread[0][:, 1].max() == pytest.approx(seen[:, 1].max(), abs=0.002)
    rim = np.isclose(np.abs(tread[0][:, 2]), wide / 2)
    assert tread[0][rim, 1].max() < floor + 0.002
    p, _, _, t = tread
    assert (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1] > 0).all()


def test_only_what_is_laid_on_the_ground_is_made_to_drive_on():
    assert forecourt.treads([structures.Thing("notice", np.array([[0.0, 0.0]]), style="ad_drug")], Flat(), (0, 0)) == []


def test_bricks_follow_the_long_straight_side_of_a_walk_and_not_its_bent_nose():
    turn = np.linspace(-np.pi / 2, 0, 12)[:, None]
    nose = np.c_[1 + np.sin(turn), -np.cos(turn) + 1][:, :2]
    line = np.vstack([np.c_[nose[:, 0], nose[:, 1]], np.c_[np.linspace(1.2, 12, 40), np.zeros(40)]])
    assert abs(footpath.heading(line)[1]) < 0.03


def test_the_concrete_of_a_station_stops_at_the_walk():
    thing = structures.Thing("apron", np.array([[0.0, 0.0], [20.0, 0.0]]), high=8.0, style="gas_slab")
    walk = np.array([[-5.0, -5.0], [25.0, -5.0], [25.0, -3.0], [-5.0, -3.0]])
    slab, = build.holed(forecourt.apron(thing.points, 8.0, "gas_slab", Flat(), (0, 0))["gas_slab"], [walk])
    assert (-slab[0][:, 2]).min() == pytest.approx(-3.0, abs=0.01)
    assert (-slab[0][:, 2]).max() == pytest.approx(4.0, abs=0.01)


def test_a_coloured_band_lies_flat_on_the_walk():
    seen = forecourt.apron(np.array([[0.0, 0.0], [20.0, 0.0]]), 0.9, "paver_band", Flat(), (0, 0))
    assert set(seen) == {"paver_red"}
    assert seen["paver_red"][0][0][:, 1].max() - float(Flat().sample(0, 0)) < 0.02
