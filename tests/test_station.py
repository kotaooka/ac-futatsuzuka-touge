from pathlib import Path

import numpy as np
import pytest

from futatsuzuka import hardware, station, structures
from futatsuzuka.mesh import inside_polygon

UP = hardware.UP
ROWS = structures.load(Path(__file__).parents[1] / "data" / "circuit" / "structures.csv")
ROOFS = [thing for thing in ROWS if thing.kind == "canopy"]


def near(thing, reach=30.0):
    middle = thing.points[:, :2].mean(0)
    return [other for other in ROWS if other.kind in station.KINDS and np.hypot(*(other.points[:, :2].mean(0) - middle)) < reach]


def boxes(thing):
    face = structures.heading(thing.facing)
    foot = np.c_[thing.points[:, 0], np.full(len(thing.points), thing.base), -thing.points[:, 1]]
    return station.built(thing, foot, face)


def test_there_are_two_fuel_stations_with_the_measured_roof_heights():
    assert [round(thing.high - thing.base, 2) for thing in ROOFS] == [4.95, 5.92]
    wide = [np.linalg.norm(np.diff(thing.points[:3, :2], axis=0), axis=1).round(1).tolist() for thing in ROOFS]
    assert wide == [[10.0, 9.8], [10.5, 17.4]]


@pytest.mark.parametrize("thing", [thing for thing in ROWS if thing.kind in station.KINDS], ids=lambda thing: f"{thing.kind}-{thing.style}-{thing.points[0, 0]:.0f}")
def test_every_piece_is_whole_and_faces_outwards(thing):
    made, hits = boxes(thing)
    for name, parts in made.items():
        for p, uv, n, t in parts:
            assert len(t) and np.isfinite(p).all() and len(p) == len(uv) == len(n), name
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((face * n[t].mean(1)).sum(1) > 0).all(), name
    assert hits or thing.kind == "island" or thing.style == "caps"


def test_a_car_can_drive_under_the_roofs():
    for thing in ROOFS:
        made, hits = boxes(thing)
        low = min(p[:, 1].min() for name in (station.BAND[thing.style], "gas_ceiling") for p, *_ in made[name])
        assert low - thing.base > 4.2
        ring = thing.points[:, :2]
        blocked = sum(np.ptp(p[:, 0]) * np.ptp(p[:, 2]) for p, *_ in hits)
        assert blocked < 0.03 * np.linalg.norm(ring[1] - ring[0]) * np.linalg.norm(ring[2] - ring[1])


def test_pumps_stand_under_a_roof_and_clear_of_its_posts():
    for roof in ROOFS:
        posts = [p.mean(0)[[0, 2]] * [1, -1] for p, *_ in boxes(roof)[1]]
        pumps = [thing for thing in near(roof) if thing.kind == "pump"]
        assert len(pumps) == 2
        for thing in pumps:
            assert inside_polygon(thing.points[:, :2], roof.points[:, :2]).all()
            assert min(np.hypot(*(np.array(posts) - thing.points[0, :2]).T)) > 0.9
            assert abs((thing.facing - roof.facing + 180) % 360 - 180) < 1


def test_writing_reads_from_left_to_right():
    for thing in [thing for thing in ROWS if thing.kind in station.KINDS]:
        for name, parts in boxes(thing)[0].items():
            if not name.startswith("sign_gas") or name == "sign_gas_mast":
                continue
            for p, uv, n, _ in parts:
                right = np.cross(UP, n[0])
                a, b = np.argmin(p @ right), np.argmax(p @ right)
                assert uv[a, 0] < uv[b, 0], name
                assert uv[np.argmin(p[:, 1]), 1] > uv[np.argmax(p[:, 1]), 1], name


def test_every_material_of_the_stations_has_a_picture():
    from futatsuzuka.metalpaint import picture

    names = {name for thing in ROWS if thing.kind in station.KINDS for name in boxes(thing)[0] if name.startswith("gas_")}
    assert names <= set(station.pictures(picture, np.ones((1024, 1024, 1))))


def test_the_boards_of_the_stations_have_sizes_that_fit_their_pictures():
    for name in ("gas_swirl", "gas_end", "gas_handwash", "gas_check", "gas_fair", "gas_mark", "gas_out"):
        wide, high, _ = structures.NOTICES[name]
        assert wide > 0.5 and high > 0.6


def test_the_ground_kept_clear_of_plants_covers_the_forecourts():
    things = [thing for thing in ROWS if thing.kind in ("apron", "office")]
    rings = structures.yards(ROWS, (0, 0))
    assert len(rings) == len(things) >= 4
    for thing in ROWS:
        if thing.kind in ("pump", "rack"):
            assert any(inside_polygon(thing.points[:1, :2], ring)[0] for ring in rings)
