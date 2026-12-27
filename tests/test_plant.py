import csv
from pathlib import Path

import numpy as np

from futatsuzuka import plant, structures

ROWS = [t for t in structures.load(Path("data/circuit/structures.csv")) if t.kind == "plant"]


def shapes():
    thing = ROWS[0]
    foot = np.c_[thing.points[:, 0], np.full(len(thing.points), 175.0), -thing.points[:, 1]]
    return thing, foot, plant.built(thing, foot, np.array([0.55, 0.0, -0.83]))


def test_the_plant_stands_on_the_ground_and_is_as_high_as_measured():
    _thing, _foot, (made, hits) = shapes()
    points = np.concatenate([part[0] for parts in made.values() for part in parts])
    assert 174 < points[:, 1].min() < 175
    assert 15 < points[:, 1].max() - 175 < 18
    tanks, stilts = hits[:2], hits[2:]
    assert len(tanks) == 2 and stilts
    rust = np.concatenate([part[0] for part in made["plant_rust"]])
    assert all(np.abs(rust - leg[0].mean(0)).sum(1).min() < 6 for leg in stilts)


def test_every_part_has_an_area_and_an_outward_face():
    _, _foot, (made, _) = shapes()
    for name, parts in made.items():
        for p, uv, n, t in parts:
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert np.linalg.norm(face, axis=1).min() > 0, name
            assert np.isfinite(uv).all() and np.isfinite(n).all(), name


def test_the_rust_picture_joins_at_its_sides():
    image = np.asarray(plant.pictures(lambda a: a, None)["plant_rust"], float)
    assert image.shape == (1024, 1024, 3)
    step = np.abs(np.diff(image, axis=1)).mean()
    assert np.abs(image[:, 0] - image[:, -1]).mean() < 3 * step


def test_the_silos_are_where_the_survey_has_them():
    with open("data/circuit/structures.csv", encoding="utf-8", newline="") as file:
        row = next(r for r in csv.reader(file) if r and r[0] == "plant")
    assert np.allclose([float(v) for v in row[1].split(";")[0].split(":")], (30.7, -1706.7), atol=0.6)


def test_a_phone_booth_is_as_wide_and_high_as_a_real_one_and_open_to_look_into():
    made = plant.booth(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    frame = np.concatenate([part[0] for part in made["sash_dark"]])
    assert 0.9 < np.ptp(frame[:, 0]) < 1.1 and 2.1 < frame[:, 1].max() < 2.4
    phone = np.concatenate([part[0] for part in made["pipe_green"]])
    assert np.abs(phone[:, [0, 2]]).max() < 0.46 and 0.9 < phone[:, 1].min()


def test_a_vending_machine_has_its_front_on_the_side_it_faces():
    face = np.array([0.0, 0.0, 1.0])
    made = plant.vending(np.zeros(3), face)
    p, _, n, _ = made["vend_front"][0]
    body = made["vend_body"][0][0]
    assert p[:, 2].min() > body[:, 2].max() and (n @ face > 0.99).all()
    assert all(np.log2(side) % 1 == 0 for side in plant.front().size)


def test_a_pile_of_pipes_lies_on_the_ground_and_is_as_high_as_measured():
    foot = np.array([[0.0, 5.0, 0.0], [0.0, 5.1, -9.0]])
    rolls = np.concatenate([part[0] for part in plant.stock(foot, 5.0, 1.6, "pipes")["sash_dark"]])
    assert 5.1 < rolls[:, 1].min() < 5.3 and 6.4 < rolls[:, 1].max() < 6.9
    assert 4.0 < np.ptp(rolls[:, 0]) <= 5.05
    forms = np.concatenate([part[0] for part in plant.stock(foot, 3.0, 1.0, "forms")["case_white"]])
    assert forms[:, 1].max() < 6.2 and np.ptp(forms[:, 0]) < 3.2


def test_the_name_stone_shows_its_writing_to_the_road_and_closes_all_round():
    face = np.array([0.0, 0.0, 1.0])
    made = plant.namestone(np.zeros(3), face, 1.5)
    p, uv, _, t = made["sign_name_stone"][0]
    turned = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (turned @ face > 0).all() and 3.3 < np.ptp(p[:, 0]) < 3.9 and 1.35 < p[:, 1].max() < 1.6
    right = uv[p[:, 0] > 1.0, 0]
    assert right.min() > 0.7 and uv[:, 0].min() >= -0.05
    for points, _, way, tri in made["grave"]:
        turned = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
        assert ((turned * way[tri].mean(1)).sum(-1) > 0).all()


def test_the_workshop_is_open_to_the_road_and_keeps_its_things_under_the_roof():
    face = np.array([0.0, 0.0, 1.0])
    made = plant.workshop(np.zeros(3), 7.0, 9.0, face, 3.9)
    middle = np.concatenate([part[0] for name, parts in made.items() if name not in ("steel", "roof_tin_blue", "sash_dark") for part in parts])
    assert not ((np.abs(middle[:, 0]) < 1.5) & (middle[:, 2] > -8.0) & (middle[:, 1] > 0.1)).any()
    everything = np.concatenate([part[0] for parts in made.values() for part in parts])
    assert np.abs(everything[:, 0]).max() < 3.75 and everything[:, 2].max() < 0.6 and everything[:, 2].min() > -9.7
    assert everything[:, 1].max() < 4.1


def test_stacked_pipes_have_an_inside_and_ends():
    a, b = np.array([0.0, 1, 0]), np.array([6.0, 1, 0])
    parts = plant.hollow(a, b, 0.3, 0.04)
    seen = np.concatenate([np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]) for p, _, _, f in parts])
    middle = np.concatenate([p[f].mean(1) for p, _, _, f in parts])
    kept = np.concatenate([n[f].mean(1) for _, _, n, f in parts])
    assert ((seen * kept).sum(1) > 0).all()
    side = np.abs(kept[:, 0]) < 0.5
    out = (kept * (middle - [0, 1, 0]) * [0, 1, 1]).sum(1)
    assert (out[side] > 0).any() and (out[side] < 0).any()
    assert {round(float(x), 2) for x in kept[~side, 0]} == {-1.0, 1.0}
