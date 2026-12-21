import configparser

import numpy as np
import pytest

from futatsuzuka import ailine, loop, track
from futatsuzuka.ailine import turning
from futatsuzuka.aispline import parse, serialise
from futatsuzuka.road import Road
from futatsuzuka.turning import Car, clearance

LENGTH = 400.0


@pytest.fixture(scope="module")
def course():
    s = np.arange(0, LENGTH + 0.1, 0.5)
    centre = np.c_[8 * np.sin(s / 60), -s]
    way = np.gradient(centre, axis=0)
    way /= np.hypot(*way.T)[:, None]
    side = np.c_[-way[:, 1], way[:, 0]]
    z = np.repeat((300 - 0.04 * s)[:, None], 17, 1)
    road = Road(centre, centre + side * 4, centre - side * 4, z, np.zeros(len(s), bool))
    down, up = loop.lanes(road, centre)
    turns = {}
    for name, at, start, goal in (("t", loop.BACK["t"], up, down), ("y", road.s[-1] - loop.BACK["y"], down, up)):
        i = int(np.searchsorted(road.s, at))
        a, b = start[i], goal[i]
        sign = 1 if name == "y" else -1
        ahead = way[i] * sign
        far, r = 12.0, 5.0
        middle = (a + b) / 2 + ahead * far
        right = np.array([ahead[1], -ahead[0]])
        t = np.linspace(-0.3, np.pi + 0.3, 40)
        bulb = middle + r * (-np.cos(t)[:, None] * right + np.sin(t)[:, None] * ahead)
        rough = np.concatenate([np.linspace(a, bulb[0], 20)[:-1], bulb, np.linspace(bulb[-1], b, 20)[1:]])
        step = np.gradient(rough, axis=0)
        turns[name] = np.c_[rough, np.arctan2(step[:, 1], step[:, 0])]
    yards = [np.array([[-9, -14], [9, -14], [9, 14], [-9, 14]]) + centre[k] for k in (0, -1)]
    room = clearance(np.r_[road.left, road.right[::-1]], *yards)
    lane = loop.fast_lane(road, centre, turns, 50.0, lambda line: 300 + 0.04 * line[:, 1], room, origin=(0, 0))
    return road, centre, lane, room


def flat(lane):
    p = lane.points["position"].astype(float)
    return np.c_[p[:, 0], -p[:, 2]]


def test_the_lap_is_closed_and_evenly_spaced(course):
    _, _, lane, _ = course
    line = flat(lane)
    gap = np.hypot(*(np.roll(line, -1, axis=0) - line).T)
    assert gap.max() < 1.8 and gap.min() > 1.0
    assert (np.diff(lane.points["length"]) > 0).all()
    assert abs(lane.extra["speed"][0] - lane.extra["speed"][-1]) < 2


def test_the_lap_stays_in_the_left_lane_both_ways(course):
    road, _, lane, _ = course
    line = flat(lane)
    downhill, in_lane = loop.on_lane(road, line)
    east = line[:, 0] - np.interp(-line[:, 1], road.s, road.centre[:, 0])
    assert in_lane.sum() > 400
    assert (east[in_lane & downhill] > 0.9).all()
    assert (east[in_lane & ~downhill] < -0.9).all()


def test_both_turns_are_right_handed_and_wide_enough(course):
    _, _, lane, _ = course
    radius, direction = turning(np.concatenate([lane.points["position"][-1:], lane.points["position"], lane.points["position"][:1]]).astype(float))
    radius, direction = radius[1:-1], direction[1:-1]
    hard = radius < 6
    assert hard.sum() > 10 and radius.min() > loop.tightest(Car())
    assert len(set(direction[hard])) == 1


def test_the_nearest_ai_point_belongs_to_the_lane_the_car_is_in(course):
    _, _, lane, _ = course
    grid = lane.grid
    p = lane.points["position"].astype(float)
    for k in range(0, len(p), 7):
        spot = p[k, [0, 2]] + 0.8
        x, z = ((spot - grid.lowest[[0, 2]]) / grid.density).astype(int)
        near = grid.cells[x][z]
        best = near[np.hypot(*(p[near][:, [0, 2]] - spot).T).argmin()]
        assert min(abs(best - k), len(p) - abs(best - k)) <= 2
    assert len(parse(serialise(lane)).points) == len(p)


def test_the_timing_line_covers_only_the_downhill_lane(course):
    road, paint, _, _ = course
    layout = {"start": 50.0, "sector": 330.0, "grid": 43.0, "gap": 7.0, "sign": 1}
    spots = {n.name: n.matrix[3, :3] for n in track.layout_nodes(road, paint, "loop", layout, origin=(0, 0))}
    middle = np.interp(50, road.s, road.centre[:, 0])
    assert spots["AC_TIME_0_R"][0] == pytest.approx(middle, abs=0.15)
    assert spots["AC_TIME_0_L"][0] > middle + 4.5
    lower = np.interp(330, road.s, road.centre[:, 0])
    assert spots["AC_TIME_1_L"][0] < lower - 4.5 and spots["AC_TIME_1_R"][0] == pytest.approx(lower, abs=0.15)
    assert spots["AC_START_0"][2] < 50 and spots["AC_START_3"][2] < spots["AC_START_0"][2]


def test_the_car_body_stays_on_the_pavement_all_the_way_round(course):
    _, _, lane, room = course
    assert loop.spare_room(flat(lane), room, Car())[1].min() > 0


def test_a_car_on_a_circle_points_inside_its_path():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    _, heading = loop.tracked(5 * np.c_[np.cos(t), np.sin(t)])
    ring = loop.spaced(5 * np.c_[np.cos(t), np.sin(t)], 0.1)
    rear = ring - loop.HALF_BASE * np.c_[np.cos(heading), np.sin(heading)]
    assert np.abs(np.hypot(*rear.T) - np.sqrt(25 - loop.HALF_BASE**2)).max() < 0.05


def test_the_lap_is_planned_within_the_grip_kept_for_one_lane(course):
    _, _, lane, _ = course
    pull = lane.extra["speed"].astype(float) ** 2 / np.minimum(lane.extra["radius"].astype(float), 1e6) / 9.81
    assert pull.max() <= loop.LANE_GRIP + 0.01


def test_the_ai_is_told_to_slow_down_before_the_turn_begins(course):
    _, _, lane, _ = course
    length = lane.points["length"].astype(float)
    kmh = lane.extra["speed"].astype(float) * 3.6
    text = configparser.ConfigParser()
    text.read_string(ailine.hints(lane))
    caps = [(float(text[k]["START"]) * length[-1], float(text[k]["END"]) * length[-1], float(text[k]["VALUE"])) for k in text if k.startswith("MAXSPEED")]
    slow = length[kmh < 25]
    for turn in (slow[slow < length[-1] / 2], slow[slow > length[-1] / 2]):
        early = turn.min() - 20
        assert any(start <= early <= end and value <= 55 for start, end, value in caps), early


def test_the_line_keeps_nearer_the_centre_line_than_the_pavement_edge(course):
    road, _, lane, _ = course
    line = flat(lane)
    in_lane = loop.on_lane(road, line)[1]
    i = np.hypot(*(line[:, None] - road.centre[None]).transpose(2, 0, 1)).argmin(1)
    from_centre = np.hypot(*(line - road.centre[i]).T)[in_lane]
    assert np.median(from_centre) == pytest.approx(4 * (1 - loop.INNER), abs=0.15)
    assert from_centre.min() > 1.0


def test_speed_is_held_down_well_before_a_u_turn(course):
    _, _, lane, _ = course
    text = configparser.ConfigParser()
    text.read_string(ailine.hints(lane, approach=100.0))
    length = lane.points["length"].astype(float) / float(lane.points["length"][-1])
    sharp = length[1:-1][lane.extra["radius"][1:-1] < ailine.SHARP]
    held = [(float(text[k]["START"]), float(text[k]["END"])) for k in text.sections() if k.startswith("MAXSPEED")]
    for spot in sharp[::5]:
        early = spot - 80 / float(lane.points["length"][-1])
        assert any(a <= early % 1 <= b for a, b in held)


def test_the_ai_has_room_on_both_sides_so_it_keeps_to_the_line():
    assert loop.ROOM >= 2.0
