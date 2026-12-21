import heapq
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates

CELL = 0.1
STEP = 0.6
HEADINGS = 72


@dataclass(frozen=True)
class Car:
    turn: float = 5.5
    wheelbase: float = 2.6
    track: float = 1.5
    width: float = 1.75
    front: float = 0.85
    back: float = 0.85

    @property
    def rear(self):
        return float(np.sqrt(self.turn**2 - self.wheelbase**2) - self.track / 2)

    @property
    def discs(self):
        half = self.width / 2
        return np.linspace(-self.back + half * 0.5, self.wheelbase + self.front - half * 0.5, 5), half


@dataclass(frozen=True)
class Room:
    away: np.ndarray
    west: float
    north: float

    def at(self, x, y):
        return map_coordinates(self.away, [(self.north - np.asarray(y)) / CELL - 0.5, (np.asarray(x) - self.west) / CELL - 0.5], order=1, cval=0.0)


def clearance(*shapes):
    corners = np.concatenate(shapes)
    low, high = corners.min(0) - 1, corners.max(0) + 1
    size = np.ceil((high - low) / CELL).astype(int)
    image = Image.new("1", tuple(int(v) for v in size))
    draw = ImageDraw.Draw(image)
    for shape in shapes:
        draw.polygon([((x - low[0]) / CELL, (high[1] - y) / CELL) for x, y in shape], fill=1)
    return Room(distance_transform_edt(np.asarray(image)) * CELL, low[0], high[1])


def fits(room, pose, car):
    along, half = car.discs
    x, y, way = pose
    return room.at(x + along * np.cos(way), y + along * np.sin(way)).min() >= half


def turn_back(room, start, goal, car, near=0.7, aim=0.18, most=110.0):
    bends = np.array([-1.0, -0.5, 0.0, 0.5, 1.0]) / car.rear
    def away(p):
        return np.hypot(p[0] - goal[0], p[1] - goal[1])

    def spin(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def key(p):
        return (round(p[0] / 0.4), round(p[1] / 0.4), round((p[2] % (2 * np.pi)) / (2 * np.pi) * HEADINGS) % HEADINGS)

    if not fits(room, start, car):
        return None
    heap, came, count = [(away(start), 0, 0.0, start)], {0: (None, start)}, 0
    done = set()
    while heap:
        _, name, run, pose = heapq.heappop(heap)
        cell = key(pose)
        if cell in done:
            continue
        done.add(cell)
        if away(pose) < near and abs(spin(pose[2] - goal[2])) < aim:
            path = []
            while name is not None:
                name, spot = came[name]
                path.append(spot)
            return np.array(path[::-1])
        if run > most:
            continue
        for bend in bends:
            way = pose[2] + bend * STEP / 2
            made = (pose[0] + STEP * np.cos(way), pose[1] + STEP * np.sin(way), pose[2] + bend * STEP)
            if key(made) in done or not fits(room, made, car):
                continue
            count += 1
            came[count] = (name, made)
            rest = max(away(made), abs(spin(made[2] - goal[2])) * car.rear)
            heapq.heappush(heap, (run + STEP + rest, count, run + STEP, made))
    return None
