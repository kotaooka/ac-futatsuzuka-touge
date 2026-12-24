import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

VERSION = 7
REACH = 350.0
NEIGHBOURS = 10
DENSITY = 10.0
POINT = np.dtype([("position", "<f4", 3), ("length", "<f4"), ("id", "<i4")])
EXTRA = np.dtype(
    [
        ("speed", "<f4"),
        ("gas", "<f4"),
        ("brake", "<f4"),
        ("lateral_g", "<f4"),
        ("radius", "<f4"),
        ("side_left", "<f4"),
        ("side_right", "<f4"),
        ("camber", "<f4"),
        ("direction", "<f4"),
        ("normal", "<f4", 3),
        ("length", "<f4"),
        ("forward", "<f4", 3),
        ("tag", "<f4"),
        ("grade", "<f4"),
    ]
)


@dataclass
class Grid:
    highest: np.ndarray
    lowest: np.ndarray
    neighbours: int
    density: float
    cells: list


@dataclass
class Spline:
    points: np.ndarray
    extra: np.ndarray
    grid: Grid | None = None
    flagged: bool = True
    lap_time: int = 0
    samples: int = 0
    version: int = VERSION


def _take(data, at, dtype, count):
    size = np.dtype(dtype).itemsize * count
    if at + size > len(data):
        raise ValueError("the AI spline ends early")
    return np.frombuffer(data, dtype, count, at).copy(), at + size


def parse(data):
    head, at = _take(data, 0, "<i4", 4)
    version, count, lap_time, samples = (int(v) for v in head)
    if version != VERSION or count < 0:
        raise ValueError(f"AI spline version {version} is not supported")
    points, at = _take(data, at, POINT, count)
    more, at = _take(data, at, "<i4", 1)
    extra, at = _take(data, at, EXTRA, int(more[0]))
    if at == len(data):
        return Spline(points, extra, None, False, lap_time, samples, version)
    flag, at = _take(data, at, "<i4", 1)
    grid = None
    if flag[0]:
        box, at = _take(data, at, "<f4", 6)
        neighbours, at = _take(data, at, "<i4", 1)
        density, at = _take(data, at, "<f4", 1)
        columns, at = _take(data, at, "<i4", 1)
        rest, _ = _take(data, at, "<i4", (len(data) - at) // 4)
        i = 0
        cells = []
        for _ in range(int(columns[0])):
            if i >= len(rest):
                raise ValueError("the AI spline ends early")
            rows = int(rest[i])
            i += 1
            column = []
            for _ in range(rows):
                if i >= len(rest) or i + 1 + rest[i] > len(rest):
                    raise ValueError("the AI spline ends early")
                n = int(rest[i])
                column.append(rest[i + 1 : i + 1 + n])
                i += 1 + n
            cells.append(column)
        at += 4 * i
        grid = Grid(box[:3], box[3:], int(neighbours[0]), float(density[0]), cells)
    if at != len(data):
        raise ValueError(f"{len(data) - at} bytes are left over after the AI spline")
    return Spline(points, extra, grid, True, lap_time, samples, version)


def serialise(spline):
    out = [
        struct.pack("<4i", spline.version, len(spline.points), spline.lap_time, spline.samples),
        np.ascontiguousarray(spline.points, POINT).tobytes(),
        struct.pack("<i", len(spline.extra)),
        np.ascontiguousarray(spline.extra, EXTRA).tobytes(),
    ]
    if not spline.flagged:
        return b"".join(out)
    grid = spline.grid
    out.append(struct.pack("<i", 0 if grid is None else 1))
    if grid is not None:
        out.append(np.asarray(grid.highest, "<f4").tobytes() + np.asarray(grid.lowest, "<f4").tobytes())
        out.append(struct.pack("<ifi", grid.neighbours, grid.density, len(grid.cells)))
        for column in grid.cells:
            flat = [struct.pack("<i", len(column))]
            for cell in column:
                flat.append(struct.pack("<i", len(cell)) + np.asarray(cell, "<i4").tobytes())
            out.append(b"".join(flat))
    return b"".join(out)


def read_ai(path):
    return parse(Path(path).read_bytes())


def write_ai(path, spline):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(serialise(spline))


def nearest_grid(positions, reach=REACH, neighbours=NEIGHBOURS, density=DENSITY):
    flat = np.asarray(positions, np.float32)[:, [0, 2]]
    high, low = flat.max(0) + np.float32(reach), flat.min(0) - np.float32(reach)
    columns, rows = (int(v) for v in (high - low) / np.float32(density))
    x = low[0] + (np.arange(columns) + 0.5) * density
    z = low[1] + (np.arange(rows) + 0.5) * density
    spots = np.stack(np.meshgrid(x, z, indexing="ij"), -1).reshape(-1, 2)
    k = min(neighbours, len(flat))
    found = cKDTree(flat.astype(float)).query(spots, k=k)[1].reshape(columns, rows, k).astype(np.int32)
    return Grid(
        np.array([high[0], 0, high[1]], np.float32),
        np.array([low[0], 0, low[1]], np.float32),
        neighbours,
        density,
        [list(column) for column in found],
    )
