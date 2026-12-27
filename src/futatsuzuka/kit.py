import json
from pathlib import Path

import numpy as np

from . import hardware

POLES, FENCE, CAR = "modular_electricity_poles", "modular_chainlink_fence", "covered_car"
PIECES = {
    "arm_large": (POLES, "connection_large_02"),
    "arm_small": (POLES, "connection_small_02"),
    "transformer": (POLES, "transformer_01"),
    "ring": (POLES, "ring_small"),
    "step": (POLES, "bolt_large"),
    "clamp": (FENCE, "post_bracket_02"),
}
KINDS = {5123: "<u2", 5125: "<u4", 5126: "<f4"}
THIN = {"arm_large": 0.016, "arm_small": 0.016, "transformer": 0.016}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def read(path):
    path = Path(path)
    head = json.loads(path.read_text(encoding="utf-8"))
    blobs = [(path.parent / b["uri"]).read_bytes() for b in head["buffers"]]

    def column(k):
        a = head["accessors"][k]
        view = head["bufferViews"][a["bufferView"]]
        kind, wide = np.dtype(KINDS[a["componentType"]]), WIDE[a["type"]]
        start, step = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride", kind.itemsize * wide)
        rows = np.ndarray((a["count"], wide), kind, blobs[view["buffer"]], start, (step, kind.itemsize))
        return rows.astype(int if kind.kind == "u" else float)

    out = {}
    for node in head["nodes"]:
        if "mesh" in node:
            part = head["meshes"][node["mesh"]]["primitives"][0]
            at = part["attributes"]
            out[node["name"].removeprefix(f"{path.stem}_")] = (column(at["POSITION"]), column(at["TEXCOORD_0"]), column(at["NORMAL"]), column(part["indices"]).reshape(-1, 3))
    return out


def thinned(piece, cell, island=0.06):
    p, uv, n, t = piece
    key = np.c_[np.floor(p / cell), np.round(n * 0.9), np.floor(uv / island)].astype(int)
    _, first, group, count = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    group = group.ravel()

    def mean(v):
        out = np.zeros((len(first), v.shape[1]))
        np.add.at(out, group, v)
        return out / count[:, None]

    faces = group[t]
    kept = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[kept]
    _, once = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(once)]
    points = mean(p)
    solid = np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]), axis=1) > 1e-9
    used, faces = np.unique(faces[solid], return_inverse=True)
    normal = mean(n)[used]
    return points[used], mean(uv)[used], normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-9)[:, None], faces.reshape(-1, 3)


def load(cache):
    folder = Path(cache) / "cc0"
    if not all((folder / name / f"{name}.gltf").exists() for name in (POLES, FENCE, CAR)):
        return None
    models = {name: read(folder / name / f"{name}.gltf") for name in (POLES, FENCE)}
    pieces = {short: models[model][name] for short, (model, name) in PIECES.items()}
    return {short: thinned(piece, THIN[short]) if short in THIN else piece for short, piece in pieces.items()} | car(folder / CAR / f"{CAR}.gltf")


def car(path):
    where = {node["name"].removeprefix(f"{CAR}_"): node["translation"] for node in json.loads(path.read_text(encoding="utf-8"))["nodes"]}
    parts = {name: thinned((p + where[name], uv, n, t), 0.045) for name, (p, uv, n, t) in read(path).items()}
    return {"car_cover": parts.pop(CAR), **{f"car_{name}": piece for name, piece in parts.items()}}


def covered(kit, rear, front, style):
    ahead = hardware.unit(front - rear)
    side = hardware.unit(np.cross([0.0, 1.0, 0.0], ahead))
    axes = (side, np.cross(ahead, side), ahead)
    out = {style: [placed(kit["car_cover"], (rear + front) / 2, axes, 1)]}
    out.setdefault("car_cover", []).extend(placed(kit[f"car_wheel_0{k}"], (rear + front) / 2, axes, 1) for k in range(1, 5))
    return out


def placed(piece, at, axes, scale):
    p, uv, n, t = piece
    turn = np.array([hardware.unit(a) for a in axes])
    scale = np.broadcast_to(np.asarray(scale, float), 3)
    return hardware.wound(p * scale @ turn + at, uv, hardware.unit(n / scale @ turn), t.copy())
