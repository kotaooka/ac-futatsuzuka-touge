import json
from pathlib import Path

import numpy as np

from . import hardware

POLES, FENCE = "modular_electricity_poles", "modular_chainlink_fence"
PIECES = {
    "arm_large": (POLES, "connection_large_02"),
    "arm_small": (POLES, "connection_small_02"),
    "transformer": (POLES, "transformer_01"),
    "ring": (POLES, "ring_small"),
    "step": (POLES, "bolt_large"),
    "clamp": (FENCE, "post_bracket_02"),
}
KINDS = {5123: "<u2", 5125: "<u4", 5126: "<f4"}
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


def load(cache):
    folder = Path(cache) / "cc0"
    if not all((folder / name / f"{name}.gltf").exists() for name in (POLES, FENCE)):
        return None
    models = {name: read(folder / name / f"{name}.gltf") for name in (POLES, FENCE)}
    return {short: models[model][name] for short, (model, name) in PIECES.items()}


def placed(piece, at, axes, scale):
    p, uv, n, t = piece
    turn = np.array([hardware.unit(a) for a in axes])
    scale = np.broadcast_to(np.asarray(scale, float), 3)
    return hardware.wound(p * scale @ turn + at, uv, hardware.unit(n / scale @ turn), t.copy())
