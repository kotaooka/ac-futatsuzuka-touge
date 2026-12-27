import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LIMIT = 65535
SOLID = 65535
ENDLESS = 100000.0


@dataclass
class Material:
    name: str
    shader: str
    values: dict = field(default_factory=dict)
    textures: dict = field(default_factory=dict)
    blend: int = 0
    alpha_test: bool = False
    depth: int = 0


@dataclass
class Mesh:
    name: str
    points: np.ndarray
    uv: np.ndarray
    triangles: np.ndarray
    material: str
    normal: np.ndarray | None = None
    transparent: bool = False
    shadows: bool = True
    renderable: bool = True
    lod_in: float = 0.0
    lod_out: float = 0.0

    def normals(self):
        if self.normal is not None:
            return self.normal
        p = np.asarray(self.points, float)
        t = self.triangles
        f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        n = np.zeros_like(p)
        for i in range(3):
            np.add.at(n, t[:, i], f)
        size = np.linalg.norm(n, axis=1, keepdims=True)
        return np.where(size > 1e-12, n / np.maximum(size, 1e-12), [0, 1, 0])

    def tangents(self, normal):
        p, t, uv = np.asarray(self.points, float), self.triangles, np.asarray(self.uv, float)
        e1, e2 = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
        d1, d2 = uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        f = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * np.sign(det)[:, None]
        out = np.zeros_like(p)
        for i in range(3):
            np.add.at(out, t[:, i], f)
        out -= normal * (out * normal).sum(1, keepdims=True)
        size = np.linalg.norm(out, axis=1, keepdims=True)
        spare = np.eye(3)[np.argmin(abs(normal), axis=1)]
        spare -= normal * (spare * normal).sum(1, keepdims=True)
        spare /= np.maximum(np.linalg.norm(spare, axis=1, keepdims=True), 1e-12)
        return np.where(size > 1e-12, out / np.maximum(size, 1e-12), spare)


@dataclass
class Node:
    name: str
    matrix: np.ndarray


@dataclass
class Kn5:
    textures: dict
    materials: list
    meshes: list
    nodes: list


SLOTS = {
    "txDiffuse": 0,
    "txMask": 1,
    "txVariation": 1,
    "txNormal": 1,
    "txDetailR": 2,
    "txDetailG": 3,
    "txDetailB": 4,
    "txDetailA": 5,
    "txMaps": 2,
    "txDetail": 3,
    "txNormalDetail": 4,
    "txDetailNM": 21,
}


def _text(value):
    raw = value.encode("utf-8")
    return struct.pack("<i", len(raw)) + raw


def _slots(value):
    if np.ndim(value) == 0:
        return [float(value), *[0.0] * 9]
    return [0.0, 0.0, 0.0, *(float(v) for v in value), 0.0, 0.0, 0.0, 0.0]


def vertices(mesh):
    normal = mesh.normals()
    return np.c_[mesh.points, normal, mesh.uv, mesh.tangents(normal)].astype("<f4")


def lean(model):
    seen = {mesh.material for mesh in model.meshes}
    materials = [m for m in model.materials if m.name in seen]
    used = {name for m in materials for name in m.textures.values()}
    return Kn5({name: data for name, data in model.textures.items() if name in used}, materials, model.meshes, model.nodes)


def write_kn5(path, model):
    index = {m.name: i for i, m in enumerate(model.materials)}
    for m in model.materials:
        for name in m.textures.values():
            if name not in model.textures:
                raise ValueError(f"texture {name} used by {m.name} is missing")
    for mesh in model.meshes:
        if len(mesh.points) > LIMIT:
            raise ValueError(f"{mesh.name}: {len(mesh.points)} vertices, the limit is {LIMIT}")
        if mesh.name.startswith("1") and len(mesh.triangles) > SOLID:
            raise ValueError(f"{mesh.name}: {len(mesh.triangles)} triangles, the game only feels the first {SOLID}")
        if not np.isfinite(mesh.points).all():
            raise ValueError(f"{mesh.name}: coordinates are not finite")
    target = Path(path)
    part = target.with_suffix(".part")
    with open(part, "wb") as f:
        f.write(b"sc6969" + struct.pack("<ii", 6, 0) + struct.pack("<i", len(model.textures)))
        for name, data in model.textures.items():
            f.write(struct.pack("<i", 1) + _text(name) + struct.pack("<i", len(data)) + data)
        f.write(struct.pack("<i", len(model.materials)))
        for m in model.materials:
            f.write(_text(m.name) + _text(m.shader))
            f.write(struct.pack("<BBi", m.blend, int(m.alpha_test), m.depth))
            f.write(struct.pack("<i", len(m.values)))
            f.writelines(_text(k) + struct.pack("<10f", *_slots(v)) for k, v in m.values.items())
            f.write(struct.pack("<i", len(m.textures)))
            for slot, name in m.textures.items():
                f.write(_text(slot) + struct.pack("<i", SLOTS[slot]) + _text(name))
        count = len(model.meshes) + len(model.nodes)
        f.write(struct.pack("<i", 1) + _text("FBX: track") + struct.pack("<iB", count, 1))
        f.write(np.eye(4, dtype="<f4").tobytes())
        for n in model.nodes:
            f.write(struct.pack("<i", 1) + _text(n.name) + struct.pack("<iB", 0, 1))
            f.write(np.asarray(n.matrix, "<f4").tobytes())
        with ThreadPoolExecutor(8) as pool:
            corners = pool.map(vertices, model.meshes)
        for m, v in zip(model.meshes, corners, strict=True):
            lo, hi = v[:, :3].min(0), v[:, :3].max(0)
            centre = (lo + hi) / 2
            radius = float(np.linalg.norm(v[:, :3] - centre, axis=1).max())
            f.write(struct.pack("<i", 2) + _text(m.name) + struct.pack("<iB", 0, 1))
            f.write(struct.pack("<BBB", int(m.shadows), int(m.renderable), int(m.transparent)))
            f.write(struct.pack("<i", len(v)) + v.tobytes())
            tri = np.asarray(m.triangles)
            f.write(struct.pack("<i", tri.size) + tri.astype("<u2").tobytes())
            f.write(struct.pack("<iiff", index[m.material], 0, m.lod_in, m.lod_out or (ENDLESS if m.lod_in else 0.0)))
            f.write(struct.pack("<4fB", *centre, radius, int(m.renderable)))
    part.replace(target)


def read_kn5(path):
    b = Path(path).read_bytes()
    if b[:6] != b"sc6969":
        raise ValueError(f"{path} is not a kn5 file")
    o = 6

    def take(fmt):
        nonlocal o
        v = struct.unpack_from("<" + fmt, b, o)
        o += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def text():
        nonlocal o
        n = take("i")
        v = b[o : o + n].decode("utf-8", "replace")
        o += n
        return v

    if take("i") > 5:
        take("i")
    textures, materials, meshes, nodes = {}, [], [], []
    for _ in range(take("i")):
        take("i")
        name, size = text(), take("i")
        textures[name] = b[o : o + size]
        o += size
    for _ in range(take("i")):
        name, shader = text(), text()
        blend, alpha, depth = take("BBi")
        values = {}
        for _ in range(take("i")):
            key = text()
            row = take("10f")
            values[key] = row[3:6] if any(row[3:6]) else row[0]
        slots = {}
        for _ in range(take("i")):
            slot = text()
            take("i")
            slots[slot] = text()
        materials.append(Material(name, shader, values, slots, blend, bool(alpha), depth))
    waiting = 1
    while waiting:
        waiting -= 1
        kind, name = take("i"), text()
        children, _ = take("iB")
        waiting += children
        if kind == 1:
            nodes.append(Node(name, np.frombuffer(b, "<f4", 16, o).reshape(4, 4)))
            o += 64
        elif kind == 2:
            shadows, shown, clear = take("BBB")
            n = take("i")
            v = np.frombuffer(b, "<f4", n * 11, o).reshape(-1, 11)
            o += n * 44
            n = take("i")
            t = np.frombuffer(b, "<u2", n, o).reshape(-1, 3)
            o += n * 2
            m, _, a, z = take("iiff")
            take("4fB")
            meshes.append(
                Mesh(name, v[:, :3], v[:, 6:8], t, materials[m].name, v[:, 3:6], bool(clear), bool(shadows), bool(shown), a, z)
            )
        else:
            raise ValueError(f"{name}: node type {kind} is not supported")
    if o != len(b):
        raise ValueError(f"{len(b) - o} bytes left over")
    return Kn5(textures, materials, meshes, nodes[1:])
