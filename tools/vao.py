import argparse
import os
import struct
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from futatsuzuka.kn5 import read_kn5

ENTRY = "Patch_v5.data"
ABOUT = "[ABOUT]\nGENERATOR=futatsuzuka tools/vao.py\n"
MAIN, SECOND, POINTS = 1, 3, 4
POINT = np.dtype([("at", "<f4", 3), ("light", "u1")])
OPACITY, BRIGHTNESS, GAMMA = 0.97, 1.02, 0.92
UP = np.array([0, 1, 0], np.float32)
CHUNK = 4096


@dataclass
class Record:
    name: str
    anchor: tuple
    values: np.ndarray
    kind: int = MAIN


def pack(records):
    out = []
    for r in records:
        name = r.name.encode("utf-8")
        out.append(struct.pack("<i", len(name)) + name)
        out.append(struct.pack("<i3fi", r.kind, *r.anchor, len(r.values)))
        out.append(np.ascontiguousarray(r.values, POINT if r.kind == POINTS else np.uint8).tobytes())
    return b"".join(out)


def unpack(data):
    out, o = [], 0
    while o < len(data):
        (size,) = struct.unpack_from("<i", data, o)
        name = data[o + 4 : o + 4 + size].decode("utf-8")
        kind, x, y, z, count = struct.unpack_from("<i3fi", data, o + 4 + size)
        o += size + 24
        kinds = POINT if kind == POINTS else np.dtype(np.uint8)
        if kind not in (MAIN, SECOND, POINTS) or count < 0 or o + count * kinds.itemsize > len(data):
            raise ValueError(f"{name}: broken record at byte {o}")
        out.append(Record(name, (x, y, z), np.frombuffer(data, kinds, count, o), kind))
        o += count * kinds.itemsize
    return out


def write_patch(path, records, extra=None):
    target = Path(path)
    part = target.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("Config.ini", ABOUT)
        for name, data in (extra or {}).items():
            z.writestr(name, data)
        z.writestr(ENTRY, pack(records))
    part.replace(target)
    return target


def read_patch(path):
    with zipfile.ZipFile(path) as z:
        entry = next(n for n in z.namelist() if n.startswith("Patch"))
        return unpack(z.read(entry))


def encode(light):
    v = np.clip((1 - OPACITY + np.asarray(light, float) * OPACITY) * BRIGHTNESS, 0, 1)
    return (255 * np.sqrt(v**GAMMA)).astype(np.uint8)


def decode(values):
    return (np.asarray(values, float) / 255) ** 2


def layouts(folder):
    out = {}
    for ini in sorted(Path(folder).glob("models*.ini")):
        files = []
        for line in ini.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip().upper() == "FILE":
                files.append(value.strip())
            elif key.strip().upper() in ("POSITION", "ROTATION") and any(float(v) for v in value.split(",")):
                raise ValueError(f"{ini.name}: moved models are not supported")
        out[ini.stem] = files
    return out


def role(mesh, material):
    if not mesh.renderable or not len(mesh.points):
        return None
    if material.shader == "ksTree":
        return "grass" if mesh.lod_out > 0 else "leaf"
    return "solid"


def blocks(mesh, material):
    kind = role(mesh, material)
    if kind is None or not mesh.shadows or mesh.lod_in > 0:
        return None
    if kind == "solid" and (material.alpha_test or material.blend or mesh.transparent):
        return None
    return None if kind == "grass" else kind


def scene(device, meshes):
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    if not meshes:
        return None
    start = np.cumsum([0] + [len(m.points) for m in meshes[:-1]])
    points = np.concatenate([m.points for m in meshes]).astype(np.float32)
    triangles = np.concatenate([m.triangles.astype(np.int32) + s for m, s in zip(meshes, start)])
    out = EmbreeScene(device)
    TriangleMesh(out, points, triangles)
    out.run(points[:1] + UP * 1e4, UP[None], dists=np.ones(1, np.float32), query="OCCLUDED")
    return out


def hemisphere(count):
    i = np.arange(count) + 0.5
    r, a = np.sqrt(i / count), i * 2.399963229728653
    return np.c_[r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)].astype(np.float32)


def light(origin, normal, solid, leaves, rays=64, reach=30.0, foliage=0.5, albedo=0.5):
    local = hemisphere(rays)
    out = np.ones(len(origin), np.float32)

    def run(start):
        o, n = origin[start : start + CHUNK], normal[start : start + CHUNK]
        side = np.cross(n, np.eye(3, dtype=np.float32)[np.argmin(abs(n), axis=1)])
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        other = np.cross(n, side)
        turn = np.random.default_rng(start).uniform(0, 2 * np.pi, len(o)).astype(np.float32)
        c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
        a, b = c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]
        d = a[..., None] * side[:, None] + b[..., None] * other[:, None] + local[:, 2, None] * n[:, None]
        d = np.ascontiguousarray(d.reshape(-1, 3), np.float32)
        o = np.repeat(o, rays, axis=0)
        seen = np.ones(len(d), np.float32)
        if solid is not None:
            seen *= solid.run(o, d, dists=np.full(len(d), reach, np.float32), query="OCCLUDED") < 0
        if leaves is not None:
            hit = leaves.run(o, d, dists=np.full(len(d), reach, np.float32), query="OCCLUDED") >= 0
            seen *= 1 - (1 - foliage) * hit
        out[start : start + len(n)] = seen.reshape(-1, rays).mean(1)

    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        list(pool.map(run, range(0, len(origin), CHUNK)))
    return out / (1 - albedo * (1 - out))


def inset(points, triangles, share=0.2, limit=0.1):
    p, t = np.asarray(points, float), np.asarray(triangles)
    centre = p[t].mean(1)
    area = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    total, weight = np.zeros_like(p), np.zeros(len(p))
    for i in range(3):
        weight += np.bincount(t[:, i], area, len(p))
        for k in range(3):
            total[:, k] += np.bincount(t[:, i], centre[:, k] * area, len(p))
    move = np.where(weight[:, None] > 0, total / np.maximum(weight, 1e-12)[:, None] - p, 0) * share
    size = np.linalg.norm(move, axis=1, keepdims=True)
    return p + move * np.minimum(1, limit / np.maximum(size, 1e-12))


def groups(*columns):
    primes = np.array([73856093, 19349663, 83492791, 49979687, 86028121, 15485863], np.int64)
    cells = np.concatenate([np.round(c).astype(np.int64) for c in columns], axis=1)
    _, index = np.unique((cells * primes[: cells.shape[1]]).sum(1), return_inverse=True)
    return index.ravel()


def mean(values, index):
    count = np.bincount(index)
    return np.stack([np.bincount(index, values[:, k]) / count for k in range(values.shape[1])], axis=1)


def bake(models, rays=64, reach=30.0, foliage=0.5, albedo=0.5, offset=0.1):
    from embreex.rtcore import EmbreeDevice

    device = EmbreeDevice()
    found = [(m, {x.name: x for x in model.materials}[m.material]) for model in models for m in model.meshes]
    solid = scene(device, [m for m, k in found if blocks(m, k) == "solid"])
    leaves = scene(device, [m for m, k in found if blocks(m, k) == "leaf"])
    out = {}
    for kind, cell, lift, count in (("solid", 0, offset, rays), ("leaf", 1.0, 0.3, rays // 2), ("grass", 0.5, 0.1, rays // 2)):
        meshes = [m for m, k in found if role(m, k) == kind]
        if not meshes:
            continue
        points = np.concatenate([m.points for m in meshes]).astype(float)
        if kind == "solid":
            normal = np.concatenate([m.normals() for m in meshes]).astype(float)
            index = groups(points * 1000, normal * 4)
            origin = mean(np.concatenate([inset(m.points, m.triangles) for m in meshes]), index)
            normal = mean(normal, index)
            size = np.linalg.norm(normal, axis=1, keepdims=True)
            normal = np.where(size > 1e-6, normal / np.maximum(size, 1e-6), UP)
        else:
            index = groups(np.floor(points[:, [0, 2] if kind == "grass" else [0, 1, 2]] / cell))
            origin = mean(points, index)
            if kind == "grass":
                origin[:, 1] = -np.inf
                np.maximum.at(origin[:, 1], index, points[:, 1])
            normal = np.tile(UP, (len(origin), 1))
        if kind == "solid":
            low = np.concatenate([np.full(len(m.points), m.material == "kerb_walk") for m in meshes])
            origin[:, 1] += 0.12 * (np.bincount(index, low) > 0)
        origin = (origin + normal * lift).astype(np.float32)
        seen = light(origin, normal.astype(np.float32), solid, leaves, count, reach, foliage, albedo)[index]
        start = 0
        for m in meshes:
            out[id(m)] = seen[start : start + len(m.points)]
            start += len(m.points)
    for m, _ in found:
        if m.name.startswith("SKIRT") and id(m) in out:
            index = groups(m.points[:, [0, 2]].astype(float) * 1000)
            best = np.zeros(index.max() + 1, np.float32)
            np.maximum.at(best, index, out[id(m)])
            out[id(m)] = best[index]
    return [Record(m.name, tuple(map(float, m.points[0])), encode(out[id(m)])) for m, _ in found if id(m) in out]


def stale(folder):
    folder, out = Path(folder), []
    for name, files in layouts(folder).items():
        path = folder / f"{name}.vao-patch"
        if not path.exists():
            out.append(f"{path.name} is missing")
            continue
        have = {(r.name, len(r.values), tuple(np.float32(r.anchor))) for r in read_patch(path)}
        for file in files:
            model = read_kn5(folder / file)
            kinds = {x.name: x for x in model.materials}
            for m in model.meshes:
                if role(m, kinds[m.material]) and (m.name, len(m.points), tuple(np.float32(m.points[0]))) not in have:
                    out.append(f"{path.name}: {file} {m.name} does not match")
    return out


def picture(path, models, records, at=None, span=300.0, scale=3.0):
    from PIL import Image, ImageDraw

    values = {r.name: r.values for r in records}
    parts = []
    for model in models:
        kinds = {x.name: x for x in model.materials}
        parts += [(m, role(m, kinds[m.material])) for m in model.meshes if m.name in values]
    if at is None:
        road = np.concatenate([m.points for m, _ in parts if m.name.startswith("1ROAD")])
        at = road[np.argmax(road[:, 1])][[0, 2]]
    size = int(span * scale)
    sheet = Image.new("RGB", (size * 2, size), (40, 60, 90))
    for panel, wanted in enumerate((("solid",), ("solid", "grass", "leaf"))):
        image = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(image)
        xy, shade, height = [], [], []
        for m, kind in parts:
            if kind not in wanted:
                continue
            flat = (m.points[:, [0, 2]] - at) * scale + size / 2
            t = m.triangles[((flat[m.triangles] > 0) & (flat[m.triangles] < size)).all(2).any(1)]
            xy.append(flat[t].reshape(-1, 6))
            shade.append(values[m.name][t].mean(1))
            height.append(m.points[t, 1].max(1))
        xy, shade, height = np.concatenate(xy), np.concatenate(shade), np.concatenate(height)
        for i in np.argsort(height):
            draw.polygon(xy[i].tolist(), fill=int(shade[i]))
        sheet.paste(Image.merge("RGB", [image] * 3), (panel * size, 0), image.point(lambda v: 255 * (v > 0)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return at


def main():
    p = argparse.ArgumentParser(description="Writes CSP vertex AO patches (models_*.vao-patch) next to the kn5 files")
    p.add_argument("folder")
    p.add_argument("--rays", type=int, default=64)
    p.add_argument("--reach", type=float, default=30.0)
    p.add_argument("--foliage", type=float, default=0.5)
    p.add_argument("--albedo", type=float, default=0.5)
    p.add_argument("--check", action="store_true")
    p.add_argument("--plot")
    p.add_argument("--at", type=lambda v: np.array(v.split(","), float))
    p.add_argument("--span", type=float, default=300.0)
    a = p.parse_args()
    folder = Path(a.folder)
    if a.check:
        found = stale(folder)
        print("\n".join(found[:20]) or "patches match the models")
        raise SystemExit(1 if found else 0)
    began, loaded, done = time.time(), {}, {}
    for name, files in layouts(folder).items():
        for file in files:
            if file not in loaded:
                loaded[file] = read_kn5(folder / file)
        key = tuple(f for f in files if loaded[f].meshes)
        if key not in done:
            done[key] = bake([loaded[f] for f in key], a.rays, a.reach, a.foliage, a.albedo)
            shown = np.concatenate([decode(r.values) for r in done[key]])
            print(f"{len(done[key])} meshes, {len(shown)} vertices, light 5/50/95%:", np.percentile(shown, [5, 50, 95]).round(2))
            if a.plot:
                print("picture around", picture(a.plot, [loaded[f] for f in key], done[key], a.at, a.span))
        target = write_patch(folder / f"{name}.vao-patch", done[key])
        print(target, target.stat().st_size, "bytes")
    print(round(time.time() - began, 1), "s")


if __name__ == "__main__":
    main()
