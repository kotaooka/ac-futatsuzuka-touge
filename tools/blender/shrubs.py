import sys
from pathlib import Path

import bpy
import numpy as np

out, leaves, wanted = Path(sys.argv[sys.argv.index("--") + 1]).resolve(), Path(sys.argv[sys.argv.index("--") + 2]).resolve(), sys.argv[sys.argv.index("--") + 3]
grid33 = [(x / 3, y / 3, (x + 1) / 3, (y + 1) / 3) for x in range(3) for y in range(3)]
grid32 = [(x / 3, y / 2, (x + 1) / 3, (y + 1) / 2) for x in range(3) for y in range(2)]
WIDE = 1.3
KINDS = (("LeafSet024", grid33, 0.062), ("LeafSet014", grid32, 0.085), ("LeafSet022", grid32, 0.075), ("LeafSet014", grid32, 0.055))


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def reset(size=1024, wide=WIDE, low=0.0, sun_at=(-0.95, 0.25, 0)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = False
    scene.cycles.transparent_max_bounces = 48
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 2.2, 0.7
    sun.rotation_euler = sun_at
    scene.collection.objects.link(sun)
    camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", wide
    camera.location = (0, low + wide / 2, 10)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene


def material(folder):
    m = bpy.data.materials.new(folder.name)
    m.use_nodes = True
    tree, shader = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    for ending, socket in (("Color", "Base Color"), ("Opacity", "Alpha")):
        image = tree.nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(str(next(folder.glob(f"*_{ending}.jpg"))))
        if socket == "Alpha":
            image.image.colorspace_settings.name = "Non-Color"
        tree.links.new(image.outputs[0], shader.inputs[socket])
    shader.inputs["Roughness"].default_value = 0.7
    return m


def add(scene, name, points, faces, look, uv=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    mesh.materials.append(look)
    if uv is not None:
        mesh.uv_layers.new().data.foreach_set("uv", uv[faces.ravel()].astype(np.float32).ravel())
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def wood():
    m = bpy.data.materials.new("wood")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.05, 0.035, 0.022, 1)
    return m


def twig(start, way, length, rng, bend=0.35, n=14):
    path, at, way = [np.array(start, float)], np.array(start, float), unit(np.array(way, float))
    pull = rng.normal(0, bend, 3) + [0, 0.25, 0]
    for _ in range(n - 1):
        way = unit(way + pull / n)
        at = at + way * length / n
        path.append(at)
    return np.array(path)


def leafed(scene, twigs, folder, grid, size, per, rng, look=(0, 0.75, 0.4)):
    at, way = [], []
    for path in twigs:
        t = unit(np.gradient(path, axis=0))
        k = rng.integers(2, len(path), per)
        at.append(path[k])
        way.append(unit(t[k] * 0.7 + rng.normal(0, 0.62, (per, 3))))
    at, up = np.concatenate(at), np.concatenate(way)
    face = unit(np.array(look) + rng.normal(0, 0.45, (len(at), 3)))
    right = unit(np.cross(up, face))
    long = size * rng.uniform(0.65, 1.2, (len(at), 1))
    cell = np.array(grid)[rng.integers(0, len(grid), len(at))]
    half = right * long * ((cell[:, 2] - cell[:, 0]) / (cell[:, 3] - cell[:, 1]))[:, None] / 2
    points = np.stack([at - half, at + half, at + half + up * long, at - half + up * long], 1).reshape(-1, 3)
    uv = np.stack([cell[:, [0, 1]], cell[:, [2, 1]], cell[:, [2, 3]], cell[:, [0, 3]]], 1).reshape(-1, 2)
    add(scene, "leaves", points, np.arange(len(points)).reshape(-1, 4), material(folder), uv)


def stems(scene, twigs, thick):
    look = wood()
    for path in twigs:
        side = unit(np.cross(np.gradient(path, axis=0), [0, 0, 1.0]) + 1e-9)
        w = np.linspace(thick, thick * 0.25, len(path))[:, None]
        i = np.arange(len(path) - 1)
        add(scene, "stem", np.concatenate([path - side * w, path + side * w]), np.c_[i, i + 1, i + 1 + len(path), i + len(path)], look)


def shoot(scene, name):
    scene.render.filepath = str(out / f"{name}.png")
    bpy.ops.render.render(write_still=True)


def clump(k):
    rng = np.random.default_rng(300 + k)
    folder, grid, size = KINDS[k]
    main = []
    for _ in range(64):
        turn, lean = rng.uniform(0, 2 * np.pi), rng.uniform(0, 1.42)
        way = [np.cos(turn) * np.sin(lean), np.cos(lean) + 0.12, np.sin(turn) * np.sin(lean)]
        main.append(twig([rng.normal(0, 0.07), 0.0, rng.normal(0, 0.07)], way, rng.uniform(0.46, 0.8) * (0.62 + 0.38 * np.cos(lean)), rng))
    side = [twig(path[j], unit(path[j] - path[j - 2]) + rng.normal(0, 0.75, 3), rng.uniform(0.1, 0.24), rng, n=8) for path in main for j in rng.integers(2, 14, 8)]
    scene = reset()
    leafed(scene, main + side, leaves / folder, grid, size * 0.78, 13, rng)
    stems(scene, main, 0.0045)
    shoot(scene, f"clump_{k}")


def sprig(k):
    rng = np.random.default_rng(400 + k)
    folder, grid, size = KINDS[k]
    main = [twig([0, 0.0, 0], [rng.normal(0, 0.15), 1, 0], 0.86, rng, 0.3, 24)]
    main += [twig(main[0][j], [s * rng.uniform(0.6, 1.1), 0.75, rng.normal(0, 0.4)], 0.42 * np.sin(np.pi * (0.2 + 0.7 * j / 24)) * rng.uniform(0.75, 1.15), rng) for j in range(4, 23, 3) for s in (-1, 1)]
    side = [twig(path[j], unit(path[j] - path[j - 2]) + rng.normal(0, 0.7, 3), rng.uniform(0.07, 0.15), rng, n=7) for path in main for j in rng.integers(4, len(path), 4)]
    scene = reset()
    leafed(scene, main[1:] + side, leaves / folder, grid, size * 0.95, 13, rng)
    stems(scene, main + side, 0.004)
    shoot(scene, f"sprig_{k}")


def bough(k):
    rng = np.random.default_rng(500 + k)
    folder, grid, size = KINDS[k]
    main = [twig([0, 0.0, 0], [rng.normal(0, 0.12), 1, 0], 1.0, rng, 0.25, 30)]
    main += [twig(main[0][j], [s * rng.uniform(0.7, 1.2), 0.7, rng.normal(0, 0.5)], 0.6 * np.sin(np.pi * (0.16 + 0.74 * j / 30)) * rng.uniform(0.7, 1.15), rng, n=18) for j in range(5, 30, 3) for s in (-1, 1)]
    side = [twig(path[j], unit(path[j] - path[j - 2]) + rng.normal(0, 0.75, 3), rng.uniform(0.1, 0.22), rng, n=8) for path in main for j in rng.integers(4, len(path), 9)]
    scene = reset()
    leafed(scene, main[1:] + side, leaves / folder, grid, size * 0.66, 30, rng)
    stems(scene, main + side, 0.004)
    shoot(scene, f"bough_{k}")


def tips(count, spread, rng, wide=1.0):
    at = rng.uniform(0, wide, (count, 2))
    waves = rng.uniform(0, 2 * np.pi, (5, 2)), rng.integers(1, 5, (5, 2))
    deep = sum(np.sin(2 * np.pi * at[:, 0] * k[0] / wide + a[0]) * np.sin(2 * np.pi * at[:, 1] * k[1] / wide + a[1]) for a, k in zip(*waves, strict=True)) * 0.026
    return [twig([x, y, z - rng.uniform(0.02, 0.13)], [rng.normal(0, spread), rng.normal(0, spread), 1], rng.uniform(0.06, 0.12), rng, 0.4, 8) for (x, y), z in zip(at, deep, strict=True)]


def mat(k):
    rng = np.random.default_rng(600 + k)
    folder, grid, _ = KINDS[1]
    twigs = tips(2300, 0.6, rng)
    scene = reset(1024, 1.0, 0.0, (-0.35, 0.2, 0))
    scene.camera.location = (0.5, 0.5, 10)
    leafed(scene, twigs, leaves / folder, grid, 0.036, 9, rng, (0, 0.25, 0.9))
    body = scene.objects["leaves"]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                copy = body.copy()
                copy.location = (dx, dy, 0)
                scene.collection.objects.link(copy)
    ground = np.array([[-1, -1, -0.16], [2, -1, -0.16], [2, 2, -0.16], [-1, 2, -0.16]], float)
    add(scene, "ground", ground, np.array([[0, 1, 2, 3]]), wood())
    shoot(scene, f"mat_{k}")


def tuft(k):
    rng = np.random.default_rng(700 + k)
    folder, grid, _ = KINDS[1]
    twigs = []
    for _ in range(48 if k < 2 else 16):
        turn, far = rng.uniform(0, 2 * np.pi), 0.33 * np.sqrt(rng.random())
        start = np.array([np.cos(turn) * far, 0.5 + np.sin(turn) * far, -0.2]) if k < 2 else np.array([rng.normal(0, 0.09), 0.05, rng.normal(0, 0.05)])
        way = [np.cos(turn) * 0.4 + rng.normal(0, 0.5), np.sin(turn) * 0.4 + rng.normal(0, 0.5), 0.8] if k < 2 else [rng.normal(0, 0.45), 1, rng.normal(0, 0.3)]
        twigs.append(twig(start, way, rng.uniform(0.16, 0.3) if k < 2 else rng.uniform(0.45, 0.8), rng, 0.4, 12))
    scene = reset(512, 1.0, 0.0, (-0.5, 0.2, 0))
    leafed(scene, twigs, leaves / folder, grid, 0.105, 9 if k < 2 else 20, rng, (0, 0.3, 0.8) if k < 2 else (0, 0.6, 0.6))
    stems(scene, twigs, 0.006)
    shoot(scene, f"tuft_{k}")


def patch(k):
    rng = np.random.default_rng(800 + k)
    folder, grid, _ = KINDS[(0, 1, 2, 1)[k]]
    twigs = []
    for _ in range(330):
        turn = rng.uniform(0, 2 * np.pi)
        edge = 0.4 * (1 + 0.16 * np.sin(3 * turn + k) + 0.12 * np.sin(5 * turn + 2 * k))
        far = edge * np.sqrt(rng.random())
        start = np.array([np.cos(turn) * far, 0.5 + np.sin(turn) * far, rng.uniform(-0.16, 0.0)])
        twigs.append(twig(start, [rng.normal(0, 0.6), rng.normal(0, 0.6) - 0.2, 0.7], rng.uniform(0.07, 0.17), rng, 0.5, 9))
    scene = reset(1024, 1.14, -0.07, (-0.6, 0.2, 0))
    leafed(scene, twigs, leaves / folder, grid, (0.062, 0.066, 0.055, 0.05)[k], 8, rng, (0, 0.45, 0.8))
    stems(scene, twigs, 0.003)
    shoot(scene, f"patch_{k}")


{"patch": patch, "clump": clump, "sprig": sprig, "bough": bough, "mat": mat, "tuft": tuft}[wanted.split("_")[0]](int(wanted.split("_")[1]))
