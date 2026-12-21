import math
import sys
from pathlib import Path

import bpy
import numpy as np

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
leaves = Path(sys.argv[sys.argv.index("--") + 2]).resolve()
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.75
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 1.6
    sun.data.angle = 0.6
    sun.rotation_euler = (0.5, 0.3, 0)
    scene.collection.objects.link(sun)
    return scene


def camera(scene, width, height, scale):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = scale
    cam.location = (0, 0, 10)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = width, height


def flat(name, colour, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def mesh(scene, name, verts, faces, mats, slots=None, uv=None):
    d = bpy.data.meshes.new(name)
    d.from_pydata(verts.tolist(), [], faces.tolist())
    for m in mats:
        d.materials.append(m)
    if slots is not None:
        d.polygons.foreach_set("material_index", np.asarray(slots, np.int32))
    if uv is not None:
        d.uv_layers.new().data.foreach_set("uv", uv[faces.ravel()].ravel())
    scene.collection.objects.link(bpy.data.objects.new(name, d))


def curve(start, angle, length, droop, n=30):
    t = np.linspace(0, 1, n)
    a = angle + droop * t
    step = length / n
    x = start[0] + np.cumsum(np.cos(a)) * step
    y = start[1] + np.cumsum(np.sin(a)) * step
    z = start[2] + np.cumsum(rng.normal(0, 0.15, n)) * step
    return np.c_[x, y, z]


def leaf_material(folder):
    m = bpy.data.materials.new(folder.name)
    m.use_nodes = True
    t = m.node_tree
    b = t.nodes["Principled BSDF"]
    colour = t.nodes.new("ShaderNodeTexImage")
    colour.image = bpy.data.images.load(str(next(folder.glob("*_Color.jpg"))))
    alpha = t.nodes.new("ShaderNodeTexImage")
    alpha.image = bpy.data.images.load(str(next(folder.glob("*_Opacity.jpg"))))
    alpha.image.colorspace_settings.name = "Non-Color"
    t.links.new(colour.outputs[0], b.inputs["Base Color"])
    t.links.new(alpha.outputs[0], b.inputs["Alpha"])
    b.inputs["Roughness"].default_value = 0.6
    return m


def broadleaf(name, folder, cells, size, count):
    scene = reset()
    camera(scene, 1024, 1024, 2.0)
    wood = flat("wood", (0.07, 0.05, 0.035))
    main = curve((0, -0.95, 0), math.pi / 2, 1.7, rng.uniform(-0.25, 0.25), 50)
    twigs = [main]
    for i in range(8, 50, 4):
        for side in (-1, 1):
            length = 0.95 * math.sin(math.pi * (0.1 + 0.88 * i / 50) ** 0.85) * rng.uniform(0.7, 1.05) + 0.06
            twigs.append(curve(main[i], math.pi / 2 - side * rng.uniform(0.75, 1.25), length, side * 0.3, 26))
    for twig in list(twigs[1:]):
        for j in range(5, 25, 4):
            way = math.atan2(*(twig[j] - twig[j - 2])[[1, 0]])
            for side in (-1, 1):
                twigs.append(curve(twig[j], way + side * rng.uniform(0.6, 1.0), rng.uniform(0.12, 0.24), 0, 12))
    o, up = [], []
    for c in twigs:
        t = np.gradient(c, axis=0)
        k = rng.integers(3, len(c), count)
        side = rng.choice((-1, 1), len(k)) * rng.uniform(0.5, 1.2, len(k))
        a = np.arctan2(t[k, 1], t[k, 0]) + side
        o.append(c[k] + np.c_[np.zeros((len(k), 2)), rng.uniform(0, 0.15, len(k))])
        up.append(np.c_[np.cos(a), np.sin(a), rng.uniform(-0.45, 0.45, len(k))])
    o, up = np.concatenate(o), np.concatenate(up)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    normal = np.c_[rng.normal(0, 0.35, (len(o), 2)), np.ones(len(o))]
    right = np.cross(up, normal)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    s = size * rng.uniform(0.7, 1.15, (len(o), 1))
    cell = np.array(cells)[rng.integers(0, len(cells), len(o))]
    ratio = ((cell[:, 2] - cell[:, 0]) / (cell[:, 3] - cell[:, 1]))[:, None]
    w = right * s * ratio / 2
    v = np.stack([o - w, o + w, o + w + up * s, o - w + up * s], 1).reshape(-1, 3)
    uv = np.stack([cell[:, [0, 1]], cell[:, [2, 1]], cell[:, [2, 3]], cell[:, [0, 3]]], 1).reshape(-1, 2)
    mesh(scene, "leaves", v, np.arange(len(v)).reshape(-1, 4), [leaf_material(folder)], uv=uv)
    for c in twigs:
        n = np.c_[-np.gradient(c[:, 1]), np.gradient(c[:, 0]), np.zeros(len(c))]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        w = np.linspace(0.009, 0.002, len(c))[:, None]
        i = np.arange(len(c) - 1)
        mesh(scene, "stem", np.concatenate([c - n * w, c + n * w]), np.c_[i, i + 1, i + 1 + len(c), i + len(c)], [wood])
    scene.render.filepath = str(out / f"{name}.png")
    bpy.ops.render.render(write_still=True)


grid33 = [(x / 3, y / 3, (x + 1) / 3, (y + 1) / 3) for x in range(3) for y in range(3)]
grid32 = [(x / 3, y / 2, (x + 1) / 3, (y + 1) / 2) for x in range(3) for y in range(2)]
broadleaf("leaf_a", leaves / "LeafSet024", grid33, 0.075, 22)
broadleaf("leaf_b", leaves / "LeafSet014", grid32, 0.085, 20)
broadleaf("leaf_c", leaves / "LeafSet022", grid32, 0.08, 21)
