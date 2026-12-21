import sys
from pathlib import Path

import bpy
import numpy as np

source, pictures, out = (Path(a).resolve() for a in sys.argv[sys.argv.index("--") + 1 :][:3])
data = np.load(source)
height, width = float(data["height"]), float(data["width"])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.cycles.use_denoising = False
scene.cycles.transparent_max_bounces = 64
scene.render.film_transparent = True
scene.view_settings.view_transform = "Standard"
scene.render.image_settings.color_mode = "RGBA"
scene.render.resolution_x, scene.render.resolution_y = 512, 1024
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
for name in str(data["names"]).split():
    p, uv, t = data[f"{name}_p"], data[f"{name}_uv"], data[f"{name}_t"]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.c_[p[:, 0], -p[:, 2], p[:, 1]].tolist(), [], t.tolist())
    mesh.uv_layers.new().data.foreach_set("uv", np.c_[uv[:, 0], 1 - uv[:, 1]][t.ravel()].astype(np.float32).ravel())
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    image = tree.nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(pictures / f"{name}.png"))
    shader = tree.nodes["Principled BSDF"]
    tree.links.new(image.outputs[0], shader.inputs["Base Color"])
    tree.links.new(image.outputs[1], shader.inputs["Alpha"])
    shader.inputs["Roughness"].default_value = 1
    mesh.materials.append(m)
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))
camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
camera.data.type = "ORTHO"
camera.data.ortho_scale = height
scene.render.pixel_aspect_x = width / height * 2
camera.location = (0, -100, height / 2)
camera.rotation_euler = (np.pi / 2, 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera
scene.render.filepath = str(out)
bpy.ops.render.render(write_still=True)
