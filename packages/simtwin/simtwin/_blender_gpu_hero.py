"""Standalone Blender worker. The parent validates and serializes each input."""

import json
import os
import sys
from math import pi
from pathlib import Path

import bpy  # pyrefly: ignore [missing-import]
import numpy as np
from mathutils import Matrix, Quaternion, Vector  # pyrefly: ignore [missing-import]
from mathutils.bvhtree import BVHTree  # pyrefly: ignore [missing-import]

folder, stage, device, samples, scale = sys.argv[sys.argv.index("--") + 1 :]
tmp = Path(folder)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
if device == "cpu":
    scene.render.threads_mode = "FIXED"
    scene.render.threads = max(1, min(8, int(os.environ.get("OMP_NUM_THREADS", "2"))))
if device == "gpu":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
        except (TypeError, RuntimeError):
            continue
        for d in prefs.devices:
            d.use = d.type == backend
        if any(d.use for d in prefs.devices):
            scene.cycles.device = "GPU"
            break
    else:
        raise RuntimeError("No OptiX or CUDA device. Use --device cpu")
scene.cycles.samples = int(samples)
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.denoising_use_gpu = False
scene.cycles.use_auto_tile = True
scene.cycles.tile_size = 256
scene.render.resolution_percentage = round(float(scale) * 100)
scene.render.image_settings.file_format = "PNG"
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()


def load(path, pose):
    bpy.ops.import_scene.gltf(filepath=str(path))
    objects = list(bpy.context.selected_objects)
    # All input GLBs store room coordinates directly (Z up).
    for ob in objects:
        if not ob.parent:
            ob.matrix_world = pose @ Matrix.Rotation(-pi / 2, 4, "X") @ ob.matrix_world
    bpy.context.view_layer.update()
    return [ob for ob in objects if ob.type == "MESH"]


def render(name, w, h):
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    path = tmp / (name + ".png")
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    path.replace(tmp.parent / path.name)


def _calibrate_captured_actor(objects, gain: float, diffuse_mix: float = 0.05) -> None:
    """Ensure captured actor textures read as sRGB and apply a single scalar gain without double-lighting."""
    seen = set()
    for ob in objects:
        for mat in ob.data.materials:
            if mat is None or mat.name in seen or mat.node_tree is None:
                continue
            seen.add(mat.name)
            tree = mat.node_tree
            tex = next((n for n in tree.nodes if n.type == "TEX_IMAGE" and n.image is not None), None)
            bsdf = tree.nodes.get("Principled BSDF")
            if tex is None or bsdf is None:
                continue
            tex.image.colorspace_settings.name = "sRGB"
            # Preserve natural 3D shadow casting onto the floor while reproducing captured sRGB colors
            # on camera rays (avoiding double-lighting an already-lit photographic capture texture).
            out = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out is None:
                continue
            bsdf.inputs["Roughness"].default_value = 0.92
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = 0.0
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.08
            emit = tree.nodes.new("ShaderNodeEmission")
            emit.inputs["Strength"].default_value = gain
            tree.links.new(tex.outputs["Color"], emit.inputs["Color"])
            mix_cam = tree.nodes.new("ShaderNodeMixShader")
            mix_cam.inputs["Fac"].default_value = 1.0 - diffuse_mix
            tree.links.new(bsdf.outputs["BSDF"], mix_cam.inputs[1])
            tree.links.new(emit.outputs["Emission"], mix_cam.inputs[2])
            lp = tree.nodes.new("ShaderNodeLightPath")
            mix_ray = tree.nodes.new("ShaderNodeMixShader")
            tree.links.new(lp.outputs["Is Camera Ray"], mix_ray.inputs["Fac"])
            tree.links.new(bsdf.outputs["BSDF"], mix_ray.inputs[1])
            tree.links.new(mix_cam.outputs["Shader"], mix_ray.inputs[2])
            tree.links.new(mix_ray.outputs["Shader"], out.inputs["Surface"])


def assemble():
    visible = []
    for spec in json.loads((tmp / "room.json").read_text())["instances"]:
        if stage not in ("capture", "calib_front", "calib_front_raw") and spec["object_id"] in ("room_ceiling", "wall_south", "wall_east"):
            continue
        pose = Matrix.Translation(spec["pose_pos_m"]) @ Quaternion(spec["pose_quat_wxyz"]).to_matrix().to_4x4()
        visible.extend(load(spec["visual_mesh_path"], pose))
    for mat in bpy.data.materials:
        if mat.name.startswith("LED") and mat.node_tree is not None:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Emission Color"].default_value = (0.95, 0.98, 1, 1)
                tree = mat.node_tree
                path = tree.nodes.new("ShaderNodeLightPath")
                strength = tree.nodes.new("ShaderNodeMath")
                strength.operation = "MULTIPLY_ADD"
                strength.inputs[1].default_value = -5.86
                strength.inputs[2].default_value = 8.15
                tree.links.new(path.outputs["Is Camera Ray"], strength.inputs[0])
                tree.links.new(strength.outputs[0], bsdf.inputs["Emission Strength"])
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = -1.22
    scene.world.color = (0.55, 0.55, 0.55)
    if scene.world.node_tree:
        scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.55, 0.55, 1)
    for x, y in [(-1, 1), (2, 2), (1, -2)]:
        bpy.ops.object.light_add(type="AREA", location=(x, y, 2.35))
        light = bpy.context.object.data
        light.energy = 15
        light.size = 2
    # Broad upward fill approximates diffuse light reflected from the floor.
    bpy.ops.object.light_add(type="AREA", location=(0.46, 0.59, 0.85), rotation=(pi, 0, 0))
    bounce = bpy.context.object.data
    bounce.energy = 78
    bounce.size = 6
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    gains_file = tmp / "actor_gains.json"
    # Scalar gains fitted at capture exposure (-1.22 EV) against real front frame 210.
    gains = json.loads(gains_file.read_text()) if gains_file.is_file() else {"person": 1.9036, "bin": 1.0153}
    if stage in ("calib_front", "calib_front_raw"):
        person_objs = load(tmp / "person.glb", Matrix.Identity(4))
        bin_objs = load(tmp / "bin.glb", Matrix.Identity(4))
        if stage == "calib_front":
            _calibrate_captured_actor(person_objs, float(gains["person"]))
            _calibrate_captured_actor(bin_objs, float(gains["bin"]))
        view = json.loads((tmp / "views.json").read_text())["views"][0]
        bpy.ops.object.camera_add()
        cam = bpy.context.object
        scene.camera = cam
        transform = Matrix(view["transform"])
        cam.matrix_world = transform @ Matrix.Diagonal((1, -1, -1, 1))
        lens = cam.data
        lens.sensor_fit = "HORIZONTAL"
        fx, fy, cx, cy = view["intrinsics"]
        lens.lens = fx * lens.sensor_width / 768
        lens.shift_x = (384 - cx) / 768
        lens.shift_y = (cy - 288) / 768 * fx / fy
        scene.render.pixel_aspect_y = max(1, fx / fy)
        scene.render.pixel_aspect_x = max(1, fy / fx)
        render(stage, 768, 576)
        return
    if stage != "capture":
        hero_dev = 2.0 if stage == "overview" else 1.35
        scene.view_settings.exposure += hero_dev
        bpy.ops.object.camera_add(location=(9, -7, 12.31))
        cam = bpy.context.object
        scene.camera = cam
        target = Vector((0.46, 0.59, 1))
        if stage == "overview":
            cam.data.type = "ORTHO"
            cam.data.ortho_scale = 14.5
        else:
            person_objs = load(tmp / "person.glb", Matrix.Identity(4))
            bin_objs = load(tmp / "bin.glb", Matrix.Identity(4))
            # Scale capture-fitted scalar gains for the hero exposure (+0.30 EV match to cutaway walls).
            hero_scale = 1.25 / (2.0**hero_dev)
            _calibrate_captured_actor(person_objs, float(gains["person"]) * hero_scale)
            _calibrate_captured_actor(bin_objs, float(gains["bin"]) * hero_scale)
            actors = person_objs + bin_objs
            bounds = np.array([ob.matrix_world @ v.co for ob in actors for v in ob.data.vertices])
            target = Vector((bounds.min(0) + bounds.max(0)) / 2)
            cam.location = target + Vector((1.1, -2.8, 1.8) if stage == "hero_7s" else (-3.3, -1.7, 2.0))
            cam.data.lens = 37
            bpy.ops.object.light_add(type="AREA", location=target + Vector((0.5, -1, 2.4)))
            key = bpy.context.object.data
            key.energy = 32
            key.size = 1.8
            key.color = (1.0, 1.0, 1.0)
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        render(stage, 1536, 1152)
        return
    data = json.loads((tmp / "views.json").read_text())
    job = tmp / "views.json"
    verts = []
    faces = []
    for ob in visible:
        mesh = ob.evaluated_get(deps).data
        start = len(verts)
        verts.extend(ob.matrix_world @ v.co for v in mesh.vertices)
        faces.extend(tuple(start + i for i in f.vertices) for f in mesh.polygons)
    np.asarray(verts, dtype=np.float32).tofile(tmp / "vertices")
    tree = BVHTree.FromPolygons(verts, faces)
    cameras = {}
    for view in data["views"]:
        name = view["name"]
        bpy.ops.object.camera_add()
        cam = bpy.context.object
        scene.camera = cam
        cameras[name] = cam
        transform = Matrix(view["transform"])
        cam.matrix_world = transform @ Matrix.Diagonal((1, -1, -1, 1))
        lens = cam.data
        lens.sensor_fit = "HORIZONTAL"
        fx, fy, cx, cy = view["intrinsics"]
        lens.lens = fx * lens.sensor_width / 768
        lens.shift_x = (384 - cx) / 768
        lens.shift_y = (cy - 288) / 768 * fx / fy
        scene.render.pixel_aspect_y = max(1, fx / fy)
        scene.render.pixel_aspect_x = max(1, fy / fx)
        render(name, 768, 576)
        depth = np.zeros((144, 192), dtype=np.float32)
        for y, x in np.ndindex(depth.shape):
            ray = transform.to_3x3() @ Vector(((4 * x + 2 - cx) / fx, (4 * y + 2 - cy) / fy, 1))
            distance = tree.ray_cast(transform.translation + 0.1 * ray, ray)[3]
            if distance is not None:
                depth[y, x] = 0.1 + distance / ray.length
        depth.tofile(job.parent / name)


assemble()
