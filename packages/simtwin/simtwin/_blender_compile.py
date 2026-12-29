"""Run only in Blender's bundled interpreter."""

import importlib
import json
import sys
from math import cos, pi, sin
from pathlib import Path

import bpy  # pyrefly: ignore [missing-import]
import numpy as np
from mathutils import Matrix, Vector  # pyrefly: ignore [missing-import]
from mathutils.bvhtree import BVHTree  # pyrefly: ignore [missing-import]

root, out, job = map(Path, sys.argv[sys.argv.index("--") + 1 :])
sys.path.insert(0, str(root / "objects"))
data = json.loads(job.read_text())
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.render.threads_mode = "FIXED"
scene.render.threads = 2
scene.render.resolution_percentage = 100
scene.cycles.samples = 16
scene.cycles.filter_width = 3.25
scene.cycles.use_denoising = True
scene.render.image_settings.file_format = "PNG"
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()


def select(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


records = []
groups = {}
for spec in data["instances"]:
    name = spec["object_id"]
    params = spec["params"]
    if spec["design_id"] == "cardboard_box":
        params = dict(params, object_id=name)
    result = importlib.import_module(spec["design_id"]).build(params)
    bpy.context.view_layer.update()
    visuals = result.pop("visual_objects")
    parts = result.pop("collider_parts")
    front_texture = out / "textures" / f"{name}_albedo.png"
    if front_texture.exists() and (name == "room_floor" or spec["design_id"] == "whiteboard"):
        ob = next((o for o in visuals if o.name.startswith("Enamel")), visuals[0])
        mat = ob.data.materials[0].copy()
        ob.material_slots[0].material = mat
        tree = mat.node_tree
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(front_texture), check_existing=True)
        node.image.pack()
        tree.links.new(node.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
        mesh = ob.data
        uv = mesh.uv_layers.active or mesh.uv_layers.new()
        axis = 1 if name == "room_floor" else 2
        for loop in mesh.loops:
            v = mesh.vertices[loop.vertex_index].co
            uv.data[loop.index].uv = (0.5 + v[0] * ob.scale[0] / ob.dimensions[0], 0.5 + v[axis] * ob.scale[axis] / ob.dimensions[axis])
    if not data["views"]:
        paths = []
        for i, part in enumerate(parts):
            path = out / "colliders" / f"{name}_part_{i}.stl"
            select(part["objects"])
            bpy.ops.wm.stl_export(filepath=str(path), export_selected_objects=True)
            paths.append(str(path))
        select(visuals)
        if len(visuals) > 1:
            bpy.ops.object.join()
        path = out / "meshes" / f"{name}.glb"
        bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_yup=False, export_apply=True)
        a = spec["yaw_rad"] / 2
        records.append(
            dict(
                **{k: spec[k] for k in ("object_id", "design_id", "category", "pose_pos_m", "movable")},
                pose_quat_wxyz=[cos(a), 0.0, 0.0, sin(a)],
                visual_mesh_path=str(path),
                collider_mesh_paths=paths,
                **result,
            )
        )
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()
    else:
        placement = Matrix.Translation(spec["pose_pos_m"]) @ Matrix.Rotation(spec["yaw_rad"], 4, "Z")
        for obj in visuals:
            if not obj.parent:
                obj.matrix_world = placement @ obj.matrix_world
        groups[name] = visuals


def render(name, w, h):
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.filepath = str(out / "renders" / (name + ".png"))
    bpy.ops.render.render(write_still=True)


def assemble():
    visible = {ob for group in groups.values() for ob in group}
    for ob in list(scene.objects):
        if ob.type == "MESH" and ob not in visible:
            bpy.data.objects.remove(ob, do_unlink=True)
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
    verts = []
    faces = []
    ceilings = set()
    for ob in visible:
        mesh = ob.evaluated_get(deps).data
        start = len(verts)
        verts.extend(ob.matrix_world @ v.co for v in mesh.vertices)
        faces.extend(tuple(start + i for i in f.vertices) for f in mesh.polygons)
        if "ceiling" in ob.name.lower() or min(v.z for v in verts[start:]) > 2.38:
            ceilings.add(ob)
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
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    for ob in ceilings.union(groups.get("wall_south", ())):
        ob.hide_render = True
    bpy.ops.object.camera_add(location=(9, -7, 12.3137085))
    cam = bpy.context.object
    scene.camera = cam
    cam.rotation_euler = (Vector((0.46, 0.59, 1)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 14.5
    # The cutaway removes all the emissive ceiling panels.
    scene.view_settings.exposure += 2.0
    render("overview", 768, 576)
    scene.view_settings.exposure -= 2.0
    for ob in visible:
        ob.hide_render = True
    scene.cycles.samples = 4
    # Give pale panels contrast against the isolated object background.
    scene.cycles.filter_width = 1.5
    scene.render.film_transparent = True
    for name, view_name in data["audit"].items():
        group = groups[name]
        for ob in group:
            ob.hide_render = False
        ref = cameras[view_name]
        scene.camera = ref
        lens = ref.data
        old = (lens.lens, lens.shift_x, lens.shift_y)
        coords = [ref.matrix_world.inverted() @ ob.matrix_world @ Vector(v) for ob in group for v in ob.bound_box]
        xy = np.array([(v.x / -v.z, v.y / -v.z) for v in coords if v.z < -0.1])
        if len(xy):
            mid = (xy.max(0) + xy.min(0)) / 2
            scale = np.ptp(xy, axis=0).max() * 1.1
            lens.lens = lens.sensor_width / scale
            lens.shift_x, lens.shift_y = mid / scale
            render(name, 256, 256)
        lens.lens, lens.shift_x, lens.shift_y = old
        for ob in group:
            ob.hide_render = True


if groups:
    assemble()
else:
    job.write_text(json.dumps(records))
