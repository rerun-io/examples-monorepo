"""Local metre-scale primitives shared by the B2 object programs."""

import bpy
from mathutils import Vector

PALETTE = {
    "white": (0.77, 0.77, 0.74, 0, 0.38),
    "steel": (0.38, 0.40, 0.42, 0.6, 0.32),
    "chrome": (0.65, 0.68, 0.71, 0.85, 0.23),
    "black": (0.012, 0.014, 0.017, 0, 0.55),
    "rubber": (0.025, 0.026, 0.03, 0, 0.75),
    "fabric": (0.022, 0.023, 0.028, 0, 0.94),
    "mesh": (0.014, 0.015, 0.019, 0, 0.82),
    "oak": (0.31, 0.126, 0.045, 0, 0.39),
    "edge": (0.52, 0.53, 0.51, 0.1, 0.46),
}


class Furniture:
    def __init__(self, mass: float, substance: str, density: float, reason: str, part: str = "root") -> None:
        self.part = part
        self.materials = {}
        self.visual = []
        self.parts = []
        self.joints = []
        self.result = dict(
            visual_objects=self.visual,
            collider_parts=self.parts,
            joints=self.joints,
            mass_kg=mass,
            surface_origin="mixed",
            material=dict(substance=substance, density_kg_m3=density, friction_sliding=0.55, reason=reason),
        )

    def finish(self, name: str, color: str, bevel: float = 0) -> bpy.types.Object:
        obj = bpy.context.object
        obj.name = name
        obj["part_name"] = self.part
        if color not in self.materials:
            r, g, b, metal, rough = PALETTE[color]
            mat = bpy.data.materials.new(color)
            if not mat.use_nodes:
                mat.use_nodes = True
            inputs = mat.node_tree.nodes["Principled BSDF"].inputs
            inputs["Base Color"].default_value = (r, g, b, 1)
            inputs["Metallic"].default_value = metal
            inputs["Roughness"].default_value = rough
            if color == "mesh":
                inputs["Alpha"].default_value = 0.69
            self.materials[color] = mat
        obj.data.materials.append(self.materials[color])
        if bevel:
            mod = obj.modifiers.new("Radius", "BEVEL")
            mod.width = bevel
            mod.segments = 4
            mod.harden_normals = True
            bpy.ops.object.modifier_apply(modifier=mod.name)
        self.visual.append(obj)
        return obj

    def hull(self, name: str, *objects: bpy.types.Object) -> None:
        self.parts.append(dict(name=name, part_name=self.part, objects=list(objects)))

    def box(self, name: str, pos: tuple, size: tuple, color: str = "white", radius: float = 0.002) -> bpy.types.Object:
        bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
        bpy.context.object.scale = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        return self.finish(name, color, radius)

    def rod(self, name: str, start: tuple, end: tuple, r: float, color: str = "black") -> bpy.types.Object:
        a, b = Vector(start), Vector(end)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r, depth=(b - a).length, location=(a + b) / 2)
        obj = self.finish(name, color, min(0.002, r * 0.2))
        obj.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        return obj

    def panel(self, name: str, width: float, rows: list[tuple], thickness: float, bow: float, color: str) -> bpy.types.Object:
        """Loft a curved back from (depth, height, width factor) sections."""
        vertices = []
        faces = []
        for j, (y, z, scale) in enumerate(rows):
            for i in range(25):
                u = i / 12 - 1
                vertices.append((width * scale * u / 2, y - bow * u * u, z))
                k = j * 25 + i
                if i and j:
                    faces.append((k - 26, k - 25, k, k - 1))
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mod = obj.modifiers.new("Shell", "SOLIDIFY")
        mod.thickness = thickness
        mod.offset = 0
        bpy.ops.object.modifier_apply(modifier=mod.name)
        return self.finish(name, color, thickness * 0.28)
