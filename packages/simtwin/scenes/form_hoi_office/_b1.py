"""Shared metre-scale mesh primitives for the office fixtures."""

import bpy


class Fixture:
    def __init__(self, substance: str, density: float, mass: float, origin: str = "mixed") -> None:
        self.visual = []
        self.parts = []
        self.joints = []
        self.result = dict(
            visual_objects=self.visual,
            collider_parts=self.parts,
            joints=self.joints,
            material=dict(substance=substance, density_kg_m3=density, friction_sliding=0.75, reason="Effective bulk properties of " + substance),
            mass_kg=mass,
            surface_origin=origin,
        )
        self.white = self.mat("Ivory", (0.79, 0.79, 0.74))
        self.dark = self.mat("Graphite", (0.026, 0.029, 0.033))
        self.metal = self.mat("Satin aluminium", (0.38, 0.4, 0.41), 0.3, 0.8)

    def mat(self, name: str, color: tuple, rough: float = 0.55, metal: float = 0) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        if not mat.use_nodes:
            mat.use_nodes = True
        mat.diffuse_color = (*color, 1)
        inputs = mat.node_tree.nodes["Principled BSDF"].inputs
        inputs["Base Color"].default_value = mat.diffuse_color
        inputs["Roughness"].default_value = rough
        inputs["Metallic"].default_value = metal
        return mat

    def box(
        self, name: str, pos: tuple, size: tuple, mat=None, part: str = "", bevel: float = 0, rot: tuple = (0, 0, 0), wheel: bool = False
    ) -> bpy.types.Object:
        if wheel:
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, location=pos)
        else:
            bpy.ops.mesh.primitive_cube_add(location=pos)
        obj = bpy.context.object
        obj.name = name
        obj.dimensions = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.rotation_euler = rot
        if part:
            hull = obj.copy() if mat else obj
            if mat:
                bpy.context.collection.objects.link(hull)
            hull.name = "collision_" + name
            self.parts.append(dict(name=name, part_name=part, objects=[hull]))
        if mat:
            self.visual.append(obj)
            obj.data.materials.append(mat)
            if bevel:
                mod = obj.modifiers.new("Edge radius", "BEVEL")
                mod.width = bevel
                mod.segments = 4
        return obj

    def hinge(self, name: str, parent: str, child: str, anchor: tuple, axis: tuple, limits: tuple, damping: float, friction: float) -> None:
        self.joints.append(
            dict(
                name=name,
                kind="hinge",
                parent_part=parent,
                child_part=child,
                anchor_m=anchor,
                axis=axis,
                range_min=limits[0],
                range_max=limits[1],
                initial_value=0.0,
                damping=damping,
                frictionloss=friction,
            )
        )
