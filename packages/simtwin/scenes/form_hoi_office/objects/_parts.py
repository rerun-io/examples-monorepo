import bpy
from mathutils import Vector

black = (0.012, 0.014, 0.018)
blue = (0.015, 0.095, 0.65)
paper = (0.91, 0.88, 0.81)


class Parts:
    def __init__(self):
        self.visual = []
        self.parts = []
        self.materials = {}

    def finish(self, color, solid, rough, metal, alpha):
        obj = bpy.context.object
        key = color, rough, metal, alpha
        if key not in self.materials:
            mat = bpy.data.materials.new("Finish")
            if not mat.use_nodes:
                mat.use_nodes = True
            shader = mat.node_tree.nodes["Principled BSDF"].inputs
            shader["Base Color"].default_value = (*color, 1)
            shader["Metallic"].default_value = metal
            shader["Roughness"].default_value = rough
            shader["Alpha"].default_value = alpha
            mat.diffuse_color = (*color, alpha)
            self.materials[key] = mat
        obj.data.materials.append(self.materials[key])
        self.visual.append(obj)
        if solid:
            name = f"solid_{len(self.parts)}"
            self.parts.append(dict(name=name, part_name=name, objects=[obj]))
        return obj

    def box(self, p, size, color=black, solid=True, rough=0.6):
        bpy.ops.mesh.primitive_cube_add(size=1, location=p)
        bpy.context.object.scale = size
        return self.finish(color, solid, rough, 0, 1)

    def rod(self, a, b, r, color=black, solid=True, n=24, metal=0, alpha=1, top=None):
        d = Vector(b) - Vector(a)
        bpy.ops.mesh.primitive_cone_add(
            vertices=n,
            radius1=r,
            radius2=r if top is None else top,
            depth=d.length,
            location=Vector(a) + d / 2,
            rotation=d.to_track_quat("Z", "Y").to_euler(),
        )
        return self.finish(color, solid, 0.32 if metal else 0.53, metal, alpha)

    def result(self, mass, name, density):
        return dict(
            visual_objects=self.visual,
            collider_parts=self.parts,
            joints=[],
            mass_kg=mass,
            surface_origin="mixed",
            material=dict(
                substance=name, density_kg_m3=density, friction_sliding=0.55, reason="Nominal constituent density and estimated assembled mass"
            ),
        )
