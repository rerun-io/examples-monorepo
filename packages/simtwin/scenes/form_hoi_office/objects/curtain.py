from pathlib import Path
from runpy import run_path

Fixture = run_path(str(Path(__file__).resolve().parents[1] / "_b1.py"))["Fixture"]


def build(params: dict[str, object]) -> dict[str, object]:
    from math import sin, tau

    import bpy

    f = Fixture("woven cotton", 170, 46)
    b = f.box
    b("Drape", (0, -0.405, 1.39), (0.14, 7.15, 2.78), part="root")
    b("Rail", (0, 0, 0.009), (0.16, 7.96, 0.018), f.dark)
    b("Oak pelmet", (0, 0, 2.69), (0.39, 7.96, 0.23), f.mat("Oak", (0.46, 0.305, 0.185)), bevel=0.009)
    for start, end, count, mat in [
        (-3.98, -2.73, 9, f.mat("Sand", (0.59, 0.41, 0.27), 0.92)),
        (-2.73, 3.17, 19, f.mat("Linen", (0.5, 0.48, 0.43), 0.94)),
    ]:
        verts = []
        faces = []
        for i in range(count * 16 + 1):
            t = i * tau / 16
            for j in range(3):
                verts.append(
                    (
                        (0.042 if count == 9 else 0.029) * sin(t + 0.11 * j) + 0.004 * sin(2 * t),
                        start + (end - start) * i / (count * 16),
                        0.005 + 1.31 * j + 0.003 * sin(t),
                    )
                )
            if i:
                k = i * 3
                faces.extend([(k - 3, k, k + 1, k - 2), (k - 2, k + 1, k + 2, k - 1)])
        mesh = bpy.data.meshes.new("Pleats")
        mesh.from_pydata(verts, [], faces)
        mesh.materials.append(mat)
        for poly in mesh.polygons:
            poly.use_smooth = True
        obj = bpy.data.objects.new("Drape", mesh)
        bpy.context.collection.objects.link(obj)
        f.visual.append(obj)
    return f.result
