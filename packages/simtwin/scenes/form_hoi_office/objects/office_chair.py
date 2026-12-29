from math import cos, sin, tau
from pathlib import Path
from runpy import run_path

Furniture = run_path(str(Path(__file__).parents[1] / "furniture.py"))["Furniture"]


def build(params: dict[str, object]) -> dict[str, object]:
    f = Furniture(15.0, "aluminium_and_fabric", 650.0, "Cast aluminium spider with foam seat and mesh.", "base")
    f.hull("column", f.rod("Gas lift", (0, 0, 0.082), (0, 0, 0.335), 0.041))
    for i in range(5):
        a = tau * i / 5
        x, y = 0.315 * cos(a), 0.315 * sin(a)
        spoke = f.box("Spoke", (x / 2, y / 2, 0.113), (0.32, 0.044, 0.028), "chrome", 0.009)
        spoke.rotation_euler = (0, 0.14, a)
        f.hull(f"spoke_{i}", spoke)
        wheels = [f.rod("Fork", (x, y, 0.033), (x, y, 0.08), 0.017)]
        for s in (-1, 1):
            wheels.append(f.rod("Caster", *((x - s * t * sin(a), y + s * t * cos(a), 0.031) for t in (0.006, 0.024)), 0.031, "rubber"))
        f.hull(f"caster_{i}", *wheels)
    f.part = "upper_seat"
    f.joints.append(
        dict(
            name="swivel",
            kind="hinge",
            parent_part="base",
            child_part=f.part,
            axis=(0.0, 0.0, 1.0),
            anchor_m=(0.0, 0.0, 0.42),
            range_min=-3.14159,
            range_max=3.14159,
            initial_value=0.0,
            damping=0.5,
            frictionloss=0.3,
        )
    )
    f.hull("tilt", f.rod("Piston", (0, 0, 0.343), (0, 0, 0.385), 0.028, "chrome"), f.box("Tilt", (0, 0, 0.395), (0.24, 0.29, 0.054), "black", 0.018))
    seat = f.box("Cushion", (0, -0.023, 0.454), (0.50, 0.48, 0.084), "fabric", 0.04)
    for v in seat.data.vertices:
        v.co.z += 0.022 * (v.co.x / 0.25) ** 2 - 0.024 * (min(0, v.co.y) / 0.24) ** 4
    f.hull("seat", seat)
    rows = [(0.26, 0.482, 0.81), (0.225, 0.59, 0.95), (0.216, 0.69, 0.94), (0.262, 0.92, 0.99), (0.276, 1.04, 1)]
    back = f.panel("Mesh", 0.47, rows, 0.006, 0.045, "mesh")
    frame = [back]
    for u in (-1, -0.45, 0.45, 1):
        points = [(0.235 * u * k, y - 0.045 * u * u, z) for y, z, k in rows]
        for a, b in zip(points, points[1:], strict=False):
            frame.append(f.rod("Binding", a, b, 0.011 if abs(u) == 1 else 0.004))
    for y, z, k in (rows[0], rows[-1]):
        for j in range(-6, 6):
            frame.append(f.rod("Rim", *((0.235 * k * u, y - 0.045 * u * u, z) for u in (j / 6, (j + 1) / 6)), 0.011))
    f.hull("back", *frame)
    f.hull("spine", f.rod("Spine", (0, 0.11, 0.39), (0, 0.285, 0.443), 0.026, "chrome"))
    for s in (-1, 1):
        x = s * 0.27
        f.hull(
            f"y_{s}",
            f.rod("Y branch", (0, 0.285, 0.443), (s * 0.216, 0.214, 0.531), 0.018, "chrome"),
            f.rod("Upright", (s * 0.216, 0.214, 0.531), (s * 0.225, 0.178, 0.719), 0.014, "chrome"),
        )
        f.hull(
            f"arm_{s}",
            f.rod("Bracket", (s * 0.09, 0, 0.39), (x, 0, 0.43), 0.019, "steel"),
            f.box("Post", (x, 0, 0.541), (0.036, 0.063, 0.233), "black", 0.01),
        )
        f.hull(f"pad_{s}", f.box("Arm pad", (x, -0.023, 0.67), (0.078, 0.256, 0.036), "rubber", 0.017))
    return f.result
