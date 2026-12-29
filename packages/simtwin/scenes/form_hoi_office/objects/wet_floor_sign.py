from pathlib import Path
from runpy import run_path

Fixture = run_path(str(Path(__file__).resolve().parents[1] / "_b1.py"))["Fixture"]


def build(params: dict[str, object]) -> dict[str, object]:
    from math import cos, sin

    f = Fixture("polypropylene", 910, 1.65)
    b = f.box
    yellow = f.mat("Safety yellow", (0.98, 0.65, 0.005), 0.32)
    a = 0.27
    h = 0.68 * cos(a) + 0.009 * sin(a)
    b("Pivot", (0, 0, h), (0.032, 0.032, 0.28), yellow, rot=(0, 1.570796, 0), wheel=True)
    for i, part in [(-1, "front"), (1, "rear")]:
        angle = i * a

        def point(x: float, t: float, r: float = 0, angle: float = angle) -> tuple:
            return (x, t * sin(angle) + r * cos(angle), h - t * cos(angle) + r * sin(angle))

        b(part, point(0, 0.375), (0.272, 0.018, 0.61), yellow, part, 0.008, (angle, 0, 0))
        for x in (-0.11, 0.11):
            b("Tab", point(x, 0.04), (0.042, 0.005, 0.07), yellow, bevel=0.006, rot=(angle, 0, 0))
        for x, t, length, tilt in [
            (0, 0.39, 0.2, 0),
            (-0.05, 0.304, 0.2, -1.047),
            (0.05, 0.304, 0.2, 1.047),
            (0, 0.316, 0.065, 1.57),
            (0, 0.365, 0.013, 0),
        ]:
            from mathutils import Euler

            rot = (Euler((angle, 0, 0)).to_matrix() @ Euler((0, tilt, 0)).to_matrix()).to_euler()
            b("Caution", point(x, t, i * 0.0095), (length, 0.001, 0.012), f.dark, rot=tuple(rot))
    f.hinge("folding_hinge", "front", "rear", (0, 0, h), (1, 0, 0), (0.0, 0.24), 0.2, 0.8)
    return f.result
