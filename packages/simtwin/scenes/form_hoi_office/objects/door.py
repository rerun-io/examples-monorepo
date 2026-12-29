from pathlib import Path
from runpy import run_path

Fixture = run_path(str(Path(__file__).resolve().parents[1] / "_b1.py"))["Fixture"]


def build(params: dict[str, object]) -> dict[str, object]:
    f = Fixture("painted wood", 580, 54)
    b = f.box
    for i, x in enumerate((-0.597, -0.345, 0.597)):
        b(f"Jamb{i}", (x, 0.04, 1.05), (0.044, 0.14, 2.1), f.white, "frame", 0.004)
    b("Header", (0, 0.04, 2.125), (1.236, 0.14, 0.05), f.white, "frame", 0.004)
    glass = f.mat("Glass", (0.38, 0.54, 0.55), 0.08)
    glass.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.35
    b("Sidelight", (-0.471, 0.04, 1.05), (0.208, 0.012, 2.1), glass, "frame")
    b("Leaf", (0.126, 0, 1.052), (0.884, 0.04, 2.084), f.white, "door_panel", 0.004)
    b("Rosette", (-0.24, -0.032, 1), (0.06, 0.024, 0.06), f.metal, bevel=0.011)
    b("Lever", (-0.18, -0.055, 1), (0.15, 0.023, 0.024), f.metal, bevel=0.009)
    f.hinge("hinge", "frame", "door_panel", (0.568, -0.02, 1), (0, 0, 1), (0.0, 1.57), 2.0, 1.5)
    return f.result
