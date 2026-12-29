from pathlib import Path
from runpy import run_path

Fixture = run_path(str(Path(__file__).resolve().parents[1] / "_b1.py"))["Fixture"]


def build(params: dict[str, object]) -> dict[str, object]:
    from math import pi

    f = Fixture("enamelled steel", 350, 32)
    b = f.box
    b("Surround", (0, 0, 1.065), (1.016, 0.068, 1.19), f.dark, "frame", 0.033)
    b("Enamel", (0, -0.026, 1.065), (0.989, 0.03, 1.161), f.mat("Enamel", (0.745, 0.805, 0.765), 0.49), bevel=0.014)
    b("Modesty", (0, 0, 0.33), (0.936, 0.038, 0.28), f.dark, "frame", 0.008)
    for i in (-1, 1):
        x = 0.485 * i
        b(f"Post{i}", (x, 0, 0.302), (0.04, 0.044, 0.336), f.dark, "frame", 0.004)
        b(f"Foot{i}", (x, 0, 0.114), (0.047, 0.54, 0.04), f.dark, "frame", 0.008)
        for j in (-1, 1):
            name = f"caster{i}_{j}"
            pos = (x, 0.226 * j, 0.044)
            b(name, pos, (0.088, 0.088, 0.035), f.dark, name if j < 0 else "frame", 0.004, (0, pi / 2, 0), True)
            b("Axle", pos, (0.033, 0.033, 0.048), f.metal, rot=(0, pi / 2, 0), wheel=True)
            b("Fork", (x, 0.226 * j, 0.091), (0.024, 0.024, 0.022), f.dark)
            if j < 0:
                f.hinge("roll" + str(i), "frame", name, pos, (1, 0, 0), (-100.0, 100.0), 0.01, 0.02)
    b("Tray", (-0.247, -0.076, 0.49), (0.42, 0.097, 0.015), f.metal, bevel=0.004)
    for i, col in enumerate(((0.65, 0.03, 0.01), (0.02, 0.12, 0.55), (0.01, 0.29, 0.09), (0.01, 0.01, 0.01))):
        x = -0.39 + i * 0.076
        b("Marker", (x, -0.073, 0.55), (0.021, 0.021, 0.105), f.white, wheel=True)
        b("Cap", (x, -0.073, 0.615), (0.022, 0.022, 0.025), f.mat("Ink", col), wheel=True)
    return f.result
