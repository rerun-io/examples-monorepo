from pathlib import Path
from runpy import run_path

Fixture = run_path(str(Path(__file__).resolve().parents[1] / "_b1.py"))["Fixture"]


def build(params: dict[str, object]) -> dict[str, object]:
    from math import cos, radians, sin

    f = Fixture("foam core", 72, 1.65, "observed")
    a = radians(8)
    h = 0.64 * cos(a) + 0.01 * sin(a)
    f.box("Presentation board", (0, 0, h), (0.89, 0.02, 1.28), f.white, "root", 0.001, (a, 0, 0))
    return f.result
