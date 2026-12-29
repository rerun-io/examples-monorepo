from pathlib import Path
from runpy import run_path

Furniture = run_path(str(Path(__file__).parents[1] / "furniture.py"))["Furniture"]


def build(params: dict[str, object]) -> dict[str, object]:
    f = Furniture(22.0, "laminate_wood_and_steel", 720.0, "Particleboard core with hollow steel frame.")
    w, d = params.get("width", 1.6), params.get("depth", 0.72)
    f.hull("top_slab", f.box("Laminate", (0, 0, 0.735), (w, d, 0.03), "white", 0.004))
    for s in (-1, 1):
        x = s * (w / 2 - 0.064)
        f.box("End rail", (x, 0, 0.691), (0.033, d - 0.15, 0.058), "steel")
        f.box("Apron", (0, s * (d / 2 - 0.061), 0.691), (w - 0.17, 0.033, 0.058), "steel")
        for t in (-1, 1):
            y = t * (d / 2 - 0.061)
            name = "leg_" + ("f" if t < 0 else "b") + ("l" if s < 0 else "r")
            f.hull(name, f.box(name, (x, y, 0.369), (0.042, 0.042, 0.702), "steel"), f.rod("Leveler", (x, y, 0), (x, y, 0.018), 0.021))
    return f.result
