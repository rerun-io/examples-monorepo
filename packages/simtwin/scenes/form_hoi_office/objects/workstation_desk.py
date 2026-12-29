from pathlib import Path
from runpy import run_path

Furniture = run_path(str(Path(__file__).parents[1] / "furniture.py"))["Furniture"]


def build(params: dict[str, object]) -> dict[str, object]:
    f = Furniture(32.0, "laminate_wood_and_steel", 900.0, "Laminate slab with telescoping tubular steel legs.")
    w, d = params.get("width", 1.55), params.get("depth", 0.75)
    f.hull("top_slab", f.box("Desktop", (0, 0, 0.745), (w, d, 0.03), "white", 0.005))
    f.box("Crossbar", (0, 0.11, 0.692), (w - 0.26, 0.055, 0.074), "steel")
    for s, label in [(-1, "left"), (1, "right")]:
        x = s * (w / 2 - 0.13)
        f.hull(
            "leg_" + label,
            f.box("Outer", (x, 0, 0.251), (0.087, 0.105, 0.378), "steel", 0.007),
            f.box("Inner", (x, 0, 0.585), (0.075, 0.093, 0.29), "edge", 0.006),
        )
        f.box("Bracket", (x, 0, 0.718), (0.11, d - 0.16, 0.024), "steel")
        foot = f.box("Sled", (x, 0, 0.043), (0.085, d - 0.09, 0.038), "steel", 0.012)
        f.hull("foot_" + label, foot, *(f.rod("Pad", (x, y, 0), (x, y, 0.024), 0.03) for y in (-d / 2 + 0.095, d / 2 - 0.095)))
    return f.result
