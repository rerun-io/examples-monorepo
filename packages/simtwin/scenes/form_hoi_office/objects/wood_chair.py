from pathlib import Path
from runpy import run_path

Furniture = run_path(str(Path(__file__).parents[1] / "furniture.py"))["Furniture"]


def build(params: dict[str, object]) -> dict[str, object]:
    f = Furniture(5.5, "bent_plywood_and_steel", 680.0, "Thin hardwood veneer over tubular legs.")
    rows = [
        (-0.215, 0.43, 0.88),
        (-0.205, 0.45, 0.97),
        (-0.18, 0.46, 1),
        (0, 0.453, 1),
        (0.14, 0.455, 0.93),
        (0.18, 0.465, 0.88),
        (0.205, 0.49, 0.84),
        (0.22, 0.535, 0.81),
        (0.23, 0.61, 0.85),
        (0.26, 0.78, 1),
        (0.262, 0.81, 0.98),
        (0.263, 0.82, 0.89),
    ]
    shell = f.panel("Molded plywood", 0.435, rows, 0.016, 0.032, "oak")
    for face in shell.data.polygons:
        face.use_smooth = True
    for name, sections in [("seat", rows[:6]), ("back", rows[5:])]:
        proxy = f.panel(name, 0.435, sections, 0.016, 0.032, "oak")
        f.hull(name, proxy)
        f.result["visual_objects"].remove(proxy)
    for s in (-1, 1):
        f.rod("Seat support", (s * 0.154, -0.15, 0.44), (s * 0.154, 0.15, 0.44), 0.012)
        for t in (-1, 1):
            x, y = s * 0.201, t * 0.203
            f.hull(
                f"leg_{s}_{t}",
                f.rod("Tube", (x, y, 0.013), (s * 0.154, t * 0.15, 0.44), 0.011),
                f.rod("Cap", (x, y, 0), (x, y, 0.016), 0.013, "rubber"),
            )
    return f.result
