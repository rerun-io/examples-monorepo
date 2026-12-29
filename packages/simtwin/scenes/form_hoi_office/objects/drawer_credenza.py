from pathlib import Path
from runpy import run_path

Furniture = run_path(str(Path(__file__).parents[1] / "furniture.py"))["Furniture"]


def build(params: dict[str, object]) -> dict[str, object]:
    f = Furniture(24.0, "painted_steel", 780.0, "Folded sheet steel with hollow drawer volumes.", "cabinet")
    for s in (-1, 1):
        x = s * 0.216
        f.hull("side_" + str(s), f.box("Side", (x, 0, 0.39), (0.018, 0.55, 0.624)))
        for t in (-1, 1):
            y = t * 0.217
            f.hull(f"wheel_{s}_{t}", f.rod("Wheel", (s * 0.19 - 0.014, y, 0.03), (s * 0.19 + 0.014, y, 0.03), 0.03))
    f.hull("back", f.box("Back", (0, 0.266, 0.39), (0.414, 0.018, 0.624)))
    for name, z in [("lid", 0.711), ("floor", 0.069)]:
        f.hull(name, f.box(name, (0, 0, z), (0.45, 0.55, 0.018)))
    for name, z, h in [("drawer_top", 0.618, 0.16), ("drawer_mid", 0.454, 0.16), ("drawer_bot", 0.226, 0.288)]:
        f.part = name
        f.joints.append(
            dict(
                name=name,
                kind="slide",
                parent_part="cabinet",
                child_part=name,
                axis=(0.0, -1.0, 0.0),
                anchor_m=(0.0, 0.0, z),
                range_min=0.0,
                range_max=0.32,
                initial_value=0.0,
                damping=3.0,
                frictionloss=2.0,
            )
        )
        pull = z + h / 2 - 0.05
        pieces = [f.box("Tray", (0, -0.004, z), (0.402, 0.51, h - 0.008), "edge"), f.box("Front", (0, -0.268, z), (0.406, 0.018, h), "white", 0.003)]
        f.hull(name, *pieces)
        f.box("Inset", (0, -0.278, pull), (0.166, 0.002, 0.034), "steel", 0.001)
        f.box("Lip", (0, -0.283, pull + 0.012), (0.17, 0.012, 0.009), "chrome")
    return f.result
