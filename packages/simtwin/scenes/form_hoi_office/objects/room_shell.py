from pathlib import Path
from runpy import run_path

Fixture = run_path(str(Path(__file__).resolve().parents[1] / "_b1.py"))["Fixture"]


def build(params: dict[str, object]) -> dict[str, object]:
    part = params["part"]
    x, y, z = 0.737098, 0.114983, 2.804
    w, d = 8.794319, 7.988176
    if part == "floor":
        f = Fixture("carpet", 520, 1450, "observed")
        mat = f.mat("Ribbed carpet", (0.08, 0.081, 0.075), 0.96)
        f.box("Carpet", (x, y, -0.02), (w, d, 0.04), mat, "floor")
    elif part == "ceiling":
        f = Fixture("acoustic tile", 260, 790)
        b = f.box
        b("Tiles", (x, y, z + 0.025), (w, d, 0.05), f.mat("Acoustic tile", (0.243, 0.244, 0.23)), "ceiling")
        for i in range(1, 14):
            b("Runner", (x + w * (i / 14 - 0.5), y, z - 0.002), (0.014, d, 0.004), f.metal)
        for j in range(1, 13):
            b("T bar", (x, y + d * (j / 13 - 0.5), z - 0.002), (w, 0.014, 0.004), f.metal)
        led = f.mat("LED", (0.95, 0.98, 1))
        inputs = led.node_tree.nodes["Principled BSDF"].inputs
        inputs["Emission Color"].default_value = (0.95, 0.98, 1, 1)
        inputs["Emission Strength"].default_value = 8.15
        # The diffuser limits direct glare while the troffer lights the room.
        tree = led.node_tree
        path = tree.nodes.new("ShaderNodeLightPath")
        strength = tree.nodes.new("ShaderNodeMath")
        strength.operation = "MULTIPLY_ADD"
        strength.inputs[1].default_value = -5.86
        strength.inputs[2].default_value = 8.15
        tree.links.new(path.outputs["Is Camera Ray"], strength.inputs[0])
        tree.links.new(strength.outputs[0], inputs["Emission Strength"])
        # Staggered 2 x 4 ft panels measured in the room frame.
        # Panel centers and spans fitted to the back-projected bright edges.
        for px, py, width, length in [
            (-0.5975, -2.295, 0.595, 1.19),
            (1.5675, -2.3025, 0.585, 1.145),
            (3.2775, -2.32, 0.605, 1.17),
            (4.28, -2.315, 0.61, 1.19),
            (-1.205, -1.1, 0.6, 1.2),
            (0.9375, -1.0975, 0.605, 1.185),
            (2.7325, -1.1225, 0.585, 1.185),
            (-0.585, 0.11, 0.6, 1.18),
            (1.51, 0.0975, 0.59, 1.205),
            (3.285, 0.15, 0.61, 1.21),
            (4.3075, 0.11, 0.635, 1.2),
            (-1.1875, 1.3425, 0.585, 1.205),
            (0.9275, 1.3125, 0.585, 1.175),
            (2.6925, 1.3425, 0.575, 1.145),
            (-0.575, 2.56, 0.59, 1.19),
            (1.55, 2.5175, 0.59, 1.205),
            (3.3325, 2.5, 0.615, 1.19),
            (4.3225, 2.57, 0.605, 1.18),
        ]:
            b("LED panel", (px, py, z - 0.003), (width, length, 0.004), led, bevel=0.006)
        b("Access point", (x, y, z - 0.035), (0.24, 0.24, 0.06), f.white, bevel=0.025)
    else:
        f = Fixture("partition", 440, 1040, "inferred" if part == "wall_west" else "observed")
        paint = f.mat("Eggshell", (0.68, 0.68, 0.645))
        b = f.box
        if part in ("wall_north", "wall_south"):
            north = part == "wall_north"
            edge = 4.109071 if north else -3.879105
            sign = 1 if north else -1
            spans = [(-3.660061, 3.63), (4.87, 5.134258)] if north else [(-3.660061, 5.134258)]
            for i, (lo, hi) in enumerate(spans):
                b(f"Wall{i}", ((lo + hi) / 2, edge + sign * 0.06, z / 2), (hi - lo, 0.12, z), paint, "wall")
                b("Skirting", ((lo + hi) / 2, edge - sign * 0.005, 0.05), (hi - lo, 0.01, 0.1), f.dark)
            if north:
                b("Lintel", (4.25, edge + 0.06, (z + 2.15) / 2), (1.24, 0.12, z - 2.15), paint, "wall")
        elif part in ("wall_east", "wall_west"):
            east = part == "wall_east"
            edge = 5.134258 if east else -3.660061
            sign = 1 if east else -1
            b(
                "Partition",
                (edge + sign * 0.06, y, z / 2),
                (0.12, d, z),
                paint if east else f.mat("Frosted glass", (0.51, 0.63, 0.68), 0.14),
                "wall",
            )
            b("Skirting", (edge - sign * 0.005, y, 0.05), (0.01, d, 0.1), f.dark)
            if not east:
                glass = f.mat("Daylight", (0.78, 0.91, 1.0))
                inputs = glass.node_tree.nodes["Principled BSDF"].inputs
                inputs["Emission Color"].default_value = (0.72, 0.92, 1, 1)
                inputs["Emission Strength"].default_value = 7.0
                b("Window", (edge + 0.105, 3.66, 1.33), (0.21, 0.87, 2.46), glass)
            if east:
                b("Soffit", (edge - 0.19, y, z - 0.135), (0.38, d, 0.27), paint, "wall")
        else:
            raise ValueError(part)
    return f.result
