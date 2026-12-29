from math import cos, sin

from _parts import Parts, paper


def build(params):
    p = Parts()
    kind = params["kind"]
    if kind == "plant":
        p.rod((0, 0, 0), (0, 0, 0.12), 0.057, paper, top=0.075)
        for i in range(16):
            p.rod((0, 0, 0.11), (0.105 * cos(i * 2.4), 0.105 * sin(i * 2.4), 0.19 + 0.009 * i), 0.021, (0.038, 0.14, 0.032), False, top=0.001)
        return p.result(0.62, "ceramic", 1800.0)
    if kind == "floor_box":
        p.box((0, 0, 0.047), (0.52, 0.37, 0.094), (0.39, 0.22, 0.09))
        p.box((0, 0, 0.108), (0.32, 0.055, 0.028), paper)
        return p.result(0.72, "cardboard", 220.0)
    if kind == "small_bin":
        p.box((0, 0, 0.01), (0.26, 0.24, 0.02), paper)
        for i in (-1, 1):
            p.box((i * 0.125, 0, 0.139), (0.01, 0.24, 0.25), paper)
            p.box((0, i * 0.115, 0.139), (0.24, 0.01, 0.25), paper)
        return p.result(0.36, "polypropylene", 910.0)
    if kind == "backpack":
        fabric = (0.084, 0.087, 0.029)
        p.box((0, 0, 0.212), (0.32, 0.19, 0.424), fabric)
        p.box((0, -0.103, 0.123), (0.27, 0.085, 0.23), fabric)
        p.rod((-0.11, 0, 0.415), (0.11, 0, 0.415), 0.017, solid=False)
    elif kind == "chair_jacket":
        fabric = (0.008, 0.014, 0.031)
        p.box((0, 0.25, 1.078), (0.52, 0.175, 0.05), fabric)
        # The crown bears on the chair rim. Loose sleeves and folds are visual only.
        for i in range(-3, 4):
            p.rod((i * 0.061, 0.341, 1.038), (i * 0.071, 0.36, 0.72 + 0.022 * cos(3 * i)), 0.026, fabric, False, top=0.015)
        p.box((0, 0.327, 0.884), (0.50, 0.064, 0.40), fabric, False)
        p.box((0, 0.146, 0.945), (0.48, 0.064, 0.24), fabric, False)
        for i in (-1, 1):
            p.rod((i * 0.244, 0.25, 1.04), (i * 0.298, 0.285, 0.62), 0.072, fabric, False, top=0.046)
    else:
        raise ValueError(kind)
    for ob in p.visual:
        if len(ob.data.vertices) == 8:
            import bpy

            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.select_all(action="DESELECT")
            ob.select_set(True)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            mod = ob.modifiers.new("Rounded seams", "BEVEL")
            mod.width = 0.05
            mod.segments = 5
    return p.result(0.92, "canvas", 460.0)
