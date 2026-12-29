from math import cos, pi, sin

from _parts import Parts, blue, paper


def build(params):
    p = Parts()
    kind = params["kind"]
    if kind == "dumbbell":
        neoprene = (0.026, 0.047, 0.082)
        height = 0.055 * cos(pi / 6)
        p.rod((0, -0.07, height), (0, 0.07, height), 0.016, neoprene)
        for s in (-1, 1):
            p.rod((0, s * 0.06, height), (0, s * 0.135, height), 0.055, neoprene, n=6)
        from mathutils import Matrix

        for end in p.visual[1:]:
            end.data.transform(Matrix.Rotation(pi / 6, 4, "Z"))
        return p.result(6.804, "iron", 7200.0)
    if kind == "kettle":
        steel = (0.59, 0.6, 0.61)
        p.rod((0, 0, 0), (0, 0, 0.14), 0.107, steel, metal=0.85, top=0.079)
        p.rod((0, 0, 0.14), (0, 0, 0.153), 0.08)
        p.rod((0, 0, 0.153), (0, 0, 0.175), 0.022, solid=False)
        p.rod((0.073, 0, 0.069), (0.147, 0, 0.15), 0.036, steel, metal=0.85, top=0.019)
        arc = [(0.09 * cos(i * pi / 16), 0, 0.12 + 0.115 * sin(i * pi / 16)) for i in range(17)]
        for a, b in zip(arc[:-1], arc[1:], strict=True):
            p.rod(a, b, 0.012, solid=False)
        return p.result(1.1, "stainless", 7900.0)
    if kind == "bowl":
        clay = (0.64, 0.045, 0.018) if params.get("red") else (0.78, 0.22, 0.028)
        p.rod((0, 0, 0), (0, 0, 0.012), 0.071, clay)
        for i in range(32):
            angle = i * pi / 16
            side = p.box((0.101 * cos(angle), 0.101 * sin(angle), 0.053), (0.011, 0.028, 0.115), clay, False)
            side.rotation_euler = (0, 0.6, angle)
            p.parts[0]["objects"].append(side)
        return p.result(0.38, "ceramic", 2300.0)
    if kind != "bottle":
        raise ValueError(kind)
    p.rod((0, 0, 0), (0, 0, 0.19), 0.042, (0.25, 0.72, 0.81), alpha=0.55)
    p.rod((0, 0, 0.19), (0, 0, 0.23), 0.042, paper, top=0.018)
    p.rod((0, 0, 0.23), (0, 0, 0.257), 0.019, blue)
    if params.get("spray"):
        p.box((0.019, 0, 0.268), (0.094, 0.03, 0.025), paper)
    return p.result(0.32, "pet", 1380.0)
