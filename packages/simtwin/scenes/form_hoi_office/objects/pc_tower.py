from _parts import Parts


def build(params):
    p = Parts()
    p.box((0, 0, 0.28), (0.25, 0.46, 0.56))
    p.box((0, -0.237, 0.28), (0.218, 0.014, 0.52), (0.032, 0.033, 0.036), False)
    for i in range(52):
        p.box((0, -0.245, 0.03 + i * 0.0097), (0.20, 0.003, 0.005), solid=False)
    return p.result(12.0, "steel", 7800.0)
