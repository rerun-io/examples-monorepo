from math import cos, sin, tau

from _parts import Parts, blue


def build(params):
    p = Parts()
    for i in range(3):
        x, y = 0.56 * cos(i * tau / 3 + tau / 4 - 0.12), 0.56 * sin(i * tau / 3 + tau / 4 - 0.12)
        foot = (x, y, 0.03)
        mid = (x * 0.53, y * 0.53, 0.60)
        p.box((x, y, 0.0005), (0.12, 0.08, 0.001), blue, False)
        p.rod((x, y, 0), foot, 0.021)
        p.rod(foot, mid, 0.010)
        p.rod(mid, (0, 0, 1.16), 0.016)
        p.parts[-2]["objects"].append(p.parts.pop()["objects"][0])
        p.rod((mid[0], mid[1], 0.57), (mid[0], mid[1], 0.63), 0.024, solid=False)
        p.rod(mid, (0, 0, 0.65), 0.009)
    p.rod((0, 0, 0.60), (0, 0, 1.29), 0.022)
    p.rod((0, 0, 1.12), (0, 0, 1.19), 0.055, solid=False)
    p.box((0, 0, 1.32), (0.096, 0.09, 0.08))
    p.box((0, 0, 1.39), (0.24, 0.056, 0.06))
    for x in (-0.092, 0, 0.092):
        p.rod((x, -0.028, 1.39), (x, -0.039, 1.39), 0.019, (0.024, 0.04, 0.06), False, metal=0.8)
    return p.result(3.4, "aluminium", 2700.0)
