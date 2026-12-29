from _parts import Parts


def build(params):
    p = Parts()
    w, d, h = params.get("size", (0.58, 0.45, 0.38))
    # Clean front plate samples at (86,226), (139,214), (105,268), (163,260)
    # in a 600 x 450 preview. Normalize linear reflectance for scene lighting.
    rgb = {
        "cardboard_box_01": (85, 71, 46),
        "cardboard_box_02": (102, 84, 54),
        "cardboard_box_03": (85, 72, 45),
        "cardboard_box_04": (86, 77, 54),
    }.get(params.get("object_id"), (85, 71, 46))
    kraft = tuple(0.34 * (channel / 85) ** 2.2 for channel in rgb)
    tape = tuple(channel * 1.12 for channel in kraft)
    p.box((0, 0, 0.005), (w, d, 0.01), kraft)
    for sign in (-1, 1):
        p.box((sign * (w - 0.01) / 2, 0, h / 2), (0.01, d, h), kraft)
        p.box((0, sign * (d - 0.01) / 2, h / 2), (w - 0.02, 0.01, h), kraft)
        if params.get("open_top"):
            p.box((sign * (w / 2 + 0.053), 0, h + 0.053), (0.15, d, 0.007), kraft).rotation_euler.y = -sign * 0.785
            p.box((0, sign * (d / 2 + 0.053), h + 0.053), (w, 0.15, 0.007), kraft).rotation_euler.x = sign * 0.785
    if not params.get("open_top"):
        p.box((0, 0, h - 0.005), (w, d, 0.01), kraft)
        p.box((0, 0, h + 0.001), (w, 0.06, 0.002), tape, False, 0.25)
    p.box((0, -d / 2 - 0.001, h * 0.78), (0.06, 0.002, h * 0.44), tape, False)
    return p.result(0.85, "cardboard", 220.0)
