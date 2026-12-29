import rerun as rr
import rerun.blueprint as b

ROOT = "/world/simtwin"


def layout(*, physics_only: bool = False, object_id: str = "blue_trash_can") -> b.Blueprint:
    pins = [f"/world/rig_{i:02}/cam_00/pinhole" for i in range(4)]
    person = ROOT + "/person/**"
    obj = f"{ROOT}/objects/{object_id}"
    tracked_object = obj + "/tracked/**"
    all_bins = obj + "/**"
    # Default cut-away: hide colliders, bare body duplicate, free/assisted physics ghosts,
    # ceiling, and camera-side near walls/curtain so the person and bin stay central and unobstructed.
    # Every wall/ceiling remains a separate entity under /world/simtwin/room/ so Pablo can toggle them.
    cutaway_hide = [
        "- " + ROOT + "/colliders/**",
        "- " + ROOT + "/person/bare/**",
        "- " + obj + "/sim_free/**",
        "- " + obj + "/sim_assisted/**",
        "- " + ROOT + "/room/room_ceiling/**",
        "- " + ROOT + "/room/wall_south/**",
        "- " + ROOT + "/room/wall_west/**",
        "- " + ROOT + "/room/curtain_01/**",
        "- /world/gt/body/**",
        "- /world/gt/floor",
    ]
    cam_hide = [
        "- " + ROOT + "/colliders/**",
        "- " + ROOT + "/person/bare/**",
        "- " + obj + "/sim_free/**",
        "- " + obj + "/sim_assisted/**",
        "- /world/gt/body/**",
        "- /world/gt/floor",
    ]
    cameras = [
        b.Spatial2DView(
            name=name,
            origin=pin,
            contents=[pin + "/**", person, tracked_object, *cam_hide],
            overrides={ROOT + "/person": b.EntityBehavior(visible=False), obj + "/tracked": b.EntityBehavior(visible=False)},
        )
        for name, pin in zip(("front", "back", "left", "right"), pins, strict=True)
    ]

    # High-corner cut-away overview in world frame (OpenCV Y-down: -Y is UP, +Z is north/front-cam forward).
    # Places the eye high above the south-west/curtain side looking straight at the person & bin in the center.
    room_eye = b.archetypes.EyeControls3D(
        position=[-2.6, -2.6, 0.2],
        look_target=[0.1, 0.55, 3.1],
        eye_up=[0.0, -1.0, 0.0],
    )
    physics_eye = b.archetypes.EyeControls3D(
        position=[1.04, 0.80, 2.65],
        look_target=[-0.35, 0.2, 0.76],
        eye_up=[0.0, 0.0, 1.0],
    )

    room_view = b.Spatial3DView(
        name="Room (cut-away)",
        origin="/world",
        contents=[person, tracked_object, *pins, ROOT + "/room/**", *cutaway_hide],
        line_grid=b.archetypes.LineGrid3D(visible=False),
        eye_controls=room_eye,
    )
    if object_id != "blue_trash_can":
        return b.Blueprint(b.Horizontal(room_view, b.Grid(*cameras, grid_columns=2), column_shares=[1, 1]), collapse_panels=True)
    physics_view = b.Spatial3DView(
        name="Physics & Colliders",
        origin=ROOT,
        contents=[
            ROOT + "/colliders/person/**",
            ROOT + "/colliders/blue_trash_can/**",
            all_bins,
            ROOT + "/labels/**",
            ROOT + "/room/**",
            *[item for item in cutaway_hide if "/room/" in item],
            "- " + tracked_object,
            ROOT + "/contacts/**",
        ],
        line_grid=b.archetypes.LineGrid3D(visible=False),
        eye_controls=physics_eye,
        # Tint the 28 convex parts separately so the rim and interior remain visible.
        overrides={
            f"{ROOT}/colliders/blue_trash_can/{i}": rr.Mesh3D.from_fields(albedo_factor=[35, 90 + i * 47 % 125, 255, 180]).visualizer()
            for i in range(28)
        },
    )

    tabs = b.Tabs(room_view, physics_view)
    pos_plot = b.TimeSeriesView(
        name="Bin position error (m)",
        origin=ROOT + "/metrics",
        contents=[ROOT + "/metrics/free_pos_err_m", ROOT + "/metrics/assisted_pos_err_m", ROOT + "/metrics/welded_pos_err_m"],
    )
    rot_plot = b.TimeSeriesView(
        name="Bin angle error (deg)",
        origin=ROOT + "/metrics",
        contents=[ROOT + "/metrics/free_rot_err_deg", ROOT + "/metrics/assisted_rot_err_deg", ROOT + "/metrics/welded_rot_err_deg"],
    )
    if physics_only:
        return b.Blueprint(b.Vertical(physics_view, b.Horizontal(pos_plot, rot_plot), row_shares=[3, 1]), collapse_panels=True)
    return b.Blueprint(
        b.Horizontal(
            b.Vertical(
                tabs,
                b.Horizontal(pos_plot, rot_plot),
                row_shares=[5, 1],
            ),
            b.Grid(*cameras, grid_columns=2),
            column_shares=[1, 1],
        ),
        collapse_panels=True,
    )


def physics_layout() -> b.Blueprint:
    return layout(physics_only=True)
