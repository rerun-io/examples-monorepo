"""rerun-canonical's lens extension honours Rerun's data rules and finds the right camera, on a synthetic scene.

One recording, no NAS data: an equidistant lens (``kannala_brandt`` without distortion, f = 50 px) whose 180-degree image
circle (radius 78.5 px) lies inside its 200 x 200 sensor, at the world origin looking along +z (RDF). Each view checks
one rule against pixels whose place the lens formula gives (u = c + f theta, in Rerun's pixel-centre convention):

- a short colour batch repeats its *last* value (Rerun's clamping), and a blueprint colour override wins;
- a radius logged in metres is drawn through the lens (a 5 cm ball is larger than a 1 UI-point dot);
- a visible time range draws every point in it, not only the latest;
- a plain pinhole below an entity that logs a lens does not borrow that lens;
- a view attached to the camera through an explicit ``child_frame`` finds the camera's lens;
- the frustum is the lens's image circle (no rectangle edge unprojects), and follows an ``image_plane_distance`` override.
"""

import io
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Float64, Int64, UInt8
from PIL import Image

from canonical_viewer.pixels import capture, spawn_viewer

pytestmark = pytest.mark.golden

SIZE = 200
F = 50.0
C = 99.5
"""Calibration principal point (pixel centres at integers): the image centre, (100, 100) in Rerun coordinates."""
MODEL = "simplecv.components.DistortionModel"
COEFFICIENTS = "simplecv.components.DistortionCoefficients"
RED, BLUE, GREEN, WHITE = (255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 255)
SHORT = "/world/short"
SIZED = "/world/sized"
OVERRIDDEN = "/world/overridden"
TRAIL = "/world/trail"
WIDE = "/world/wide"


def lens_batches(model: str, coefficients: list[float]) -> list[rr.DescribedComponentBatch]:
    values: list[rr.AnyBatchValue] = [
        rr.AnyBatchValue(rr.ComponentDescriptor(MODEL, component_type=MODEL), pa.array([model])),
        rr.AnyBatchValue(rr.ComponentDescriptor(COEFFICIENTS, component_type=COEFFICIENTS), pa.array([coefficients], type=pa.list_(pa.float32()))),
    ]
    return [rr.DescribedComponentBatch(value, value.component_descriptor()) for value in values]


def black_png() -> bytes:
    data = io.BytesIO()
    Image.new("L", (SIZE, SIZE)).save(data, format="PNG")
    return data.getvalue()


def pixel(point: tuple[float, float, float]) -> Float64[np.ndarray, "2"]:
    """The equidistant lens's Rerun image position of a camera-frame point."""
    x, y, z = point
    r: float = math.hypot(x, y)
    theta: float = math.atan2(r, z)
    return np.array([C + 0.5 + F * theta * x / r, C + 0.5 + F * theta * y / r]) if r > 0 else np.array([C + 0.5, C + 0.5])


def to_view(uv: Float64[np.ndarray, "2"], shape: tuple[int, ...]) -> Float64[np.ndarray, "2"]:
    """Image pixels to view pixels: the view fits the image, centred, aspect kept."""
    height, width = shape[:2]
    scale: float = min(width, height) / SIZE
    return uv * scale + [(width - SIZE * scale) / 2.0, (height - SIZE * scale) / 2.0]


def colour_near(pixels: UInt8[np.ndarray, "h w 3"], uv: Float64[np.ndarray, "2"], radius: int = 6) -> tuple[int, int, int]:
    """The brightest colour within ``radius`` view pixels of an image position."""
    x, y = (int(round(c)) for c in to_view(uv, pixels.shape))
    patch: UInt8[np.ndarray, "k 3"] = pixels[max(y - radius, 0) : y + radius + 1, max(x - radius, 0) : x + radius + 1].reshape(-1, 3)
    brightest = patch[patch.astype(int).sum(axis=1).argmax()]
    return int(brightest[0]), int(brightest[1]), int(brightest[2])


def lit(pixels: UInt8[np.ndarray, "h w 3"]) -> Bool[np.ndarray, "h w"]:
    return pixels.max(axis=2) > 60


def lit_near(pixels: UInt8[np.ndarray, "h w 3"], uv: Float64[np.ndarray, "2"], radius: int) -> int:
    x, y = (int(round(c)) for c in to_view(uv, pixels.shape))
    return int(lit(pixels)[max(y - radius, 0) : y + radius + 1, max(x - radius, 0) : x + radius + 1].sum())


def write_scene(path: Path, blueprint: rrb.Blueprint) -> None:
    rec = rr.RecordingStream("lens-synthetic", recording_id="lens-synthetic")
    rec.save(path)
    pinhole = rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE, camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=1.0)
    # The lens camera, and its image (black: views fit it, and the lens drawings must stay above it).
    rec.log("/world/cam", pinhole, static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/cam/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    # Lens components on an entity without a Pinhole, above a plain camera: that camera has no lens.
    rec.log("/world/rig", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/rig/plain", pinhole, static=True)
    rec.log("/world/rig/plain/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    # A camera whose 2D space is the named frame "lens_cam", and an image attached to it from elsewhere in the tree.
    rec.log("/world/framed", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE, child_frame="lens_cam"), static=True)
    rec.log("/world/framed", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/elsewhere/image", rr.CoordinateFrame("lens_cam"), static=True)
    rec.log("/elsewhere/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)

    rec.log(SHORT, rr.Points3D([[-0.3, 0.0, 1.0], [0.0, 0.0, 1.0], [0.3, 0.0, 1.0]], colors=[RED, BLUE], radii=[-3.0]), static=True)
    rec.log(SIZED, rr.Points3D([[0.0, 0.4, 1.0], [0.0, -0.4, 1.0]], radii=[0.05, -1.0], colors=[WHITE]), static=True)
    rec.log(OVERRIDDEN, rr.Points3D([[0.4, 0.4, 1.0]], colors=[WHITE], radii=[-3.0]), static=True)
    # 56 degrees off the axis: the lens and a plain pinhole put it 26 px apart.
    rec.log(WIDE, rr.Points3D([[1.5, 0.0, 1.0]], colors=[WHITE], radii=[-3.0]), static=True)
    for frame, x in enumerate([-0.5, -0.4, -0.3], start=1):
        rec.set_time("frame", sequence=frame)
        rec.log(TRAIL, rr.Points3D([[x, 0.4, 1.0]], colors=[WHITE], radii=[-3.0]))
    rec.send_blueprint(blueprint)
    rec.flush()


def test_the_lens_extension_follows_rerun_data_rules_and_finds_its_camera(canonical_viewer: Path, tmp_path: Path) -> None:
    # Stock Points3D: in a lens camera's 2D view the renderer draws it through the lens.
    lens = rrb.Visualizer("Points3D")
    bounds = rrb.VisualBounds2D(x_range=[0.0, float(SIZE)], y_range=[0.0, float(SIZE)])
    everything = rrb.VisibleTimeRange("frame", start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.cursor_relative())
    behind = rrb.EyeControls3D(position=[0.0, 0.0, -3.0], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0])
    views: dict[str, rrb.View] = {
        "points": rrb.Spatial2DView(
            origin="/world/cam",
            contents=["/world/cam/image", SHORT, SIZED, OVERRIDDEN],
            visual_bounds=bounds,
            overrides={
                SHORT: lens,
                SIZED: lens,
                OVERRIDDEN: rrb.Visualizer("Points3D", overrides=list(rr.Points3D.from_fields(colors=[GREEN]).as_component_batches())),
            },
        ),
        "trail": rrb.Spatial2DView(
            origin="/world/cam", contents=["/world/cam/image", TRAIL], visual_bounds=bounds, time_ranges=[everything], overrides={TRAIL: lens}
        ),
        "plain": rrb.Spatial2DView(
            origin="/world/rig/plain", contents=["/world/rig/plain/image", WIDE], visual_bounds=bounds, overrides={WIDE: lens}
        ),
        "framed": rrb.Spatial2DView(origin="/elsewhere/image", contents=["/elsewhere/image", SHORT], visual_bounds=bounds, overrides={SHORT: lens}),
        "frustum": rrb.Spatial3DView(
            origin="/world",
            contents=["/world/cam"],
            eye_controls=behind,
            overrides={"/world/cam": rrb.Visualizer("LensFrustum")},
            background=[0, 0, 0],
        ),
        "frustum-far": rrb.Spatial3DView(
            origin="/world",
            contents=["/world/cam"],
            eye_controls=behind,
            overrides={
                "/world/cam": rrb.Visualizer("LensFrustum", overrides=list(rr.Pinhole.from_fields(image_plane_distance=2.0).as_component_batches()))
            },
            background=[0, 0, 0],
        ),
    }
    scene: Path = tmp_path / "synthetic.rrd"
    write_scene(scene, rrb.Blueprint(rrb.Grid(*views.values()), collapse_panels=True))
    shots: dict[str, UInt8[np.ndarray, "h w 3"]] = {}
    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer:
        viewer.open(str(scene))
        viewer.set_time("frame", sequence=3, play_state="paused")
        for name, view in views.items():
            # A view that draws nothing is a result the checks judge (the plain camera must), not a capture error.
            shots[name] = capture(viewer, view, tmp_path / f"{name}.png", blank_ok=True)

    failures: list[str] = []

    points: UInt8[np.ndarray, "h w 3"] = shots["points"]
    a, b, c = (pixel((x, 0.0, 1.0)) for x in (-0.3, 0.0, 0.3))
    if (colour_near(points, a), colour_near(points, b)) != (RED, BLUE):
        failures.append(f"short batch: first two points {colour_near(points, a)}, {colour_near(points, b)}")
    # Two colours for three points: the third repeats the last (blue), not the first.
    if colour_near(points, c) != BLUE:
        failures.append(f"third point is {colour_near(points, c)}: a short batch must repeat its last colour")
    if colour_near(points, pixel((0.4, 0.4, 1.0))) != GREEN:
        failures.append("the blueprint colour override must win")
    ball, dot = lit_near(points, pixel((0.0, 0.4, 1.0)), 12), lit_near(points, pixel((0.0, -0.4, 1.0)), 12)
    if not (dot > 0 and ball >= 4 * dot):
        failures.append(f"5 cm ball {ball} px, 1 UI-point dot {dot} px: a radius in metres must be drawn through the lens")

    trail: UInt8[np.ndarray, "h w 3"] = shots["trail"]
    if not all(lit_near(trail, pixel((x, 0.4, 1.0)), 5) > 0 for x in (-0.5, -0.4, -0.3)):
        failures.append("the visible time range must draw every frame's point")

    # A camera without a lens draws stock: the 56-degree point at its pinhole pixel, not its lens pixel 26 px inward.
    plain: UInt8[np.ndarray, "h w 3"] = shots["plain"]
    if lit_near(plain, pixel((1.5, 0.0, 1.0)), 4) != 0 or lit_near(plain, np.array([C + 0.5 + F * 1.5, C + 0.5]), 4) == 0:
        failures.append("a plain pinhole must not borrow the lens of the entity above it")

    framed: UInt8[np.ndarray, "h w 3"] = shots["framed"]
    if not all(lit_near(framed, uv, 5) > 0 for uv in (a, b, c)):
        failures.append("a view in the camera's named frame must find the camera's lens")

    radii: dict[str, float] = {}
    for name in ("frustum", "frustum-far"):
        mask: Bool[np.ndarray, "h w"] = lit(shots[name])
        ys, xs = np.nonzero(mask)
        centre: Float64[np.ndarray, "2"] = np.array([mask.shape[1], mask.shape[0]], dtype=np.float64) / 2.0
        offsets: Float64[np.ndarray, "n 2"] = np.stack([xs, ys], axis=1) - centre
        octants: int = len(np.unique(np.floor((np.arctan2(offsets[:, 1], offsets[:, 0]) + math.pi) / (math.pi / 4))))
        if len(xs) < 100 or octants != 8:
            failures.append(f"{name}: {len(xs)} lit pixels in {octants} octants: the image circle inside the sensor must have a full rim")
        else:
            radii[name] = float(np.percentile(np.linalg.norm(offsets, axis=1), 90))
    if len(radii) == 2 and not 1.7 < radii["frustum-far"] / radii["frustum"] < 2.3:
        failures.append(f"rim radius {radii}: an image_plane_distance override of 2 must double it")
    assert not failures, "\n".join(failures)


def test_a_view_follows_the_camera_that_defines_its_frame_at_each_time(canonical_viewer: Path, tmp_path: Path) -> None:
    """Camera A (f = 50) defines the frame "moving" statically; camera B (f = 25) defines it from frame 2 on (temporal
    data takes a frame over from static data at its sample, in Rerun's transform resolver). A view in "moving" uses
    A's lens at frame 1 and B's at frame 2, after seeks either way: from outside both cameras' subtrees, and from an
    image under A (whose static ancestor must not hide B)."""
    scene: Path = tmp_path / "owners.rrd"
    origins: list[str] = ["/elsewhere/moving", "/world/cam_a/moving"]
    views: list[rrb.Spatial2DView] = [
        rrb.Spatial2DView(
            origin=origin,
            contents=[origin, SHORT],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(SIZE)], y_range=[0.0, float(SIZE)]),
            overrides={SHORT: rrb.Visualizer("Points3D")},
        )
        for origin in origins
    ]
    rec = rr.RecordingStream("lens-owners", recording_id="lens-owners")
    rec.save(scene)
    for path in ("/world/cam_a", "/world/cam_b"):
        rec.log(path, lens_batches("kannala_brandt", [0.0] * 4), static=True)
    # Each Pinhole is logged whole: Rerun's transform resolver ignores a child_frame logged without its projection.
    rec.log("/world/cam_a", rr.Pinhole(focal_length=50.0, principal_point=[C, C], width=SIZE, height=SIZE, child_frame="moving"), static=True)
    rec.log("/world/cam_b", rr.Pinhole(focal_length=25.0, principal_point=[C, C], width=SIZE, height=SIZE), static=True)
    rec.set_time("frame", sequence=2)
    rec.log("/world/cam_b", rr.Pinhole(focal_length=25.0, principal_point=[C, C], width=SIZE, height=SIZE, child_frame="moving"))
    for origin in origins:
        rec.log(origin, rr.CoordinateFrame("moving"), static=True)
        rec.log(origin, rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    rec.log(SHORT, rr.Points3D([[-0.3, 0.0, 1.0], [0.0, 0.0, 1.0], [0.3, 0.0, 1.0]], colors=[WHITE], radii=[-3.0]), static=True)
    rec.set_time("frame", sequence=1)
    rec.log("/tick", rr.Scalars(0.0))
    rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views), collapse_panels=True))
    rec.flush()

    def side_points(f: float) -> list[Float64[np.ndarray, "2"]]:
        theta: float = math.atan2(0.3, 1.0)
        return [np.array([C + 0.5 - f * theta, C + 0.5]), np.array([C + 0.5 + f * theta, C + 0.5])]

    failures: list[str] = []
    with spawn_viewer(canonical_viewer, tmp_path / "owners-state") as viewer:
        viewer.open(str(scene))
        for step, (frame, f) in enumerate(((2, 25.0), (1, 50.0), (2, 25.0))):
            viewer.set_time("frame", sequence=frame, play_state="paused")
            for origin, view in zip(origins, views, strict=True):
                shot: UInt8[np.ndarray, "h w 3"] = capture(viewer, view, tmp_path / f"owners-{step}-{origin.split('/')[1]}.png", blank_ok=True)
                if not all(lit_near(shot, uv, 4) > 0 for uv in side_points(f)):
                    failures.append(f"{origin}, step {step}, frame {frame}: points are not where the lens with f = {f} puts them")
    assert not failures, "\n".join(failures)


def test_double_clicking_a_lens_frustum_centres_and_zooms_on_it_from_outside(canonical_viewer: Path, tmp_path: Path) -> None:
    """A double-click on an object turns the eye to the clicked point and moves it to 1.5 times the object's bounding
    radius (Rerun's focus rule), which needs the object's 3D bounds. The lens frustum is the image circle of a 180-degree
    lens at distance 1: the circle lies 90 degrees off the axis, so the drawn rim is a flat unit circle through the camera
    centre, bounds [-1, 1] x [-1, 1] x [0, 0], half-diagonal sqrt(2). The eye must end 1.5 sqrt(2) = 2.12 m from a point
    on the frustum (it starts 7.6 m away), outside the camera."""
    from canonical_viewer.pixels import ViewerUi

    view = rrb.Spatial3DView(
        origin="/world",
        contents=["/world/cam"],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[4.0, -3.0, -5.0], look_target=[0.0, 0.0, 0.5], eye_up=[0.0, -1.0, 0.0]),
        overrides={"/world/cam": rrb.Visualizer("LensFrustum")},
    )
    scene: Path = tmp_path / "focus.rrd"
    rec = rr.RecordingStream("lens-focus", recording_id="lens-focus")
    rec.save(scene)
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE, image_plane_distance=1.0), static=True)
    # Fisheye62 (a tiny tangential term), which stops at 90 degrees: four zero terms alone are KB4, which sees past 90.
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 6 + [1e-9, 0.0]), static=True)
    rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "focus-state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        before: UInt8[np.ndarray, "h w 3"] = capture(viewer, None, tmp_path / "focus-before.png")
        # The frustum's grey line nearest the window's centre (the headless viewer draws one pixel per point).
        p = before.astype(int)
        grey: Bool[np.ndarray, "h w"] = (p.max(axis=2) > 90) & (p.max(axis=2) - p.min(axis=2) < 30)
        grey[:60] = False
        grey[-40:] = False
        ys, xs = np.nonzero(grey)
        assert len(xs) > 0, "the lens frustum is not drawn"
        centre: Float64[np.ndarray, "2"] = np.array([before.shape[1] / 2, before.shape[0] / 2])
        nearest: int = int(np.argmin(((np.stack([xs, ys], axis=1) - centre) ** 2).sum(axis=1)))
        ui.double_click(float(xs[nearest]), float(ys[nearest]))
        capture(viewer, None, tmp_path / "focus-after.png")
        selection = viewer.get_selection()
        eye: dict = next(value["EyeControls3D"] for key, value in viewer.get_blueprint().blueprint.items() if key.endswith("/EyeControls3D"))

    selected: list[str] = [str(item) for item in selection.items]
    assert any("/world/cam" in item for item in selected), f"the double-click did not hit the frustum: {selected}"
    target: Float64[np.ndarray, "3"] = np.array(eye["look_target"], dtype=np.float64)
    position: Float64[np.ndarray, "3"] = np.array(eye["position"], dtype=np.float64)
    distance: float = float(np.linalg.norm(position - target))
    assert np.all(np.abs(target[:2]) <= 1.05) and -0.05 <= target[2] <= 1.05, f"the eye looks at {target}, off the frustum"
    assert abs(distance - 1.5 * math.sqrt(2.0)) < 0.02, f"the eye is {distance:.2f} m from the frustum, not 1.5 x its bounding radius (2.12 m)"
    assert np.linalg.norm(position) > 1.0, f"the eye is inside the camera, at {position}"


def test_a_plain_pinhole_and_the_legacy_msd_radius_carry_the_field_limit(canonical_viewer: Path, tmp_path: Path) -> None:
    """The field limit does not need a lens model. Three plain pinholes (no DistortionModel), f = 50 on 200 px, each
    seeing a point 20 degrees and one 40 degrees off the axis (both inside the image as a pinhole draws them):

    - "cap": MaxHalfFieldAngle 30 degrees on the pinhole: 20 drawn, 40 not;
    - "legacy": MSD's distortion_valid_radius tan(30 degrees) on the camera node above the pinhole: 20 drawn, 40 not;
    - "both": the radius tan(30 degrees) above and MaxHalfFieldAngle 45 degrees on the pinhole: the component wins over
      the legacy radius, so 40 is drawn too."""
    angle_component: str = "simplecv.components.MaxHalfFieldAngle"

    def field_limit(radians: float) -> list[rr.DescribedComponentBatch]:
        value = rr.AnyBatchValue(rr.ComponentDescriptor(angle_component, component_type=angle_component), pa.array([radians], type=pa.float64()))
        return [rr.DescribedComponentBatch(value, value.component_descriptor())]

    near, far = math.radians(20.0), math.radians(40.0)
    points: Float64[np.ndarray, "2 3"] = np.array([[math.sin(a), 0.0, math.cos(a)] for a in (near, far)])
    cameras: list[str] = ["cap", "legacy", "both"]
    views: dict[str, rrb.Spatial2DView] = {
        name: rrb.Spatial2DView(
            origin=f"/world/{name}/pinhole",
            contents=[f"/world/{name}/pinhole/image", "/world/points"],
            background=[0, 0, 0],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(SIZE)], y_range=[0.0, float(SIZE)]),
            overrides={"/world/points": rrb.Visualizer("Points3D")},
        )
        for name in cameras
    }
    scene: Path = tmp_path / "field-limit.rrd"
    rec = rr.RecordingStream("lens-field-limit", recording_id="lens-field-limit")
    rec.save(scene)
    for name in cameras:
        pinhole: str = f"/world/{name}/pinhole"
        rec.log(pinhole, rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE), static=True)
        rec.log(f"{pinhole}/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
        if name in ("legacy", "both"):
            rec.log(f"/world/{name}", rr.AnyValues(distortion_valid_radius=math.tan(math.radians(30.0))), static=True)
    rec.log("/world/cap/pinhole", field_limit(math.radians(30.0)), static=True)
    rec.log("/world/both/pinhole", field_limit(math.radians(45.0)), static=True)
    rec.log("/world/points", rr.Points3D(points, colors=[[255, 255, 255]], radii=[-3.0]), static=True)
    rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views.values()), collapse_panels=True))
    rec.flush()

    shots: dict[str, UInt8[np.ndarray, "h w 3"]] = {}
    with spawn_viewer(canonical_viewer, tmp_path / "field-limit-state") as viewer:
        viewer.open(str(scene))
        for name, view in views.items():
            shots[name] = capture(viewer, view, tmp_path / f"field-limit-{name}.png", blank_ok=True)

    # A plain pinhole draws a point at c + 0.5 + f tan(angle).
    at: dict[str, Float64[np.ndarray, "2"]] = {
        "20": np.array([C + 0.5 + F * math.tan(near), C + 0.5]),
        "40": np.array([C + 0.5 + F * math.tan(far), C + 0.5]),
    }
    assert at["40"][0] < SIZE - 10, "the 40-degree point must land inside the image, so only the limit hides it"
    want: dict[str, dict[str, bool]] = {
        "cap": {"20": True, "40": False},
        "legacy": {"20": True, "40": False},
        "both": {"20": True, "40": True},
    }
    failures: list[str] = [
        f"{name}: the {deg}-degree point is {'missing' if drawn else 'drawn'}"
        for name, expected in want.items()
        for deg, drawn in expected.items()
        if (lit_near(shots[name], at[deg], 4) > 0) != drawn
    ]
    assert not failures, "\n".join(failures)


def test_a_kb4_frustum_reaches_past_90_degrees_and_double_click_focuses_on_it(canonical_viewer: Path, tmp_path: Path) -> None:
    """Four zero Kannala-Brandt terms are KB4, whose field runs past 90 degrees (TartanAir's 195-degree fisheye). With
    f = 50 on a 200 px image the image's edges are 114 to 162 degrees off the axis, so the whole frustum outline (the
    image border on the unit sphere, image_plane_distance 1) lies behind the camera, z <= cos(114 deg) = -0.41.

    Seen from behind the camera, a double-click on the outline's outermost pixel must land on that outline (a point on
    the unit sphere with z < -0.3: a 90-degree outline would have z = 0) and move the eye to 1.5 times the half-diagonal
    of the outline's bounds plus the camera centre (Rerun's focus rule), computed here from the equidistant lens."""
    from canonical_viewer.pixels import ViewerUi

    # The expected bounds: the image border through r = f theta (Rerun pixel centre at C + 0.5), plus the camera centre.
    edge: Float64[np.ndarray, "n"] = np.linspace(0.0, float(SIZE), 401)
    zeros: Float64[np.ndarray, "n"] = np.zeros_like(edge)
    full: Float64[np.ndarray, "n"] = np.full_like(edge, float(SIZE))
    border: Float64[np.ndarray, "m 2"] = np.concatenate(
        [np.stack(pair, axis=1) for pair in ((edge, zeros), (edge, full), (zeros, edge), (full, edge))]
    )
    offset: Float64[np.ndarray, "m 2"] = border - (C + 0.5)
    radius: Float64[np.ndarray, "m"] = np.linalg.norm(offset, axis=1)
    theta: Float64[np.ndarray, "m"] = radius / F
    rays: Float64[np.ndarray, "m 3"] = np.stack([np.sin(theta) * offset[:, 0] / radius, np.sin(theta) * offset[:, 1] / radius, np.cos(theta)], axis=1)
    assert rays[:, 2].max() < -0.4, "the scene must put the whole outline past 90 degrees"
    corners: Float64[np.ndarray, "m 3"] = np.concatenate([rays, np.zeros((1, 3))])
    half_diagonal: float = float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0)) / 2.0)

    view = rrb.Spatial3DView(
        origin="/world",
        contents=["/world/cam"],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        # Behind the camera, looking along its axis: the outline is a ring around the window's centre.
        eye_controls=rrb.EyeControls3D(position=[0.0, 0.0, -5.0], look_target=[0.0, 0.0, 0.0], eye_up=[0.0, -1.0, 0.0]),
        overrides={"/world/cam": rrb.Visualizer("LensFrustum")},
    )
    scene: Path = tmp_path / "kb4-focus.rrd"
    rec = rr.RecordingStream("lens-kb4-focus", recording_id="lens-kb4-focus")
    rec.save(scene)
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE, image_plane_distance=1.0), static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "kb4-focus-state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        before: UInt8[np.ndarray, "h w 3"] = capture(viewer, None, tmp_path / "kb4-focus-before.png")
        p = before.astype(int)
        grey: Bool[np.ndarray, "h w"] = (p.max(axis=2) > 90) & (p.max(axis=2) - p.min(axis=2) < 30)
        grey[:60] = False
        grey[-40:] = False
        ys, xs = np.nonzero(grey)
        assert len(xs) > 0, "the lens frustum is not drawn"
        centre: Float64[np.ndarray, "2"] = np.array([before.shape[1] / 2, before.shape[0] / 2])
        # The outermost drawn pixel lies on the outline (the spokes run inward from it to the camera centre).
        far: int = int(np.argmax(((np.stack([xs, ys], axis=1) - centre) ** 2).sum(axis=1)))
        ui.double_click(float(xs[far]), float(ys[far]))
        capture(viewer, None, tmp_path / "kb4-focus-after.png")
        selection = viewer.get_selection()
        eye: dict = next(value["EyeControls3D"] for key, value in viewer.get_blueprint().blueprint.items() if key.endswith("/EyeControls3D"))

    selected: list[str] = [str(item) for item in selection.items]
    assert any("/world/cam" in item for item in selected), f"the double-click did not hit the frustum: {selected}"
    target: Float64[np.ndarray, "3"] = np.array(eye["look_target"], dtype=np.float64)
    position: Float64[np.ndarray, "3"] = np.array(eye["position"], dtype=np.float64)
    assert target[2] < -0.3 and 0.85 < float(np.linalg.norm(target)) < 1.05, f"the eye looks at {target}, not at the outline past 90 degrees"
    distance: float = float(np.linalg.norm(position - target))
    assert abs(distance - 1.5 * half_diagonal) < 0.03, f"the eye is {distance:.3f} m from the outline, not 1.5 x {half_diagonal:.3f} m"


def test_hovering_a_keypoint_in_a_lens_pane_draws_its_ray_in_3d(canonical_viewer: Path, tmp_path: Path) -> None:
    """Hovering a point in a camera's 2D pane highlights that point in the 3D view and, as stock Rerun does for its own
    cameras, draws the ray from the camera through the hovered pixel into the 3D scene. For a lens camera the ray goes
    through the lens: it must pass the hovered 3D point, far across the view (stock's ray spans most of it)."""
    from canonical_viewer.pixels import ViewerUi

    points = "/world/points"
    pane = rrb.Spatial2DView(
        origin="/world/cam",
        contents=["/world/cam/image", points],
        background=[0, 0, 0],
        overrides={points: rrb.Visualizer("Points3D")},
    )
    world = rrb.Spatial3DView(
        origin="/world",
        contents=[points, "/world/cam"],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[1.5, -1.0, -1.0], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0]),
        overrides={"/world/cam": rrb.Visualizer("LensFrustum")},
    )
    scene: Path = tmp_path / "hover.rrd"
    rec = rr.RecordingStream("lens-hover", recording_id="lens-hover")
    rec.save(scene)
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE, image_plane_distance=0.3), static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/cam/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    rec.log(points, rr.Points3D([[-0.3, 0.0, 1.0], [0.3, 0.0, 1.0]], colors=[[0, 255, 0]], radii=[-6.0]), static=True)
    rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(pane, world), collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "hover-state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        capture(viewer, None, tmp_path / "hover-0.png")
        # Away: an empty corner of the 3D view (nothing hovered, so no ray anywhere).
        away: UInt8[np.ndarray, "h w 3"] = ui.hover(1850.0, 150.0, tmp_path / "hover-away.png")
        green: Bool[np.ndarray, "h w"] = (away[..., 1] > 200) & (away[..., 0] < 80)
        green[:, away.shape[1] // 2 :] = False
        green[:70] = False
        ys, xs = np.nonzero(green)
        left: Bool[np.ndarray, "n"] = xs < np.median(xs)
        on: UInt8[np.ndarray, "h w 3"] = ui.hover(float(np.median(xs[left])), float(np.median(ys[left])), tmp_path / "hover-on.png")

    half: int = away.shape[1] // 2
    changed: Bool[np.ndarray, "h w"] = np.abs(on[70:-60, half + 5 :].astype(int) - away[70:-60, half + 5 :].astype(int)).sum(axis=2) > 30
    cys, cxs = np.nonzero(changed)
    assert len(cxs) > 0, "hovering the point changed nothing in the 3D view"
    span: int = max(int(np.ptp(cxs)), int(np.ptp(cys)))
    assert span > 300, f"the hover marks only {span} px of the 3D view: no ray from the lens camera through the hovered point"


def test_hovering_a_point_in_3d_outlines_it_in_the_lens_pane(canonical_viewer: Path, tmp_path: Path) -> None:
    """Hovering a point in the 3D view outlines the same point in every view that shows it, the lens pane included (stock
    Points3D draws the hover outline; the lens pane must too)."""
    from canonical_viewer.pixels import ViewerUi

    points = "/world/points"
    pane = rrb.Spatial2DView(
        origin="/world/cam",
        contents=["/world/cam/image", points],
        background=[0, 0, 0],
        overrides={points: rrb.Visualizer("Points3D")},
    )
    world = rrb.Spatial3DView(
        origin="/world",
        contents=[points],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[0.0, 0.0, -1.0], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0]),
    )
    scene: Path = tmp_path / "outline.rrd"
    rec = rr.RecordingStream("lens-outline", recording_id="lens-outline")
    rec.save(scene)
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE), static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/cam/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    rec.log(points, rr.Points3D([[-0.3, 0.0, 1.0], [0.3, 0.0, 1.0]], colors=[[0, 255, 0]], radii=[-6.0]), static=True)
    rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(pane, world), collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "outline-state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        first: UInt8[np.ndarray, "h w 3"] = capture(viewer, None, tmp_path / "outline-0.png")
        half: int = first.shape[1] // 2
        away: UInt8[np.ndarray, "h w 3"] = ui.hover(1850.0, 150.0, tmp_path / "outline-away.png")
        green: Bool[np.ndarray, "h w"] = (away[..., 1] > 200) & (away[..., 0] < 80)
        green[:, :half] = False
        green[:70] = False
        ys, xs = np.nonzero(green)
        assert len(xs) > 0, "the 3D view draws no points"
        right: Bool[np.ndarray, "n"] = xs > np.median(xs)
        on: UInt8[np.ndarray, "h w 3"] = ui.hover(float(np.median(xs[right])), float(np.median(ys[right])), tmp_path / "outline-on.png")

    # Only the pane changes there: no tooltip reaches the left half (it opens beside the pointer, in the 3D view).
    changed: int = int((np.abs(on[70:-60, : half - 5].astype(int) - away[70:-60, : half - 5].astype(int)).sum(axis=2) > 30).sum())
    assert changed > 20, f"hovering the point in 3D changed {changed} px of the lens pane: no outline on the same point"


def test_the_hover_ray_follows_the_lens_ray_through_the_hovered_pixel(canonical_viewer: Path, tmp_path: Path) -> None:
    """Hovering a pixel in a lens camera's 2D view draws, in 3D, the lens's ray through that pixel, out past the scene.

    Green points sit 1 m from the camera at 0, 45 and 80 degrees off its axis (the equidistant lens puts them at
    u = c + f theta). Each angle has two markers in its own colour on its true ray: at 0.3 m and at 1.6 m (beyond the
    point). Hovering a point's pixel in the pane must draw the ray over both of that angle's markers."""
    from canonical_viewer.pixels import ViewerUi

    angles: list[float] = [0.0, 45.0, 80.0]
    marker_colours: list[list[int]] = [[255, 0, 0], [0, 128, 255], [255, 0, 255]]
    directions: Float64[np.ndarray, "n 3"] = np.array([[math.sin(math.radians(a)), 0.0, math.cos(math.radians(a))] for a in angles])
    pane = rrb.Spatial2DView(
        origin="/world/cam",
        contents=["/world/cam/image", "/world/points"],
        background=[0, 0, 0],
        overrides={"/world/points": rrb.Visualizer("Points3D")},
    )
    world = rrb.Spatial3DView(
        origin="/world",
        contents=["/world/points", "/world/markers/**", "/world/cam"],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        # Above the camera, looking down onto the x-z plane that holds every ray (-y is up in RDF).
        eye_controls=rrb.EyeControls3D(position=[0.6, -3.2, 0.6], look_target=[0.6, 0.0, 0.6], eye_up=[0.0, 0.0, 1.0]),
        overrides={"/world/cam": rrb.Visualizer("LensFrustum")},
    )
    scene: Path = tmp_path / "ray.rrd"
    rec = rr.RecordingStream("lens-ray", recording_id="lens-ray")
    rec.save(scene)
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE, image_plane_distance=0.05), static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/cam/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    rec.log("/world/points", rr.Points3D(directions, colors=[[0, 255, 0]], radii=[-6.0]), static=True)
    for k, (direction, colour) in enumerate(zip(directions, marker_colours, strict=True)):
        rec.log(f"/world/markers/{k}", rr.Points3D([direction * 0.3, direction * 1.6], colors=[colour], radii=[-4.0]), static=True)
    rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(pane, world), collapse_panels=True))
    rec.flush()

    def blobs(mask: Bool[np.ndarray, "h w"]) -> list[Float64[np.ndarray, "2"]]:
        """Centres of the separate dots in a mask, left to right."""
        ys, xs = np.nonzero(mask)
        centres: list[Float64[np.ndarray, "2"]] = []
        taken: Bool[np.ndarray, "n"] = np.zeros(len(xs), dtype=bool)
        for i in np.argsort(xs):
            if not taken[i]:
                near: Bool[np.ndarray, "n"] = (np.abs(xs - xs[i]) < 12) & (np.abs(ys - ys[i]) < 12)
                taken |= near
                centres.append(np.array([xs[near].mean(), ys[near].mean()]))
        return centres

    misses: list[str] = []
    with spawn_viewer(canonical_viewer, tmp_path / "ray-state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        capture(viewer, None, tmp_path / "ray-0.png")
        away: Int64[np.ndarray, "h w 3"] = ui.hover(1850.0, 150.0, tmp_path / "ray-away.png").astype(np.int64)
        half: int = away.shape[1] // 2
        green: Bool[np.ndarray, "h w"] = (away[..., 1] > 200) & (away[..., 0] < 80) & (away[..., 2] < 80)
        green[:, half:] = False
        green[:70] = False
        dots: list[Float64[np.ndarray, "2"]] = blobs(green)
        assert len(dots) == 3, f"{len(dots)} points in the pane, not 3"
        for angle, dot, colour in zip(angles, dots, marker_colours, strict=True):
            mask: Bool[np.ndarray, "h w"] = np.abs(away - colour).sum(axis=2) < 60
            mask[:, :half] = False
            markers: list[Float64[np.ndarray, "2"]] = blobs(mask)
            assert len(markers) == 2, f"{angle:.0f} deg: {len(markers)} markers in 3D, not 2"
            on: Int64[np.ndarray, "h w 3"] = ui.hover(float(dot[0]), float(dot[1]), tmp_path / f"ray-{int(angle)}.png").astype(np.int64)
            changed: Bool[np.ndarray, "h w"] = np.abs(on - away).sum(axis=2) > 30
            changed[:, :half] = False
            crossed: int = sum(bool(changed[int(m[1]) - 8 : int(m[1]) + 9, int(m[0]) - 8 : int(m[0]) + 9].any()) for m in markers)
            if crossed < 2:
                misses.append(f"{angle:.0f} deg: the hover ray crosses {crossed} of its 2 markers (0.3 m and 1.6 m along the lens ray)")
    assert not misses, "\n".join(misses)


def test_a_mesh_is_drawn_through_the_lens_in_its_2d_view(canonical_viewer: Path, tmp_path: Path) -> None:
    """A world Mesh3D in a lens camera's 2D view lands where the lens puts it. A small square 60 degrees off the axis: the
    equidistant lens puts its centre at u = c + f theta = 99.5 + 50 * 1.047 = 151.9 px; a plain pinhole would put it at
    c + f tan(theta) = 186.1 px. The square's own colour must fill the lens position and not the pinhole one."""
    mesh = "/world/mesh"
    theta: float = math.radians(60.0)
    centre: Float64[np.ndarray, "3"] = np.array([math.sin(theta), 0.0, math.cos(theta)])
    half: float = 0.05
    right: Float64[np.ndarray, "3"] = np.array([math.cos(theta), 0.0, -math.sin(theta)])
    down: Float64[np.ndarray, "3"] = np.array([0.0, 1.0, 0.0])
    corners: Float64[np.ndarray, "4 3"] = np.array([centre + sx * half * right + sy * half * down for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    view = rrb.Spatial2DView(
        origin="/world/cam",
        contents=["/world/cam/image", mesh],
        background=[0, 0, 0],
        visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(SIZE)], y_range=[0.0, float(SIZE)]),
        overrides={mesh: rrb.Visualizer("Mesh3D")},
    )
    scene: Path = tmp_path / "mesh.rrd"
    rec = rr.RecordingStream("lens-mesh", recording_id="lens-mesh")
    rec.save(scene)
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE), static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/cam/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    rec.log(mesh, rr.Mesh3D(vertex_positions=corners, triangle_indices=[[0, 1, 2], [0, 2, 3]], albedo_factor=[255, 0, 255, 255]), static=True)
    rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "mesh-state") as viewer:
        viewer.open(str(scene))
        shot: UInt8[np.ndarray, "h w 3"] = capture(viewer, view, tmp_path / "mesh.png", blank_ok=True)

    lens_px: Float64[np.ndarray, "2"] = np.array([C + 0.5 + F * theta, C + 0.5])
    pinhole_px: Float64[np.ndarray, "2"] = np.array([C + 0.5 + F * math.tan(theta), C + 0.5])
    assert colour_near(shot, lens_px, 2)[0] > 150 and colour_near(shot, lens_px, 2)[2] > 150, f"no mesh at the lens position {lens_px}"
    assert max(colour_near(shot, pinhole_px, 2)) < 60, f"mesh drawn at the pinhole position {pinhole_px}"


def test_hovering_a_lens_keypoint_picks_and_outlines_that_keypoint(canonical_viewer: Path, tmp_path: Path) -> None:
    """Three keypoints in a row, joined by their annotation connections, drawn through the lens. Hovering the middle
    keypoint must pick that keypoint (instance 1), not the connection line over it, and outline it, as stock does for
    2D keypoints; a click selects the same keypoint."""
    from canonical_viewer.pixels import ViewerUi

    points = "/world/points"
    pane = rrb.Spatial2DView(
        origin="/world/cam",
        contents=["/world/cam/image", points],
        background=[0, 0, 0],
        overrides={points: rrb.Visualizer("Points3D")},
    )
    scene: Path = tmp_path / "pick.rrd"
    rec = rr.RecordingStream("lens-pick", recording_id="lens-pick")
    rec.save(scene)
    rec.log(
        "/",
        rr.AnnotationContext([rr.ClassDescription(info=rr.AnnotationInfo(id=0, color=[0, 0, 255]), keypoint_connections=[(0, 1), (1, 2)])]),
        static=True,
    )
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE), static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/cam/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    rec.log(
        points,
        rr.Points3D([[-0.3, 0.0, 1.0], [0.0, 0.0, 1.0], [0.3, 0.0, 1.0]], class_ids=[0], keypoint_ids=[0, 1, 2], colors=[[0, 255, 0]], radii=[-4.0]),
        static=True,
    )
    rec.send_blueprint(rrb.Blueprint(pane, collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "pick-state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        capture(viewer, None, tmp_path / "pick-0.png")
        away: UInt8[np.ndarray, "h w 3"] = ui.hover(5.0, 600.0, tmp_path / "pick-away.png")
        # The middle keypoint: the green dot nearest the window's centre (the view sits below the top bar).
        green: Bool[np.ndarray, "h w"] = (away[..., 1] > 200) & (away[..., 0] < 80) & (away[..., 2] < 80)
        green[:70] = False
        gy, gx = np.nonzero(green)
        assert len(gx) > 0, "no keypoints drawn"
        nearest: Bool[np.ndarray, "n"] = np.hypot(gx - np.median(gx), gy - np.median(gy)) < 8
        middle: Float64[np.ndarray, "2"] = np.array([gx[nearest].mean(), gy[nearest].mean()])
        on: UInt8[np.ndarray, "h w 3"] = ui.hover(float(middle[0]), float(middle[1]), tmp_path / "pick-on.png")
        selected: list[str] = ui.click(float(middle[0]), float(middle[1]), viewer, expect="/world/points[1]")

    assert any("instance=1" in item for item in selected), f"the click picked {selected}, not keypoint 1"
    x, y = (int(round(c)) for c in middle)
    ring = np.abs(on[y - 12 : y + 13, x - 12 : x + 13].astype(int) - away[y - 12 : y + 13, x - 12 : x + 13].astype(int)).sum(axis=2) > 40
    ring[9:16, 9:16] = False  # the pointer itself
    assert ring.sum() > 10, "hovering the keypoint draws no outline around it"


def test_hovering_a_keypoint_connection_highlights_the_whole_entity(canonical_viewer: Path, tmp_path: Path) -> None:
    """A click on a keypoint connection line (between two keypoints) must select the keypoint entity as a whole and
    outline every keypoint, not report keypoint 0 (lines have no instance of their own)."""
    from canonical_viewer.pixels import ViewerUi

    points = "/world/points"
    pane = rrb.Spatial2DView(
        origin="/world/cam",
        contents=["/world/cam/image", points],
        background=[0, 0, 0],
        overrides={points: rrb.Visualizer("Points3D")},
    )
    scene: Path = tmp_path / "line.rrd"
    rec = rr.RecordingStream("lens-line", recording_id="lens-line")
    rec.save(scene)
    rec.log(
        "/",
        rr.AnnotationContext([rr.ClassDescription(info=rr.AnnotationInfo(id=0, color=[0, 0, 255]), keypoint_connections=[(0, 1), (1, 2)])]),
        static=True,
    )
    rec.log("/world/cam", rr.Pinhole(focal_length=F, principal_point=[C, C], width=SIZE, height=SIZE), static=True)
    rec.log("/world/cam", lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log("/world/cam/image", rr.EncodedImage(contents=black_png(), media_type="image/png"), static=True)
    rec.log(
        points,
        rr.Points3D([[-0.3, 0.0, 1.0], [0.0, 0.0, 1.0], [0.3, 0.0, 1.0]], class_ids=[0], keypoint_ids=[0, 1, 2], colors=[[0, 255, 0]], radii=[-4.0]),
        static=True,
    )
    rec.send_blueprint(rrb.Blueprint(pane, collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "line-state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        capture(viewer, None, tmp_path / "line-0.png")
        away: UInt8[np.ndarray, "h w 3"] = ui.hover(5.0, 600.0, tmp_path / "line-away.png")
        green: Bool[np.ndarray, "h w"] = (away[..., 1] > 200) & (away[..., 0] < 80) & (away[..., 2] < 80)
        green[:70] = False
        gy, gx = np.nonzero(green)
        # Centres of the three dots, left to right (a dot's first pixel is its top edge, off the line).
        dots: list[Float64[np.ndarray, "2"]] = []
        for i in np.argsort(gx):
            if not dots or abs(gx[i] - dots[-1][0]) > 12:
                near: Bool[np.ndarray, "n"] = (np.abs(gx - gx[i]) < 12) & (np.abs(gy - gy[i]) < 12)
                dots.append(np.array([gx[near].mean(), gy[near].mean()], dtype=np.float64))
        assert len(dots) == 3, f"{len(dots)} keypoints drawn, not 3"
        between: Float64[np.ndarray, "2"] = (dots[0] + dots[1]) / 2.0  # on the connection line, away from both keypoints
        on: UInt8[np.ndarray, "h w 3"] = ui.hover(float(between[0]), float(between[1]), tmp_path / "line-on.png")
        selected: list[str] = ui.click(float(between[0]), float(between[1]), viewer, expect="/world/points")

    assert any("/world/points" in item and "instance=None" in item for item in selected), (
        f"the click on the line selected {selected}, not the whole keypoint entity"
    )
    far: Float64[np.ndarray, "2"] = dots[2]
    x, y = (int(round(c)) for c in far)
    ring = np.abs(on[y - 12 : y + 13, x - 12 : x + 13].astype(int) - away[y - 12 : y + 13, x - 12 : x + 13].astype(int)).sum(axis=2) > 40
    assert ring.sum() > 10, "hovering the line does not outline the far keypoint (the whole entity)"


def test_a_near_pinhole_lens_camera_looks_like_a_stock_camera(canonical_viewer: Path, tmp_path: Path) -> None:
    """A Brown-Conrady lens without distortion is a pinhole, and its field stays well under 75 degrees, so the lens
    camera must draw what stock draws for that pinhole: the same grey frustum (flat, not on a sphere), the same "up"
    triangle, and the same RGB axes at half the image-plane distance. Two scenes, the same eye: stock's camera, and the
    lens camera with LensFrustum and TransformAxes3D (the visualizers a blueprint lists for a lens camera)."""
    pinhole = rr.Pinhole(focal_length=[795.0, 795.0], principal_point=[640.0, 360.0], width=1280, height=720, image_plane_distance=1.0)
    eye = rrb.EyeControls3D(position=[1.2, -1.4, -1.6], look_target=[0.0, 0.0, 0.6], eye_up=[0.0, -1.0, 0.0])
    shots: dict[str, UInt8[np.ndarray, "h w 3"]] = {}
    for name in ("stock", "lens"):
        overrides = {"/world/cam": [rrb.Visualizer("LensFrustum"), rrb.Visualizer("TransformAxes3D")]} if name == "lens" else None
        view = rrb.Spatial3DView(
            origin="/world",
            contents=["/world/cam"],
            background=[0, 0, 0],
            line_grid=rrb.LineGrid3D(visible=False),
            eye_controls=eye,
            overrides=overrides,
        )
        scene: Path = tmp_path / f"{name}.rrd"
        rec = rr.RecordingStream("lens-like-stock", recording_id=name)
        rec.save(scene)
        rec.log("/world/cam", pinhole, static=True)
        if name == "lens":
            rec.log("/world/cam", lens_batches("brown_conrady", [0.0] * 5), static=True)
        rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
        rec.flush()
        with spawn_viewer(canonical_viewer, tmp_path / f"{name}-state") as viewer:
            viewer.open(str(scene))
            shots[name] = capture(viewer, view, tmp_path / f"{name}.png")

    def grey(pixels: UInt8[np.ndarray, "h w 3"]) -> Bool[np.ndarray, "h w"]:
        p = pixels.astype(int)
        lines = (p.max(axis=2) > 90) & (p.max(axis=2) - p.min(axis=2) < 30)
        lines[:120] = False  # the viewer's start-up notice (grey text, a new port each run) sits in the top strip
        return lines

    def red(pixels: UInt8[np.ndarray, "h w 3"]) -> Bool[np.ndarray, "h w"]:
        p = pixels.astype(int)
        return (p[..., 0] > 150) & (p[..., 1] < 120) & (p[..., 2] < 120)

    def near(a: Bool[np.ndarray, "h w"], b: Bool[np.ndarray, "h w"], reach: int = 3) -> float:
        """The share of a's pixels within ``reach`` pixels of one of b's."""
        grown = b.copy()
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                grown |= np.roll(np.roll(b, dy, axis=0), dx, axis=1)
        return float((a & grown).sum() / max(a.sum(), 1))

    stock_lines, lens_lines = grey(shots["stock"]), grey(shots["lens"])
    assert stock_lines.sum() > 500, "stock drew no frustum"
    both_ways: float = min(near(lens_lines, stock_lines), near(stock_lines, lens_lines))
    assert both_ways > 0.95, f"the lens frustum matches stock's grey frustum for only {both_ways:.0%} of its lines"
    stock_x, lens_x = red(shots["stock"]), red(shots["lens"])
    assert stock_x.sum() > 50, "stock drew no x axis"
    axes: float = min(near(lens_x, stock_x), near(stock_x, lens_x))
    assert axes > 0.9, f"the lens camera's x axis matches stock's for only {axes:.0%} of its pixels"
