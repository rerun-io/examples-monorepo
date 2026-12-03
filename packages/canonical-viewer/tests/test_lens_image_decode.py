"""rerun-canonical's lens image in 3D through every decode outcome, on a synthetic camera (no NAS).

An equidistant lens (``kannala_brandt`` without distortion, f = 50 px) whose image circle lies inside its 200 x 200
sensor, at the world origin looking along +z; each view looks at its image surface (1 m out) from behind the camera.
The surface's centre shows the image's centre texel.

- a decoded frame is drawn (red), and a seek shows the next frame (blue);
- a sample that does not decode shows the grey placeholder and reports the error on the view;
- a 16-bit grey image (which the mesh cannot sample) shows the placeholder and reports it, and the viewer stays up;
- an image moved inside the pinhole's 2D space is not drawn on the lens surface, and that is reported;
- without a logged resolution the decoded image's size is the camera's (not twice an off-centre principal point), and
  a sample that does not decode reports its decoder error, not a size guessed before decoding;
- the image sits where its camera's frustum is drawn, a blueprint override of the frustum's distance included.
"""

import io
import time
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Float64, Int64, UInt8, UInt16
from PIL import Image
from rerun.experimental import ViewerClient

from canonical_viewer.pixels import capture, spawn_viewer

pytestmark = pytest.mark.golden

SIZE = 200
MODEL = "simplecv.components.DistortionModel"
COEFFICIENTS = "simplecv.components.DistortionCoefficients"


class EyeControls(TypedDict):
    """The blueprint's ``EyeControls3D`` fields this file reads."""

    position: list[float]
    look_target: list[float]


def png(colour: tuple[int, int, int]) -> bytes:
    data: io.BytesIO = io.BytesIO()
    Image.new("RGB", (SIZE, SIZE), colour).save(data, format="PNG")
    return data.getvalue()


def split_png(red_fraction: float) -> bytes:
    """Red on the left ``red_fraction`` of the image, blue on the rest."""
    data: io.BytesIO = io.BytesIO()
    pixels: UInt8[np.ndarray, "h w 3"] = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    pixels[:, : int(SIZE * red_fraction)] = (255, 0, 0)
    pixels[:, int(SIZE * red_fraction) :] = (0, 0, 255)
    Image.fromarray(pixels).save(data, format="PNG")
    return data.getvalue()


def red_pixels(pixels: UInt8[np.ndarray, "h w 3"]) -> int:
    """How many pixels are clearly red."""
    return int(((pixels[..., 0] > 150) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80)).sum())


def grey16_png() -> bytes:
    data: io.BytesIO = io.BytesIO()
    ramp: UInt16[np.ndarray, "h w"] = np.tile(np.linspace(0, 65535, SIZE, dtype=np.uint16), (SIZE, 1))
    Image.fromarray(ramp).save(data, format="PNG")  # uint16: a 16-bit grey PNG
    return data.getvalue()


def camera(rec: rr.RecordingStream, path: str, principal_point: tuple[float, float] = (99.5, 99.5), resolution: bool = True) -> None:
    size: dict[str, int] = {"width": SIZE, "height": SIZE} if resolution else {}
    rec.log(path, rr.Pinhole(focal_length=50.0, principal_point=list(principal_point), image_plane_distance=1.0, **size), static=True)
    values: list[rr.AnyBatchValue] = [
        rr.AnyBatchValue(rr.ComponentDescriptor(MODEL, component_type=MODEL), pa.array(["kannala_brandt"])),
        rr.AnyBatchValue(rr.ComponentDescriptor(COEFFICIENTS, component_type=COEFFICIENTS), pa.array([[0.0] * 4], type=pa.list_(pa.float32()))),
    ]
    rec.log(path, [rr.DescribedComponentBatch(v, v.component_descriptor()) for v in values], static=True)


def centre(pixels: UInt8[np.ndarray, "h w 3"]) -> tuple[int, int, int]:
    """The view's centre pixel: the image surface's centre seen from behind the camera along its axis."""
    h, w = pixels.shape[:2]
    r, g, b = pixels[h // 2, w // 2]
    return int(r), int(g), int(b)


def is_grey(rgb: tuple[int, int, int]) -> bool:
    return max(rgb) - min(rgb) <= 6 and 40 <= rgb[0] <= 220


def reports(viewer: ViewerClient, view: rrb.View, timeout_s: float = 10.0) -> list[str]:
    """The view's reports; a decoder reports from its own thread, so wait for the first one up to ``timeout_s``."""
    deadline: float = time.monotonic() + timeout_s
    while True:
        found: list[str] = [f"{r.summary} {r.details or ''}" for v in viewer.get_state().views if v.view_id == view.id for r in v.reports]
        if found or time.monotonic() > deadline:
            return found
        time.sleep(0.2)


def test_the_lens_image_shows_each_decode_outcome(canonical_viewer: Path, tmp_path: Path) -> None:
    behind: rrb.EyeControls3D = rrb.EyeControls3D(position=[0.0, 0.0, -3.0], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0])
    names: list[str] = ["sequence", "corrupt", "grey16", "moved", "unsized", "cornered", "broken", "near", "far"]
    views: dict[str, rrb.Spatial3DView] = {
        name: rrb.Spatial3DView(
            origin=f"/{name}",
            contents=[f"/{name}/cam/image"],
            eye_controls=behind,
            background=[0, 0, 0],
            line_grid=rrb.LineGrid3D(visible=False),
            overrides={f"/{name}/cam/image": rrb.Visualizer("LensEncodedImage")},
        )
        for name in names
    }
    # The camera's frustum in the same view; the far one overrides its distance to 2.
    for name, distance in (("near", None), ("far", 2.0)):
        frustum: rrb.Visualizer = rrb.Visualizer(
            "LensFrustum", overrides=list(rr.Pinhole.from_fields(image_plane_distance=distance).as_component_batches()) if distance else None
        )
        views[name] = rrb.Spatial3DView(
            origin=f"/{name}",
            contents=[f"/{name}/cam", f"/{name}/cam/image"],
            eye_controls=behind,
            background=[0, 0, 0],
            line_grid=rrb.LineGrid3D(visible=False),
            overrides={f"/{name}/cam/image": rrb.Visualizer("LensEncodedImage"), f"/{name}/cam": frustum},
        )
    scene: Path = tmp_path / "decode.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("lens-decode", recording_id="lens-decode")
    rec.save(scene)
    for name in names:
        if name == "unsized":
            camera(rec, f"/{name}/cam", principal_point=(49.5, 99.5), resolution=False)
        elif name in ("cornered", "broken"):
            # No resolution and the principal point at the image's corner: twice it is no size at all.
            camera(rec, f"/{name}/cam", principal_point=(0.0, 0.0), resolution=False)
        else:
            camera(rec, f"/{name}/cam")
    rec.log("/unsized/cam/image", rr.EncodedImage(contents=split_png(0.3), media_type="image/png"), static=True)
    rec.log("/cornered/cam/image", rr.EncodedImage(contents=png((255, 0, 0)), media_type="image/png"), static=True)
    for name in ("near", "far"):
        rec.log(f"/{name}/cam/image", rr.EncodedImage(contents=png((255, 0, 0)), media_type="image/png"), static=True)
    for frame, colour in ((1, (255, 0, 0)), (2, (0, 0, 255))):
        rec.set_time("frame", sequence=frame)
        rec.log("/sequence/cam/image", rr.EncodedImage(contents=png(colour), media_type="image/png"))
    for name in ("corrupt", "broken"):
        rec.log(f"/{name}/cam/image", rr.EncodedImage(contents=b"\x89PNG\r\n\x1a\n not an image", media_type="image/png"), static=True)
    rec.log("/grey16/cam/image", rr.EncodedImage(contents=grey16_png(), media_type="image/png"), static=True)
    rec.log("/moved/cam/image", rr.Transform3D(translation=[60.0, 0.0, 0.0]), static=True)
    rec.log("/moved/cam/image", rr.EncodedImage(contents=png((255, 0, 0)), media_type="image/png"), static=True)
    rec.send_blueprint(rrb.Blueprint(rrb.Grid(*views.values()), collapse_panels=True))
    rec.flush()

    failures: list[str] = []
    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer:
        viewer.open(str(scene))
        viewer.set_time("frame", sequence=1, play_state="paused")
        # The decoded sequence must draw (a positive control); the others may legitimately draw nothing.
        shots: dict[str, UInt8[np.ndarray, "h w 3"]] = {
            name: capture(viewer, view, tmp_path / f"{name}.png", blank_ok=name != "sequence") for name, view in views.items()
        }
        red: tuple[int, int, int] = centre(shots["sequence"])
        if not (red[0] > 150 and red[1] < 80 and red[2] < 80):
            failures.append(f"frame 1 shows {red}, not its red image")
        viewer.set_time("frame", sequence=2, play_state="paused")
        blue: tuple[int, int, int] = centre(capture(viewer, views["sequence"], tmp_path / "sequence-2.png"))
        if not (blue[2] > 150 and blue[0] < 80 and blue[1] < 80):
            failures.append(f"after the seek to frame 2 the surface shows {blue}, not its blue image")
        for name, reason in (("corrupt", "/corrupt/cam/image"), ("grey16", "cannot be drawn on the lens surface")):
            if not is_grey(centre(shots[name])):
                failures.append(f"{name}: the surface shows {centre(shots[name])}, not the grey placeholder")
            if not any(reason in r for r in reports(viewer, views[name])):
                failures.append(f"{name}: no report naming {reason!r} on the view ({reports(viewer, views[name])})")
        # The optical axis hits the decoded image's column 49.5 of 200 (red); a 99-pixel guess from the principal point
        # would put it in the middle (blue).
        axis: tuple[int, int, int] = centre(shots["unsized"])
        if not (axis[0] > 150 and axis[2] < 80):
            failures.append(f"unsized: the optical axis shows {axis}, not the image's left part: the image size is wrong")
        if red_pixels(shots["cornered"]) < 500:
            failures.append("cornered: an image without a resolution whose principal point is at (0, 0) is not drawn")
        broken: list[str] = reports(viewer, views["broken"])
        if not any("/broken/cam/image" in r for r in broken) or any("image size" in r for r in broken):
            failures.append(f"broken: an undecodable image without a resolution must report its decoder error ({broken})")
        near, far = red_pixels(shots["near"]), red_pixels(shots["far"])
        if not (near > 500 and 3.0 < far / max(near, 1) < 5.0):
            failures.append(f"image area {near} px at the logged distance 1, {far} px at the frustum's override 2: it must grow 4x")
        if int(shots["moved"].max()) > 30:
            failures.append("an image moved inside the pinhole's 2D space is drawn over the whole lens surface")
        if not any("transformed" in r for r in reports(viewer, views["moved"])):
            failures.append(f"moved: not reported ({reports(viewer, views['moved'])})")
        assert viewer.get_state().viewer_version is not None, "the viewer must survive the 16-bit image"
    assert not failures, "\n".join(failures)


def test_an_oblique_eye_sees_an_image_without_a_resolution_outside_the_unit_cube(canonical_viewer: Path, tmp_path: Path) -> None:
    """The image must be drawn even when the old stand-in box would have hidden it.

    Setup: a narrow lens (zero-term ``brown_conrady``, f = 100 px, principal point (49.5, 99.5)), no logged resolution,
    and a 300 x 100 red image. The principal point suggests a 99 x 199 image, but the decoded one is wider. Its rays
    reach at most 69.6 degrees off the axis (under 75), so the image lies flat on the plane z = 1 m. Columns u > 160 lie
    at x > 1.1 m, and the right edge is at x = 2.5 m.

    The eye is at (1.1, 0, 0.5) and looks along +x. It sits 0.5 m off that plane, so it does not see the plane edge-on.
    The oracle puts 2,702 of the 30,000 pixels inside a 55-degree view from there (columns 256 to 300).

    The old code culled an image without a resolution on the box [-1, 1]^3 before decoding. Every corner of that box has
    x <= 1, so the whole box is behind this eye, and the old code drew nothing. Red pixels must be drawn."""
    view: rrb.Spatial3DView = rrb.Spatial3DView(
        origin="/world",
        contents=["/world/cam/image"],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[1.1, 0.0, 0.5], look_target=[2.5, 0.0, 0.5], eye_up=[0.0, -1.0, 0.0]),
        overrides={"/world/cam/image": rrb.Visualizer("LensEncodedImage")},
    )
    scene: Path = tmp_path / "oblique.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("lens-image-oblique", recording_id="lens-image-oblique")
    rec.save(scene)
    rec.log("/world/cam", rr.Pinhole(focal_length=100.0, principal_point=[49.5, 99.5], image_plane_distance=1.0), static=True)
    values: list[rr.AnyBatchValue] = [
        rr.AnyBatchValue(rr.ComponentDescriptor(MODEL, component_type=MODEL), pa.array(["brown_conrady"])),
        rr.AnyBatchValue(rr.ComponentDescriptor(COEFFICIENTS, component_type=COEFFICIENTS), pa.array([[0.0] * 4], type=pa.list_(pa.float32()))),
    ]
    rec.log("/world/cam", [rr.DescribedComponentBatch(v, v.component_descriptor()) for v in values], static=True)
    data: io.BytesIO = io.BytesIO()
    Image.new("RGB", (300, 100), (255, 0, 0)).save(data, format="PNG")
    rec.log("/world/cam/image", rr.EncodedImage(contents=data.getvalue(), media_type="image/png"), static=True)
    rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer:
        viewer.open(str(scene))
        shot: UInt8[np.ndarray, "h w 3"] = capture(viewer, view, tmp_path / "oblique.png", blank_ok=True)
    red: int = red_pixels(shot)
    assert red >= 500, f"an image without a resolution, seen by an oblique eye, is not drawn ({red} red px)"


def test_double_clicking_the_lens_image_centres_and_zooms_on_it(canonical_viewer: Path, tmp_path: Path) -> None:
    """A double-click on the image drawn on the lens surface turns the eye to the clicked point and moves it to 1.5 times
    the image's bounding radius (Rerun's focus rule, which needs the image's 3D bounds). The zero-term KB4 lens (f = 50,
    centre 99.5) at distance 1 puts the image's corners 99.5 * sqrt(2) / 50 = 2.814 rad (161 degrees) off the axis, behind
    the camera: bounds [-1, 1] x [-1, 1] x [cos 2.814, 1], centre-to-corner sqrt(1 + 1 + (1 - cos 2.814)^2 / 4), so the eye
    ends 1.5 times that, 2.575 m, from the clicked point (it starts 7.6 m away)."""
    import math

    from canonical_viewer.pixels import ViewerUi

    view: rrb.Spatial3DView = rrb.Spatial3DView(
        origin="/world",
        contents=["/world/cam/image"],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[4.0, -3.0, -5.0], look_target=[0.0, 0.0, 0.5], eye_up=[0.0, -1.0, 0.0]),
        overrides={"/world/cam/image": rrb.Visualizer("LensEncodedImage")},
    )
    scene: Path = tmp_path / "focus.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("lens-image-focus", recording_id="lens-image-focus")
    rec.save(scene)
    camera(rec, "/world/cam")
    rec.log("/world/cam/image", rr.EncodedImage(contents=png((255, 0, 0)), media_type="image/png"), static=True)
    rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer, ViewerUi(canonical_viewer, viewer) as ui:
        viewer.open(str(scene))
        before: UInt8[np.ndarray, "h w 3"] = capture(viewer, None, tmp_path / "focus-before.png")
        red: Bool[np.ndarray, "h w"] = (before[..., 0] > 150) & (before[..., 1] < 80) & (before[..., 2] < 80)
        red[:60] = False
        found: tuple[Int64[np.ndarray, " n"], Int64[np.ndarray, " n"]] = np.nonzero(red)
        ys, xs = found
        assert len(xs) > 0, "the image is not drawn on the lens surface"
        middle: int = int(np.argmin((xs - np.median(xs)) ** 2 + (ys - np.median(ys)) ** 2))
        ui.double_click(float(xs[middle]), float(ys[middle]))
        capture(viewer, None, tmp_path / "focus-after.png")
        selected: list[str] = [str(item) for item in viewer.get_selection().items]
        eye: EyeControls = next(value["EyeControls3D"] for key, value in viewer.get_blueprint().blueprint.items() if key.endswith("/EyeControls3D"))

    assert any("/world/cam/image" in item for item in selected), f"the double-click did not hit the image: {selected}"
    distance: float = math.dist(eye["position"], eye["look_target"])
    corner: float = math.hypot(99.5, 99.5) / 50.0
    expected: float = 1.5 * math.sqrt(2.0 + (1.0 - math.cos(corner)) ** 2 / 4.0)
    assert abs(distance - expected) < 0.05, f"the eye is {distance:.2f} m from the image, not 1.5 x its bounding radius ({expected:.2f} m)"


def test_a_lens_camera_in_3d_has_no_stock_flat_plane_or_frustum(canonical_viewer: Path, tmp_path: Path) -> None:
    """A lens camera is drawn once in 3D: on its lens surface, not also as stock's flat image plane and straight frustum.

    Setup: ``camera()``, the equidistant lens with f = 50 px and a 200 x 200 red image. Its corners are 162 degrees off
    the axis, so the lens surface lies on the unit sphere (the image plane distance is 1 m). The stock plane at z = 1 m
    would be 4 m wide, because the pinhole puts the image edges at x = +-2 m. The blueprint has no overrides, so the
    default visualizers run (as in a dataforge recording).

    The eye is at (0, 0, -4), looking along +z. Every point of the unit sphere is within asin(1/4) = 14.5 degrees of the
    view's centre. The stock plane reaches 21.8 degrees (2 m at 5 m), and the default view is 55 degrees tall. So
    anything drawn more than 17 degrees from the centre is the stock plane or the stock frustum. The fix keeps it empty.

    The camera's own 2D view must still show its image (stock draws images in 2D)."""
    view3d: rrb.Spatial3DView = rrb.Spatial3DView(
        origin="/world",
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[0.0, 0.0, -4.0], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0]),
    )
    view2d: rrb.Spatial2DView = rrb.Spatial2DView(origin="/world/cam", background=[0, 0, 0])
    scene: Path = tmp_path / "once.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("lens-camera-once", recording_id="lens-camera-once")
    rec.save(scene)
    camera(rec, "/world/cam")
    rec.log("/world/cam/image", rr.EncodedImage(contents=png((255, 0, 0)), media_type="image/png"), static=True)
    rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(view3d, view2d), collapse_panels=True))
    rec.flush()

    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer:
        viewer.open(str(scene))
        shot3d: UInt8[np.ndarray, "h w 3"] = capture(viewer, view3d, tmp_path / "once-3d.png")
        shot2d: UInt8[np.ndarray, "h w 3"] = capture(viewer, view2d, tmp_path / "once-2d.png")

    h, w = shot3d.shape[:2]
    focal_px: float = (h / 2) / np.tan(np.radians(55.0) / 2)
    rows: Int64[np.ndarray, "h 1"] = np.arange(h)[:, None]
    cols: Int64[np.ndarray, "1 w"] = np.arange(w)[None, :]
    outside: Bool[np.ndarray, "h w"] = np.hypot(rows - (h - 1) / 2, cols - (w - 1) / 2) > focal_px * np.tan(np.radians(17.0))
    drawn: Bool[np.ndarray, "h w"] = shot3d.max(axis=2) > 30
    assert red_pixels(shot3d) >= 500, "the lens surface itself is not drawn"
    stray: int = int((drawn & outside).sum())
    assert stray <= 20, f"{stray} pixels drawn outside the lens surface: stock's flat image plane or straight frustum"
    assert red_pixels(shot2d) >= shot2d.shape[0] * shot2d.shape[1] // 4, "the camera's 2D view lost its image"


def test_a_lens_camera_keeps_its_2d_shapes_out_of_3d_and_3d_lines_draw_as_stock(canonical_viewer: Path, tmp_path: Path) -> None:
    """2D shapes in a lens camera's image are not drawn in 3D, and 3D lines are not changed by a lens.

    Setup: ``camera()``, the equidistant lens with f = 50 px and a 200 x 200 sensor. It has a red 2D line in its image
    from (10, 10) to (60, 10), and a green 3D line strip (a skeleton) in front of it.

    Stock draws a 2D line under a pinhole on its flat plane at z = 1 m, with the pinhole's straight rays: here x from
    -1.79 m to -0.79 m. Through this lens those pixels look along rays 107 to 63 degrees off the axis, so the stock
    line is up to 44 degrees off where the image shows it (HOT3D's blue fragments). The fix draws no 2D shape of a
    lens camera in 3D. The eye at (0, 0, -4) sees the stock line about 20 degrees off centre, so no red may appear.

    The green skeleton must draw pixel for pixel the same with and without the lens components."""
    view: rrb.Spatial3DView = rrb.Spatial3DView(
        origin="/world",
        contents=["/world/cam", "/world/cam/marks", "/world/skeleton"],
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[0.0, 0.0, -4.0], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0]),
    )
    skeleton: list[list[float]] = [[-0.6, 0.4, 2.0], [-0.2, 0.1, 2.0], [0.2, 0.3, 2.0], [0.5, -0.2, 2.0]]
    shots: dict[bool, UInt8[np.ndarray, "h w 3"]] = {}
    for lens in (True, False):
        scene: Path = tmp_path / f"shapes-{lens}.rrd"
        rec: rr.RecordingStream = rr.RecordingStream("lens-2d-shapes", recording_id=f"lens-2d-shapes-{lens}")
        rec.save(scene)
        if lens:
            camera(rec, "/world/cam")
        else:
            rec.log(
                "/world/cam",
                rr.Pinhole(focal_length=50.0, principal_point=[99.5, 99.5], image_plane_distance=1.0, width=SIZE, height=SIZE),
                static=True,
            )
        rec.log("/world/cam/marks", rr.LineStrips2D([[[10.0, 10.0], [60.0, 10.0]]], colors=[255, 0, 0], radii=2.0), static=True)
        rec.log("/world/skeleton", rr.LineStrips3D([skeleton], colors=[0, 255, 0], radii=0.01), static=True)
        rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
        rec.flush()
        with spawn_viewer(canonical_viewer, tmp_path / f"state-{lens}") as viewer:
            viewer.open(str(scene))
            shots[lens] = capture(viewer, view, tmp_path / f"shapes-{lens}.png")

    assert red_pixels(shots[False]) >= 50, "the negative control (no lens) must draw stock's 2D line in 3D"
    assert red_pixels(shots[True]) == 0, f"a lens camera's 2D line is drawn in 3D on stock's flat plane ({red_pixels(shots[True])} red px)"
    green: dict[bool, Bool[np.ndarray, "h w"]] = {k: (s[..., 1] > 150) & (s[..., 0] < 80) for k, s in shots.items()}
    assert green[False].sum() >= 200, "the 3D skeleton is not drawn"
    differ: int = int((green[True] != green[False]).sum())
    assert differ <= 10, f"the 3D skeleton draws differently next to a lens camera ({differ} px differ)"


# HOT3D's Aria SLAM-left lens (Fisheye62, tangential terms zero): its 480 x 640 sensor reaches 90 degrees at the corners,
# so its image lies on the sphere, the case HOT3D showed.
SLAM_F: float = 241.43
SLAM_C: tuple[float, float] = (241.74, 318.15)
SLAM_K: list[float] = [-0.02723467, 0.10372880, -0.07506433, 0.01562145, -0.00025763, -0.00013963]
# Directions of the check points (degrees off the axis, azimuth degrees), all inside the 3D view's 55-degree height.
CHECK_RAYS: list[tuple[float, float]] = [(0.0, 0.0), (10.0, 0.0), (20.0, 90.0), (20.0, 200.0), (24.0, 315.0), (15.0, 135.0)]


def fisheye62_pixel(point: Float64[np.ndarray, "3"], focal_px: float) -> tuple[float, float]:
    """A camera-frame point (RDF) to its Rerun image position through the Fisheye62 lens (float64, written out here)."""
    r: float = float(np.hypot(point[0], point[1]))
    theta: float = float(np.arctan2(r, point[2]))
    distorted: float = theta * (1.0 + sum(k * theta ** (2 * i + 2) for i, k in enumerate(SLAM_K)))
    scale: float = distorted / r if r > 0.0 else 0.0
    return focal_px * point[0] * scale + SLAM_C[0], focal_px * point[1] * scale + SLAM_C[1]


def screen_ray(mask: Bool[np.ndarray, "h w"], point: Float64[np.ndarray, "3"]) -> Float64[np.ndarray, "3"]:
    """The eye ray (view frame) through the centre of the marked pixels near where the 3D view's pinhole puts ``point``.

    The view is 55 degrees tall, so its focal length in pixels is ``(h / 2) / tan(27.5 deg)``. The pinhole position
    only picks a 60-pixel window; the ray goes through the centroid of the marked pixels inside it.
    """
    h, w = mask.shape
    focal: float = (h / 2) / np.tan(np.radians(55.0) / 2)
    centre: Float64[np.ndarray, "2"] = np.array([w / 2, h / 2])
    expected: Float64[np.ndarray, "2"] = centre + focal * point[:2] / point[2]
    ys, xs = np.mgrid[0:h, 0:w]
    hits: Bool[np.ndarray, "h w"] = mask & ((xs - expected[0]) ** 2 + (ys - expected[1]) ** 2 <= 60.0**2)
    assert hits.sum() >= 20, f"nothing drawn near ({expected[0]:.0f}, {expected[1]:.0f}) for the point {point}"
    centroid: Float64[np.ndarray, "2"] = np.array([xs[hits].mean(), ys[hits].mean()])
    return np.append(centroid - centre, focal)


def test_the_lens_image_lines_up_with_3d_content_from_the_cameras_own_eye(canonical_viewer: Path, tmp_path: Path) -> None:
    """Ground truth for the image surface: seen from its camera, each texel lies on the ray of the 3D point it shows.

    The image is black with a red dot at the lens projection of each check point (computed here in float64). The 3D
    view shows the image surface; a second view, with the same eye, shows the 3D points in green. The eye sits at the
    camera's centre, so the surface (1 m out) and the points (2 m out) show no parallax: each red dot's centre must
    be where its green point is, to within 0.25 degrees (about one texel at this focal length).

    A negative control logs the same image under a lens with a 5 % longer focal length. Its surface puts the dots
    1 to 1.3 degrees off at 20 to 24 degrees; the same check must see that."""
    w, h = 480, 640
    points: list[Float64[np.ndarray, "3"]] = []
    for off_deg, azimuth_deg in CHECK_RAYS:
        off, azimuth = np.radians(off_deg), np.radians(azimuth_deg)
        points.append(2.0 * np.array([np.sin(off) * np.cos(azimuth), np.sin(off) * np.sin(azimuth), np.cos(off)]))
    columns: Float64[np.ndarray, "1 w"] = np.arange(w, dtype=np.float64)[None, :] + 0.5
    rows: Float64[np.ndarray, "h 1"] = np.arange(h, dtype=np.float64)[:, None] + 0.5
    pixels: UInt8[np.ndarray, "h w 3"] = np.zeros((h, w, 3), dtype=np.uint8)
    for point in points:
        u, v = fisheye62_pixel(point, SLAM_F)
        pixels[(columns - u) ** 2 + (rows - v) ** 2 <= 16.0] = (255, 0, 0)
    data: io.BytesIO = io.BytesIO()
    Image.fromarray(pixels).save(data, format="PNG")

    eye: rrb.EyeControls3D = rrb.EyeControls3D(position=[0.0, 0.0, -1e-4], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0])
    surface_view: rrb.Spatial3DView = rrb.Spatial3DView(
        origin="/world", contents=["/world/cam", "/world/cam/image"], background=[0, 0, 0], line_grid=rrb.LineGrid3D(visible=False), eye_controls=eye
    )
    points_view: rrb.Spatial3DView = rrb.Spatial3DView(
        origin="/world", contents=["/world/points"], background=[0, 0, 0], line_grid=rrb.LineGrid3D(visible=False), eye_controls=eye
    )
    errors_deg: dict[float, Float64[np.ndarray, "n"]] = {}
    for logged_focal in (SLAM_F, 1.05 * SLAM_F):
        scene: Path = tmp_path / f"truth-{logged_focal:.2f}.rrd"
        rec: rr.RecordingStream = rr.RecordingStream("lens-truth", recording_id=f"lens-truth-{logged_focal:.2f}")
        rec.save(scene)
        rec.log(
            "/world/cam",
            rr.Pinhole(focal_length=logged_focal, principal_point=list(SLAM_C), width=w, height=h, image_plane_distance=1.0),
            static=True,
        )
        values: list[rr.AnyBatchValue] = [
            rr.AnyBatchValue(rr.ComponentDescriptor(MODEL, component_type=MODEL), pa.array(["kannala_brandt"])),
            rr.AnyBatchValue(
                rr.ComponentDescriptor(COEFFICIENTS, component_type=COEFFICIENTS), pa.array([[*SLAM_K, 0.0, 0.0]], type=pa.list_(pa.float32()))
            ),
        ]
        rec.log("/world/cam", [rr.DescribedComponentBatch(v, v.component_descriptor()) for v in values], static=True)
        rec.log("/world/cam/image", rr.EncodedImage(contents=data.getvalue(), media_type="image/png"), static=True)
        rec.log("/world/points", rr.Points3D(np.array(points), colors=[0, 255, 0], radii=rr.Radius.ui_points(6.0)), static=True)
        rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(surface_view, points_view), collapse_panels=True))
        rec.flush()
        with spawn_viewer(canonical_viewer, tmp_path / f"state-{logged_focal:.2f}") as viewer:
            viewer.open(str(scene))
            surface_shot: UInt8[np.ndarray, "h w 3"] = capture(viewer, surface_view, tmp_path / f"truth-surface-{logged_focal:.2f}.png")
            points_shot: UInt8[np.ndarray, "h w 3"] = capture(viewer, points_view, tmp_path / f"truth-points-{logged_focal:.2f}.png")
        red: Bool[np.ndarray, "h w"] = (surface_shot[..., 0] > 120) & (surface_shot[..., 1] < 80)
        green: Bool[np.ndarray, "h w"] = (points_shot[..., 1] > 120) & (points_shot[..., 0] < 80)
        errors: list[float] = []
        for point in points:
            # Each view's own size gives its focal length and centre (the two views can differ by a pixel).
            red_ray: Float64[np.ndarray, "3"] = screen_ray(red, point)
            green_ray: Float64[np.ndarray, "3"] = screen_ray(green, point)
            cosine: float = float(red_ray @ green_ray / (np.linalg.norm(red_ray) * np.linalg.norm(green_ray)))
            errors.append(float(np.degrees(np.arccos(min(1.0, cosine)))))
        errors_deg[logged_focal] = np.array(errors)

    right: Float64[np.ndarray, "n"] = errors_deg[SLAM_F]
    wrong: Float64[np.ndarray, "n"] = errors_deg[1.05 * SLAM_F]
    assert right.max() <= 0.25, f"the lens image is off its 3D content by up to {right.max():.2f} deg (per point: {np.round(right, 2)})"
    assert wrong.max() >= 0.8, f"the check cannot see a 5 % wrong focal length (worst {wrong.max():.2f} deg): it proves nothing"
