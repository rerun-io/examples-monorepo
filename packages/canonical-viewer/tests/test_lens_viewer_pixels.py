"""rerun-canonical's lens extension draws 3D points and their skeleton through a GenRobot fisheye lens where its writer did.

A slice of one published GenRobot segment (read only from the NAS): camera 2's pose and ``Pinhole``, the world
keypoints ``coco133_xyz``, and ``coco133_uv_projected``, the same keypoints that dataforge projected through the camera's
double-sphere lens in Python. A second file adds the lens contract (``double_sphere``, ``[xi, alpha]`` from the camera's
shipped ``ds_coefficients``). The camera view is captured three times on a black background, with no video:

- control: the shipped 2D keypoints, drawn by stock ``Points2D``: proves the image-to-screen mapping;
- lens: ``coco133_xyz`` through the extension's ``LensPoints3D``, in a view whose origin is the camera's image entity,
  below the pinhole that logs the lens;
- lens-wide: the lens view with room around the image, where nothing may be drawn;
- stock: ``coco133_xyz`` through stock ``Points3D`` (a pinhole), which must miss.
"""

import io
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Bool, Float64, UInt8
from PIL import Image, ImageDraw

from canonical_viewer.pixels import capture, spawn_viewer

pytestmark = pytest.mark.golden

LAYERS = Path("/mnt/nas/datasets/dataforge-genrobot-rrd")
SEGMENT = "genrobot__000e6aac95f54aad8bdcd119606a8fde"
FRAME = 966
"""Camera 2's hands at the image edges (median 861 px from the centre), where a pinhole is furthest off."""
CAM = "/world/rig_00/cam_02"
PINHOLE = f"{CAM}/pinhole"
UV = f"{PINHOLE}/coco133_uv_projected"
IMAGE = f"{PINHOLE}/image"
XYZ = "/world/gt/coco133_xyz"
WIDTH, HEIGHT = 1600, 1300
TOLERANCE_PX = 3
MARGIN = 300.0
"""Image pixels of room around the image in the ``lens-wide`` capture."""
BONE_TOLERANCE_PX = 5


def slice_chunks() -> list[rrc.Chunk]:
    """Camera 2, the keypoints and their shipped projection, from the published base, pose and projections layers."""
    wanted: dict[str, list[str]] = {"base": ["/", "/world/rig_00", CAM, PINHOLE], "pose": [XYZ], "projections": [UV]}
    chunks: list[rrc.Chunk] = []
    for layer, entities in wanted.items():
        chunks += rrc.RrdReader(LAYERS / layer / f"{SEGMENT}.rrd").stream().filter(content=entities).to_chunks()
    return chunks


def write_scene(
    path: Path, chunks: list[rrc.Chunk], ds_coefficients: list[float], view: rrb.View, extra: Callable[[rr.RecordingStream], None] | None = None
) -> None:
    """The slice, camera 2's lens contract (``double_sphere``, ``[xi, alpha]``; fx fy cx cy are already its ``Pinhole``'s)
    and one camera view, in one file."""
    recording = rr.RecordingStream("dataforge", recording_id=SEGMENT)
    recording.save(path)
    rr.send_chunks(chunks, recording=recording)
    model = "simplecv.components.DistortionModel"
    coefficients = "simplecv.components.DistortionCoefficients"
    lens: list[rr.AnyBatchValue] = [
        rr.AnyBatchValue(rr.ComponentDescriptor(model, component_type=model), pa.array(["double_sphere"])),
        rr.AnyBatchValue(
            rr.ComponentDescriptor(coefficients, component_type=coefficients), pa.array([ds_coefficients[4:6]], type=pa.list_(pa.float32()))
        ),
    ]
    recording.log(PINHOLE, [rr.DescribedComponentBatch(batch, batch.component_descriptor()) for batch in lens], static=True)
    # The camera's image, black: a real pane shows the video here, and the lens drawings must stay above it.
    black = io.BytesIO()
    Image.new("L", (WIDTH, HEIGHT)).save(black, format="PNG")
    recording.log(IMAGE, rr.EncodedImage(contents=black.getvalue(), media_type="image/png"), static=True)
    if extra is not None:
        extra(recording)
    recording.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    recording.flush()


def shipped(chunks: list[rrc.Chunk]) -> tuple[list[float], dict[int, Float64[np.ndarray, "2"]], list[tuple[int, int]]]:
    """Camera 2's ``ds_coefficients``, its shipped keypoint pixels at ``FRAME`` by keypoint id, and the skeleton's
    keypoint connections (the recording's ``AnnotationContext``, class 0)."""

    def static_cell(entity: str, column: str) -> Any:  # pyarrow `as_py()`
        return next(
            chunk.to_record_batch().column(column)[0].as_py()
            for chunk in chunks
            if chunk.entity_path == entity and chunk.is_static and column in chunk.to_record_batch().schema.names
        )

    ds: list[float] = static_cell(CAM, "ds_coefficients")[0]
    classes: list[dict] = static_cell("/", "AnnotationContext:context")[0]
    connections: list[tuple[int, int]] = [
        (pair["keypoint0"], pair["keypoint1"])
        for entry in classes
        if entry["class_id"] == 0
        for pair in entry["class_description"]["keypoint_connections"]
    ]
    for chunk in (chunk for chunk in chunks if chunk.entity_path == UV and not chunk.is_static):
        batch: pa.RecordBatch = chunk.to_record_batch()
        frames: list[int] = batch.column("frame_index").to_pylist()
        if FRAME in frames:
            row: int = frames.index(FRAME)
            uv: Float64[np.ndarray, "n 2"] = np.array(batch.column("Points2D:positions")[row].as_py(), dtype=np.float64)
            ids: list[int] = static_cell(UV, "Points2D:keypoint_ids")
            return ds, {kp: xy for kp, xy in zip(ids, uv, strict=True) if np.isfinite(xy).all()}, connections
    raise AssertionError(f"{UV} has no frame {FRAME}")


def lit(pixels: UInt8[np.ndarray, "h w 3"]) -> Bool[np.ndarray, "h w"]:
    """Drawn: brighter than the black image (0) and the view background (14)."""
    return pixels.max(axis=2) > 40


def to_screen(uv: Float64[np.ndarray, "n 2"], shape: tuple[int, ...], margin: float = 0.0) -> Float64[np.ndarray, "n 2"]:
    """Image pixels to view pixels: the view fits the visual bounds (the image plus ``margin`` on every side), centred,
    aspect kept."""
    height, width = shape[:2]
    span_x, span_y = WIDTH + 2.0 * margin, HEIGHT + 2.0 * margin
    scale: float = min(width / span_x, height / span_y)
    return (uv + margin) * scale + [(width - span_x * scale) / 2.0, (height - span_y * scale) / 2.0]


def hits(mask: Bool[np.ndarray, "h w"], points: Float64[np.ndarray, "n 2"], tolerance_px: float = TOLERANCE_PX) -> float:
    """Fraction of ``points`` with a lit pixel within ``tolerance_px``."""
    ys, xs = np.nonzero(mask)
    lit_xy: Float64[np.ndarray, "m 2"] = np.stack([xs, ys], axis=1).astype(np.float64)
    if len(lit_xy) == 0:
        return 0.0
    near: list[bool] = [bool((np.linalg.norm(lit_xy - point, axis=1) <= tolerance_px).any()) for point in points]
    return float(np.mean(near))


def covered(mask: Bool[np.ndarray, "h w"], by: Bool[np.ndarray, "h w"], tolerance_px: int) -> float:
    """Fraction of ``mask``'s lit pixels with a lit pixel of ``by`` within ``tolerance_px`` (a square neighbourhood)."""
    grown: Bool[np.ndarray, "h w"] = by.copy()
    for dy in range(-tolerance_px, tolerance_px + 1):
        for dx in range(-tolerance_px, tolerance_px + 1):
            grown |= np.roll(np.roll(by, dy, axis=0), dx, axis=1)
    return float((mask & grown).sum() / max(int(mask.sum()), 1))


def test_lens_points_and_skeleton_land_on_the_shipped_projection(canonical_viewer: Path, tmp_path: Path) -> None:
    missing: list[str] = [layer for layer in ("base", "pose", "projections") if not (LAYERS / layer / f"{SEGMENT}.rrd").is_file()]
    if missing:
        pytest.skip(f"GenRobot layers {', '.join(missing)} of {SEGMENT} are not under {LAYERS} (NAS)")
    chunks: list[rrc.Chunk] = slice_chunks()
    ds, keypoints, connections = shipped(chunks)

    bounds = rrb.VisualBounds2D(x_range=[0.0, float(WIDTH)], y_range=[0.0, float(HEIGHT)])
    views: dict[str, rrb.Spatial2DView] = {
        "control": rrb.Spatial2DView(
            origin=PINHOLE, contents=[IMAGE, UV], visual_bounds=bounds, overrides={UV: rr.Points2D.from_fields(radii=[-3.0])}
        ),
        "lens": rrb.Spatial2DView(origin=IMAGE, contents=[IMAGE, XYZ], visual_bounds=bounds, overrides={XYZ: rrb.Visualizer("LensPoints3D")}),
        # The lens view again with room around the image: the camera sees nothing there, so nothing may be drawn there.
        "lens-wide": rrb.Spatial2DView(
            origin=IMAGE,
            contents=[IMAGE, XYZ],
            visual_bounds=rrb.VisualBounds2D(x_range=[-MARGIN, WIDTH + MARGIN], y_range=[-MARGIN, HEIGHT + MARGIN]),
            overrides={XYZ: rrb.Visualizer("LensPoints3D")},
        ),
        "stock": rrb.Spatial2DView(origin=PINHOLE, contents=[IMAGE, XYZ], visual_bounds=bounds, overrides={XYZ: rrb.Visualizer("Points3D")}),
    }
    masks: dict[str, Bool[np.ndarray, "h w"]] = {}
    for name, view in views.items():
        scene_path: Path = tmp_path / f"{name}.rrd"
        write_scene(scene_path, chunks, ds, view)
        with spawn_viewer(canonical_viewer, tmp_path / f"{name}-state") as viewer:
            viewer.open(str(scene_path))
            deadline: float = time.monotonic() + 60.0
            while (state := viewer.get_state()).loading or state.active_recording is None:
                assert time.monotonic() < deadline, f"{name}: the scene did not load"
                time.sleep(0.1)
            viewer.set_time("frame_index", sequence=FRAME, play_state="paused")
            masks[name] = lit(capture(viewer, view, tmp_path / f"{name}.png"))

    shape: tuple[int, ...] = masks["control"].shape
    screen: dict[int, Float64[np.ndarray, "2"]] = {kp: to_screen(xy[None], shape)[0] for kp, xy in keypoints.items()}
    points: Float64[np.ndarray, "n 2"] = np.stack(list(screen.values()))
    assert len(points) >= 40, len(points)
    assert hits(masks["control"], points) >= 0.95, "the image-to-screen mapping is off; the other checks prove nothing"
    # Every shipped keypoint has a lens point on it, above the camera's image.
    assert hits(masks["lens"], points) >= 0.95
    # The lens skeleton runs through each short shipped bone. The test knows only the bone's straight chord; the lens draws
    # its arc, up to 4 px off the chord's midpoint at the image edges here, so the midpoints get BONE_TOLERANCE_PX.
    bones: Float64[np.ndarray, "m 2"] = np.stack(
        [(screen[a] + screen[b]) / 2.0 for a, b in connections if a in screen and b in screen and np.linalg.norm(screen[a] - screen[b]) < 40.0]
    )
    assert len(bones) >= 20, len(bones)
    assert hits(masks["lens"], bones, BONE_TOLERANCE_PX) >= 0.95
    # Nothing is drawn outside the image (the long arm bones run past its border): every lit pixel of the wide capture
    # is inside the image's rectangle (plus 4 px: half a point or line drawn on the border), bar the viewer's start-up
    # toast in the top rows.
    wide: Bool[np.ndarray, "h w"] = masks["lens-wide"]
    corners: Float64[np.ndarray, "2 2"] = to_screen(np.array([[0.0, 0.0], [WIDTH, HEIGHT]]), wide.shape, MARGIN)
    rows, cols = np.mgrid[: wide.shape[0], : wide.shape[1]]
    outside: Bool[np.ndarray, "h w"] = (
        (cols < corners[0, 0] - 4) | (cols > corners[1, 0] + 4) | (rows < corners[0, 1] - 4) | (rows > corners[1, 1] + 4)
    )
    assert int((wide & outside)[60:].sum()) == 0, f"{int((wide & outside)[60:].sum())} lens pixels drawn outside the image"
    # The stock pinhole misses most keypoints (6 of 51 land in the image at this frame).
    assert hits(masks["stock"], points) <= 0.3


def camera_pose(chunks: list[rrc.Chunk]) -> Float64[np.ndarray, "4 4"]:
    """``world_from_cam`` of camera 2 at ``FRAME``: the rig's pose (parent from child) after the camera's static
    ``Transform3D`` (logged child from parent)."""

    def cell(entity: str, column: str, static: bool) -> Any:
        for chunk in chunks:
            if chunk.entity_path != entity or chunk.is_static != static:
                continue
            batch: pa.RecordBatch = chunk.to_record_batch()
            if column not in batch.schema.names:
                continue
            if static:
                return batch.column(column)[0].as_py()
            frames: list[int] = batch.column("frame_index").to_pylist()
            if FRAME in frames:
                return batch.column(column)[frames.index(FRAME)].as_py()
        raise AssertionError(f"{entity}:{column} missing")

    x, y, z, w = np.asarray(cell("/world/rig_00", "Transform3D:quaternion", False), dtype=np.float64).reshape(-1)[:4]
    rig_rotation: Float64[np.ndarray, "3 3"] = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    world_from_rig: Float64[np.ndarray, "4 4"] = np.eye(4)
    world_from_rig[:3, :3] = rig_rotation
    world_from_rig[:3, 3] = np.asarray(cell("/world/rig_00", "Transform3D:translation", False), dtype=np.float64).reshape(-1)[:3]
    cam_from_rig: Float64[np.ndarray, "4 4"] = np.eye(4)
    cam_from_rig[:3, :3] = np.asarray(cell(CAM, "Transform3D:mat3x3", True), dtype=np.float64).reshape(-1)[:9].reshape(3, 3).T
    cam_from_rig[:3, 3] = np.asarray(cell(CAM, "Transform3D:translation", True), dtype=np.float64).reshape(-1)[:3]
    assert cell(CAM, "Transform3D:relation", True) == [2], "camera transform is not child-from-parent"
    return world_from_rig @ np.linalg.inv(cam_from_rig)


def test_lens_image_in_3d_shows_each_point_from_the_cameras_own_eye(canonical_viewer: Path, tmp_path: Path) -> None:
    """The image in 3D sits on the lens's ray surface: seen from the camera's own position, a marker drawn into the image
    at each shipped keypoint pixel covers that keypoint's 3D point. The stock flat image puts the markers elsewhere."""
    missing: list[str] = [layer for layer in ("base", "pose", "projections") if not (LAYERS / layer / f"{SEGMENT}.rrd").is_file()]
    if missing:
        pytest.skip(f"GenRobot layers {', '.join(missing)} of {SEGMENT} are not under {LAYERS} (NAS)")
    chunks: list[rrc.Chunk] = slice_chunks()
    ds, keypoints, _ = shipped(chunks)
    world_from_cam: Float64[np.ndarray, "4 4"] = camera_pose(chunks)
    markers: Image.Image = Image.new("L", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(markers)
    for u, v in keypoints.values():
        draw.ellipse([u - 6, v - 6, u + 6, v + 6], fill=255)
    marker_png = io.BytesIO()
    markers.save(marker_png, format="PNG")
    # Look from the camera's centre towards the left hand (keypoints 91..111, about 90 degrees off its axis).
    xyz_world: Float64[np.ndarray, "n 3"] = np.array(
        next(
            batch.column("Points3D:positions")[batch.column("frame_index").to_pylist().index(FRAME)].as_py()
            for batch in (chunk.to_record_batch() for chunk in chunks if chunk.entity_path == XYZ and not chunk.is_static)
            if FRAME in batch.column("frame_index").to_pylist()
        ),
        dtype=np.float64,
    )
    eye: Float64[np.ndarray, "3"] = world_from_cam[:3, 3]
    target: Float64[np.ndarray, "3"] = np.nanmean(xyz_world[91:112], axis=0)
    look = rrb.EyeControls3D(
        kind=rrb.Eye3DKind.FirstPerson, position=eye.tolist(), look_target=target.tolist(), eye_up=(-world_from_cam[:3, 1]).tolist()
    )
    marker_entity = f"{PINHOLE}/markers"

    def view(contents: list[str], overrides: dict[str, Any]) -> rrb.Spatial3DView:
        return rrb.Spatial3DView(
            origin="/world", contents=contents, overrides=overrides, eye_controls=look, background=[0, 0, 0], line_grid=rrb.LineGrid3D(visible=False)
        )

    # The points alone: class 103 ("face") has no keypoint connections, so no skeleton lines are drawn with them.
    views: dict[str, rrb.Spatial3DView] = {
        "points": view([XYZ], {XYZ: rr.Points3D.from_fields(radii=[-3.0], colors=[[255, 255, 255]], class_ids=[103])}),
        "lens": view([marker_entity], {marker_entity: rrb.Visualizer("LensEncodedImage")}),
        "flat": view([marker_entity], {marker_entity: rrb.Visualizer("EncodedImage")}),
    }
    masks: dict[str, Bool[np.ndarray, "h w"]] = {}

    def extra(recording: rr.RecordingStream) -> None:
        # The image surface 2 m out, behind the hand (about 0.5 m away), so from the eye each marker sits where its point is.
        recording.log(PINHOLE, rr.Pinhole.from_fields(image_plane_distance=2.0), static=True)
        recording.log(marker_entity, rr.EncodedImage(contents=marker_png.getvalue(), media_type="image/png"), static=True)

    for name, v in views.items():
        scene_path: Path = tmp_path / f"eye-{name}.rrd"
        write_scene(scene_path, chunks, ds, v, extra)
        with spawn_viewer(canonical_viewer, tmp_path / f"eye-{name}-state") as viewer:
            viewer.open(str(scene_path))
            deadline: float = time.monotonic() + 60.0
            while (state := viewer.get_state()).loading or state.active_recording is None:
                assert time.monotonic() < deadline, f"{name}: the scene did not load"
                time.sleep(0.1)
            viewer.set_time("frame_index", sequence=FRAME, play_state="paused")
            masks[name] = lit(capture(viewer, v, tmp_path / f"eye-{name}.png"))

    # Below the viewer's start-up toast (top rows).
    masks = {name: mask[60:] for name, mask in masks.items()}
    points_lit: int = int(masks["points"].sum())
    assert points_lit >= 100, f"only {points_lit} point pixels in view"
    # Fraction of the 3D points' pixels with a marker pixel within 6 px.
    assert covered(masks["points"], masks["lens"], 6) >= 0.9
    assert covered(masks["points"], masks["flat"], 6) <= 0.3
