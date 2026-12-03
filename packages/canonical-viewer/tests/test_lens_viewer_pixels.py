"""rerun-canonical's lens extension draws 3D points and their skeleton through a GenRobot fisheye lens where its writer did.

A slice of one published GenRobot segment (read only from the NAS): camera 2's pose and ``Pinhole``, the world
keypoints ``coco133_xyz``, and ``coco133_uv_projected``, the same keypoints that dataforge projected through the camera's
double-sphere lens in Python. A second file adds the lens contract (``double_sphere``, ``[xi, alpha]`` from the camera's
shipped ``ds_coefficients``). The camera view is captured on a black background, with no video:

- control: the shipped 2D keypoints, drawn by stock ``Points2D``: proves the image-to-screen mapping;
- lens: ``coco133_xyz`` through stock ``Points3D``, which the lens extension's renderer hook draws through the lens,
  below the pinhole that logs the lens;
- lens-wide: the lens view with room around the image, where nothing may be drawn;
"""

import io
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Bool, Float64, UInt8
from lens_golden import lens_batches
from PIL import Image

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
OVERHANG_PX = 6
"""Screen pixels a line or point centred on the image border may reach past it (half its width plus antialiasing)."""


class KeypointPair(TypedDict):
    """One keypoint connection of an ``AnnotationContext`` class."""

    keypoint0: int
    keypoint1: int


class ClassDescription(TypedDict):
    """The ``class_description`` of an ``AnnotationContext`` entry (only the field read here)."""

    keypoint_connections: list[KeypointPair]


class AnnotationClass(TypedDict):
    """One ``AnnotationContext`` entry, as pyarrow's ``as_py()`` gives it."""

    class_id: int
    class_description: ClassDescription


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
    recording: rr.RecordingStream = rr.RecordingStream("dataforge", recording_id=SEGMENT)
    recording.save(path)
    rr.send_chunks(chunks, recording=recording)
    recording.log(PINHOLE, lens_batches("double_sphere", ds_coefficients[4:6]), static=True)
    # The camera's image, black: a real pane shows the video here, and the lens drawings must stay above it.
    black: io.BytesIO = io.BytesIO()
    Image.new("L", (WIDTH, HEIGHT)).save(black, format="PNG")
    recording.log(IMAGE, rr.EncodedImage(contents=black.getvalue(), media_type="image/png"), static=True)
    if extra is not None:
        extra(recording)
    recording.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    recording.flush()


def shipped(chunks: list[rrc.Chunk]) -> tuple[list[float], dict[int, Float64[np.ndarray, "2"]], list[tuple[int, int]]]:
    """Camera 2's ``ds_coefficients``, its shipped keypoint pixels at ``FRAME`` by keypoint id, and the skeleton's
    keypoint connections (the recording's ``AnnotationContext``, class 0)."""

    def static_cell(entity: str, column: str) -> pa.Scalar:
        return next(
            chunk.to_record_batch().column(column)[0]
            for chunk in chunks
            if chunk.entity_path == entity and chunk.is_static and column in chunk.to_record_batch().schema.names
        )

    ds: list[float] = static_cell(CAM, "ds_coefficients").as_py()[0]
    classes: list[AnnotationClass] = static_cell("/", "AnnotationContext:context").as_py()[0]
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
            ids: list[int] = static_cell(UV, "Points2D:keypoint_ids").as_py()
            return ds, {kp: xy for kp, xy in zip(ids, uv, strict=True) if np.isfinite(xy).all()}, connections
    raise AssertionError(f"{UV} has no frame {FRAME}")


BACKGROUND: list[int] = [14, 14, 14]
"""A flat dark background: the canonical default (a gradient) has pixels as bright as the drawings this test counts."""


def lit(pixels: UInt8[np.ndarray, "h w 3"]) -> Bool[np.ndarray, "h w"]:
    """Drawn: brighter than the black image (0) and the view background (14)."""
    return pixels.max(axis=2) > 40


def to_screen(
    uv: Float64[np.ndarray, "n 2"], shape: tuple[int, ...], margin: float = 0.0, size: tuple[float, float] = (WIDTH, HEIGHT)
) -> Float64[np.ndarray, "n 2"]:
    """Image pixels to view pixels: the view fits the visual bounds (the image of ``size`` plus ``margin`` on every
    side), centred, aspect kept."""
    height, width = shape[:2]
    span_x, span_y = size[0] + 2.0 * margin, size[1] + 2.0 * margin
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


def test_lens_points_and_skeleton_land_on_the_shipped_projection(canonical_viewer: Path, tmp_path: Path) -> None:
    missing: list[str] = [layer for layer in ("base", "pose", "projections") if not (LAYERS / layer / f"{SEGMENT}.rrd").is_file()]
    if missing:
        pytest.skip(f"GenRobot layers {', '.join(missing)} of {SEGMENT} are not under {LAYERS} (NAS)")
    chunks: list[rrc.Chunk] = slice_chunks()
    ds, keypoints, connections = shipped(chunks)

    bounds: rrb.VisualBounds2D = rrb.VisualBounds2D(x_range=[0.0, float(WIDTH)], y_range=[0.0, float(HEIGHT)])
    views: dict[str, rrb.Spatial2DView] = {
        "control": rrb.Spatial2DView(
            origin=PINHOLE,
            contents=[IMAGE, UV],
            visual_bounds=bounds,
            background=BACKGROUND,
            overrides={UV: rr.Points2D.from_fields(radii=[-3.0])},
        ),
        "lens": rrb.Spatial2DView(
            origin=PINHOLE, contents=[IMAGE, XYZ], visual_bounds=bounds, background=BACKGROUND, overrides={XYZ: rrb.Visualizer("Points3D")}
        ),
        # The lens view again with room around the image: the camera sees nothing there, so nothing may be drawn there.
        "lens-wide": rrb.Spatial2DView(
            origin=PINHOLE,
            contents=[IMAGE, XYZ],
            visual_bounds=rrb.VisualBounds2D(x_range=[-MARGIN, WIDTH + MARGIN], y_range=[-MARGIN, HEIGHT + MARGIN]),
            background=BACKGROUND,
            overrides={XYZ: rrb.Visualizer("Points3D")},
        ),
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
    # is inside the image's rectangle, plus OVERHANG_PX (half a stock keypoint line, 1.5 points, and its antialiasing,
    # for a line whose centre runs along the border), bar the viewer's start-up toast in the top rows.
    wide: Bool[np.ndarray, "h w"] = masks["lens-wide"]
    corners: Float64[np.ndarray, "2 2"] = to_screen(np.array([[0.0, 0.0], [WIDTH, HEIGHT]]), wide.shape, MARGIN)
    rows, cols = np.mgrid[: wide.shape[0], : wide.shape[1]]
    outside: Bool[np.ndarray, "h w"] = (
        (cols < corners[0, 0] - OVERHANG_PX)
        | (cols > corners[1, 0] + OVERHANG_PX)
        | (rows < corners[0, 1] - OVERHANG_PX)
        | (rows > corners[1, 1] + OVERHANG_PX)
    )
    assert int((wide & outside)[60:].sum()) == 0, f"{int((wide & outside)[60:].sum())} lens pixels drawn outside the image"


A101_LAYERS = Path("/mnt/nas/datasets/dataforge-assembly101-rrd")
A101_SEGMENT = "assembly101__nusar-2021_action_both_9011-a01_9011_user_id_2021-02-01_153724"
A101_RIG = "/world/rig_08"
A101_CAM = f"{A101_RIG}/cam_00"
A101_FRAME = 13180
A101_REFERENCE = Path(__file__).resolve().parents[2] / "lens-viewer/target/assembly101_golden.rrd"
"""Frame 13180's hand keypoints through simplecv's ``project_fisheye62`` (the writer's code), as the static ``Points2D``
``<pinhole>/writer_projection``: written by the dataforge task ``lens-viewer-golden-reference`` (simplecv is not in this
environment)."""


def test_lens_points_land_on_the_writers_fisheye62_projection_in_assembly101(canonical_viewer: Path, tmp_path: Path) -> None:
    """A second dataset and model: Assembly101's ego camera logs a Fisheye62 lens (``kannala_brandt`` with k5 k6 p1 p2).
    Its 2D keypoints are human annotations, so the reference is the writer's projection of the 3D keypoints."""
    missing: list[str] = [layer for layer in ("base", "hand_pose") if not (A101_LAYERS / layer / f"{A101_SEGMENT}.rrd").is_file()]
    if missing:
        pytest.skip(f"Assembly101 layers {', '.join(missing)} of {A101_SEGMENT} are not under {A101_LAYERS} (NAS)")
    if not A101_REFERENCE.is_file():
        pytest.skip(f"{A101_REFERENCE} is missing: run `pixi run -e dataforge lens-viewer-golden-reference` (NAS)")
    pinhole: str = f"{A101_CAM}/pinhole"
    writer: list[rrc.Chunk] = rrc.RrdReader(A101_REFERENCE).stream().filter(content=[f"{pinhole}/writer_projection"]).to_chunks()
    chunks: list[rrc.Chunk] = (
        rrc.RrdReader(A101_LAYERS / "base" / f"{A101_SEGMENT}.rrd").stream().filter(content=["/", A101_RIG, A101_CAM, pinhole]).to_chunks()
    )
    chunks += rrc.RrdReader(A101_LAYERS / "hand_pose" / f"{A101_SEGMENT}.rrd").stream().filter(content=[XYZ]).to_chunks()
    resolution: list[float] = next(
        c.to_record_batch().column("Pinhole:resolution")[0].as_py()
        for c in chunks
        if c.entity_path == pinhole and c.is_static and "Pinhole:resolution" in c.to_record_batch().schema.names
    )
    width, height = (float(v) for v in np.asarray(resolution, dtype=np.float64).reshape(-1)[:2])
    # The writer's convention puts pixel centres at integers; Rerun draws pixel i over [i, i + 1].
    reference: Float64[np.ndarray, "n 2"] = np.asarray(writer[0].to_record_batch().column("Points2D:positions")[0].as_py(), dtype=np.float64) + 0.5
    assert len(reference) >= 15, len(reference)

    black_png: io.BytesIO = io.BytesIO()
    Image.new("L", (int(width), int(height))).save(black_png, format="PNG")
    black: str = f"{pinhole}/black"
    bounds: rrb.VisualBounds2D = rrb.VisualBounds2D(x_range=[0.0, width], y_range=[0.0, height])
    view: rrb.Spatial2DView = rrb.Spatial2DView(
        origin=pinhole, contents=[black, XYZ], visual_bounds=bounds, overrides={XYZ: rrb.Visualizer("Points3D")}
    )
    path: Path = tmp_path / "a101-lens.rrd"
    recording: rr.RecordingStream = rr.RecordingStream("dataforge", recording_id=A101_SEGMENT)
    recording.save(path)
    rr.send_chunks(chunks, recording=recording)
    recording.log(black, rr.EncodedImage(contents=black_png.getvalue(), media_type="image/png"), static=True)
    recording.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    recording.flush()
    with spawn_viewer(canonical_viewer, tmp_path / "a101-lens-state") as viewer:
        viewer.open(str(path))
        deadline: float = time.monotonic() + 60.0
        while (state := viewer.get_state()).loading or state.active_recording is None:
            assert time.monotonic() < deadline, "the scene did not load"
            time.sleep(0.1)
        viewer.set_time("frame_index", sequence=A101_FRAME, play_state="paused")
        # Stock may place no keypoint in the image: a stable blank capture is a result, not an error.
        lens: Bool[np.ndarray, "h w"] = lit(capture(viewer, view, tmp_path / "a101-lens.png", blank_ok=True))
    screen: Float64[np.ndarray, "n 2"] = to_screen(reference, lens.shape, size=(width, height))
    assert hits(lens, screen) >= 0.95
