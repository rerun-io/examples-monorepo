"""Log a 4DAnyone run to Rerun in its catalog layout (``fdanyone_rerun.catalog``): the source clip and camera, the
SMPL-X body and the generated camera rig on ``video_time`` / ``frame_index``, so the live recording is the segment.

Besides the catalog layout, the live run logs:

- ``/world``: the canonical human world, Y up.
- ``/world/person/splats``: the trained 4D person (``fdanyone_rerun.person4d``), Animated SOG, static.
- ``/previews/<NN>``: each view's x_0 estimate per denoising step, on ``diffusion_step``.
- ``/train/preview``, ``/train/loss_rgb``: the person's training, on the ``train_step`` timeline.
- ``/log``: the progress lines.

Videos are ``rr.VideoStream`` samples (simplecv ``log_video``).
"""

import colorsys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch
from jaxtyping import Float16, Float32, Float64, UInt8, UInt32
from numpy import ndarray
from open4dgs.splat_export import DeviceSplats, FrameSplats
from simplecv.data.skeleton.coco_133 import COCO_133_LINKS
from simplecv.ops.depth_display import percentiles, turbo_depth
from simplecv.ops.umeyama import umeyama_alignment
from simplecv.rerun_log_utils import log_video, log_video_frames
from torch import Tensor

from fdanyone.motion.result import MotionResult
from fdanyone.video import CanonicalClip
from fdanyone_rerun.assets import gvhmr_root
from fdanyone_rerun.catalog import (
    BODY_KEYPOINTS,
    BODY_MESH,
    BODY_SKELETON,
    FRAME_INDEX,
    PERSON,
    SOURCE,
    SOURCE_PINHOLE,
    VIDEO_TIME,
    camera_chunks,
    person_chunk,
    pinhole_entity,
)
from fdanyone_rerun.outputs import CameraGeometry, CameraRig, InputRecord, RunMetadata, read_camera_rig, read_conditioning, read_run_metadata

CAMERA_PLANE_DISTANCE: float = 0.35
"""Frustum depth of every camera in the 3D view, metres."""
BODY_RGBA: tuple[int, int, int, int] = (180, 180, 180, 90)
"""Translucent grey, so the skeleton shows through (upstream GUI's body colour)."""


def camera_color(yaw_deg: float) -> tuple[int, int, int]:
    """Hue by yaw, so a frustum in the 3D view and its grid pane match."""
    rgb: tuple[float, float, float] = colorsys.hsv_to_rgb((yaw_deg % 360.0) / 360.0, 0.65, 1.0)
    return (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))


@dataclass(frozen=True, slots=True)
class BodyTrack:
    """The recovered body over the canonical clip, in the canonical world."""

    vertices: Float32[ndarray, "frames verts 3"]
    """SMPL-X mesh vertices."""
    faces: UInt32[ndarray, "faces 3"]
    """SMPL-X triangles."""
    keypoints: Float32[ndarray, "frames 70 3"]
    """MHR70 keypoints (the skeleton the views are conditioned on)."""
    world_T_source: Float64[ndarray, "frames 4 4"]
    """Source camera pose per frame, fitted between the in-camera and world keypoints."""
    intrinsics: Float64[ndarray, "3 3"]
    """Source camera pixel intrinsics (first frame)."""
    source_wh: tuple[int, int]
    """Source video size, pixels."""


def load_body(output_dir: Path, models: Path) -> BodyTrack:
    """Rebuild the body track from the run's GVHMR motion (on the CPU) with upstream's own geometry code."""
    from fdanyone.assets import MHR70_REGRESSOR
    from fdanyone.skeleton.pipeline import _body_geometry

    motion = MotionResult.load(output_dir / "gvhmr")
    geometry = _body_geometry(motion, models / MHR70_REGRESSOR, gvhmr_root(models), "cpu", include_mesh=True)
    assert geometry.mesh_world is not None and geometry.mesh_faces is not None
    # The source camera per frame: the rigid fit of the in-camera body onto the world body.
    world_T_source: Float64[ndarray, "frames 4 4"] = np.stack(
        [umeyama_alignment(incam, world).as_matrix() for incam, world in zip(geometry.keypoints_incam, geometry.keypoints_world, strict=True)]
    )
    return BodyTrack(
        vertices=geometry.mesh_world,
        faces=geometry.mesh_faces,
        keypoints=geometry.keypoints_world,
        world_T_source=world_T_source,
        intrinsics=motion.K_fullimg[0].numpy().astype(np.float64),
        source_wh=(int(motion.image_width), int(motion.image_height)),
    )


def _time_columns(num_frames: int, fps: float) -> list[rr.TimeColumn]:
    frames: ndarray = np.arange(num_frames)
    return [rr.TimeColumn(VIDEO_TIME, duration=frames / fps), rr.TimeColumn(FRAME_INDEX, sequence=frames)]


def log_body(body: BodyTrack, fps: float, recording: rr.RecordingStream) -> None:
    """Log the mesh, keypoints and skeleton over the clip, and the moving source camera."""
    from fdanyone.skeleton.keypoints import LINKS, VISIBLE_KEYPOINT_IDS, keypoint_color

    num_frames: int = len(body.vertices)
    num_verts: int = body.vertices.shape[1]
    visible: list[int] = sorted(VISIBLE_KEYPOINT_IDS)
    pairs: list[tuple[int, int]] = [(first, second) for _, first, second, _, _ in LINKS]
    recording.send_chunks([person_chunk()])
    recording.log(BODY_MESH, rr.Mesh3D.from_fields(triangle_indices=body.faces, albedo_factor=BODY_RGBA), static=True)
    recording.log(BODY_KEYPOINTS, rr.Points3D.from_fields(radii=0.012, colors=[keypoint_color(i) for i in visible]), static=True)
    recording.log(BODY_SKELETON, rr.LineStrips3D.from_fields(radii=0.008, colors=[color for _, _, _, color, _ in LINKS]), static=True)
    times: list[rr.TimeColumn] = _time_columns(num_frames, fps)
    recording.send_columns(
        BODY_MESH,
        indexes=times,
        columns=rr.Mesh3D.columns(vertex_positions=body.vertices.reshape(-1, 3)).partition([num_verts] * num_frames),
    )
    keypoints: Float32[ndarray, "frames visible 3"] = body.keypoints[:, visible]
    recording.send_columns(
        BODY_KEYPOINTS,
        indexes=times,
        columns=rr.Points3D.columns(positions=keypoints.reshape(-1, 3)).partition([len(visible)] * num_frames),
    )
    strips: Float32[ndarray, "frames links 2 3"] = body.keypoints[:, np.asarray(pairs)]
    recording.send_columns(
        BODY_SKELETON,
        indexes=times,
        columns=rr.LineStrips3D.columns(strips=list(strips.reshape(-1, 2, 3))).partition([len(pairs)] * num_frames),
    )
    recording.log(
        SOURCE_PINHOLE,
        rr.Pinhole(
            image_from_camera=body.intrinsics,
            resolution=body.source_wh,
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=CAMERA_PLANE_DISTANCE,
        ),
        static=True,
    )
    recording.send_columns(
        SOURCE,
        indexes=times,
        columns=rr.Transform3D.columns(translation=body.world_T_source[:, :3, 3], mat3x3=body.world_T_source[:, :3, :3]),
    )


def log_rig(cameras: Sequence[CameraGeometry], recording: rr.RecordingStream) -> None:
    """Every generated view's rig and camera nodes and its pinhole (hue by yaw): the ring, before any video exists."""
    for camera in cameras:
        recording.send_chunks(camera_chunks(camera.camera_id, camera.world_T_cam))
        recording.log(
            pinhole_entity(camera.camera_id),
            rr.Pinhole(
                image_from_camera=camera.intrinsics,
                resolution=(camera.image_width, camera.image_height),
                camera_xyz=rr.ViewCoordinates.RDF,
                image_plane_distance=CAMERA_PLANE_DISTANCE,
                color=camera_color(camera.yaw),
            ),
            static=True,
        )


def log_view_videos(rig: CameraRig, output_dir: Path, recording: rr.RecordingStream) -> None:
    """Every generated view's video, under its pinhole."""
    for camera in rig.cameras:
        log_video(output_dir / camera.video, Path(f"{pinhole_entity(camera.camera_id)}/video"), timeline=VIDEO_TIME, recording=recording, frame_index=FRAME_INDEX)


DETECTIONS: str = f"{SOURCE_PINHOLE}/detections"
"""GVHMR's person detection over the source: ``person_box`` (YOLOv8x track), ``vitpose_crop`` and ``vitpose_keypoints``."""
SOURCE_MASK: str = "/conditioning/source_mask"
"""BiRefNet's source mask (a quarter of the clip's size), the video at ``.../video``."""
SKELETONS: str = "/conditioning/skeletons"
"""Each view's skeleton conditioning video, at ``<NN>/video``: upstream draws it on its own canvas (1080x1920), not in
the view's 704x1280 image, so it is not under the view's pinhole."""


def skeleton_entity(view: int) -> str:
    """Entity of one view's skeleton conditioning video (the video at ``.../video``)."""
    return f"{SKELETONS}/{view:02d}"


HIDDEN_IN_3D: list[str] = [f"- {DETECTIONS}/**", f"- {SOURCE_PINHOLE}/crop"]
"""2D overlays of the source image: a 3D view would draw them (and their labels) at the source camera."""
COCO_LINKS: list[tuple[int, int]] = [(first, second) for first, second in COCO_133_LINKS if first < 17 and second < 17]
"""ViTPose's 17 COCO keypoints, linked as a skeleton."""


def log_detections(motion: MotionResult, recording: rr.RecordingStream) -> None:
    """The person's box, the square crop ViTPose saw and its 17 keypoints over the source, per frame (GVHMR's own
    detection, kept in its motion file). Keypoints are coloured by their score: red low, green high."""
    if motion.person_boxes_xyxy is None or motion.person_crops_xys is None:
        return  # motion saved before the boxes were kept
    num_frames: int = motion.num_frames
    times: list[rr.TimeColumn] = _time_columns(num_frames, float(motion.fps))
    boxes: Float32[ndarray, "frames 4"] = motion.person_boxes_xyxy.numpy()
    crops: Float32[ndarray, "frames 3"] = motion.person_crops_xys.numpy()
    keypoints: Float32[ndarray, "frames 17 3"] = motion.observed_keypoints_2d.numpy()
    recording.log(f"{DETECTIONS}/person_box", rr.Boxes2D.from_fields(colors=[(255, 200, 40)], radii=6.0, labels=["person"]), static=True)
    recording.send_columns(
        f"{DETECTIONS}/person_box",
        indexes=times,
        columns=rr.Boxes2D.columns(centers=(boxes[:, :2] + boxes[:, 2:]) / 2.0, half_sizes=(boxes[:, 2:] - boxes[:, :2]) / 2.0),
    )
    recording.log(f"{DETECTIONS}/vitpose_crop", rr.Boxes2D.from_fields(colors=[(90, 200, 255)], radii=4.0), static=True)
    recording.send_columns(
        f"{DETECTIONS}/vitpose_crop", indexes=times, columns=rr.Boxes2D.columns(centers=crops[:, :2], half_sizes=np.repeat(crops[:, 2:] / 2.0, 2, axis=1))
    )
    entity: str = f"{DETECTIONS}/vitpose_keypoints"
    recording.log(entity, rr.AnnotationContext([rr.ClassDescription(info=rr.AnnotationInfo(id=0, color=(70, 130, 255)), keypoint_connections=COCO_LINKS)]), static=True)
    recording.log(entity, rr.Points2D.from_fields(class_ids=0, keypoint_ids=np.arange(17), radii=10.0), static=True)
    score: Float32[ndarray, "frames 17"] = keypoints[:, :, 2].clip(0.0, 1.0)
    colors: UInt8[ndarray, "frames 17 3"] = np.stack([255.0 * (1.0 - score), 255.0 * score, np.full_like(score, 60.0)], axis=2).astype(np.uint8)
    recording.send_columns(
        entity,
        indexes=times,
        columns=rr.Points2D.columns(positions=keypoints[:, :, :2].reshape(-1, 2), colors=colors.reshape(-1, 3)).partition([17] * num_frames),
    )


def _half_size_frames(video: Path) -> Iterator[ndarray]:
    """A video's frames at half its size (even sides), RGB: scaled by the decoder before the colour conversion."""
    import av

    with av.open(str(video)) as container:
        for frame in container.decode(container.streams.video[0]):
            yield frame.to_ndarray(format="rgb24", width=frame.width // 4 * 2, height=frame.height // 4 * 2)


def log_conditioning(root: Path, recording: rr.RecordingStream) -> None:
    """The skeleton stage's output (``root``): the planned ring, each view's skeleton video (a half-size preview), the
    source crop the model copies the look from (a box over the source) and BiRefNet's source mask."""
    from fdanyone.skeleton.pipeline import SOURCE_MASK_VIDEO

    rig, metadata = read_conditioning(root)
    log_rig(rig.cameras, recording)
    for camera in rig.cameras:
        # Upstream's skeleton videos have B-frames (a VideoStream would need a transcode at 1080x1920): a small preview
        # without them costs a fraction of that, beside the pipeline.
        _log_clip_frames(_half_size_frames(root / camera.skeleton_video), metadata.fps, recording, f"{skeleton_entity(camera.camera_id)}/video")
    crop = metadata.source_crop
    recording.log(f"{SOURCE_PINHOLE}/crop", rr.Boxes2D(array=[[crop.left, crop.top, crop.width, crop.height]], array_format=rr.Box2DFormat.XYWH, colors=[(255, 120, 200)], radii=8.0, labels=["model crop"]), static=True)
    # Written without B-frames: its packets go into the recording as they are.
    log_video(root / SOURCE_MASK_VIDEO, Path(f"{SOURCE_MASK}/video"), timeline=VIDEO_TIME, recording=recording, frame_index=FRAME_INDEX)


PROGRESS: str = "/log"
"""Stage and step messages (TextLog)."""
SPLATS: str = "/world/person/splats"
"""The trained 4D person: ``AnimatedSogSplats3D`` + a one-pose ``GaussianSplats3D`` preview, static."""
PERSON_MIDDLE_HEIGHT: float = 0.9
"""Height of a standing person's middle above the canonical world's ground, metres: where the 4D person view looks."""
PERSON_EYE_DISTANCE: float = 0.9
"""The 4D person view's eye: this many times the cameras' distance from the person's middle."""
TRAIN_TIMELINE: str = "train_step"
"""Optimizer steps of the person's training."""
TRAIN_PREVIEW_FRONT: str = "/train/preview/front"
"""The front view rendered from the model as it trains."""
TRAIN_PREVIEW_SIDE: str = "/train/preview/side"
"""A view a quarter of the ring from the front, rendered as it trains."""
TRAIN_SCALARS: str = "/train/scalars"
"""Every scalar the trainer records (``loss/rgb``, the prior and regularizer terms, ...), at ``<name>``."""
TRAIN_SPLATS: str = "/train/splats"
"""A snapshot of the Gaussians at the clip's middle frame every few thousand steps (``GaussianSplats3D``)."""
MATTES: str = "/mattes"
"""Each view's BiRefNet matte at ``<NN>/video``; outside the rig, so no 3D view draws it in the view's frustum."""
PRIOR: str = "/prior"
"""MoGe-2 maps per view at half size: ``<NN>/depth/video`` (turbo colour map) and ``<NN>/normals/video``."""
PREVIEWS: str = "/previews"
"""``previews/<NN>``: each view's x_0 estimate per denoising step, on ``diffusion_step``."""
DIFFUSION_TIMELINE: str = "diffusion_step"
"""Denoising step (0-3 for Turbo); only the previews live on it."""


def preview_entity(view: int) -> str:
    """Entity of one view's denoising preview."""
    return f"{PREVIEWS}/{view:02d}"


def reference_preview_entity(proposal: int) -> str:
    """Entity of one RCP reference proposal's denoising preview."""
    return f"{PREVIEWS}/rcp/{proposal:02d}"


def _time_panel(timeline: str, *, playing: bool) -> rrb.TimePanel:
    return rrb.TimePanel(timeline=timeline, play_state="playing" if playing else "following", loop_mode="all" if playing else None, state="collapsed")


def motion_blueprint() -> rrb.Blueprint:
    """Phase 1 (motion recovery): the canonical clip (once cut) beside the progress log."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(origin=SOURCE_PINHOLE, contents=["$origin/**"], name="Source"),
            rrb.TextLogView(origin=PROGRESS, name="Progress"),
            column_shares=[2.0, 1.0],
        ),
        _time_panel(VIDEO_TIME, playing=True),
        collapse_panels=True,
    )


def body_blueprint() -> rrb.Blueprint:
    """Phase 2 (conditioning): the recovered body in 3D and over the source clip, while skeletons render."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/world", contents=["+ $origin/**", *HIDDEN_IN_3D], name="Canonical world"),
            rrb.Spatial2DView(origin=SOURCE_PINHOLE, contents=["$origin/**", f"{PERSON}/**", f"- {DETECTIONS}/**", f"- {SOURCE_PINHOLE}/crop"], name="Source"),
            rrb.TextLogView(origin=PROGRESS, name="Progress"),
            column_shares=[2.0, 1.0, 1.0],
        ),
        _time_panel(VIDEO_TIME, playing=True),
        collapse_panels=True,
    )


def skeleton_blueprint(num_views: int) -> rrb.Blueprint:
    """Phase 3 (conditioning done): the planned ring with the body in 3D, each view's skeleton video, and what the model
    copies the look from (the source crop and its BiRefNet mask)."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    origin="/world",
                    contents=["+ $origin/**", *HIDDEN_IN_3D, f"- {SOURCE_PINHOLE}/video", *(f"- {pinhole_entity(view)}/video" for view in range(num_views))],
                    name="Camera ring",
                ),
                _grid(num_views, skeleton_entity),
                row_shares=[3.0, 2.0],
            ),
            rrb.Vertical(
                rrb.Spatial2DView(origin=SOURCE_PINHOLE, contents=["$origin/video", "$origin/crop"], name="Source and the model's crop"),
                rrb.Spatial2DView(origin=SOURCE_MASK, name="BiRefNet mask"),
            ),
            column_shares=[3.0, 1.0],
        ),
        # Not playing: this layout is up while upstream encodes the conditioning, and a viewer on the same machine
        # decoding every skeleton video on a loop slows that encode (pose conditioning 6 -> 23 s on the 5090).
        _time_panel(VIDEO_TIME, playing=False),
        collapse_panels=True,
    )


def _grid(num_views: int, entity: Callable[[int], str], child: str = "**") -> rrb.Grid:
    """One 2D view per generated view, showing ``child`` of each view's entity."""
    return rrb.Grid(
        *(rrb.Spatial2DView(origin=entity(index), contents=[f"$origin/{child}"], name=f"View {index:02d}") for index in range(num_views)),
        grid_columns=min(num_views, 6),
    )


def diffusion_blueprint(num_views: int, num_references: int = 0) -> rrb.Blueprint:
    """Phase 4 (denoising): a grid of per-view previews that sharpens with every step (above it, the RCP reference
    proposals when the run has them), beside the progress log."""
    targets: rrb.Grid = _grid(num_views, preview_entity)
    previews: rrb.Container = targets if num_references == 0 else rrb.Vertical(_grid(num_references, reference_preview_entity), targets, row_shares=[1.0, 2.0])
    return rrb.Blueprint(
        rrb.Horizontal(previews, rrb.TextLogView(origin=PROGRESS, name="Progress"), column_shares=[3.0, 1.0]),
        _time_panel(DIFFUSION_TIMELINE, playing=False),
        collapse_panels=True,
    )


def result_blueprint(num_views: int, world_view: rrb.Spatial3DView | None = None) -> rrb.Blueprint:
    """The rig and body in 3D (or ``world_view``) beside the source camera, above a grid of the generated views, playing on a loop."""
    top: rrb.Horizontal = rrb.Horizontal(
        world_view if world_view is not None else rrb.Spatial3DView(origin="/world", contents=["+ $origin/**", *HIDDEN_IN_3D], name="Canonical world"),
        rrb.Spatial2DView(origin=SOURCE_PINHOLE, contents=["$origin/**", f"{PERSON}/**", f"- {DETECTIONS}/**", f"- {SOURCE_PINHOLE}/crop"], name="Source"),
        column_shares=[3.0, 1.0],
    )
    rows: float = float(-(-num_views // min(num_views, 6)))
    return rrb.Blueprint(
        rrb.Vertical(top, _grid(num_views, pinhole_entity, "video"), row_shares=[2.0, max(1.0, rows / 2.0)]),
        _time_panel(VIDEO_TIME, playing=True),
        collapse_panels=True,
    )


def training_blueprint() -> rrb.Blueprint:
    """Phase 8 (the 4D person trains): a front and a side render every few hundred steps, the Gaussians in 3D, every
    loss term and the progress log."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial2DView(origin=TRAIN_PREVIEW_FRONT, name="Front view, as it trains"),
                    rrb.Spatial2DView(origin=TRAIN_PREVIEW_SIDE, name="Side view, as it trains"),
                ),
                rrb.Spatial3DView(origin=TRAIN_SPLATS, name="Gaussians (middle frame)"),
            ),
            rrb.Vertical(rrb.TimeSeriesView(origin=TRAIN_SCALARS, name="Losses"), rrb.TextLogView(origin=PROGRESS, name="Progress")),
            column_shares=[2.0, 1.0],
        ),
        _time_panel(TRAIN_TIMELINE, playing=False),
        collapse_panels=True,
    )


def mattes_blueprint(num_views: int) -> rrb.Blueprint:
    """Phase 6 (the person's mattes): each generated view above its BiRefNet matte."""
    return rrb.Blueprint(
        rrb.Vertical(_grid(num_views, pinhole_entity, "video"), _grid(num_views, lambda view: f"{MATTES}/{view:02d}")),
        _time_panel(VIDEO_TIME, playing=False),
        collapse_panels=True,
    )


def prior_blueprint(num_views: int) -> rrb.Blueprint:
    """Phase 7 (the MoGe-2 prior): each view's depth above its normals."""
    return rrb.Blueprint(
        rrb.Vertical(_grid(num_views, lambda view: f"{PRIOR}/{view:02d}/depth"), _grid(num_views, lambda view: f"{PRIOR}/{view:02d}/normals")),
        _time_panel(VIDEO_TIME, playing=False),
        collapse_panels=True,
    )


def person_blueprint(rig: CameraRig) -> rrb.Blueprint:
    """``result_blueprint`` with the trained 4D person in 3D. The 3D view looks from between the first two cameras, just
    inside the ring (:data:`PERSON_EYE_DISTANCE`; no frustum in front of the person), and leaves out the body and every
    image plane, which would cover the person."""
    target: Float64[ndarray, " 3"] = np.array([0.0, PERSON_MIDDLE_HEIGHT, 0.0])
    positions: list[Float64[ndarray, " 3"]] = [camera.world_T_cam[:3, 3] for camera in rig.cameras[:2]]
    between: Float64[ndarray, " 3"] = np.mean(positions, axis=0) - target
    distance: float = float(np.linalg.norm(positions[0] - target))
    eye: Float64[ndarray, " 3"] = target + PERSON_EYE_DISTANCE * distance * between / max(float(np.linalg.norm(between)), 1e-6)
    person: rrb.Spatial3DView = rrb.Spatial3DView(
        origin="/world",
        contents=["+ $origin/**", *HIDDEN_IN_3D, f"- {PERSON}/**", f"- {SOURCE_PINHOLE}/video", *(f"- {pinhole_entity(camera.camera_id)}/video" for camera in rig.cameras)],
        name="4D person",
        eye_controls=rrb.EyeControls3D(position=eye.tolist(), look_target=target.tolist(), eye_up=[0.0, 1.0, 0.0]),
    )
    return result_blueprint(len(rig.cameras), person)


CATALOG_VIEWS: int = 6
"""The view count the dataset's named layouts are built for (a dataset blueprint names its cameras one by one)."""
DETECT_LAYOUT: str = "1 Detect"
BODY_LAYOUT: str = "2 Body"
SKELETONS_LAYOUT: str = "3 Skeletons"
DENOISING_LAYOUT: str = "4 Denoising"
VIEWS_LAYOUT: str = "5 Views"
MATTES_LAYOUT: str = "6 Mattes"
PRIOR_LAYOUT: str = "7 MoGe-2 prior"
TRAINING_LAYOUT: str = "8 Training"
PERSON_LAYOUT: str = "9 4D person"
"""The stage layouts' names on the catalog: numbered in stage order, so the viewer's dropdown lists them in order."""


def stage_layout(name: str, num_views: int, rig: CameraRig | None = None, references: int = 0) -> rrb.Blueprint:
    """The layout a stage shows live and the dataset carries by ``name``: one source for both.

    Raises:
        ValueError: For an unknown name, or the person's layout without the rig it looks from.
    """
    match name:
        case "1 Detect":
            return motion_blueprint()
        case "2 Body":
            return body_blueprint()
        case "3 Skeletons":
            return skeleton_blueprint(num_views)
        case "4 Denoising":
            return diffusion_blueprint(num_views, references)
        case "5 Views":
            return result_blueprint(num_views)
        case "6 Mattes":
            return mattes_blueprint(num_views)
        case "7 MoGe-2 prior":
            return prior_blueprint(num_views)
        case "8 Training":
            return training_blueprint()
        case "9 4D person" if rig is not None:
            return person_blueprint(rig)
    raise ValueError(f"no stage layout {name!r} (the person's needs its camera rig)")


def stage_layouts(num_views: int, person_rig: CameraRig | None, references: int = 0) -> list[tuple[str, rrb.Blueprint]]:
    """Every stage's layout by name, in stage order; the person's two only with ``person_rig`` (the 4D person view
    looks from between its first two cameras). The last one is the run's final layout."""
    names: tuple[str, ...] = (DETECT_LAYOUT, BODY_LAYOUT, SKELETONS_LAYOUT, DENOISING_LAYOUT, VIEWS_LAYOUT)
    if person_rig is not None:
        names += (MATTES_LAYOUT, PRIOR_LAYOUT, TRAINING_LAYOUT, PERSON_LAYOUT)
    return [(name, stage_layout(name, num_views, person_rig, references)) for name in names]


def log_matte(view: int, mattes: UInt8[Tensor, "frames h w"], fps: Fraction, recording: rr.RecordingStream) -> None:
    """One view's BiRefNet mattes (encoded where they are: NVENC for GPU mattes)."""
    _log_clip_frames(mattes[:, None].expand(-1, 3, -1, -1), fps, recording, f"{MATTES}/{view:02d}/video")


def log_prior_view(
    view: int, depth: Float16[Tensor, "frames h w"], normals: UInt8[Tensor, "frames h w 3"], fps: Fraction, recording: rr.RecordingStream
) -> None:
    """One view's MoGe-2 depth (turbo, over the view's own 1-99 % range) and normals, at half size, coloured and encoded
    on the maps' device (the GPU)."""
    height, width = depth.shape[1] // 4 * 2, depth.shape[2] // 4 * 2  # half size, even sides (4:2:0 H.264)
    metres: Float32[Tensor, "frames h w"] = depth[:, ::2, ::2][:, :height, :width].float()  # sliced before widening
    valid: Float32[Tensor, " n"] = metres[metres > 0]
    lo, hi = percentiles(valid, (1.0, 99.0)) if valid.numel() else (0.0, 1.0)
    _log_clip_frames(turbo_depth(metres, lo, hi).permute(0, 3, 1, 2), fps, recording, f"{PRIOR}/{view:02d}/depth/video")
    half: UInt8[Tensor, "frames h w 3"] = normals[:, ::2, ::2][:, :height, :width]
    _log_clip_frames(half.permute(0, 3, 1, 2), fps, recording, f"{PRIOR}/{view:02d}/normals/video")


@dataclass(frozen=True, slots=True)
class TrainStep:
    """What a training step hands over to show, still on the GPU: the training thread only renders and copies on the
    device; the logging thread encodes and copies to the host."""

    step: int
    scalars: dict[str, tuple[int, float]]
    """Each trainer scalar's latest ``(step, value)``; empty between reports."""
    renders: dict[str, UInt8[Tensor, "h w 3"]]
    """Renders by entity (front, side); empty between previews."""
    snapshot: DeviceSplats | None
    """The most opaque Gaussians at the clip's middle frame; None between snapshots."""
    histories: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    """Whole ``(step, value)`` series the trainer only hands over at the end (the prior loss's terms)."""

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        """The GPU tensors the step hands over (for the logging thread's stream to wait on)."""
        return (*self.renders.values(), *(() if self.snapshot is None else self.snapshot.tensors))


def jpeg_images(images: UInt8[Tensor, "n 3 h w"] | list[UInt8[Tensor, "3 h w"]], quality: int = 85) -> list[rr.EncodedImage]:
    """Images as JPEG ``EncodedImage`` s, encoded where they are (nvJPEG for GPU images): only the bytes come back."""
    from torchvision.io import encode_jpeg

    return [rr.EncodedImage(contents=data.cpu().numpy().tobytes(), media_type="image/jpeg") for data in encode_jpeg(list(images), quality=quality)]


def log_train_step(step: TrainStep, recording: rr.RecordingStream) -> None:
    """One training step's scalars, JPEG renders and snapshot, on ``train_step``."""
    for name, (at, value) in step.scalars.items():
        recording.set_time(TRAIN_TIMELINE, sequence=at)
        recording.log(f"{TRAIN_SCALARS}/{name}", rr.Scalars(value))
    for name, series in step.histories.items():
        recording.send_columns(
            f"{TRAIN_SCALARS}/{name}",
            indexes=[rr.TimeColumn(TRAIN_TIMELINE, sequence=[at for at, _ in series])],
            columns=rr.Scalars.columns(scalars=[value for _, value in series]),
        )
    recording.set_time(TRAIN_TIMELINE, sequence=step.step)
    if step.renders:
        for entity, image in zip(step.renders, jpeg_images([rgb.permute(2, 0, 1) for rgb in step.renders.values()]), strict=True):
            recording.log(entity, image)
    if step.snapshot is not None:
        splats: FrameSplats = step.snapshot.to_host()
        recording.log(TRAIN_SPLATS, rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)  # outside /world: its own up axis
        recording.log(TRAIN_SPLATS, rr.GaussianSplats3D(splats.centers, scales=splats.scales, quaternions=splats.quaternions, colors=splats.colors))
    recording.reset_time()


def _log_clip_frames(
    frames: Iterator[ndarray] | tuple[ndarray, ...] | Tensor, fps: Fraction, recording: rr.RecordingStream, entity: str = f"{SOURCE_PINHOLE}/video"
) -> None:
    """Frames of the canonical clip at ``entity`` (by default the source camera's), frame k at k / fps: the clock of the
    body and the generated views.

    ``frames``: RGB uint8 ``[frames, 3, h, w]`` (GPU frames are encoded on NVENC and never leave the GPU) or host
    ``[h, w, 3]`` arrays. Encoded once as 4:2:0 H.264 without B-frames, which every Rerun viewer decodes (the browser's
    too) and which the recording takes packet for packet.
    """
    video: Tensor = frames if isinstance(frames, Tensor) else torch.from_numpy(np.stack(list(frames))).permute(0, 3, 1, 2)
    log_video_frames(video, Path(entity), float(fps), VIDEO_TIME, recording=recording, frame_index=FRAME_INDEX)


def log_canonical_clip(clip: CanonicalClip, recording: rr.RecordingStream) -> None:
    """Log upstream's canonical clip (its 121 frames from ``start_time``, as the pipeline's stage record hands them over:
    the decoded frames, on the GPU)."""
    _log_clip_frames(clip.pixels, clip.fps, recording)


def log_input_clip(video: Path, record: InputRecord, recording: rr.RecordingStream) -> None:
    """Cut a finished run's canonical clip from its input video again (upstream's own sampling, on NVDEC) and log it."""
    from fdanyone.video import decode_canonical_clip

    canonical = decode_canonical_clip(video, num_frames=record.num_frames, start_time=record.start_time_seconds, fps=record.frame_rate)
    _log_clip_frames(canonical.pixels, canonical.fps, recording)


def log_cameras(rig: CameraRig, output_dir: Path, recording: rr.RecordingStream) -> None:
    """Every generated view's camera and video."""
    log_rig(rig.cameras, recording)
    log_view_videos(rig, output_dir, recording)


def log_run(output_dir: Path, video: Path | None, models: Path, recording: rr.RecordingStream) -> RunMetadata:
    """Log a finished run directory: body, source camera (+ the input clip when given) and every generated view."""
    metadata: RunMetadata = read_run_metadata(output_dir)
    rig: CameraRig = read_camera_rig(output_dir)
    recording.send_blueprint(result_blueprint(len(rig.cameras)))
    recording.log("/world", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
    log_body(load_body(output_dir, models), float(metadata.input.frame_rate), recording)
    if video is not None:
        log_input_clip(video, metadata.input, recording)
    log_cameras(rig, output_dir, recording)
    return metadata
