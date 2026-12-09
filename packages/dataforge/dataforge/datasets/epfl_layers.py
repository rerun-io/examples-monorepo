"""EPFL layer writers using shared camera, video and keypoint contracts."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float32, Float64, Int64
from numpy import ndarray
from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Intrinsics, PinholeParameters

from dataforge import hands, paths, projections, schema, writing
from dataforge.actions import Segment, active_labels, log_actions
from dataforge.datasets.epfl_source import (
    CAMERA_NAMES,
    CLOCK_SOURCE,
    EGO_RIG,
    EXO_CAMERAS,
    SOURCE_REVISION,
    EgoCamera,
    ExoCamera,
    FitBatch,
    FitSpec,
    PoseBatch,
    holo_batches,
)
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    annotation_context,
    frame_index_column,
    log_camera_node,
    log_camera_source,
    log_dense_pose_track,
    log_rig_node,
    log_video_stream,
    time_column,
)
from dataforge.timing import SequenceTimer
from dataforge.video_encoding import remux_prefix, work_dir


def write_base(
    recording: rr.RecordingStream,
    root: Path,
    cameras: dict[str, ExoCamera],
    ego_camera: EgoCamera,
    times: Int64[ndarray, "n"],
    source_count: int,
    identity: SequenceIdentity,
    actions: dict[str, list[Segment]],
    timer: SequenceTimer,
) -> None:
    """Remux AV1 and log calibration and dense HoloLens poses on the device clock."""
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, recording=recording)
    rr.log("/", annotation_context(), static=True, recording=recording)
    frames = np.arange(len(times), dtype=np.int64)
    resolutions: list[str] = []
    with work_dir("epfl-") as work:

        def write_camera(rig: int, name: str, calibration: ExoCamera | EgoCamera, transform: Float64[ndarray, "4 4"]) -> None:
            width, height = calibration.size
            camera = PinholeParameters(
                name=name,
                extrinsics=Extrinsics(world_R_cam=transform[:3, :3], world_t_cam=transform[:3, 3]),
                intrinsics=Intrinsics.from_focal_principal_point(
                    camera_conventions="RDF",
                    fl_x=float(calibration.K[0, 0]),
                    fl_y=float(calibration.K[1, 1]),
                    cx=float(calibration.K[0, 2]),
                    cy=float(calibration.K[1, 2]),
                    width=width,
                    height=height,
                ),
            )
            log_camera_node(
                recording,
                rig,
                0,
                camera,
                name=name,
                kind="rgb",
                image_plane_distance=0.05,
                camera_model=calibration.camera_model,
            )
            # The release's own AV1 bitstream is remuxed unchanged, so no cq/gop of ours to state.
            resolutions.append(log_camera_source(recording, rig, 0, name=name, source_width=width, source_height=height, video_codec="av1"))
            rr.log(schema.cam_path(rig, 0), rr.AnyValues(distortion=calibration.dist), static=True, recording=recording)
            clip = root / "videos" / f"{name}.mp4"
            if len(times) < source_count:
                prefix = work / f"{name}.mp4"
                with timer.stage("remux"):
                    remux_prefix(clip, prefix, len(times))
                clip = prefix
            with timer.stage("write:video"):
                log_video_stream(recording, clip, schema.video_path(rig, 0), times_ns=times, frame_indices=frames)
            if clip.parent == work:
                clip.unlink()

        for rig, name in enumerate(EXO_CAMERAS):
            log_rig_node(recording, rig, reference=None, num_cameras=1, name=name, kind="exo")
            write_camera(rig, name, cameras[name], np.linalg.inv(cameras[name].word2cam))
        log_rig_node(recording, EGO_RIG, reference=schema.CAM0_REFERENCE, num_cameras=1, name="hololens", kind="ego")
        write_camera(EGO_RIG, "hololens", ego_camera, np.eye(4))
    start = 0
    for transforms in holo_batches(root / "meta_data/holo_data_wpose.csv", len(times), total=source_count):
        stop = start + len(transforms)
        log_dense_pose_track(recording, schema.rig_path(EGO_RIG), times_ns=times[start:stop], frame_indices=frames[start:stop], transforms=transforms)
        start = stop
    writing.send_capture_properties(
        recording,
        identity,
        num_frames=len(times),
        num_cameras=len(CAMERA_NAMES),
        source_num_frames=source_count,
        source_revision=SOURCE_REVISION,
        clock_source=CLOCK_SOURCE,
        source_resolution=pa.array(resolutions),
        video_source="AV1 NVENC re-encode (CQ 38) of the Zenodo 15535461 release; same frame count",
        hololens_pose_note="Shipped noisy/drifting cam_T_world; missing poses are NaN, overlay misalignment is present in the source",
    )
    recording.send_property(
        "episode", rr.AnyValues(subject=identity.parts[1], split=identity.parts[0], activity=pa.array(sorted({s.text for s in actions["coarse"]})))
    )


def start_parameters(recording: rr.RecordingStream, specs: tuple[FitSpec, ...]) -> None:
    """State the source conventions once at each parameter entity."""
    for spec in specs:
        metadata: dict[str, str] = dict(root="Rh", translation_pivot="origin", source=spec.file)
        if spec.name == "body":
            metadata["gender"] = "neutral (assumed)"
        rr.log(spec.parameters_path, rr.AnyValues(use_pca=False, drop_untyped_nones=True, **metadata), static=True, recording=recording)


def log_parameters(
    recording: rr.RecordingStream, path: str, fits: FitBatch, times: Int64[ndarray, "n"], frames: Int64[ndarray, "n"]
) -> None:
    """Keep all raw parameters, including rejected fits and per-frame betas."""
    columns = {
        "poses": pa.FixedSizeListArray.from_arrays(pa.array(fits.poses.reshape(-1)), fits.poses.shape[1]),
        "Rh": pa.FixedSizeListArray.from_arrays(pa.array(fits.Rh.reshape(-1)), fits.Rh.shape[1]),
        "Th": pa.FixedSizeListArray.from_arrays(pa.array(fits.Th.reshape(-1)), fits.Th.shape[1]),
        "shapes": pa.FixedSizeListArray.from_arrays(pa.array(fits.shapes.reshape(-1)), fits.shapes.shape[1]),
    }
    rr.send_columns(path, indexes=[time_column(times), frame_index_column(frames)], columns=rr.AnyValues.columns(**columns), recording=recording)
    rr.send_columns(
        path + "/l2_dist",
        indexes=[time_column(times), frame_index_column(frames)],
        columns=rr.Scalars.columns(scalars=fits.l2_dist),
        recording=recording,
    )


def write_pose(
    recording: rr.RecordingStream, batch: PoseBatch, times: Int64[ndarray, "n"], frames: Int64[ndarray, "n"], *, specs: tuple[FitSpec, ...]
) -> None:
    """Write raw parameters for the fits owned by this layer."""
    for spec in specs:
        log_parameters(recording, spec.parameters_path, batch.fits[spec.name], times, frames)


def write_hand_pose(
    recording: rr.RecordingStream,
    batch: PoseBatch,
    times: Int64[ndarray, "n"],
    frames: Int64[ndarray, "n"],
    *,
    specs: tuple[FitSpec, ...],
    describe: bool = True,
) -> None:
    """The hand_pose layer owns joined COCO keypoints and the source frame id."""
    write_pose(recording, batch, times, frames, specs=specs)
    hands.log_keypoints3d(
        recording,
        times_ns=times,
        frame_indices=frames,
        describe=describe,
        positions=batch.positions,
        confidence=batch.confidence,
    )
    rr.send_columns(
        "/world/gt/rgb_frameid",
        indexes=[time_column(times), frame_index_column(frames)],
        columns=rr.Scalars.columns(scalars=batch.rgb_frameid.astype(np.float64)),
        recording=recording,
    )


def exo_projection_camera(camera: ExoCamera) -> projections.ProjectionCamera:
    """Wrap one static EPFL exo camera with its exact eight-coefficient Brown-Conrady lens."""
    return projections.ProjectionCamera(
        pose=projections.StaticPose(cam_T_world=camera.word2cam),
        lens=projections.BrownConradyLens(
            K=camera.K,
            distortion=BrownConradyDistortion(*(float(value) for value in camera.dist)),
            size=camera.size,
        ),
    )


def exo_projection_targets(cameras: dict[str, ExoCamera]) -> tuple[tuple[str, projections.ProjectionCamera], ...]:
    """Build static ``(entity_path, ProjectionCamera)`` targets once per session for all nine exo views."""
    return tuple(
        (schema.coco133_uv_projected_path(rig, 0), exo_projection_camera(cameras[name]))
        for rig, name in enumerate(EXO_CAMERAS)
    )


def project_keypoints(camera: ExoCamera, points: Float32[ndarray, "n 133 3"]) -> Float32[ndarray, "n 133 2"]:
    """Project through all eight coefficients; reject missing, behind and offscreen points."""
    return projections.project_points(exo_projection_camera(camera), points)


def write_projections(
    recording: rr.RecordingStream,
    targets: tuple[tuple[str, projections.ProjectionCamera], ...],
    batch: PoseBatch,
    times: Int64[ndarray, "n"],
    frames: Int64[ndarray, "n"],
    *,
    describe: bool = True,
) -> None:
    """Project every exo camera through its eight-coefficient lens with the shared projections writer."""
    if describe:
        hands.log_projections_property(recording, camera_model=ExoCamera.camera_model)
    projections.write_projections_layer(
        recording,
        targets,
        batch.positions,
        times_ns=times,
        frame_indices=frames,
        confidence=batch.confidence,
        describe=describe,
    )


def write_actions(recording: rr.RecordingStream, actions: dict[str, list[Segment]], times: Int64[ndarray, "n"]) -> None:
    """Log active fine/coarse sets and explicit empty documents at segment ends."""
    recording.send_property(paths.ACTIONS_LAYER, rr.AnyValues(clock_rule="seconds -> round(s*30) -> timestamps.txt[frame], clamped to source endpoints"))
    if not len(times):
        raise ValueError("actions need timestamps")
    for level, segments in actions.items():
        frames, texts = active_labels(segments, stop=len(times))
        log_actions(recording, level, times_ns=times[frames], frame_indices=frames, texts=texts)
