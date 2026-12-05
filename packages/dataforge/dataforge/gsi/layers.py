"""GSI RoboCap-10k, derived layers: ``base``, ``pose`` and ``projections`` from one ``Episode``, and the trail overrides.

The hands live in GSI's rig frame; the world-frame layers move them by each frame's SLAM pose (NaN on a dropout), and
the projections go through each view's shipped pinhole, which needs no SLAM. See docs/gsi-robocap.md.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from rerun.encodings import EntityPathLike
from simplecv.rerun_walk_path import path_indices
from simplecv.sensors.camera.base_camera import pixels_in_image

from dataforge import blueprints, hands, schema, writing
from dataforge.gsi.source import (
    CALIBRATION_IN_ENTITIES,
    FLU_R_RDF,
    RIG,
    RUN_SOURCE,
    SIDES,
    SOURCE_SIZE,
    VIEWS,
    Episode,
    base_stream,
    static_value,
)
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    TRAJECTORY_COLOR,
    TRAJECTORY_RADIUS_UI_POINTS,
    annotation_context,
    log_camera_source,
    log_dense_pose_track,
    log_rig_node,
    log_trail_segments,
    time_column,
)

POSE_LAYER: str = "pose"
"""Hand keypoints, wrists, confidence and MANO records; the name DAS-Ego's pose layer uses."""


def to_world(world_T_rig: Float64[ndarray, "f 4 4"], points: Float32[ndarray, "f k 3"]) -> Float32[ndarray, "f k 3"]:
    """Rig-frame points of every frame in the world frame."""
    moved: Float64[ndarray, "f k 3"] = np.einsum("fij,fkj->fki", world_T_rig[:, :3, :3], points.astype(np.float64)) + world_T_rig[:, None, :3, 3]
    return moved.astype(np.float32)


def coco133(joints: Float32[ndarray, "f 2 21 d"]) -> Float32[ndarray, "f 133 d"]:
    """GSI's joints in their COCO-133 hand slots (91-111 left, 112-132 right); nothing derived."""
    return np.stack([hands.coco133_from_coco_hands(frame) for frame in joints])


def project(rig_T_cam: Float64[ndarray, "4 4"], intrinsics: Float64[ndarray, "3 3"], points: Float32[ndarray, "f k 3"]) -> Float32[ndarray, "f k 2"]:
    """Rig-frame points through one view's shipped pinhole; NaN behind the camera or off the image."""
    cam_T_rig: Float64[ndarray, "4 4"] = np.linalg.inv(rig_T_cam)
    in_cam: Float64[ndarray, "f k 3"] = points.astype(np.float64) @ cam_T_rig[:3, :3].T + cam_T_rig[:3, 3]
    optical: Float64[ndarray, "f k 3"] = in_cam @ FLU_R_RDF
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels: Float64[ndarray, "f k 2"] = (optical @ intrinsics.T)[..., :2] / optical[..., 2:]
    flat: Float64[ndarray, "n 2"] = pixels.reshape(-1, 2)
    inside: Bool[ndarray, "n"] = pixels_in_image(flat, *SOURCE_SIZE) & (optical.reshape(-1, 3)[:, 2] > 0.0)
    return np.where(inside[:, None], flat, np.nan).reshape(pixels.shape).astype(np.float32)


def write_pose_layer(recording: rr.RecordingStream, episode: Episode) -> None:
    """The ``pose`` layer: COCO-133 hand keypoints and both wrists in the world, each hand's confidence and GSI's MANO record."""
    world_keypoints: Float32[ndarray, "f 2 21 3"] = to_world(episode.world_T_rig, episode.rig_keypoints.reshape(len(episode.frames), -1, 3)).reshape(-1, 2, 21, 3)
    hands.log_keypoints3d(recording, times_ns=episode.times_ns, frame_indices=episode.frames, positions=coco133(world_keypoints), confidence=None)
    indexes: list[rr.TimeColumn] = [time_column(episode.times_ns), rr.TimeColumn(schema.FRAME_INDEX, sequence=episode.frames)]
    for side_index, side in enumerate(SIDES):
        hands.log_hand_confidence(recording, side, times_ns=episode.times_ns, frame_indices=episode.frames, confidence=episode.usable[:, side_index].astype(np.float64))
        rig_R_wrist: Float64[ndarray, "f 3 3"] = np.asarray(episode.mano[f"global_orient_{side}"].flatten(), dtype=np.float64).reshape(-1, 3, 3)
        world_T_wrist: Float64[ndarray, "f 4 4"] = np.tile(np.eye(4), (len(episode.frames), 1, 1))
        world_T_wrist[:, :3, :3] = episode.world_T_rig[:, :3, :3] @ rig_R_wrist
        world_T_wrist[:, :3, 3] = world_keypoints[:, side_index, 0]
        log_dense_pose_track(recording, schema.hand_wrist_path(side), times_ns=episode.times_ns, frame_indices=episode.frames, transforms=world_T_wrist)
        rr.send_columns(
            schema.hand_mano_path(side),
            indexes=indexes,
            columns=rr.AnyValues.columns(**{name: episode.mano[f"{name}_{side}"] for name in ("hand_pose", "betas", "global_orient", "transl", "is_detected", "is_interpolated", "is_usable")}),
            recording=recording,
        )
    recording.send_property(
        POSE_LAYER,
        rr.AnyValues(
            keypoints="GSI's 21 joints per hand in COCO-133 slots 91-132 (GSI ships them in COCO-WholeBody hand order); no derived slots",
            keypoint_confidence="1.0 for every finite joint: GSI ships no keypoint score",
            hand_confidence="GSI's is_usable flag",
            wrist="translation = joint 0 in the world, rotation = world_R_rig · MANO global_orient",
            mano_frame="as shipped: global_orient and transl in GSI's rig frame (left_front, FLU), not the world",
            coverage_left=float(episode.usable[:, 0].mean()),
            coverage_right=float(episode.usable[:, 1].mean()),
        ),
    )


def write_projections_layer(recording: rr.RecordingStream, episode: Episode) -> None:
    """The ``projections`` layer: the COCO-133 hand keypoints through each view's shipped pinhole (GSI's videos are undistorted)."""
    rig_coco: Float32[ndarray, "f 133 3"] = coco133(episode.rig_keypoints)
    confidence: Float32[ndarray, "f 133"] = np.isfinite(rig_coco).all(axis=-1).astype(np.float32)

    def pixels_by_camera() -> Iterator[tuple[str, Float32[ndarray, "f 133 2"]]]:
        for cam in range(len(VIEWS)):
            yield schema.coco133_uv_projected_path(RIG, cam), project(episode.rig_T_cams[cam], episode.intrinsics[cam], rig_coco)

    hands.log_projections_property(recording, camera_model="pinhole", calibration_source="GSI's Pinhole per view (= /meta/calibration K)")
    hands.log_projections(recording, pixels_by_camera(), times_ns=episode.times_ns, frame_indices=episode.frames, confidence=confidence)


def trail_overrides() -> dict[EntityPathLike, rrb.VisibleTimeRanges | rr.LineStrips3D]:
    """The SLAM trail through the shared cursor window over the whole path, drawn thin and dim as in ``blueprints.rig_blueprint``'s follow view."""
    return {
        schema.trail_path(RUN_SOURCE): blueprints.cursor_window(blueprints.TRAIL_WINDOW_S),
        schema.trajectory_path(RUN_SOURCE): rr.LineStrips3D.from_fields(
            colors=blueprints.DIM_TRAJECTORY_COLOR, radii=rr.Radius.ui_points(blueprints.DIM_TRAJECTORY_RADIUS_UI_POINTS)
        ),
    }


def write_base_layer(
    recording: rr.RecordingStream,
    identity: SequenceIdentity,
    rrd: Path,
    track: Episode,
    *,
    rig_name: str,
    capture: dict[str, str | int | float],
) -> None:
    """The ``base`` layer: the rig and its six cameras with GSI's pinholes and H.265 samples (``base_stream``), the dense rig
    pose, the SLAM path and trail, GSI's episode properties and start time, its calibration extras and the capture properties.

    Args:
        recording: The base layer's recording.
        identity: The segment.
        rrd: The shipped episode rrd: cameras, calibration, episode properties and the SLAM index.
        track: The episode read column-wise (``read_episode``).
        rig_name: The rig node's name.
        capture: The release's own ``property:capture:*`` fields, beside the ones every GSI release states.
    """
    shipped: rrc.ChunkStore = rrc.RrdReader(rrd).stream().filter(content=["/meta/calibration", "/__properties/episode"]).collect()
    start_ns: int = int(static_value(shipped, "/__properties/episode", "start_ns")[0])
    frames: int = int(static_value(shipped, "/__properties/episode", "n_frames")[0])
    calibration: pa.Table = shipped.reader(index=None, contents="/meta/calibration").to_arrow_table()
    extras: dict[str, pa.Array] = {
        name.rsplit(":", 1)[1]: calibration.column(name).combine_chunks().flatten()
        for name in calibration.column_names
        if name.startswith("/meta/calibration:") and name.rsplit(":", 1)[1] not in CALIBRATION_IN_ENTITIES
    }
    rr.log("/", rr.ViewCoordinates.FLU, static=True, recording=recording)
    rr.log("/", annotation_context(), static=True, recording=recording)
    log_rig_node(recording, RIG, reference=schema.cam_path(RIG, 0).rsplit("/", 1)[1], num_cameras=len(VIEWS), name=rig_name, kind="ego")
    resolutions: list[str] = []
    for cam, view in enumerate(VIEWS):
        rr.log(schema.cam_path(RIG, cam), rr.AnyValues(name=view, kind="rgb", camera_model="pinhole"), static=True, recording=recording)
        resolutions.append(
            log_camera_source(recording, RIG, cam, name=view, source_width=SOURCE_SIZE[0], source_height=SOURCE_SIZE[1], video_codec="h265", source_num_frames=frames)
        )
    recording.send_chunks(base_stream(rrd, start_ns))  # streamed: no copy of the six videos in memory
    # world_T_rig of the RDF rig frame (GSI's pose · FLU_R_RDF), dense: a SLAM dropout is a NaN row, which hides the rig.
    rdf_turn: Float64[ndarray, "4 4"] = np.eye(4)
    rdf_turn[:3, :3] = FLU_R_RDF
    log_dense_pose_track(recording, schema.rig_path(RIG), times_ns=track.times_ns, frame_indices=track.frames, transforms=track.world_T_rig @ rdf_turn)
    # The rig origin is the same in both frames, so the path and trail read GSI's translations; a dropout frame has no point.
    # Both follow the camera-frame rule (``path_indices``, ``log_trail_segments``): GSI's SLAM pose is per video frame, so the
    # whole path keeps every pose and the trail has one row per pose.
    posed: Bool[ndarray, "f"] = track.posed
    pose_times: Int64[ndarray, "p"] = track.times_ns[posed]
    translations: Float64[ndarray, "p 3"] = track.world_T_rig[posed, :3, 3]
    rr.log(
        schema.trajectory_path(RUN_SOURCE),
        rr.LineStrips3D(
            [translations[path_indices(pose_times, track.times_ns)]], colors=TRAJECTORY_COLOR, radii=rr.Radius.ui_points(TRAJECTORY_RADIUS_UI_POINTS)
        ),
        static=True,
        recording=recording,
    )
    log_trail_segments(recording, schema.trail_path(RUN_SOURCE), times_ns=pose_times, translations_xyz=translations, frame_times_ns=track.times_ns)
    recording.send_chunks(shipped.stream().filter(content="/__properties/episode"))
    recording.send_chunks(rrc.RrdReader(rrd).stream().filter(content="/__properties", components="RecordingInfo:start_time"))
    recording.send_property("gsi_calibration", rr.AnyValues(**extras))
    writing.send_capture_properties(
        recording,
        identity,
        num_cameras=len(VIEWS),
        num_frames=frames,
        camera_names=",".join(VIEWS),
        slam_missing_frames=int((~track.posed).sum()),
        source_resolution=resolutions,
        **capture,
    )
