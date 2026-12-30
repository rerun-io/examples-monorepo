"""GSI RoboCap-10k, our layers: ``base``, ``pose`` and ``projections`` from one ``Episode``, and the trail overrides.

The hands live in GSI's rig frame; the world-frame layers move them by each frame's SLAM pose (NaN on a dropout), and
the projections go through each view's shipped pinhole, which needs no SLAM. See docs/gsi-robocap.md.
"""

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from rerun.encodings import EntityPathLike
from simplecv.catalog_rig_layout import clock_component
from simplecv.rerun_walk_path import path_indices

from dataforge import blueprints, hands, projections, schema, writing
from dataforge.gsi.source import (
    CALIBRATION_IN_ENTITIES,
    FLU_R_RDF,
    FRAME,
    RIG,
    RUN_SOURCE,
    SIDES,
    SOURCE_SIZE,
    VIEWS,
    Episode,
    Streams,
    episode_start_ns,
    gsi_video_path,
    rig_stream,
    static_value,
)
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    TRAJECTORY_COLOR,
    TRAJECTORY_RADIUS_UI_POINTS,
    annotation_context,
    frame_index_column,
    log_camera_source,
    log_dense_pose_track,
    log_rig_node,
    log_trail_segments,
    time_column,
)

POSE_LAYER: str = "pose"
"""Hand keypoints, wrists, confidence and MANO records; the name DAS-Ego's pose layer uses."""

_RDF_TURN: Float64[ndarray, "4 4"] = np.eye(4)
_RDF_TURN[:3, :3] = FLU_R_RDF
"""4x4 FLU-to-RDF basis turn folded into rig and camera transforms."""


def to_world(world_T_rig: Float64[ndarray, "f 4 4"], points: Float32[ndarray, "f k 3"]) -> Float32[ndarray, "f k 3"]:
    """Rig-frame points of every frame in the world frame."""
    moved: Float64[ndarray, "f k 3"] = np.einsum("fij,fkj->fki", world_T_rig[:, :3, :3], points.astype(np.float64)) + world_T_rig[:, None, :3, 3]
    return moved.astype(np.float32)


def coco133(joints: Float32[ndarray, "f 2 21 d"]) -> Float32[ndarray, "f 133 d"]:
    """GSI's joints in their COCO-133 hand slots (91-111 left, 112-132 right); nothing derived."""
    return hands.coco133_from_coco_hands_batch(joints)


def usable_confidence(episode: Episode) -> Float32[ndarray, "f 133"]:
    """Per-joint confidence from GSI's per-hand is_usable: 1.0 on every joint of a usable hand, 0.0 on an unusable one (GSI ships no
    keypoint score, and Pablo chose not to invent one)."""
    return hands.coco133_scores_from_hands(episode.usable.astype(np.float32))


def write_pose_layer(recording: rr.RecordingStream, episode: Episode) -> None:
    """The ``pose`` layer: COCO-133 hand keypoints and both wrists in the world, each hand's confidence and GSI's MANO record."""
    world_keypoints: Float32[ndarray, "f 2 21 3"] = to_world(episode.world_T_rig, episode.rig_keypoints.reshape(len(episode.frames), -1, 3)).reshape(-1, 2, 21, 3)
    hands.log_keypoints3d(recording, times_ns=episode.times_ns, frame_indices=episode.frames, positions=coco133(world_keypoints), confidence=usable_confidence(episode))
    indexes: list[rr.TimeColumn] = [time_column(episode.times_ns), frame_index_column(episode.frames)]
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
            keypoint_confidence="GSI's per-hand is_usable on every joint: 1.0 usable, 0.0 not (GSI ships no keypoint score)",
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
    targets: list[tuple[str, projections.ProjectionCamera]] = [
        (
            schema.coco133_uv_projected_path(RIG, cam),
            projections.ProjectionCamera(
                pose=projections.StaticPose.from_world_T_cam(episode.rig_T_cams[cam] @ _RDF_TURN),
                lens=projections.BrownConradyLens(K=episode.intrinsics[cam], distortion=None, size=SOURCE_SIZE),
            ),
        )
        for cam in range(len(VIEWS))
    ]
    hands.log_projections_property(recording, camera_model="pinhole", calibration_source="GSI's Pinhole per view (= /meta/calibration K)")
    projections.write_projections_layer(
        recording,
        targets,
        rig_coco,
        times_ns=episode.times_ns,
        frame_indices=episode.frames,
        confidence=usable_confidence(episode),
    )


def trail_overrides() -> dict[EntityPathLike, rrb.VisibleTimeRanges | rr.LineStrips3D]:
    """The SLAM trail through the shared cursor window over the whole path, drawn thin and dim."""
    return {
        schema.trail_path(RUN_SOURCE): blueprints.cursor_window(blueprints.TRAIL_WINDOW_S),
        schema.trajectory_path(RUN_SOURCE): rr.LineStrips3D.from_fields(
            colors=blueprints.DIM_TRAJECTORY_COLOR, radii=rr.Radius.ui_points(blueprints.DIM_TRAJECTORY_RADIUS_UI_POINTS)
        ),
    }


def write_video_pointers(recording: rr.RecordingStream, track: Episode) -> None:
    """Each camera's video as a pointer to GSI's stream, which holds a sample per frame from ``video_time`` 0; readers follow it.

    The pointer's static ``clock_component`` values name GSI's clocks for ours (``simplecv.catalog_video_reader.video_source``),
    and the link puts our projections in GSI's image frame (both pinholes are the same lens), so a view of GSI's video draws them.
    """
    for cam in range(len(VIEWS)):
        rr.log(
            schema.video_path(RIG, cam),
            rr.VideoFrameReference.from_fields(video_reference=gsi_video_path(cam)),
            rr.AnyValues(**{clock_component(schema.TIMELINE): schema.CAPTURE_TIMELINE, clock_component(schema.FRAME_INDEX): FRAME}),  # pyrefly: ignore[bad-argument-type]  # an unpacked str dict could, to pyrefly, fill drop_untyped_nones
            static=True,
            recording=recording,
        )
        rr.send_columns(
            schema.video_path(RIG, cam),
            indexes=[time_column(track.times_ns), frame_index_column(track.frames)],
            columns=rr.VideoFrameReference.columns_nanos(track.times_ns - track.times_ns[0]),
            recording=recording,
        )
        rr.log(schema.coco133_uv_projected_path(RIG, cam), rr.CoordinateFrame(f"tf#{gsi_video_path(cam)}"), static=True, recording=recording)


def write_base_layer(
    recording: rr.RecordingStream,
    identity: SequenceIdentity,
    streams: Streams,
    shipped: rrc.ChunkStore,
    track: Episode,
    *,
    rig_name: str,
    capture: dict[str, str | int | float],
) -> None:
    """The ``base`` layer: the rig and its six cameras with GSI's pinholes (``rig_stream``), pointers to GSI's videos
    (``write_video_pointers``), the dense rig pose, the SLAM path and trail, GSI's episode properties and start time, its
    calibration extras and the capture properties.

    Args:
        recording: The base layer's recording.
        identity: The segment.
        streams: The shipped episode rrd (``episode_streams``): its cameras and SLAM index.
        shipped: The episode's ``shipped_store``: calibration, episode properties and start time.
        track: The episode read column-wise (``read_episode``).
        rig_name: The rig node's name.
        capture: The release's own ``property:capture:*`` fields, beside the ones every GSI release states.
    """
    start_ns: int = episode_start_ns(shipped)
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
    recording.send_chunks(rig_stream(streams, start_ns))
    write_video_pointers(recording, track)
    # world_T_rig of the RDF rig frame (GSI's pose · FLU_R_RDF), dense: a SLAM dropout is a NaN row, which hides the rig.
    log_dense_pose_track(recording, schema.rig_path(RIG), times_ns=track.times_ns, frame_indices=track.frames, transforms=track.world_T_rig @ _RDF_TURN)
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
    recording.send_chunks(shipped.stream().filter(content="/__properties", components="RecordingInfo:start_time"))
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
