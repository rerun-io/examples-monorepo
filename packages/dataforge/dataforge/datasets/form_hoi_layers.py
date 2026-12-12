"""FORM-HOI layer writers: base (four RGB views, calibration, ground plane, quality flags, properties) and the object layers."""

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float32, Float64
from numpy import ndarray
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.rerun_log_utils import floor_mesh

from dataforge import objects, schema, writing
from dataforge.datasets.form_hoi_source import CLOCK_SOURCE, SOURCE_REVISION, FormHoiEpisode
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import frame_index_column, log_camera_node, log_camera_source, log_rig_node, log_video_stream, time_column
from dataforge.video_encoding import AV1_GOP

VIDEO_GOP: int = AV1_GOP
"""Keyframe interval of the colour re-encode (2 s at 30 Hz): the release's own 250-frame GOPs made every seek decode up to
250 frames per view before it showed the new frame."""
QUALITY_PATH: str = "/world/gt/quality/failure"
"""Per-frame 1.0 inside a ``failure_segments.json`` interval, 0.0 outside, so the flags plot and filter on the timeline."""
GROUND_PATH: str = "/world/gt/ground_plane"
"""The shipped floor plane, drawn as a grid around the front camera's view."""
GROUND_HALF_EXTENT_M: float = 4.0
"""Half size of the drawn floor grid: the four cameras stand about 3 m from the rig centre."""
GROUND_STEP_M: float = 0.5
"""Spacing of the floor grid lines."""
FLOOR_LAYER: str = "floor"
"""The solid floor (``write_floor``), a layer of its own: a few hundred bytes, written without touching the base layer
(which holds the video and is immutable once registered)."""
FLOOR_PATH: str = "/world/gt/floor"
"""The solid floor quad on the shipped floor plane; the default 3D view draws it instead of the base layer's grid."""


def ground_grid(plane: tuple[float, float, float, float], centre: Float64[ndarray, "3"]) -> list[Float32[ndarray, "2 3"]]:
    """Grid segments on ``A x + B y + C z + D = 0`` around the projection of ``centre`` onto the plane."""
    normal: Float64[ndarray, "3"] = np.asarray(plane[:3], dtype=np.float64)
    scale: float = float(np.linalg.norm(normal))
    normal = normal / scale
    offset: float = plane[3] / scale
    origin: Float64[ndarray, "3"] = centre - (normal @ centre + offset) * normal
    u: Float64[ndarray, "3"] = np.cross(normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v: Float64[ndarray, "3"] = np.cross(normal, u)
    ticks: Float64[ndarray, "k"] = np.arange(-GROUND_HALF_EXTENT_M, GROUND_HALF_EXTENT_M + 1e-9, GROUND_STEP_M)
    lines: list[Float32[ndarray, "2 3"]] = []
    for t in ticks:
        lines.append(np.stack([origin + t * u - GROUND_HALF_EXTENT_M * v, origin + t * u + GROUND_HALF_EXTENT_M * v]).astype(np.float32))
        lines.append(np.stack([origin + t * v - GROUND_HALF_EXTENT_M * u, origin + t * v + GROUND_HALF_EXTENT_M * u]).astype(np.float32))
    return lines


def write_base(recording: rr.RecordingStream, episode: FormHoiEpisode, identity: SequenceIdentity) -> None:
    """The four colour views remuxed through ``Mp4Reader`` (the H.264 sources carry B-frames, so it re-encodes them on
    NVENC), the rectified calibration, the floor, the quality flags and the episode properties.

    The world is the front camera's OpenCV frame (x right, y down, z forward), as edex, the object poses and both body
    models give it.
    """
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True, recording=recording)
    resolutions: list[str] = []
    for camera in episode.cameras:
        log_rig_node(recording, camera.rig, reference=None, num_cameras=1, name=camera.name, kind="exo")
        parameters: PinholeParameters = PinholeParameters(
            name=camera.name,
            extrinsics=Extrinsics(world_R_cam=camera.world_T_cam[:3, :3], world_t_cam=camera.world_T_cam[:3, 3]),
            intrinsics=Intrinsics.from_k_matrix(camera_conventions="RDF", k_matrix=camera.K, width=camera.width, height=camera.height),
        )
        log_camera_node(recording, camera.rig, 0, parameters, name=camera.name, kind="rgb", image_plane_distance=0.3)
        resolutions.append(
            log_camera_source(recording, camera.rig, 0, name=camera.name, source_width=camera.width, source_height=camera.height, video_codec="h264", gop=VIDEO_GOP)
        )
        samples: int = log_video_stream(
            recording,
            episode.video_path(camera.view),
            schema.video_path(camera.rig, 0),
            times_ns=episode.times_ns,
            frame_indices=episode.frame_indices,
            gop=VIDEO_GOP,
        )
        if samples != episode.count:
            raise ValueError(f"{episode.sequence_id}/{camera.name}: {samples} video samples, expected {episode.count}")
    centre: Float64[ndarray, "3"] = np.mean([camera.world_T_cam[:3, 3] for camera in episode.cameras], axis=0)
    rr.log(
        GROUND_PATH,
        rr.LineStrips3D(ground_grid(episode.ground_plane.plane, centre), colors=[(128, 128, 128)], radii=0.003),
        static=True,
        recording=recording,
    )
    rr.log(
        GROUND_PATH,
        rr.AnyValues(
            plane=pa.array(episode.ground_plane.plane, type=pa.float64()), foot_plane_dist_median_m=episode.ground_plane.foot_plane_dist_stats.median
        ),
        static=True,
        recording=recording,
    )
    flagged: Float32[ndarray, "n"] = episode.failure_mask().astype(np.float32)
    rr.send_columns(
        QUALITY_PATH,
        indexes=[time_column(episode.times_ns), frame_index_column(episode.frame_indices)],
        columns=rr.Scalars.columns(scalars=flagged),
        recording=recording,
    )
    segments = episode.failure_segments
    rr.log(
        QUALITY_PATH,
        rr.AnyValues(
            segment_ids=pa.array([segment.id for segment in segments], type=pa.string()),
            categories=pa.array([segment.failure_category for segment in segments], type=pa.string()),
            reasons=pa.array([segment.reason for segment in segments], type=pa.string()),
            start_frames=pa.array([segment.start_frame for segment in segments], type=pa.int64()),
            end_frames=pa.array([segment.end_frame for segment in segments], type=pa.int64()),
        ),
        static=True,
        recording=recording,
    )
    writing.send_capture_properties(
        recording,
        identity,
        num_frames=episode.count,
        num_cameras=len(episode.cameras),
        source_revision=SOURCE_REVISION,
        clock_source=CLOCK_SOURCE,
        source_resolution=pa.array(resolutions),
        task=episode.metadata.action_desc,
    )
    metadata = episode.metadata
    recording.send_property(
        "episode",
        rr.AnyValues(
            object_id=metadata.object.id,
            object_prompt=metadata.object.prompt,
            person_id=metadata.person.id,
            rig_name=metadata.rig_name,
            calibration=metadata.calib_seq_name,
            record_datetime=metadata.record_datetime or "",
            failure_segments=len(segments),
            failure_frames=int(flagged.sum()),
            valid_object_poses=int(episode.pose_valid.sum()),
        ),
    )


def object_transforms(episode: FormHoiEpisode) -> Float64[ndarray, "n 4 4"]:
    """``poses.npy`` with the rows ``pose_valid_mask.npy`` rejects set to NaN, so no invalid pose is drawn."""
    return np.where(episode.pose_valid[:, None, None], episode.object_poses, np.nan)


def write_object_pose(recording: rr.RecordingStream, episode: FormHoiEpisode) -> None:
    """The object's world pose per frame, confidence 1.0 where ``pose_valid_mask`` holds and 0.0 elsewhere."""
    objects.log_object_pose(
        recording,
        episode.metadata.object.id,
        times_ns=episode.times_ns,
        frame_indices=episode.frame_indices,
        transforms=object_transforms(episode),
        confidence=episode.pose_valid.astype(np.float32),
    )


def write_object_mesh(recording: rr.RecordingStream, episode: FormHoiEpisode) -> None:
    """The shipped metric textured mesh (object frame) as a static asset under the pose, hidden on invalid pose rows."""
    objects.log_object_mesh(
        recording,
        episode.metadata.object.id,
        times_ns=episode.times_ns,
        frame_indices=episode.frame_indices,
        asset=rr.Asset3D(contents=episode.object_mesh_path.read_bytes(), media_type="model/gltf-binary"),
        confidence=episode.pose_valid.astype(np.float32),
        posed=episode.pose_valid,
        trust_threshold=0.0,
    )


def write_floor(recording: rr.RecordingStream, episode: FormHoiEpisode) -> None:
    """The ``floor`` layer: one static semi-transparent quad on the shipped floor plane (``ground_plane.json``, the
    release's RANSAC fit), centred under the four cameras and reaching 2 m past the farthest (``simplecv`` ``floor_mesh``,
    shared with mamma)."""
    centres: Float64[ndarray, "n 3"] = np.array([camera.world_T_cam[:3, 3] for camera in episode.cameras])
    rr.log(FLOOR_PATH, floor_mesh(episode.ground_plane.plane, centres), static=True, recording=recording)
