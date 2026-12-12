"""FORM-HOI ``depth`` layer: each view's FFV1 inverse-depth MKV as a metric 10-bit AV1 ``DepthVideoStream``.

The release stores depth as lossless FFV1 ``gray16le`` (768x576, half the colour grid) of inverse depth,
``depth_m = 65535 / pixel - 1``, with pixel 0 meaning no depth. The decode comes from public pipeline code
(github.com/AlexWUrobot/v2d-track1, ``reconstruction/modules/v2d_common/datatypes.py`` at 04fba1fa), not from the
dataset card; it has no free parameter and was verified on the smoke segments (``DECODE_CHECKS``, docs/form-hoi.md).

No Rerun reader opens the MKV (``Mp4Reader`` stops at "MP4 demux: ftyp not found"), so the pixels come through PyAV
and go straight into the shared depth encoder: one lookup table maps every uint16 pixel to its code. The ``.h5``
sidecar holds only timing; ``Hdf5Reader`` reads its ``frame_pts`` to prove that frame ``i`` is at ``i / 30`` s.

The depth grid has its own camera node, ``cam_01`` (``kind = "depth"``): the depth video's 3D cloud back-projects
through the pinhole above it, and the half-resolution grid needs half-resolution intrinsics (``FormHoiCamera.depth_K``).
The node shares the colour camera's pose, and the cloud takes its colour from that camera's video.
"""

import functools
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float64, Int64, UInt16
from numpy import ndarray
from rerun.experimental import Hdf5Reader
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.depth_video import (
    CODE_MAX,
    DEPTH_CHUNK_FRAMES,
    DEPTH_ENCODE_FRAMES,
    DEPTH_GOP,
    DEPTH_QP,
    codes_from_meters,
    encode_depth_av1,
    log_depth_video,
)

from dataforge import paths, schema
from dataforge.datasets.form_hoi_source import DEPTH_SCALE, FormHoiCamera, FormHoiEpisode
from dataforge.logging_toolkit import log_camera_node

DEPTH_LAYER: str = paths.DEPTH_LAYER
"""Metric depth of the four views (dataforge's shared depth layer name)."""
DEPTH_CAM: int = 1
"""Camera node of each view's depth grid, after the colour camera ``cam_00``."""
INVERSE_DEPTH_SCALE: float = 65535.0
"""``depth_m = INVERSE_DEPTH_SCALE / pixel - 1``."""
DECODE: str = "depth_m = 65535 / pixel - 1; pixel 0 = no depth"
"""The decode as the layer property states it."""
DECODE_SOURCE: str = "github.com/AlexWUrobot/v2d-track1 reconstruction/modules/v2d_common/datatypes.py @ 04fba1fa"
"""Where the decode comes from: public pipeline code, not the dataset card."""
DECODE_STATUS: str = "verified on smoke (floor, cross-camera, body and object mesh)"
"""The decode's standing: the checks of ``DECODE_CHECKS`` hold with no free parameter."""
DECODE_CHECKS: str = (
    "smoke segments, median mm per view front/back/left/right: floor plane 2.7/11.5/5.2/46.7 (hook frame 0); "
    "object mesh at its pose 5.9/8.5/8.7/9.4 (hook) and 12.6/9.1/27.6/6.7 (trash can); "
    "SOMA body signed -9.5/-3.0/-3.8/-3.3 (hook); static background vs the other three clouds along the ray "
    "+3..+19 (back), 0..-3 (left), -9..-13 (right, about 3 cm across the ray, cause open)"
)
"""The residuals the decode was verified with (docs/form-hoi.md, "Layers and entities")."""
MM_PER_CODE: float = 10.0
"""Millimetres per depth-video code: codes reach 10.23 m, past the probes' farthest floor (9.55 m)."""
DEPTH_METER: float = 1000.0 / MM_PER_CODE
"""Codes per metre (``DepthVideoStream:meter``)."""
DEPTH_RANGE_CODES: tuple[float, float] = (0.0, 8.0 * DEPTH_METER)
"""Colormap range, in codes: 0-8 m, the people and objects (2-5 m) in its lower half and most of the floor inside it."""
IMAGE_PLANE_DISTANCE_M: float = 0.2
"""Depth frustum length, shorter than the colour camera's 0.3 m so the two stay apart."""
DECODE_THREADS: int = 4
"""FFV1 decoding threads per stream (libavcodec's slice threads)."""


@functools.cache
def code_lut() -> UInt16[ndarray, "65536"]:
    """Every uint16 inverse-depth pixel's code at ``DEPTH_METER``: pixel 0 (infinite depth, "no depth") and pixels so
    near that the depth rounds to code 0 are 0; depth past ``CODE_MAX / DEPTH_METER`` saturates at ``CODE_MAX``, as every
    dataforge depth video does. Read-only, as it is shared."""
    with np.errstate(divide="ignore"):
        metres: Float64[ndarray, "65536"] = INVERSE_DEPTH_SCALE / np.arange(65536, dtype=np.float64) - 1.0
    lut: UInt16[ndarray, "65536"] = codes_from_meters(metres, DEPTH_METER)
    lut.flags.writeable = False
    return lut


def depth_codes(pixels: UInt16[ndarray, "h w"]) -> UInt16[ndarray, "h w"]:
    """One shipped inverse-depth frame as depth-video codes."""
    return np.take(code_lut(), pixels)


def source_step_mm(depth_m: float) -> float:
    """Depth step of one shipped inverse-depth unit at ``depth_m``: ``d(depth)/d(pixel) = (depth + 1)^2 / 65535``."""
    return (depth_m + 1.0) ** 2 / INVERSE_DEPTH_SCALE * 1000.0


def iter_depth_pixels(path: Path) -> Iterator[UInt16[ndarray, "h w"]]:
    """The MKV's frames as uint16 inverse-depth pixels, in decode order (FFV1 is intra-only, so that is display order).

    Raises:
        ValueError: The stream is not ``gray16le``.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = DECODE_THREADS
        for frame in container.decode(stream):
            if frame.format.name != "gray16le":
                raise ValueError(f"{path}: depth frames are {frame.format.name}, not gray16le")
            yield frame.to_ndarray()


def sidecar_frame_pts_ms(path: Path) -> Int64[ndarray, "n"]:
    """``frame_pts`` (milliseconds) of a depth ``.h5`` sidecar, read through ``Hdf5Reader``."""
    stream = Hdf5Reader(path).stream(ignore_datasets=["/keyframe_indices"]).drop(content="/__hdf5_properties/**")
    parts: list[Int64[ndarray, "k"]] = [chunk.to_record_batch().column("frame_pts").flatten().to_numpy() for chunk in stream.to_chunks()]
    values: Int64[ndarray, "n"] = np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, dtype=np.int64)
    return values


def check_sidecar(episode: FormHoiEpisode, camera: FormHoiCamera) -> None:
    """The sidecar's ``frame_pts`` are the nominal clock rounded to milliseconds, so ``episode.times_ns`` (``i / 30`` s) is
    the depth's own timing, not an assumption.

    Raises:
        ValueError: The sidecar counts other frames, or a stamp is more than a millisecond off ``i / 30`` s.
    """
    path: Path = episode.depth_video_path(camera.view).parent / f"{camera.name}.h5"
    pts_ms: Int64[ndarray, "n"] = sidecar_frame_pts_ms(path)
    if pts_ms.shape != (episode.count,):
        raise ValueError(f"{path}: {pts_ms.size} frame_pts for {episode.count} frames")
    if np.abs(pts_ms * 1_000_000 - episode.times_ns).max(initial=0) > 1_000_000:
        raise ValueError(f"{path}: frame_pts differ from i / 30 s by more than 1 ms")


def depth_camera(camera: FormHoiCamera) -> PinholeParameters:
    """The depth grid's pinhole: ``depth_K`` at the colour camera's pose."""
    K: Float64[ndarray, "3 3"] = camera.depth_K
    return PinholeParameters(
        name=f"{camera.name}_depth",
        extrinsics=Extrinsics(world_R_cam=camera.world_T_cam[:3, :3], world_t_cam=camera.world_T_cam[:3, 3]),
        intrinsics=Intrinsics.from_focal_principal_point(
            camera_conventions="RDF", fl_x=float(K[0, 0]), fl_y=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
            width=camera.width // DEPTH_SCALE, height=camera.height // DEPTH_SCALE,
        ),
    )  # fmt: skip


def depth_path(camera: FormHoiCamera) -> str:
    """``/world/rig_NN/cam_01/pinhole/depth``."""
    return schema.depth_path(camera.rig, DEPTH_CAM)


def write_camera_depth(recording: rr.RecordingStream, episode: FormHoiEpisode, camera: FormHoiCamera) -> int:
    """One view's depth node and depth video, decoded and encoded ``DEPTH_ENCODE_FRAMES`` at a time (a batch decodes while
    the last one encodes), so memory stays at two batches of codes.

    Returns:
        Depth frames written.

    Raises:
        ValueError: The MKV holds another frame count than the episode, or its sidecar's timing disagrees.
    """
    check_sidecar(episode, camera)
    log_camera_node(
        recording, camera.rig, DEPTH_CAM, depth_camera(camera), name=f"{camera.name}_depth", kind="depth", image_plane_distance=IMAGE_PLANE_DISTANCE_M
    )
    times_ns: Int64[ndarray, "n"] = episode.times_ns
    frame_indices: Int64[ndarray, "n"] = episode.frame_indices
    written: int = 0

    def send(rows: slice, encoded: Future[list[bytes]]) -> None:
        samples: list[bytes] = encoded.result()
        if rows.stop > episode.count:
            raise ValueError(f"{episode.sequence_id}/{camera.name}: the depth MKV holds more than {episode.count} frames")
        log_depth_video(
            recording, depth_path(camera), samples, times_ns=times_ns[rows], frame_indices=frame_indices[rows], meter=DEPTH_METER,
            color_reference=schema.video_path(camera.rig, 0), chunk_frames=DEPTH_CHUNK_FRAMES, depth_range=DEPTH_RANGE_CODES, with_static=rows.start == 0,
        )  # fmt: skip

    pending: tuple[slice, Future[list[bytes]]] | None = None
    with ThreadPoolExecutor(max_workers=1) as encoder:
        for batch in batched(iter_depth_pixels(episode.depth_video_path(camera.view)), DEPTH_ENCODE_FRAMES):
            codes: list[UInt16[ndarray, "h w"]] = [depth_codes(pixels) for pixels in batch]
            if pending is not None:
                send(*pending)
            pending = (
                slice(written, written + len(codes)),
                encoder.submit(encode_depth_av1, codes, qp=DEPTH_QP, gop=DEPTH_GOP, scratch=paths.work_root()),
            )
            written += len(codes)
        if pending is not None:
            send(*pending)
    if written != episode.count:
        raise ValueError(f"{episode.sequence_id}/{camera.name}: {written} depth frames, expected {episode.count}")
    return written


def send_depth_property(recording: rr.RecordingStream, *, frames: int) -> None:
    """The ``depth`` recording property: the decode, its source and status, and what one code means."""
    recording.send_property(
        DEPTH_LAYER,
        rr.AnyValues(
            decode=pa.array([DECODE], type=pa.string()),
            decode_source=pa.array([DECODE_SOURCE], type=pa.string()),
            decode_status=pa.array([DECODE_STATUS], type=pa.string()),
            decode_checks=pa.array([DECODE_CHECKS], type=pa.string()),
            num_frames=pa.array([frames], type=pa.int64()),
            mm_per_code=pa.array([MM_PER_CODE], type=pa.float64()),
            range_m=pa.array([[MM_PER_CODE / 1000.0, CODE_MAX / DEPTH_METER]], type=pa.list_(pa.float64())),
            source_step_mm_at_2m=pa.array([source_step_mm(2.0)], type=pa.float64()),
            source_step_mm_at_8m=pa.array([source_step_mm(8.0)], type=pa.float64()),
            value=pa.array(
                [
                    f"z-depth along each view's optical axis, {MM_PER_CODE:g} mm per code at every depth; 0 is no depth; "
                    f"depth at or beyond {CODE_MAX / DEPTH_METER:.2f} m is stored as the top code (saturated)"
                ],
                type=pa.string(),
            ),
        ),
    )


def write_depth_layer(recording: rr.RecordingStream, episode: FormHoiEpisode) -> int:
    """The ``depth`` layer: for each view a ``cam_01`` depth node and its depth video on ``video_time`` and ``frame_index``.

    Returns:
        Depth frames written over all views.
    """
    frames: int = sum(write_camera_depth(recording, episode, camera) for camera in episode.cameras)
    send_depth_property(recording, frames=frames)
    return frames
