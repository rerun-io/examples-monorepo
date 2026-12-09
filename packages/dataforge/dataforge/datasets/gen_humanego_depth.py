"""Gen-HumanEgo ``depth`` layer: GenRobot's Ego-Depth on camera2, decoded from its PredZ codec into a 10-bit AV1 depth video.

``/robot0/sensor/camera2/depth`` ships one ``foxglove.CompressedImage`` per reference frame whose ``format`` is
``predz_i_zstd;dtype=float16``. ``/robot0/sensor/camera2/depth_info`` (one message) gives its size (512x416),
its own double-sphere lens (``K``, ``xi``, ``alpha``) and the codec, ``float16_predz_i_frame_zstd``. The codec,
read from GenRobot's ``das-datakit`` decoder: a zstd frame holding ``u32 mode_bytes, u32 size``, ``mode_bytes``
bytes the decoder skips, then one zigzag varint per pixel, row-major, the residual of the float16 bit pattern
against the prediction ``left + up - up_left`` (zero outside the image). That predictor inverts to a 2D prefix
sum, so a frame decodes with two ``cumsum`` calls. Values are metres along the optical axis (z-depth: the
datakit point cloud scales each double-sphere ray by ``depth / ray_z``); the fisheye border ships as NaN.

The frames are a ``DepthVideoStream`` (``simplecv.depth_video``), dataforge's one depth encoding: codes of
``MM_PER_CODE`` mm, 0 for no depth, depth beyond the last code saturated, 10-bit AV1 at ``DEPTH_QP``.

The depth image gets its own camera node, ``cam_06`` (``kind = "depth"``): it has its own lens and size, at
camera2's pose (the shipped depth is a resampling of camera2, ``frame_id = camera2_depth_predz``).

A 3D view back-projects depth through a plain ``Pinhole``, which would bend this fisheye depth. The
``depth_pinhole`` layer therefore resamples each frame onto an ideal pinhole grid (``PINHOLE_GRID``) on node
``cam_07``: every grid pixel takes the code of the double-sphere pixel its ray passes through. A point's z is
the same under either lens model, so only the pixel grid changes; the resampled codes are encoded again. It is
derived from the depth layer alone, so it never needs the MCAP.
"""

from __future__ import annotations

import struct
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float64, Int64, UInt8, UInt16
from numpy import ndarray
from serde import serde
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.depth_video import (
    DEPTH_CHUNK_FRAMES,
    DEPTH_GOP,
    DEPTH_QP,
    DepthVideo,
    codes_from_millimetres,
    encode_depth_av1,
    iter_depth_codes,
    log_depth_video,
    read_depth_video,
)

from dataforge import paths, schema
from dataforge.das_ego.layers import RIG, shipped_counts
from dataforge.das_ego.source import REFERENCE_CAMERA, CameraCalibration, DoubleSphere, EpisodeClock, EpisodeFile, rig_T_cam, topic_rows
from dataforge.logging_toolkit import log_camera_node

DEPTH_LAYER: str = paths.DEPTH_LAYER
"""Metric Ego-Depth of camera2, one image per reference frame (dataforge's shared depth layer name)."""
DEPTH_TOPIC: str = f"/robot0/sensor/camera{REFERENCE_CAMERA}/depth"
"""PredZ-compressed float16 depth."""
DEPTH_INFO_TOPIC: str = f"/robot0/sensor/camera{REFERENCE_CAMERA}/depth_info"
"""One ``foxglove.DepthInfo``: size, lens and codec of the depth stream."""
CONFIDENCE_VIS_TOPIC: str = f"/robot0/sensor/camera{REFERENCE_CAMERA}/conf_vis_compressed"
"""H.264 picture of the depth confidence over the image; a rendering, not data."""
DEPTH_VIS_TOPIC: str = "/robot0/sensor/depth/vis_compressed"
"""H.264 colour-mapped picture of the depth; a rendering of ``DEPTH_TOPIC``."""
DEPTH_TOPICS: tuple[str, ...] = (DEPTH_TOPIC, CONFIDENCE_VIS_TOPIC, DEPTH_VIS_TOPIC)
"""Image topics kept out of the sidecar: the depth lives in its layer, the two renderings are not ingested."""
DEPTH_CAM: int = 6
"""Camera node of the depth image, after the six RGB cameras."""
DEPTH_PINHOLE_LAYER: str = "depth_pinhole"
"""The depth resampled onto a pinhole grid, which a 3D view back-projects correctly."""
PINHOLE_CAM: int = 7
"""Camera node of the pinhole-resampled depth."""
CODEC: str = "float16_predz_i_frame_zstd"
"""The only depth codec dataforge decodes."""
IMAGE_PLANE_DISTANCE_M: float = 0.05
"""Frustum length, as the RGB cameras'."""
ZSTD_MAGIC: bytes = b"\x28\xb5\x2f\xfd"
"""Start of every zstd frame."""
UNITS_PER_METRE: float = 1000.0
"""Millimetres per metre: the shipped float16 metres are rounded to millimetres before they become codes."""
MM_PER_CODE: float = 4.0
"""Millimetres per depth-video code: codes reach 4.092 m."""
DEPTH_METER: float = UNITS_PER_METRE / MM_PER_CODE
"""Codes per metre (``DepthVideoStream:meter``)."""
DECODE_THREADS: int = 8
"""PredZ-decoding threads (zstd and numpy release the GIL)."""
ENCODE_FRAMES: int = 5 * DEPTH_CHUNK_FRAMES
"""Depth frames per NVENC encode, whole chunks: each encode starts a session (0.55 s on the Spark; one 1,495-frame encode
took 1.3 s, eight of 200 frames 5.5 s), and 1,000 frames of codes take 426 MB."""


@serde
@dataclass(frozen=True, slots=True)
class DepthInfo:
    """``foxglove.DepthInfo``; fields dataforge does not read (the per-frame stamps, the header) are allowed."""

    depth_topic: str
    """The topic it describes."""
    height: int
    """Decoded height, pixels."""
    width: int
    """Decoded width, pixels."""
    count: int
    """Depth frames in the episode."""
    K: list[float]
    """Intrinsics at the decoded size, 3x3 row-major."""
    xi: float
    """Double-sphere ``xi``."""
    alpha: float
    """Double-sphere ``alpha``."""
    codec: str
    """``float16_predz_i_frame_zstd``."""
    dtype: str
    """``float16``."""

    def __post_init__(self) -> None:
        if self.depth_topic != DEPTH_TOPIC:
            raise ValueError(f"depth_info describes {self.depth_topic!r}, not {DEPTH_TOPIC!r}")
        if self.codec != CODEC or self.dtype != "float16":
            raise ValueError(f"unsupported depth codec {self.codec!r} ({self.dtype}); dataforge decodes {CODEC!r}")
        if len(self.K) != 9:
            raise ValueError(f"K has 9 values, got {len(self.K)}")

    @property
    def coefficients(self) -> list[float]:
        """``[fx, fy, cx, cy, xi, alpha]``, the order camera2's ``camera_info.D`` uses."""
        return [self.K[0], self.K[4], self.K[2], self.K[5], self.xi, self.alpha]


def zstd_content_size(frame: bytes) -> int:
    """The decompressed size a zstd frame header declares (RFC 8878, 3.1.1.1).

    Raises:
        ValueError: The bytes are not a zstd frame, or its header leaves the size out.
    """
    if frame[:4] != ZSTD_MAGIC:
        raise ValueError("not a zstd frame")
    descriptor: int = frame[4]
    size_flag: int = descriptor >> 6
    single_segment: bool = bool(descriptor & 0x20)
    if size_flag == 0 and not single_segment:
        raise ValueError("the zstd frame header has no content size")
    offset: int = 5 + (0 if single_segment else 1) + (0, 1, 2, 4)[descriptor & 0x03]
    width: int = (1, 2, 4, 8)[size_flag]
    size: int = int.from_bytes(frame[offset : offset + width], "little")
    return size + 256 if width == 2 else size


def decode_predz(frame: bytes, *, height: int, width: int) -> UInt8[ndarray, "n"]:
    """One PredZ depth frame as the little-endian float16 bytes of its ``height x width`` image, bit for bit.

    Raises:
        ValueError: The frame does not hold exactly one residual per pixel.
    """
    raw: UInt8[ndarray, "m"] = np.frombuffer(pa.Codec("zstd").decompress(frame, decompressed_size=zstd_content_size(frame)), dtype=np.uint8)
    mode_bytes, size = struct.unpack_from("<II", raw, 0)
    if mode_bytes != (height * width + 7) // 8:
        raise ValueError(f"{mode_bytes} mode bytes for a {width}x{height} image")
    body: UInt8[ndarray, "k"] = raw[8 + mode_bytes : 8 + size]
    ends: Int64[ndarray, "p"] = np.flatnonzero(body < 0x80)
    if ends.size != height * width or (body.size and ends[-1] != body.size - 1):
        raise ValueError(f"{ends.size} residuals for a {width}x{height} image")
    starts: Int64[ndarray, "p"] = np.concatenate([[0], ends[:-1] + 1])
    shifts: Int64[ndarray, "k"] = (np.arange(body.size) - np.repeat(starts, ends - starts + 1)) * 7
    values: Int64[ndarray, "p"] = np.add.reduceat((body & 0x7F).astype(np.int64) << shifts, starts)  # each varint's bytes are contiguous
    residuals: Int64[ndarray, "p"] = np.where(values & 1, -((values + 1) >> 1), values >> 1)
    bits: UInt16[ndarray, "h w"] = (np.cumsum(np.cumsum(residuals.reshape(height, width), axis=0), axis=1) & 0xFFFF).astype("<u2")
    return bits.reshape(-1).view(np.uint8)


def millimetres(depth: ndarray) -> ndarray:
    """float16 metres as uint16 millimetres, rounded; NaN and non-positive depth become 0, "no depth".

    Raises:
        ValueError: A depth is beyond the 65.535 m a uint16 millimetre holds.
    """
    metres: ndarray = depth.astype(np.float32)
    valid = np.isfinite(metres) & (metres > 0)
    if np.any(metres[valid] * UNITS_PER_METRE > np.iinfo(np.uint16).max):
        raise ValueError(f"a depth of {metres[valid].max():.1f} m does not fit a uint16 millimetre")
    return np.where(valid, np.rint(metres * UNITS_PER_METRE), 0).astype(np.uint16)


def depth_codes(frame: bytes, info: DepthInfo) -> UInt16[ndarray, "h w"]:
    """One shipped PredZ frame as depth-video codes; the NaN border becomes 0, "no depth"."""
    metres: ndarray = decode_predz(frame, height=info.height, width=info.width).view(np.float16).reshape(info.height, info.width)
    return codes_from_millimetres(millimetres(metres), DEPTH_METER)


def depth_path() -> str:
    """``/world/rig_00/cam_06/pinhole/depth``."""
    return schema.depth_path(RIG, DEPTH_CAM)


def depth_camera(info: DepthInfo, calibration: CameraCalibration) -> PinholeParameters:
    """The depth image's frustum: its own focal lengths and principal point, at camera2's pose."""
    transform: Float64[ndarray, "4 4"] = rig_T_cam(calibration.T_b_c)
    return PinholeParameters(
        name="camera2_depth",
        extrinsics=Extrinsics(world_R_cam=transform[:3, :3], world_t_cam=transform[:3, 3]),
        intrinsics=Intrinsics.from_focal_principal_point(
            camera_conventions="RDF", fl_x=info.K[0], fl_y=info.K[4], cx=info.K[2], cy=info.K[5], height=info.height, width=info.width
        ),
    )


def log_depth_node(recording: rr.RecordingStream, *, calibration: CameraCalibration, info: DepthInfo) -> None:
    """The static part of the ``depth`` layer: camera node ``cam_06`` and its double-sphere coefficients."""
    log_camera_node(
        recording, RIG, DEPTH_CAM, depth_camera(info, calibration),
        name="camera2_depth", kind="depth", image_plane_distance=IMAGE_PLANE_DISTANCE_M, camera_model="ds",
    )  # fmt: skip
    rr.log(
        schema.cam_path(RIG, DEPTH_CAM),
        rr.AnyValues(ds_coefficients=pa.array([info.coefficients], type=pa.list_(pa.float64())), codec=info.codec, source_topic=DEPTH_TOPIC),
        static=True,
        recording=recording,
    )


def send_depth_property(recording: rr.RecordingStream, *, info: DepthInfo, frames: int) -> None:
    """The ``depth`` recording property: source, codec, frame count and what a value means."""
    recording.send_property(
        DEPTH_LAYER,
        rr.AnyValues(
            source_topic=pa.array([DEPTH_TOPIC], type=pa.string()),
            codec=pa.array([info.codec], type=pa.string()),
            num_frames=pa.array([frames], type=pa.int64()),
            value=pa.array(
                [f"z-depth along camera2's optical axis, {MM_PER_CODE:g} mm per code; 0 is no depth (the shipped NaN border)"], type=pa.string()
            ),
        ),
    )


def write_depth_layer(recording: rr.RecordingStream, mcap: Path, *, clock: EpisodeClock, calibration: CameraCalibration, info: DepthInfo) -> int:
    """The ``depth`` layer: the depth camera node and the shipped frames as a depth video on the episode clock, encoded
    ``ENCODE_FRAMES`` at a time so memory stays at two batches of codes.

    Returns:
        Depth frames written.

    Raises:
        ValueError: The MCAP's depth messages differ from its message count or from ``depth_info.count``.
    """
    stamps, messages = topic_rows(EpisodeFile(mcap), DEPTH_TOPIC)
    shipped: int = shipped_counts(mcap).get(DEPTH_TOPIC, 0)
    if len(stamps) != shipped or len(stamps) != info.count:
        raise ValueError(f"{mcap}: read {len(stamps)} depth frames, the MCAP holds {shipped} and depth_info counts {info.count}")
    log_depth_node(recording, calibration=calibration, info=info)
    frames: list[bytes] = messages.field("data").to_pylist()
    times_ns: Int64[ndarray, "n"] = clock.video_time_ns(stamps)
    frame_indices: Int64[ndarray, "n"] = clock.frame_indices(stamps)

    def send(rows: slice, encoded: Future[list[bytes]]) -> None:
        log_depth_video(
            recording, depth_path(), encoded.result(), times_ns=times_ns[rows], frame_indices=frame_indices[rows],
            meter=DEPTH_METER, color_reference=None, chunk_frames=DEPTH_CHUNK_FRAMES, with_static=rows.start == 0,
        )  # fmt: skip

    pending: tuple[slice, Future[list[bytes]]] | None = None
    with ThreadPoolExecutor(max_workers=DECODE_THREADS) as pool, ThreadPoolExecutor(max_workers=1) as encoder:
        for start in range(0, len(frames), ENCODE_FRAMES):  # a batch decodes while the last one encodes
            rows: slice = slice(start, start + ENCODE_FRAMES)
            codes: list[UInt16[ndarray, "h w"]] = list(pool.map(lambda frame: depth_codes(frame, info), frames[rows]))
            if pending is not None:
                send(*pending)
            pending = (rows, encoder.submit(encode_depth_av1, codes, qp=DEPTH_QP, gop=DEPTH_GOP, scratch=paths.work_root()))
        if pending is not None:
            send(*pending)
    send_depth_property(recording, info=info, frames=len(frames))
    return len(frames)


@dataclass(frozen=True, slots=True)
class PinholeGrid:
    """An ideal pinhole image centred on the optical axis, square pixels."""

    width: int
    """Pixels across."""
    height: int
    """Pixels down."""
    fov_deg: float
    """Horizontal field of view, degrees."""

    @property
    def focal(self) -> float:
        """Focal length in pixels."""
        return self.width / 2 / float(np.tan(np.radians(self.fov_deg) / 2))


PINHOLE_GRID: PinholeGrid = PinholeGrid(width=192, height=156, fov_deg=120.0)
"""About 30,000 points per frame over 120 x 103 degrees; the fisheye's far edges are left out."""


def pinhole_lookup(lens: DoubleSphere, grid: PinholeGrid, *, source_width: int, source_height: int) -> tuple[Int64[ndarray, "h w"], Int64[ndarray, "h w"]]:
    """For every grid pixel, the nearest source pixel its ray lands on through ``lens``; -1 where it lands on none."""
    v, u = np.mgrid[0 : grid.height, 0 : grid.width].astype(np.float64)
    rays: Float64[ndarray, "n 3"] = np.stack(
        [((u - grid.width / 2) / grid.focal).reshape(-1), ((v - grid.height / 2) / grid.focal).reshape(-1), np.ones(u.size)], axis=1
    )
    pixels: Float64[ndarray, "n 2"] = lens.project(rays)
    cols: Int64[ndarray, "n"] = np.rint(np.nan_to_num(pixels[:, 0], nan=-1.0)).astype(np.int64)
    rows: Int64[ndarray, "n"] = np.rint(np.nan_to_num(pixels[:, 1], nan=-1.0)).astype(np.int64)
    inside = (cols >= 0) & (cols < source_width) & (rows >= 0) & (rows < source_height)
    shape: tuple[int, int] = (grid.height, grid.width)
    return np.where(inside, rows, -1).reshape(shape), np.where(inside, cols, -1).reshape(shape)


def resample_depth(depth: ndarray, rows: Int64[ndarray, "h w"], cols: Int64[ndarray, "h w"]) -> ndarray:
    """A depth image on the lookup's grid, same dtype; 0 (no depth) where the grid pixel has no source pixel.

    Nearest-pixel resampling only picks values, so it never blends a hole (0) into a depth.
    """
    out: ndarray = np.zeros(rows.shape, dtype=depth.dtype)
    found = rows >= 0
    out[found] = depth[rows[found], cols[found]]
    return out


def pinhole_depth_path() -> str:
    """``/world/rig_00/cam_07/pinhole/depth``."""
    return schema.depth_path(RIG, PINHOLE_CAM)


def write_depth_pinhole_layer(recording: rr.RecordingStream, depth_rrd: Path, *, calibration: CameraCalibration, info: DepthInfo) -> None:
    """The ``depth_pinhole`` layer: the depth layer's frames resampled onto ``PINHOLE_GRID`` at camera2's pose, read from its rrd."""
    grid: PinholeGrid = PINHOLE_GRID
    grid_rows, grid_cols = pinhole_lookup(DoubleSphere.from_coefficients(info.coefficients), grid, source_width=info.width, source_height=info.height)
    transform: Float64[ndarray, "4 4"] = rig_T_cam(calibration.T_b_c)
    camera: PinholeParameters = PinholeParameters(
        name="camera2_depth_pinhole",
        extrinsics=Extrinsics(world_R_cam=transform[:3, :3], world_t_cam=transform[:3, 3]),
        intrinsics=Intrinsics.from_focal_principal_point(
            camera_conventions="RDF", fl_x=grid.focal, fl_y=grid.focal, cx=grid.width / 2, cy=grid.height / 2, height=grid.height, width=grid.width
        ),
    )
    log_camera_node(
        recording,
        RIG,
        PINHOLE_CAM,
        camera,
        name="camera2_depth_pinhole",
        kind="depth",
        image_plane_distance=IMAGE_PLANE_DISTANCE_M,
        camera_model="pinhole",
    )
    video: DepthVideo = read_depth_video(depth_rrd, depth_path())
    if video.frame_indices is None:
        raise ValueError(f"{depth_rrd}: the depth video has no frame_index")
    resampled: list[UInt16[ndarray, "gh gw"]] = []  # 60 KB a frame, so one encode for the whole layer
    for depth in iter_depth_codes(video.samples):
        if depth.shape != (info.height, info.width):
            raise ValueError(f"{depth_rrd}: a depth frame is {depth.shape[1]}x{depth.shape[0]}, not {info.width}x{info.height}")
        resampled.append(resample_depth(depth, grid_rows, grid_cols))
    log_depth_video(
        recording, pinhole_depth_path(), encode_depth_av1(resampled, qp=DEPTH_QP, gop=DEPTH_GOP, scratch=paths.work_root()),
        times_ns=video.times_ns, frame_indices=video.frame_indices, meter=video.meter, color_reference=None,
        chunk_frames=DEPTH_CHUNK_FRAMES, point_fill_ratio=0.35,  # sparse enough to see the hand meshes inside the cloud
    )  # fmt: skip
    recording.send_property(
        DEPTH_PINHOLE_LAYER,
        rr.AnyValues(
            grid=pa.array([f"{grid.width}x{grid.height}, {grid.fov_deg:g} degrees across"], type=pa.string()),
            source=pa.array(["depth layer, resampled through camera2_depth's double sphere, nearest pixel"], type=pa.string()),
        ),
    )
