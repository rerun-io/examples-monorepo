"""One ``dataforge:v1`` segment as calibration, IMU, ground truth and grayscale framesets."""

import hashlib
from collections.abc import Buffer, Callable, Generator, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from os import PathLike
from pathlib import Path
from typing import Literal, TypeAlias
from urllib.parse import ParseResult, unquote, urlparse

import numpy as np
import pyarrow as pa
import rerun as rr
from datafusion import DataFrame
from jaxtyping import Bool, Float64, Int64, UInt8
from numpy import ndarray
from rerun.catalog import CatalogClient, DatasetEntry
from simplecv.catalog_calibration import RigPoses, read_static_transform, rig_poses_from_table
from simplecv.catalog_rig_layout import CatalogRigLayout, catalog_components, parse_rig_layout
from simplecv.catalog_video_codec import CatalogCodecName, decode_on_cpu
from simplecv.catalog_video_reader import CatalogVideoReader, SharedChunks, StreamIndex, StreamPackets, read_video_index, time_window
from simplecv.imu_calibration import Gravity, ImuCalibration, ImuTimeShift
from simplecv.rrd_query_utils import flatten_floats

from slam_rs import _core
from slam_rs.catalog_calibration import (
    CHILD_FROM_PARENT,
    CameraCalib,
    CameraModelName,
    CameraStatics,
    ImuCalib,
    camera_calib,
    imu_calib,
    scale_principal_point,
)
from slam_rs.catalog_timing import ImuStream, _frame_nearest_anchor, match_framesets, pair_accel_onto_gyro
from slam_rs.frame_masks import FrameMasks, MaskCursor
from slam_rs.prefetch import prefetch
from slam_rs.rig import IMU_ENTITY, RIG_ENTITY, TIMELINE, WORLD_ENTITY
from slam_rs.trajectory import ASSOCIATION_TOLERANCE_NS, Trajectory, empty_trajectory, shift_clock

__all__ = [
    "CHILD_FROM_PARENT", "CameraCalib", "CameraModelName", "CameraStatics", "CatalogSegment", "DEFAULT_OPTIONS",
    "DEFAULT_WINDOW_S", "FeedOptions", "Frameset", "IMU_ENTITY", "ImuCalib", "ImuStream", "LocalSegment", "RIG_ENTITY",
    "SegmentFeed", "SegmentSource", "TIMELINE", "WORLD_ENTITY", "_frame_nearest_anchor", "blanked", "camera_calib",
    "color_copy_size", "decode_gray", "imu_calib", "imu_t_rig", "match_framesets", "open_segment", "pair_accel_onto_gyro",
    "read_camera_statics", "resolve_catalog_segments", "scale_principal_point", "select_cameras",
]

PREFETCH_FRAMESETS: int = 64
"""Two NVDEC batches of 32 decoded ahead so decode hides behind tracking."""

DEFAULT_WINDOW_S: float = 60.0
"""IMU/GT query window length so long segments are not fetched in one query."""

@dataclass(slots=True, frozen=True)
class Frameset:
    """One synchronised multi-camera capture, decoded to grayscale."""

    t_ns: int
    """Shared capture timestamp on the estimator's inertial clock."""
    images: list[UInt8[ndarray, "h w"]]
    """C-contiguous gray8 images in feed order."""
    imu: ImuStream
    """Inertial samples since the previous frameset, running one sample past :attr:`t_ns` so backends integrating to frame time never deadlock."""
    ground_truth: Float64[ndarray, " 7"] | None
    """Nearest ground-truth pose ``[tx, ty, tz, qw, qx, qy, qz]``, or None without ``gt``."""
    masks: list[UInt8[ndarray, "mh mw"] | None] | None = None
    """Latest segmentation mask at or before each camera's frame, or None."""
    colors: list[UInt8[ndarray, "ch cw 3"]] | None = None
    """Optional downscaled RGB frames for logging (never seen by the estimator)."""

    def image_digests(self) -> tuple[str, ...]:
        """Per-camera SHA-256 hex digests, hashed on demand to avoid feed-loop overhead."""
        return tuple(hashlib.sha256(image).hexdigest() for image in self.images)

    def digest(self) -> str:
        """Combined SHA-256 hex digest of timestamp and per-camera digests."""
        rolled = hashlib.sha256(np.int64(self.t_ns).tobytes())
        for camera_digest in self.image_digests():
            rolled.update(bytes.fromhex(camera_digest))
        return rolled.hexdigest()


@dataclass(slots=True, frozen=True)
class LocalSegment:
    """Segment read from local ``.rrd`` files, served in process."""

    base_rrd: Path
    """Base layer: video, IMU and calibration."""
    gt_rrd: Path | None = None
    """Optional ground-truth layer."""
    mask_rrd: Path | None = None
    """Optional mask layer (falls back to base layer when None)."""
    layer_rrds: tuple[Path, ...] = ()
    """More layers of the same segment, stacked on the base (e.g. dataforge's ``sensor_metadata``, which carries the IMU's
    applied time shift)."""


@dataclass(slots=True, frozen=True)
class CatalogSegment:
    """Segment read from a running catalog server."""

    url: str
    """Catalog URL."""
    dataset_name: str
    """Dataset entry name."""
    segment_id: str
    """Segment ID within the dataset."""
    dataset: DatasetEntry | None = None
    """Resolved dataset handle."""
    ground_truth_uri: str | None = None
    """Resolved ground-truth RRD URI, if present."""

    @property
    def has_ground_truth(self) -> bool:
        return self.ground_truth_uri is not None


def resolve_catalog_segments(sources: Sequence[CatalogSegment], require_ground_truth: bool = False) -> tuple[CatalogSegment, ...]:
    """Resolve segment availability with one manifest query per catalog dataset."""
    datasets: dict[tuple[str, str], DatasetEntry] = {}
    layers: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    resolved: list[CatalogSegment] = []
    for source in sources:
        key: tuple[str, str] = (source.url, source.dataset_name)
        if key not in datasets:
            dataset: DatasetEntry = CatalogClient(source.url).get_dataset(source.dataset_name)
            datasets[key] = dataset
            layers[key] = {}
            table: pa.Table = dataset.segment_table().select("rerun_segment_id", "rerun_layer_names", "rerun_storage_urls").to_arrow_table()
            for row in table.to_pylist():
                layers[key][row["rerun_segment_id"]] = dict(zip(row["rerun_layer_names"], row["rerun_storage_urls"], strict=True))
        if source.segment_id not in layers[key]:
            raise ValueError(f"{source.segment_id}: absent from catalog")
        has_gt: bool = "gt" in layers[key][source.segment_id]
        if require_ground_truth and not has_gt:
            raise ValueError(f"{source.segment_id}: ground-truth layer absent")
        resolved.append(replace(source, dataset=datasets[key], ground_truth_uri=layers[key][source.segment_id].get("gt")))
    return tuple(resolved)


SegmentSource: TypeAlias = LocalSegment | CatalogSegment


@dataclass(slots=True, frozen=True)
class FeedOptions:
    """Caller replay choices (never dataset properties)."""

    camera_names: tuple[str, ...] | None = None
    """Cameras by ``name`` static or ``cam_NN`` id; None feeds every video camera in rig order."""
    downscale: int = 1
    """Integer factor applied to decoded frames and intrinsics."""
    decode_threads: int = 1
    """PyAV decoder threads per camera stream (1 is single-threaded reference)."""
    rig: str | None = None
    """Disambiguating ``rig_NN`` when multiple VIO rigs exist."""
    imu: str | None = None
    """Disambiguating ``imu_NN`` when a rig has multiple IMUs."""
    imu_noise: tuple[float, float, float, float] | None = None
    """For a segment that states no noise model: gyro and accel noise densities, gyro and accel bias random walks. The
    segment's own values win, field by field (the Rust reader's ``--imu-noise``)."""
    imu_time_shift_ns: int | None = None
    """For a segment that states no applied IMU time shift. The segment's own value wins."""
    capture_start_time_ns: int | None = None
    """For a segment that states no ``capture:start_time_ns``, the capture start on its ``video_time`` clock (0 when
    ``video_time`` counts from the start). The segment's own value wins."""

    def __post_init__(self) -> None:
        if self.downscale < 1:
            raise ValueError(f"downscale must be at least 1; got {self.downscale}")
        if self.decode_threads < 1:
            raise ValueError(f"decode_threads must be at least 1; got {self.decode_threads}")


DEFAULT_OPTIONS: FeedOptions = FeedOptions()


def _gyro_rate_hz(table: pa.Table, imu_entity: str) -> float:
    """The gyro's sample rate over a whole segment's gyro rows, for an IMU that states none: (samples - 1) / span, the
    Rust reader's rule and arithmetic, so both readers build the same noise model."""
    valid: Bool[ndarray, " n_rows"] = table[f"{imu_entity}/gyro:Scalars:scalars"].combine_chunks().is_valid().to_numpy(zero_copy_only=False)
    t_ns: Int64[ndarray, " n_samples"] = np.asarray(table[TIMELINE].combine_chunks().cast(pa.int64()))[valid]
    span_ns: int = int(t_ns.max() - t_ns.min()) if len(t_ns) else 0
    if len(t_ns) < 2 or span_ns <= 0:
        raise ValueError(f"{imu_entity}: too few gyro samples to tell their rate")
    return (len(t_ns) - 1) * 1e9 / span_ns


def _noise_or(calibration: ImuCalibration, noise: tuple[float, float, float, float] | None) -> ImuCalibration:
    """The segment's noise model, with ``noise`` for every field it states none of."""
    if noise is None:
        return calibration
    gyro_noise, accel_noise, gyro_walk, accel_walk = noise
    return replace(
        calibration,
        gyro_noise_density=gyro_noise if calibration.gyro_noise_density is None else calibration.gyro_noise_density,
        accel_noise_density=accel_noise if calibration.accel_noise_density is None else calibration.accel_noise_density,
        gyro_bias_random_walk=gyro_walk if calibration.gyro_bias_random_walk is None else calibration.gyro_bias_random_walk,
        accel_bias_random_walk=accel_walk if calibration.accel_bias_random_walk is None else calibration.accel_bias_random_walk,
    )


def _static_cell(statics: pa.Table, column: str) -> pa.Scalar:
    if column not in statics.column_names:
        raise ValueError(f"static column {column} is missing")
    if statics.num_rows == 0:
        raise ValueError(f"static column {column} has no rows")
    cell: pa.Scalar = statics[column][0]
    if not cell.is_valid:
        raise ValueError(f"static column {column} is null")
    return cell


def _static_scalar(cell: pa.Scalar) -> object:
    return cell.values.to_pylist()[0] if isinstance(cell, pa.ListScalar | pa.LargeListScalar) else cell.as_py()


def _static_values(statics: pa.Table, column: str) -> Float64[ndarray, " n"]:
    return np.asarray(_static_cell(statics, column).values.to_pylist(), dtype=np.float64).ravel()


def _static_string(statics: pa.Table, column: str) -> str:
    value: object = _static_scalar(_static_cell(statics, column))
    if not isinstance(value, str):
        raise ValueError(f"static column {column} is not a string: {value!r}")
    return value


def _static_int(statics: pa.Table, column: str) -> int:
    # Read as int (never float64) so nanosecond device clocks stay exact.
    value: object = _static_scalar(_static_cell(statics, column))
    if not isinstance(value, int):
        raise ValueError(f"static column {column} is not an integer: {value!r}")
    return value


PER_FRAME_INTRINSICS: tuple[str, ...] = ("Pinhole:image_from_camera", "Pinhole:resolution", "simplecv.components.DistortionCoefficients")


def read_camera_statics(statics: pa.Table, entity: str, per_frame: pa.Table | None = None) -> CameraStatics:
    """Pull one camera node's static (or per-frame median) components out of a statics table."""
    optional_radius: str = f"{entity}:distortion_valid_radius"

    def intrinsic(component: str) -> Float64[ndarray, " n"]:
        column: str = f"{entity}/pinhole:{component}"
        if column in statics.column_names or per_frame is None or column not in per_frame.column_names:
            return _static_values(statics, column)
        rows: list[Float64[ndarray, " k"]] = [flatten_floats(pa.array([cell])) for cell in per_frame[column].drop_null().to_pylist()]
        if not rows or any(len(r) != len(rows[0]) or not bool(np.all(np.isfinite(r))) for r in rows):
            raise ValueError(f"{column}: per-frame values are missing, unequal in length, or non-finite")
        return np.median(np.asarray(rows, dtype=np.float64), axis=0)

    tf: tuple[Float64[ndarray, "3 3"], Float64[ndarray, "3"]] | None = read_static_transform(statics, entity, default_relation=1)
    if tf is None:
        raise ValueError(f"{entity} has no Transform3D")
    return CameraStatics(
        distortion_model=_static_string(statics, f"{entity}/pinhole:simplecv.components.DistortionModel"),
        distortion_coefficients=intrinsic("simplecv.components.DistortionCoefficients"),
        image_from_camera=intrinsic("Pinhole:image_from_camera"),
        resolution_wh=intrinsic("Pinhole:resolution"),
        transform_mat3x3=tf[0].reshape(-1, order="F"),
        transform_translation=tf[1],
        transform_relation=CHILD_FROM_PARENT,
        distortion_valid_radius=float(_static_values(statics, optional_radius)[0]) if optional_radius in statics.column_names else None,
        rolling_shutter_readout_s=float(_static_values(statics, readout)[0]) if (readout := f"{entity}:rolling_shutter_readout_s") in statics.column_names else None,
    )


ColorCopy: TypeAlias = Callable[[], UInt8[ndarray, "ch cw 3"]]
ChunkDecoder: TypeAlias = Callable[[Sequence[UInt8[ndarray, " n_bytes"]], Sequence[bool]], Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]]


def blanked(images: list[UInt8[ndarray, "h w"]], cameras: tuple[int, ...]) -> list[UInt8[ndarray, "h w"]]:
    return [np.zeros_like(image) if position in cameras else image for position, image in enumerate(images)] if cameras else images


def color_copy_size(width: int, height: int, color_downscale: int) -> tuple[int, int]:
    if color_downscale < 1:
        raise ValueError(f"color_downscale must be at least 1; got {color_downscale}")
    return max(width // color_downscale, 1), max(height // color_downscale, 1)


def decode_gray(
    samples: Sequence[Buffer], codec: CatalogCodecName, downscale: int = 1, threads: int = 1, color_downscale: int | None = None
) -> Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]:
    """Decode packets (from a keyframe) to C-contiguous ``gray8`` on CPU (full-range expansion + AREA resize)."""
    if downscale < 1:
        raise ValueError(f"downscale must be at least 1; got {downscale}")
    for frame in decode_on_cpu(samples, codec, threads):
        gray = (
            frame.reformat(format="gray8")
            if downscale == 1
            else frame.reformat(width=max(frame.width // downscale, 1), height=max(frame.height // downscale, 1), format="gray8", interpolation="AREA")
        )
        plane = gray.planes[0]
        padded: UInt8[ndarray, "h stride"] = np.frombuffer(plane, dtype=np.uint8).reshape(gray.height, plane.line_size)
        color: ColorCopy | None = None
        if color_downscale is not None:
            cw, ch = color_copy_size(gray.width, gray.height, color_downscale)
            color = partial(frame.to_ndarray, width=cw, height=ch, format="rgb24", interpolation="AREA")
        yield padded[:, : gray.width].copy(), color


@dataclass(slots=True, frozen=True)
class _VideoIndex:
    """Blob-free frameset timing table."""

    t_ns: Int64[ndarray, " n_framesets"]
    frame_index: Int64[ndarray, "n_framesets n_cameras"]
    fps: int


@dataclass(slots=True, frozen=True)
class SegmentFeed:
    """One segment's calibration, inertial data, ground truth and grayscale framesets."""

    segment_id: str
    """Segment ID."""
    cameras: tuple[CameraCalib, ...]
    """Camera calibrations in feed order."""
    imu: ImuCalib
    """IMU calibration and noise model."""
    capture_start_time_ns: int
    """``property:capture:start_time_ns``."""
    export_offset_ns: int
    """Offset added to ``video_time`` to reach the absolute device clock (0 if already on it)."""
    frame_t_ns: Int64[ndarray, " n_frames"]
    """Frameset timestamps on the inertial clock (``video_time + cam_time_offset_ns``), before stride."""
    camera_positions: tuple[int, ...]
    """Rig index of each fed camera."""
    rig_cameras: int
    """Total video cameras on the rig."""
    imu_entity: str
    """IMU entity path."""
    options: FeedOptions
    """Caller options."""
    frame_stride: int
    """Yield every n-th frameset (every frame is still decoded; decimated AV1 decode is unreliable)."""
    dataset: DatasetEntry
    """Source dataset for video/IMU."""
    gt_dataset: DatasetEntry | None
    """Isolated ground-truth dataset, if present."""
    index: _VideoIndex
    """Frameset timing index."""
    window_ns: int
    """IMU/GT query window length in ns."""
    video: CatalogVideoReader
    """Chunked video reader in feed order."""
    decode_device: Literal["cpu", "cuda"] = "cpu"
    """Pixel decoder backend."""
    masks: FrameMasks | None = None
    """Optional per-camera segmentation masks."""
    color_downscale: int | None = None
    """Optional RGB copy downscale factor (logging only)."""
    blank_cameras: tuple[int, ...] = ()
    """Feed positions blanked to zeros (mono-inertial proxy; stereo-off would still leak stereo scale)."""

    @property
    def has_ground_truth(self) -> bool:
        return self.gt_dataset is not None

    @property
    def video_time_offset_ns(self) -> int:
        return self.export_offset_ns + self.imu.cam_time_offset_ns

    def stop_ns_after(self, max_framesets: int | None) -> int | None:
        """Timestamp of the last yielded frameset so early stops don't fetch trailing windows."""
        if max_framesets is None:
            return None
        last_index: int = min(max(max_framesets - 1, 0) * self.frame_stride, len(self.frame_t_ns) - 1)
        return int(self.frame_t_ns[last_index])

    def imu_between(self, first_ns: int, last_ns: int) -> ImuStream:
        off: int = self.imu.cam_time_offset_ns
        samples: ImuStream = _read_imu(self.dataset, self.segment_id, self.imu_entity, first_ns - off, last_ns - off)
        return replace(samples, t_ns=samples.t_ns + off)

    def ground_truth_between(self, first_ns: int, last_ns: int) -> Trajectory:
        if self.gt_dataset is None:
            return empty_trajectory()
        off: int = self.imu.cam_time_offset_ns
        return shift_clock(_read_ground_truth(self.gt_dataset, self.segment_id, first_ns - off, last_ns - off), off)

    def framesets(self, stop_ns: int | None = None, start_ns: int | None = None) -> Generator[Frameset, None, None]:
        # Prefetch on one worker thread so NVDEC/catalog reads hide behind tracking and stay on one CUDA thread.
        return prefetch(self._read_framesets(stop_ns, start_ns), PREFETCH_FRAMESETS)

    def _read_framesets(self, stop_ns: int | None, start_ns: int | None) -> Generator[Frameset, None, None]:
        # Reach past both window ends: forward for one lead sample past frame time, backward by a full frame period
        # so the first frameset of a window owns samples since the previous window's last frameset.
        margin_ns: int = max(2 * int(1e9 / max(self.index.fps, 1)) + 2 * int(1e9 / max(self.imu.frequency_hz, 1.0)), 2_000_000)
        emitted_imu_t_ns: int = -(2**62)
        bounds: list[tuple[int, int]] = [
            (start, stop)
            for start, stop in _window_bounds(self.index.t_ns, self.window_ns)
            if (stop_ns is None or int(self.frame_t_ns[start]) <= stop_ns) and (start_ns is None or int(self.frame_t_ns[stop - 1]) >= start_ns)
        ]
        if not bounds:
            return
        mask_cursor: MaskCursor | None = None if self.masks is None else MaskCursor(self.masks)
        first_frames: list[int] = [int(f) for f in self.index.frame_index[bounds[0][0]]]
        last_frames: list[int] = [int(f) for f in self.index.frame_index[bounds[-1][1] - 1]]
        chunks: range = range(
            min(self.video.chunk_of(p, f) for p, f in enumerate(first_frames)),
            max(self.video.chunk_of(p, f) for p, f in enumerate(last_frames)) + 1,
        )
        shared: SharedChunks = SharedChunks(self.video, chunks)
        decoders: list[Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]] = [
            self._camera_frames(shared.stream(p), self.video.streams[p].codec, cam, first_frames[p])
            for p, cam in enumerate(self.cameras)
        ]
        cursor: list[int] = [f - 1 for f in first_frames]
        decoded: list[UInt8[ndarray, "h w"] | None] = [None] * len(self.cameras)
        decoded_colors: list[ColorCopy | None] = [None] * len(self.cameras)
        for start, stop in bounds:
            w_first, w_last = int(self.frame_t_ns[start]), int(self.frame_t_ns[stop - 1])
            window_imu: ImuStream = self.imu_between(w_first - margin_ns, w_last + margin_ns)
            if len(window_imu) and emitted_imu_t_ns > -(2**62) and int(window_imu.t_ns[0]) > emitted_imu_t_ns + 1:
                raise ValueError(
                    f"{self.segment_id}: inertial gap at the window starting {w_first} ns — "
                    f"the read begins at {int(window_imu.t_ns[0])} but the last emitted sample was {emitted_imu_t_ns}"
                )
            window_gt: Trajectory = self.ground_truth_between(w_first - margin_ns, w_last + margin_ns)
            camera_frames: list[Int64[ndarray, " n_window"]] = [
                self.video.streams[p].t_ns[self.index.frame_index[start:stop, p]] for p in range(len(self.cameras))
            ]
            for fi in range(start, stop):
                images: list[UInt8[ndarray, "h w"]] = []
                for p, (cam, dec) in enumerate(zip(self.cameras, decoders, strict=True)):
                    rig_cam: int = self.camera_positions[p]
                    wanted: int = int(self.index.frame_index[fi, p])
                    while cursor[p] < wanted:
                        pair: tuple[UInt8[ndarray, "h w"], ColorCopy | None] | None = next(dec, None)
                        if pair is None:
                            raise ValueError(f"{self.segment_id}: cam_{rig_cam:02d} ran out of frames at its frame {cursor[p] + 1}")
                        decoded[p], decoded_colors[p] = pair
                        cursor[p] += 1
                    current: UInt8[ndarray, "h w"] | None = decoded[p]
                    assert current is not None, f"cam_{rig_cam:02d} has no frame for frameset {fi}"
                    if current.shape != (cam.height, cam.width):
                        raise ValueError(f"{self.segment_id}: cam_{rig_cam:02d} decoded {current.shape}, calibration says {(cam.height, cam.width)}")
                    images.append(current)
                t_ns: int = int(self.frame_t_ns[fi])
                if fi % self.frame_stride or (start_ns is not None and t_ns < start_ns):
                    continue
                colors: list[UInt8[ndarray, "ch cw 3"]] | None = None
                if self.color_downscale is not None:
                    copies: list[ColorCopy] = [c for c in decoded_colors if c is not None]
                    assert len(copies) == len(images), "every camera's decoder pairs its frames with an RGB copy"
                    colors = [c() for c in copies]
                lead_idx: int = int(np.searchsorted(window_imu.t_ns, t_ns, side="right"))
                lead_ns: int = int(window_imu.t_ns[min(lead_idx, len(window_imu) - 1)]) if len(window_imu) else t_ns
                frame_imu: ImuStream = window_imu.between(emitted_imu_t_ns, max(lead_ns, t_ns))
                if len(frame_imu):
                    emitted_imu_t_ns = int(frame_imu.t_ns[-1])
                masks: list[UInt8[ndarray, "mh mw"] | None] | None = (
                    None if mask_cursor is None else mask_cursor.at([int(frames[fi - start]) for frames in camera_frames])
                )
                yield Frameset(
                    t_ns=t_ns, images=blanked(images, self.blank_cameras), imu=frame_imu,
                    ground_truth=_nearest_pose(window_gt, t_ns), masks=masks, colors=colors,
                )

    def _open_decoder(self, codec: CatalogCodecName, camera: CameraCalib) -> ChunkDecoder:
        if self.decode_device == "cuda":
            from slam_rs.cuda_decode import CudaGrayDecoder

            return CudaGrayDecoder(codec, (camera.height, camera.width), self.options.downscale, self.color_downscale)
        return lambda samples, _keyframes: decode_gray(samples, codec, self.options.downscale, self.options.decode_threads, self.color_downscale)

    def _camera_frames(
        self, chunks: Iterator[StreamPackets], codec: CatalogCodecName, camera: CameraCalib, first_frame: int
    ) -> Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]:
        decode: ChunkDecoder = self._open_decoder(codec, camera)
        for packets in chunks:
            # A frame before the stream's first keyframe cannot be decoded; skipping it would misalign every later frame.
            if packets.first <= first_frame < packets.first + packets.lead:
                raise ValueError(f"{self.segment_id}: camera {camera.index} starts mid-GOP: frame {first_frame} precedes its first keyframe")
            if packets.lead == len(packets.samples):
                continue
            frame: int = packets.first + packets.lead
            for pair in decode(packets.samples[packets.lead :], packets.keyframes[packets.lead :]):
                if frame >= first_frame:
                    yield pair
                frame += 1


def _window_bounds(t_ns: Int64[ndarray, " n_framesets"], window_ns: int) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    start: int = 0
    while start < len(t_ns):
        stop: int = max(start + 1, int(np.searchsorted(t_ns, int(t_ns[start]) + window_ns, side="left")))
        bounds.append((start, stop))
        start = stop
    return bounds


def _read_video_index(streams: Sequence[StreamIndex], segment_id: str, tolerance_ns: int) -> _VideoIndex:
    if not streams:
        raise ValueError(f"{segment_id}: no camera was selected, so no video columns were read")
    per_camera_times: list[Int64[ndarray, " n_frames"]] = [stream.t_ns for stream in streams]
    if tolerance_ns == 0:
        frameset_t_ns: Int64[ndarray, " n_framesets"] = per_camera_times[0]
        frame_index: Int64[ndarray, "n_framesets n_cameras"] = np.tile(
            np.arange(len(frameset_t_ns), dtype=np.int64).reshape(-1, 1), (1, len(per_camera_times))
        )
    else:
        frameset_t_ns, frame_index = match_framesets(per_camera_times, tolerance_ns)
    if len(frameset_t_ns) < 2:
        raise ValueError(f"{segment_id}: {len(frameset_t_ns)} framesets is not a segment")
    fps: int = max(1, round((len(frameset_t_ns) - 1) * 1e9 / float(frameset_t_ns[-1] - frameset_t_ns[0])))
    return _VideoIndex(t_ns=frameset_t_ns, frame_index=frame_index, fps=fps)


def _nearest_pose(trajectory: Trajectory, t_ns: int, tolerance_ns: int = ASSOCIATION_TOLERANCE_NS) -> Float64[ndarray, " 7"] | None:
    if len(trajectory) == 0:
        return None
    nearest: int = int(np.abs(trajectory.t_ns - t_ns).argmin())
    if abs(int(trajectory.t_ns[nearest]) - t_ns) > tolerance_ns:
        return None
    return np.concatenate([trajectory.position_m[nearest], trajectory.quaternion_wxyz[nearest]])


def _read_window(dataset: DatasetEntry, segment_id: str, contents: Sequence[str], first_ns: int, last_ns: int) -> pa.Table:
    reader: DataFrame = dataset.filter_segments([segment_id]).filter_contents(list(contents)).reader(index=TIMELINE)
    return reader.filter(time_window(TIMELINE, reader.schema().field(TIMELINE).type, first_ns, last_ns)).to_arrow_table()


def _read_imu(dataset: DatasetEntry, segment_id: str, imu_entity: str, first_ns: int, last_ns: int) -> ImuStream:
    table: pa.Table = _read_window(dataset, segment_id, [f"{imu_entity}/gyro", f"{imu_entity}/accel"], first_ns, last_ns)
    row_t_ns: Int64[ndarray, " n_rows"] = np.asarray(table[TIMELINE].combine_chunks().cast(pa.int64()))
    order: Int64[ndarray, " n_rows"] = np.argsort(row_t_ns, kind="stable")
    row_t_ns = row_t_ns[order]
    streams: dict[str, tuple[Int64[ndarray, " n_samples"], Float64[ndarray, "n_samples 3"]]] = {}
    for sensor in ("gyro", "accel"):
        column: pa.Array = table[f"{imu_entity}/{sensor}:Scalars:scalars"].combine_chunks().take(pa.array(order))
        valid: Bool[ndarray, " n_rows"] = column.is_valid().to_numpy(zero_copy_only=False)
        values: Float64[ndarray, "n_samples 3"] = flatten_floats(column).reshape(-1, 3)
        streams[sensor] = (row_t_ns[valid], values)
    try:
        return _core.catalog_pair_imu(streams["gyro"][0], streams["gyro"][1], streams["accel"][0], streams["accel"][1])
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error


def _trajectory_or_none(ground_truth: DatasetEntry) -> DatasetEntry | None:
    """A ``gt`` layer only when it holds the rig's trajectory: ARKitScenes' ``gt`` is its static 3D boxes."""
    moving: bool = any(str(c.entity_path) == RIG_ENTITY and not c.is_static for c in ground_truth.schema().component_columns())
    return ground_truth if moving else None


def _read_ground_truth(dataset: DatasetEntry, segment_id: str, first_ns: int, last_ns: int) -> Trajectory:
    return _rig_trajectory(_read_window(dataset, segment_id, [RIG_ENTITY], first_ns, last_ns), segment_id)


def _rig_trajectory(table: pa.Table, segment_id: str) -> Trajectory:
    poses: RigPoses = rig_poses_from_table(table, RIG_ENTITY, TIMELINE, where=segment_id, strict_alignment=True)
    if len(poses.t_ns) == 0:
        return empty_trajectory()
    return Trajectory(
        t_ns=poses.t_ns,
        position_m=poses.translation,
        quaternion_wxyz=np.column_stack([poses.quaternion_xyzw[:, 3], poses.quaternion_xyzw[:, 0:3]]),
    )


def _select_vio_rig(layout: CatalogRigLayout, rig: str | None = None, imu: str | None = None) -> tuple[str, list[str], str]:
    """Select the single VIO rig, its video camera paths, and its IMU path from a ``CatalogRigLayout``."""
    imus_by_rig: dict[str, list[str]] = {}
    for rig_id, imu_id in layout.imus:
        imus_by_rig.setdefault(rig_id, []).append(imu_id)
    candidates: list[str] = [r for r in layout.rigs if (rig is None or r == rig) and r in imus_by_rig]
    if not candidates:
        msg: str = (
            f"rig {rig} has no video camera together with an IMU (imu_NN/gyro and imu_NN/accel)"
            if rig
            else "no rig has both a video camera (cam_NN/pinhole/video) and an IMU (imu_NN/gyro and imu_NN/accel)"
        )
        raise ValueError(msg)
    if len(candidates) > 1:
        raise ValueError(f"rigs {', '.join(candidates)} each have video cameras and an IMU; choose one with --rig")
    rig_id: str = candidates[0]
    found_imus: list[str] = [i for i in imus_by_rig[rig_id] if imu is None or i == imu]
    if not found_imus:
        raise ValueError(f"{rig_id} has no {imu or 'IMU'} with both gyro and accel")
    if len(found_imus) > 1:
        raise ValueError(f"{rig_id} has IMUs {', '.join(found_imus)}; choose one with --imu")
    return f"/world/{rig_id}", [c.transform_entity for c in layout.cameras if c.rig == rig_id], f"/world/{rig_id}/{found_imus[0]}"


def _video_time_offset_ns(first_video_ns: int, capture_start_ns: int | None) -> int:
    if capture_start_ns is None:
        raise ValueError("the segment states no property:capture:start_time_ns, so whether video_time is the capture clock cannot be told")
    to_start, to_zero = abs(first_video_ns - capture_start_ns), abs(first_video_ns)
    # A capture start of 0 makes both readings the same offset, so equal distances are no ambiguity there.
    if to_start == to_zero and capture_start_ns != 0:
        raise ValueError(f"video_time starts at {first_video_ns} ns, as far from 0 as from the capture start {capture_start_ns} ns")
    return 0 if to_start < to_zero else capture_start_ns


def select_cameras(statics: pa.Table, cameras: Sequence[str], camera_names: tuple[str, ...] | None) -> tuple[int, ...]:
    if camera_names is None:
        return tuple(range(len(cameras)))
    names: list[str | None] = [
        _static_string(statics, col) if (col := f"{camera}:name") in statics.column_names else None for camera in cameras
    ]
    chosen: list[int] = []
    for want in camera_names:
        key: str = want.replace("-", "_")
        matches: list[int] = [
            i for i, cam in enumerate(cameras)
            if ((name := names[i]) is not None and name.replace("-", "_") == key) or cam.rsplit("/", 1)[-1] == want
        ]
        if not matches:
            known: str = ", ".join(f"{c.rsplit('/', 1)[-1]} ({n or 'unnamed'})" for c, n in zip(cameras, names, strict=True))
            raise ValueError(f'no camera named "{want}"; the rig has {known}')
        if len(matches) > 1:
            raise ValueError(f'more than one camera is named "{want}"')
        if matches[0] in chosen:
            raise ValueError(f'camera "{want}" is asked for twice ({cameras[matches[0]]})')
        chosen.append(matches[0])
    return tuple(chosen)


def imu_t_rig(rig_statics: pa.Table, rig: str, imu: str) -> list[float]:
    """The IMU node's ``imu_T_rig`` (row-major); an IMU without a Transform3D must be the rig's ``reference``."""
    tf: tuple[Float64[ndarray, "3 3"], Float64[ndarray, "3"]] | None = read_static_transform(rig_statics, imu, default_relation=1)
    if tf is None:
        reference: str | None = _static_string(rig_statics, f"{rig}:reference") if f"{rig}:reference" in rig_statics.column_names else None
        if reference != imu.rsplit("/", 1)[-1]:
            raise ValueError(f"{imu} has no Transform3D and the rig's reference is {reference!r}, so the IMU cannot be placed")
        return np.eye(4, dtype=np.float64).ravel().tolist()
    mat: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    mat[:3, :3], mat[:3, 3] = tf
    return mat.ravel().tolist()


def _build_feed(
    sensor_dataset: DatasetEntry,
    gt_dataset: DatasetEntry | None,
    segment_id: str,
    options: FeedOptions,
    frame_stride: int,
    window_s: float,
    decode_device: Literal["cpu", "cuda"] = "cpu",
    mask_dataset: DatasetEntry | None = None,
    mask_entity: str | None = None,
) -> SegmentFeed:
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be at least 1; got {frame_stride}")
    one = sensor_dataset.filter_segments([segment_id])
    try:
        rig_entity, rig_entities, imu_entity = _select_vio_rig(parse_rig_layout(catalog_components(one.schema())), options.rig, options.imu)
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    static_entities: list[str] = [
        WORLD_ENTITY, rig_entity, imu_entity, *rig_entities, *(f"{e}/pinhole" for e in rig_entities), "/__properties", "/__properties/**",
    ]
    statics: pa.Table = one.filter_contents(static_entities).reader(index=None).to_arrow_table()
    # Validate calibration before fetching or decoding camera payloads.
    try:
        imu_T_rig: list[float] = imu_t_rig(statics, rig_entity, imu_entity)
        calibration: ImuCalibration = _noise_or(ImuCalibration.from_catalog(statics, imu_entity), options.imu_noise)
        if calibration.rate_hz is None:
            gyro: pa.Table = one.filter_contents([f"{imu_entity}/gyro"]).reader(index=TIMELINE).to_arrow_table()
            calibration = replace(calibration, rate_hz=_gyro_rate_hz(gyro, imu_entity))
        applied_shift_ns: int | None = ImuTimeShift.from_catalog(statics, imu_entity).applied_ns
        if applied_shift_ns is None:
            applied_shift_ns = options.imu_time_shift_ns
        if applied_shift_ns is None:
            raise ValueError(f"{imu_entity} states no applied time shift (simplecv.ImuTimeShift:applied_ns); say 0 when none was applied")
        gravity_ms2: float | None = Gravity.from_catalog(statics, WORLD_ENTITY).magnitude_ms2
        imu: ImuCalib = imu_calib(calibration, np.eye(4, dtype=np.float64), applied_shift_ns, gravity_ms2)
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    camera_count: int = len(rig_entities)
    camera_positions: tuple[int, ...] = select_cameras(statics, rig_entities, options.camera_names)
    streams: tuple[StreamIndex, ...] = read_video_index(
        sensor_dataset, segment_id, [f"{rig_entities[position]}/pinhole/video" for position in camera_positions], TIMELINE
    )
    try:
        tolerance_ns: int = _core.catalog_frameset_tolerance([stream.t_ns for stream in streams])
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    index: _VideoIndex = _read_video_index(streams, segment_id, tolerance_ns)
    pinholes: list[str] = [f"{rig_entities[position]}/pinhole" for position in camera_positions]
    per_frame: pa.Table | None = None
    if any(f"{pinhole}:{component}" not in statics.column_names for pinhole in pinholes for component in PER_FRAME_INTRINSICS):
        per_frame = _read_window(sensor_dataset, segment_id, pinholes, int(index.t_ns[0]), int(index.t_ns[-1]))
    fed_statics: list[CameraStatics] = [read_camera_statics(statics, rig_entities[position], per_frame) for position in camera_positions]
    cameras: tuple[CameraCalib, ...] = tuple(
        camera_calib(number, statics_cam, options.downscale, imu_T_rig) for number, statics_cam in enumerate(fed_statics)
    )
    masks: FrameMasks | None = None
    if mask_entity is not None:
        masks = FrameMasks(
            sensor_dataset if mask_dataset is None else mask_dataset,
            segment_id,
            [f"{rig_entities[position]}/pinhole/{mask_entity}" for position in camera_positions],
            [(int(s.resolution_wh[0]), int(s.resolution_wh[1])) for s in fed_statics],
        )
    imu_T_body: Float64[ndarray, "4 4"] = np.asarray(imu_T_rig, dtype=np.float64).reshape(4, 4)
    start_column: str = "property:capture:start_time_ns"
    stated_start_ns: int | None = _static_int(statics, start_column) if start_column in statics.column_names else options.capture_start_time_ns
    export_offset_ns: int = _video_time_offset_ns(min(int(stream.t_ns[0]) for stream in streams), stated_start_ns)
    return SegmentFeed(
        segment_id=segment_id,
        cameras=cameras,
        imu=replace(imu, imu_T_body=imu_T_body),
        capture_start_time_ns=int(stated_start_ns),  # type: ignore[arg-type]  # _video_time_offset_ns refused None
        export_offset_ns=export_offset_ns,
        frame_t_ns=index.t_ns + imu.cam_time_offset_ns,
        camera_positions=camera_positions,
        rig_cameras=camera_count,
        imu_entity=imu_entity,
        options=options,
        frame_stride=frame_stride,
        dataset=sensor_dataset,
        gt_dataset=gt_dataset,
        index=index,
        window_ns=int(window_s * 1e9),
        video=CatalogVideoReader(sensor_dataset, segment_id, streams, TIMELINE),
        decode_device=decode_device,
        masks=masks,
    )


@contextmanager
def open_segment(
    source: SegmentSource,
    options: FeedOptions = DEFAULT_OPTIONS,
    frame_stride: int = 1,
    window_s: float = DEFAULT_WINDOW_S,
    *,
    decode_device: Literal["cpu", "cuda"] = "cpu",
    include_ground_truth: bool = True,
    mask_entity: str | None = None,
) -> Iterator[SegmentFeed]:
    """Open one segment from local ``.rrd`` files (served in process) or a catalog server."""
    if isinstance(source, LocalSegment):
        datasets: dict[str, str | PathLike[str] | Sequence[str | PathLike[str]]] = {"base": [str(source.base_rrd)]}
        if include_ground_truth and source.gt_rrd is not None:
            datasets["gt"] = [str(source.gt_rrd)]
        if mask_entity is not None and source.mask_rrd is not None:
            datasets["masks"] = [str(source.mask_rrd)]
        with rr.server.Server(datasets=datasets) as server:
            client: CatalogClient = server.client()
            base: DatasetEntry = client.get_dataset("base")
            if source.layer_rrds:
                # One layer name per file: the server refuses a second file under a layer the segment already has.
                base.register([path.resolve().as_uri() for path in source.layer_rrds],
                              layer_name=[f"layer_{index}" for index in range(len(source.layer_rrds))]).wait()
            segment_ids: list[str] = list(base.segment_ids())
            if len(segment_ids) != 1:
                raise ValueError(f"{source.base_rrd} holds {len(segment_ids)} segments; the feed reads one")
            yield _build_feed(
                base, _trajectory_or_none(client.get_dataset("gt")) if "gt" in datasets else None, segment_ids[0], options, frame_stride,
                window_s, decode_device, mask_dataset=client.get_dataset("masks") if "masks" in datasets else None, mask_entity=mask_entity,
            )
    else:
        resolved: CatalogSegment = source if source.dataset is not None else resolve_catalog_segments((source,))[0]
        assert resolved.dataset is not None
        with ExitStack() as stack:
            ground_truth: DatasetEntry | None = None
            if include_ground_truth and resolved.ground_truth_uri is not None:
                uri: ParseResult = urlparse(resolved.ground_truth_uri)
                if uri.scheme == "file" and (uri.netloc not in ("", "localhost") or not Path(unquote(uri.path)).is_file()):
                    raise ValueError(
                        f"{resolved.segment_id}: registered ground truth {resolved.ground_truth_uri} is not accessible on this worker; "
                        "mount the catalog's input storage at the same path to isolate ground truth from estimated poses"
                    )
                # Separate GT-only catalog keeps animated-rig estimates out of scoring reads.
                ground_truth = stack.enter_context(rr.server.Server()).client().create_dataset("gt")
                ground_truth.register([resolved.ground_truth_uri]).wait()
                ground_truth = _trajectory_or_none(ground_truth)
            yield _build_feed(
                resolved.dataset, ground_truth, resolved.segment_id, options, frame_stride, window_s, decode_device, mask_entity=mask_entity,
            )
