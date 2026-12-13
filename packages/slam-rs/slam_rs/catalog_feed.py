"""One ``dataforge:v1`` segment as calibration, IMU, ground truth and grayscale framesets.

Rig layout, frameset tolerance, IMU pairing, and clock rules all come from Rust's ``slam_rs::catalog`` (via ``_core``)
so Python and ``slam-rs replay --catalog`` cannot disagree.
"""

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
from simplecv.catalog_video_codec import CatalogCodecName, decode_on_cpu
from simplecv.catalog_video_reader import CatalogVideoReader, SharedChunks, StreamIndex, StreamPackets, read_video_index, time_window
from simplecv.imu_calibration import Gravity, ImuCalibration, ImuTimeShift

from slam_rs import _core
from slam_rs.catalog_calibration import (
    CHILD_FROM_PARENT as CHILD_FROM_PARENT,
)
from slam_rs.catalog_calibration import (
    CameraCalib as CameraCalib,
)
from slam_rs.catalog_calibration import (
    CameraModelName as CameraModelName,
)
from slam_rs.catalog_calibration import (
    CameraStatics as CameraStatics,
)
from slam_rs.catalog_calibration import (
    ImuCalib as ImuCalib,
)
from slam_rs.catalog_calibration import (
    camera_calib as camera_calib,
)
from slam_rs.catalog_calibration import (
    imu_calib as imu_calib,
)
from slam_rs.catalog_calibration import (
    scale_principal_point as scale_principal_point,
)
from slam_rs.catalog_timing import (
    ImuStream as ImuStream,
)
from slam_rs.catalog_timing import (
    _frame_nearest_anchor as _frame_nearest_anchor,
)
from slam_rs.catalog_timing import (
    match_framesets as match_framesets,
)
from slam_rs.catalog_timing import (
    pair_accel_onto_gyro as pair_accel_onto_gyro,
)
from slam_rs.frame_masks import FrameMasks, MaskCursor
from slam_rs.prefetch import prefetch
from slam_rs.rig import (
    IMU_ENTITY as IMU_ENTITY,
)
from slam_rs.rig import (
    RIG_ENTITY as RIG_ENTITY,
)
from slam_rs.rig import (
    TIMELINE as TIMELINE,
)
from slam_rs.rig import (
    WORLD_ENTITY as WORLD_ENTITY,
)
from slam_rs.trajectory import ASSOCIATION_TOLERANCE_NS, Trajectory, empty_trajectory, shift_clock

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

    def __post_init__(self) -> None:
        if self.downscale < 1:
            raise ValueError(f"downscale must be at least 1; got {self.downscale}")
        if self.decode_threads < 1:
            raise ValueError(f"decode_threads must be at least 1; got {self.decode_threads}")


DEFAULT_OPTIONS: FeedOptions = FeedOptions()


def _flat_float(column: pa.Array) -> Float64[ndarray, " n_values"]:
    # Rerun nests component values one list deep and arity another, so unwrap in a loop.
    values: pa.Array = column.drop_null()
    while pa.types.is_list(values.type) or pa.types.is_large_list(values.type) or pa.types.is_fixed_size_list(values.type):
        values = values.flatten()
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.float64)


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


def _transform_fields(statics: pa.Table, entity: str) -> tuple[list[float] | None, list[float] | None, list[float] | None, int | None]:
    def field(name: str) -> list[float] | None:
        column: str = f"{entity}:Transform3D:{name}"
        return _static_values(statics, column).tolist() if column in statics.column_names else None

    relation: list[float] | None = field("relation")
    return field("mat3x3"), field("quaternion"), field("translation"), int(relation[0]) if relation else None


PER_FRAME_INTRINSICS: tuple[str, ...] = ("Pinhole:image_from_camera", "Pinhole:resolution", "simplecv.components.DistortionCoefficients")


def read_camera_statics(statics: pa.Table, entity: str, per_frame: pa.Table | None = None) -> CameraStatics:
    """Pull one camera node's static (or per-frame median) components out of a statics table."""
    optional_radius: str = f"{entity}:distortion_valid_radius"

    def intrinsic(component: str) -> Float64[ndarray, " n"]:
        column: str = f"{entity}/pinhole:{component}"
        if column in statics.column_names or per_frame is None or column not in per_frame.column_names:
            return _static_values(statics, column)
        rows: list[list[float]] = [_flat_float(pa.array([cell])).tolist() for cell in per_frame[column].drop_null().to_pylist()]
        median, _deviation = _core.catalog_median_rows(rows)
        return np.asarray(median, dtype=np.float64)

    mat3x3_raw, quaternion, translation_raw, relation = _transform_fields(statics, entity)
    # Rerun's default relation is ParentFromChild; the core turns either form into ChildFromParent.
    mat3x3, translation = _core.catalog_child_from_parent(translation_raw or [0.0, 0.0, 0.0], mat3x3_raw, quaternion, relation)
    return CameraStatics(
        distortion_model=_static_string(statics, f"{entity}/pinhole:simplecv.components.DistortionModel"),
        distortion_coefficients=intrinsic("simplecv.components.DistortionCoefficients"),
        image_from_camera=intrinsic("Pinhole:image_from_camera"),
        resolution_wh=intrinsic("Pinhole:resolution"),
        transform_mat3x3=np.asarray(mat3x3, dtype=np.float64),
        transform_translation=np.asarray(translation, dtype=np.float64),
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
    """Decode packets (from a keyframe) to C-contiguous ``gray8`` on CPU.

    ``reformat(format="gray8")`` performs limited-to-full range expansion (raw Y shifts by up to 17 LSB on MSD) and
    combines ``SWS_AREA`` resize in one pass. Visible columns are explicitly copied (``ascontiguousarray`` would return
    a view into decoder-reused memory when unpadded).
    """
    if downscale < 1:
        raise ValueError(f"downscale must be at least 1; got {downscale}")
    for frame in decode_on_cpu(samples, codec, threads):
        gray = (
            frame.reformat(format="gray8")
            if downscale == 1
            else frame.reformat(
                width=max(frame.width // downscale, 1),
                height=max(frame.height // downscale, 1),
                format="gray8",
                interpolation="AREA",
            )
        )
        plane = gray.planes[0]
        padded: UInt8[ndarray, "h stride"] = np.frombuffer(plane, dtype=np.uint8).reshape(gray.height, plane.line_size)
        color: ColorCopy | None = None
        if color_downscale is not None:
            color_w, color_h = color_copy_size(gray.width, gray.height, color_downscale)
            color = partial(frame.to_ndarray, width=color_w, height=color_h, format="rgb24", interpolation="AREA")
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
        offset_ns: int = self.imu.cam_time_offset_ns
        samples: ImuStream = _read_imu(
            self.dataset, self.segment_id, self.imu_entity, first_ns - offset_ns, last_ns - offset_ns,
        )
        return replace(samples, t_ns=samples.t_ns + offset_ns)

    def ground_truth_between(self, first_ns: int, last_ns: int) -> Trajectory:
        if self.gt_dataset is None:
            return empty_trajectory()
        offset_ns: int = self.imu.cam_time_offset_ns
        return shift_clock(_read_ground_truth(self.gt_dataset, self.segment_id, first_ns - offset_ns, last_ns - offset_ns), offset_ns)

    def framesets(self, stop_ns: int | None = None, start_ns: int | None = None) -> Generator[Frameset, None, None]:
        # Prefetch on one worker thread so NVDEC/catalog reads hide behind tracking and stay on one CUDA thread.
        return prefetch(self._read_framesets(stop_ns, start_ns), PREFETCH_FRAMESETS)

    def _read_framesets(self, stop_ns: int | None, start_ns: int | None) -> Generator[Frameset, None, None]:
        # Reach past both window ends: forward for one lead sample past frame time, backward by a full frame period
        # so the first frameset of a window owns samples since the previous window's last frameset.
        frame_period_ns: int = int(1e9 / max(self.index.fps, 1))
        imu_period_ns: int = int(1e9 / max(self.imu.frequency_hz, 1.0))
        margin_ns: int = max(2 * frame_period_ns + 2 * imu_period_ns, 2_000_000)
        emitted_imu_t_ns: int = -(2**62)
        bounds: list[tuple[int, int]] = [
            (start, stop)
            for start, stop in _window_bounds(self.index.t_ns, self.window_ns)
            if (stop_ns is None or int(self.frame_t_ns[start]) <= stop_ns) and (start_ns is None or int(self.frame_t_ns[stop - 1]) >= start_ns)
        ]
        if not bounds:
            return
        mask_cursor: MaskCursor | None = None if self.masks is None else MaskCursor(self.masks)
        # Each camera decodes from the first frameset's frame to the last one's, chunk after chunk, across every window.
        first_frames: list[int] = [int(frame) for frame in self.index.frame_index[bounds[0][0]]]
        last_frames: list[int] = [int(frame) for frame in self.index.frame_index[bounds[-1][1] - 1]]
        chunks: range = range(
            min(self.video.chunk_of(position, frame) for position, frame in enumerate(first_frames)),
            max(self.video.chunk_of(position, frame) for position, frame in enumerate(last_frames)) + 1,
        )
        shared: SharedChunks = SharedChunks(self.video, chunks)
        decoders: list[Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]] = [
            self._camera_frames(shared.stream(position), self.video.streams[position].codec, camera, first_frames[position])
            for position, camera in enumerate(self.cameras)
        ]
        cursor: list[int] = [frame - 1 for frame in first_frames]
        # One selected frame and one decode cursor per camera: a
        # camera that contributes no frame to this frameset still has its own
        # frames decoded in order, because dropping one breaks the next.
        decoded: list[UInt8[ndarray, "h w"] | None] = [None] * len(self.cameras)
        decoded_colors: list[ColorCopy | None] = [None] * len(self.cameras)
        for start, stop in bounds:
            window_first_ns: int = int(self.frame_t_ns[start])
            window_last_ns: int = int(self.frame_t_ns[stop - 1])
            window_imu: ImuStream = self.imu_between(window_first_ns - margin_ns, window_last_ns + margin_ns)
            if len(window_imu) and emitted_imu_t_ns > -(2**62) and int(window_imu.t_ns[0]) > emitted_imu_t_ns + 1:
                raise ValueError(
                    f"{self.segment_id}: inertial gap at the window starting {window_first_ns} ns — "
                    f"the read begins at {int(window_imu.t_ns[0])} but the last emitted sample was {emitted_imu_t_ns}"
                )
            window_gt: Trajectory = self.ground_truth_between(window_first_ns - margin_ns, window_last_ns + margin_ns)
            camera_frames: list[Int64[ndarray, " n_window"]] = [
                self.video.streams[position].t_ns[self.index.frame_index[start:stop, position]] for position in range(len(self.cameras))
            ]
            for frameset_index in range(start, stop):
                images: list[UInt8[ndarray, "h w"]] = []
                for position, (camera, decoder) in enumerate(zip(self.cameras, decoders, strict=True)):
                    rig_camera: int = self.camera_positions[position]
                    wanted: int = int(self.index.frame_index[frameset_index, position])
                    while cursor[position] < wanted:
                        pair: tuple[UInt8[ndarray, "h w"], ColorCopy | None] | None = next(decoder, None)
                        if pair is None:
                            raise ValueError(f"{self.segment_id}: cam_{rig_camera:02d} ran out of frames at its frame {cursor[position] + 1}")
                        decoded[position], decoded_colors[position] = pair
                        cursor[position] += 1
                    current: UInt8[ndarray, "h w"] | None = decoded[position]
                    assert current is not None, f"cam_{rig_camera:02d} has no frame for frameset {frameset_index}"
                    if current.shape != (camera.height, camera.width):
                        raise ValueError(
                            f"{self.segment_id}: cam_{rig_camera:02d} decoded {current.shape}, calibration says {(camera.height, camera.width)}"
                        )
                    images.append(current)
                t_ns: int = int(self.frame_t_ns[frameset_index])
                if frameset_index % self.frame_stride or (start_ns is not None and t_ns < start_ns):
                    continue
                # Only a yielded frameset pays for its RGB copies.
                colors: list[UInt8[ndarray, "ch cw 3"]] | None = None
                if self.color_downscale is not None:
                    copies: list[ColorCopy] = [copy for copy in decoded_colors if copy is not None]
                    assert len(copies) == len(images), "every camera's decoder pairs its frames with an RGB copy"
                    colors = [copy() for copy in copies]
                lead_index: int = int(np.searchsorted(window_imu.t_ns, t_ns, side="right"))
                lead_ns: int = int(window_imu.t_ns[min(lead_index, len(window_imu) - 1)]) if len(window_imu) else t_ns
                frame_imu: ImuStream = window_imu.between(emitted_imu_t_ns, max(lead_ns, t_ns))
                if len(frame_imu):
                    emitted_imu_t_ns = int(frame_imu.t_ns[-1])
                # Each camera holds the mask at or before its own frame's stamp, not the frameset's reference stamp.
                masks: list[UInt8[ndarray, "mh mw"] | None] | None = (
                    None if mask_cursor is None else mask_cursor.at([int(frames[frameset_index - start]) for frames in camera_frames])
                )
                yield Frameset(
                    t_ns=t_ns,
                    images=blanked(images, self.blank_cameras),
                    imu=frame_imu,
                    ground_truth=_nearest_pose(window_gt, t_ns),
                    masks=masks,
                    colors=colors,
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
        values: Float64[ndarray, "n_samples 3"] = _flat_float(column).reshape(-1, 3)
        streams[sensor] = (row_t_ns[valid], values)
    try:
        return _core.catalog_pair_imu(streams["gyro"][0], streams["gyro"][1], streams["accel"][0], streams["accel"][1])
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error


def _read_ground_truth(dataset: DatasetEntry, segment_id: str, first_ns: int, last_ns: int) -> Trajectory:
    return _rig_trajectory(_read_window(dataset, segment_id, [RIG_ENTITY], first_ns, last_ns), segment_id)


def _rig_trajectory(table: pa.Table, segment_id: str) -> Trajectory:
    translation_column: str = f"{RIG_ENTITY}:Transform3D:translation"
    quaternion_column: str = f"{RIG_ENTITY}:Transform3D:quaternion"
    if translation_column not in table.column_names or quaternion_column not in table.column_names:
        return empty_trajectory()
    row_t_ns: Int64[ndarray, " n_rows"] = np.asarray(table[TIMELINE].combine_chunks().cast(pa.int64()))
    translations: pa.Array = table[translation_column].combine_chunks()
    quaternions: pa.Array = table[quaternion_column].combine_chunks()
    valid: Bool[ndarray, " n_rows"] = translations.is_valid().to_numpy(zero_copy_only=False)
    quaternion_valid: Bool[ndarray, " n_rows"] = quaternions.is_valid().to_numpy(zero_copy_only=False)
    if not np.array_equal(valid, quaternion_valid):
        # Refuse partial rows: dropping each column's nulls independently would pair translations with another row's rotation.
        disagreeing: Int64[ndarray, " n_disagreeing"] = np.flatnonzero(valid != quaternion_valid)
        raise ValueError(
            f"{segment_id}: {disagreeing.size} of {row_t_ns.size} rig rows carry a translation without a quaternion or "
            f"a quaternion without a translation, the first at {int(row_t_ns[disagreeing[0]])} ns; a pose needs both, "
            f"and reading each component off its own rows would give it another row's rotation"
        )
    position_m: Float64[ndarray, "n_poses 3"] = _flat_float(translations).reshape(-1, 3)
    if position_m.shape[0] == 0:
        return empty_trajectory()
    quaternion_xyzw: Float64[ndarray, "n_poses 4"] = _flat_float(quaternions).reshape(-1, 4)
    return Trajectory(
        t_ns=row_t_ns[valid],
        position_m=position_m,
        quaternion_wxyz=np.column_stack([quaternion_xyzw[:, 3], quaternion_xyzw[:, 0:3]]),
    )


def select_cameras(statics: pa.Table, cameras: Sequence[str], camera_names: tuple[str, ...] | None) -> tuple[int, ...]:
    names: list[str | None] = [
        _static_string(statics, column) if (column := f"{camera}:name") in statics.column_names else None for camera in cameras
    ]
    return tuple(_core.catalog_select_cameras(list(cameras), names, list(camera_names) if camera_names is not None else None))


def imu_t_rig(rig_statics: pa.Table, rig: str, imu: str) -> list[float]:
    """The IMU node's ``imu_T_rig`` (row-major); an IMU without a Transform3D must be the rig's ``reference``."""
    mat3x3, quaternion, translation, relation = _transform_fields(rig_statics, imu)
    if mat3x3 is None and quaternion is None and translation is None:
        reference: str | None = _static_string(rig_statics, f"{rig}:reference") if f"{rig}:reference" in rig_statics.column_names else None
        if reference != imu.rsplit("/", 1)[-1]:
            raise ValueError(f"{imu} has no Transform3D and the rig's reference is {reference!r}, so the IMU cannot be placed")
    if mat3x3 is None and quaternion is None:
        mat3x3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return _core.catalog_imu_t_rig(translation or [0.0, 0.0, 0.0], mat3x3, quaternion, relation)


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
    columns: list[tuple[str, str]] = [(str(c.entity_path), str(c.component)) for c in one.schema().component_columns()]
    try:
        rig_entity, rig_entities, imu_entity = _core.catalog_rig_layout(columns, options.rig, options.imu)
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    rig_statics: pa.Table = one.filter_contents([WORLD_ENTITY, rig_entity, imu_entity]).reader(index=None).to_arrow_table()
    # Validate calibration before fetching or decoding camera payloads.
    try:
        imu_T_rig: list[float] = imu_t_rig(rig_statics, rig_entity, imu_entity)
        calibration: ImuCalibration = ImuCalibration.from_catalog(rig_statics, imu_entity)
        applied_shift_ns: int | None = ImuTimeShift.from_catalog(rig_statics, imu_entity).applied_ns
        if applied_shift_ns is None:
            raise ValueError(f"{imu_entity} states no applied time shift (simplecv.ImuTimeShift:applied_ns); say 0 when none was applied")
        gravity_ms2: float | None = Gravity.from_catalog(rig_statics, WORLD_ENTITY).magnitude_ms2
        imu: ImuCalib = imu_calib(calibration, np.eye(4, dtype=np.float64), applied_shift_ns, gravity_ms2)
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    camera_count: int = len(rig_entities)
    camera_statics: pa.Table = (
        one.filter_contents(rig_entities + [f"{entity}/pinhole" for entity in rig_entities]).reader(index=None).to_arrow_table()
    )
    camera_positions: tuple[int, ...] = select_cameras(camera_statics, rig_entities, options.camera_names)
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
    if any(f"{pinhole}:{component}" not in camera_statics.column_names for pinhole in pinholes for component in PER_FRAME_INTRINSICS):
        per_frame = _read_window(sensor_dataset, segment_id, pinholes, int(index.t_ns[0]), int(index.t_ns[-1]))
    fed_statics: list[CameraStatics] = [
        read_camera_statics(camera_statics, rig_entities[position], per_frame) for position in camera_positions
    ]
    cameras: tuple[CameraCalib, ...] = tuple(
        camera_calib(number, statics, options.downscale, imu_T_rig) for number, statics in enumerate(fed_statics)
    )
    masks: FrameMasks | None = None
    if mask_entity is not None:
        masks = FrameMasks(
            sensor_dataset if mask_dataset is None else mask_dataset,
            segment_id,
            [f"{rig_entities[position]}/pinhole/{mask_entity}" for position in camera_positions],
            [(int(statics.resolution_wh[0]), int(statics.resolution_wh[1])) for statics in fed_statics],
        )
    imu_T_body: Float64[ndarray, "4 4"] = np.asarray(imu_T_rig, dtype=np.float64).reshape(4, 4)
    properties: pa.Table = one.filter_contents(["/__properties", "/__properties/**"]).reader(index=None).to_arrow_table()
    capture_start_time_ns: int = _static_int(properties, "property:capture:start_time_ns")
    return SegmentFeed(
        segment_id=segment_id,
        cameras=cameras,
        imu=replace(imu, imu_T_body=imu_T_body),
        capture_start_time_ns=capture_start_time_ns,
        export_offset_ns=_core.catalog_video_time_offset(min(int(stream.t_ns[0]) for stream in streams), capture_start_time_ns),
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
            ground_truth: DatasetEntry | None = client.get_dataset("gt") if "gt" in datasets else None
            segment_ids: list[str] = list(base.segment_ids())
            if len(segment_ids) != 1:
                raise ValueError(f"{source.base_rrd} holds {len(segment_ids)} segments; the feed reads one")
            mask_dataset: DatasetEntry | None = client.get_dataset("masks") if "masks" in datasets else None
            yield _build_feed(
                base, ground_truth, segment_ids[0], options, frame_stride, window_s, decode_device,
                mask_dataset=mask_dataset, mask_entity=mask_entity,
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
                # The public catalog API merges layers. A GT-only local catalog
                # keeps estimates on the animated rig out of every scoring read.
                gt_server: rr.server.Server = stack.enter_context(rr.server.Server())
                ground_truth = gt_server.client().create_dataset("gt")
                ground_truth.register([resolved.ground_truth_uri]).wait()
            yield _build_feed(
                resolved.dataset, ground_truth,
                resolved.segment_id, options, frame_stride, window_s, decode_device, mask_entity=mask_entity,
            )
