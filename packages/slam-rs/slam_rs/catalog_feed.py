"""One ``dataforge:v1`` segment as calibration, IMU, ground truth and grayscale framesets.

The feed is the Python half of the estimator's data contract: it reads a segment
either from a catalog URL or from a local ``.rrd`` served in process, and hands
the Rust core CPU grayscale images with integer-nanosecond timestamps.

Five decisions matter here because each one can change the numbers:

* **Pixels.** The default CPU path hands the samples to PyAV as packets (no container) and decodes AV1 by
  single-threaded dav1d to ``gray8``. The MSD streams are limited-range
  ``yuv420p`` with flat chroma, so the ``gray8`` reformat (limited to full
  expansion) is what recovers the original grayscale; the raw Y plane is off by
  up to 17 LSB. dav1d also pads rows, so the decoded plane's ``line_size``
  exceeds the frame width and the copy honours it. The CUDA path uses
  SimpleCV's NVDEC reader and GPU RGB-to-gray conversion; its pixel rounding differs.
  ``simplecv.catalog_video_reader.select_decode_device`` is the rule every tool
  follows: NVDEC when CUDA is available, otherwise the CPU decoder.
* **Round trips.** Video goes through SimpleCV's ``CatalogVideoReader``: a
  blob-free index of every fed camera, then GOP-aligned time chunks of all of
  them in one query each, the next chunk fetched while this one decodes, so
  memory is a few chunks whatever the segment's length. Each camera's decoder
  runs chunk after chunk through the whole read. IMU and ground truth are read
  per time window of framesets on ``video_time``. Time filters compare ``video_time`` in its own type: a cast is not
  pushed down to the server and scans the whole recording. Decimated AV1 decode
  is a known upstream hazard: every frame is decoded and ``frame_stride`` only
  decides which framesets are yielded.
* **Rig shape.** The segment states its rig: the rig, cameras and IMU come from its schema, and the frameset
  tolerance, the accel pairing and the ``video_time`` origin from its timestamps, all by the rules of the Rust
  ``slam_rs::catalog`` module (through ``_core``), so this feed and ``slam-rs replay --catalog`` cannot disagree.
  :class:`FeedOptions` carries only the caller's choices: which cameras are fed and in what order, and the integer
  downscale applied to frames *and* intrinsics.
* **Clocks.** DataForge stores frames, IMU and ground truth on the same
  ``video_time`` clock. All three reach the estimator's inertial clock by adding
  ``cam_time_offset_ns``, derived from the catalog's signed
  ``simplecv.ImuTimeShift.applied_ns``. Query bounds make the inverse conversion. Factory
  per-camera offsets are not applied again.
  MSD's offset is zero, so every MSD number is unchanged by this.
* **Geometry.** ``Pinhole:image_from_camera`` is column-major, ``Pinhole:resolution``
  is ``(width, height)`` while the decoded array is ``(height, width)``, and the
  camera ``Transform3D`` is ``ChildFromParent`` — that is ``cam_T_imu``, and it is
  inverted here. msd-g2 stores its images rotated into portrait with the
  calibration rotated to match, so nothing may assume a landscape frame or a
  shared orientation across cameras.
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
from slam_rs.catalog_timing import _frame_nearest_anchor as _frame_nearest_anchor
from slam_rs.catalog_timing import (
    match_framesets as match_framesets,
)
from slam_rs.catalog_timing import (
    pair_accel_onto_gyro as pair_accel_onto_gyro,
)
from slam_rs.frame_masks import FrameMasks, MaskCursor
from slam_rs.prefetch import prefetch
from slam_rs.rig import IMU_ENTITY as IMU_ENTITY
from slam_rs.rig import RIG_ENTITY as RIG_ENTITY
from slam_rs.rig import TIMELINE as TIMELINE
from slam_rs.rig import WORLD_ENTITY as WORLD_ENTITY
from slam_rs.trajectory import ASSOCIATION_TOLERANCE_NS, Trajectory, empty_trajectory, shift_clock

PREFETCH_FRAMESETS: int = 64
"""Framesets the feed decodes ahead of its caller: two NVDEC batches of 32, so one batch's decode hides behind tracking.

The queue holds at most this many framesets' gray8 images (``sum(h * w)`` bytes each: 7 MB on the 1920 px Insta360
lenses, 0.6 MB on MSD), and their masks are the cursor's own; the decoder's current batch or window comes on top.
"""

DEFAULT_WINDOW_S: float = 60.0
"""Time window a long segment is cut into: a 7.6 s two-camera segment is 8.5 MB, so a 2,000 s one is not one query."""

@dataclass(slots=True, frozen=True)
class Frameset:
    """One synchronised multi-camera capture, decoded to grayscale."""

    t_ns: int
    """Shared capture timestamp of every image, on the estimator's inertial clock."""
    images: list[UInt8[ndarray, "h w"]]
    """One C-contiguous grayscale image per camera, in rig camera order."""
    imu: ImuStream
    """Inertial samples since the previous frameset, running one sample past :attr:`t_ns`.

    The lead sample matters: a backend that integrates up to the frame time and
    blocks until it can deadlocks on the very first frameset if it is only ever
    given samples at or before that time.
    """
    ground_truth: Float64[ndarray, " 7"] | None
    """Nearest ground-truth pose as ``[tx, ty, tz, qw, qx, qy, qz]``, or None without a ``gt`` layer."""
    masks: list[UInt8[ndarray, "mh mw"] | None] | None = None
    """Per camera, the latest segmentation mask at or before its frame (``slam_rs.frame_masks``), or None for a camera with
    no mask yet; None for the whole frameset when the feed reads no mask layer."""
    colors: list[UInt8[ndarray, "ch cw 3"]] | None = None
    """Per camera, the frame in RGB at :func:`color_copy_size` (:attr:`SegmentFeed.color_downscale`), for colouring what
    is drawn (the estimator never sees it); None when the feed decodes gray only."""

    def image_digests(self) -> tuple[str, ...]:
        """Digest each camera's contiguous gray8 buffer in image order.

        Hash on demand for pixel comparisons and clip dumps, avoiding hashing cost
        in the feed loop and avoiding a temporary bytes copy.

        Returns:
            One hex digest per camera.
        """
        return tuple(hashlib.sha256(image).hexdigest() for image in self.images)

    def digest(self) -> str:
        """Digest of the timestamp and the per-camera digests: one value per frameset.

        Returns:
            One hex digest for the whole frameset.
        """
        rolled = hashlib.sha256(np.int64(self.t_ns).tobytes())
        for camera_digest in self.image_digests():
            rolled.update(bytes.fromhex(camera_digest))
        return rolled.hexdigest()


@dataclass(slots=True, frozen=True)
class LocalSegment:
    """A segment read from ``.rrd`` files on disk, served in process."""

    base_rrd: Path
    """Base layer: video, IMU and calibration."""
    gt_rrd: Path | None = None
    """Ground-truth layer; omitted when the dataset has none."""
    mask_rrd: Path | None = None
    """Mask layer (``slam_rs.frame_masks``); None reads the masks, if any are asked for, from the base layer."""


@dataclass(slots=True, frozen=True)
class CatalogSegment:
    """A segment read from a running catalog server."""

    url: str
    """Catalog URL, e.g. ``rerun+http://<host>:9988``."""
    dataset_name: str
    """Dataset entry name on that server."""
    segment_id: str
    """Segment within the dataset."""
    dataset: DatasetEntry | None = None
    """Resolved dataset handle; absent until availability has been checked."""
    ground_truth_uri: str | None = None
    """Registered ground-truth RRD, resolved from the catalog and readable by this worker."""

    @property
    def has_ground_truth(self) -> bool:
        """Whether the resolved segment has a ground-truth layer."""
        return self.ground_truth_uri is not None


def resolve_catalog_segments(sources: Sequence[CatalogSegment], require_ground_truth: bool = False) -> tuple[CatalogSegment, ...]:
    """Resolve segment availability with one manifest query per catalog dataset.

    Resolved handles can be passed to ``open_segment`` without another lookup.
    Ground-truth requirements are selected by the caller's scoring policy.
    """
    datasets: dict[tuple[str, str], DatasetEntry] = {}
    layers: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    resolved: list[CatalogSegment] = []
    for source in sources:
        key: tuple[str, str] = (source.url, source.dataset_name)
        if key not in datasets:
            dataset: DatasetEntry = CatalogClient(source.url).get_dataset(source.dataset_name)
            datasets[key] = dataset
            layers[key] = {}
            # One row per segment; its layer names and storage URLs are parallel lists.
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
"""Where a feed gets its data; the rest of the module does not care which."""


@dataclass(slots=True, frozen=True)
class FeedOptions:
    """How the caller wants a segment fed. None of it is data: the segment states its own rig, calibration and clocks."""

    camera_names: tuple[str, ...] | None = None
    """Cameras to feed, by their ``name`` static or ``cam_NN`` id, in the order the estimator gets them; None feeds every
    video camera in rig order."""
    downscale: int = 1
    """Integer factor applied to the decoded frames and to the intrinsics; 1 feeds the stored resolution."""
    decode_threads: int = 1
    """PyAV decoder threads per camera stream; 1 is the single-threaded reference decode, more use frame threading."""
    rig: str | None = None
    """The rig (``rig_NN``) when the segment has more than one with video cameras and an IMU."""
    imu: str | None = None
    """The IMU (``imu_NN``) when the rig has more than one."""

    def __post_init__(self) -> None:
        """Refuse options the feed cannot honour, before anything reads a recording with them.

        Raises:
            ValueError: If ``downscale`` or ``decode_threads`` is below one.
        """
        if self.downscale < 1:
            raise ValueError(f"downscale must be at least 1; got {self.downscale}")
        if self.decode_threads < 1:
            raise ValueError(f"decode_threads must be at least 1; got {self.decode_threads}")


DEFAULT_OPTIONS: FeedOptions = FeedOptions()
"""Every video camera of the rig, in rig order, at its stored resolution."""


def _flat_float(column: pa.Array) -> Float64[ndarray, " n_values"]:
    """Every non-null value of a temporal component column, flat and float64.

    Rerun nests a component's values one list deep and the component's own arity
    another (``list<fixed_size_list<3>>`` for a ``Transform3D:translation``,
    ``list<double>`` for ``Scalars:scalars``), so the unwrapping is a loop rather
    than a fixed number of ``flatten`` calls.
    """
    values: pa.Array = column.drop_null()
    while pa.types.is_list(values.type) or pa.types.is_large_list(values.type) or pa.types.is_fixed_size_list(values.type):
        values = values.flatten()
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.float64)


def _static_cell(statics: pa.Table, column: str) -> pa.Scalar:
    """Row zero of one static component column.

    A static is logged once, so row zero is the value — but a rig node that
    carries no statics at all reached ``statics[column][0]`` as an ``IndexError``
    out of pyarrow with nothing in it that says which component was being read.
    The three readers below differ only in what they make of the cell.

    Args:
        statics: Single-row table from ``filter_contents(...).reader(index=None)``.
        column: Component column name, e.g. ``/world/rig_00:reference``.

    Returns:
        The cell, valid.

    Raises:
        ValueError: If the column is absent, the table has no rows, or the cell is null.
    """
    if column not in statics.column_names:
        raise ValueError(f"static column {column} is missing")
    if statics.num_rows == 0:
        raise ValueError(f"static column {column} has no rows")
    cell: pa.Scalar = statics[column][0]
    if not cell.is_valid:
        raise ValueError(f"static column {column} is null")
    return cell


def _static_scalar(cell: pa.Scalar) -> object:
    """The one Python value in a static cell, whether or not Rerun wrapped it in a list."""
    return cell.values.to_pylist()[0] if isinstance(cell, pa.ListScalar | pa.LargeListScalar) else cell.as_py()


def _static_values(statics: pa.Table, column: str) -> Float64[ndarray, " n"]:
    """One static list component as a flat float64 array."""
    return np.asarray(_static_cell(statics, column).values.to_pylist(), dtype=np.float64).ravel()


def _static_string(statics: pa.Table, column: str) -> str:
    """One static string component, bare or wrapped in a single-element list."""
    value: object = _static_scalar(_static_cell(statics, column))
    if not isinstance(value, str):
        raise ValueError(f"static column {column} is not a string: {value!r}")
    return value


def _static_int(statics: pa.Table, column: str) -> int:
    """One static integer component, read without passing through float64.

    A device clock is around 1e13 ns today, which float64 holds exactly, but the
    margin to 2^53 is only three decades and the whole point of this value is that
    it is added to timestamps that must stay exact.
    """
    value: object = _static_scalar(_static_cell(statics, column))
    if not isinstance(value, int):
        raise ValueError(f"static column {column} is not an integer: {value!r}")
    return value


PER_FRAME_INTRINSICS: tuple[str, ...] = ("Pinhole:image_from_camera", "Pinhole:resolution", "simplecv.components.DistortionCoefficients")
"""The pinhole components a camera may ship per frame (schema section 6.2: ARKit's autofocus) instead of static."""


def read_camera_statics(statics: pa.Table, entity: str, per_frame: pa.Table | None = None) -> CameraStatics:
    """Pull one camera node's static components out of a statics table.

    Args:
        statics: Single-row table from ``filter_contents(...).reader(index=None)``.
        entity: Camera node entity path, e.g. ``/world/rig_00/cam_00``.
        per_frame: The camera's pinhole rows over the replayed frames, for the intrinsics it ships per frame instead of
            static; each is the per-element median of its rows (``_core.catalog_median_rows``, the one rule).

    Returns:
        The raw statics, unconverted.
    """
    optional_radius: str = f"{entity}:distortion_valid_radius"

    def intrinsic(component: str) -> Float64[ndarray, " n"]:
        column: str = f"{entity}/pinhole:{component}"
        if column in statics.column_names or per_frame is None or column not in per_frame.column_names:
            return _static_values(statics, column)
        rows: list[list[float]] = [_flat_float(pa.array([cell])).tolist() for cell in per_frame[column].drop_null().to_pylist()]
        median, _deviation = _core.catalog_median_rows(rows)
        return np.asarray(median, dtype=np.float64)

    def transform(name: str) -> list[float] | None:
        column: str = f"{entity}:Transform3D:{name}"
        return _static_values(statics, column).tolist() if column in statics.column_names else None

    relation: list[float] | None = transform("relation")
    # Rerun's default relation is ParentFromChild; the core turns either form into the ChildFromParent one.
    mat3x3, translation = _core.catalog_child_from_parent(
        transform("translation") or [0.0, 0.0, 0.0], transform("mat3x3"), transform("quaternion"), int(relation[0]) if relation else None
    )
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
"""A decoded frame's small RGB copy, made when called: a feed converts only the frames of the framesets it yields."""
ChunkDecoder: TypeAlias = Callable[[Sequence[UInt8[ndarray, " n_bytes"]], Sequence[bool]], Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]]
"""One camera's decoder: a chunk's samples and keyframe flags (from a keyframe) to its frames, paired with RGB copies or None."""


def blanked(images: list[UInt8[ndarray, "h w"]], cameras: tuple[int, ...]) -> list[UInt8[ndarray, "h w"]]:
    """The frameset's images with those of ``cameras`` (feed positions) black (:attr:`SegmentFeed.blank_cameras`); the
    others are the same arrays."""
    return [np.zeros_like(image) if position in cameras else image for position, image in enumerate(images)] if cameras else images


def color_copy_size(width: int, height: int, color_downscale: int) -> tuple[int, int]:
    """``(width, height)`` of the RGB copy of a ``width`` x ``height`` frame: each side divided and floored, at least one.

    Both decoders area-resample to this size, so a keypoint's colour does not depend on the decode device.
    """
    if color_downscale < 1:
        raise ValueError(f"color_downscale must be at least 1; got {color_downscale}")
    return max(width // color_downscale, 1), max(height // color_downscale, 1)


def decode_gray(
    samples: Sequence[Buffer], codec: CatalogCodecName, downscale: int = 1, threads: int = 1, color_downscale: int | None = None
) -> Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]:
    """Decode a window of samples (from a keyframe) to C-contiguous ``gray8`` frames on the CPU, one decoder thread unless
    ``threads`` asks for more (``simplecv.catalog_video_codec.decode_on_cpu``: PyAV, no container, no torchcodec).

    ``reformat(format="gray8")`` performs the limited-to-full range expansion the
    MSD streams need; reading the raw Y plane instead is a systematic photometric
    shift of up to 17 LSB. dav1d pads each row, so the plane's ``line_size``
    exceeds the frame width and the visible columns are sliced out.

    The plane is read through the buffer protocol and the visible columns are
    copied once (T06): ``bytes(plane)`` used to copy the padded plane first, at
    0.751 ms a frame against 0.677 ms. The copy is explicit rather than
    :func:`numpy.ascontiguousarray`, which would return the slice untouched on a
    frame the decoder did not pad — a view into memory the decoder reuses for the
    next frame.

    A ``downscale`` above one asks the same ``swscale`` call for the smaller frame
    with ``SWS_AREA``: one conversion, colour and size together, which is the
    combined area-resampling operation. Converting first and resampling
    afterwards is a second, different filter and a different trajectory.

    Args:
        samples: Access units in decode order, the first a keyframe.
        codec: Codec of the samples.
        downscale: Integer factor to shrink each frame by.
        threads: Decoder threads; above one PyAV decodes with frame threading (same pixels, more latency).
        color_downscale: Also pair each frame with an RGB copy at :func:`color_copy_size` of the gray frame (a second
            ``SWS_AREA`` call on the same decoded picture, made when the copy is called); None pairs it with None. The gray
            frame is the same either way.

    Yields:
        ``(gray, colour copy or None)`` per frame, in decode order.

    Raises:
        ValueError: If ``downscale`` is below one.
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
    """Frameset timing, read without touching a single encoded sample.

    A frameset is one row: its ``video_time``, and the frame each fed camera
    contributes to it. On a hardware-synced rig fed whole that is the identity —
    frameset ``i`` is frame ``i`` of every camera — and on RoboCap it is the
    nearest-match table built by this feed.
    """

    t_ns: Int64[ndarray, " n_framesets"]
    """Frameset timestamps on ``video_time``: the median of the frames in each one."""
    frame_index: Int64[ndarray, "n_framesets n_cameras"]
    """Which frame of each fed camera belongs to each frameset, non-decreasing down each column."""
    fps: int
    """Nominal frame rate, rounded from the timestamps."""


@dataclass(slots=True, frozen=True)
class SegmentFeed:
    """One segment's calibration, inertial data, ground truth and grayscale framesets."""

    segment_id: str
    """Segment this feed reads."""
    cameras: tuple[CameraCalib, ...]
    """Camera calibrations, in rig order; a frameset's images follow the same order."""
    imu: ImuCalib
    """IMU calibration, noise model included."""
    capture_start_time_ns: int
    """``property:capture:start_time_ns``: add it to a ``video_time`` to reach the absolute device clock."""
    export_offset_ns: int
    """What an exported trajectory adds to its ``video_time`` stamps to land on the absolute device clock.

    :attr:`capture_start_time_ns` on a rig whose ``video_time`` is relative to it,
    and zero on one that records the device clock directly
    (``slam_rs::catalog::video_time_offset_ns``). The rule is the recording's, not
    the tool's: two tools reading it from the feed cannot disagree about it.
    """
    frame_t_ns: Int64[ndarray, " n_frames"]
    """Timestamp of every frameset on the inertial clock, before ``frame_stride`` is applied.

    That is ``video_time`` plus :attr:`ImuCalib.cam_time_offset_ns`, which is the
    clock the estimator, the exported trajectory and ground-truth CSV exports are on.
    """
    camera_positions: tuple[int, ...]
    """Rig index of each fed camera, in the order a frameset's images arrive."""
    rig_cameras: int
    """Video cameras the rig has, of which :attr:`camera_positions` are the fed ones."""
    imu_entity: str
    """The IMU the feed reads, e.g. ``/world/rig_00/imu_00``."""
    options: FeedOptions
    """The caller's choices, exactly as stated."""
    frame_stride: int
    """Yield every n-th frameset. Every frame is still decoded: decimated AV1 decode is unreliable."""
    dataset: DatasetEntry
    """Dataset the video samples are fetched from."""
    gt_dataset: DatasetEntry | None
    """Dataset the ground-truth poses come from; None when the source has no ``gt`` layer."""
    index: _VideoIndex
    """Frameset timing, the per-camera frames behind it, and the codec."""
    window_ns: int
    """Longest time window of IMU and ground truth fetched in one round trip."""
    video: CatalogVideoReader
    """In feed order."""
    decode_device: Literal["cpu", "cuda"] = "cpu"
    """Pixel decoder; CUDA decodes on NVDEC through simplecv's packet decoder, with GPU resize."""
    masks: FrameMasks | None = None
    """The fed cameras' segmentation masks; None feeds every frame unmasked."""
    color_downscale: int | None = None
    """Also hand each frameset its frames in RGB, this many times smaller (:attr:`Frameset.colors`), from the same decode;
    None decodes gray only. Logging only: the gray frames and what the estimator does are the same either way."""
    blank_cameras: tuple[int, ...] = ()
    """Cameras (by feed position) fed black images instead of their frames: a mono-inertial proxy on a stereo rig.

    A stereo-off switch is not a valid proxy: stereo observations would still reach the estimator and give it metric
    scale. Black images give the frontend nothing to detect or track (``tests/test_vio_bootstrap.py``)."""

    @property
    def has_ground_truth(self) -> bool:
        """Whether a ``gt`` layer is attached."""
        return self.gt_dataset is not None

    @property
    def video_time_offset_ns(self) -> int:
        """What an exported trajectory stamp (estimator clock + :attr:`export_offset_ns`) minus is the segment's ``video_time``."""
        return self.export_offset_ns + self.imu.cam_time_offset_ns

    def stop_ns_after(self, max_framesets: int | None) -> int | None:
        """When a count of framesets runs out, as a time :meth:`framesets` can stop at.

        A caller counts framesets and the feed reads by time, so the count has to
        become the timestamp of the last frameset that will be yielded. Without
        it the feed is told to run to the end of the segment and fetches a whole
        window nothing below will decode — on the RoboCap rig, thirty seconds of
        four 1080p H.264 streams.

        Args:
            max_framesets: Framesets the caller will consume; None to run on.

        Returns:
            The last yielded frameset's timestamp, or None where the caller set
            no count.
        """
        if max_framesets is None:
            return None
        last_index: int = min(max(max_framesets - 1, 0) * self.frame_stride, len(self.frame_t_ns) - 1)
        return int(self.frame_t_ns[last_index])

    def imu_between(self, first_ns: int, last_ns: int) -> ImuStream:
        """Every inertial sample with ``first_ns <= t <= last_ns``, on the inertial clock."""
        offset_ns: int = self.imu.cam_time_offset_ns
        samples: ImuStream = _read_imu(
            self.dataset, self.segment_id, self.imu_entity, first_ns - offset_ns, last_ns - offset_ns,
        )
        return replace(samples, t_ns=samples.t_ns + offset_ns)

    def ground_truth_between(self, first_ns: int, last_ns: int) -> Trajectory:
        """Ground-truth rig poses over ``[first_ns, last_ns]`` of the inertial clock.

        The layer stores them on ``video_time``, like the frames, so the window is
        asked for in that clock and the answer comes back in the inertial one.
        Empty where there is nothing to give: no ``gt`` layer at all, or a window
        the layer does not cover. Whether the segment *has* a layer is
        :attr:`has_ground_truth`, which is the distinction a caller acts on;
        callers of this test :func:`len`.

        Raises:
            ValueError: If the layer's translation and rotation are not valid on
                the same rows, so no pose can be read off it
                (:func:`_rig_trajectory`).
        """
        if self.gt_dataset is None:
            return empty_trajectory()
        offset_ns: int = self.imu.cam_time_offset_ns
        return shift_clock(_read_ground_truth(self.gt_dataset, self.segment_id, first_ns - offset_ns, last_ns - offset_ns), offset_ns)

    def framesets(self, stop_ns: int | None = None, start_ns: int | None = None) -> Generator[Frameset, None, None]:
        """Decode the segment and yield one frameset at a time, read ahead on a worker thread.

        One worker thread per iterator runs :meth:`_read_framesets` (decode, inertial, ground-truth and mask reads) up
        to :data:`PREFETCH_FRAMESETS` framesets ahead of the caller (:func:`slam_rs.prefetch.prefetch`), so the
        tracker does not stop while the next window or NVDEC batch decodes: decoding, the catalog reads and the
        tracker all release the GIL. The framesets, their order and their timestamps are those of the inline read; a
        worker error is raised here; closing the iterator stops the worker. Every NVDEC decoder is opened, used and
        closed on that one thread, and binds its CUDA device there itself (``simplecv.video_io.bind_cuda_device``).
        See :meth:`_read_framesets` for the arguments.
        """
        return prefetch(self._read_framesets(stop_ns, start_ns), PREFETCH_FRAMESETS)

    def _read_framesets(self, stop_ns: int | None, start_ns: int | None) -> Generator[Frameset, None, None]:
        """Decode the segment and yield one frameset at a time, on the calling thread.

        Inertial samples and ground truth are fetched one window at a time; the
        video comes chunk by chunk from :attr:`video`, every camera's chunk in one
        query, the next fetched while this one decodes, and each camera's decoder
        carries on across windows. CPU decoding holds one image per camera; CUDA
        holds a batch per camera. Masks come through this iterator's own short
        window (``slam_rs.frame_masks.MaskCursor``), whatever the video window.

        Each frameset carries the inertial samples since the previous one, running
        one sample past its own timestamp, and the nearest ground-truth pose.

        A caller that stops early states where, because the fetch is a window
        ahead of what it yields: a consumer breaking out of the loop has already
        paid for a whole window of IMU and a chunk of encoded samples that nothing
        will read.

        Args:
            stop_ns: Last frameset time worth reading, on the inertial clock; a
                window opening past it is not fetched at all. None reads to the
                end of the segment. Framesets up to the end of the window that
                covers it are still yielded, because a window is the unit that is
                read.
            start_ns: First frameset time worth yielding; windows that end before it
                are not fetched, and the frames of the window that covers it are
                decoded but not yielded. The first yielded frameset carries every
                inertial sample since that window's start. None starts at the beginning.

        Yields:
            Framesets in time order, every :attr:`frame_stride`-th one.

        Raises:
            ValueError: If a camera's decoder runs dry before the window ends, a
                decoded frame disagrees with the calibrated resolution, or a
                window's inertial read leaves a gap at the boundary.
        """
        # Each read reaches past both ends of its window. Forward, because a
        # frameset needs one sample beyond its own timestamp. Backward by a whole
        # frame period, because the first frameset of a window owns the samples
        # since the *previous* window's last frameset, which is one frame earlier —
        # a margin of a few IMU periods silently drops 16 ms of every boundary at
        # 54 Hz, which is what the gap check below is here to catch.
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
        """One camera's decoder, called once per chunk with the chunk's samples and keyframe flags (from a keyframe). Keeps the
        reference pixel conversion distinct from NVDEC; with :attr:`color_downscale`, pairs each frame with its RGB copy."""
        if self.decode_device == "cuda":
            from slam_rs.cuda_decode import CudaGrayDecoder

            return CudaGrayDecoder(codec, (camera.height, camera.width), self.options.downscale, self.color_downscale)
        return lambda samples, _keyframes: decode_gray(samples, codec, self.options.downscale, self.options.decode_threads, self.color_downscale)

    def _camera_frames(
        self, chunks: Iterator[StreamPackets], codec: CatalogCodecName, camera: CameraCalib, first_frame: int
    ) -> Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]:
        """One fed camera's frames from ``first_frame`` on, one decoder call per chunk; each chunk starts on a keyframe, so
        chunk after chunk gives the frames of one decoder over the whole stream (the CUDA decoder carries the stream's format
        from chunk to chunk)."""
        decode: ChunkDecoder = self._open_decoder(codec, camera)
        for packets in chunks:
            # A frame before the stream's first keyframe cannot be decoded; skipping it would misalign every later frame.
            # Only the stream's first chunk has a lead; a later chunk starting past first_frame is the normal case.
            if packets.first <= first_frame < packets.first + packets.lead:
                raise ValueError(f"{self.segment_id}: camera {camera.index} starts mid-GOP: frame {first_frame} precedes its first keyframe")
            if packets.lead == len(packets.samples):  # empty, or all lead before the stream's first keyframe
                continue
            frame: int = packets.first + packets.lead
            for pair in decode(packets.samples[packets.lead :], packets.keyframes[packets.lead :]):
                if frame >= first_frame:
                    yield pair
                frame += 1


def _window_bounds(t_ns: Int64[ndarray, " n_framesets"], window_ns: int) -> list[tuple[int, int]]:
    """Cut the framesets into half-open ranges of ``window_ns`` each (at least one frameset): the IMU and ground-truth reads.

    The video does not follow these windows (each camera's decoder runs chunk after chunk), so they need not start on keyframes.
    """
    bounds: list[tuple[int, int]] = []
    start: int = 0
    while start < len(t_ns):
        stop: int = max(start + 1, int(np.searchsorted(t_ns, int(t_ns[start]) + window_ns, side="left")))
        bounds.append((start, stop))
        start = stop
    return bounds


def _read_video_index(streams: Sequence[StreamIndex], segment_id: str, camera_positions: Sequence[int], tolerance_ns: int) -> _VideoIndex:
    """Match the fed cameras' frames into framesets, from their blob-free indexes (feed order)."""
    if not streams:
        raise ValueError(f"{segment_id}: no camera was selected, so no video columns were read")
    per_camera_times: list[Int64[ndarray, " n_frames"]] = [stream.t_ns for stream in streams]
    if tolerance_ns == 0:
        # A zero tolerance means identical stamp lists: a frameset is "all cameras at the same video_time", and the
        # identity table is what a matcher would return.
        frameset_t_ns: Int64[ndarray, " n_framesets"] = per_camera_times[0]
        frame_index: Int64[ndarray, "n_framesets n_cameras"] = np.tile(
            np.arange(len(frameset_t_ns), dtype=np.int64).reshape(-1, 1), (1, len(per_camera_times))
        )
    else:
        frameset_t_ns, frame_index = match_framesets(per_camera_times, tolerance_ns)
    if len(frameset_t_ns) < 2:
        raise ValueError(f"{segment_id}: {len(frameset_t_ns)} framesets is not a segment")
    fps: int = max(1, round((len(frameset_t_ns) - 1) * 1e9 / float(frameset_t_ns[-1] - frameset_t_ns[0])))
    return _VideoIndex(
        t_ns=frameset_t_ns,
        frame_index=frame_index,
        fps=fps,
    )


def _nearest_pose(trajectory: Trajectory, t_ns: int, tolerance_ns: int = ASSOCIATION_TOLERANCE_NS) -> Float64[ndarray, " 7"] | None:
    """The pose closest in time to ``t_ns`` as ``[tx, ty, tz, qw, qx, qy, qz]``, or None if none is close enough.

    The tolerance is the gate's own association tolerance. Without it a frameset
    outside the ground truth's span would silently receive a stale pose: on the
    Index smoke segment the ground truth starts 17.5 ms after ``video_time`` zero,
    so the very first frameset has no truth and must say so rather than borrow one.
    """
    if len(trajectory) == 0:
        return None
    nearest: int = int(np.abs(trajectory.t_ns - t_ns).argmin())
    if abs(int(trajectory.t_ns[nearest]) - t_ns) > tolerance_ns:
        return None
    return np.concatenate([trajectory.position_m[nearest], trajectory.quaternion_wxyz[nearest]])


def _read_imu(dataset: DatasetEntry, segment_id: str, imu_entity: str, first_ns: int, last_ns: int) -> ImuStream:
    """Gyroscope and accelerometer over one window on the catalog's ``video_time`` clock, paired by ``_core``'s rule."""
    reader: DataFrame = dataset.filter_segments([segment_id]).filter_contents([f"{imu_entity}/gyro", f"{imu_entity}/accel"]).reader(index=TIMELINE)
    table: pa.Table = reader.filter(time_window(TIMELINE, reader.schema().field(TIMELINE).type, first_ns, last_ns)).to_arrow_table()
    row_t_ns: Int64[ndarray, " n_rows"] = np.asarray(table[TIMELINE].combine_chunks().cast(pa.int64()))
    order: Int64[ndarray, " n_rows"] = np.argsort(row_t_ns, kind="stable")
    row_t_ns = row_t_ns[order]
    streams: dict[str, tuple[Int64[ndarray, " n_samples"], Float64[ndarray, "n_samples 3"]]] = {}
    for sensor in ("gyro", "accel"):
        column: pa.Array = table[f"{imu_entity}/{sensor}:Scalars:scalars"].combine_chunks().take(pa.array(order))
        valid: Bool[ndarray, " n_rows"] = column.is_valid().to_numpy(zero_copy_only=False)
        values: Float64[ndarray, "n_samples 3"] = _flat_float(column).reshape(-1, 3)
        streams[sensor] = (row_t_ns[valid], values)
    gyro_t_ns: Int64[ndarray, " n_samples"] = streams["gyro"][0]
    accel_t_ns: Int64[ndarray, " n_samples"] = streams["accel"][0]
    try:
        return _core.catalog_pair_imu(gyro_t_ns, streams["gyro"][1], accel_t_ns, streams["accel"][1])
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error


def _read_ground_truth(dataset: DatasetEntry, segment_id: str, first_ns: int, last_ns: int) -> Trajectory:
    """Ground-truth rig poses over one window on ``video_time``, converted from Rerun's XYZW to w-first.

    Empty when the layer carries no rig transform at all and when this window
    holds no pose: the two are the same answer to "what is the truth here", and
    the layer's own absence is :attr:`SegmentFeed.has_ground_truth`.
    """
    reader: DataFrame = dataset.filter_segments([segment_id]).filter_contents([RIG_ENTITY]).reader(index=TIMELINE)
    table: pa.Table = reader.filter(time_window(TIMELINE, reader.schema().field(TIMELINE).type, first_ns, last_ns)).to_arrow_table()
    return _rig_trajectory(table, segment_id)


def _rig_trajectory(table: pa.Table, segment_id: str) -> Trajectory:
    """One window of the ``gt`` layer's rig transforms as a trajectory, Rerun's XYZW converted to w-first.

    Empty when the layer carries neither component and when the window holds no
    pose at all.

    Args:
        table: The window's rows, one Rerun ``Transform3D`` per row.
        segment_id: Which segment the rows came from, for the refusal below.

    Returns:
        The poses the window carries, on ``video_time``.

    Raises:
        ValueError: If the two components are not valid on the same rows. A pose
            is one row's translation and that same row's rotation, and the two
            components are read by dropping each column's own nulls — so two
            masks with equal counts on different rows flatten to equal lengths
            and every pose silently takes another row's rotation. Rerun stores
            components independently and lets either one be logged or cleared
            alone, so the layout is one a valid recording can hold; a refusal
            naming the row is the only reading of it that cannot be wrong
            (S25 review).
    """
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
        disagreeing: Int64[ndarray, " n_disagreeing"] = np.flatnonzero(valid != quaternion_valid)
        raise ValueError(
            f"{segment_id}: {disagreeing.size} of {row_t_ns.size} rig rows carry a translation without a quaternion or "
            f"a quaternion without a translation, the first at {int(row_t_ns[disagreeing[0]])} ns; a pose needs both, "
            f"and reading each component off its own rows would give it another row's rotation"
        )
    # One mask for the timestamps and both components: each column's own null
    # removal drops exactly `valid`'s false rows, because the two masks are
    # equal by here.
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
    """Feed positions of the wanted cameras by their ``name`` static or ``cam_NN`` id (``_core``'s rule).

    Args:
        statics: Single-row table holding every camera node's statics.
        cameras: Camera entity paths of the rig, in rig order.
        camera_names: Names to feed in order, or None for every camera in rig order.

    Returns:
        One index into ``cameras`` per fed camera.
    """
    names: list[str | None] = [
        _static_string(statics, column) if (column := f"{camera}:name") in statics.column_names else None for camera in cameras
    ]
    return tuple(_core.catalog_select_cameras(list(cameras), names, list(camera_names) if camera_names is not None else None))


def imu_t_rig(rig_statics: pa.Table, rig: str, imu: str) -> list[float]:
    """The IMU node's ``imu_T_rig`` (row-major), so cameras posed in the rig are posed in the IMU frame the VIO runs in.

    An IMU node without a ``Transform3D`` must be the rig's ``reference``: it then is the rig frame.

    Raises:
        ValueError: If the IMU has no transform and is not the rig's reference, or the transform is malformed.
    """
    def field(name: str) -> list[float] | None:
        column: str = f"{imu}:Transform3D:{name}"
        return _static_values(rig_statics, column).tolist() if column in rig_statics.column_names else None

    mat3x3, quaternion, translation = field("mat3x3"), field("quaternion"), field("translation")
    if mat3x3 is None and quaternion is None and translation is None:
        reference: str | None = _static_string(rig_statics, f"{rig}:reference") if f"{rig}:reference" in rig_statics.column_names else None
        if reference != imu.rsplit("/", 1)[-1]:
            raise ValueError(f"{imu} has no Transform3D and the rig's reference is {reference!r}, so the IMU cannot be placed")
        mat3x3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    relation: list[float] | None = field("relation")
    if mat3x3 is None and quaternion is None:
        mat3x3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return _core.catalog_imu_t_rig(translation or [0.0, 0.0, 0.0], mat3x3, quaternion, int(relation[0]) if relation else None)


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
    """Read calibration, IMU, ground truth, frameset timing and, with ``mask_entity``, the masks' stamps for one segment."""
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be at least 1; got {frame_stride}")
    one = sensor_dataset.filter_segments([segment_id])
    columns: list[tuple[str, str]] = [(str(c.entity_path), str(c.component)) for c in one.schema().component_columns()]
    try:
        rig_entity, rig_entities, imu_entity = _core.catalog_rig_layout(columns, options.rig, options.imu)
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    rig_statics: pa.Table = one.filter_contents([WORLD_ENTITY, rig_entity, imu_entity]).reader(index=None).to_arrow_table()
    try:
        imu_T_rig: list[float] = imu_t_rig(rig_statics, rig_entity, imu_entity)
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    # Validate calibration before fetching or decoding the large camera payloads.
    try:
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
        sensor_dataset.filter_segments([segment_id])
        .filter_contents(rig_entities + [f"{entity}/pinhole" for entity in rig_entities])
        .reader(index=None)
        .to_arrow_table()
    )
    camera_positions: tuple[int, ...] = select_cameras(camera_statics, rig_entities, options.camera_names)
    streams: tuple[StreamIndex, ...] = read_video_index(
        sensor_dataset, segment_id, [f"{rig_entities[position]}/pinhole/video" for position in camera_positions], TIMELINE
    )
    try:
        tolerance_ns: int = _core.catalog_frameset_tolerance([stream.t_ns for stream in streams])
    except ValueError as error:
        raise ValueError(f"{segment_id}: {error}") from error
    index: _VideoIndex = _read_video_index(streams, segment_id, camera_positions, tolerance_ns)
    pinholes: list[str] = [f"{rig_entities[position]}/pinhole" for position in camera_positions]
    per_frame: pa.Table | None = None
    if any(f"{pinhole}:{component}" not in camera_statics.column_names for pinhole in pinholes for component in PER_FRAME_INTRINSICS):
        reader: DataFrame = one.filter_contents(pinholes).reader(index=TIMELINE)
        per_frame = reader.filter(
            time_window(TIMELINE, reader.schema().field(TIMELINE).type, int(index.t_ns[0]), int(index.t_ns[-1]))
        ).to_arrow_table()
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
    properties: pa.Table = (
        sensor_dataset.filter_segments([segment_id]).filter_contents(["/__properties", "/__properties/**"]).reader(index=None).to_arrow_table()
    )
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
    """Open one segment for reading, from local ``.rrd`` files or from a catalog server.

    A local source is served by an in-process ``rr.server.Server`` on an ephemeral
    port that shuts down when the context exits, so no catalog server is needed.
    The base and ground-truth layers become two datasets there, because one
    in-process dataset takes a single layer per segment.

    Args:
        source: Where the segment lives.
        options: The caller's choices (cameras, downscale, decode threads); the default feeds every camera as stored.
        frame_stride: Yield every n-th frameset; every frame is still decoded.
        window_s: Longest time window of IMU and ground truth fetched in one round trip.
        decode_device: CPU PyAV or CUDA TorchCodec; CUDA requires the slam-rs-cuda environment.
        include_ground_truth: Read isolated GT for scoring; False reads only the estimator's inputs.
        mask_entity: Name of each fed camera's mask entity under its ``pinhole`` (e.g. ``people_mask``), read from the
            local source's ``mask_rrd`` (else its base layer) or from the catalog segment; None feeds no masks.

    Yields:
        The open feed.

    Raises:
        ValueError: If a local base ``.rrd`` does not hold exactly one segment.
    """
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
