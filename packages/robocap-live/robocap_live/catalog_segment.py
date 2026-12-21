"""One robocap catalog segment as the hands core's input: the rig, the six cameras' framesets of raw luma, and the SLAM poses.

Everything comes from the Rerun catalog and nothing is written to disk on the way: the six encoded camera streams are
fetched a chunk of whole GOPs at a time (simplecv's ``CatalogVideoReader``, compressed, a few MB per second of video), decoded
on the CPU in lockstep and handed to ``robocap_live._core`` one frameset at a time.

Decisions that change the numbers. They are the ones a ``robocap-live-dump/1`` dump of the segment carries (``frame.rs``), so the
layer equals a ``robocap-live --source replay <dump> --slam reference`` run on such a dump:

- **Luma is the decoder's raw Y plane** (libavcodec, no range or colour conversion). On the cap the hand pipeline reads the
  NV12 Y plane the recorder then encodes, so the raw decoded Y is that signal, up to the H.264 loss. The RoboCap streams carry
  full-range luma with the range left unspecified (s10 cam_00: Y 44..255, p99 = 255), so a ``gray8`` reformat would treat it
  as limited range: a 255/219 stretch that moves values by up to 20 LSB and clips everything above 235. (slam_rs's catalog
  feed does the ``gray8`` reformat.)
- **A frameset is what the live adapter groups**: it opens at the earliest frame not yet taken and holds, per camera, that
  camera's next frame if it lies within ``group_tolerance_ns`` (3 ms live) of the opening frame; its time is the opening
  frame's. A camera without a frame there is absent from the frameset.
- **Poses** are the segment's ``/world/rig_00`` transforms on ``video_time`` (the ``slam_rs`` layer): each frameset takes the
  nearest within ``pose_tolerance_ns`` (omitted otherwise), the dump's reference-pose table. The core's pipeline looks each
  frameset's pose up there and tracks a frameset without one on the newest earlier pose, as the runtime's ``--slam reference``
  replay does.
- **Times** stay on the catalog's ``video_time``, so the layer lines up with the ``base`` and ``slam_rs`` layers.
"""

import queue
import threading
import time
from collections.abc import Generator, Iterator
from dataclasses import dataclass, field

import av
import numpy as np
from jaxtyping import Bool, Float64, Int64, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry
from simplecv.catalog_calibration import CatalogCameraCalibration, RigPoses, read_camera_models, read_rig_poses
from simplecv.catalog_video_codec import CatalogCodecName, decode_on_cpu
from simplecv.catalog_video_reader import CatalogVideoReader, StreamIndex, StreamPackets, iter_chunks, read_video_index

from robocap_live import _core

CAMERA_NAMES: tuple[str, ...] = tuple(_core.CAMERA_NAMES)
"""Camera names in index order (``frame.rs::CAMERA_NAMES``; catalog ``/world/rig_00/cam_00..cam_05``)."""
RIG_ENTITY: str = "/world/rig_00"
CAMERA_ENTITIES: tuple[str, ...] = tuple(f"{RIG_ENTITY}/cam_{camera:02d}" for camera in range(len(CAMERA_NAMES)))
TIMELINE: str = "video_time"


# --- framesets and poses -----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FramesetIndex:
    """Which frame of each camera belongs to which frameset."""

    t_ns: Int64[ndarray, " f"]
    """The opening (earliest) frame's ``video_time``."""
    frame: Int64[ndarray, "f c"]
    """Frame number within its camera, -1 where the camera has no frame in the frameset."""
    cam_t_ns: Int64[ndarray, "f c"]
    """Each camera's frame time, 0 where absent."""

    def head(self, count: int) -> "FramesetIndex":
        """The first ``count`` framesets."""
        return FramesetIndex(self.t_ns[:count], self.frame[:count], self.cam_t_ns[:count])


def group_framesets(camera_t_ns: list[Int64[ndarray, " n"]], tolerance_ns: int) -> FramesetIndex:
    """Group the cameras' frames as the live adapter does (see the module docstring).

    Raises:
        ValueError: If the tolerance is negative or a camera's frame times are not strictly increasing.
    """
    if tolerance_ns < 0:
        raise ValueError(f"group tolerance {tolerance_ns} ns is negative")
    for camera, times in enumerate(camera_t_ns):
        if times.size and not bool(np.all(np.diff(times) > 0)):
            raise ValueError(f"camera {camera}: frame times are not strictly increasing")
    cameras: int = len(camera_t_ns)
    cursor: list[int] = [0] * cameras
    t_rows: list[int] = []
    frame_rows: list[list[int]] = []
    time_rows: list[list[int]] = []
    while True:
        heads: list[int] = [int(times[cursor[c]]) for c, times in enumerate(camera_t_ns) if cursor[c] < len(times)]
        if not heads:
            break
        opening: int = min(heads)
        frames: list[int] = [-1] * cameras
        stamps: list[int] = [0] * cameras
        for c, times in enumerate(camera_t_ns):
            if cursor[c] < len(times) and int(times[cursor[c]]) - opening <= tolerance_ns:
                frames[c] = cursor[c]
                stamps[c] = int(times[cursor[c]])
                cursor[c] += 1
        t_rows.append(opening)
        frame_rows.append(frames)
        time_rows.append(stamps)
    return FramesetIndex(
        t_ns=np.asarray(t_rows, dtype=np.int64),
        frame=np.asarray(frame_rows, dtype=np.int64).reshape(-1, cameras),
        cam_t_ns=np.asarray(time_rows, dtype=np.int64).reshape(-1, cameras),
    )


@dataclass(frozen=True, slots=True)
class CatalogPoses:
    """The rig's SLAM poses, time-sorted, finite rows only."""

    t_ns: Int64[ndarray, " p"]
    world_from_rig: Float64[ndarray, "p 4 4"]


def nearest_poses(frame_t_ns: Int64[ndarray, " f"], poses: CatalogPoses, tolerance_ns: int) -> CatalogPoses:
    """Matched poses within ``tolerance_ns``, keyed by the matched frameset times."""
    if not len(poses.t_ns):
        return CatalogPoses(np.empty(0, dtype=np.int64), np.empty((0, 4, 4), dtype=np.float64))
    right: Int64[ndarray, " f"] = np.clip(np.searchsorted(poses.t_ns, frame_t_ns), 0, len(poses.t_ns) - 1)
    left: Int64[ndarray, " f"] = np.clip(right - 1, 0, len(poses.t_ns) - 1)
    nearest: Int64[ndarray, " f"] = np.where(np.abs(poses.t_ns[left] - frame_t_ns) <= np.abs(poses.t_ns[right] - frame_t_ns), left, right)
    close: Bool[ndarray, " f"] = np.abs(poses.t_ns[nearest] - frame_t_ns) <= tolerance_ns
    return CatalogPoses(frame_t_ns[close], poses.world_from_rig[nearest[close]])


# --- the catalog -------------------------------------------------------------------------------------------------------


def read_rig(dataset: DatasetEntry, segment_id: str, source: str) -> _core.Rig:
    """The six cameras' extrinsics, intrinsics and Fisheye62 coefficients from the segment's statics (the ``base`` layer)."""
    where: str = f"{source} {segment_id}"
    try:
        models: dict[str, CatalogCameraCalibration] = read_camera_models(dataset, segment_id, CAMERA_ENTITIES)
        n: int = len(CAMERA_NAMES)
        cam_from_rig: Float64[ndarray, "c 4 4"] = np.empty((n, 4, 4), dtype=np.float64)
        resolution: Float64[ndarray, "c 2"] = np.empty((n, 2), dtype=np.float64)
        focal: Float64[ndarray, "c 2"] = np.empty((n, 2), dtype=np.float64)
        principal: Float64[ndarray, "c 2"] = np.empty((n, 2), dtype=np.float64)
        fisheye62: Float64[ndarray, "c 8"] = np.empty((n, 8), dtype=np.float64)
        names: list[str] = []
        for camera, entity in enumerate(CAMERA_ENTITIES):
            entry: CatalogCameraCalibration = models[entity]
            if entry.node_name is None:
                raise ValueError(f"{entity}:name is missing")
            if entry.distortion is None or entry.distortion.model != "kannala_brandt" or len(entry.distortion.coefficients) != 8:
                got: str = "none" if entry.distortion is None else f"{entry.distortion.model} ({len(entry.distortion.coefficients)})"
                raise ValueError(f"{entity} has {got}; expected kannala_brandt Fisheye62 [k1..k6, p1, p2]")
            names.append(entry.node_name)
            cam_from_rig[camera] = entry.pinhole.extrinsics.cam_T_world
            intr = entry.pinhole.intrinsics
            assert intr.k_matrix is not None
            focal[camera] = (intr.k_matrix[0, 0], intr.k_matrix[1, 1])
            principal[camera] = (intr.k_matrix[0, 2], intr.k_matrix[1, 2])
            resolution[camera] = (float(intr.width), float(intr.height))
            fisheye62[camera] = entry.distortion.coefficients
        parts: list[str] = segment_id.split("__")
        device: str = parts[1] if len(parts) > 2 else segment_id
        return _core.Rig(names=names, resolution_wh=resolution, cam_from_rig=cam_from_rig, focal=focal, principal=principal,
                         fisheye62=fisheye62, source=where, device=device)
    except (KeyError, ValueError) as error:
        raise ValueError(f"{where}: {error}") from error


def read_poses(dataset: DatasetEntry, segment_id: str) -> CatalogPoses:
    """``/world/rig_00``'s temporal Transform3D on ``video_time`` (the ``slam_rs`` layer), sorted, finite rows only."""
    poses: RigPoses = read_rig_poses(dataset.filter_segments(segment_id), RIG_ENTITY, TIMELINE)
    return CatalogPoses(poses.t_ns, poses.world_from_rig())


# --- decoding ----------------------------------------------------------------------------------------------------------


def y_planes(chunks: Iterator[StreamPackets], codec: CatalogCodecName, threads: int) -> Iterator[UInt8[ndarray, "h w"]]:
    """The camera's frames in order, a chunk of whole GOPs at a time, as the decoder's Y plane (libavcodec on the CPU through
    ``decode_on_cpu``, no container, no range conversion).

    The CPU on purpose: NVDEC (torchcodec) hands out RGB only, so its luma would be a colour conversion of the raw Y plane
    this layer must equal (see the module docstring).

    Each plane is a view of the decoded frame's memory, which the view keeps alive: no copy here and, for a plane without
    row padding (RoboCap's 1920-wide H.264 has none), none in the core either.

    Raises:
        ValueError: If a frame decodes to a pixel format without a plain luma plane.
    """
    for packets in chunks:
        if not packets.samples:
            continue
        if packets.lead:
            # Frames are consumed by position: a frame before the first keyframe, which cannot decode, would shift them all.
            raise ValueError(f"the stream starts mid-GOP: its first {packets.lead} samples precede its first keyframe")
        for frame in decode_on_cpu(packets.samples, codec, threads):
            if frame.format.name not in ("yuv420p", "yuvj420p", "nv12", "gray"):
                raise ValueError(f"decoded pixel format {frame.format.name}: no plain Y plane")
            plane: av.video.plane.VideoPlane = frame.planes[0]
            padded: UInt8[ndarray, "h stride"] = np.frombuffer(plane, dtype=np.uint8).reshape(frame.height, plane.line_size)
            yield padded[:, : frame.width]


@dataclass(frozen=True, slots=True)
class Frameset:
    """One frameset as the core takes it."""

    index: int
    t_ns: int
    """The catalog ``video_time`` of its earliest frame."""
    cam_t_ns: list[int]
    """Each camera's frame time (the frameset's time where the camera is absent)."""
    luma: list[UInt8[ndarray, "h w"] | None]
    """Per camera, the 1920x1080 raw Y plane; None where absent."""


@dataclass(slots=True)
class DecodeStats:
    """What the decode thread spent, filled in while it runs."""

    framesets: int = 0
    busy_s: float = 0.0
    """Time spent decoding (and waiting on the decoders), excluding time blocked on a full queue."""
    blocked_s: float = 0.0
    """Time the decode thread waited for the consumer."""


@dataclass(slots=True)
class CatalogSegment:
    """One segment read from the catalog, ready to decode: the rig, the video readers, the frameset index and the poses."""

    segment_id: str
    rig: _core.Rig
    readers: tuple[CatalogVideoReader, ...]
    """One per camera: a camera without frames for a while does not hold the others' chunks."""
    index: FramesetIndex
    poses: CatalogPoses
    """Nearest SLAM poses within the tolerance, keyed by matched frameset time."""
    read_s: float
    """Wall time of the catalog queries."""
    decode: DecodeStats = field(default_factory=DecodeStats)

    def framesets(self, decode_threads: int = 2, prefetch: int = 4) -> Generator[Frameset, None, None]:
        """Decode every camera in lockstep on a background thread and yield the framesets in order.

        The thread runs ``prefetch`` framesets ahead, so decoding overlaps the core's pipeline (a push releases the GIL).

        Raises:
            ValueError: If a camera decodes fewer or more frames than it has packets.
        """
        frames: queue.Queue[Frameset | BaseException | None] = queue.Queue(maxsize=max(1, prefetch))
        stop: threading.Event = threading.Event()

        def offer(item: Frameset | BaseException | None) -> bool:
            """Queue ``item`` unless the consumer has stopped; False once it has."""
            while not stop.is_set():
                try:
                    frames.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def produce() -> None:
            try:
                started: float = time.perf_counter()
                for frameset in self._decode(decode_threads):
                    ready: float = time.perf_counter()
                    self.decode.busy_s += ready - started
                    if not offer(frameset):
                        return
                    started = time.perf_counter()
                    self.decode.blocked_s += started - ready
                    self.decode.framesets += 1
                offer(None)
            except BaseException as error:  # handed to the consumer, which re-raises it
                offer(error)

        thread: threading.Thread = threading.Thread(target=produce, name="robocap-decode", daemon=True)
        thread.start()
        try:
            while True:
                item: Frameset | BaseException | None = frames.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join()

    def _decode(self, threads: int) -> Iterator[Frameset]:
        lengths: list[int] = [len(reader.streams[0].times) for reader in self.readers]
        decoders: list[Iterator[UInt8[ndarray, "h w"]]] = []
        for camera, reader in enumerate(self.readers):
            last: int = int(self.index.frame[:, camera].max())
            chunks: range = range(reader.chunk_of(0, last) + 1 if last >= 0 else 0)
            decoders.append(y_planes((chunk.streams[0] for chunk in iter_chunks(reader, chunks)), reader.streams[0].codec, threads))
        decoded: list[int] = [0] * len(self.readers)
        for row in range(len(self.index.t_ns)):
            luma: list[UInt8[ndarray, "h w"] | None] = []
            for camera, decoder in enumerate(decoders):
                wanted: int = int(self.index.frame[row, camera])
                if wanted < 0:
                    luma.append(None)
                    continue
                if wanted != decoded[camera]:
                    raise ValueError(f"camera {camera}: frameset {row} wants frame {wanted}, the decoder is at {decoded[camera]}")
                image: UInt8[ndarray, "h w"] | None = next(decoder, None)
                if image is None:
                    raise ValueError(f"camera {camera}: the decoder ended after {decoded[camera]} of {lengths[camera]} frames")
                decoded[camera] += 1
                luma.append(image)
            t_ns: int = int(self.index.t_ns[row])
            yield Frameset(
                index=row,
                t_ns=t_ns,
                cam_t_ns=[int(t) if frame >= 0 else t_ns for t, frame in zip(self.index.cam_t_ns[row], self.index.frame[row], strict=True)],
                luma=luma,
            )
        for camera, decoder in enumerate(decoders):
            if decoded[camera] == lengths[camera] and next(decoder, None) is not None:
                raise ValueError(f"camera {camera}: more frames decoded than its {lengths[camera]} packets")


def open_segment(dataset: DatasetEntry, segment_id: str, *, source: str, group_tolerance_ns: int = 3_000_000,
                 pose_tolerance_ns: int = 5_000_000, max_framesets: int | None = None) -> CatalogSegment:
    """Read one segment's rig, video index and poses from the catalog and group its framesets.

    Raises:
        ValueError: If a camera stream is missing or out of order, or the segment has fewer than two framesets.
    """
    started: float = time.perf_counter()
    rig: _core.Rig = read_rig(dataset, segment_id, source)
    streams: tuple[StreamIndex, ...] = read_video_index(dataset, segment_id, [f"{camera}/pinhole/video" for camera in CAMERA_ENTITIES], TIMELINE)
    poses: CatalogPoses = read_poses(dataset, segment_id)
    read_s: float = time.perf_counter() - started
    index: FramesetIndex = group_framesets([stream.t_ns for stream in streams], group_tolerance_ns)
    if max_framesets is not None:
        index = index.head(max_framesets)
    if len(index.t_ns) < 2:
        raise ValueError(f"{segment_id}: {len(index.t_ns)} framesets is not a segment")
    readers: tuple[CatalogVideoReader, ...] = tuple(CatalogVideoReader(dataset, segment_id, [stream], TIMELINE) for stream in streams)
    return CatalogSegment(segment_id=segment_id, rig=rig, readers=readers, index=index,
                          poses=nearest_poses(index.t_ns, poses, pose_tolerance_ns), read_s=read_s)
