"""Run Prompt Depth Anything over raw ARKitScenes files.

This sibling of the catalog-dataloader pipeline decodes the original wide MOV
with torchcodec, pairs raw low-resolution depth and confidence images, fuses
depth in the original landscape camera frame, and writes a ``promptda_raw``
layer back to the ARKitScenes catalog.
"""

import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias

import cv2
import depth_png
import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from arkitscenes_download.paths import APPLICATION_ID, DATASET, DEFAULT_CATALOG_URL, DEPTH_RANGE_MM, PINHOLE_WIDE
from dataforge.datasets.arkitscenes_clock import clamped_to_epoch, nearest_index, path_timestamps, recover_clock_from_packets, shared_epoch
from dataforge.datasets.arkitscenes_metadata import PoseSelection, select_pose_source
from dataforge.datasets.arkitscenes_mov import MetadataPacket, demux_metadata_streams, track_packet_times
from dataforge.datasets.arkitscenes_rig import (
    Intrinsics as TimedIntrinsics,
)
from dataforge.datasets.arkitscenes_rig import (
    Trajectory,
    load_intrinsics,
    load_trajectory,
    measured_orientation_quarter_turns,
    resample_trajectory,
    scale_intrinsics,
    sky_angles,
)
from dataforge.datasets.arkitscenes_source import sorted_timestamped_paths
from jaxtyping import Float, Float32, Float64, UInt8, UInt16
from monopriors.models.depth_completion.prompt_da import PromptDAPredictor
from numpy import ndarray
from rerun.catalog import CatalogClient, DatasetEntry, OnDuplicateSegmentLayer, RegistrationOperation
from simplecv.camera_parameters import Intrinsics, rescale_intri
from simplecv.rerun_live_mesh import MeshArrays, front_faced_mesh
from torch import Tensor
from torchcodec.decoders import VideoDecoder
from tqdm import tqdm

from rerun_prompt_da.apis.arkitscenes_shared import (
    ARKITSCENES_DATASET,
    NATIVE_FPS,
    connect_catalog,
    filter_depth_for_fusion,
    run_promptda_batch,
    segments_to_process,
    stride_for,
    world_t_cam_from_pose,
)
from rerun_prompt_da.apis.prompt_da_trt_polycam import network_image_hw
from rerun_prompt_da.trt_predictor import PromptDATrtPredictor
from rerun_prompt_da.tsdf_fusion import TsdfRsFuser

PROMPTDA_RAW_LAYER = "promptda_raw"
PAIRING_TOLERANCE_S = 0.002
WIDE_HEIGHT = 1440
WIDE_WIDTH = 1920
DEPTH_PROMPTDA_RAW = f"{PINHOLE_WIDE}/pred/promptda_raw/depth"
PROMPTDA_RAW_MESH = "world/pred/promptda_raw/mesh"


@dataclass
class PDAArkitScenesRawConfig:
    """Runtime configuration for raw ARKitScenes PromptDA inference."""

    video_id: str | None = None
    """One catalog segment to process and replace, when present."""
    process_all: bool = False
    """Process every unfinished segment for which raw data exists locally."""
    raw_dir: Path = Path("../arkitscenes-download/data/raw")
    """Root containing the Training and Validation raw sequence directories."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """URL of the local Rerun catalog server."""
    output_dir: Path = Path("data/promptda_raw")
    """Root for generated per-segment raw PromptDA RRD files."""
    target_fps: float = 10.0
    """Inference rate selected by stride over the native 60 Hz stream."""
    max_image_size: int = 1008
    """Largest image dimension accepted by the PromptDA predictor."""
    batch_size: int = 8
    """Frames per torchcodec fetch and TensorRT inference batch."""
    decode_device: str = "cuda"
    """Device on which torchcodec returns decoded video frames."""
    max_depth_range_meter: float = 4.0
    """Maximum predicted depth retained for TSDF fusion, in metres."""
    depth_fusion_resolution: float = 0.015
    """TSDF voxel resolution in metres."""
    register: bool = True
    """Register each completed RRD as a replacement raw PromptDA layer."""
    pipelined: bool = False
    """Overlap the stages: decode and prompt reads in a prefetch thread, TSDF fusion in one ordered worker, depth PNG
    encoding in a thread pool with frame-ordered logging, the catalog rotation on the GPU and one RGB copy per batch.
    The logged depth and the fusion inputs are identical to the serial default."""
    prefetch_batches: int = 2
    """Decoded batches the prefetch thread may hold ahead of inference (``pipelined`` only)."""
    encode_workers: int = 4
    """Depth PNG encoding threads (``pipelined`` only)."""


@dataclass(slots=True)
class RawSegmentResult:
    """Output and wall-time breakdown for one raw segment."""

    rrd_path: Path
    """Written raw PromptDA layer RRD."""
    inferred_frames: int
    """Number of frames sent through PromptDA and fused."""
    skipped_frames: int
    """Selected frames skipped because depth or confidence did not pair."""
    pose_source: str
    """Stable label for the selected stream-4 or trajectory pose source."""
    prepare_s: float = 0.0
    """Clock, calibration, orientation, and pose preparation wall time."""
    decode_s: float = 0.0
    """Accumulated torchcodec indexed-decode wall time."""
    inference_s: float = 0.0
    """Accumulated PromptDA preprocess, runtime, and postprocess wall time."""
    fusion_s: float = 0.0
    """Accumulated depth filtering and TSDF fusion wall time."""
    log_s: float = 0.0
    """Accumulated Rerun depth and mesh logging wall time."""
    register_s: float = 0.0
    """Catalog registration and completion wait wall time."""
    wall_s: float = 0.0
    """Total segment wall time."""


def nearest_timestamped_path(
    paths: list[Path], timestamp: float, tolerance_s: float | None, timestamps: Float64[ndarray, "n"] | None = None
) -> Path | None:
    """Find the path nearest an uptime timestamp.

    Args:
        paths: Timestamp-sorted paths whose final stem component is seconds.
        timestamp: Query ARKit uptime in seconds.
        tolerance_s: Maximum accepted absolute difference, or None for no gate.
        timestamps: Precomputed ``path_timestamps(paths)``; parsing thousands of
            filename stems per query costs ~14% of segment wall time otherwise.

    Returns:
        Closest path, or None when there are no paths or the tolerance fails.
    """
    if not paths:
        return None
    if timestamps is None:
        timestamps = path_timestamps(paths)
    nearest: int = nearest_index(timestamps, timestamp)
    if tolerance_s is not None and abs(float(timestamps[nearest]) - timestamp) > tolerance_s:
        return None
    return paths[nearest]


def rotate_depth_for_catalog(depth_hw: UInt16[ndarray, "h w"], quarter_turns: int) -> UInt16[ndarray, "h2 w2"]:
    """Rotate an unbaked landscape depth image into catalog orientation.

    Args:
        depth_hw: Raw-orientation uint16 depth with shape ``(H, W)``.
        quarter_turns: Counter-clockwise quarter turns used by ingest.

    Returns:
        Contiguous baked-orientation uint16 depth with shape ``(H2, W2)``.
    """
    return np.ascontiguousarray(np.rot90(depth_hw, quarter_turns))


def raw_sequence_dir(raw_dir: Path, video_id: str) -> Path | None:
    """Locate a raw sequence by scanning both dataset folds; ``video_id`` may be the segment id ``arkitscenes__<video_id>``."""
    folder: str = video_id.removeprefix(f"{DATASET}__")
    return next((candidate for fold in ("Training", "Validation") if (candidate := raw_dir / fold / folder).is_dir()), None)


def raw_mov_path(sequence_dir: Path) -> Path:
    """Apple's MOV of a raw capture, ``<video_id>.mov``: named after the folder, never after the catalog segment id."""
    return sequence_dir / f"{sequence_dir.name}.mov"


def _read_raw_png(path: Path, dtype: type[np.uint8] | type[np.uint16]) -> ndarray:
    """Read one raw PNG without changing its stored dtype or dimensions."""
    image_hw: ndarray | None = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image_hw is None:
        raise ValueError(f"failed to decode {path}")
    if image_hw.dtype != dtype:
        raise ValueError(f"expected {dtype.__name__} PNG at {path}, got {image_hw.dtype}")
    return image_hw


def _print_timing(result: RawSegmentResult) -> None:
    """Print a readable stage-time report for one completed segment."""
    print(f"raw PromptDA timing for {result.rrd_path.parent.name} (pose={result.pose_source}):")
    for name, seconds in (
        ("prepare", result.prepare_s),
        ("decode", result.decode_s),
        ("inference", result.inference_s),
        ("fusion", result.fusion_s),
        ("log", result.log_s),
        ("register", result.register_s),
    ):
        percentage: float = 100.0 * seconds / result.wall_s if result.wall_s > 0.0 else 0.0
        print(f"  {name:10s} {seconds:9.3f}s  {percentage:6.2f}%")
    effective_fps: float = result.inferred_frames / result.wall_s if result.wall_s > 0.0 else 0.0
    print(
        f"  wall       {result.wall_s:9.3f}s  100.00% | inferred={result.inferred_frames} "
        f"skipped={result.skipped_frames} effective_fps={effective_fps:.3f}"
    )


@dataclass(slots=True)
class PairedBatch:
    """One decoded chunk, reduced to the frames whose prompt depth and confidence paired."""

    frame_indices: list[int]
    """Native frame indices that paired, in chunk order."""
    rgb_bhw3: UInt8[Tensor, "b 1440 1920 3"] | None
    """Landscape RGB of the paired frames (``None`` when none paired)."""
    prompt_depths_mm: list[UInt16[ndarray, "192 256"]]
    """ARKit prompt depth per paired frame, in millimetres."""
    confidences: list[UInt8[ndarray, "192 256"]]
    """ARKit confidence per paired frame."""
    skipped: int
    """Frames of the chunk dropped because depth or confidence did not pair."""
    decode_s: float
    """Wall time of the indexed decode."""


BatchLoader: TypeAlias = Callable[[list[int]], PairedBatch]
"""Decodes and pairs one chunk of native frame indices."""


@dataclass(frozen=True, slots=True)
class SegmentGeometry:
    """Per-segment clock, pose, and calibration tables the per-frame work reads."""

    wide_source_times: Float64[ndarray, "n"]
    """ARKit uptime of every native wide frame."""
    wide_drop: int
    """Native frames before the shared epoch; pose and video-time rows start after them."""
    video_times: Float64[ndarray, "r"]
    """Seconds since the shared epoch per retained frame."""
    poses: Trajectory
    """World-from-camera poses resampled at the retained frames."""
    wide_intrinsics: TimedIntrinsics
    """Timestamped full-resolution wide intrinsics."""
    quarter_turns: int
    """Counter-clockwise quarter turns from raw landscape to catalog orientation."""


@dataclass(slots=True)
class FrameStats:
    """Counts and stage times of the per-frame loop; in pipelined mode stage times are busy times that overlap."""

    inferred_frames: int = 0
    """Frames sent through PromptDA, fused, and logged."""
    skipped_frames: int = 0
    """Selected frames skipped because depth or confidence did not pair."""
    decode_s: float = 0.0
    """Accumulated indexed-decode wall time."""
    inference_s: float = 0.0
    """Accumulated PromptDA preprocess, runtime, and postprocess wall time."""
    fusion_s: float = 0.0
    """Accumulated depth filtering and TSDF fusion wall time."""
    log_s: float = 0.0
    """Accumulated depth PNG encoding and Rerun logging wall time."""
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    """Guards the stage times when workers add to them."""

    def add(self, stage: Literal["fusion_s", "log_s"], seconds: float) -> None:
        """Add ``seconds`` to one stage time from any thread."""
        with self.lock:
            setattr(self, stage, getattr(self, stage) + seconds)


_END_OF_BATCHES: object = object()
"""Prefetch queue sentinel after the last batch."""


def _prefetched(chunks: list[list[int]], make_loader: Callable[[], BatchLoader], depth: int) -> Iterator[PairedBatch]:
    """Yield the loaded chunks in order while a background thread loads up to ``depth`` batches ahead."""
    batches: queue.Queue[PairedBatch | BaseException | object] = queue.Queue(maxsize=depth)

    def produce() -> None:
        try:
            load: BatchLoader = make_loader()
            for chunk in chunks:
                batches.put(load(chunk))
            batches.put(_END_OF_BATCHES)
        except BaseException as error:  # noqa: BLE001 - re-raised in the consumer thread below
            batches.put(error)

    producer: threading.Thread = threading.Thread(target=produce, name="promptda-raw-prefetch", daemon=True)
    producer.start()
    while (item := batches.get()) is not _END_OF_BATCHES:
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, PairedBatch)
        yield item
    producer.join()


def _fuse_frame(
    fuser: TsdfRsFuser,
    geometry: SegmentGeometry,
    frame_index: int,
    fusion_depth_hw: UInt16[ndarray, "fh fw"],
    confidence_hw: UInt8[ndarray, "192 256"],
    rgb_hw3: UInt8[ndarray, "1440 1920 3"],
    max_depth_meter: float,
) -> float:
    """Filter one prediction, downscale its RGB to the fusion grid, integrate it, and return the wall time spent."""
    fusion_started: float = time.perf_counter()
    filtered_depth_hw: UInt16[ndarray, "fh fw"] = filter_depth_for_fusion(fusion_depth_hw, confidence_hw, max_depth_meter)
    rgb_fusion_hw3: UInt8[ndarray, "fh fw 3"] = np.asarray(
        cv2.resize(rgb_hw3, (fusion_depth_hw.shape[1], fusion_depth_hw.shape[0]), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
    uptime: float = float(geometry.wide_source_times[frame_index])
    intrinsics_index: int = nearest_index(geometry.wide_intrinsics.timestamps, uptime)
    k_33: Float64[ndarray, "3 3"] = geometry.wide_intrinsics.matrices[intrinsics_index]
    full_intrinsics: Intrinsics = Intrinsics.from_k_matrix(camera_conventions="RDF", k_matrix=k_33, height=WIDE_HEIGHT, width=WIDE_WIDTH)
    fusion_intrinsics: Intrinsics = rescale_intri(full_intrinsics, target_height=fusion_depth_hw.shape[0], target_width=fusion_depth_hw.shape[1])
    if fusion_intrinsics.k_matrix is None:
        raise RuntimeError("rescaled fusion intrinsics have no K matrix")
    pose_index: int = frame_index - geometry.wide_drop
    world_t_cam_44: Float[ndarray, "4 4"] = world_t_cam_from_pose(geometry.poses.translation[pose_index], geometry.poses.quaternion_xyzw[pose_index])
    fuser.fuse_frames(
        depth_hw=filtered_depth_hw,
        K_33=fusion_intrinsics.k_matrix,
        cam_T_world_44=np.linalg.inv(world_t_cam_44),
        rgb_hw3=rgb_fusion_hw3,
    )
    return time.perf_counter() - fusion_started


def _encode_depth(depth_baked_hw: UInt16[ndarray, "bh bw"]) -> tuple[bytes, float]:
    """PNG-encode one catalog-orientation depth image; return the blob and the encode wall time."""
    encode_started: float = time.perf_counter()
    # Level 4 in parallel bands: faster than libdeflate's level 1 was, and about 12 % smaller.
    blob: bytes = depth_png.encode(np.ascontiguousarray(depth_baked_hw))
    return blob, time.perf_counter() - encode_started


def _log_depth(recording: rr.RecordingStream, video_time_s: float, blob: bytes) -> float:
    """Log one encoded depth image at its video time; return the wall time spent."""
    log_started: float = time.perf_counter()
    rr.set_time("video_time", duration=video_time_s, recording=recording)
    rr.log(
        DEPTH_PROMPTDA_RAW,
        rr.EncodedDepthImage(
            blob=blob,
            media_type="image/png",
            meter=1000.0,
            # TODO(rerun#upstream): drop depth_range once the viewer auto-ranges encoded depth (see DEPTH_RANGE_MM in ingest/blueprint.py).
            depth_range=DEPTH_RANGE_MM,
        ),
        recording=recording,
    )
    return time.perf_counter() - log_started


def convert_frames(
    chunks: list[list[int]],
    make_loader: Callable[[], BatchLoader],
    predictor: PromptDAPredictor,
    geometry: SegmentGeometry,
    fuser: TsdfRsFuser,
    recording: rr.RecordingStream,
    config: PDAArkitScenesRawConfig,
    compute_device: str = "cuda",
    progress_label: str = "PromptDA raw",
) -> FrameStats:
    """Infer, fuse, and log every chunk, serially or (``config.pipelined``) with overlapped stages.

    Both modes log the same depth PNG bytes in the same frame order and hand the fuser the same inputs in the same
    order; the pipelined mode only moves work onto other threads and the GPU.

    Args:
        chunks: Native frame indices per inference batch.
        make_loader: Builds the chunk loader on the thread that will call it.
        predictor: PromptDA predictor (TensorRT in production).
        geometry: Per-segment clock, pose, and calibration tables.
        fuser: TSDF fuser receiving every inferred frame in order.
        recording: Recording the depth images are logged to.
        config: Conversion settings (``pipelined``, ``prefetch_batches``, ``encode_workers``, ``max_depth_range_meter``).
        compute_device: Device the predictor runs on.
        progress_label: Progress-bar description.

    Returns:
        Frame counts and accumulated stage times.
    """
    stats: FrameStats = FrameStats()
    batches: Iterator[PairedBatch]
    if config.pipelined:
        batches = _prefetched(chunks, make_loader, config.prefetch_batches)
    else:
        load: BatchLoader = make_loader()
        batches = (load(chunk) for chunk in chunks)
    fusion_pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1, thread_name_prefix="promptda-fuse") if config.pipelined else None
    encode_pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=config.encode_workers, thread_name_prefix="promptda-encode") if config.pipelined else None
    )
    log_pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1, thread_name_prefix="promptda-log") if config.pipelined else None
    pending: list[Future[None]] = []

    def fuse_job(
        frame_index: int, fusion_depth_hw: UInt16[ndarray, "fh fw"], confidence_hw: UInt8[ndarray, "192 256"], rgb_hw3: UInt8[ndarray, "1440 1920 3"]
    ) -> None:
        stats.add("fusion_s", _fuse_frame(fuser, geometry, frame_index, fusion_depth_hw, confidence_hw, rgb_hw3, config.max_depth_range_meter))

    def log_job(video_time_s: float, encoded: Future[tuple[bytes, float]]) -> None:
        blob, encode_s = encoded.result()
        stats.add("log_s", encode_s + _log_depth(recording, video_time_s, blob))

    try:
        for batch in tqdm(batches, total=len(chunks), desc=progress_label, unit="batch"):
            stats.decode_s += batch.decode_s
            stats.skipped_frames += batch.skipped
            if batch.rgb_bhw3 is None:
                continue
            rgb_bhw3: UInt8[Tensor, "b 1440 1920 3"] = batch.rgb_bhw3
            if config.pipelined and rgb_bhw3.is_cuda:
                # Decoded on the prefetch thread's stream: keep its memory from being reused while this stream reads it.
                rgb_bhw3.record_stream(torch.cuda.current_stream())
            prompt_bhw: Float32[Tensor, "b 192 256"] = torch.from_numpy(np.stack(batch.prompt_depths_mm).astype(np.float32) / 1000.0)
            inference_started: float = time.perf_counter()
            depth_mm_bhw: UInt16[ndarray, "b oh ow"]
            depth_model_mm_bhw: UInt16[ndarray, "b nh nw"]
            depth_mm_bhw, depth_model_mm_bhw = run_promptda_batch(
                predictor,
                rgb_bhw3,
                prompt_bhw,
                (WIDE_HEIGHT, WIDE_WIDTH),
                catalog_quarter_turns=geometry.quarter_turns if config.pipelined else 0,
                device=compute_device,
            )
            # One host copy per batch instead of one synchronising copy per frame.
            rgb_host_bhw3: UInt8[ndarray, "b 1440 1920 3"] | None = rgb_bhw3.cpu().numpy() if config.pipelined else None
            stats.inference_s += time.perf_counter() - inference_started

            for valid_index, (frame_index, confidence_hw) in enumerate(zip(batch.frame_indices, batch.confidences, strict=True)):
                video_time_s: float = float(geometry.video_times[frame_index - geometry.wide_drop])
                fusion_depth_hw: UInt16[ndarray, "fh fw"] = depth_model_mm_bhw[valid_index]
                if fusion_pool is not None and encode_pool is not None and log_pool is not None and rgb_host_bhw3 is not None:
                    pending.append(fusion_pool.submit(fuse_job, frame_index, fusion_depth_hw, confidence_hw, rgb_host_bhw3[valid_index]))
                    encoded: Future[tuple[bytes, float]] = encode_pool.submit(_encode_depth, depth_mm_bhw[valid_index])
                    pending.append(log_pool.submit(log_job, video_time_s, encoded))
                else:
                    rgb_hw3: UInt8[ndarray, "1440 1920 3"] = np.asarray(rgb_bhw3[valid_index].cpu().numpy(), dtype=np.uint8)
                    stats.fusion_s += _fuse_frame(
                        fuser, geometry, frame_index, fusion_depth_hw, confidence_hw, rgb_hw3, config.max_depth_range_meter
                    )
                    depth_baked_hw: UInt16[ndarray, "bh bw"] = rotate_depth_for_catalog(depth_mm_bhw[valid_index], geometry.quarter_turns)
                    blob, encode_s = _encode_depth(depth_baked_hw)
                    stats.log_s += encode_s + _log_depth(recording, video_time_s, blob)
                stats.inferred_frames += 1
            # Bound the host memory queued behind the workers to a few batches.
            while len(pending) > 4 * config.batch_size:
                pending.pop(0).result()
        for future in pending:
            future.result()
    finally:
        for pool in (fusion_pool, encode_pool, log_pool):
            if pool is not None:
                pool.shutdown(wait=True)
    return stats


def process_segment_raw(
    dataset_entry: DatasetEntry,
    segment_id: str,
    config: PDAArkitScenesRawConfig,
    predictor: PromptDAPredictor,
) -> RawSegmentResult:
    """Decode, infer, fuse, log, and optionally register one raw segment."""
    wall_started: float = time.perf_counter()
    prepare_started: float = time.perf_counter()
    sequence_dir: Path | None = raw_sequence_dir(config.raw_dir, segment_id)
    if sequence_dir is None:
        raise FileNotFoundError(f"raw sequence {segment_id!r} not found under {config.raw_dir}")
    mov_path: Path = raw_mov_path(sequence_dir)
    lowres_depth_paths: list[Path] = sorted_timestamped_paths(sequence_dir / "lowres_depth")
    confidence_paths: list[Path] = sorted_timestamped_paths(sequence_dir / "confidence")
    pincam_paths: list[Path] = sorted_timestamped_paths(sequence_dir / "lowres_wide_intrinsics", ".pincam")
    if not lowres_depth_paths or not confidence_paths or not pincam_paths:
        raise FileNotFoundError(f"raw sequence {segment_id!r} is missing depth, confidence, or wide intrinsics")
    metadata_packets: dict[int, list[MetadataPacket]] = demux_metadata_streams(mov_path, (1, 3, 4))
    alignment = recover_clock_from_packets(metadata_packets[1], metadata_packets[3], lowres_depth_paths)
    trajectory_sparse: Trajectory = load_trajectory(sequence_dir / "lowres_wide.traj")
    pose_selection: PoseSelection = select_pose_source(mov_path, trajectory_sparse, metadata_packets[4])
    wide_source_times: Float64[ndarray, "n"] = np.asarray(track_packet_times(mov_path, 0) + alignment.offset_seconds, dtype=np.float64)
    ultrawide_source_times: Float64[ndarray, "m"] = np.asarray(
        track_packet_times(mov_path, 2) + alignment.ultrawide_offset_seconds, dtype=np.float64
    )
    epoch, wide_drop, _ = shared_epoch(wide_source_times, ultrawide_source_times)
    retained_indices: list[int] = list(range(wide_drop, len(wide_source_times)))
    retained_uptimes: Float64[ndarray, "r"] = wide_source_times[wide_drop:]
    video_times: Float64[ndarray, "r"] = clamped_to_epoch(retained_uptimes, epoch) - epoch
    lowres_intrinsics: TimedIntrinsics = load_intrinsics(pincam_paths)
    trajectory_at_intrinsics: Trajectory = resample_trajectory(trajectory_sparse, lowres_intrinsics.timestamps)
    quarter_turns: int = measured_orientation_quarter_turns(sky_angles(trajectory_at_intrinsics.quaternion_xyzw))
    wide_intrinsics: TimedIntrinsics = scale_intrinsics(lowres_intrinsics, 7.5)
    retained_poses: Trajectory = resample_trajectory(pose_selection.trajectory, retained_uptimes)
    prepare_s: float = time.perf_counter() - prepare_started

    stride: int = stride_for(NATIVE_FPS, config.target_fps)
    selected_indices: list[int] = retained_indices[::stride]
    chunks: list[list[int]] = [selected_indices[index : index + config.batch_size] for index in range(0, len(selected_indices), config.batch_size)]
    rrd_path: Path = config.output_dir / segment_id / "promptda_raw.rrd"
    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    recording: rr.RecordingStream = rr.RecordingStream(
        application_id=APPLICATION_ID,
        recording_id=segment_id,
        send_properties=False,
    )
    recording.save(rrd_path)
    fuser: TsdfRsFuser = TsdfRsFuser(voxel_size_m=config.depth_fusion_resolution, max_depth_m=config.max_depth_range_meter)
    geometry: SegmentGeometry = SegmentGeometry(
        wide_source_times=wide_source_times,
        wide_drop=wide_drop,
        video_times=video_times,
        poses=retained_poses,
        wide_intrinsics=wide_intrinsics,
        quarter_turns=quarter_turns,
    )
    lowres_depth_times: Float64[ndarray, "d"] = path_timestamps(lowres_depth_paths)
    confidence_times: Float64[ndarray, "c"] = path_timestamps(confidence_paths)

    def make_loader() -> BatchLoader:
        # torchcodec's CUDA decoder must stay on the thread that created it, so the loader is built where it runs.
        decoder: VideoDecoder = VideoDecoder(
            mov_path,
            device=config.decode_device,
            seek_mode="exact",
            dimension_order="NHWC",
            num_ffmpeg_threads=0,
        )
        decoder_num_frames: int | None = decoder.metadata.num_frames
        if decoder_num_frames != len(wide_source_times):
            raise AssertionError(
                f"torchcodec reports {decoder_num_frames} frames but packet timestamps contain {len(wide_source_times)} for {segment_id}"
            )
        decode_stream: torch.cuda.Stream | None = torch.cuda.Stream() if config.pipelined and config.decode_device.startswith("cuda") else None

        def load(chunk: list[int]) -> PairedBatch:
            decode_started: float = time.perf_counter()
            with torch.cuda.stream(decode_stream) if decode_stream is not None else nullcontext():
                decoded_bhw3: UInt8[Tensor, "n 1440 1920 3"] = decoder.get_frames_at(chunk).data
            decode_s: float = time.perf_counter() - decode_started
            frame_indices: list[int] = []
            rows: list[int] = []
            depth_arrays: list[UInt16[ndarray, "192 256"]] = []
            confidence_arrays: list[UInt8[ndarray, "192 256"]] = []
            for row, frame_index in enumerate(chunk):
                uptime: float = float(wide_source_times[frame_index])
                depth_path: Path | None = nearest_timestamped_path(lowres_depth_paths, uptime, PAIRING_TOLERANCE_S, timestamps=lowres_depth_times)
                confidence_path: Path | None = nearest_timestamped_path(confidence_paths, uptime, PAIRING_TOLERANCE_S, timestamps=confidence_times)
                if depth_path is None or confidence_path is None:
                    continue
                depth_hw: UInt16[ndarray, "192 256"] = np.asarray(_read_raw_png(depth_path, np.uint16), dtype=np.uint16)
                confidence_hw: UInt8[ndarray, "192 256"] = np.asarray(_read_raw_png(confidence_path, np.uint8), dtype=np.uint8)
                if depth_hw.shape != (192, 256) or confidence_hw.shape != (192, 256):
                    raise ValueError(f"unexpected low-resolution shape for frame {frame_index}: depth={depth_hw.shape}, confidence={confidence_hw.shape}")
                frame_indices.append(frame_index)
                rows.append(row)
                depth_arrays.append(depth_hw)
                confidence_arrays.append(confidence_hw)
            rgb_bhw3: UInt8[Tensor, "b 1440 1920 3"] | None = None
            if rows:
                with torch.cuda.stream(decode_stream) if decode_stream is not None else nullcontext():
                    rgb_bhw3 = torch.stack([decoded_bhw3[row] for row in rows])
            if decode_stream is not None:
                # Wait for this stream only: a device-wide sync would also wait for the engine running the previous batch.
                decode_stream.synchronize()
            return PairedBatch(
                frame_indices=frame_indices,
                rgb_bhw3=rgb_bhw3,
                prompt_depths_mm=depth_arrays,
                confidences=confidence_arrays,
                skipped=len(chunk) - len(rows),
                decode_s=decode_s,
            )

        return load

    stats: FrameStats = convert_frames(
        chunks, make_loader, predictor, geometry, fuser, recording, config, progress_label=f"PromptDA raw {segment_id}"
    )

    if stats.inferred_frames == 0:
        raise RuntimeError(f"segment {segment_id!r} produced zero inferred frames")
    fusion_started: float = time.perf_counter()
    mesh: MeshArrays = fuser.get_mesh()
    fusion_s: float = stats.fusion_s + time.perf_counter() - fusion_started
    log_started: float = time.perf_counter()
    rr.log(PROMPTDA_RAW_MESH, front_faced_mesh(mesh), static=True, recording=recording)
    recording.flush()
    log_s: float = stats.log_s + time.perf_counter() - log_started

    register_s: float = 0.0
    if config.register:
        register_started: float = time.perf_counter()
        registration_handle: RegistrationOperation = dataset_entry.register(
            [rrd_path.resolve().as_uri()],
            layer_name=PROMPTDA_RAW_LAYER,
            on_duplicate=OnDuplicateSegmentLayer.REPLACE,
        )
        registration_handle.wait()
        register_s = time.perf_counter() - register_started
    result: RawSegmentResult = RawSegmentResult(
        rrd_path=rrd_path,
        inferred_frames=stats.inferred_frames,
        skipped_frames=stats.skipped_frames,
        pose_source=pose_selection.source,
        prepare_s=prepare_s,
        decode_s=stats.decode_s,
        inference_s=stats.inference_s,
        fusion_s=fusion_s,
        log_s=log_s,
        register_s=register_s,
        wall_s=time.perf_counter() - wall_started,
    )
    _print_timing(result)
    return result


def main(config: PDAArkitScenesRawConfig) -> None:
    """Run raw PromptDA for selected catalog segments."""
    client: CatalogClient = connect_catalog(config.catalog_url, ARKITSCENES_DATASET)
    dataset_entry: DatasetEntry = client.get_dataset(ARKITSCENES_DATASET)
    segment_table: pa.Table = pa.Table.from_batches(
        dataset_entry.segment_table().select("rerun_segment_id", "rerun_layer_names").collect()
    )
    rows: list[dict[str, Any]] = segment_table.to_pylist()

    def raw_data_available(segment_id: str) -> bool:
        if raw_sequence_dir(config.raw_dir, segment_id) is None:
            print(f"skipping {segment_id}: raw data not found under {config.raw_dir}")
            return False
        return True

    segment_ids: list[str] = segments_to_process(rows, config.video_id, config.process_all, PROMPTDA_RAW_LAYER, raw_data_available)
    if not segment_ids:
        print("nothing to process: no unfinished catalog segments have local raw data")
        return
    predictor: PromptDATrtPredictor = PromptDATrtPredictor(
        model_type="large",
        image_hw=network_image_hw((WIDE_HEIGHT, WIDE_WIDTH), config.max_image_size),
        batch_size=config.batch_size,
    )
    results: list[RawSegmentResult] = []
    for segment_id in segment_ids:
        results.append(process_segment_raw(dataset_entry, segment_id, config, predictor))
    print(f"segments processed: {len(results)}")
    print(f"frames inferred: {sum(result.inferred_frames for result in results)}")
    print(f"frames skipped: {sum(result.skipped_frames for result in results)}")
    for result in results:
        print(f"rrd: {result.rrd_path}")
