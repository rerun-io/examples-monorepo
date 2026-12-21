"""GPU-resident training cache populated directly from one catalog segment."""

import json
from collections.abc import Buffer, Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from arkitscenes_download.paths import (
    DEPTH_PROMPTDA,
    DEPTH_ULTRAWIDE_RECT,
    NORMALS_MOGE,
    NORMALS_ULTRAWIDE_RECT,
    RGB_ULTRAWIDE_RECT,
    TIMELINE,
    VIDEO_WIDE,
)
from einops import rearrange
from jaxtyping import Float32, Int64, UInt8, UInt16
from PIL import Image
from simplecv.catalog_video import component_bytes_views
from simplecv.depth_video import DepthVideo, depth_codes_at, millimetres_per_code, read_catalog_depth_video

from gauss_surf.catalog import SegmentReader, TimedeltaNs, table_timestamps
from gauss_surf.contracts import (
    ULTRAWIDE_CHOSEN_SHARPNESS_COLUMN,
    WIDE_CHOSEN_SHARPNESS_COLUMN,
    CameraTag,
)
from gauss_surf.render_io import decode_rgb_image
from gauss_surf.train_gsplat.core import holdout_hash

WIDE_NORMAL_COLUMN: str = f"/{NORMALS_MOGE}:EncodedImage:blob"
UW_RGB_COLUMN: str = f"/{RGB_ULTRAWIDE_RECT}:EncodedImage:blob"
UW_DEPTH_COLUMN: str = f"/{DEPTH_ULTRAWIDE_RECT}:EncodedDepthImage:blob"
UW_NORMAL_COLUMN: str = f"/{NORMALS_ULTRAWIDE_RECT}:EncodedImage:blob"
PROMPTDA_DECODE_THREADS: int = 12


@dataclass(frozen=True, slots=True)
class RasterCamera:
    """Minimal camera values consumed by the gsplat renderer."""

    width: int
    """Native camera width in pixels."""
    height: int
    """Native camera height in pixels."""
    viewmat_44: Float32[torch.Tensor, "4 4"]
    """OpenCV world-to-camera transform."""
    K_33: Float32[torch.Tensor, "3 3"]
    """Native camera intrinsic matrix."""


@dataclass(frozen=True, slots=True)
class TrainingCamera(RasterCamera):
    """One metric-world training camera and its cache location."""

    stem: str
    """Stable chosen-frame stem."""
    camera: CameraTag
    """Wide or rectified-ultrawide tag."""
    timestamp_ns: int
    """Exact duration since recording start, in nanoseconds."""
    cache_index: int
    """Index within the corresponding resident camera-group tensors."""
    holdout: bool
    """Whether this camera belongs to the wide holdout split."""


@dataclass(slots=True)
class GpuTrainingCache:
    """Quantized source signals and metric-world cameras resident on one GPU."""

    wide_rgb_nhw3: UInt8[torch.Tensor, "n_wide h_wide w_wide 3"]
    """Resident wide RGB frames in uint8 [0, 255]."""
    wide_depth_nhw: UInt16[torch.Tensor, "n_wide h_wide w_wide"]
    """Resident wide PromptDA depth maps in uint16 millimetres."""
    wide_normal_nhw3: UInt8[torch.Tensor, "n_wide h_wnrm w_wnrm 3"]
    """Resident wide MoGe normals quantized to uint8 (128 = exact zero)."""
    uw_rgb_nhw3: UInt8[torch.Tensor, "n_uw h_uw w_uw 3"]
    """Resident rectified-ultrawide RGB frames in uint8 [0, 255]."""
    uw_depth_nhw: UInt16[torch.Tensor, "n_uw h_uw w_uw"]
    """Resident rectified-ultrawide mesh depth maps in uint16 millimetres."""
    uw_normal_nhw3: UInt8[torch.Tensor, "n_uw h_uw w_uw 3"]
    """Resident rectified-ultrawide mesh normals quantized to uint8."""
    cameras: tuple[TrainingCamera, ...]
    """All wide and ultrawide cameras in bundle order."""
    train_indices: Int64[torch.Tensor, "n_train"]
    """Indices into ``cameras`` belonging to the training split."""
    holdout_indices: tuple[int, ...]
    """Indices into ``cameras`` belonging to the wide holdout split."""
    holdout_sha256: str
    """Order-sensitive SHA-256 fingerprint of holdout frame stems."""
    scene_scale: float
    """Positive metric scene scale derived from camera poses."""


@dataclass(frozen=True, slots=True)
class CacheParity:
    """Pixel/component counts from a full cache-to-bundle comparison."""

    compared_values: dict[str, int]
    """Compared scalar element counts per modality."""
    mismatched_values: dict[str, int]
    """Mismatched scalar element counts per modality."""

    @property
    def mismatch_count(self) -> int:
        """Return mismatches summed across all six modalities."""
        return sum(self.mismatched_values.values())


def _decode_png_uint16(encoded: Buffer) -> UInt16[np.ndarray, "h w"]:
    """Decode one lossless uint16 depth PNG without dequantizing it."""
    with Image.open(BytesIO(encoded)) as image:
        depth: UInt16[np.ndarray, "h w"] = np.asarray(image, dtype=np.uint16).copy()
    if depth.ndim != 2:
        raise ValueError(f"depth PNG must be two-dimensional, got {depth.shape}")
    return depth


def _decode_into(
    blobs: Sequence[Buffer],
    out: np.ndarray,
    decode_fn: Callable[[Buffer], np.ndarray],
    *,
    start_index: int = 0,
    label: str,
    pool_prefix: str,
) -> None:
    """Decode image blobs in parallel into preallocated ``out`` while checking exact per-frame shapes."""
    expected_shape: tuple[int, ...] = tuple(out.shape[1:])

    def _decode_one(idx: int) -> None:
        decoded: np.ndarray = decode_fn(blobs[idx])
        if decoded.shape != expected_shape:
            raise RuntimeError(f"{label} shape mismatch at {idx}: {decoded.shape} != {expected_shape}")
        out[idx] = decoded

    with ThreadPoolExecutor(max_workers=8, thread_name_prefix=pool_prefix) as pool:
        list(pool.map(_decode_one, range(start_index, len(blobs))))


def _fetch_decode_promptda(
    reader: SegmentReader,
    expected_wide_ns: Int64[np.ndarray, "n_wide"],
) -> UInt16[np.ndarray, "n_wide h_wide w_wide"]:
    """Read and multi-thread decode PromptDA AV1 depth video codes to uint16 millimetres."""
    promptda_depth: DepthVideo = read_catalog_depth_video(reader.segment_view(), DEPTH_PROMPTDA, TIMELINE)
    if not promptda_depth.samples:
        raise SystemExit(f"segment {reader.video_id} has no PromptDA depth samples on /{DEPTH_PROMPTDA}")
    codes_nhw: UInt16[np.ndarray, "n_wide h_wide w_wide"] = depth_codes_at(
        promptda_depth.samples,
        promptda_depth.times_ns,
        expected_wide_ns,
        threads=PROMPTDA_DECODE_THREADS,
    )
    # Convert codes to millimetres in place; 1023 codes of 6 mm stay inside uint16.
    codes_nhw *= np.uint16(millimetres_per_code(promptda_depth.meter))
    return codes_nhw


def _fetch_decode_wide_normals(
    reader: SegmentReader,
    expected_wide_count: int,
) -> tuple[Int64[np.ndarray, "n_wide"], UInt8[np.ndarray, "n_wide h_wnrm w_wnrm 3"]]:
    """Read and parallel-decode wide MoGe normal blobs from the catalog."""
    wide_table: pa.Table = reader.chosen_table(WIDE_CHOSEN_SHARPNESS_COLUMN, (WIDE_NORMAL_COLUMN,))
    if wide_table.num_rows != expected_wide_count:
        raise RuntimeError(f"catalog/bundle wide counts differ: {wide_table.num_rows}/{expected_wide_count}")
    wide_ts: Int64[np.ndarray, "n_wide"] = table_timestamps(wide_table).astype(np.int64)
    blobs: list[UInt8[np.ndarray, "n_bytes"]] = component_bytes_views(wide_table.column(WIDE_NORMAL_COLUMN), WIDE_NORMAL_COLUMN)
    first_normal: UInt8[np.ndarray, "h_wnrm w_wnrm 3"] = decode_rgb_image(blobs[0])
    if first_normal.shape[-1:] != (3,):
        raise RuntimeError(f"wide normal layer must contain RGB images, got {first_normal.shape}")
    normals_cpu: UInt8[np.ndarray, "n_wide h_wnrm w_wnrm 3"] = np.empty((len(blobs), *first_normal.shape), dtype=np.uint8)
    normals_cpu[0] = first_normal
    _decode_into(blobs, normals_cpu, decode_rgb_image, start_index=1, label="wide normal", pool_prefix="cache-wnrm")
    return wide_ts, normals_cpu


def _fetch_decode_uw(
    reader: SegmentReader,
    expected_uw_count: int,
    uw_hw: tuple[int, int],
) -> tuple[
    Int64[np.ndarray, "n_uw"],
    UInt8[np.ndarray, "n_uw h_uw w_uw 3"],
    UInt16[np.ndarray, "n_uw h_uw w_uw"],
    UInt8[np.ndarray, "n_uw h_uw w_uw 3"],
]:
    """Read and parallel-decode rectified ultrawide RGB, depth, and normal blobs from the catalog."""
    uw_table: pa.Table = reader.chosen_table(
        ULTRAWIDE_CHOSEN_SHARPNESS_COLUMN,
        (UW_RGB_COLUMN, UW_DEPTH_COLUMN, UW_NORMAL_COLUMN),
    )
    if uw_table.num_rows != expected_uw_count:
        raise RuntimeError(f"catalog/bundle ultrawide counts differ: {uw_table.num_rows}/{expected_uw_count}")
    uw_ts: Int64[np.ndarray, "n_uw"] = table_timestamps(uw_table).astype(np.int64)
    rgb_blobs: list[UInt8[np.ndarray, "n_bytes"]] = component_bytes_views(uw_table.column(UW_RGB_COLUMN), UW_RGB_COLUMN)
    depth_blobs: list[UInt8[np.ndarray, "n_bytes"]] = component_bytes_views(uw_table.column(UW_DEPTH_COLUMN), UW_DEPTH_COLUMN)
    normal_blobs: list[UInt8[np.ndarray, "n_bytes"]] = component_bytes_views(uw_table.column(UW_NORMAL_COLUMN), UW_NORMAL_COLUMN)
    count: int = len(rgb_blobs)
    rgb_cpu: UInt8[np.ndarray, "n_uw h_uw w_uw 3"] = np.empty((count, *uw_hw, 3), dtype=np.uint8)
    depth_cpu: UInt16[np.ndarray, "n_uw h_uw w_uw"] = np.empty((count, *uw_hw), dtype=np.uint16)
    normal_cpu: UInt8[np.ndarray, "n_uw h_uw w_uw 3"] = np.empty((count, *uw_hw, 3), dtype=np.uint8)

    def _decode_one(idx: int) -> None:
        rgb_hw3: UInt8[np.ndarray, "h_uw w_uw 3"] = decode_rgb_image(rgb_blobs[idx])
        depth_hw: UInt16[np.ndarray, "h_uw w_uw"] = _decode_png_uint16(depth_blobs[idx])
        normal_hw3: UInt8[np.ndarray, "h_uw w_uw 3"] = decode_rgb_image(normal_blobs[idx])
        if rgb_hw3.shape != (*uw_hw, 3) or depth_hw.shape != uw_hw or normal_hw3.shape != (*uw_hw, 3):
            raise RuntimeError(
                f"ultrawide cache signal shapes differ from camera resolution {uw_hw}: "
                f"rgb={rgb_hw3.shape} depth={depth_hw.shape} normal={normal_hw3.shape}"
            )
        rgb_cpu[idx] = rgb_hw3
        depth_cpu[idx] = depth_hw
        normal_cpu[idx] = normal_hw3

    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="cache-uw") as pool:
        list(pool.map(_decode_one, range(count)))
    return uw_ts, rgb_cpu, depth_cpu, normal_cpu


def _metric_camera(
    raw_frame: dict[str, Any],
    *,
    cache_index: int,
) -> TrainingCamera:
    """Convert a metric-world OpenGL camera to an OpenCV view matrix."""
    world_from_camera_44: np.ndarray = np.asarray(raw_frame["transform_matrix"], dtype=np.float32)
    world_from_opencv_44: np.ndarray = world_from_camera_44.copy()
    world_from_opencv_44[:, 1:3] *= -1.0
    viewmat_44: np.ndarray = np.linalg.inv(world_from_opencv_44).astype(np.float32)
    K_33: np.ndarray = np.asarray(
        [
            [raw_frame["fl_x"], 0.0, raw_frame["cx"]],
            [0.0, raw_frame["fl_y"], raw_frame["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return TrainingCamera(
        stem=Path(str(raw_frame["file_path"])).stem,
        camera=str(raw_frame["camera"]),  # pyrefly: ignore  # validated by bundle schema
        timestamp_ns=int(raw_frame["timestamp_ns"]),
        width=int(raw_frame["w"]),
        height=int(raw_frame["h"]),
        viewmat_44=torch.from_numpy(viewmat_44),
        K_33=torch.from_numpy(K_33),
        cache_index=cache_index,
        holdout=bool(raw_frame["holdout"]),
    )


def scene_scale_from_camera_poses(world_from_camera_n44: Float32[torch.Tensor, "n 4 4"]) -> float:
    """Return the inverse of the applied automatic pose scale.

    This reproduces the historical pose-centering rule in float32: translate
    by the mean camera origin, rotate the mean camera-up direction onto +Z,
    then take the largest absolute translation coordinate.

    Args:
        world_from_camera_n44: Float32 camera-to-world matrices with shape
            ``(n, 4, 4)``.

    Returns:
        Positive scene scale in world units.
    """
    if world_from_camera_n44.ndim != 3 or world_from_camera_n44.shape[1:] != (4, 4) or len(world_from_camera_n44) == 0:
        raise ValueError(f"camera poses must have non-empty shape (n, 4, 4), got {tuple(world_from_camera_n44.shape)}")
    if not bool(torch.isfinite(world_from_camera_n44).all().item()):
        raise ValueError("camera poses must be finite")
    origins_n3: Float32[torch.Tensor, "n 3"] = world_from_camera_n44[:, :3, 3]
    translation_3: Float32[torch.Tensor, "3"] = origins_n3.mean(dim=0)
    up_3: Float32[torch.Tensor, "3"] = world_from_camera_n44[:, :3, 1].mean(dim=0)
    up_norm: torch.Tensor = torch.linalg.vector_norm(up_3)
    if not bool(torch.isfinite(up_norm).item()) or float(up_norm.item()) <= 0.0:
        raise ValueError("mean camera-up direction must be finite and nonzero")
    up_3 = up_3 / up_norm
    target_up_3: Float32[torch.Tensor, "3"] = torch.tensor(
        (0.0, 0.0, 1.0), dtype=world_from_camera_n44.dtype, device=world_from_camera_n44.device
    )
    up_3 = up_3 / torch.linalg.vector_norm(up_3)
    target_up_3 = target_up_3 / torch.linalg.vector_norm(target_up_3)
    rotation_axis_3: Float32[torch.Tensor, "3"] = torch.linalg.cross(up_3, target_up_3)
    if float(torch.abs(rotation_axis_3).sum().item()) < 1e-6:
        fallback_axis_3: Float32[torch.Tensor, "3"] = torch.tensor(
            (1.0, 0.0, 0.0) if abs(float(up_3[0].item())) < 1e-6 else (0.0, 1.0, 0.0),
            dtype=world_from_camera_n44.dtype,
            device=world_from_camera_n44.device,
        )
        rotation_axis_3 = torch.linalg.cross(up_3, fallback_axis_3)
    rotation_axis_3 = rotation_axis_3 / torch.linalg.vector_norm(rotation_axis_3)
    axis_x: torch.Tensor = rotation_axis_3[0]
    axis_y: torch.Tensor = rotation_axis_3[1]
    axis_z: torch.Tensor = rotation_axis_3[2]
    zero: torch.Tensor = torch.zeros((), dtype=world_from_camera_n44.dtype, device=world_from_camera_n44.device)
    skew_33: Float32[torch.Tensor, "3 3"] = torch.stack(
        (
            torch.stack((zero, -axis_z, axis_y)),
            torch.stack((axis_z, zero, -axis_x)),
            torch.stack((-axis_y, axis_x, zero)),
        )
    )
    angle: torch.Tensor = torch.acos(torch.clip(torch.dot(up_3, target_up_3), -1.0, 1.0))
    identity_33: Float32[torch.Tensor, "3 3"] = torch.eye(
        3, dtype=world_from_camera_n44.dtype, device=world_from_camera_n44.device
    )
    rotation_33: Float32[torch.Tensor, "3 3"] = (
        identity_33 + torch.sin(angle) * skew_33 + (1.0 - torch.cos(angle)) * (skew_33 @ skew_33)
    )
    transform_34: Float32[torch.Tensor, "3 4"] = torch.cat(
        (rotation_33, rotation_33 @ -translation_3[:, None]), dim=-1
    )
    oriented_poses_n34: Float32[torch.Tensor, "n 3 4"] = transform_34 @ world_from_camera_n44
    scene_scale: float = float(torch.abs(oriented_poses_n34[:, :3, 3]).max().item())
    if not np.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError(f"camera scene scale must be positive and finite, got {scene_scale}")
    return scene_scale


def load_training_cameras(
    bundle_dir: Path,
) -> tuple[tuple[TrainingCamera, ...], float]:
    """Read metric bundle cameras and reproduce their automatic scene scale."""
    transforms: dict[str, Any] = json.loads((bundle_dir / "transforms.json").read_text(encoding="utf-8"))
    raw_frames: list[dict[str, Any]] = list(transforms["frames"])
    if len(raw_frames) == 0:
        raise ValueError("training camera manifest is empty")
    world_from_camera_n44: Float32[torch.Tensor, "n 4 4"] = torch.tensor(
        [raw_frame["transform_matrix"] for raw_frame in raw_frames], dtype=torch.float32
    )
    scene_scale: float = scene_scale_from_camera_poses(world_from_camera_n44)
    camera_counts: dict[str, int] = {"wide": 0, "uw": 0}
    cameras: list[TrainingCamera] = []
    for raw_frame in raw_frames:
        camera_tag: str = str(raw_frame["camera"])
        cache_index: int = camera_counts[camera_tag]
        cameras.append(_metric_camera(raw_frame, cache_index=cache_index))
        camera_counts[camera_tag] += 1
    return tuple(cameras), scene_scale


def load_gpu_cache(
    reader: SegmentReader,
    bundle_dir: Path,
    device: torch.device,
) -> GpuTrainingCache:
    """Fill timeline-ordered quantized tensors from catalog source layers in parallel."""
    camera_bundle: tuple[tuple[TrainingCamera, ...], float] = load_training_cameras(bundle_dir)
    cameras: tuple[TrainingCamera, ...] = camera_bundle[0]
    scene_scale: float = camera_bundle[1]
    wide_cameras: tuple[TrainingCamera, ...] = tuple(camera for camera in cameras if camera.camera == "wide")
    uw_cameras: tuple[TrainingCamera, ...] = tuple(camera for camera in cameras if camera.camera == "uw")
    wide_resolutions: set[tuple[int, int]] = {(camera.height, camera.width) for camera in wide_cameras}
    uw_resolutions: set[tuple[int, int]] = {(camera.height, camera.width) for camera in uw_cameras}
    if len(wide_resolutions) != 1 or len(uw_resolutions) != 1:
        raise RuntimeError(
            f"training cameras must have one resolution per group, got wide={sorted(wide_resolutions)} uw={sorted(uw_resolutions)}"
        )
    wide_hw: tuple[int, int] = next(iter(wide_resolutions))
    uw_hw: tuple[int, int] = next(iter(uw_resolutions))
    expected_wide_ns: Int64[np.ndarray, "n_wide"] = np.asarray([camera.timestamp_ns for camera in wide_cameras], dtype=np.int64)
    expected_uw_ns: Int64[np.ndarray, "n_uw"] = np.asarray([camera.timestamp_ns for camera in uw_cameras], dtype=np.int64)
    # Start NVDEC wide video decoding immediately from bundle timestamps while catalog fetches run concurrently.
    wide_timedelta: TimedeltaNs = expected_wide_ns.astype("timedelta64[ns]")

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="cache-io") as top_pool:
        fut_promptda: Future[UInt16[np.ndarray, "n_wide h_wide w_wide"]] = top_pool.submit(
            _fetch_decode_promptda, reader, expected_wide_ns
        )
        fut_wide_normals: Future[tuple[Int64[np.ndarray, "n_wide"], UInt8[np.ndarray, "n_wide h_wnrm w_wnrm 3"]]] = (
            top_pool.submit(_fetch_decode_wide_normals, reader, len(wide_cameras))
        )
        fut_uw: Future[
            tuple[
                Int64[np.ndarray, "n_uw"],
                UInt8[np.ndarray, "n_uw h_uw w_uw 3"],
                UInt16[np.ndarray, "n_uw h_uw w_uw"],
                UInt8[np.ndarray, "n_uw h_uw w_uw 3"],
            ]
        ] = top_pool.submit(_fetch_decode_uw, reader, len(uw_cameras), uw_hw)

        wide_rgb_nhw3: UInt8[torch.Tensor, "n_wide h_wide w_wide 3"] = torch.empty(
            (len(wide_cameras), *wide_hw, 3), dtype=torch.uint8, device=device
        )
        decoded_wide = reader.decode_frames(VIDEO_WIDE, wide_timedelta, device=device)
        for index, frame_chw in enumerate(decoded_wide):
            decoded_rgb_hw3: UInt8[torch.Tensor, "h_wide w_wide 3"] = rearrange(frame_chw, "c h w -> h w c")
            if tuple(decoded_rgb_hw3.shape) != (*wide_hw, 3):
                raise RuntimeError(f"wide RGB shape mismatch: {tuple(decoded_rgb_hw3.shape)} != {(*wide_hw, 3)}")
            wide_rgb_nhw3[index].copy_(decoded_rgb_hw3)

        wide_depth_cpu: UInt16[np.ndarray, "n_wide h_wide w_wide"] = fut_promptda.result()
        wide_normals_result: tuple[Int64[np.ndarray, "n_wide"], UInt8[np.ndarray, "n_wide h_wnrm w_wnrm 3"]] = (
            fut_wide_normals.result()
        )
        wide_ts: Int64[np.ndarray, "n_wide"] = wide_normals_result[0]
        wide_normals_cpu: UInt8[np.ndarray, "n_wide h_wnrm w_wnrm 3"] = wide_normals_result[1]
        uw_result: tuple[
            Int64[np.ndarray, "n_uw"],
            UInt8[np.ndarray, "n_uw h_uw w_uw 3"],
            UInt16[np.ndarray, "n_uw h_uw w_uw"],
            UInt8[np.ndarray, "n_uw h_uw w_uw 3"],
        ] = fut_uw.result()
        uw_ts: Int64[np.ndarray, "n_uw"] = uw_result[0]
        uw_rgb_cpu: UInt8[np.ndarray, "n_uw h_uw w_uw 3"] = uw_result[1]
        uw_depth_cpu: UInt16[np.ndarray, "n_uw h_uw w_uw"] = uw_result[2]
        uw_normal_cpu: UInt8[np.ndarray, "n_uw h_uw w_uw 3"] = uw_result[3]

    if not np.array_equal(wide_ts, expected_wide_ns) or not np.array_equal(uw_ts, expected_uw_ns):
        raise RuntimeError("catalog and Part 10 bundle timelines differ")
    if wide_depth_cpu.shape != (len(wide_cameras), *wide_hw):
        raise RuntimeError(f"wide depth shape mismatch: {wide_depth_cpu.shape} != {(len(wide_cameras), *wide_hw)}")

    wide_depth_nhw: UInt16[torch.Tensor, "n_wide h_wide w_wide"] = torch.from_numpy(wide_depth_cpu).to(device)
    wide_normal_nhw3: UInt8[torch.Tensor, "n_wide h_wnrm w_wnrm 3"] = torch.from_numpy(wide_normals_cpu).to(device)
    uw_rgb_nhw3: UInt8[torch.Tensor, "n_uw h_uw w_uw 3"] = torch.from_numpy(uw_rgb_cpu).to(device)
    uw_depth_nhw: UInt16[torch.Tensor, "n_uw h_uw w_uw"] = torch.from_numpy(uw_depth_cpu).to(device)
    uw_normal_nhw3: UInt8[torch.Tensor, "n_uw h_uw w_uw 3"] = torch.from_numpy(uw_normal_cpu).to(device)
    print(f"cached {len(wide_cameras)} wide and {len(uw_cameras)} ultrawide frames", flush=True)

    holdout_indices: tuple[int, ...] = tuple(index for index, camera in enumerate(cameras) if camera.holdout)
    train_indices: Int64[torch.Tensor, "n_train"] = torch.tensor(
        [index for index, camera in enumerate(cameras) if not camera.holdout], dtype=torch.int64, device="cpu"
    )
    return GpuTrainingCache(
        wide_rgb_nhw3=wide_rgb_nhw3,
        wide_depth_nhw=wide_depth_nhw,
        wide_normal_nhw3=wide_normal_nhw3,
        uw_rgb_nhw3=uw_rgb_nhw3,
        uw_depth_nhw=uw_depth_nhw,
        uw_normal_nhw3=uw_normal_nhw3,
        cameras=cameras,
        train_indices=train_indices,
        holdout_indices=holdout_indices,
        holdout_sha256=holdout_hash(tuple(cameras[index].stem for index in holdout_indices)),
        scene_scale=scene_scale,
    )


def compare_cache_to_bundle(cache: GpuTrainingCache, bundle_dir: Path) -> CacheParity:
    """Compare all six cached modalities with the Part 10 bundle pixel-by-pixel."""
    compared: dict[str, int] = {name: 0 for name in ("wide_rgb", "wide_depth", "wide_normal", "uw_rgb", "uw_depth", "uw_normal")}
    mismatched: dict[str, int] = dict.fromkeys(compared, 0)
    for camera in cache.cameras:
        if camera.camera == "wide":
            image_relative: Path = Path("images") / f"{camera.stem}.png"
            rgb_actual: np.ndarray = cache.wide_rgb_nhw3[camera.cache_index].cpu().numpy()
            depth_actual: np.ndarray = cache.wide_depth_nhw[camera.cache_index].cpu().numpy()
            normal_actual: np.ndarray = cache.wide_normal_nhw3[camera.cache_index].cpu().numpy()
            prefix: str = "wide"
        else:
            image_relative = Path("images_uw") / f"{camera.stem}.jpg"
            rgb_actual = cache.uw_rgb_nhw3[camera.cache_index].cpu().numpy()
            depth_actual = cache.uw_depth_nhw[camera.cache_index].cpu().numpy()
            normal_actual = cache.uw_normal_nhw3[camera.cache_index].cpu().numpy()
            prefix = "uw"
        with Image.open(bundle_dir / image_relative) as image:
            rgb_expected: np.ndarray = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with np.load(bundle_dir / "depth" / f"{camera.stem}.npz") as archive:
            depth_expected: np.ndarray = np.rint(archive["depth"] * 1_000.0).astype(np.uint16)
        with np.load(bundle_dir / "normals" / f"{camera.stem}.npz") as archive:
            normal_float: np.ndarray = archive["normal"]
            normal_expected: np.ndarray = np.rint((normal_float + 1.0) / 2.0 * 255.0).astype(np.uint8)
        for suffix, actual, expected in (
            ("rgb", rgb_actual, rgb_expected),
            ("depth", depth_actual, depth_expected),
            ("normal", normal_actual, normal_expected),
        ):
            name: str = f"{prefix}_{suffix}"
            if actual.shape != expected.shape:
                raise RuntimeError(f"cache parity shape mismatch for {camera.stem} {name}: {actual.shape} != {expected.shape}")
            compared[name] += actual.size
            mismatched[name] += int(np.count_nonzero(actual != expected))
    return CacheParity(compared_values=compared, mismatched_values=mismatched)
