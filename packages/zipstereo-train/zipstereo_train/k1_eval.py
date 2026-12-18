"""Unified evaluation on real K1 recordings (FFS + VIO + static flicker) and held-out XRStereo val, plus RRD comparison writer."""

from __future__ import annotations

import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import depth_png
import numpy as np
import orjson
import rerun as rr
import rerun.blueprint as rrb
import torch
from jaxtyping import Bool, Float32, Float64, UInt8, UInt16
from k1_stereo.metrics import DepthComparisonMetrics, VioMetricSummary, compute_depth_metrics, sample_vio_pairs, summarize_vio_pairs
from numpy import ndarray
from PIL import Image
from serde import serde
from torch import Tensor, nn

from zipstereo_train.model import IMAGENET_MEAN, IMAGENET_STD

DAYTIME_FRAMES: tuple[int, ...] = (0, 50, 100, 150, 200, 250, 300, 400, 500, 600)
STAND75_FRAMES: tuple[int, ...] = (0, 300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700)
FLICKER_FRAMES: tuple[int, ...] = tuple(range(0, 30))

K1_FX: float = 207.54308338
K1_BASELINE_M: float = 0.06982383
K1_FX_B: float = K1_FX * K1_BASELINE_M
K1_WIDTH: int = 544
K1_HEIGHT: int = 448
K1_MIN_DISP: float = 0.5
K1_MAX_DEPTH_M: float = 20.0

DEFAULT_DAYTIME_IMG_DIR: Path = Path("/home/pablo/work/k1-stereo/captures/daytime_frames")
DEFAULT_DAYTIME_REF_DIR: Path = Path("/home/pablo/work/k1-stereo/ref_5090")
DEFAULT_DAYTIME_VIO_CACHE: Path = Path("/home/pablo/work/k1-stereo/vio_obs_cache.json")
DEFAULT_STAND75_CLIP: Path = Path("/mnt/nas/ssd-8tb/datasets/k1-slam-clips/k1_stand_75s.k1clip")
DEFAULT_STAND75_REF_DIR: Path = Path("/home/pablo/work/k1-stereo/stand75_eval/ffs_ref")


@serde
@dataclass(frozen=True, slots=True)
class FlickerMetrics:
    """Frame-to-frame temporal stability on consecutive static K1 stereo frames."""

    n_pairs: int
    """Consecutive frame transitions measured."""
    mean_rel_depth_diff: float
    """Mean ``|Z_{t+1} - Z_t| / Z_t`` across valid indoor pixels (lower is steadier)."""
    median_rel_depth_diff: float
    """Median pixelwise relative depth change."""
    mean_abs_disp_diff_px: float
    """Mean ``|d_{t+1} - d_t|`` in pixels."""
    p95_abs_disp_diff_px: float
    """95th-percentile frame-to-frame disparity jitter in pixels."""


@serde
@dataclass(frozen=True, slots=True)
class XRStereoValMetrics:
    """Disparity and metric depth accuracy on held-out XRStereo validation pairs."""

    n_frames: int
    """Number of stereo pairs scored."""
    epe_px: float
    """Mean end-point disparity error in pixels (valid ``0.25 < d < 128``)."""
    bad1_pct: float
    """Percentage of valid pixels with ``|d - d_gt| > 1 px``."""
    bad3_pct: float
    """Percentage of valid pixels with ``|d - d_gt| > 3 px``."""
    abs_rel: float
    """Mean metric depth AbsRel ``|Z - Z_gt| / Z_gt``."""
    delta_1_25: float
    """Fraction of pixels with ``max(Z/Z_gt, Z_gt/Z) < 1.25``."""


@serde
@dataclass(frozen=True, slots=True)
class K1EvalSuiteReport:
    """Complete evaluation summary on K1 real recordings and optional XRStereo val."""

    label: str
    """Model or checkpoint label."""
    daytime_vs_ffs: DepthComparisonMetrics
    """``daytime_k1`` 10 frames vs FastFoundationStereo reference."""
    daytime_vs_vio: VioMetricSummary | None
    """``daytime_k1`` vs 653 projected VIO landmarks."""
    stand75_vs_ffs: DepthComparisonMetrics
    """Unseen ``k1_stand_75s`` 10 frames vs FastFoundationStereo reference."""
    stand75_flicker: FlickerMetrics
    """Temporal stability across 30 consecutive static ``k1_stand_75s`` frames."""
    xrstereo_val: XRStereoValMetrics | None = None
    """Optional held-out XRStereo validation accuracy."""
    gpu_latency_fp32_ms: float | None = None
    """Warm RTX 5090 latency (ms/frame, FP32, batch=1, 544x448)."""
    gpu_latency_bf16_ms: float | None = None
    """Warm RTX 5090 latency (ms/frame, BF16, batch=1, 544x448)."""
    params_m: float | None = None
    """Parameter count in millions."""

    def k1_primary_score(self) -> float:
        """Primary K1 selection metric: average AbsRel across daytime and unseen stand75 (lower is better)."""
        a: float = self.daytime_vs_ffs.abs_rel if self.daytime_vs_ffs.abs_rel is not None else 1.0
        b: float = self.stand75_vs_ffs.abs_rel if self.stand75_vs_ffs.abs_rel is not None else 1.0
        return 0.5 * (a + b)


def disparity_to_k1_depth(disp_hw: Float32[ndarray, "h w"], *, fx_b: float = K1_FX_B) -> Float32[ndarray, "h w"]:
    """Convert K1 disparity (px) to metres matching ``k1_stereo_qnn`` (<= 0.5 px invalid, saturate 20 m)."""
    valid: Bool[ndarray, "h w"] = np.isfinite(disp_hw) & (disp_hw > K1_MIN_DISP)
    depth: Float32[ndarray, "h w"] = np.where(valid, fx_b / np.maximum(disp_hw, 1e-6), 0.0).astype(np.float32)
    return np.where(valid, np.minimum(depth, K1_MAX_DEPTH_M), 0.0).astype(np.float32)


def rgb_hw3_to_norm_13hw(rgb_hw3: UInt8[ndarray, "h w 3"], device: torch.device) -> Float32[Tensor, "1 3 h w"]:
    """Convert uint8 ``(H, W, 3)`` K1 luma-RGB image to ImageNet-normalized ``(1, 3, H, W)`` tensor."""
    mean_1311: Tensor = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_1311: Tensor = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    t_13hw: Tensor = torch.from_numpy(np.ascontiguousarray(rgb_hw3)).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    return (t_13hw - mean_1311) / std_1311


def load_daytime_k1_pairs(img_dir: Path = DEFAULT_DAYTIME_IMG_DIR) -> dict[int, tuple[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]]]:
    """Load the 10 rectified 544x448 ``daytime_k1`` stereo frames."""
    pairs: dict[int, tuple[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]]] = {}
    for frame in DAYTIME_FRAMES:
        left: UInt8[ndarray, "h w 3"] = np.asarray(Image.open(img_dir / f"daytime_{frame:04d}_left.png").convert("RGB"), dtype=np.uint8)
        right: UInt8[ndarray, "h w 3"] = np.asarray(Image.open(img_dir / f"daytime_{frame:04d}_right.png").convert("RGB"), dtype=np.uint8)
        pairs[frame] = (left, right)
    return pairs


def load_k1clip_frames(
    clip_path: Path, frame_indices: tuple[int, ...]
) -> tuple[float, dict[int, tuple[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]]]]:
    """Read selected rectified luma pairs and ``fx * baseline_m`` from a ``.k1clip`` capture."""
    wanted: set[int] = set(frame_indices)
    max_frame: int = max(wanted)
    pairs: dict[int, tuple[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]]] = {}
    with clip_path.open("rb") as handle:
        hdr = struct.unpack("<8sII7d", handle.read(72))
        w: int = int(hdr[1])
        h: int = int(hdr[2])
        fx_b: float = float(hdr[3]) * float(hdr[7])
        cam_idx: int = 0
        while cam_idx <= max_frame:
            tag: bytes = handle.read(1)
            if not tag:
                break
            if tag == b"I":
                handle.read(56)
                continue
            handle.read(8)
            left_bytes: bytes = handle.read(w * h)
            right_bytes: bytes = handle.read(w * h)
            if cam_idx in wanted:
                l_gray: UInt8[ndarray, "h w"] = np.frombuffer(left_bytes, dtype=np.uint8).reshape(h, w)
                r_gray: UInt8[ndarray, "h w"] = np.frombuffer(right_bytes, dtype=np.uint8).reshape(h, w)
                pairs[cam_idx] = (np.repeat(l_gray[:, :, None], 3, axis=2), np.repeat(r_gray[:, :, None], 3, axis=2))
            cam_idx += 1
    return fx_b, pairs


def _average_depth_metrics(scores: list[DepthComparisonMetrics]) -> DepthComparisonMetrics:
    total_valid: int = sum(s.n_valid for s in scores)
    if not total_valid:
        return DepthComparisonMetrics(None, None, None, None, None, 0.0, 0)
    return DepthComparisonMetrics(
        abs_rel=fmean(s.abs_rel for s in scores if s.abs_rel is not None),
        rmse_m=fmean(s.rmse_m for s in scores if s.rmse_m is not None),
        delta_1_05=fmean(s.delta_1_05 for s in scores if s.delta_1_05 is not None),
        delta_1_10=fmean(s.delta_1_10 for s in scores if s.delta_1_10 is not None),
        delta_1_25=fmean(s.delta_1_25 for s in scores if s.delta_1_25 is not None),
        valid_ratio=fmean(s.valid_ratio for s in scores),
        n_valid=total_valid,
    )


def compute_flicker_metrics(
    disparities: list[Float32[ndarray, "h w"]],
    *,
    fx_b: float = K1_FX_B,
) -> FlickerMetrics:
    """Measure frame-to-frame depth and disparity flicker across consecutive frames."""
    rel_diffs: list[float] = []
    med_diffs: list[float] = []
    disp_means: list[float] = []
    disp_p95s: list[float] = []
    for d0, d1 in zip(disparities[:-1], disparities[1:], strict=True):
        z0: Float32[ndarray, "h w"] = disparity_to_k1_depth(d0, fx_b=fx_b)
        z1: Float32[ndarray, "h w"] = disparity_to_k1_depth(d1, fx_b=fx_b)
        valid: Bool[ndarray, "h w"] = (z0 > 0.2) & (z0 < 10.0) & (z1 > 0.2) & (z1 < 10.0)
        if not np.any(valid):
            continue
        rel: Float32[ndarray, "n"] = np.abs(z1[valid] - z0[valid]) / z0[valid]
        ad: Float32[ndarray, "n"] = np.abs(d1[valid] - d0[valid])
        rel_diffs.append(float(np.mean(rel)))
        med_diffs.append(float(np.median(rel)))
        disp_means.append(float(np.mean(ad)))
        disp_p95s.append(float(np.quantile(ad, 0.95)))
    if not rel_diffs:
        return FlickerMetrics(0, 0.0, 0.0, 0.0, 0.0)
    return FlickerMetrics(
        n_pairs=len(rel_diffs),
        mean_rel_depth_diff=fmean(rel_diffs),
        median_rel_depth_diff=fmean(med_diffs),
        mean_abs_disp_diff_px=fmean(disp_means),
        p95_abs_disp_diff_px=fmean(disp_p95s),
    )


@torch.inference_mode()
def benchmark_gpu_latency_ms(
    infer_fn: Callable[[Tensor, Tensor], Tensor],
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None = None,
    warmup: int = 10,
    iters: int = 40,
) -> float:
    """Measure warm single-frame 544x448 stereo inference latency in ms on ``device``."""
    left: Tensor = torch.randn(1, 3, K1_HEIGHT, K1_WIDTH, device=device)
    right: Tensor = torch.randn(1, 3, K1_HEIGHT, K1_WIDTH, device=device)
    ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast(device_type=device.type, enabled=False)
    with ctx:
        for _ in range(warmup):
            _ = infer_fn(left, right)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0: float = time.perf_counter()
        for _ in range(iters):
            _ = infer_fn(left, right)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


def evaluate_k1_suite(
    label: str,
    predict_disp_fn: Callable[[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]], Float32[ndarray, "h w"]],
    *,
    predict_seq_fn: Callable[[list[tuple[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]]]], list[Float32[ndarray, "h w"]]] | None = None,
    daytime_img_dir: Path = DEFAULT_DAYTIME_IMG_DIR,
    daytime_ref_dir: Path = DEFAULT_DAYTIME_REF_DIR,
    daytime_vio_cache: Path = DEFAULT_DAYTIME_VIO_CACHE,
    stand75_clip: Path = DEFAULT_STAND75_CLIP,
    stand75_ref_dir: Path = DEFAULT_STAND75_REF_DIR,
    params_m: float | None = None,
    gpu_latency_fp32_ms: float | None = None,
    gpu_latency_bf16_ms: float | None = None,
) -> tuple[K1EvalSuiteReport, dict[str, dict[int, Float32[ndarray, "h w"]]]]:
    """Run the full K1 evaluation suite (daytime FFS + VIO, unseen stand75 FFS, and static 30-frame flicker).

    Returns:
        ``(report, depth_maps)`` where ``depth_maps`` stores predicted metric depth maps per clip for RRD logging.
    """
    daytime_pairs = load_daytime_k1_pairs(daytime_img_dir)
    vio_frames: dict[str, list[list[float]]] = orjson.loads(daytime_vio_cache.read_bytes()) if daytime_vio_cache.exists() else {}

    daytime_scores: list[DepthComparisonMetrics] = []
    vio_pairs: list[tuple[float, float]] = []
    daytime_depths: dict[int, Float32[ndarray, "h w"]] = {}

    for frame in DAYTIME_FRAMES:
        l_rgb, r_rgb = daytime_pairs[frame]
        disp: Float32[ndarray, "h w"] = predict_disp_fn(l_rgb, r_rgb)
        depth: Float32[ndarray, "h w"] = disparity_to_k1_depth(disp, fx_b=K1_FX_B)
        daytime_depths[frame] = depth
        ref: Float32[ndarray, "h w"] = np.fromfile(daytime_ref_dir / f"fast_foundationstereo_f{frame:04d}.f32", dtype="<f4").reshape(K1_HEIGHT, K1_WIDTH)
        daytime_scores.append(compute_depth_metrics(depth, ref))
        obs = vio_frames.get(str(frame))
        if obs is not None:
            obs_arr: Float64[ndarray, "3 n"] = np.asarray(obs, dtype=np.float64)
            vio_pairs.extend(sample_vio_pairs(depth, obs_arr[0], obs_arr[1], obs_arr[2]))

    stand75_fx_b, stand75_pairs = load_k1clip_frames(stand75_clip, STAND75_FRAMES)
    stand75_scores: list[DepthComparisonMetrics] = []
    stand75_depths: dict[int, Float32[ndarray, "h w"]] = {}
    for frame in STAND75_FRAMES:
        l_rgb, r_rgb = stand75_pairs[frame]
        disp = predict_disp_fn(l_rgb, r_rgb)
        depth = disparity_to_k1_depth(disp, fx_b=stand75_fx_b)
        stand75_depths[frame] = depth
        ref = np.fromfile(stand75_ref_dir / f"ffs_f{frame:04d}.f32", dtype="<f4").reshape(K1_HEIGHT, K1_WIDTH)
        stand75_scores.append(compute_depth_metrics(depth, ref))

    flicker_fx_b, flicker_pairs = load_k1clip_frames(stand75_clip, FLICKER_FRAMES)
    seq_inputs: list[tuple[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]]] = [flicker_pairs[f] for f in FLICKER_FRAMES]
    flicker_disps: list[Float32[ndarray, "h w"]] = (
        predict_seq_fn(seq_inputs) if predict_seq_fn is not None else [predict_disp_fn(left, right) for left, right in seq_inputs]
    )
    flicker: FlickerMetrics = compute_flicker_metrics(flicker_disps, fx_b=flicker_fx_b)

    report: K1EvalSuiteReport = K1EvalSuiteReport(
        label=label,
        daytime_vs_ffs=_average_depth_metrics(daytime_scores),
        daytime_vs_vio=summarize_vio_pairs(vio_pairs) if vio_pairs else None,
        stand75_vs_ffs=_average_depth_metrics(stand75_scores),
        stand75_flicker=flicker,
        gpu_latency_fp32_ms=gpu_latency_fp32_ms,
        gpu_latency_bf16_ms=gpu_latency_bf16_ms,
        params_m=params_m,
    )
    return report, {"daytime_k1": daytime_depths, "k1_stand_75s": stand75_depths}


def _depth_m_to_mm_png(depth_m: Float32[ndarray, "h w"], meter: float = 1000.0) -> bytes:
    valid: Bool[ndarray, "h w"] = np.isfinite(depth_m) & (depth_m > 0.0)
    u16: UInt16[ndarray, "h w"] = np.where(valid, np.clip(np.rint(depth_m * meter), 0.0, 65535.0), 0.0).astype(np.uint16)
    return depth_png.encode(np.ascontiguousarray(u16), level=4, threads=1)


def comparison_blueprint() -> rrb.Blueprint:
    """2x2 comparison blueprint: Left RGB, Reference/GT Depth, LAS2-S Baseline Depth, New Model Depth."""
    return rrb.Blueprint(
        rrb.Grid(
            rrb.Spatial2DView(origin="/eval/left_rgb", name="Left Input"),
            rrb.Spatial2DView(origin="/eval/ref_depth", name="Reference / GT Depth"),
            rrb.Spatial2DView(origin="/eval/las2_baseline_depth", name="LAS2-S Baseline Depth"),
            rrb.Spatial2DView(origin="/eval/model_depth", name="ZipDepthStereo Depth"),
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )


def write_comparison_rrd(
    out_path: Path,
    *,
    recording_id: str,
    frames: list[int],
    left_images: list[UInt8[ndarray, "h w 3"]],
    ref_depths_m: list[Float32[ndarray, "h w"]],
    las2_depths_m: list[Float32[ndarray, "h w"]],
    model_depths_m: list[Float32[ndarray, "h w"]],
    depth_range_mm: tuple[float, float] = (200.0, 6000.0),
) -> Path:
    """Write a compact comparison RRD (JPEG left image + lossless u16 mm PNG depths) for MLflow SegmentLog & viewer."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec: rr.RecordingStream = rr.RecordingStream(application_id="zipstereo_eval", recording_id=recording_id)
    rec.save(str(out_path), default_blueprint=comparison_blueprint())

    for entity in ("/eval/ref_depth", "/eval/las2_baseline_depth", "/eval/model_depth"):
        rec.log(
            entity,
            rr.EncodedDepthImage.from_fields(media_type="image/png", meter=1000.0, depth_range=depth_range_mm, colormap="turbo"),
            static=True,
        )

    for idx, frame in enumerate(frames):
        rec.set_time("frame", sequence=int(frame))
        rec.log("/eval/left_rgb", rr.Image(left_images[idx]).compress(jpeg_quality=90))
        rec.log("/eval/ref_depth", rr.EncodedDepthImage(blob=_depth_m_to_mm_png(ref_depths_m[idx])))
        rec.log("/eval/las2_baseline_depth", rr.EncodedDepthImage(blob=_depth_m_to_mm_png(las2_depths_m[idx])))
        rec.log("/eval/model_depth", rr.EncodedDepthImage(blob=_depth_m_to_mm_png(model_depths_m[idx])))

    rec.flush()
    return out_path


def make_model_disp_predictor(
    model: nn.Module,
    device: torch.device,
) -> Callable[[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]], Float32[ndarray, "h w"]]:
    """Wrap a ``ZipDepthStereo`` model (expecting ImageNet-normalized inputs) into a K1 disparity predictor."""

    @torch.inference_mode()
    def _predict(left_rgb: UInt8[ndarray, "h w 3"], right_rgb: UInt8[ndarray, "h w 3"]) -> Float32[ndarray, "h w"]:
        l_t: Tensor = rgb_hw3_to_norm_13hw(left_rgb, device)
        r_t: Tensor = rgb_hw3_to_norm_13hw(right_rgb, device)
        disp: Tensor = model(l_t, r_t)
        return disp[0, 0].float().cpu().numpy()

    return _predict
