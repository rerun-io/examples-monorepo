"""Train pre-trained ZipDepth-backbone stereo model from the Rerun catalog with K1-first checkpoint selection."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import multiprocessing
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
from jaxtyping import Float32
from monopriors.models.stereo_depth.liteanystereo import LiteAnyStereoPredictor
from numpy import ndarray
from serde.json import to_json
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader

from zipstereo_train.data import (
    DEFAULT_CATALOG_URL,
    DEFAULT_DATASET_NAME,
    XRStereoCatalogDataset,
)
from zipstereo_train.k1_eval import (
    DAYTIME_FRAMES,
    DEFAULT_DAYTIME_IMG_DIR,
    DEFAULT_DAYTIME_REF_DIR,
    DEFAULT_STAND75_CLIP,
    DEFAULT_STAND75_REF_DIR,
    K1_HEIGHT,
    K1_WIDTH,
    STAND75_FRAMES,
    K1EvalSuiteReport,
    XRStereoValMetrics,
    benchmark_gpu_latency_ms,
    disparity_to_k1_depth,
    evaluate_k1_suite,
    load_daytime_k1_pairs,
    load_k1clip_frames,
    make_model_disp_predictor,
    write_comparison_rrd,
)
from zipstereo_train.losses import StereoLossBreakdown, stereo_disparity_loss
from zipstereo_train.model import EncoderLoadReport, ZipDepthStereo


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Configuration for per-frame ``ZipDepthStereo`` training from ``dataforge-xrstereo``."""

    run_dir: Path = Path("/home/pablo/xrstereo-runs/zipdepth-stereo-v1")
    """Output directory for checkpoints, metrics JSONL, and validation comparison RRDs."""
    run_name: str = "zipdepth-stereo-v1"
    """Run name logged to MLflow."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """Rerun catalog server URL holding ``dataforge-xrstereo``."""
    dataset_name: str = DEFAULT_DATASET_NAME
    """Registered XRStereo catalog dataset name."""
    pretrained_zipdepth_ckpt: Path | None = None
    """Optional local ZipDepth checkpoint; None downloads pinned ``pablovela5620/zipdepth`` NPU weights."""
    max_disp: int = 128
    """Maximum stereo disparity in pixels (128 px covers 11.3 cm on K1)."""
    batch_size: int = 16
    """Training batch size on RTX 5090 (544x448 stereo pairs)."""
    num_workers: int = 2
    """PyTorch DataLoader worker count (0 for smoke / single-process)."""
    fetch_block_size: int = 32
    """Rerun dataloader fetch block size."""
    shuffle_pool: int = 128
    """Rerun dataloader shuffle pool size."""
    video_device: str = "cpu"
    """Decode device for AV1 video (``cpu`` or ``cuda``)."""
    max_steps: int = 6000
    """Maximum optimizer steps."""
    max_wall_seconds: float = 10800.0
    """Hard wall-clock budget in seconds (default 3 hours)."""
    head_lr: float = 2e-4
    """Peak learning rate for new stereo correlation / aggregation / disparity head."""
    encoder_lr_scale: float = 0.25
    """LR multiplier for the pre-trained ZipDepth encoder once unfrozen."""
    encoder_freeze_steps: int = 300
    """Warmup steps with the pre-trained encoder frozen so random head gradients do not corrupt priors."""
    warmup_steps: int = 300
    """Linear warmup steps for the stereo head."""
    weight_decay: float = 1e-4
    """AdamW weight decay."""
    ema_decay: float = 0.995
    """Target exponential moving average decay (warmed up via ``min(ema_decay, (1 + step) / (10 + step))``)."""
    grad_clip: float = 1.0
    """Max gradient L2 norm."""
    validate_every: int = 500
    """Optimizer steps between XRStereo val + real K1 evaluations."""
    val_max_samples: int = 120
    """Maximum held-out XRStereo val frames scored per validation."""
    log_every: int = 25
    """Optimizer steps between console + JSONL metric writes."""
    seed: int = 42
    """Random seed."""
    gpu_lock_path: Path = Path("/tmp/gpu-5090.lock")
    """Exclusive flock path serializing 5090 GPU access."""
    use_gpu_lock: bool = True
    """Acquire ``gpu_lock_path`` before touching CUDA."""
    mlflow_sync_script: Path | None = None
    """Optional helper script invoked after logs/validations to sync metrics and SegmentLog RRDs to rerun-mlflow."""
    run_k1_eval: bool = True
    """Evaluate on real K1 recordings (daytime_k1 + stand75 + flicker) and select best checkpoint by K1 metric."""


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float, *, step: int) -> None:
    """Update EMA weights with warmup decay and copy BatchNorm buffers from ``model``."""
    eff_decay: float = min(decay, float(1 + step) / float(10 + step))
    for ema_p, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        ema_p.mul_(eff_decay).add_(p, alpha=1.0 - eff_decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers(), strict=True):
        ema_b.copy_(b)


@torch.inference_mode()
def evaluate_xrstereo_val(
    model: nn.Module,
    val_loader: DataLoader[dict[str, Tensor]],
    device: torch.device,
    *,
    max_disp: float = 128.0,
) -> tuple[XRStereoValMetrics, list[dict[str, ndarray]]]:
    """Score disparity and metric depth on held-out XRStereo validation pairs, keeping up to 8 samples for RRD logging."""
    model.eval()
    epes: list[float] = []
    bad1s: list[float] = []
    bad3s: list[float] = []
    abs_rels: list[float] = []
    d125s: list[float] = []
    visual_samples: list[dict[str, ndarray]] = []
    n_frames: int = 0

    mean_np = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std_np = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    for batch in val_loader:
        left: Tensor = batch["left_norm"].to(device, non_blocking=True)
        right: Tensor = batch["right_norm"].to(device, non_blocking=True)
        gt: Tensor = batch["disp_gt"].to(device, non_blocking=True)
        focal: Tensor = batch["focal_px"]
        baseline: Tensor = batch["baseline_m"]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred: Tensor = model(left, right)
        pred_f: Tensor = pred.float()
        valid: Tensor = torch.isfinite(gt) & (gt > 0.25) & (gt < max_disp)

        for b in range(pred_f.shape[0]):
            m = valid[b, 0]
            if not m.any():
                continue
            p_v = pred_f[b, 0][m].clamp(min=0.25)
            g_v = gt[b, 0][m]
            err = (p_v - g_v).abs()
            epes.append(float(err.mean().item()))
            bad1s.append(float((err > 1.0).float().mean().item() * 100.0))
            bad3s.append(float((err > 3.0).float().mean().item() * 100.0))

            fb: float = float(focal[b].item()) * float(baseline[b].item())
            z_p = fb / p_v
            z_g = fb / g_v
            abs_rels.append(float(((z_p - z_g).abs() / z_g).mean().item()))
            ratio = torch.maximum(z_p / z_g, z_g / z_p)
            d125s.append(float((ratio < 1.25).float().mean().item()))
            n_frames += 1

            if len(visual_samples) < 8:
                l_vis = np.clip((left[b].cpu().numpy() * std_np + mean_np) * 255.0, 0.0, 255.0).transpose(1, 2, 0).astype(np.uint8)
                r_vis = np.clip((right[b].cpu().numpy() * std_np + mean_np) * 255.0, 0.0, 255.0).transpose(1, 2, 0).astype(np.uint8)
                g_np = gt[b, 0].cpu().numpy()
                p_np = pred_f[b, 0].cpu().numpy()
                visual_samples.append({
                    "left_rgb": l_vis,
                    "right_rgb": r_vis,
                    "gt_depth_m": disparity_to_k1_depth(g_np, fx_b=fb),
                    "pred_depth_m": disparity_to_k1_depth(p_np, fx_b=fb),
                    "fx_b": np.array([fb], dtype=np.float32),
                })

    if n_frames == 0:
        return XRStereoValMetrics(0, 999.0, 100.0, 100.0, 1.0, 0.0), visual_samples
    return (
        XRStereoValMetrics(
            n_frames=n_frames,
            epe_px=float(np.mean(epes)),
            bad1_pct=float(np.mean(bad1s)),
            bad3_pct=float(np.mean(bad3s)),
            abs_rel=float(np.mean(abs_rels)),
            delta_1_25=float(np.mean(d125s)),
        ),
        visual_samples,
    )


def _compute_las2_k1_baselines(
    device: torch.device,
) -> tuple[K1EvalSuiteReport, dict[str, dict[int, Float32[ndarray, "h w"]]], LiteAnyStereoPredictor]:
    """Evaluate stock ``LAS2_S.pth`` once as the exact K1 comparison baseline."""
    las2 = LiteAnyStereoPredictor(device="cuda" if device.type == "cuda" else "cpu", model_size="s")
    params_m: float = sum(p.numel() for p in las2.model.parameters()) / 1e6
    lat_fp32: float | None = (
        benchmark_gpu_latency_ms(lambda left, right: las2.model(left, right, max_disp=192, test_mode=True), device) if device.type == "cuda" else None
    )
    report, depth_maps = evaluate_k1_suite(
        label="las2_s_baseline",
        predict_disp_fn=lambda l_rgb, r_rgb: las2.infer_disparity(l_rgb, r_rgb),
        params_m=params_m,
        gpu_latency_fp32_ms=lat_fp32,
    )
    return report, depth_maps, las2


def _trigger_mlflow_sync(script: Path | None, run_dir: Path, run_name: str, step: int | None = None, *, finish: bool = False) -> None:
    if script is None or not script.exists():
        return
    cmd: list[str] = ["python3", str(script), str(run_dir), run_name]
    if step is not None:
        cmd.append(str(step))
    if finish:
        cmd.append("--finish")
    subprocess.run(cmd, check=False)


def _lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress: float = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def _run_training(cfg: TrainConfig) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    eval_rrd_dir: Path = cfg.run_dir / "eval_rrds"
    eval_rrd_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build model & strictly load pre-trained ZipDepth encoder weights (23:20 rule).
    model: ZipDepthStereo = ZipDepthStereo(variant="base", global_mode="balanced", max_disp=cfg.max_disp).to(device)
    load_report: EncoderLoadReport = model.load_pretrained_encoder(cfg.pretrained_zipdepth_ckpt, npu=True)
    print(load_report.format_summary(), flush=True)
    (cfg.run_dir / "load_report.json").write_text(
        json.dumps(
            {
                "checkpoint": str(load_report.checkpoint),
                "loaded_tensor_count": len(load_report.loaded_tensors),
                "new_tensor_count": len(load_report.new_tensors),
                "loaded_params": load_report.loaded_params,
                "new_params": load_report.new_params,
                "missing_encoder_keys": list(load_report.missing_encoder_keys),
                "unexpected_encoder_keys": list(load_report.unexpected_encoder_keys),
                "loaded_tensors": list(load_report.loaded_tensors),
                "new_tensors": list(load_report.new_tensors),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert not load_report.missing_encoder_keys and not load_report.unexpected_encoder_keys

    ema_model: ZipDepthStereo = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Save config for reproducibility & MLflow sync.
    (cfg.run_dir / "config.json").write_text(
        json.dumps(
            {
                "run_name": cfg.run_name,
                "catalog_url": cfg.catalog_url,
                "dataset_name": cfg.dataset_name,
                "max_disp": cfg.max_disp,
                "batch_size": cfg.batch_size,
                "num_workers": cfg.num_workers,
                "fetch_block_size": cfg.fetch_block_size,
                "shuffle_pool": cfg.shuffle_pool,
                "video_device": cfg.video_device,
                "max_steps": cfg.max_steps,
                "max_wall_seconds": cfg.max_wall_seconds,
                "head_lr": cfg.head_lr,
                "encoder_lr_scale": cfg.encoder_lr_scale,
                "encoder_freeze_steps": cfg.encoder_freeze_steps,
                "warmup_steps": cfg.warmup_steps,
                "ema_decay": cfg.ema_decay,
                "seed": cfg.seed,
                "loaded_encoder_params": load_report.loaded_params,
                "new_head_params": load_report.new_params,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Compute stock LAS2-S K1 baseline once (for fair before/after eval & comparison RRDs).
    las2_report: K1EvalSuiteReport | None = None
    las2_depths: dict[str, dict[int, Float32[ndarray, "h w"]]] = {}
    las2_predictor: LiteAnyStereoPredictor | None = None
    if cfg.run_k1_eval and DEFAULT_DAYTIME_IMG_DIR.exists():
        las2_report, las2_depths, las2_predictor = _compute_las2_k1_baselines(device)
        (cfg.run_dir / "las2_baseline.json").write_text(to_json(las2_report) + "\n", encoding="utf-8")
        print(
            f"[baseline LAS2-S] daytime_abs_rel={las2_report.daytime_vs_ffs.abs_rel:.4f} "
            f"stand75_abs_rel={las2_report.stand75_vs_ffs.abs_rel:.4f} "
            f"flicker_rel={las2_report.stand75_flicker.mean_rel_depth_diff:.4f} "
            f"params={las2_report.params_m:.2f}M",
            flush=True,
        )

    # 3. Build Rerun catalog train & val dataloaders.
    train_ds: XRStereoCatalogDataset = XRStereoCatalogDataset(
        catalog_url=cfg.catalog_url,
        dataset_name=cfg.dataset_name,
        split="train",
        video_device=cfg.video_device,
        augment=True,
        fetch_block_size=cfg.fetch_block_size,
        shuffle_pool=cfg.shuffle_pool,
        seed=cfg.seed,
    )
    val_ds: XRStereoCatalogDataset = XRStereoCatalogDataset(
        catalog_url=cfg.catalog_url,
        dataset_name=cfg.dataset_name,
        split="val",
        video_device="cpu",
        augment=False,
        fetch_block_size=16,
        shuffle_pool=0,
        seed=cfg.seed,
        max_samples=cfg.val_max_samples,
    )
    val_loader: DataLoader[dict[str, Tensor]] = DataLoader(val_ds, batch_size=min(cfg.batch_size, 8), num_workers=0)

    encoder_params: list[nn.Parameter] = list(model.encoder.parameters())
    encoder_ids: set[int] = {id(p) for p in encoder_params}
    head_params: list[nn.Parameter] = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer: optim.AdamW = optim.AdamW(
        [
            {"params": encoder_params, "lr": 0.0},
            {"params": head_params, "lr": cfg.head_lr},
        ],
        weight_decay=cfg.weight_decay,
    )

    train_log: Path = cfg.run_dir / "train_metrics.jsonl"
    val_log: Path = cfg.run_dir / "val_metrics.jsonl"
    best_k1_score: float = float("inf")
    best_xr_epe: float = float("inf")
    t_start: float = time.perf_counter()
    step: int = 0
    epoch: int = 0

    def _run_validation(cur_step: int) -> None:
        nonlocal best_k1_score, best_xr_epe
        xr_val, xr_visuals = evaluate_xrstereo_val(ema_model, val_loader, device, max_disp=float(cfg.max_disp))
        k1_rep: K1EvalSuiteReport | None = None
        k1_depths: dict[str, dict[int, Float32[ndarray, "h w"]]] = {}
        rrd_entries: list[dict[str, object]] = []

        if cfg.run_k1_eval and DEFAULT_DAYTIME_IMG_DIR.exists():
            params_m: float = sum(p.numel() for p in ema_model.parameters()) / 1e6
            lat_fp32: float | None = benchmark_gpu_latency_ms(lambda left, right: ema_model(left, right), device) if device.type == "cuda" else None
            lat_bf16: float | None = (
                benchmark_gpu_latency_ms(lambda left, right: ema_model(left, right), device, amp_dtype=torch.bfloat16) if device.type == "cuda" else None
            )
            k1_rep, k1_depths = evaluate_k1_suite(
                label=f"{cfg.run_name}_step{cur_step}",
                predict_disp_fn=make_model_disp_predictor(ema_model, device),
                params_m=params_m,
                gpu_latency_fp32_ms=lat_fp32,
                gpu_latency_bf16_ms=lat_bf16,
            )

            # Write 2x2 comparison RRDs for daytime_k1, stand75, and XRStereo val (for MLflow SegmentLog).
            day_pairs = load_daytime_k1_pairs(DEFAULT_DAYTIME_IMG_DIR)
            day_rrd: Path = write_comparison_rrd(
                eval_rrd_dir / f"daytime_k1_step{cur_step:06d}.rrd",
                recording_id=f"{cfg.run_name}_step{cur_step:06d}_daytime_k1",
                frames=list(DAYTIME_FRAMES),
                left_images=[day_pairs[f][0] for f in DAYTIME_FRAMES],
                ref_depths_m=[np.fromfile(DEFAULT_DAYTIME_REF_DIR / f"fast_foundationstereo_f{f:04d}.f32", dtype="<f4").reshape(K1_HEIGHT, K1_WIDTH) for f in DAYTIME_FRAMES],
                las2_depths_m=[las2_depths["daytime_k1"][f] for f in DAYTIME_FRAMES],
                model_depths_m=[k1_depths["daytime_k1"][f] for f in DAYTIME_FRAMES],
            )
            rrd_entries.append({
                "clip": "daytime_k1",
                "rrd_path": str(day_rrd),
                "abs_rel": k1_rep.daytime_vs_ffs.abs_rel,
                "delta_1_25": k1_rep.daytime_vs_ffs.delta_1_25,
                "las2_abs_rel": las2_report.daytime_vs_ffs.abs_rel if las2_report else None,
            })

            _, s75_pairs = load_k1clip_frames(DEFAULT_STAND75_CLIP, STAND75_FRAMES)
            s75_rrd: Path = write_comparison_rrd(
                eval_rrd_dir / f"stand75_step{cur_step:06d}.rrd",
                recording_id=f"{cfg.run_name}_step{cur_step:06d}_stand75",
                frames=list(STAND75_FRAMES),
                left_images=[s75_pairs[f][0] for f in STAND75_FRAMES],
                ref_depths_m=[np.fromfile(DEFAULT_STAND75_REF_DIR / f"ffs_f{f:04d}.f32", dtype="<f4").reshape(K1_HEIGHT, K1_WIDTH) for f in STAND75_FRAMES],
                las2_depths_m=[las2_depths["k1_stand_75s"][f] for f in STAND75_FRAMES],
                model_depths_m=[k1_depths["k1_stand_75s"][f] for f in STAND75_FRAMES],
            )
            rrd_entries.append({
                "clip": "k1_stand_75s",
                "rrd_path": str(s75_rrd),
                "abs_rel": k1_rep.stand75_vs_ffs.abs_rel,
                "delta_1_25": k1_rep.stand75_vs_ffs.delta_1_25,
                "las2_abs_rel": las2_report.stand75_vs_ffs.abs_rel if las2_report else None,
            })

            if xr_visuals and las2_predictor is not None:
                xr_las2_depths: list[Float32[ndarray, "h w"]] = [
                    disparity_to_k1_depth(las2_predictor.infer_disparity(s["left_rgb"], s["right_rgb"]), fx_b=float(s["fx_b"][0]))
                    for s in xr_visuals
                ]
                xr_rrd: Path = write_comparison_rrd(
                    eval_rrd_dir / f"xrstereo_val_step{cur_step:06d}.rrd",
                    recording_id=f"{cfg.run_name}_step{cur_step:06d}_xrstereo_val",
                    frames=list(range(len(xr_visuals))),
                    left_images=[s["left_rgb"] for s in xr_visuals],
                    ref_depths_m=[s["gt_depth_m"] for s in xr_visuals],
                    las2_depths_m=xr_las2_depths,
                    model_depths_m=[s["pred_depth_m"] for s in xr_visuals],
                )
                rrd_entries.append({
                    "clip": "xrstereo_val",
                    "rrd_path": str(xr_rrd),
                    "abs_rel": xr_val.abs_rel,
                    "delta_1_25": xr_val.delta_1_25,
                    "epe_px": xr_val.epe_px,
                })

        record: dict[str, object] = {
            "step": cur_step,
            "wall_s": round(time.perf_counter() - t_start, 2),
            "xrstereo_val": json.loads(to_json(xr_val)),
            "k1_eval": json.loads(to_json(k1_rep)) if k1_rep is not None else None,
            "rrds": rrd_entries,
        }
        with val_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        # Save latest + best-by-K1 (primary) + best-by-XRStereo-val checkpoints.
        ckpt_payload: dict[str, object] = {
            "step": cur_step,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "max_disp": cfg.max_disp,
            "variant": model.variant,
            "global_mode": model.global_mode,
            "use_stereo_proj": model.use_stereo_proj,
            "use_disp_refine": model.use_disp_refine,
        }
        torch.save(ckpt_payload, cfg.run_dir / "last.pt")
        if xr_val.epe_px < best_xr_epe:
            best_xr_epe = xr_val.epe_px
            torch.save(ckpt_payload, cfg.run_dir / "best_xrstereo.pt")
        if k1_rep is not None:
            k1_score: float = k1_rep.k1_primary_score()
            if k1_score < best_k1_score:
                best_k1_score = k1_score
                torch.save(ckpt_payload, cfg.run_dir / "best_k1.pt")
            print(
                f"[val step={cur_step}] XR epe={xr_val.epe_px:.3f}px bad1={xr_val.bad1_pct:.2f}% | "
                f"K1 daytime_absrel={k1_rep.daytime_vs_ffs.abs_rel:.4f} stand75_absrel={k1_rep.stand75_vs_ffs.abs_rel:.4f} "
                f"k1_mean={k1_score:.4f} (best={best_k1_score:.4f}) flicker={k1_rep.stand75_flicker.mean_rel_depth_diff:.4f}",
                flush=True,
            )
        else:
            print(f"[val step={cur_step}] XR epe={xr_val.epe_px:.3f}px bad1={xr_val.bad1_pct:.2f}%", flush=True)

        _trigger_mlflow_sync(cfg.mlflow_sync_script, cfg.run_dir, cfg.run_name, step=cur_step)
        model.train()

    # Run step 0 validation to confirm baseline & immediately populate MLflow + SegmentLog!
    _run_validation(0)

    model.train()
    while step < cfg.max_steps and (time.perf_counter() - t_start) < cfg.max_wall_seconds:
        train_ds.set_epoch(epoch)
        loader: DataLoader[dict[str, Tensor]] = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            multiprocessing_context=multiprocessing.get_context("spawn") if cfg.num_workers > 0 else None,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
        t_data_start: float = time.perf_counter()
        data_wait_acc: float = 0.0
        step_time_acc: float = 0.0
        loss_acc: float = 0.0
        epe_acc: float = 0.0
        d1_acc: float = 0.0
        window_steps: int = 0

        for batch in loader:
            if step >= cfg.max_steps or (time.perf_counter() - t_start) >= cfg.max_wall_seconds:
                break
            t_after_data: float = time.perf_counter()
            data_wait_acc += t_after_data - t_data_start

            # Warmup freeze schedule for pre-trained ZipDepth encoder.
            lr_mult: float = _lr_multiplier(step, cfg.warmup_steps, cfg.max_steps)
            enc_active: bool = step >= cfg.encoder_freeze_steps
            for p in encoder_params:
                p.requires_grad_(enc_active)
            optimizer.param_groups[0]["lr"] = (cfg.head_lr * cfg.encoder_lr_scale * lr_mult) if enc_active else 0.0
            optimizer.param_groups[1]["lr"] = cfg.head_lr * lr_mult

            left: Tensor = batch["left_norm"].to(device, non_blocking=True)
            right: Tensor = batch["right_norm"].to(device, non_blocking=True)
            gt: Tensor = batch["disp_gt"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                disp_full, disp4 = model.forward_with_aux(left, right)
                loss_bd: StereoLossBreakdown = stereo_disparity_loss(disp_full, disp4, gt, max_disp=float(cfg.max_disp))

            loss_bd.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            update_ema(ema_model, model, cfg.ema_decay, step=step)

            with torch.no_grad():
                valid = torch.isfinite(gt) & (gt > 0.25) & (gt < float(cfg.max_disp))
                if valid.any():
                    err = (disp_full.float()[valid] - gt[valid]).abs()
                    epe_acc += float(err.mean().item())
                    d1_acc += float((err > 1.0).float().mean().item() * 100.0)
                loss_acc += float(loss_bd.total.item())

            step += 1
            window_steps += 1
            t_end_step: float = time.perf_counter()
            step_time_acc += t_end_step - t_data_start
            t_data_start = t_end_step

            if step % cfg.log_every == 0:
                avg_step: float = step_time_acc / max(window_steps, 1)
                data_wait_frac: float = data_wait_acc / max(step_time_acc, 1e-6)
                img_s: float = cfg.batch_size / max(avg_step, 1e-6)
                gpu_util: float | None = float(torch.cuda.utilization()) if device.type == "cuda" else None
                row: dict[str, object] = {
                    "step": step,
                    "epoch": epoch,
                    "wall_s": round(time.perf_counter() - t_start, 2),
                    "loss": round(loss_acc / window_steps, 4),
                    "epe_px": round(epe_acc / window_steps, 4),
                    "bad1_pct": round(d1_acc / window_steps, 3),
                    "head_lr": optimizer.param_groups[1]["lr"],
                    "encoder_lr": optimizer.param_groups[0]["lr"],
                    "throughput_img_s": round(img_s, 2),
                    "data_wait_frac": round(data_wait_frac, 4),
                    "gpu_util_pct": gpu_util,
                }
                with train_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(
                    f"[step {step:05d}/{cfg.max_steps}] loss={row['loss']:.4f} epe={row['epe_px']:.3f}px "
                    f"bad1={row['bad1_pct']:.1f}% {img_s:.1f} img/s data_wait={100 * data_wait_frac:.1f}% "
                    f"gpu={gpu_util}% enc_lr={row['encoder_lr']:.1e}",
                    flush=True,
                )
                data_wait_acc = step_time_acc = loss_acc = epe_acc = d1_acc = 0.0
                window_steps = 0

            if step % cfg.validate_every == 0:
                _run_validation(step)

        epoch += 1

    if step % cfg.validate_every != 0:
        _run_validation(step)
    _trigger_mlflow_sync(cfg.mlflow_sync_script, cfg.run_dir, cfg.run_name, step=step, finish=True)


def main(cfg: TrainConfig) -> None:
    """Entry point acquiring ``/tmp/gpu-5090.lock`` when enabled."""
    if cfg.use_gpu_lock and torch.cuda.is_available():
        lock_file: TextIO = cfg.gpu_lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            _run_training(cfg)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()
    else:
        _run_training(cfg)
