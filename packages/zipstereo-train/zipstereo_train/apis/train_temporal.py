"""Stage (c): Train HTP-friendly gated recurrent temporal stereo stabilizer (ZipDepthStereoTemporal) with Video Depth Anything TGM loss."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import multiprocessing
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
from jaxtyping import Float32
from monopriors.models.stereo_depth.liteanystereo import LiteAnyStereoPredictor
from numpy import ndarray
from serde.json import to_json
from simplecv.rerun_dataloader import KeyedFrame
from torch import Tensor, nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from zipstereo_train.data import (
    DEFAULT_CATALOG_URL,
    DEFAULT_DEPTH_METER,
    K1_HEIGHT,
    K1_WIDTH,
    build_xrstereo_rerun_dataset,
    list_split_segments,
    luma_to_imagenet_norm,
    rgb_to_luma_01,
)
from zipstereo_train.k1_eval import (
    DAYTIME_FRAMES,
    DEFAULT_DAYTIME_IMG_DIR,
    DEFAULT_DAYTIME_REF_DIR,
    DEFAULT_STAND75_CLIP,
    DEFAULT_STAND75_REF_DIR,
    STAND75_FRAMES,
    benchmark_gpu_latency_ms,
    evaluate_k1_suite,
    load_daytime_k1_pairs,
    load_k1clip_frames,
    rgb_hw3_to_norm_13hw,
    write_comparison_rrd,
)
from zipstereo_train.losses import stereo_disparity_loss, temporal_gradient_matching_loss
from zipstereo_train.model import ZipDepthStereo, ZipDepthStereoTemporal


@dataclass(frozen=True, slots=True)
class TrainTemporalConfig:
    """Configuration for Stage (c) temporal stability fine-tuning initialized from a trained per-frame checkpoint."""

    base_checkpoint: Path
    """Trained Stage (a) ``ZipDepthStereo`` checkpoint (e.g. ``best_k1.pt``)."""
    run_dir: Path = Path("/home/pablo/xrstereo-runs/zipdepth-stereo-temporal-v1")
    """Output directory for temporal checkpoints, logs, and comparison RRDs."""
    run_name: str = "zipdepth-stereo-temporal-v1"
    """Run name logged to MLflow."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """Rerun catalog URL."""
    dataset_name: str = "dataforge-xrstereo-local"
    """Registered XRStereo catalog dataset name."""
    clip_len: int = 5
    """Contiguous frames per XRStereo stereo sequence."""
    batch_size: int = 3
    """Clips per optimizer step (``batch_size * clip_len`` frames per step)."""
    num_workers: int = 4
    """Parallel DataLoader workers for AV1 clip decoding."""
    max_steps: int = 1200
    """Total temporal fine-tuning steps."""
    max_wall_seconds: float = 2400.0
    """Wall-clock cap in seconds (default 40 min)."""
    lr: float = 2e-4
    """Peak learning rate for ``TemporalGatedFusion``."""
    head_lr_scale: float = 0.05
    """Low LR multiplier for the base disparity decoder (encoder + aggregator stay frozen)."""
    tgm_weight: float = 1.5
    """Weight on Video Depth Anything Temporal Gradient Matching (TGM) loss."""
    static_clip_prob: float = 0.4
    """Fraction of training clips turned into synthetic static clips with independent K1 sensor noise (dt_gt = 0)."""
    validate_every: int = 150
    """Steps between real K1 accuracy + 30-frame static flicker evaluations."""
    log_every: int = 10
    """Steps between log writes."""
    seed: int = 42
    """Random seed."""
    gpu_lock_path: Path = Path("/tmp/gpu-5090.lock")
    """Exclusive 5090 flock path."""
    use_gpu_lock: bool = True
    """Acquire ``gpu_lock_path`` internally when true."""
    mlflow_sync_script: Path | None = None
    """Optional MLflow sync helper script."""


def _load_base_model(ckpt_path: Path) -> ZipDepthStereo:
    payload = torch.load(ckpt_path, map_location="cpu")
    state = payload.get("ema_state_dict") or payload.get("model_state_dict") or payload
    model: ZipDepthStereo = ZipDepthStereo(
        variant=str(payload.get("variant", "base")),
        global_mode=str(payload.get("global_mode", "balanced")),
        max_disp=int(payload.get("max_disp", 128)),
        use_stereo_proj=bool(payload.get("use_stereo_proj", any(k.startswith("stereo_proj") for k in state))),
        use_disp_refine=bool(payload.get("use_disp_refine", any(k.startswith("disp_refine") for k in state))),
    )
    model.load_state_dict(state, strict=True)
    return model


class _FiveFrameClipDataset(IterableDataset[tuple[Float32[Tensor, "t 3 h w"], Float32[Tensor, "t 3 h w"], Float32[Tensor, "t 1 h w"]]]):
    """Multi-worker IterableDataset sharding XRStereo segments across workers and yielding contiguous 5-frame clips."""

    def __init__(self, catalog_url: str, dataset_name: str, *, clip_len: int = 5, static_clip_prob: float = 0.4, seed: int = 42) -> None:
        super().__init__()
        self.catalog_url: str = catalog_url
        self.dataset_name: str = dataset_name
        self.clip_len: int = clip_len
        self.static_clip_prob: float = static_clip_prob
        self.seed: int = seed

    def __iter__(self) -> Iterator[tuple[Float32[Tensor, "t 3 h w"], Float32[Tensor, "t 3 h w"], Float32[Tensor, "t 1 h w"]]]:
        info = get_worker_info()
        w_id: int = info.id if info is not None else 0
        n_w: int = info.num_workers if info is not None else 1
        entry, all_segments = list_split_segments(self.catalog_url, self.dataset_name, "train")
        segments: list[str] = all_segments[w_id::n_w]
        rng = np.random.default_rng(self.seed + 1009 * w_id)
        epoch: int = 0
        while True:
            perm = rng.permutation(len(segments))
            ordered: list[str] = [segments[int(i)] for i in perm]
            for seg_id in ordered:
                ds = build_xrstereo_rerun_dataset(
                    entry,
                    [seg_id],
                    video_device="cpu",
                    shuffle=False,
                    fetch_block_size=15,
                    shuffle_pool=0,
                    seed=self.seed + epoch + w_id,
                )
                buf: list[dict[str, Tensor]] = []
                for raw_row in ds:
                    left_item: object = raw_row.get("left_rgb")
                    right_item: object = raw_row.get("right_rgb")
                    depth_item: object = raw_row.get("left_depth")
                    k_item: object = raw_row.get("pinhole_k")
                    t_item: object = raw_row.get("right_t")
                    if left_item is None or right_item is None or depth_item is None or k_item is None or t_item is None:
                        continue
                    l_t: Tensor = left_item.image if isinstance(left_item, KeyedFrame) else left_item  # type: ignore[assignment]
                    r_t: Tensor = right_item.image if isinstance(right_item, KeyedFrame) else right_item  # type: ignore[assignment]
                    if not isinstance(depth_item, Tensor) or not isinstance(k_item, Tensor) or not isinstance(t_item, Tensor):
                        continue
                    buf.append({
                        "left_rgb": l_t.cpu(),
                        "right_rgb": r_t.cpu(),
                        "left_depth": depth_item.cpu(),
                        "pinhole_k": k_item.cpu(),
                        "right_t": t_item.cpu(),
                    })
                    if len(buf) < self.clip_len:
                        continue
                    clip_rows = buf[: self.clip_len]
                    buf = buf[self.clip_len :]

                    if rng.random() < self.static_clip_prob:
                        chosen = clip_rows[int(rng.integers(0, self.clip_len))]
                        clip_rows = [chosen for _ in range(self.clip_len)]

                    h_in: int = int(clip_rows[0]["left_rgb"].shape[-2])
                    w_in: int = int(clip_rows[0]["left_rgb"].shape[-1])
                    aspect: float = K1_HEIGHT / K1_WIDTH
                    max_crop_w: int = min(w_in, int(h_in / aspect))
                    min_crop_w: int = min(max_crop_w, max(K1_WIDTH, int(0.75 * max_crop_w)))
                    crop_w: int = int(rng.integers(min_crop_w, max_crop_w + 1))
                    crop_h: int = min(h_in, max(K1_HEIGHT, int(round(crop_w * aspect))))
                    x0: int = int(rng.integers(0, w_in - crop_w + 1))
                    y0: int = int(rng.integers(0, h_in - crop_h + 1))
                    scale_x: float = K1_WIDTH / float(crop_w)

                    gamma: float = float(rng.uniform(0.8, 1.25))
                    gain: float = float(rng.uniform(0.9, 1.1))
                    bias: float = float(rng.uniform(-0.04, 0.04))

                    lefts: list[Tensor] = []
                    rights: list[Tensor] = []
                    disps: list[Tensor] = []
                    for r in clip_rows:
                        fx: float = float(r["pinhole_k"].reshape(-1)[0].item())
                        base_m: float = abs(float(r["right_t"].reshape(-1)[0].item()))
                        depth_f: Tensor = r["left_depth"].float()
                        disp_hw: Tensor = torch.where(
                            depth_f > 0.0,
                            (fx * base_m * DEFAULT_DEPTH_METER) / depth_f.clamp(min=1.0),
                            torch.zeros_like(depth_f),
                        )
                        l_luma = rgb_to_luma_01(r["left_rgb"][:, y0 : y0 + crop_h, x0 : x0 + crop_w])
                        r_luma = rgb_to_luma_01(r["right_rgb"][:, y0 : y0 + crop_h, x0 : x0 + crop_w])
                        d_crop = disp_hw[y0 : y0 + crop_h, x0 : x0 + crop_w].unsqueeze(0)

                        l_res = F.interpolate(l_luma.unsqueeze(0), size=(K1_HEIGHT, K1_WIDTH), mode="bilinear", align_corners=False).squeeze(0)
                        r_res = F.interpolate(r_luma.unsqueeze(0), size=(K1_HEIGHT, K1_WIDTH), mode="bilinear", align_corners=False).squeeze(0)
                        d_res = F.interpolate(d_crop.unsqueeze(0), size=(K1_HEIGHT, K1_WIDTH), mode="nearest").squeeze(0) * scale_x

                        sigma: float = float(rng.uniform(0.005, 0.022))
                        frame_gain: float = float(rng.uniform(0.985, 1.015))
                        l_res = ((l_res.clamp(1e-4, 1.0).pow(gamma) * gain * frame_gain + bias) + torch.randn_like(l_res) * sigma).clamp(0.0, 1.0)
                        r_res = ((r_res.clamp(1e-4, 1.0).pow(gamma) * gain * frame_gain + bias) + torch.randn_like(r_res) * sigma).clamp(0.0, 1.0)

                        lefts.append(luma_to_imagenet_norm(l_res))
                        rights.append(luma_to_imagenet_norm(r_res))
                        disps.append(d_res)

                    yield torch.stack(lefts, dim=0), torch.stack(rights, dim=0), torch.stack(disps, dim=0)
            epoch += 1


def _trigger_sync(script: Path | None, run_dir: Path, run_name: str, step: int, *, finish: bool = False) -> None:
    if script is None or not script.exists():
        return
    cmd: list[str] = ["python3", str(script), str(run_dir), run_name, str(step)]
    if finish:
        cmd.append("--finish")
    subprocess.run(cmd, check=False)


def _make_temporal_predictors(model: ZipDepthStereoTemporal, device: torch.device):
    @torch.inference_mode()
    def _predict_single(l_rgb: ndarray, r_rgb: ndarray) -> Float32[ndarray, "h w"]:
        l_t = rgb_hw3_to_norm_13hw(l_rgb, device)
        r_t = rgb_hw3_to_norm_13hw(r_rgb, device)
        disp, _, _ = model.forward_step_with_aux(l_t, r_t, prev_state=None)
        return disp[0, 0].float().cpu().numpy()

    @torch.inference_mode()
    def _predict_seq(pairs: list[tuple[ndarray, ndarray]]) -> list[Float32[ndarray, "h w"]]:
        state: Tensor | None = None
        outs: list[Float32[ndarray, "h w"]] = []
        for l_rgb, r_rgb in pairs:
            l_t = rgb_hw3_to_norm_13hw(l_rgb, device)
            r_t = rgb_hw3_to_norm_13hw(r_rgb, device)
            disp, _, state = model.forward_step_with_aux(l_t, r_t, prev_state=state)
            outs.append(disp[0, 0].float().cpu().numpy())
        return outs

    return _predict_single, _predict_seq


def _run_temporal_training(cfg: TrainTemporalConfig) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    eval_rrd_dir: Path = cfg.run_dir / "eval_rrds"
    eval_rrd_dir.mkdir(parents=True, exist_ok=True)

    base_model: ZipDepthStereo = _load_base_model(cfg.base_checkpoint)
    model: ZipDepthStereoTemporal = ZipDepthStereoTemporal(base=base_model, max_disp=base_model.max_disp).to(device)

    # Freeze base encoder + correlation + U-Net aggregator; train TemporalGatedFusion + lightly adapt disparity head.
    for p in model.base.parameters():
        p.requires_grad_(False)
    head_modules: list[nn.Module] = [model.base.cost_head, model.base.up_half, model.base.up_mask]
    if model.base.disp_refine is not None:
        head_modules.append(model.base.disp_refine)
    head_params: list[nn.Parameter] = []
    for mod in head_modules:
        for p in mod.parameters():
            p.requires_grad_(True)
            head_params.append(p)
    temp_params: list[nn.Parameter] = list(model.temporal.parameters())

    optimizer = optim.AdamW(
        [
            {"params": temp_params, "lr": cfg.lr},
            {"params": head_params, "lr": cfg.lr * cfg.head_lr_scale},
        ],
        weight_decay=1e-4,
    )

    (cfg.run_dir / "config.json").write_text(
        json.dumps(
            {
                "run_name": cfg.run_name,
                "base_checkpoint": str(cfg.base_checkpoint),
                "dataset_name": cfg.dataset_name,
                "clip_len": cfg.clip_len,
                "batch_size": cfg.batch_size,
                "max_steps": cfg.max_steps,
                "lr": cfg.lr,
                "tgm_weight": cfg.tgm_weight,
                "static_clip_prob": cfg.static_clip_prob,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Compute LAS2-S baseline once for comparison RRDs.
    las2 = LiteAnyStereoPredictor(device="cuda" if device.type == "cuda" else "cpu", model_size="s")
    las2_report, las2_depths = evaluate_k1_suite(
        label="las2_s_baseline",
        predict_disp_fn=lambda l_rgb, r_rgb: las2.infer_disparity(l_rgb, r_rgb),
        params_m=sum(p.numel() for p in las2.model.parameters()) / 1e6,
    )
    (cfg.run_dir / "las2_baseline.json").write_text(to_json(las2_report) + "\n", encoding="utf-8")

    train_log: Path = cfg.run_dir / "train_metrics.jsonl"
    val_log: Path = cfg.run_dir / "val_metrics.jsonl"
    best_score: float = float("inf")
    t_start: float = time.perf_counter()

    def _validate(cur_step: int) -> None:
        nonlocal best_score
        model.eval()
        pred_single, pred_seq = _make_temporal_predictors(model, device)
        params_m: float = sum(p.numel() for p in model.parameters()) / 1e6
        dummy_state = torch.zeros(1, 64, K1_HEIGHT // 4, K1_WIDTH // 4, device=device)
        lat_fp32: float | None = (
            benchmark_gpu_latency_ms(lambda left, right: model(left, right, dummy_state)[0], device) if device.type == "cuda" else None
        )
        k1_rep, k1_depths = evaluate_k1_suite(
            label=f"{cfg.run_name}_step{cur_step}",
            predict_disp_fn=pred_single,
            predict_seq_fn=pred_seq,
            params_m=params_m,
            gpu_latency_fp32_ms=lat_fp32,
        )
        day_pairs = load_daytime_k1_pairs(DEFAULT_DAYTIME_IMG_DIR)
        day_rrd = write_comparison_rrd(
            eval_rrd_dir / f"daytime_k1_step{cur_step:06d}.rrd",
            recording_id=f"{cfg.run_name}_step{cur_step:06d}_daytime_k1",
            frames=list(DAYTIME_FRAMES),
            left_images=[day_pairs[f][0] for f in DAYTIME_FRAMES],
            ref_depths_m=[np.fromfile(DEFAULT_DAYTIME_REF_DIR / f"fast_foundationstereo_f{f:04d}.f32", "<f4").reshape(K1_HEIGHT, K1_WIDTH) for f in DAYTIME_FRAMES],
            las2_depths_m=[las2_depths["daytime_k1"][f] for f in DAYTIME_FRAMES],
            model_depths_m=[k1_depths["daytime_k1"][f] for f in DAYTIME_FRAMES],
        )
        _, s75_pairs = load_k1clip_frames(DEFAULT_STAND75_CLIP, STAND75_FRAMES)
        s75_rrd = write_comparison_rrd(
            eval_rrd_dir / f"stand75_step{cur_step:06d}.rrd",
            recording_id=f"{cfg.run_name}_step{cur_step:06d}_stand75",
            frames=list(STAND75_FRAMES),
            left_images=[s75_pairs[f][0] for f in STAND75_FRAMES],
            ref_depths_m=[np.fromfile(DEFAULT_STAND75_REF_DIR / f"ffs_f{f:04d}.f32", "<f4").reshape(K1_HEIGHT, K1_WIDTH) for f in STAND75_FRAMES],
            las2_depths_m=[las2_depths["k1_stand_75s"][f] for f in STAND75_FRAMES],
            model_depths_m=[k1_depths["k1_stand_75s"][f] for f in STAND75_FRAMES],
        )
        rec = {
            "step": cur_step,
            "wall_s": round(time.perf_counter() - t_start, 2),
            "xrstereo_val": None,
            "k1_eval": json.loads(to_json(k1_rep)),
            "rrds": [
                {"clip": "daytime_k1", "rrd_path": str(day_rrd), "abs_rel": k1_rep.daytime_vs_ffs.abs_rel, "delta_1_25": k1_rep.daytime_vs_ffs.delta_1_25},
                {"clip": "k1_stand_75s", "rrd_path": str(s75_rrd), "abs_rel": k1_rep.stand75_vs_ffs.abs_rel, "delta_1_25": k1_rep.stand75_vs_ffs.delta_1_25},
            ],
        }
        with val_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        # Selection score balances K1 accuracy + temporal flicker reduction.
        k1_ar: float = k1_rep.k1_primary_score()
        flicker: float = k1_rep.stand75_flicker.mean_rel_depth_diff
        combo: float = k1_ar + 2.0 * flicker
        payload = {
            "step": cur_step,
            "model_state_dict": copy.deepcopy(model.state_dict()),
            "max_disp": model.base.max_disp,
            "variant": model.base.variant,
            "global_mode": model.base.global_mode,
            "use_stereo_proj": model.base.use_stereo_proj,
            "use_disp_refine": model.base.use_disp_refine,
        }
        torch.save(payload, cfg.run_dir / "last_temporal.pt")
        if combo < best_score:
            best_score = combo
            torch.save(payload, cfg.run_dir / "best_temporal.pt")
        print(
            f"[temporal val step={cur_step}] daytime={k1_rep.daytime_vs_ffs.abs_rel:.4f} "
            f"stand75={k1_rep.stand75_vs_ffs.abs_rel:.4f} k1_mean={k1_ar:.4f} "
            f"flicker_rel={flicker:.5f} ({k1_rep.stand75_flicker.mean_abs_disp_diff_px:.4f}px) best_combo={best_score:.4f}",
            flush=True,
        )
        _trigger_sync(cfg.mlflow_sync_script, cfg.run_dir, cfg.run_name, cur_step)

    _validate(0)

    clip_ds = _FiveFrameClipDataset(
        cfg.catalog_url,
        cfg.dataset_name,
        clip_len=cfg.clip_len,
        static_clip_prob=cfg.static_clip_prob,
        seed=cfg.seed,
    )
    clip_loader = DataLoader(
        clip_ds,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        multiprocessing_context=multiprocessing.get_context("spawn") if cfg.num_workers > 0 else None,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    step: int = 0
    loss_acc = tgm_acc = epe_acc = 0.0
    t_window = time.perf_counter()
    win_steps = 0

    for batch in clip_loader:
        if step >= cfg.max_steps or (time.perf_counter() - t_start) >= cfg.max_wall_seconds:
            break
        # Keep frozen base encoder+aggregator in eval mode (stable BN stats!) while temporal block trains.
        model.base.eval()
        model.temporal.train()

        left_b = batch[0].to(device, non_blocking=True)
        right_b = batch[1].to(device, non_blocking=True)
        gt_b = batch[2].to(device, non_blocking=True)

        progress: float = float(step) / float(max(cfg.max_steps, 1))
        lr_mult: float = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        optimizer.param_groups[0]["lr"] = cfg.lr * lr_mult
        optimizer.param_groups[1]["lr"] = cfg.lr * cfg.head_lr_scale * lr_mult

        optimizer.zero_grad(set_to_none=True)
        preds_seq: list[Tensor] = []
        spatial_loss: Tensor = torch.zeros((), device=device)
        state: Tensor | None = None
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for t_idx in range(cfg.clip_len):
                with torch.no_grad():
                    l_half, d4 = model.base.aggregate_features(left_b[:, t_idx], right_b[:, t_idx])
                state_in: Tensor = d4 if state is None else state
                next_state: Tensor = model.temporal(d4, state_in)
                state = next_state
                disp_full, disp4 = model.base.decode_disparity(l_half, next_state)
                preds_seq.append(disp_full)
                bd = stereo_disparity_loss(disp_full, disp4, gt_b[:, t_idx], max_disp=float(model.base.max_disp))
                spatial_loss = spatial_loss + bd.total / float(cfg.clip_len)
            pred_stack: Tensor = torch.stack(preds_seq, dim=1)
            tgm: Tensor = temporal_gradient_matching_loss(pred_stack, gt_b, max_disp=float(model.base.max_disp))
            total_loss: Tensor = spatial_loss + cfg.tgm_weight * tgm

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(temp_params + head_params, 1.0)
        optimizer.step()

        with torch.no_grad():
            valid = torch.isfinite(gt_b) & (gt_b > 0.25) & (gt_b < float(model.base.max_disp))
            if valid.any():
                epe_acc += float((pred_stack.float()[valid] - gt_b[valid]).abs().mean().item())
            loss_acc += float(total_loss.item())
            tgm_acc += float(tgm.item())

        step += 1
        win_steps += 1
        if step % cfg.log_every == 0:
            dt = max(time.perf_counter() - t_window, 1e-6)
            fps = (win_steps * cfg.batch_size * cfg.clip_len) / dt
            row = {
                "step": step,
                "wall_s": round(time.perf_counter() - t_start, 2),
                "loss": round(loss_acc / win_steps, 4),
                "tgm_loss": round(tgm_acc / win_steps, 4),
                "epe_px": round(epe_acc / win_steps, 4),
                "head_lr": optimizer.param_groups[0]["lr"],
                "throughput_img_s": round(fps, 2),
                "gpu_util_pct": float(torch.cuda.utilization()) if device.type == "cuda" else None,
            }
            with train_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(
                f"[temporal step {step:04d}/{cfg.max_steps}] loss={row['loss']:.4f} tgm={row['tgm_loss']:.4f} "
                f"epe={row['epe_px']:.3f}px {fps:.1f} frm/s lr={row['head_lr']:.1e}",
                flush=True,
            )
            loss_acc = tgm_acc = epe_acc = 0.0
            win_steps = 0
            t_window = time.perf_counter()

        if step % cfg.validate_every == 0:
            _validate(step)

    if step % cfg.validate_every != 0:
        _validate(step)
    _trigger_sync(cfg.mlflow_sync_script, cfg.run_dir, cfg.run_name, step, finish=True)


def main(cfg: TrainTemporalConfig) -> None:
    """Entry point acquiring ``/tmp/gpu-5090.lock`` when enabled."""
    if cfg.use_gpu_lock and torch.cuda.is_available():
        lock_file: TextIO = cfg.gpu_lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            _run_temporal_training(cfg)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()
    else:
        _run_temporal_training(cfg)
