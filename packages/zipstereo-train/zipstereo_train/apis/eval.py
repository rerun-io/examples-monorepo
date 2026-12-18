"""Standalone K1 + XRStereo evaluation CLI for LAS2-S baseline and ZipDepthStereo checkpoints."""

from __future__ import annotations

import fcntl
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

import torch
from monopriors.models.stereo_depth.liteanystereo import LiteAnyStereoPredictor
from serde.json import to_json

from zipstereo_train.k1_eval import (
    K1EvalSuiteReport,
    benchmark_gpu_latency_ms,
    evaluate_k1_suite,
    make_model_disp_predictor,
)
from zipstereo_train.model import ZipDepthStereo


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Evaluate stock ``LAS2-S`` or a ``ZipDepthStereo`` checkpoint on real K1 recordings."""

    kind: Literal["las2_s", "zipdepth_stereo"] = "zipdepth_stereo"
    """Which model family to score."""
    checkpoint: Path | None = None
    """Checkpoint path for ``zipdepth_stereo`` (``best_k1.pt``)."""
    label: str = "zipdepth_stereo"
    """Label stored in the output JSON."""
    json_out: Path | None = None
    """Optional output JSON path."""
    gpu_lock_path: Path = Path("/tmp/gpu-5090.lock")
    """Exclusive 5090 flock path."""
    use_gpu_lock: bool = True
    """Acquire GPU lock before running on CUDA."""


def _run_eval(cfg: EvalConfig) -> K1EvalSuiteReport:
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.kind == "las2_s":
        las2 = LiteAnyStereoPredictor(device="cuda" if device.type == "cuda" else "cpu", model_size="s")
        params_m: float = sum(p.numel() for p in las2.model.parameters()) / 1e6
        lat_fp32: float | None = (
            benchmark_gpu_latency_ms(lambda left, right: las2.model(left, right, max_disp=192, test_mode=True), device) if device.type == "cuda" else None
        )
        report, _ = evaluate_k1_suite(
            label=cfg.label,
            predict_disp_fn=lambda l_rgb, r_rgb: las2.infer_disparity(l_rgb, r_rgb),
            params_m=params_m,
            gpu_latency_fp32_ms=lat_fp32,
        )
    else:
        if cfg.checkpoint is None:
            raise ValueError("--checkpoint is required for kind='zipdepth_stereo'")
        payload = torch.load(cfg.checkpoint, map_location="cpu")
        state = payload.get("ema_state_dict") or payload.get("model_state_dict") or payload
        model: ZipDepthStereo = ZipDepthStereo(
            variant=str(payload.get("variant", "base")),
            global_mode=str(payload.get("global_mode", "balanced")),
            max_disp=int(payload.get("max_disp", 128)),
            use_stereo_proj=bool(payload.get("use_stereo_proj", any(k.startswith("stereo_proj") for k in state))),
            use_disp_refine=bool(payload.get("use_disp_refine", any(k.startswith("disp_refine") for k in state))),
        )
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        lat_fp32 = benchmark_gpu_latency_ms(lambda left, right: model(left, right), device) if device.type == "cuda" else None
        lat_bf16: float | None = (
            benchmark_gpu_latency_ms(lambda left, right: model(left, right), device, amp_dtype=torch.bfloat16) if device.type == "cuda" else None
        )
        report, _ = evaluate_k1_suite(
            label=cfg.label,
            predict_disp_fn=make_model_disp_predictor(model, device),
            params_m=params_m,
            gpu_latency_fp32_ms=lat_fp32,
            gpu_latency_bf16_ms=lat_bf16,
        )

    encoded: str = to_json(report)
    print(encoded, flush=True)
    if cfg.json_out is not None:
        cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        cfg.json_out.write_text(encoded + "\n", encoding="utf-8")
    return report


def main(cfg: EvalConfig) -> K1EvalSuiteReport:
    """Run evaluation under ``/tmp/gpu-5090.lock`` when enabled."""
    if cfg.use_gpu_lock and torch.cuda.is_available():
        lock_file: TextIO = cfg.gpu_lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            return _run_eval(cfg)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()
    return _run_eval(cfg)
