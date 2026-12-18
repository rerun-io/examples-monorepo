"""Export a trained ``ZipDepthStereo`` checkpoint to K1 ONNX opset 17 + W8A8/head16 QNN HTP v73 context binary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from serde.json import to_json

from zipstereo_train.export import (
    DEFAULT_QNN_CONVERTER_PYTHON,
    DEFAULT_QNN_SDK_ROOT,
    ExportReport,
    compile_qnn_htp_and_sim_eval,
    export_onnx_and_verify_parity,
)
from zipstereo_train.model import ZipDepthStereo


@dataclass(frozen=True, slots=True)
class ExportK1Config:
    """Export fused ONNX, verify PyTorch parity, and compile QNN HTP v73 W8A8+head16 context binary."""

    checkpoint: Path
    """Trained ``ZipDepthStereo`` checkpoint (e.g. ``best_k1.pt``)."""
    out_dir: Path = Path("/mnt/nas/ssd-8tb/scratch/xrstereo-las2/export")
    """Output directory for ONNX, QNN configs, context binary, and export_report.json."""
    graph_name: str = "zipdepth_stereo_head16"
    """QNN graph name and artifact stem."""
    qnn_sdk_root: Path = DEFAULT_QNN_SDK_ROOT
    """Qualcomm QNN 2.28 SDK root directory."""
    converter_python: Path = DEFAULT_QNN_CONVERTER_PYTHON
    """Python interpreter compatible with QNN SDK 2.28 converter."""
    skip_qnn: bool = False
    """Stop after ONNX export + PyTorch parity check."""


def main(cfg: ExportK1Config) -> ExportReport:
    """Run fused ONNX export, parity check, and optional QNN HTP v73 compile + simulator eval."""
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
    model.eval()

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path: Path = cfg.out_dir / f"{cfg.graph_name}_544x448.onnx"
    fused_params_m, max_diff, mean_diff = export_onnx_and_verify_parity(model, onnx_path)
    onnx_mb: float = onnx_path.stat().st_size / 1e6
    print(
        f"ONNX export OK: {onnx_path} ({onnx_mb:.2f} MB, fused={fused_params_m:.2f}M params), "
        f"PyTorch vs ORT max_abs_diff={max_diff:.2e} px mean={mean_diff:.2e} px",
        flush=True,
    )

    ctx_out: Path | None = None
    spill_bytes: int | None = None
    sim_report = None
    if not cfg.skip_qnn and cfg.qnn_sdk_root.exists():
        ctx_out, spill_bytes, sim_report = compile_qnn_htp_and_sim_eval(
            onnx_path,
            cfg.out_dir,
            graph_name=cfg.graph_name,
            qnn_sdk_root=cfg.qnn_sdk_root,
            converter_python=cfg.converter_python,
        )
        day_ar: str = f"{sim_report.daytime_vs_ffs.abs_rel:.4f}" if sim_report.daytime_vs_ffs.abs_rel is not None else "None"
        s75_ar: str = f"{sim_report.stand75_vs_ffs.abs_rel:.4f}" if sim_report.stand75_vs_ffs.abs_rel is not None else "None"
        print(
            f"QNN HTP v73 compile OK: {ctx_out} ({ctx_out.stat().st_size / 1e6:.2f} MB, spill={spill_bytes}), "
            f"htpsim daytime_absrel={day_ar} stand75_absrel={s75_ar}",
            flush=True,
        )

    report: ExportReport = ExportReport(
        onnx_path=str(onnx_path),
        onnx_mb=round(onnx_mb, 3),
        fused_params_m=round(fused_params_m, 3),
        pytorch_vs_onnx_max_abs_diff_px=max_diff,
        pytorch_vs_onnx_mean_abs_diff_px=mean_diff,
        qnn_context_binary=str(ctx_out) if ctx_out is not None else None,
        qnn_context_mb=round(ctx_out.stat().st_size / 1e6, 3) if ctx_out is not None else None,
        qnn_htp_spill_bytes=spill_bytes,
        qnn_htpsim_eval=sim_report,
    )
    report_path: Path = cfg.out_dir / "export_report.json"
    report_path.write_text(to_json(report) + "\n", encoding="utf-8")
    return report
