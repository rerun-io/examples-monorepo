"""K1 export pipeline: fuse -> fixed-shape 544x448 ONNX opset 17 -> PyTorch parity -> W8A8/head16 QNN HTP v73."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from jaxtyping import Float32
from k1_stereo.qnn_config import HtpTargetConfig
from numpy import ndarray
from PIL import Image
from serde import serde

from zipstereo_train.k1_eval import (
    DAYTIME_FRAMES,
    DEFAULT_DAYTIME_IMG_DIR,
    DEFAULT_DAYTIME_REF_DIR,
    DEFAULT_DAYTIME_VIO_CACHE,
    DEFAULT_STAND75_CLIP,
    DEFAULT_STAND75_REF_DIR,
    K1_HEIGHT,
    K1_WIDTH,
    STAND75_FRAMES,
    K1EvalSuiteReport,
    evaluate_k1_suite,
    load_k1clip_frames,
)
from zipstereo_train.model import IMAGENET_MEAN, IMAGENET_STD, ZipDepthStereo

DEFAULT_QNN_SDK_ROOT: Path = Path("/home/pablo/work/k1-stereo/qirp-sdk")
DEFAULT_QNN_CONVERTER_PYTHON: Path = Path("/home/pablo/.cache/rattler/cache/cached-envs-v0/590f9ade7ed8d2dc/bin/python")


@serde
@dataclass(frozen=True, slots=True)
class ExportReport:
    """Verified ONNX parity and QNN HTP v73 compilation metrics."""

    onnx_path: str
    """Exported fixed-shape 544x448 ONNX opset 17 path."""
    onnx_mb: float
    """ONNX file size in MB."""
    fused_params_m: float
    """Parameter count after QARepBlock fusion, in millions."""
    pytorch_vs_onnx_max_abs_diff_px: float
    """Max absolute disparity difference between fused PyTorch and ONNX Runtime on real K1 frames."""
    pytorch_vs_onnx_mean_abs_diff_px: float
    """Mean absolute disparity difference between fused PyTorch and ONNX Runtime."""
    qnn_context_binary: str | None = None
    """Compiled QNN HTP v73 context binary path (None if QNN SDK unavailable)."""
    qnn_context_mb: float | None = None
    """Context binary size in MB."""
    qnn_htp_spill_bytes: int | None = None
    """HTP VTCM spill-fill buffer size in bytes (from qnn-context-binary-utility)."""
    qnn_htpsim_eval: K1EvalSuiteReport | None = None
    """K1 evaluation report from x86 ``qnn-net-run`` HTP simulator."""


def _u16_encoding(low: float, high: float) -> list[dict[str, object]]:
    scale: float = (high - low) / 65535.0
    offset: int = int(round(-low / scale))
    return [{"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": low, "max": high, "scale": scale, "offset": offset}]


def build_zipdepth_stereo_head16_overrides(onnx_path: Path, *, max_disp_px: float = 128.0) -> dict[str, object]:
    """Trace only the disparity regression + upsample head in ``onnx_path`` and pin it to 16-bit non-clipping ranges.

    Never touches encoder attention or U-Net feature tensors (avoiding accidental [0, max_disp] clipping on signed features).
    """
    graph = onnx.load(str(onnx_path)).graph
    activations: dict[str, list[dict[str, object]]] = {}
    prob_u16 = _u16_encoding(0.0, 1.0)
    disp_u16 = _u16_encoding(0.0, max_disp_px)
    dyn_u16: list[dict[str, object]] = [{"bitwidth": 16, "dtype": "int"}]

    # Track tensors downstream of cost_head, /context/, up_mask, and optional disp_refine.
    disp_tensors: set[str] = {"disparity"}
    logit_tensors: set[str] = set()
    prob_tensors: set[str] = set()

    for node in graph.node:
        op: str = node.op_type
        ins: list[str] = list(node.input)
        out_name: str = node.output[0] if node.output else ""
        if not out_name:
            continue
        if out_name.startswith("/cost_head/") or out_name.startswith("/up_mask/") or out_name.startswith("/disp_refine/"):
            logit_tensors.add(out_name)
        elif out_name.startswith("/context/"):
            disp_tensors.add(out_name)
        elif op == "Resize" and any(inp in logit_tensors for inp in ins):
            logit_tensors.add(out_name)
        elif op == "Resize" and any(inp in disp_tensors for inp in ins):
            disp_tensors.add(out_name)
        elif op == "Softmax" and any(inp in logit_tensors for inp in ins):
            prob_tensors.add(out_name)
        elif op in ("Mul", "ReduceSum", "Add", "Relu") and any(inp in prob_tensors or inp in disp_tensors for inp in ins):
            disp_tensors.add(out_name)
        elif op == "Clip" and any(inp in logit_tensors for inp in ins):
            logit_tensors.add(out_name)

    for name in sorted(logit_tensors):
        activations[name] = dyn_u16
    for name in sorted(prob_tensors):
        activations[name] = prob_u16
    for name in sorted(disp_tensors):
        activations[name] = disp_u16
    activations["disparity"] = disp_u16
    return {"activation_encodings": activations, "param_encodings": {}}


def export_onnx_and_verify_parity(
    model: ZipDepthStereo,
    out_onnx: Path,
    *,
    daytime_img_dir: Path = DEFAULT_DAYTIME_IMG_DIR,
    max_diff_tol_px: float = 5e-3,
) -> tuple[float, float, float]:
    """Fuse QARepBlocks, export fixed-shape 544x448 ONNX opset 17, and verify PyTorch vs ONNX Runtime parity.

    Returns:
        ``(fused_params_m, max_abs_diff_px, mean_abs_diff_px)``.
    """
    fused: ZipDepthStereo = copy.deepcopy(model).cpu().eval().fuse_for_inference()
    fused_params_m: float = sum(p.numel() for p in fused.parameters()) / 1e6

    dummy_l: torch.Tensor = torch.randn(1, 3, K1_HEIGHT, K1_WIDTH, dtype=torch.float32)
    dummy_r: torch.Tensor = torch.randn(1, 3, K1_HEIGHT, K1_WIDTH, dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        fused,
        (dummy_l, dummy_r),
        str(out_onnx),
        input_names=["left_norm", "right_norm"],
        output_names=["disparity"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)

    max_diffs: list[float] = []
    mean_diffs: list[float] = []
    check_frames: tuple[int, ...] = (0, 150, 400) if daytime_img_dir.exists() else ()
    if check_frames:
        for frame in check_frames:
            l_img = np.asarray(Image.open(daytime_img_dir / f"daytime_{frame:04d}_left.png").convert("RGB"), dtype=np.float32)
            r_img = np.asarray(Image.open(daytime_img_dir / f"daytime_{frame:04d}_right.png").convert("RGB"), dtype=np.float32)
            l_np = (l_img.transpose(2, 0, 1)[None] / 255.0 - mean) / std
            r_np = (r_img.transpose(2, 0, 1)[None] / 255.0 - mean) / std
            with torch.inference_mode():
                y_pt: Float32[ndarray, "1 1 h w"] = fused(torch.from_numpy(l_np), torch.from_numpy(r_np)).numpy()
            y_ort: Float32[ndarray, "1 1 h w"] = np.asarray(sess.run(["disparity"], {"left_norm": l_np, "right_norm": r_np})[0], dtype=np.float32)
            diff = np.abs(y_pt - y_ort)
            max_diffs.append(float(diff.max()))
            mean_diffs.append(float(diff.mean()))
    else:
        with torch.inference_mode():
            y_pt = fused(dummy_l, dummy_r).numpy()
        y_ort = np.asarray(sess.run(["disparity"], {"left_norm": dummy_l.numpy(), "right_norm": dummy_r.numpy()})[0], dtype=np.float32)
        diff = np.abs(y_pt - y_ort)
        max_diffs.append(float(diff.max()))
        mean_diffs.append(float(diff.mean()))

    max_abs: float = max(max_diffs)
    mean_abs: float = float(np.mean(mean_diffs))
    if max_abs > max_diff_tol_px:
        raise RuntimeError(f"ONNX parity failed: max_abs_diff={max_abs:.4e} px > tol {max_diff_tol_px:.4e} px")
    return fused_params_m, max_abs, mean_abs


def _write_qnn_cal_raws(out_dir: Path, daytime_img_dir: Path, stand75_clip: Path) -> Path:
    """Write NHWC ImageNet-normalized calibration raw tensors from real K1 frames (daytime + stand75)."""
    cal_dir: Path = out_dir / "qnn_cal_544x448"
    cal_dir.mkdir(parents=True, exist_ok=True)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    lines: list[str] = []

    for frame in DAYTIME_FRAMES:
        for side in ("left", "right"):
            rgb = np.asarray(Image.open(daytime_img_dir / f"daytime_{frame:04d}_{side}.png").convert("RGB"), dtype=np.float32) / 255.0
            np.ascontiguousarray((rgb - mean) / std, dtype=np.float32).tofile(cal_dir / f"day_{side}_f{frame:04d}.raw")
        lines.append(f"left_norm:={cal_dir / f'day_left_f{frame:04d}.raw'} right_norm:={cal_dir / f'day_right_f{frame:04d}.raw'}")

    if stand75_clip.exists():
        _, s_pairs = load_k1clip_frames(stand75_clip, STAND75_FRAMES[:5])
        for frame in STAND75_FRAMES[:5]:
            l_rgb, r_rgb = s_pairs[frame]
            np.ascontiguousarray((l_rgb.astype(np.float32) / 255.0 - mean) / std, dtype=np.float32).tofile(cal_dir / f"s75_left_f{frame:04d}.raw")
            np.ascontiguousarray((r_rgb.astype(np.float32) / 255.0 - mean) / std, dtype=np.float32).tofile(cal_dir / f"s75_right_f{frame:04d}.raw")
            lines.append(f"left_norm:={cal_dir / f's75_left_f{frame:04d}.raw'} right_norm:={cal_dir / f's75_right_f{frame:04d}.raw'}")

    inp_list: Path = cal_dir / "input_list.txt"
    inp_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return inp_list


def compile_qnn_htp_and_sim_eval(
    onnx_path: Path,
    out_dir: Path,
    *,
    graph_name: str = "zipdepth_stereo_head16",
    qnn_sdk_root: Path = DEFAULT_QNN_SDK_ROOT,
    converter_python: Path = DEFAULT_QNN_CONVERTER_PYTHON,
    daytime_img_dir: Path = DEFAULT_DAYTIME_IMG_DIR,
    daytime_ref_dir: Path = DEFAULT_DAYTIME_REF_DIR,
    daytime_vio_cache: Path = DEFAULT_DAYTIME_VIO_CACHE,
    stand75_clip: Path = DEFAULT_STAND75_CLIP,
    stand75_ref_dir: Path = DEFAULT_STAND75_REF_DIR,
) -> tuple[Path, int | None, K1EvalSuiteReport]:
    """Compile ONNX to W8A8 + head16 QNN HTP v73 context binary and evaluate via x86 ``qnn-net-run``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir: Path = Path("/tmp/zipstereo-qnn-build")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    cal_list: Path = _write_qnn_cal_raws(build_dir, daytime_img_dir, stand75_clip)
    overrides: dict[str, object] = build_zipdepth_stereo_head16_overrides(onnx_path, max_disp_px=128.0)
    ov_path: Path = out_dir / "head16_overrides.json"
    ov_path.write_text(json.dumps(overrides, indent=2) + "\n", encoding="utf-8")

    htp_cfg_path: Path = out_dir / "htp_backend.json"
    htp_cfg_path.write_text(json.dumps(HtpTargetConfig().to_htp_backend_dict(graph_name), indent=2) + "\n", encoding="utf-8")
    ext_cfg_path: Path = out_dir / "htp_ext.json"
    ext_cfg_path.write_text(
        json.dumps(
            {
                "backend_extensions": {
                    "shared_library_path": str(qnn_sdk_root / "lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so"),
                    "config_file_path": str(htp_cfg_path),
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    env: dict[str, str] = os.environ.copy()
    env["QNN_SDK_ROOT"] = str(qnn_sdk_root)
    env["PYTHONPATH"] = f"{qnn_sdk_root}/lib/python:{env.get('PYTHONPATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{qnn_sdk_root}/lib/x86_64-linux-clang:{converter_python.parent.parent}/lib:{env.get('LD_LIBRARY_PATH', '')}"
    env["PATH"] = f"{qnn_sdk_root}/bin/x86_64-linux-clang:{converter_python.parent}:{env.get('PATH', '')}"

    def _run(cmd: list[str]) -> None:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"QNN step failed (rc={proc.returncode}): {' '.join(cmd[:6])}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")

    cpp_path: Path = build_dir / f"{graph_name}.cpp"
    _run([
        str(converter_python),
        str(qnn_sdk_root / "bin/x86_64-linux-clang/qnn-onnx-converter"),
        "--input_network",
        str(onnx_path),
        "-d",
        "left_norm",
        f"1,3,{K1_HEIGHT},{K1_WIDTH}",
        "-d",
        "right_norm",
        f"1,3,{K1_HEIGHT},{K1_WIDTH}",
        "--out_node",
        "disparity",
        "-o",
        str(cpp_path),
        "--input_list",
        str(cal_list),
        "--act_bitwidth",
        "8",
        "--weights_bitwidth",
        "8",
        "--act_quantizer_calibration",
        "percentile",
        "--percentile_calibration_value",
        "99.95",
        "--use_per_channel_quantization",
        "--param_quantizer_calibration",
        "sqnr",
        "--algorithms",
        "cle",
        "--quantization_overrides",
        str(ov_path),
    ])

    _run([
        str(converter_python),
        str(qnn_sdk_root / "bin/x86_64-linux-clang/qnn-model-lib-generator"),
        "-c",
        str(cpp_path),
        "-b",
        str(build_dir / f"{graph_name}.bin"),
        "-o",
        str(build_dir / "model_libs"),
        "-t",
        "x86_64-linux-clang",
    ])

    ctx_dir: Path = build_dir / "ctx"
    ctx_dir.mkdir(exist_ok=True)
    _run([
        str(qnn_sdk_root / "bin/x86_64-linux-clang/qnn-context-binary-generator"),
        "--backend",
        str(qnn_sdk_root / "lib/x86_64-linux-clang/libQnnHtp.so"),
        "--model",
        str(build_dir / f"model_libs/x86_64-linux-clang/lib{graph_name}.so"),
        "--binary_file",
        graph_name,
        "--output_dir",
        str(ctx_dir),
        "--config_file",
        str(ext_cfg_path),
    ])

    ctx_src: Path = ctx_dir / f"{graph_name}.bin"
    ctx_out: Path = out_dir / f"{graph_name}.htp_ctx.bin"
    shutil.copy2(ctx_src, ctx_out)

    info_path: Path = out_dir / f"{graph_name}_ctx_info.json"
    _run([
        str(qnn_sdk_root / "bin/x86_64-linux-clang/qnn-context-binary-utility"),
        "--context_binary",
        str(ctx_out),
        "--json_file",
        str(info_path),
    ])
    ginfo = json.loads(info_path.read_text(encoding="utf-8"))["info"]["graphs"][0]["info"]
    meta = ginfo["graphBlobInfo"][0]["info"] if isinstance(ginfo.get("graphBlobInfo"), list) else ginfo
    spill_bytes: int | None = meta.get("spillFillBufferSize")

    # x86 HTP simulator accuracy evaluation on daytime_k1 + stand75 + flicker frames
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)

    def _htpsim_batch(pairs: list[tuple[ndarray, ndarray]], tag: str) -> list[Float32[ndarray, "h w"]]:
        in_dir: Path = build_dir / f"sim_in_{tag}"
        out_sim: Path = build_dir / f"sim_out_{tag}"
        in_dir.mkdir(exist_ok=True)
        rows: list[str] = []
        for idx, (l_rgb, r_rgb) in enumerate(pairs):
            lp: Path = in_dir / f"l_{idx:03d}.raw"
            rp: Path = in_dir / f"r_{idx:03d}.raw"
            np.ascontiguousarray((l_rgb.astype(np.float32) / 255.0 - mean) / std, dtype=np.float32).tofile(lp)
            np.ascontiguousarray((r_rgb.astype(np.float32) / 255.0 - mean) / std, dtype=np.float32).tofile(rp)
            rows.append(f"left_norm:={lp} right_norm:={rp}")
        lst: Path = in_dir / "list.txt"
        lst.write_text("\n".join(rows) + "\n", encoding="utf-8")
        _run([
            str(qnn_sdk_root / "bin/x86_64-linux-clang/qnn-net-run"),
            "--backend",
            str(qnn_sdk_root / "lib/x86_64-linux-clang/libQnnHtp.so"),
            "--retrieve_context",
            str(ctx_out),
            "--input_list",
            str(lst),
            "--output_dir",
            str(out_sim),
        ])
        return [
            np.fromfile(out_sim / f"Result_{idx}/disparity.raw", dtype="<f4").reshape(K1_HEIGHT, K1_WIDTH)
            for idx in range(len(pairs))
        ]

    # Pre-run daytime + stand75 in one batched qnn-net-run invocation (avoids reloading context per frame).
    from zipstereo_train.k1_eval import load_daytime_k1_pairs

    day_pairs = load_daytime_k1_pairs(daytime_img_dir)
    _, s75_pairs = load_k1clip_frames(stand75_clip, STAND75_FRAMES)
    batch_inputs: list[tuple[ndarray, ndarray]] = [day_pairs[f] for f in DAYTIME_FRAMES] + [s75_pairs[f] for f in STAND75_FRAMES]
    batch_outputs: list[Float32[ndarray, "h w"]] = _htpsim_batch(batch_inputs, "eval20")
    cached_by_bytes: dict[bytes, Float32[ndarray, "h w"]] = {
        l_rgb.tobytes()[:256] + r_rgb.tobytes()[:256]: disp for (l_rgb, r_rgb), disp in zip(batch_inputs, batch_outputs, strict=True)
    }

    def _predict_one(l_rgb: ndarray, r_rgb: ndarray) -> Float32[ndarray, "h w"]:
        key: bytes = l_rgb.tobytes()[:256] + r_rgb.tobytes()[:256]
        if key in cached_by_bytes:
            return cached_by_bytes[key]
        return _htpsim_batch([(l_rgb, r_rgb)], "one")[0]

    sim_report, _ = evaluate_k1_suite(
        label=f"{graph_name}_w8a8_htpsim",
        predict_disp_fn=_predict_one,
        predict_seq_fn=lambda seq: _htpsim_batch(seq[:8], "flicker"),
        daytime_img_dir=daytime_img_dir,
        daytime_ref_dir=daytime_ref_dir,
        daytime_vio_cache=daytime_vio_cache,
        stand75_clip=stand75_clip,
        stand75_ref_dir=stand75_ref_dir,
    )

    shutil.rmtree(build_dir, ignore_errors=True)
    return ctx_out, spill_bytes, sim_report
