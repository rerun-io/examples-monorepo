"""Real-data accuracy gate of the distilled-student fast path against the ViT-L production baseline.

Runs the student through the production TensorRT predictor on the fixed DEV frames (ARKitScenes Training captures with
CA-1M laser ground truth) and applies the overnight budget gate (promptda-10x DECISIONS 4 and 18): AbsRel and RMSE at most
5 % worse, delta1 at most 5 % lower than the ViT-L baseline on the same frames, and agreement with the ViT-L output at
least twice as close as the upsampled ARKit prompt's. Every number is computed here on the same frames, from the set
and the cached baseline predictions; nothing is read from a results file.

Assets (skip with the asset's name when absent):
- ``PROMPTDA_STUDENT_CKPT``: upstream-format ViT-S student checkpoint (default: the promptda-10x winner copy on the NAS).
- ``PROMPTDA_STUDENT_HW``: network size ``HxW`` the student runs at (default: the winner's).
- ``PROMPTDA_STUDENT_PRECISION`` (``fp16`` default, or ``fp8``; anything else fails) and, for fp8,
  ``PROMPTDA_STUDENT_CALIBRATION``: the calibration recording (``tools/promptda_calibrate.py``) of the same checkpoint
  and size.
- ``PROMPTDA_DEV_SET`` / ``PROMPTDA_DEV_BASELINE``: the DEV set .rrd and the ViT-L TRT fp16 predictions on it.
"""

import os
from pathlib import Path
from typing import get_args

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("tensorrt", reason="TensorRT bindings live in the CUDA envs")

# Golden tier: stored laser ground truth and stored baseline predictions with accuracy bounds (AGENTS.md, Testing).
pytestmark = [pytest.mark.golden, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

_WORK_DIR: Path = Path("/mnt/nas/ssd-8tb/scratch/promptda-10x")
STUDENT_CKPT: Path = Path(os.environ.get("PROMPTDA_STUDENT_CKPT", _WORK_DIR / "winner/student_024411.ckpt"))
STUDENT_HW: tuple[int, int] = tuple(int(side) for side in os.environ.get("PROMPTDA_STUDENT_HW", "336x448").split("x"))  # type: ignore[assignment]
STUDENT_PRECISION: str = os.environ.get("PROMPTDA_STUDENT_PRECISION", "fp16")
STUDENT_CALIBRATION: Path | None = Path(os.environ["PROMPTDA_STUDENT_CALIBRATION"]) if "PROMPTDA_STUDENT_CALIBRATION" in os.environ else None
DEV_SET: Path = Path(os.environ.get("PROMPTDA_DEV_SET", _WORK_DIR / "lanes/eval/sets/dev_set.rrd"))
DEV_BASELINE: Path = Path(os.environ.get("PROMPTDA_DEV_BASELINE", _WORK_DIR / "lanes/eval/cache/dev_set.baseline-vitl-fp16-trt.pred.rrd"))
GT_HW: tuple[int, int] = (384, 512)


def _decode(column: object, row: int, flags: int) -> np.ndarray:
    """Decode the encoded image stored in ``column[row]``."""
    image: np.ndarray | None = cv2.imdecode(np.asarray(column[row].values[0].values, dtype=np.uint8), flags)  # type: ignore[index]
    if image is None:
        raise ValueError(f"undecodable image in row {row}")
    return image


def _load_dev_set(path: Path) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """(frame, RGB 1440x1920x3 uint8 landscape, prompt 192x256 metres, GT 384x512 metres) per DEV frame."""
    from rerun.chunk import RrdReader

    rgb: dict[int, np.ndarray] = {}
    prompt: dict[int, np.ndarray] = {}
    gt: dict[int, np.ndarray] = {}
    for chunk in RrdReader(path).stream():
        if chunk.is_static:
            continue
        batch = chunk.to_record_batch()
        frames: list[int] = batch.column("frame").to_pylist()
        entity: str = str(chunk.entity_path)
        if entity == "/rgb":
            for row, frame in enumerate(frames):
                rgb[frame] = cv2.cvtColor(_decode(batch.column("EncodedImage:blob"), row, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        elif entity in ("/prompt", "/gt/pinhole/depth"):
            meters: list[list[float]] = batch.column("EncodedDepthImage:meter").to_pylist()
            target: dict[int, np.ndarray] = prompt if entity == "/prompt" else gt
            for row, frame in enumerate(frames):
                depth: np.ndarray = _decode(batch.column("EncodedDepthImage:blob"), row, cv2.IMREAD_UNCHANGED)
                target[frame] = depth.astype(np.float32) / np.float32(meters[row][0])
    return [(frame, rgb[frame], prompt[frame], gt[frame]) for frame in sorted(gt)]


def _load_predictions(path: Path) -> dict[int, np.ndarray]:
    from rerun.chunk import RrdReader

    predictions: dict[int, np.ndarray] = {}
    for chunk in RrdReader(path).stream():
        if chunk.is_static or str(chunk.entity_path) != "/pred":
            continue
        batch = chunk.to_record_batch()
        formats = batch.column("DepthImage:format").to_pylist()
        for row, frame in enumerate(batch.column("frame").to_pylist()):
            buffer: np.ndarray = np.asarray(batch.column("DepthImage:buffer")[row].values[0].values, dtype=np.uint8)
            predictions[frame] = buffer.view(np.float32).reshape(formats[row][0]["height"], formats[row][0]["width"])
    return predictions


def _to_gt_grid(depth_b1hw: torch.Tensor) -> np.ndarray:
    """Bilinear (align_corners=False, no antialias) resize to the GT grid: the harness's and production's upsample."""
    return F.interpolate(depth_b1hw.float(), size=GT_HW, mode="bilinear", align_corners=False)[:, 0].cpu().numpy()


def _metrics(predictions: list[np.ndarray], gts: list[np.ndarray], baselines: list[np.ndarray]) -> dict[str, float]:
    """Per-frame AbsRel / RMSE / delta1 on valid GT (0.1-10 m) and AbsRel vs the baseline, then the mean over frames."""
    rows: list[tuple[float, float, float, float]] = []
    for pred, gt, base in zip(predictions, gts, baselines, strict=True):
        valid = (gt > 0.1) & (gt < 10.0)
        p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
        ratio = np.maximum(np.maximum(p, 1e-6) / g, g / np.maximum(p, 1e-6))
        base_valid = (base > 0.1) & (base < 10.0)
        b = base[base_valid].astype(np.float64)
        rows.append(
            (
                float(np.mean(np.abs(p - g) / g)),
                float(np.sqrt(np.mean((p - g) ** 2))),
                float(np.mean(ratio < 1.25)),
                float(np.mean(np.abs(pred[base_valid] - b) / b)),
            )
        )
    absrel, rmse, delta1, vs_baseline = np.mean(np.asarray(rows), axis=0)
    return {"absrel": float(absrel), "rmse": float(rmse), "delta1": float(delta1), "absrel_vs_baseline": float(vs_baseline)}


def test_distilled_student_fast_path_stays_within_the_gate_on_dev() -> None:
    """Student TRT engine at its network size vs the ViT-L baseline and the prompt floor, all on the same DEV frames."""
    from monopriors.models.depth_completion.prompt_da import EnginePrecision

    if STUDENT_PRECISION not in get_args(EnginePrecision):
        pytest.fail(f"PROMPTDA_STUDENT_PRECISION={STUDENT_PRECISION!r} is not one of {get_args(EnginePrecision)}")
    precision: EnginePrecision = "fp8" if STUDENT_PRECISION == "fp8" else "fp16"
    for asset, name in ((STUDENT_CKPT, "PROMPTDA_STUDENT_CKPT"), (DEV_SET, "PROMPTDA_DEV_SET"), (DEV_BASELINE, "PROMPTDA_DEV_BASELINE")):
        if not asset.is_file():
            pytest.skip(f"asset missing: {name}={asset}")
    if STUDENT_PRECISION == "fp8" and (STUDENT_CALIBRATION is None or not STUDENT_CALIBRATION.is_file()):
        pytest.skip(f"asset missing: PROMPTDA_STUDENT_CALIBRATION={STUDENT_CALIBRATION}")
    from monopriors.models.depth_completion.base_completion_depth import preprocess_completion_batch

    from rerun_prompt_da.trt_predictor import PromptDATrtPredictor

    frames = _load_dev_set(DEV_SET)
    baseline_by_frame: dict[int, np.ndarray] = _load_predictions(DEV_BASELINE)
    predictor = PromptDATrtPredictor(
        model_type="small",
        image_hw=STUDENT_HW,
        batch_size=8,
        checkpoint_path=STUDENT_CKPT,
        precision=precision,
        calibration_path=STUDENT_CALIBRATION,
    )

    student: list[np.ndarray] = []
    floor: list[np.ndarray] = []
    for start in range(0, len(frames), 8):
        chunk = frames[start : start + 8]
        rgb = torch.from_numpy(np.stack([frame[1] for frame in chunk])).cuda()
        prompt = torch.from_numpy(np.stack([frame[2] for frame in chunk])).cuda()
        image_b3hw, prompt_b1hw = preprocess_completion_batch(rgb, prompt, predictor.image_hw)
        with torch.inference_mode():
            depth_b1hw = predictor.runtime({"image": image_b3hw, "prompt_depth": prompt_b1hw})["depth"]
        student.extend(_to_gt_grid(depth_b1hw))
        floor.extend(_to_gt_grid(prompt_b1hw))

    gts = [frame[3] for frame in frames]
    baselines = [baseline_by_frame[frame[0]] for frame in frames]
    fast = _metrics(student, gts, baselines)
    reference = _metrics(baselines, gts, baselines)
    prompt_floor = _metrics(floor, gts, baselines)
    report = f"student {STUDENT_PRECISION} {STUDENT_HW} {fast} | ViT-L {reference} | prompt floor {prompt_floor}"
    print(report)

    assert len(frames) >= 50, report
    assert fast["absrel"] <= 1.05 * reference["absrel"], report
    assert fast["rmse"] <= 1.05 * reference["rmse"], report
    assert fast["delta1"] >= 0.95 * reference["delta1"], report
    assert fast["absrel_vs_baseline"] <= 0.5 * prompt_floor["absrel_vs_baseline"], report
