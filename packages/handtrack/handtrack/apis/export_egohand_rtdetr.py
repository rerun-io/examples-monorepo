"""Turn a fine-tuned EgoHand RT-DETR checkpoint into a ``hand_detector.onnx`` that posekit's ``EgoHandDetector`` loads.

The checkpoint is the trainer's ``best_ema/`` directory (``save_pretrained`` of the EMA model, plus ``best.json``). Its weights go
into ``build_egohand_rtdetr`` (frozen BatchNorm statistics and the stock graph's eval anchors, which are not in the state dict:
the same module the trainer validated), ``export_egohand_onnx`` writes the stock I/O (``images`` Float32[b, 3, 640, 640] in
[0, 1], ``orig_target_sizes`` Int64[b, 2] as (w, h) -> ``labels``, ``boxes`` xyxy original pixels, ``scores``), and the graph
is checked against the torch model on real frames (posekit's example clips, resized as ``EgoHandDetector`` does). Beside the
ONNX goes ``<name>.json`` (``EgoHandDetectorExport``).

``export_egohand_onnx`` bakes the encoder's sine position embedding in as a constant, as the stock graph has it, so the export
also builds through posekit's ``fp16_trunk`` TensorRT path (``egohand-fast-bf16``).

Use it with ``EgoHandDetectorConfig(weights=<out>)``. Leave ``fp8_calibration`` unset: the stock activation ranges are tied to
the stock weights' hash and posekit refuses them for other weights.
"""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from serde import serde
from serde.json import from_json, to_json
from torch import Tensor
from transformers import RTDetrV2ForObjectDetection

from handtrack.models.egohand_rtdetr import EGOHAND_OUTPUT_NAMES, INPUT_SIZE, build_egohand_rtdetr, export_egohand_onnx, postprocess
from handtrack.train.rtdetr_loop import BestCheckpoint

EXAMPLES: Path = Path(__file__).resolve().parents[3] / "posekit" / "assets" / "examples"
CHECK_CLIPS: tuple[Path, ...] = tuple(
    EXAMPLES / name for name in ("gsi_sewing_left_front.mp4", "gsi_workbench_left_front.mp4", "genhumanego_kettle.mp4", "genhumanego_garlic.mp4")
)
"""posekit's example clips: two GSI and two Gen-HumanEgo ego clips with hands."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class EgoHandDetectorExport:
    """Provenance of an exported detector, written beside it as ``<name>.json``."""

    onnx_sha256: str
    source_checkpoint: str
    """The ``best_ema/`` directory the weights came from."""
    source_step: int | None
    """Training step of that checkpoint (``best.json``); None without one."""
    val_metrics: dict[str, float | None]
    """Validation metrics of that checkpoint (``best.json``); empty without one."""
    opset: int
    frames_checked: int
    max_score_diff: float
    """Largest |ONNX - torch| over every score of the checked frames."""
    max_box_diff_px: float
    """Largest |ONNX - torch| box coordinate, original pixels, over the detections torch scores above 0.05."""
    torch_version: str
    onnxruntime_version: str


@dataclass(frozen=True, slots=True)
class Config:
    """Export one fine-tuned checkpoint to the stock EgoHand detector I/O."""

    checkpoint: Path
    """``best_ema/`` directory: ``config.json`` + ``model.safetensors`` (+ ``best.json``)."""
    output: Path
    """The ONNX to write, e.g. ``.../hand_detector-ft.onnx``; ``.json`` goes beside it."""
    clips: tuple[Path, ...] = CHECK_CLIPS
    """Videos the check frames come from."""
    frames_per_clip: int = 4
    opset: int = 16
    max_score_diff: float = 1e-3
    """Refuse the export when ONNX and torch scores differ by more than this."""
    max_box_diff_px: float = 0.5
    """Refuse the export when a confident box moves by more than this many pixels."""


def check_frames(clips: tuple[Path, ...], frames_per_clip: int) -> tuple[Float32[ndarray, "n 3 640 640"], Int64[ndarray, "n 2"]]:
    """Evenly spaced frames of each clip, PIL-bilinear resized to 640 x 640 like ``EgoHandDetector``, and their (w, h) sizes."""
    from PIL import Image
    from torchcodec.decoders import VideoDecoder

    frames: list[ndarray] = []
    sizes: list[tuple[int, int]] = []
    for clip in clips:
        decoder = VideoDecoder(str(clip))
        for index in np.linspace(0, len(decoder) - 1, frames_per_clip).astype(int).tolist():
            frame: ndarray = decoder[index].permute(1, 2, 0).numpy()
            sizes.append((frame.shape[1], frame.shape[0]))
            frames.append(np.asarray(Image.fromarray(frame).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)))
    return np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32) / 255.0, np.array(sizes, dtype=np.int64)


def load_checkpoint(checkpoint: Path) -> RTDetrV2ForObjectDetection:
    """The trained weights in the module the trainer built and validated (eval mode, stock eval anchors, frozen BatchNorms)."""
    model: RTDetrV2ForObjectDetection = build_egohand_rtdetr()
    trained: RTDetrV2ForObjectDetection = RTDetrV2ForObjectDetection.from_pretrained(checkpoint)
    model.load_state_dict(trained.state_dict())
    return model.eval()


def main(config: Config) -> EgoHandDetectorExport:
    """Export ``config.checkpoint`` to ``config.output``: the graph is written into a staging directory beside it, refused unless its
    outputs and torch's are finite and match on the check frames, and only then moved into place, so a refused export leaves the
    previous one untouched."""
    best_json: Path = config.checkpoint / "best.json"
    best: BestCheckpoint | None = from_json(BestCheckpoint, best_json.read_text()) if best_json.exists() else None
    model: RTDetrV2ForObjectDetection = load_checkpoint(config.checkpoint)
    images, sizes = check_frames(config.clips, config.frames_per_clip)
    with torch.no_grad():
        output = model(pixel_values=torch.from_numpy(images))
        reference: tuple[Int64[Tensor, "n q"], Float32[Tensor, "n q 4"], Float32[Tensor, "n q"]] = postprocess(
            output.logits, output.pred_boxes, torch.from_numpy(sizes))
    config.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.output.parent, prefix=f".{config.output.name}.") as staging:
        staged: Path = Path(staging) / config.output.name
        export_egohand_onnx(model, staged, opset=config.opset)
        session: ort.InferenceSession = ort.InferenceSession(str(staged), providers=["CPUExecutionProvider"])
        onnx_outputs: list[ndarray] = [np.asarray(value) for value in session.run(list(EGOHAND_OUTPUT_NAMES), {"images": images, "orig_target_sizes": sizes})]
        torch_scores: Float32[ndarray, "n q"] = reference[2].numpy()
        if not all(np.isfinite(values).all() for values in (torch_scores, reference[1].numpy(), onnx_outputs[1], onnx_outputs[2])):
            raise ValueError(f"{config.checkpoint}: non-finite scores or boxes (torch or ONNX); {config.output} left as it was")
        confident: Bool[ndarray, "n q"] = torch_scores > 0.05
        if not np.array_equal(onnx_outputs[0][confident], reference[0].numpy()[confident]):
            raise ValueError(f"{config.checkpoint}: ONNX labels differ from torch on the confident detections; {config.output} left as it was")
        score_diff: float = float(np.abs(onnx_outputs[2] - torch_scores).max())
        box_diff: float = float(np.abs(onnx_outputs[1][confident] - reference[1].numpy()[confident]).max(initial=0.0))
        if score_diff > config.max_score_diff or box_diff > config.max_box_diff_px:
            raise ValueError(f"{config.checkpoint}: ONNX differs from torch (score {score_diff:.2e}, box {box_diff:.3f} px); {config.output} left as it was")
        digest: str = hashlib.sha256(staged.read_bytes()).hexdigest()
        report: EgoHandDetectorExport = EgoHandDetectorExport(
            onnx_sha256=digest, source_checkpoint=str(config.checkpoint.resolve()), source_step=best.step if best else None,
            val_metrics=best.metrics if best else {}, opset=config.opset,
            frames_checked=len(images), max_score_diff=score_diff, max_box_diff_px=box_diff, torch_version=torch.__version__,
            onnxruntime_version=ort.__version__,
        )
        staged.with_suffix(".json").write_text(to_json(report) + "\n")
        os.replace(staged, config.output)
        os.replace(staged.with_suffix(".json"), config.output.with_suffix(".json"))
    print(f"{config.output} from {report.source_checkpoint} (step {report.source_step}): sha256 {digest[:16]}; {len(images)} frames, max score diff {score_diff:.2e}, max box diff {box_diff:.4f} px")
    return report
