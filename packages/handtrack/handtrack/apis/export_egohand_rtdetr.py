"""Turn a fine-tuned EgoHand RT-DETR checkpoint into a ``hand_detector.onnx`` that posekit's ``EgoHandDetector`` loads.

The checkpoint is the trainer's ``best_ema/`` directory (``save_pretrained`` of the EMA model, plus ``best.json``). Its weights go
into ``build_egohand_rtdetr`` (frozen BatchNorm statistics and the stock graph's eval anchors, which are not in the state dict:
the same module the trainer validated), ``export_egohand_onnx`` writes the stock I/O (``images`` Float32[b, 3, 640, 640] in
[0, 1], ``orig_target_sizes`` Int64[b, 2] as (w, h) -> ``labels``, ``boxes`` xyxy original pixels, ``scores``), and the graph
is checked against the torch model on real frames (posekit's example clips, resized as ``EgoHandDetector`` does). Beside the
ONNX go ``<name>.onnx.sha256`` and ``<name>.json`` (``EgoHandDetectorExport``).

The encoder's sine position embedding is baked in as a constant first (``bake_position_embedding``), as the stock graph has it:
transformers computes it from the feature map's shape, and that float subgraph inside the convolutional trunk breaks
trtkit's ``fp16_trunk`` rewrite (posekit ``fp16_trunk=True``, the ``egohand-fast-bf16`` stack: TensorRT refuses a Half + Float
Add in the AIFI attention).

Use it with ``EgoHandDetectorConfig(weights=<out>)``. Leave ``fp8_calibration`` unset: the stock activation ranges are tied to
the stock weights' hash and posekit refuses them for other weights.
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from serde import serde
from serde.json import from_json, to_json
from torch import Tensor, nn
from transformers import RTDetrV2ForObjectDetection

from handtrack.data.detector_boxes import DetectorLabelConfig
from handtrack.models.egohand_rtdetr import INPUT_SIZE, build_egohand_rtdetr, export_egohand_onnx, postprocess

EXAMPLES: Path = Path(__file__).resolve().parents[3] / "posekit" / "assets" / "examples"
"""posekit's example clips: two GSI and two Gen-HumanEgo ego clips with hands."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class BestCheckpoint:
    """``best_ema/best.json`` as ``RTDetrTrainer.export_best`` writes it."""

    step: int
    metrics: dict[str, float | None]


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
    min_visible_keypoints: int
    """Label rule of the training boxes: a hand got a box with at least this many visible keypoints."""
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
    """The ONNX to write, e.g. ``.../hand_detector-ft.onnx``; ``.onnx.sha256`` and ``.json`` go beside it."""
    min_visible_keypoints: int = DetectorLabelConfig().min_visible_keypoints
    """Label rule the checkpoint was trained with (recorded, not used)."""
    clips: tuple[Path, ...] = field(default_factory=lambda: tuple(EXAMPLES / name for name in (
        "gsi_sewing_left_front.mp4", "gsi_workbench_left_front.mp4", "genhumanego_kettle.mp4", "genhumanego_garlic.mp4")))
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
            frames.append(np.asarray(Image.fromarray(frame).resize((640, 640), Image.Resampling.BILINEAR)))
    return np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32) / 255.0, np.array(sizes, dtype=np.int64)


class FixedPositionEmbedding(nn.Module):
    """The AIFI sine position embedding for one fixed feature map, stored as a buffer (an initializer once exported)."""

    def __init__(self, table: Float32[Tensor, "1 hw c"]) -> None:
        super().__init__()
        self.table: Tensor
        self.register_buffer("table", table)

    def forward(self, width: int | Tensor, height: int | Tensor, device: torch.device, dtype: torch.dtype) -> Tensor:
        """The table in ``dtype``; ``width`` and ``height`` arrive as tensors under ONNX tracing."""
        del width, height, device  # fixed by construction: the 640 x 640 input's feature map
        return self.table.to(dtype)


def bake_position_embedding(model: RTDetrV2ForObjectDetection) -> None:
    """Replace each AIFI layer's computed position embedding by its table for the 640 x 640 input (in place, same values)."""
    for level, aifi in zip(model.config.encode_proj_layers, model.model.encoder.aifi, strict=True):
        side: int = INPUT_SIZE // model.config.feat_strides[level]
        table: Float32[Tensor, "1 hw c"] = aifi.position_embedding(width=side, height=side, device=torch.device("cpu"), dtype=torch.float32)
        aifi.position_embedding = FixedPositionEmbedding(table)


def load_checkpoint(checkpoint: Path) -> RTDetrV2ForObjectDetection:
    """The trained weights in the module the trainer built and validated (eval mode, stock eval anchors, frozen BatchNorms)."""
    model: RTDetrV2ForObjectDetection = build_egohand_rtdetr()
    trained: RTDetrV2ForObjectDetection = RTDetrV2ForObjectDetection.from_pretrained(checkpoint)
    model.load_state_dict(trained.state_dict())
    return model.eval()


def main(config: Config) -> EgoHandDetectorExport:
    best_json: Path = config.checkpoint / "best.json"
    best: BestCheckpoint | None = from_json(BestCheckpoint, best_json.read_text()) if best_json.exists() else None
    model: RTDetrV2ForObjectDetection = load_checkpoint(config.checkpoint)
    bake_position_embedding(model)
    export_egohand_onnx(model, config.output, opset=config.opset)

    frames: tuple[Float32[ndarray, "n 3 640 640"], Int64[ndarray, "n 2"]] = check_frames(config.clips, config.frames_per_clip)
    images: Float32[ndarray, "n 3 640 640"] = frames[0]
    sizes: Int64[ndarray, "n 2"] = frames[1]
    with torch.no_grad():
        output = model(pixel_values=torch.from_numpy(images))
        reference: tuple[Int64[Tensor, "n q"], Float32[Tensor, "n q 4"], Float32[Tensor, "n q"]] = postprocess(
            output.logits, output.pred_boxes, torch.from_numpy(sizes))
    session: ort.InferenceSession = ort.InferenceSession(str(config.output), providers=["CPUExecutionProvider"])
    onnx_outputs: list[ndarray] = [np.asarray(value) for value in session.run(["labels", "boxes", "scores"], {"images": images, "orig_target_sizes": sizes})]
    torch_scores: Float32[ndarray, "n q"] = reference[2].numpy()
    confident: Bool[ndarray, "n q"] = torch_scores > 0.05
    if not np.array_equal(onnx_outputs[0][confident], reference[0].numpy()[confident]):
        raise ValueError(f"{config.output}: ONNX labels differ from torch on the confident detections")
    score_diff: float = float(np.abs(onnx_outputs[2] - torch_scores).max())
    box_diff: float = float(np.abs(onnx_outputs[1][confident] - reference[1].numpy()[confident]).max(initial=0.0))
    if score_diff > config.max_score_diff or box_diff > config.max_box_diff_px:
        raise ValueError(f"{config.output}: ONNX differs from torch (score {score_diff:.2e}, box {box_diff:.3f} px)")

    digest: str = hashlib.sha256(config.output.read_bytes()).hexdigest()
    Path(f"{config.output}.sha256").write_text(digest + "\n")
    report: EgoHandDetectorExport = EgoHandDetectorExport(
        onnx_sha256=digest, source_checkpoint=str(config.checkpoint.resolve()), source_step=best.step if best else None,
        val_metrics=best.metrics if best else {}, min_visible_keypoints=config.min_visible_keypoints, opset=config.opset,
        frames_checked=len(images), max_score_diff=score_diff, max_box_diff_px=box_diff, torch_version=torch.__version__,
        onnxruntime_version=ort.__version__,
    )
    config.output.with_suffix(".json").write_text(to_json(report) + "\n")
    print(f"{config.output} from {report.source_checkpoint} (step {report.source_step}): sha256 {digest[:16]}; {len(images)} frames, max score diff {score_diff:.2e}, max box diff {box_diff:.4f} px")
    return report
