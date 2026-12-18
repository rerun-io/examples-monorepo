"""Score all models on one pass over the frozen RoboCap evaluation frames."""

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import torch
from jaxtyping import Float32, Int64, UInt8
from numpy import ndarray
from serde import serde
from serde.json import to_json
from simplecv.rerun_log_utils import RerunTyroConfig
from simplecv.video_encoder import VideoCodecChoice, VideoEncoder
from torch import Tensor, nn
from transformers import RTDetrV2ForObjectDetection

from handtrack.data.robocap_rtdetr_loader import CAMERAS, LoaderSettings, VideoDevice, held_out_batches, read_manifest
from handtrack.models.egohand_rtdetr import LEFT, build_egohand_rtdetr
from handtrack.train.rtdetr_metrics import DetectionAccumulator, DetectionMetrics, query_detections, slot_truth


@dataclass(frozen=True, slots=True)
class Config:
    """Use --names stock local hub --models stock /local/best_ema /hub/best_ema to compare runs."""

    catalog_url: str
    """RoboCap-10k catalog."""
    manifest: Path
    """Same frozen subset_manifest.json as training."""
    out_dir: Path
    """Directory for reports, examples and the optimized recording."""
    names: tuple[str, ...] = ("stock",)
    """Distinct file stems and column headings."""
    models: tuple[Path, ...] = (Path("stock"),)
    """Pinned stock model or best_ema directories in the same order."""
    seed: int = 0
    """Must match the training seed to exclude model-selection frames."""
    batch_size: int = 16
    """Camera images per forward pass."""
    video_device: VideoDevice = "cuda"
    """Video decode device."""
    threshold: float = 0.5
    """Operating score for recall, false positives and examples. AP uses the whole curve."""
    examples: int = 12
    """Maximum number of illustrated episodes."""

    def __post_init__(self) -> None:
        if not self.names or len(self.names) != len(self.models) or len(set(self.names)) != len(self.names):
            raise ValueError("Use one unique name per model")
        if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in self.names):
            raise ValueError("Expected simple model names")
        if self.examples < 1 or not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Expected positive examples and a score in [0,1]")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ModelReport:
    """Results for one model on the same held-out camera images."""

    name: str
    """Display name."""
    model: Path
    """Checkpoint path or stock."""
    seed: int
    """Seed defining validation and final evaluation."""
    threshold: float
    """Operating score."""
    metrics: DetectionMetrics
    """COCO AP and operating-point metrics."""


def panel(rgb: UInt8[ndarray, "360 640 3"], title: str, boxes: Float32[Tensor, "n 4"],
          labels: Int64[Tensor, " n"], scores: Float32[Tensor, " n"] | None = None) -> UInt8[ndarray, "408 640 3"]:
    """Label a source-aspect view with normalized xyxy detections."""
    image: UInt8[ndarray, "408 640 3"] = np.full((408, 640, 3), (15, 23, 36), dtype=np.uint8)
    image[48:] = rgb
    cv2.putText(image, title, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 246, 255), 2, cv2.LINE_AA)
    coords = (boxes.clamp(0, 1) * torch.tensor([639, 359, 639, 359])).round().int()
    for i, (x, y, right, bottom) in enumerate(coords.tolist()):
        left: bool = int(labels[i]) == LEFT
        color = (60, 227, 213) if left else (255, 175, 68)
        text = ("L" if left else "R") + (f" {float(scores[i]):.2f}" if scores is not None else "")
        cv2.rectangle(image, (x, y + 48), (right, bottom + 48), color, 3)
        x = min(x, 552)
        y = max(y + 48, 74)
        cv2.rectangle(image, (x, y - 26), (x + (86 if scores is not None else 26), y), color, -1)
        cv2.putText(image, text, (x + 5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (10, 20, 35), 2, cv2.LINE_AA)
    return image


def write_examples(out_dir: Path, examples: dict[str, UInt8[ndarray, "408 w 3"]]) -> None:
    """Encode the same labeled comparisons as a VideoStream and lossless page illustrations."""
    with tempfile.TemporaryDirectory(dir=out_dir) as scratch:
        source = Path(scratch) / "examples.rrd"
        recording = RerunTyroConfig(application_id="RoboCap hand detections", save=source, headless=True).rec_stream
        encoder = VideoEncoder(VideoCodecChoice.H264, fps=1.0)
        recording.log("comparison", rr.VideoStream(codec=rr.VideoCodec.H264), static=True)
        for index, (key, image) in enumerate(examples.items()):
            path = out_dir / f"example-{index:02}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Cannot write {path}")
            recording.set_time("example", sequence=index)
            recording.log("source", rr.AnyValues(frame_key=key))
            for pts, packet in encoder.encode_frame(image):
                recording.set_time("example", sequence=pts)
                recording.log("comparison", rr.VideoStream.from_fields(sample=packet))
        for pts, packet in encoder.flush():
            recording.set_time("example", sequence=pts)
            recording.log("comparison", rr.VideoStream.from_fields(sample=packet))
        recording.flush()
        recording.disconnect()
        subprocess.run(["rerun", "rrd", "optimize", "--output", out_dir / "comparison.rrd", source], check=True)


@torch.inference_mode()
def main(config: Config) -> None:
    held = read_manifest(config.manifest).held_out_segments
    torch.multiprocessing.set_start_method("spawn", force=True)
    # Disable TF32 so stock and fine-tuned FP32 scores match across runs and hardware.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = LoaderSettings(num_workers=0, batch_size=config.batch_size, fetch_block_size=16, video_device=config.video_device, seed=config.seed)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, RTDetrV2ForObjectDetection] = {}
    for name, path in zip(config.names, config.models, strict=True):
        model = build_egohand_rtdetr()
        if path != Path("stock"):
            # The trainer's non-persistent anchors and frozen BN behavior come from the pinned graph.
            trained = RTDetrV2ForObjectDetection.from_pretrained(path, local_files_only=True)
            model.load_state_dict(trained.state_dict())
        nn.Module.to(model, device=torch.device("cuda"))
        models[name] = model.eval()
    accumulators = {name: DetectionAccumulator(score_threshold=config.threshold) for name in models}
    examples: dict[str, UInt8[ndarray, "408 w 3"]] = {}
    shown: set[str] = set()
    for batch in held_out_batches(config.catalog_url, held, settings, final=True):
        pixels = batch.images.to("cuda").float().div_(255.0)
        predictions: dict[str, tuple[Float32[Tensor, "b k"], Int64[Tensor, "b k"], Float32[Tensor, "b k 4"]]] = {}
        for name, model in models.items():
            output = model(pixel_values=pixels)
            scores, labels, boxes = query_detections(output.logits, output.pred_boxes)
            predictions[name] = scores.cpu(), labels.cpu(), boxes.cpu()
        for i, (episode, frame) in enumerate(batch.keys):
            truth = slot_truth(batch.targets[i], batch.visible[i])
            for name, (scores, labels, boxes) in predictions.items():
                accumulators[name].add(boxes[i], scores[i], labels[i], *truth)
            if len(examples) >= config.examples or episode in shown:
                continue
            camera: str = CAMERAS[int(batch.camera[i])]
            rgb = cv2.resize(batch.images[i].movedim(0, -1).numpy(), (640, 360), interpolation=cv2.INTER_AREA)
            panels = [panel(rgb, f"Target   {camera}   #{frame}", truth[0], truth[1])]
            for name, (scores, labels, boxes) in predictions.items():
                keep = scores[i] >= config.threshold
                panels.append(panel(rgb, name, boxes[i, keep], labels[i, keep], scores[i, keep]))
            examples[f"{episode}/{camera}/{frame}"] = np.concatenate(panels, axis=1)
            shown.add(episode)
    lines: list[str] = ["# RoboCap-10k held-out hand detection", ""]
    for name, path in zip(config.names, config.models, strict=True):
        metrics = accumulators[name].summary()
        report = ModelReport(name, path, config.seed, config.threshold, metrics)
        (config.out_dir / f"{name}.json").write_text(to_json(report) + "\n")
        rates = metrics.rates()
        if name == config.names[0]:
            lines.extend([f"{metrics.images} images, score threshold {config.threshold} for operating metrics.", "",
                          "| model | " + " | ".join(rates) + " |", "| --- |" + " ---: |" * len(rates)])
        lines.append(f"| {name} | " + " | ".join(f"{value:.4f}" if value is not None else "—" for value in rates.values()) + " |")
    print("\n".join(lines))
    (config.out_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    write_examples(config.out_dir, examples)
