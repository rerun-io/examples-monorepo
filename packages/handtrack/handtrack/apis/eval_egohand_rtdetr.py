"""Tyro entry point: score EgoHand RT-DETR hand detectors (stock vs fine-tuned) on the frozen RT-DETR hold-out, per dataset.

Every model is the torch module (stock: ``build_egohand_rtdetr``; fine-tuned: the trainer's ``best_ema/`` through
``apis.export_egohand_rtdetr.load_checkpoint``), run in FP32 with TF32 off and decoded by ``train.rtdetr_metrics.query_detections``,
the training validation's decoder. The deployed ONNX is not scored again here: the export refuses a graph that differs from this
module, and posekit's tests load it. The frames are decoded once and every model scores the same images. Writes
``<out_dir>/<model>.json`` (``ModelReport``) and ``<out_dir>/comparison.md``; with ``visuals`` also the Rerun recording
(``eval.rtdetr_visuals``).
"""
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import torch
from jaxtyping import Float32, UInt8
from numpy import ndarray
from serde.json import from_json, to_json
from torch import Tensor
from transformers import RTDetrV2ForObjectDetection

from handtrack.eval.rtdetr_eval import Detections, ImageResult, ModelReport, dataset_report, eval_frames
from handtrack.train.rtdetr_metrics import query_detections, slot_truth


@dataclass(frozen=True, slots=True)
class SampleRule:
    """Frames per held-out episode: ``runs`` runs of ``run_length`` consecutive frames (every camera the training uses)."""

    runs: int
    run_length: int


@dataclass(frozen=True, slots=True)
class Config:
    """Held-out evaluation of one or more detectors."""

    names: tuple[str, ...] = ("stock",)
    """Model names (report file names and table columns); the first is the baseline of the visuals."""
    models: tuple[Path, ...] = (Path("stock"),)
    """Per name: a trainer ``best_ema/`` directory, or ``stock`` for the pinned stock weights."""
    holdout: Path = Path("configs/detector_holdout_rtdetr.json")
    out_dir: Path = field(default_factory=lambda: Path.home() / "egohand-rtdetr-runs" / "eval")
    """Reports; with ``visuals`` also ``rerun/egohand-rtdetr-heldout.rrd``."""
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    sample: dict[str, SampleRule] = field(default_factory=lambda: {"dataforge-gsi-robocap": SampleRule(2, 2), "dataforge-gen-humanego": SampleRule(2, 5)})
    """Per dataset; GSI 468 episodes x 4 frames x 4 cameras, Gen-HumanEgo 147 x 10 x 6: ~7-9k images each."""
    seed: int = 20261205
    max_episodes: int | None = None
    """Smoke runs: only the first episodes of each dataset."""
    threshold: float = 0.5
    """posekit ``EgoHandDetectorConfig.threshold``."""
    batch_size: int = 16
    visuals: bool = False
    """Also write the Rerun recording (needs two models: the first is the baseline)."""

    def __post_init__(self) -> None:
        if len(self.names) != len(self.models) or len(set(self.names)) != len(self.names):
            raise ValueError(f"names {self.names} and models {self.models} must pair up one to one, names unique")


def load_model(path: Path, device: torch.device) -> RTDetrV2ForObjectDetection:
    """The stock detector (``stock``) or a trainer ``best_ema/`` checkpoint, in eval mode on ``device``."""
    from handtrack.apis.export_egohand_rtdetr import load_checkpoint
    from handtrack.models.egohand_rtdetr import build_egohand_rtdetr

    model: RTDetrV2ForObjectDetection = build_egohand_rtdetr() if str(path) == "stock" else load_checkpoint(path)
    return model.to(device).eval()  # pyrefly: ignore[bad-return]


@torch.no_grad()
def detect(models: dict[str, RTDetrV2ForObjectDetection], pixels: Float32[Tensor, "m 3 h w"], batch_size: int) -> dict[str, list[Detections]]:
    """Every model's detections of ``pixels`` (one per query, top 100, normalised xyxy), ``batch_size`` images per forward, moved to the
    host once per model."""
    out: dict[str, list[Detections]] = {}
    for name, model in models.items():
        parts: list[tuple[Tensor, Tensor, Tensor]] = []
        for chunk in pixels.split(batch_size):
            output = model(pixel_values=chunk)
            parts.append(query_detections(output.logits, output.pred_boxes))
        scores, labels, boxes = (torch.cat([part[k] for part in parts]).cpu() for k in range(3))
        out[name] = [Detections(boxes=boxes[i], scores=scores[i], labels=labels[i]) for i in range(pixels.shape[0])]
    return out


def evaluate(config: Config, models: dict[str, RTDetrV2ForObjectDetection], device: torch.device) -> list[ImageResult]:
    """Decode the held-out sample once per dataset and run every model on it."""
    from rerun.catalog import CatalogClient

    from handtrack.apis.train import DetectorHoldout
    from handtrack.data.rtdetr_batches import (
        DETECTOR_CONFIGS,
        DETECTOR_LABELS,
        detector_producer,
        detector_spec,
        frames_curation,
    )

    holdout: DetectorHoldout = from_json(DetectorHoldout, config.holdout.read_text())
    client = CatalogClient(config.catalog_url)
    results: list[ImageResult] = []
    for index, name in enumerate(DETECTOR_LABELS):
        began: float = time.perf_counter()
        dataset = client.get_dataset(name=name)
        rows: list[dict] = dataset.segment_table().select("rerun_segment_id", "rerun_layer_names", "frame_index:start", "frame_index:end").to_arrow_table().to_pylist()
        held: set[str] = set(holdout.segments[name])
        meshed: bool = DETECTOR_LABELS[name] == "coco133_mesh"
        bounds: dict[str, tuple[int, int]] = {r["rerun_segment_id"]: (int(r["frame_index:start"]), int(r["frame_index:end"])) for r in rows
                                              if r["rerun_segment_id"] in held and (not meshed or "hand_mesh" in r["rerun_layer_names"])}
        if config.max_episodes is not None:
            bounds = dict(sorted(bounds.items())[:config.max_episodes])
        rule: SampleRule = config.sample[name]
        frames: dict[str, list[int]] = eval_frames(bounds, holdout.validation.get(name, {}), rule.runs, rule.run_length, config.seed)
        count: int = len(results)
        for images in detector_producer(detector_spec(name, index), frames_curation(dataset, frames), dataset=dataset, device=device,
                                        config=DETECTOR_CONFIGS[name], fetch_block_size=256, chunk=64):
            detections: dict[str, list[Detections]] = detect(models, images.images.float().div_(255.0), config.batch_size)
            targets, visible = images.targets.cpu(), images.visible.cpu()
            hwc: UInt8[ndarray, "m 640 640 3"] = images.images.permute(0, 2, 3, 1).cpu().numpy()
            for i, ((segment, frame), camera) in enumerate(zip(images.keys, images.camera.tolist(), strict=True)):
                jpeg: bytes | None = None
                if config.visuals:
                    jpeg = cv2.imencode(".jpg", cv2.cvtColor(hwc[i], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
                truth_boxes, truth_labels, truth_visible = slot_truth(targets[i], visible[i])
                results.append(ImageResult(dataset=name, segment=segment, frame=frame, camera=camera, truth_boxes=truth_boxes, truth_labels=truth_labels,
                                           visible=truth_visible, detections={m: detections[m][i] for m in models}, jpeg=jpeg))
        print(f"{name}: {len(frames)} episodes, {sum(map(len, frames.values()))} frames, {len(results) - count} images in {time.perf_counter() - began:.0f} s", flush=True)
    return results


def fmt(value: float | None, percent: bool = True) -> str:
    """A table cell: percent with one decimal (or a plain 3-decimal number), "-" for None."""
    if value is None:
        return "-"
    return f"{100 * value:.1f}" if percent else f"{value:.3f}"


def comparison_markdown(reports: list[ModelReport]) -> str:
    """One table per dataset: a row per metric, a column per model."""
    lines: list[str] = [f"# EgoHand RT-DETR held-out comparison\n\nModels: {', '.join(r.model for r in reports)}. Runtime: {reports[0].runtime}. "
                        f"Operating point: score >= {reports[0].threshold}, IoU 0.5. {reports[0].sample}\n"]
    for d, first in enumerate(reports[0].datasets):
        lines.append(f"## {first.dataset}\n\n{first.episodes} episodes, {first.frames} frames, {first.images} images; target hands: "
                     f"{first.truth_vis5_16} with 5-16 visible keypoints, {first.truth_vis17_21} with 17-21.\n")
        lines.append("| metric | " + " | ".join(r.model for r in reports) + " |")
        lines.append("|---|" + "---|" * len(reports))
        rows: list[tuple[str, str, bool]] = [
            ("AP50 (hands >= 5 visible)", "ap50", True), ("AP75", "ap75", True), ("AP50 left / right", "ap50_side", True),
            ("AP75 left / right", "ap75_side", True), ("recall @0.5, 5-16 visible", "recall_vis5_16", True),
            ("recall @0.5, 17-21 visible", "recall_vis17_21", True), ("false positives / image @0.5", "fp_per_image", False),
            ("side accuracy of matched", "side_accuracy", True),
        ]
        for title, key, percent in rows:
            cells: list[str] = []
            for report in reports:
                metrics = report.datasets[d].metrics
                if key.endswith("_side"):
                    tag: str = key.removesuffix("_side")
                    cells.append(f"{fmt(getattr(metrics, tag + '_left'))} / {fmt(getattr(metrics, tag + '_right'))}")
                else:
                    cells.append(fmt(getattr(metrics, key), percent))
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("AP and recall in percent. AP: COCO 101-point, class-agnostic unless a side is named, one detection per query (top 100).")
    return "\n".join(lines) + "\n"


def main(config: Config) -> list[ImageResult]:
    """Score every model on the held-out sample; write the reports, ``comparison.md`` and (``visuals``) the recording."""
    config.out_dir.mkdir(parents=True, exist_ok=True)
    began: float = time.perf_counter()
    device: torch.device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False  # TF32 swaps ranks against the FP32 graph (RECIPE.md, equivalence table)
    torch.backends.cudnn.allow_tf32 = False
    models: dict[str, RTDetrV2ForObjectDetection] = {name: load_model(path, device) for name, path in zip(config.names, config.models, strict=True)}
    results: list[ImageResult] = evaluate(config, models, device)
    rules: str = "; ".join(f"{name}: {rule.runs} runs of {rule.run_length} consecutive frames per held-out episode" for name, rule in config.sample.items())
    sample: str = (f"Sample: {rules}, one run in each equal stretch of the episode at a seeded offset (seed {config.seed}), never on a training-validation "
                   "frame; every camera the training uses; Gen-HumanEgo episodes with the hand_mesh layer.")
    runtime: str = f"torch {torch.__version__} on {torch.cuda.get_device_name(device)}, FP32 (TF32 off)"
    reports: list[ModelReport] = []
    for name, path in zip(config.names, config.models, strict=True):
        report: ModelReport = ModelReport(model=name, source=str(path), runtime=runtime, threshold=config.threshold, holdout=str(config.holdout), sample=sample,
                                          datasets=[dataset_report(results, dataset, name, config.threshold) for dataset in config.sample])
        (config.out_dir / f"{name}.json").write_text(to_json(report))
        reports.append(report)
    (config.out_dir / "comparison.md").write_text(comparison_markdown(reports))
    print(comparison_markdown(reports), flush=True)
    if config.visuals and len(models) >= 2:
        from handtrack.eval.rtdetr_visuals import write_recording

        baseline, candidate = config.names[:2]
        write_recording(results, baseline, candidate, config.threshold, config.out_dir / "rerun" / "egohand-rtdetr-heldout.rrd")
    print(f"done in {time.perf_counter() - began:.0f} s", flush=True)
    return results
