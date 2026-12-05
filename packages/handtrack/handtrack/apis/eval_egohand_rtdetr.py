"""Tyro entry point: score EgoHand RT-DETR hand detectors (stock vs fine-tuned) on the frozen RT-DETR hold-out, per dataset.

Each model is an ONNX graph with the stock I/O, run through ONNX Runtime CUDA with one shared postprocess (``eval.rtdetr_eval``);
a directory model is a ``save_pretrained`` checkpoint (the trainer's ``best_ema/``) and is exported first by ``apis.export_egohand_rtdetr``.
The frames are decoded once and every model scores the same images. Writes ``<out_dir>/<model>.json`` (``ModelReport``) and
``<out_dir>/comparison.md``; with ``visuals`` also the Rerun recording and the gallery (``eval.rtdetr_visuals``).
"""
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from numpy import ndarray
from serde.json import from_json, to_json
from torch import Tensor

from handtrack.eval.rtdetr_eval import Detections, ImageResult, ModelReport, dataset_report, eval_frames, onnx_detections
from handtrack.models.egohand_rtdetr import EGOHAND_OUTPUT_NAMES, INPUT_SIZE
from handtrack.train.rtdetr_augment import LEFT, RIGHT
from handtrack.train.rtdetr_metrics import cxcywh_to_xyxy

WORK: Path = Path("/mnt/nas/ssd-8tb/scratch/egohand-rtdetr-ft")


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
    """Per name: an ONNX file or a ``save_pretrained`` directory; ``stock`` means the pinned stock ``hand_detector.onnx``."""
    holdout: Path = WORK / "holdout.json"
    out_dir: Path = WORK / "eval"
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    sample: dict[str, SampleRule] = field(default_factory=lambda: {"dataforge-gsi-robocap": SampleRule(2, 2), "dataforge-gen-humanego": SampleRule(2, 5)})
    """Per dataset; GSI 468 episodes x 4 frames x 4 cameras, Gen-HumanEgo 147 x 10 x 6: ~7-9k images each."""
    seed: int = 20261205
    max_episodes: int | None = None
    """Smoke runs: only the first episodes of each dataset."""
    threshold: float = 0.5
    """posekit ``EgoHandDetectorConfig.threshold``."""
    batch_size: int = 8
    visuals: bool = False
    """Also write the Rerun recording and the gallery (needs two models: the first is the baseline)."""
    media_dir: Path = Path("/tmp/fleet-artifacts/egohand-rtdetr-ft/media")

    def __post_init__(self) -> None:
        if len(self.names) != len(self.models) or len(set(self.names)) != len(self.names):
            raise ValueError(f"names {self.names} and models {self.models} must pair up one to one, names unique")


def model_onnx(name: str, path: Path, out_dir: Path) -> Path:
    """The ONNX of ``path``: itself, the stock download, or a ``save_pretrained`` checkpoint exported to ``out_dir/onnx/<name>.onnx`` by
    ``apis.export_egohand_rtdetr`` (the artifact posekit loads; it checks the graph against torch)."""
    from handtrack.models.egohand_rtdetr import stock_detector_onnx

    if str(path) == "stock":
        return stock_detector_onnx()
    if path.suffix == ".onnx":
        return path
    from handtrack.apis.export_egohand_rtdetr import Config as ExportConfig
    from handtrack.apis.export_egohand_rtdetr import main as export_main

    output: Path = out_dir / "onnx" / f"{name}.onnx"
    output.parent.mkdir(parents=True, exist_ok=True)
    export_main(ExportConfig(checkpoint=path, output=output))
    return output


def onnx_session(path: Path) -> ort.InferenceSession:
    """ONNX Runtime CUDA session of ``path`` (CPU fallback)."""
    # A capped arena: the eval shares the GPU with a training run (batch 8 needs ~1.5 GB).
    cuda: dict[str, object] = {"device_id": 0, "arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": 3 * 1024**3}
    return ort.InferenceSession(str(path), providers=[("CUDAExecutionProvider", cuda), "CPUExecutionProvider"])


def run_models(sessions: dict[str, ort.InferenceSession], pixels: Float32[ndarray, "b 3 640 640"], batch_size: int) -> dict[str, list[Detections]]:
    """Every model's detections of ``pixels``, ``batch_size`` images per ONNX call."""
    out: dict[str, list[Detections]] = {name: [] for name in sessions}
    for start in range(0, pixels.shape[0], batch_size):
        chunk: Float32[ndarray, "c 3 640 640"] = np.ascontiguousarray(pixels[start:start + batch_size])
        sizes: Int64[ndarray, "c 2"] = np.full((chunk.shape[0], 2), INPUT_SIZE, dtype=np.int64)
        for name, session in sessions.items():
            labels, boxes, scores = (np.asarray(value) for value in session.run(list(EGOHAND_OUTPUT_NAMES), {"images": chunk, "orig_target_sizes": sizes}))
            out[name].extend(onnx_detections(labels[i].astype(np.int64), boxes[i].astype(np.float32), scores[i].astype(np.float32), INPUT_SIZE)
                             for i in range(chunk.shape[0]))
    return out


def evaluate(config: Config, sessions: dict[str, ort.InferenceSession]) -> list[ImageResult]:
    """Decode the held-out sample once per dataset and run every model on it."""
    from rerun.catalog import CatalogClient

    from handtrack.data.rtdetr_batches import DETECTOR_CONFIGS, DETECTOR_LABELS, DetectorHoldout, detector_producer, detector_spec, frames_curation

    holdout: DetectorHoldout = from_json(DetectorHoldout, config.holdout.read_text())
    client = CatalogClient(config.catalog_url)
    device: torch.device = torch.device("cuda")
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
            pixels: Float32[ndarray, "m 3 640 640"] = images.images.float().div_(255.0).cpu().numpy()
            detections: dict[str, list[Detections]] = run_models(sessions, pixels, config.batch_size)
            target: Bool[Tensor, "m 2"] = torch.isfinite(images.targets).all(-1).cpu()
            targets: Float32[Tensor, "m 2 4"] = images.targets.cpu()
            xyxy: Float32[Tensor, "m 2 4"] = cxcywh_to_xyxy(targets.reshape(-1, 4)).reshape(targets.shape)
            visible: Int64[Tensor, "m 2"] = images.visible.cpu()
            hwc: UInt8[ndarray, "m 640 640 3"] | None = images.images.permute(0, 2, 3, 1).cpu().numpy() if config.visuals else None
            for i, (segment, frame) in enumerate(images.keys):
                jpeg: bytes | None = None
                if hwc is not None:
                    jpeg = cv2.imencode(".jpg", cv2.cvtColor(hwc[i], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
                results.append(ImageResult(dataset=name, segment=segment, frame=frame, camera=int(images.camera[i]), truth_boxes=xyxy[i][target[i]],
                                           truth_labels=torch.tensor([LEFT, RIGHT])[target[i]], visible=visible[i][target[i]],
                                           detections={m: detections[m][i] for m in sessions}, jpeg=jpeg))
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
        rows: list[tuple[str, str, str, bool]] = [
            ("AP50 (all hands >= 5 visible)", "all_hands", "ap50", True), ("AP75 (all hands)", "all_hands", "ap75", True),
            ("AP50 left / right", "all_hands", "ap50_side", True), ("AP75 left / right", "all_hands", "ap75_side", True),
            ("recall @0.5, 5-16 visible", "all_hands", "recall_vis5_16", True), ("recall @0.5, 17-21 visible", "all_hands", "recall_vis17_21", True),
            ("false positives / image @0.5", "all_hands", "fp_per_image", False), ("side accuracy of matched", "all_hands", "side_accuracy", True),
            ("AP50 (whole hands >= 17, 5-16 ignored)", "whole_hands", "ap50", True), ("AP75 (whole hands)", "whole_hands", "ap75", True),
            ("false positives / image (whole hands)", "whole_hands", "fp_per_image", False),
        ]
        for title, group, key, percent in rows:
            cells: list[str] = []
            for report in reports:
                metrics = getattr(report.datasets[d], group)
                if key.endswith("_side"):
                    tag: str = key.removesuffix("_side")
                    cells.append(f"{fmt(getattr(metrics, tag + '_left'))} / {fmt(getattr(metrics, tag + '_right'))}")
                else:
                    cells.append(fmt(getattr(metrics, key), percent))
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
        lines.append("| detections / image @0.5 (0/1/2/3+) | " + " | ".join("/".join(str(v) for v in r.datasets[d].detections_per_image.values()) for r in reports) + " |")
        lines.append("| side accuracy by camera | " + " | ".join(", ".join(f"cam{c} {fmt(v)}" for c, v in r.datasets[d].side_accuracy_by_camera.items()) for r in reports) + " |")
        lines.append(f"| target hands / image (0/1/2/3+) | {'/'.join(str(v) for v in first.truth_per_image.values())} |" + " |" * (len(reports) - 1))
        lines.append("")
    lines.append("AP and recall in percent. AP: COCO 101-point, class-agnostic unless a side is named, one detection per query (top 100).")
    return "\n".join(lines) + "\n"


def main(config: Config) -> list[ImageResult]:
    """Score every model on the held-out sample; write the reports, ``comparison.md`` and (``visuals``) the recording and gallery."""
    config.out_dir.mkdir(parents=True, exist_ok=True)
    began: float = time.perf_counter()
    paths: dict[str, Path] = {name: model_onnx(name, path, config.out_dir) for name, path in zip(config.names, config.models, strict=True)}
    sessions: dict[str, ort.InferenceSession] = {name: onnx_session(path) for name, path in paths.items()}
    results: list[ImageResult] = evaluate(config, sessions)
    rules: str = "; ".join(f"{name}: {rule.runs} runs of {rule.run_length} consecutive frames per held-out episode" for name, rule in config.sample.items())
    sample: str = (f"Sample: {rules}, one run in each equal stretch of the episode at a seeded offset (seed {config.seed}), never on a training-validation "
                   "frame; every camera the training uses; Gen-HumanEgo episodes with the hand_mesh layer.")
    reports: list[ModelReport] = []
    for name, path in paths.items():
        report: ModelReport = ModelReport(model=name, onnx=str(path), onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), runtime=f"onnxruntime {ort.__version__} CUDAExecutionProvider",
                                          threshold=config.threshold, holdout=str(config.holdout), sample=sample,
                                          datasets=[dataset_report(results, dataset, name, config.threshold) for dataset in config.sample])
        (config.out_dir / f"{name}.json").write_text(to_json(report))
        reports.append(report)
    (config.out_dir / "comparison.md").write_text(comparison_markdown(reports))
    for path in [config.out_dir / f"{name}.json" for name in paths] + [config.out_dir / "comparison.md"]:
        path.chmod(0o644)
    print(comparison_markdown(reports), flush=True)
    if config.visuals and len(paths) >= 2:
        from handtrack.eval.rtdetr_visuals import write_gallery, write_recording

        baseline, candidate = list(paths)[:2]
        write_recording(results, baseline, candidate, config.threshold, config.media_dir / "rerun" / "egohand-rtdetr-heldout.rrd")
        write_gallery(results, baseline, candidate, config.threshold, config.media_dir / "gallery")
    print(f"done in {time.perf_counter() - began:.0f} s", flush=True)
    return results
