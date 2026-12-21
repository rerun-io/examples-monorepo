"""Export DetNet-F alone to ONNX (full frame, dynamic batch, for robocap-live's ONNX Runtime; pooled input, batch 1, for the RKNN
converter; pooled input, dynamic batch, for posekit's DetNet hand detector) and check every graph against PyTorch on held-out frames.

Held-out frames come from ``sample_heldout``: the detector's frozen holdout episodes, decoded from the catalog as the training stream
decodes them (seeded, so every export draws the same frames). The PyTorch references go out beside the graphs as
``detnet_heldout.parquet``, which ``robocap-live/tools/rknn_convert.py`` scores the RKNN builds against (``data.array_table``).
"""
import json
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
import torch
from jaxtyping import Float32, Int64, UInt8
from numpy import ndarray
from serde import serde
from serde.json import to_json

from handtrack.data.array_table import write_arrays
from handtrack.models.detnet import DetNetF
from handtrack.models.onnx_graphs import DetNetGraph, GraphRecord, check_graph, export_graph, pick_golden, read_checked_state, torch_detnet
from handtrack.train.safetensors_checkpoint import file_sha256, load_model

OUTPUTS: list[str] = ["center", "radius", "presence_logit"]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class DetNetExportReport:
    weights: str
    weights_sha256: str
    torch_version: str
    onnxruntime_version: str
    opset: int
    graphs: list[GraphRecord]


@dataclass(frozen=True, slots=True)
class ExportDetNetConfig:
    """Export one DetNet-F weights file: ``*.weights.pt`` with its ``.sha256`` sidecar, or a ``model.safetensors``."""

    weights: Path
    out_dir: Path
    """Receives the three ``.onnx`` graphs, ``detnet_heldout.parquet``, ``export_report.json`` and (with calibration frames) ``detnet_calibration.rrd``."""
    opset: int = 17
    threads: int = 8
    """CPU threads for PyTorch and ONNX Runtime."""
    sample_per_dataset: int = 64
    """Held-out frames drawn per dataset (``sample_heldout``, needs the catalog and a GPU)."""
    catalog_url: str = ""
    """Catalog for sampling; empty uses handtrack's default."""
    datasets: tuple[str, ...] | None = None
    """Datasets to sample (None: ``detector_eval``'s default list)."""
    holdout: Path | None = None
    """Frozen holdout to sample from (None: ``detector_eval``'s default)."""
    write_golden: bool = False
    """Also write this DetNet's PyTorch outputs on the Rust crate's golden frames, ``golden_dir/detnet_out_f32.bin`` (f32 [k, 8]: center
    l.x, l.y, r.x, r.y, radius l, r, presence logit l, r), replacing the deployed DetNet's. The frames (``detnet_pooled_u8.bin``) stay
    fixed: drawn from these held-out frames only when ``golden_dir`` has none."""
    golden_dir: Path = Path(__file__).resolve().parents[3] / "robocap-live/crates/robocap-live/tests/data/nets"
    calibration_per_dataset: int = 512
    """Training frames per calibration dataset whose Conv input ranges go into ``detnet_calibration.rrd`` (the INT8 engine's static
    scales, read by posekit's DetNet detector through trtkit); 0 writes no record."""
    calibration_datasets: tuple[str, ...] = ("dataforge.full.gsi-robocap", "dataforge.full.gen-humanego")
    """Datasets the calibration frames come from: their training segments, never the holdout."""
    calibration_segments: Path | None = None
    """JSON ``{dataset: [segment ids]}``: calibrate on these training segments (each checked against the holdout) instead of 12 drawn
    at random, e.g. for a catalog that holds only part of a dataset."""
    calibration_percentile: float = 99.99
    """Percentile of ``|input|`` that sets each Conv's INT8 input scale."""


def sample_heldout(per_dataset: int, catalog_url: str, seed: int = 0, datasets: tuple[str, ...] | None = None,
                   holdout_path: Path | None = None) -> tuple[UInt8[ndarray, "n 120 160"], Int64[ndarray, "n"]]:
    """Draw ``per_dataset`` frames from each dataset's evaluation segments (``detector_eval.eval_segments``), decoded and turned into
    DetNet's input exactly as the training stream does: the pooled frames and their dataset index."""
    return sample_frames(per_dataset, catalog_url, "heldout", seed, datasets, holdout_path)


def sample_frames(per_dataset: int, catalog_url: str, split: Literal["heldout", "train"], seed: int = 0, datasets: tuple[str, ...] | None = None,
                  holdout_path: Path | None = None, chosen: dict[str, list[str]] | None = None) -> tuple[UInt8[ndarray, "n 120 160"], Int64[ndarray, "n"]]:
    """``per_dataset`` pooled DetNet inputs from each dataset's held-out (``detector_eval.eval_segments``) or training
    (``train.training_segments``; ``chosen`` ones, if given, which must be training segments) segments, through the NVDEC producer
    (``detnet_pooled``), with their dataset index."""
    import random

    import rerun as rr
    from serde.json import from_json

    from handtrack.apis.detector_eval import DetectorEvalConfig, eval_segments
    from handtrack.apis.train import DetectorHoldout, training_segments
    from handtrack.data.catalog import CATALOG_URL
    from handtrack.data.rerun_source import nvdec_producer, source_spec

    defaults: DetectorEvalConfig = DetectorEvalConfig(names=("x",), weights=(Path(),), out_dir=Path())
    url: str = catalog_url or CATALOG_URL
    holdout: DetectorHoldout = from_json(DetectorHoldout, (holdout_path or defaults.holdout).read_text())
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    pooled: list[ndarray] = []
    labels: list[ndarray] = []
    client = rr.catalog.CatalogClient(url)
    for index, dataset in enumerate(datasets or defaults.datasets):
        entry = client.get_dataset(dataset)
        # A few segments are plenty for an export check; calibration spreads over a dozen training segments.
        segments: list[str]
        if split == "heldout":
            segments = eval_segments(dataset, holdout, url, 8, seed)
        else:
            training: list[str] = training_segments(entry, dataset, holdout)
            segments = sorted(chosen[dataset]) if chosen is not None else sorted(random.Random(seed + index).sample(training, 12))
            if not set(segments) <= set(training):
                raise ValueError(f"{dataset}: calibration segments outside its training split: {sorted(set(segments) - set(training))[:3]}")
        kept: list[ndarray] = []
        # 256-sample fetch blocks: six camera threads decoding 1024-sample blocks of 1080p frames filled a 32 GB card.
        producer = nvdec_producer(source_spec(dataset, index), segments, dataset=entry, device=torch.device("cuda"), fetch_block_size=256)
        stream = producer(seed)
        for samples in stream:
            kept.append(samples.pooled.cpu().numpy())
            if sum(len(k) for k in kept) >= 8 * per_dataset:
                break
        if isinstance(stream, Generator):
            stream.close()  # frees the producer's decoded blocks before the next dataset
        frames: UInt8[ndarray, "m 120 160"] = np.concatenate(kept)
        picked: ndarray = torch.randperm(len(frames), generator=generator)[:per_dataset].numpy()
        pooled.append(frames[np.sort(picked)])
        labels.append(np.full(len(picked), index, dtype=np.int64))
        print(f"{dataset} ({split}): {len(picked)} frames from {json.dumps(segments[:2])[:80]}...", flush=True)
    return np.concatenate(pooled), np.concatenate(labels)


def main(config: ExportDetNetConfig) -> DetNetExportReport:
    calibration: UInt8[ndarray, "c 120 160"] | None = None
    if config.calibration_per_dataset:
        chosen: dict[str, list[str]] | None = None if config.calibration_segments is None else json.loads(config.calibration_segments.read_text())
        calibration = sample_frames(config.calibration_per_dataset, config.catalog_url, "train", datasets=config.calibration_datasets,
                                    holdout_path=config.holdout, chosen=chosen)[0]
    return export(config, *sample_heldout(config.sample_per_dataset, config.catalog_url, datasets=config.datasets, holdout_path=config.holdout),
                  calibration=calibration)


def export(config: ExportDetNetConfig, pooled: UInt8[ndarray, "n 120 160"], dataset: Int64[ndarray, "n"],
           calibration: UInt8[ndarray, "c 120 160"] | None = None) -> DetNetExportReport:
    """Export the graphs on ``pooled`` held-out frames, write the PyTorch references and the report; with ``calibration`` (training
    frames), also ``detnet_calibration.rrd``: the Conv input ranges of ``detnet_pooled.onnx`` for its INT8 engine."""
    torch.set_num_threads(config.threads)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    model: DetNetF = DetNetF()
    sha256: str
    if config.weights.suffix == ".safetensors":
        load_model(config.weights, model)
        sha256 = file_sha256(config.weights)
    else:
        state, sha256 = read_checked_state(config.weights)
        model.load_state_dict(state)
    model = model.eval()
    references: tuple[Float32[ndarray, "n 2 2"], Float32[ndarray, "n 2"], Float32[ndarray, "n 2"]] = torch_detnet(model, pooled)
    write_arrays(config.out_dir / "detnet_heldout.parquet", {"pooled_u8": pooled, "dataset": dataset, **dict(zip(OUTPUTS, references, strict=True))})
    if config.write_golden:
        frames_path: Path = config.golden_dir / "detnet_pooled_u8.bin"
        if not frames_path.exists():
            config.golden_dir.mkdir(parents=True, exist_ok=True)
            pooled[pick_golden((references[2] > 0).all(axis=1), 4)].tofile(frames_path)
        frames: UInt8[ndarray, "k 120 160"] = np.fromfile(frames_path, dtype=np.uint8).reshape(-1, 120, 160)
        np.concatenate([part.reshape(len(frames), -1) for part in torch_detnet(model, frames)], axis=1).astype("<f4").tofile(config.golden_dir / "detnet_out_f32.bin")
    pooled_feed: Float32[ndarray, "n 1 120 160"] = (pooled.astype(np.float32) / 255.0)[:, None]
    full_feed: Float32[ndarray, "n 1 480 640"] = np.repeat(np.repeat(pooled_feed, 4, axis=2), 4, axis=3)
    graphs: list[GraphRecord] = []
    path: Path = config.out_dir / "detnet_pooled_b1.onnx"
    export_graph(DetNetGraph(model, pooled=True), (torch.from_numpy(pooled_feed[:1]),), path, ["image"], OUTPUTS, False, config.opset)
    graphs.append(check_graph(path, [pooled_feed], list(references), 1, OUTPUTS, config.threads))
    path = config.out_dir / "detnet_pooled.onnx"
    export_graph(DetNetGraph(model, pooled=True), (torch.from_numpy(pooled_feed[:2]),), path, ["image"], OUTPUTS, True, config.opset)
    graphs.append(check_graph(path, [pooled_feed], list(references), None, OUTPUTS, config.threads))
    if calibration is not None:
        write_calibration(path, calibration, config.calibration_percentile, config.out_dir / "detnet_calibration.rrd")
    path = config.out_dir / "detnet_full.onnx"
    export_graph(DetNetGraph(model, pooled=False), (torch.from_numpy(full_feed[:2]),), path, ["image"], OUTPUTS, True, config.opset)
    graphs.append(check_graph(path, [full_feed], list(references), None, OUTPUTS, config.threads))
    report: DetNetExportReport = DetNetExportReport(str(config.weights), sha256, torch.__version__, ort.__version__, config.opset, graphs)
    (config.out_dir / "export_report.json").write_text(to_json(report) + "\n")
    for record in graphs:
        print(record.file, record.sha256[:8], record.inputs, "->", record.outputs)
        for check in record.checks:
            print(f"  {check.name:15s} max|ort - torch| = {check.max_abs_diff:.3g} (max |torch| {check.max_abs_value:.3g}) over {record.checked_samples}")
    return report


CALIBRATION_MODEL: str = "detnet-f"
"""Model name of DetNet-F's calibration record (``trtkit.calibration_rrd``)."""


def write_calibration(onnx_path: Path, frames: UInt8[ndarray, "c 120 160"], percentile: float, record: Path) -> None:
    """The Conv input ranges of ``onnx_path`` over ``frames`` (pooled DetNet inputs), as a calibration record keyed to the graph's bytes."""
    from trtkit.calibration_rrd import CalibrationRecording, write_calibration_rrd
    from trtkit.onnx_calibration import conv_input_amax
    from trtkit.trt_builder import onnx_content_hash

    feeds: list[dict[str, ndarray]] = [{"image": (frames[start : start + 64].astype(np.float32) / 255.0)[:, None]} for start in range(0, len(frames), 64)]
    ranges: dict[str, float] = conv_input_amax(onnx_path, feeds, percentile)
    properties: dict[str, str | int | float] = {"model": CALIBRATION_MODEL, "source_sha256": onnx_content_hash(onnx_path), "frames": len(frames),
                                                "percentile": percentile}
    write_calibration_rrd(record, CalibrationRecording(properties, {"/ranges/input_amax": {"module": list(ranges), "amax": list(ranges.values())}}))
