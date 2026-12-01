"""Export DetNet-F alone to ONNX (full frame, dynamic batch; pooled input, batch 1 for the RKNN converter) and check both graphs
against PyTorch on held-out frames.

Held-out frames come from ``sample_heldout``: the detector's frozen holdout episodes, decoded from the catalog as the training stream
decodes them (seeded, so every export draws the same frames). The PyTorch references go out beside the graphs as
``detnet_heldout.parquet``, which ``robocap-live/tools/rknn_convert.py`` scores the RKNN builds against (``data.array_table``).
"""
from dataclasses import dataclass
from pathlib import Path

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
    """Receives the two ``.onnx`` graphs, ``detnet_heldout.parquet`` and ``export_report.json``."""
    opset: int = 17
    threads: int = 8
    """CPU threads for PyTorch and ONNX Runtime."""
    sample_per_dataset: int = 64
    """Held-out frames drawn per dataset (``sample_heldout``, needs the catalog and a GPU)."""
    upright: bool = True
    """Sampled frames are upright (``stream.upright``); False for a model trained on the legacy input."""
    catalog_url: str = ""
    """Catalog for sampling; empty uses handtrack's default."""
    datasets: tuple[str, ...] | None = None
    """Datasets to sample (None: ``detector_eval``'s default list)."""
    holdout: Path | None = None
    """Frozen holdout to sample from (None: ``detector_eval``'s default); read straight from each segment's base ``.rrd`` when set."""
    golden_version: str | None = None
    """Also write this DetNet's PyTorch outputs on the Rust crate's golden frames, ``golden_dir/detnet/<version>/detnet_out_f32.bin``
    (f32 [k, 8]: center l.x, l.y, r.x, r.y, radius l, r, presence logit l, r). The frames (``detnet_pooled_u8.bin``) are the same for
    every version: drawn from these held-out frames only when ``golden_dir`` has none."""
    golden_dir: Path = Path(__file__).resolve().parents[3] / "robocap-live/crates/robocap-live/tests/data/nets"


def sample_heldout(per_dataset: int, upright: bool, catalog_url: str, seed: int = 0, datasets: tuple[str, ...] | None = None,
                   holdout_path: Path | None = None) -> tuple[UInt8[ndarray, "n 120 160"], Int64[ndarray, "n"]]:
    """Draw ``per_dataset`` frames from each dataset's evaluation segments (``detector_eval.eval_segments``), decoded, luma'd and
    letterboxed exactly as the training stream does: the pooled frames and their dataset index. With ``holdout_path`` the frames
    come straight from the segments' base ``.rrd`` files (``rerun_source.rrd_producer``)."""
    import json

    from serde.json import from_json

    from handtrack.apis.detector_eval import DetectorEvalConfig, eval_segments
    from handtrack.apis.train import DetectorHoldout
    from handtrack.data.catalog import CATALOG_URL
    from handtrack.data.rerun_source import nvdec_producer, rrd_producer, source_spec, spanned_frames

    defaults: DetectorEvalConfig = DetectorEvalConfig(names=("x",), weights=(Path(),), out_dir=Path())
    url: str = catalog_url or CATALOG_URL
    holdout: DetectorHoldout = from_json(DetectorHoldout, (holdout_path or defaults.holdout).read_text())
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    pooled: list[ndarray] = []
    labels: list[ndarray] = []
    for index, dataset in enumerate(datasets or defaults.datasets):
        segments: list[str] = eval_segments(dataset, holdout, url, 8, seed)  # a few segments are plenty for an export check
        kept: list[ndarray] = []
        spec = source_spec(dataset, index, upright)
        if holdout_path is not None:
            import rerun as rr

            segments = segments[:8]
            entry = rr.catalog.CatalogClient(url).get_dataset(dataset)
            producer = rrd_producer(spec, segments, spanned_frames(entry, segments, seed), catalog_url=url, device=torch.device("cuda"), threads=2)
        else:
            producer = nvdec_producer(spec, segments, catalog_url=url, device=torch.device("cuda"))
        for samples in producer(seed):
            kept.append(samples.pooled.cpu().numpy())
            if sum(len(k) for k in kept) >= 8 * per_dataset:
                break
        frames: UInt8[ndarray, "m 120 160"] = np.concatenate(kept)
        picked: ndarray = torch.randperm(len(frames), generator=generator)[:per_dataset].numpy()
        pooled.append(frames[np.sort(picked)])
        labels.append(np.full(len(picked), index, dtype=np.int64))
        print(f"{dataset}: {len(picked)} frames from {json.dumps(segments[:2])[:80]}...", flush=True)
    return np.concatenate(pooled), np.concatenate(labels)


def main(config: ExportDetNetConfig) -> DetNetExportReport:
    return export(config, *sample_heldout(config.sample_per_dataset, config.upright, config.catalog_url, datasets=config.datasets, holdout_path=config.holdout))


def export(config: ExportDetNetConfig, pooled: UInt8[ndarray, "n 120 160"], dataset: Int64[ndarray, "n"]) -> DetNetExportReport:
    """Export both graphs on ``pooled`` held-out frames, write the PyTorch references and the report."""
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
    if config.golden_version is not None:
        frames_path: Path = config.golden_dir / "detnet_pooled_u8.bin"
        if not frames_path.exists():
            config.golden_dir.mkdir(parents=True, exist_ok=True)
            pooled[pick_golden((references[2] > 0).all(axis=1), 4)].tofile(frames_path)
        frames: UInt8[ndarray, "k 120 160"] = np.fromfile(frames_path, dtype=np.uint8).reshape(-1, 120, 160)
        version_dir: Path = config.golden_dir / "detnet" / config.golden_version
        version_dir.mkdir(parents=True, exist_ok=True)
        np.concatenate([part.reshape(len(frames), -1) for part in torch_detnet(model, frames)], axis=1).astype("<f4").tofile(version_dir / "detnet_out_f32.bin")
    pooled_feed: Float32[ndarray, "n 1 120 160"] = (pooled.astype(np.float32) / 255.0)[:, None]
    full_feed: Float32[ndarray, "n 1 480 640"] = np.repeat(np.repeat(pooled_feed, 4, axis=2), 4, axis=3)
    graphs: list[GraphRecord] = []
    path: Path = config.out_dir / "detnet_pooled_b1.onnx"
    export_graph(DetNetGraph(model, pooled=True), (torch.from_numpy(pooled_feed[:1]),), path, ["image"], OUTPUTS, False, config.opset)
    graphs.append(check_graph(path, [pooled_feed], list(references), 1, OUTPUTS, config.threads))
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
