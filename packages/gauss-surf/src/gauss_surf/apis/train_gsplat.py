"""CLI orchestration for batched Triton gsplat training and Rust SOG v2 publication."""

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gsplat
import numpy as np
import torch

from gauss_surf.catalog import DEFAULT_CATALOG_URL, DEFAULT_DATASET_NAME, SegmentReader
from gauss_surf.contracts import (
    LAYERS,
    PROMPTDA_LAYER,
    SPLAT_DEPTH_LAYER,
    SPLAT_LAYER,
    SPLAT_TRIAGE_LAYER,
    ULTRAWIDE_DEPTH_LAYER,
    ULTRAWIDE_NORMALS_LAYER,
)
from gauss_surf.train_gsplat.cache import load_gpu_cache
from gauss_surf.train_gsplat.core import MetricTrainingConstants, TrainingResult, metric_training_constants
from gauss_surf.train_gsplat.evaluation import evaluate_holdout
from gauss_surf.train_gsplat.metadata import MetadataStats, metadata_files_complete, prepare_training_metadata
from gauss_surf.train_gsplat.rust_publish import PublishStats, publish_via_rust
from gauss_surf.train_gsplat.trainer import QualityPreset, TrainConfig, resolve_learning_rates, train


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for direct metric-world gsplat training."""

    video_id: str
    """Catalog segment identifier."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """Existing Rerun catalog server URL."""
    dataset_name: str = DEFAULT_DATASET_NAME
    """Catalog dataset read by the cache and targeted by publication."""
    bundle_dir: Path | None = None
    """Camera/seed metadata directory; defaults to a fresh per-segment catalog-derived path."""
    output_root: Path = Path("data/splat_runs")
    """Root for direct metric-world runs."""
    timestamp: str = "run"
    """Unique training run name."""
    splat_output_dir: Path = Path(LAYERS[SPLAT_LAYER]).parent
    """Destination for the static SOG v2 Gaussian-splat RRD."""
    depth_output_dir: Path = Path(LAYERS[SPLAT_DEPTH_LAYER]).parent
    """Destination for the two-camera splat depth RRD."""
    triage_output_dir: Path = Path(LAYERS[SPLAT_TRIAGE_LAYER]).parent
    """Destination for the normal, RGB, and diagnostic triage RRD."""
    seed: int = 42
    """Training and camera-sampling seed."""
    quality_preset: QualityPreset = "fast_10x"
    """Speed-vs-quality operating point (fast_10x, balanced_20s, high_30s, ultra_60s)."""
    live_splat_bin: Path | None = None
    """Optional explicit path to the ``live-splat`` executable for Rust SOG v2 publication."""
    reference_rrds: tuple[Path, ...] = ()
    """Optional explicit reference RRDs (PromptDA + ultrawide depth/normals); defaults to local canonical layer RRDs."""
    register_layers: bool = True
    """Register published splat layers back onto the catalog dataset."""


def _run_dir(config: Config) -> Path:
    return config.output_root / f"{config.video_id}-gaussurf" / "gsplat-direct" / config.timestamp


def _resolve_reference_rrds(config: Config) -> tuple[Path, ...]:
    if config.reference_rrds:
        return config.reference_rrds
    candidates: list[Path] = [
        Path(LAYERS[layer].format(video_id=config.video_id))
        for layer in (PROMPTDA_LAYER, ULTRAWIDE_DEPTH_LAYER, ULTRAWIDE_NORMALS_LAYER)
    ]
    return tuple(path for path in candidates if path.is_file())


def main(config: Config) -> None:
    """Run batched Triton metric-world training, holdout evaluation, and Rust SOG v2 publication."""
    if not torch.cuda.is_available():
        raise SystemExit("direct gsplat training requires CUDA")
    segment_started_at: float = time.perf_counter()
    device: torch.device = torch.device("cuda")
    reader: SegmentReader = SegmentReader.open(config.catalog_url, config.dataset_name, config.video_id)
    bundle_dir: Path = config.bundle_dir if config.bundle_dir is not None else Path("data/training_metadata") / config.video_id
    if not metadata_files_complete(bundle_dir, allow_legacy=config.bundle_dir is not None):
        metadata_stats: MetadataStats = prepare_training_metadata(reader, bundle_dir)
        print(
            f"generated training metadata: {bundle_dir} wide={metadata_stats.wide_frames} "
            f"ultrawide={metadata_stats.ultrawide_frames} holdout={metadata_stats.holdout_frames} "
            f"render_wide={metadata_stats.render_wide_frames} "
            f"render_ultrawide={metadata_stats.render_ultrawide_frames} "
            f"seed_vertices={metadata_stats.seed_vertices}",
            flush=True,
        )
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    cache = load_gpu_cache(reader, bundle_dir, device)
    train_config: TrainConfig = TrainConfig.for_preset(config.quality_preset)
    constants: MetricTrainingConstants = metric_training_constants(cache.scene_scale)
    result: TrainingResult = train(
        cache,
        bundle_dir=bundle_dir,
        run_dir=_run_dir(config),
        config=train_config,
        seed=config.seed,
    )
    holdout_metrics: dict[str, float] = evaluate_holdout(result.splats, cache)
    publish_stats: PublishStats = publish_via_rust(
        ply_path=_run_dir(config) / "splat.ply",
        bundle_dir=bundle_dir,
        video_id=config.video_id,
        splat_output_dir=config.splat_output_dir,
        depth_output_dir=config.depth_output_dir,
        triage_output_dir=config.triage_output_dir,
        reference_rrds=_resolve_reference_rrds(config),
        live_splat_bin=config.live_splat_bin,
        reader=reader,
        register_layers=config.register_layers,
    )
    segment_wall_seconds: float = time.perf_counter() - segment_started_at
    summary: dict[str, Any] = {
        "seed": config.seed,
        "iterations": train_config.total_steps,
        "quality_preset": config.quality_preset,
        "dataset_read": config.dataset_name,
        "holdout_sha256": cache.holdout_sha256,
        "holdout_count": len(cache.holdout_indices),
        "train_camera_count": len(cache.train_indices),
        "versions": {
            "gsplat": gsplat.__version__,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "scene_scale_m": cache.scene_scale,
        "metric_training_constants": asdict(constants),
        "learning_rates": asdict(resolve_learning_rates(constants, train_config)),
        "metrics": holdout_metrics,
        "gaussian_count": result.gaussian_count,
        "exported_gaussian_count": result.exported_gaussian_count,
        "training_wall_seconds": result.training_wall_seconds,
        "train_evaluate_publish_wall_seconds": result.training_wall_seconds + holdout_metrics["wall_seconds"] + publish_stats.wall_seconds,
        "segment_command_internal_wall_seconds": segment_wall_seconds,
        "publication": asdict(publish_stats),
        "refinement_steps": result.refinement_steps,
        "strategy_trajectory": [asdict(event) for event in result.strategy_trajectory],
        "final_losses": result.final_losses,
    }
    (_run_dir(config) / "run_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"completed direct gsplat run: {_run_dir(config)}")
