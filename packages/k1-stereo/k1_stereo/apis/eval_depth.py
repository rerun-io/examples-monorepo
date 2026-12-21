"""Evaluate K1 stereo depth recordings (DepthImage in an .rrd) against a reference recording and projected VIO."""

from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
import orjson
from jaxtyping import Float32, Float64
from serde import SerdeError, from_dict, serde
from serde.json import to_json

from k1_stereo.depth_stream import DEPTH_PATH, read_depth_rrd
from k1_stereo.metrics import (
    DepthComparisonMetrics,
    DumpEvalReport,
    compute_depth_metrics,
    resize_depth_bilinear,
    sample_vio_pairs,
    summarize_vio_pairs,
)


@dataclass(frozen=True, slots=True)
class EvalDepthConfig:
    """Score every DepthImage frame of a runner recording (tools/depth_to_rrd.py output)."""

    depth_rrd: Path
    """Recording with the runner's depth frames."""
    label: str
    """Name recorded in the report."""
    depth_entity: str = DEPTH_PATH
    """DepthImage entity of the predictions."""
    reference_rrd: Path | None = None
    """Recording with dense reference depth, matched on the ``frame`` timeline."""
    reference_entity: str = DEPTH_PATH
    """DepthImage entity of the reference."""
    reference_width: int = 544
    """Width of the reference and VIO pixel grid."""
    reference_height: int = 448
    """Height of the reference and VIO pixel grid."""
    vio_cache: Path | None = None
    """Projected landmarks keyed by decimal frame number."""
    json_out: Path | None = None
    """Optional output report path."""

    def __post_init__(self) -> None:
        if self.reference_rrd is None and self.vio_cache is None:
            raise ValueError("Supply a reference recording or VIO cache")
        if min(self.reference_width, self.reference_height) <= 0:
            raise ValueError("Reference dimensions must be positive")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _VioCache:
    """Frame-indexed observations from the offline projection script."""

    frames: dict[str, Float64[np.ndarray, "3 n"]]
    """Rows contain u, v and camera depth in metres."""


def _average_frames(scores: list[DepthComparisonMetrics]) -> DepthComparisonMetrics:
    """Give each scored frame equal weight and count valid pixels across all frames."""
    count: int = sum(s.n_valid for s in scores)
    if not count:
        return DepthComparisonMetrics(None, None, None, None, None, 0.0, 0)
    return DepthComparisonMetrics(
        abs_rel=fmean(s.abs_rel for s in scores if s.abs_rel is not None),
        rmse_m=fmean(s.rmse_m for s in scores if s.rmse_m is not None),
        delta_1_05=fmean(s.delta_1_05 for s in scores if s.delta_1_05 is not None),
        delta_1_10=fmean(s.delta_1_10 for s in scores if s.delta_1_10 is not None),
        delta_1_25=fmean(s.delta_1_25 for s in scores if s.delta_1_25 is not None),
        valid_ratio=fmean(s.valid_ratio for s in scores),
        n_valid=count,
    )


def main(cfg: EvalDepthConfig) -> DumpEvalReport:
    """Evaluate one run, print its JSON report and optionally save it."""
    cache: _VioCache = _VioCache({})
    if cfg.vio_cache is not None:
        try:
            cache = from_dict(_VioCache, {"frames": orjson.loads(cfg.vio_cache.read_bytes())})
        except (SerdeError, ValueError) as exc:
            raise ValueError(f"{cfg.vio_cache}: {exc}") from exc

    predictions: dict[int, Float32[np.ndarray, "h w"]] = read_depth_rrd(cfg.depth_rrd, cfg.depth_entity)
    if not predictions:
        raise ValueError(f"{cfg.depth_rrd}: no depth frames on {cfg.depth_entity}")
    references: dict[int, Float32[np.ndarray, "h w"]] = {}
    if cfg.reference_rrd is not None:
        references = read_depth_rrd(cfg.reference_rrd, cfg.reference_entity)
    scores: list[DepthComparisonMetrics] = []
    pairs: list[tuple[float, float]] = []
    for frame, raw in sorted(predictions.items()):
        depth: Float32[np.ndarray, "out_h out_w"] = resize_depth_bilinear(raw, cfg.reference_width, cfg.reference_height)
        reference: Float32[np.ndarray, "ref_h ref_w"] | None = references.get(frame)
        if reference is not None:
            if reference.shape != (cfg.reference_height, cfg.reference_width):
                raise ValueError(f"{cfg.reference_rrd}: frame {frame} is {reference.shape}, expected the reference grid")
            scores.append(compute_depth_metrics(depth, reference))
        obs: Float64[np.ndarray, "3 n"] | None = cache.frames.get(str(frame))
        if obs is not None:
            pairs.extend(sample_vio_pairs(depth, obs[0], obs[1], obs[2]))

    height, width = next(iter(predictions.values())).shape
    report: DumpEvalReport = DumpEvalReport(
        label=cfg.label,
        width=width,
        height=height,
        n_frames=len(predictions),
        vs_reference=_average_frames(scores) if scores else None,
        vs_vio=summarize_vio_pairs(pairs) if cfg.vio_cache is not None else None,
    )
    encoded: str = to_json(report)
    print(encoded)
    if cfg.json_out is not None:
        cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        cfg.json_out.write_text(encoded + "\n")
    return report
