"""Evaluate existing K1 depth dumps against reference images and projected VIO."""

from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
import orjson
from jaxtyping import Float32, Float64
from serde import SerdeError, from_dict, serde
from serde.json import from_json, to_json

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
    """Score all depth_fNNNN.f32 files in a dump."""

    dump_dir: Path
    """Directory containing predictions and optional header.json."""
    label: str
    """Name recorded in the report."""
    reference_dir: Path | None = None
    """Directory containing dense reference images."""
    reference_prefix: str = "fast_foundationstereo"
    """Reference filename prefix before _fNNNN.f32."""
    reference_width: int = 544
    """Width of the reference and VIO pixel grid."""
    reference_height: int = 448
    """Height of the reference and VIO pixel grid."""
    vio_cache: Path | None = None
    """Projected landmarks keyed by decimal frame number."""
    json_out: Path | None = None
    """Optional output report path."""

    def __post_init__(self) -> None:
        if self.reference_dir is None and self.vio_cache is None:
            raise ValueError("Supply a reference directory or VIO cache")
        if min(self.reference_width, self.reference_height) <= 0:
            raise ValueError("Reference dimensions must be positive")


@serde
@dataclass(frozen=True, slots=True)
class _DumpHeader:
    """Dimensions from the external runtime header."""

    width: int
    """Prediction columns."""
    height: int
    """Prediction rows."""

    def __post_init__(self) -> None:
        if min(self.width, self.height) <= 0:
            raise ValueError("Dump dimensions must be positive")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _VioCache:
    """Frame-indexed observations from the offline projection script."""

    frames: dict[str, Float64[np.ndarray, "3 n"]]
    """Rows contain u, v and camera depth in metres."""


def _load_depth(path: Path, width: int, height: int) -> Float32[np.ndarray, "h w"]:
    """Read one little-endian float32 image, rejecting short or trailing data."""
    if path.stat().st_size != width * height * 4:
        raise ValueError(f"{path}: expected {width} x {height} float32 depth values")
    return np.fromfile(path, dtype="<f4").reshape(height, width)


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
    header_path: Path = cfg.dump_dir / "header.json"
    header: _DumpHeader = _DumpHeader(cfg.reference_width, cfg.reference_height)
    if header_path.exists():
        try:
            header = from_json(_DumpHeader, header_path.read_bytes())
        except (SerdeError, ValueError) as exc:
            raise ValueError(f"{header_path}: {exc}") from exc

    cache: _VioCache = _VioCache({})
    if cfg.vio_cache is not None:
        try:
            cache = from_dict(_VioCache, {"frames": orjson.loads(cfg.vio_cache.read_bytes())})
        except (SerdeError, ValueError) as exc:
            raise ValueError(f"{cfg.vio_cache}: {exc}") from exc

    paths: list[Path] = sorted(cfg.dump_dir.glob("depth_f[0-9]*.f32"))
    if not paths:
        raise ValueError(f"{cfg.dump_dir}: no depth frames")
    scores: list[DepthComparisonMetrics] = []
    pairs: list[tuple[float, float]] = []
    for path in paths:
        frame: int = int(path.stem.removeprefix("depth_f"))
        raw: Float32[np.ndarray, "h w"] = _load_depth(path, header.width, header.height)
        depth: Float32[np.ndarray, "out_h out_w"] = resize_depth_bilinear(raw, cfg.reference_width, cfg.reference_height)
        if cfg.reference_dir is not None:
            reference_path: Path = cfg.reference_dir / f"{cfg.reference_prefix}_f{frame:04d}.f32"
            reference: Float32[np.ndarray, "out_h out_w"] = _load_depth(reference_path, cfg.reference_width, cfg.reference_height)
            scores.append(compute_depth_metrics(depth, reference))
        obs: Float64[np.ndarray, "3 n"] | None = cache.frames.get(str(frame))
        if obs is not None:
            pairs.extend(sample_vio_pairs(depth, obs[0], obs[1], obs[2]))

    report: DumpEvalReport = DumpEvalReport(
        label=cfg.label,
        width=header.width,
        height=header.height,
        n_frames=len(paths),
        vs_reference=_average_frames(scores) if scores else None,
        vs_vio=summarize_vio_pairs(pairs) if cfg.vio_cache is not None else None,
    )
    encoded: str = to_json(report)
    print(encoded)
    if cfg.json_out is not None:
        cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        cfg.json_out.write_text(encoded + "\n")
    return report
