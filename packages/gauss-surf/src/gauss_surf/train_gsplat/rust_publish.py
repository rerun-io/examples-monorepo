"""Rust ``live-splat gauss-surf-publish`` adapter returning typed ``PublishStats``."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from serde import SerdeError, serde
from serde.json import from_json

from gauss_surf.catalog import SegmentReader, register_layer
from gauss_surf.contracts import SPLAT_DEPTH_LAYER, SPLAT_LAYER, SPLAT_TRIAGE_LAYER, CameraTag


@dataclass(frozen=True, slots=True)
class CameraSummary:
    """Coverage and depth-error summary for one camera."""

    camera: CameraTag
    """Wide or rectified-ultrawide camera tag."""
    frame_count: int
    """Number of full-grid product frames encoded."""
    compared_frames: int
    """Number of frames with an exact provenance-depth reference."""
    coverage_min: float
    """Minimum per-frame splat valid-pixel fraction."""
    coverage_mean: float
    """Mean per-frame splat valid-pixel fraction."""
    coverage_max: float
    """Maximum per-frame splat valid-pixel fraction."""
    joint_valid_fraction: float
    """Joint-valid splat/reference pixels divided by all compared pixels."""
    joint_valid_pixels: int
    """Number of jointly valid pixels contributing to MAE."""
    total_pixels: int
    """Total splat pixels considered for joint coverage."""
    mae_m: float
    """Mean absolute z-depth error over jointly valid pixels, in metres."""
    resized_reference_frames: int
    """Reference frames resized by nearest-neighbor sampling to splat resolution."""


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Distribution of per-frame means for one error signal."""

    mean: float
    """Mean of finite per-frame means."""
    minimum: float
    """Minimum finite per-frame mean."""
    maximum: float
    """Maximum finite per-frame mean."""


@dataclass(frozen=True, slots=True)
class TriageWriteStats:
    """Product and diagnostic counts plus chosen-frame error summaries."""

    product_frames: int
    """Number of full-grid splat RGB and normal frames written."""
    diagnostic_frames: int
    """Number of chosen-frame error-map rows written."""
    rgb: MetricSummary
    """Per-frame mean RGB-error distribution on chosen frames."""
    depth: MetricSummary
    """Per-frame mean depth-error distribution on chosen frames."""
    normal: MetricSummary
    """Per-frame mean normal-error distribution on chosen frames."""


@dataclass(frozen=True, slots=True)
class SplatTriageWriteStats:
    """Wide-normal and ultrawide triage counts from one recording write."""

    wide_normal_frames: int
    """Number of full-grid wide splat-normal frames written."""
    ultrawide: TriageWriteStats
    """Ultrawide product and chosen-diagnostic statistics."""


@dataclass(frozen=True, slots=True)
class PublishStats:
    """Publication render, metric, recording, and registration outcomes."""

    wall_seconds: float
    """Complete Rust publication wall time, including RRD writes."""
    render_wall_seconds: float
    """Accumulated GPU render and readback time."""
    frame_count: int
    """Number of full-grid cameras rendered."""
    frames_per_second: float
    """Full-grid product count divided by total publication wall time."""
    gaussian_count: int
    """Opacity-filtered Gaussian count written to the SOG splat layer."""
    d2h_transfers: dict[str, int]
    """Readback frame counts by product signal."""
    wide_depth: CameraSummary
    """Wide plane-depth coverage and PromptDA comparison."""
    ultrawide_depth: CameraSummary
    """Ultrawide plane-depth coverage and mesh-depth comparison."""
    triage: SplatTriageWriteStats
    """Wide-normal counts plus ultrawide fit-error summaries."""
    rrd_paths: dict[str, str]
    """Published layer names mapped to local RRD paths."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _RustCameraSummary:
    """Serialized camera depth summary emitted by ``live-splat gauss-surf-publish``."""

    camera: CameraTag
    """Wide or ultrawide camera tag."""
    frame_count: int
    """Rendered full-grid frame count."""
    compared_frames: int
    """Frames with an exact reference timestamp."""
    coverage_min: float | None
    """Minimum valid pixel coverage fraction."""
    coverage_mean: float | None
    """Mean valid pixel coverage fraction."""
    coverage_max: float | None
    """Maximum valid pixel coverage fraction."""
    joint_valid_fraction: float | None
    """Jointly valid pixels divided by compared pixels."""
    joint_valid_pixels: int
    """Total jointly valid pixels."""
    total_pixels: int
    """Total pixels across compared frames."""
    mae_m: float | None
    """Mean absolute depth error in metres."""
    resized_reference_frames: int
    """Reference frames resized to match render dimensions."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _RustMetricSummary:
    """Serialized error distribution emitted by ``live-splat gauss-surf-publish``."""

    mean: float | None
    """Mean of finite per-frame means."""
    minimum: float | None
    """Minimum finite per-frame mean."""
    maximum: float | None
    """Maximum finite per-frame mean."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _RustGridStats:
    """Serialized full-grid metrics emitted by ``live-splat gauss-surf-publish``."""

    wide_depth: _RustCameraSummary
    """Wide depth summary."""
    ultrawide_depth: _RustCameraSummary
    """Ultrawide depth summary."""
    diagnostic_frames: int
    """Chosen frames written with diagnostic error maps."""
    rgb: _RustMetricSummary
    """Ultrawide RGB error distribution."""
    depth: _RustMetricSummary
    """Ultrawide depth error distribution."""
    normal: _RustMetricSummary
    """Ultrawide normal angular error distribution."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _RustPublishStats:
    """Serialized publication timings and metrics from ``live-splat gauss-surf-publish``."""

    gaussian_count: int
    """Opacity-filtered Gaussian count written to the SOG splat layer."""
    wall_seconds: float
    """Publication wall time inside Rust."""
    splat_seconds: float
    """Time spent writing the static SOG splat layer."""
    grid_seconds: float
    """Time spent rendering and encoding the full grid."""
    render_readback_seconds: float
    """Accumulated GPU render and readback time."""
    grid: _RustGridStats
    """Full-grid depth and triage summary metrics."""

    def __post_init__(self) -> None:
        if self.wall_seconds < 0.0 or self.splat_seconds < 0.0 or self.grid_seconds < 0.0:
            raise ValueError("publication timing fields must be non-negative")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class _RustPublishOutput:
    """Top-level JSON document printed by ``live-splat gauss-surf-publish``."""

    total_seconds: float
    """Total CLI wall time including PLY and reference loading."""
    publication: _RustPublishStats
    """Publication timing and metric payload."""


def _or_nan(value: float | None) -> float:
    return float("nan") if value is None else float(value)


def _to_camera_summary(raw: _RustCameraSummary) -> CameraSummary:
    return CameraSummary(
        camera=raw.camera,
        frame_count=raw.frame_count,
        compared_frames=raw.compared_frames,
        coverage_min=_or_nan(raw.coverage_min),
        coverage_mean=_or_nan(raw.coverage_mean),
        coverage_max=_or_nan(raw.coverage_max),
        joint_valid_fraction=_or_nan(raw.joint_valid_fraction),
        joint_valid_pixels=raw.joint_valid_pixels,
        total_pixels=raw.total_pixels,
        mae_m=_or_nan(raw.mae_m),
        resized_reference_frames=raw.resized_reference_frames,
    )


def _to_metric_summary(raw: _RustMetricSummary) -> MetricSummary:
    return MetricSummary(
        mean=_or_nan(raw.mean),
        minimum=_or_nan(raw.minimum),
        maximum=_or_nan(raw.maximum),
    )


def parse_rust_publish_output(
    payload: str,
    *,
    rrd_paths: dict[str, str],
) -> PublishStats:
    """Parse ``live-splat gauss-surf-publish`` stdout JSON into ``PublishStats``."""
    try:
        parsed: _RustPublishOutput = from_json(_RustPublishOutput, payload)
    except (SerdeError, ValueError) as exc:
        raise ValueError(f"failed to parse live-splat gauss-surf-publish JSON output: {exc}") from exc

    pub: _RustPublishStats = parsed.publication
    grid: _RustGridStats = pub.grid
    total_frames: int = grid.wide_depth.frame_count + grid.ultrawide_depth.frame_count
    uw_frames: int = grid.ultrawide_depth.frame_count
    render_wall: float = pub.render_readback_seconds
    fps: float = total_frames / parsed.total_seconds if parsed.total_seconds > 0.0 else 0.0
    triage = SplatTriageWriteStats(
        wide_normal_frames=grid.wide_depth.frame_count,
        ultrawide=TriageWriteStats(
            product_frames=uw_frames,
            diagnostic_frames=grid.diagnostic_frames,
            rgb=_to_metric_summary(grid.rgb),
            depth=_to_metric_summary(grid.depth),
            normal=_to_metric_summary(grid.normal),
        ),
    )
    return PublishStats(
        wall_seconds=parsed.total_seconds,
        render_wall_seconds=render_wall,
        frame_count=total_frames,
        frames_per_second=fps,
        gaussian_count=pub.gaussian_count,
        d2h_transfers={"depth": total_frames, "normal": total_frames, "rgb": uw_frames},
        wide_depth=_to_camera_summary(grid.wide_depth),
        ultrawide_depth=_to_camera_summary(grid.ultrawide_depth),
        triage=triage,
        rrd_paths=rrd_paths,
    )


def find_live_splat_binary(explicit: Path | None = None) -> Path:
    """Locate the compiled ``live-splat`` executable or raise ``FileNotFoundError``."""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"configured live-splat binary does not exist: {explicit}")
        return explicit

    env_bin: str | None = os.environ.get("LIVE_SPLAT_BIN")
    if env_bin:
        env_path: Path = Path(env_bin)
        if not env_path.is_file():
            raise FileNotFoundError(f"LIVE_SPLAT_BIN does not exist: {env_path}")
        return env_path

    on_path: str | None = shutil.which("live-splat")
    if on_path is not None:
        return Path(on_path)

    candidates: list[Path] = []
    cargo_target: str | None = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "live-splat")
    repo_root: Path = Path(__file__).resolve().parents[5]
    candidates.append(repo_root / "packages" / "live-splat" / "target" / "release" / "live-splat")
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "live-splat release binary not found; build it with "
        "`pixi run -e gauss-surf gauss-surf-build-publisher` "
        "(or `pixi run -e live-splat live-splat-build`), set LIVE_SPLAT_BIN, or pass --live-splat-bin"
    )


def publish_via_rust(
    *,
    ply_path: Path,
    bundle_dir: Path,
    video_id: str,
    splat_output_dir: Path,
    depth_output_dir: Path,
    triage_output_dir: Path,
    reference_rrds: Sequence[Path] = (),
    live_splat_bin: Path | None = None,
    raw_splats: bool = False,
    reader: SegmentReader | None = None,
    register_layers: bool = True,
) -> PublishStats:
    """Render full-grid products and SOG splats via Rust ``live-splat gauss-surf-publish``."""
    binary: Path = find_live_splat_binary(live_splat_bin)

    splat_output_dir.mkdir(parents=True, exist_ok=True)
    depth_output_dir.mkdir(parents=True, exist_ok=True)
    triage_output_dir.mkdir(parents=True, exist_ok=True)
    splat_rrd_path: Path = splat_output_dir / f"{video_id}.rrd"
    depth_rrd_path: Path = depth_output_dir / f"{video_id}.rrd"
    triage_rrd_path: Path = triage_output_dir / f"{video_id}.rrd"

    with tempfile.TemporaryDirectory(prefix="gauss-surf-rust-pub-", dir=splat_output_dir.parent) as staging_str:
        staging_root: Path = Path(staging_str)
        cmd: list[str] = [
            str(binary),
            "gauss-surf-publish",
            "--ply",
            str(ply_path),
            "--cameras",
            str(bundle_dir / "cameras_all.json"),
            "--video-id",
            video_id,
            "--output",
            str(staging_root),
        ]
        if raw_splats:
            cmd.append("--raw")
        for ref_path in reference_rrds:
            cmd.extend(("--reference", str(ref_path)))

        proc: subprocess.CompletedProcess[str] = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"live-splat gauss-surf-publish failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )

        layer_destinations: tuple[tuple[str, Path], ...] = (
            ("splat", splat_rrd_path),
            ("splat_depth", depth_rrd_path),
            ("splat_triage", triage_rrd_path),
        )
        for subdir, dest_path in layer_destinations:
            src_path: Path = staging_root / subdir / f"{video_id}.rrd"
            shutil.move(str(src_path), str(dest_path))

    if register_layers:
        if reader is None:
            raise ValueError("reader is required when register_layers=True")
        for rrd_path, layer_name in (
            (splat_rrd_path, SPLAT_LAYER),
            (depth_rrd_path, SPLAT_DEPTH_LAYER),
            (triage_rrd_path, SPLAT_TRIAGE_LAYER),
        ):
            register_layer(reader.dataset, rrd_path, layer_name)
            print(f"registered layer: {layer_name} (REPLACE)", flush=True)

    return parse_rust_publish_output(
        proc.stdout,
        rrd_paths={
            SPLAT_LAYER: str(splat_rrd_path),
            SPLAT_DEPTH_LAYER: str(depth_rrd_path),
            SPLAT_TRIAGE_LAYER: str(triage_rrd_path),
        },
    )
