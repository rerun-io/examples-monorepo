"""Thin subprocess launcher around the pure-Rust `live-splat` binary."""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class RunSplatConfig:
    """Configuration for invoking the pure-Rust `live-splat` CLI."""

    dataset: Path
    """Dataset directory containing `manifest.json`."""
    mode: Literal["live", "train"] = "live"
    """Execution mode (`live` camera-paced or `train` offline)."""
    depth_provider: Literal["recording", "none"] = "recording"
    """Depth input provider (`recording` or `none`)."""
    preset: Literal["quality", "balanced", "ultrafast", "mobile"] = "balanced"
    """Training speed/quality preset."""
    max_gaussians: int = 50_000
    """Maximum splat budget."""
    rate_scale: float = 1.0
    """Playback rate multiplier in `live` mode."""
    fast_converge: bool = True
    """Enable short-horizon convergence schedule."""
    ppisp_full: bool = False
    """Enable full NVIDIA PPISP color/exposure/vignette/CRF model."""
    out_ply: Path | None = None
    """Optional output `.ply` path."""
    out_rrd: Path | None = None
    """Optional output `.rrd` path."""
    out_json: Path | None = None
    """Optional output JSON summary path."""


def live_splat_binary() -> Path:
    """Return the built release `live-splat` Rust binary path."""
    return Path(__file__).resolve().parents[2] / "target" / "release" / "live-splat"


def build_command(config: RunSplatConfig) -> list[str]:
    """Assemble CLI arguments for the Rust `live-splat` binary."""
    cmd: list[str] = [
        str(live_splat_binary()),
        config.mode,
        "--dataset",
        str(config.dataset),
        "--depth-provider",
        config.depth_provider,
        "--preset",
        config.preset,
        "--max-gaussians",
        str(config.max_gaussians),
    ]
    if config.fast_converge:
        cmd.append("--fast-converge")
    if config.ppisp_full:
        cmd.append("--ppisp-full")
    if config.mode == "live":
        cmd.extend(["--use-timestamps", "--rate-scale", str(config.rate_scale)])
    if config.out_ply is not None:
        cmd.extend(["--out-ply", str(config.out_ply)])
    if config.out_rrd is not None:
        cmd.extend(["--out-rrd", str(config.out_rrd)])
    if config.out_json is not None:
        cmd.extend(["--out-json", str(config.out_json)])
    return cmd


def main(config: RunSplatConfig) -> None:
    """Run the pure-Rust `live-splat` binary."""
    subprocess.run(build_command(config), check=True)
