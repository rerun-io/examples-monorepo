"""Tyro API wrapper for comparing ViewNeXt renders against reference outputs."""

from dataclasses import dataclass
from pathlib import Path

from viewnext_rerun.compare import main as run_compare


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for PSNR/SSIM/LPIPS quality evaluation and contact sheet output."""

    ours: Path
    """Directory containing candidate outputs (``view-*.jpg`` or ``video.mp4``)."""
    ref: Path
    """Directory containing reference outputs."""
    out: Path
    """Output directory for ``metrics.json`` and ``contact-sheet.jpg``."""
    sheet: Path | None = None
    """Optional extra copy destination for the contact sheet JPEG."""
    tile_width: int = 320
    """Tile width in pixels for the contact sheet."""
    video: bool = False
    """Compare decoded frames from ``video.mp4`` instead of ``view-*.jpg`` stills."""


def main(config: Config) -> None:
    """Compute quality metrics and write the contact sheet.

    Args:
        config: Comparison configuration.
    """
    run_compare(config.ours, config.ref, config.out, sheet=config.sheet, tile_width=config.tile_width, video=config.video)
