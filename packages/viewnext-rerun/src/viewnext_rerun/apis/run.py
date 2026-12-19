"""Render novel views or video via the running ViewNeXt service and log them to Rerun."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from simplecv.rerun_log_utils import RerunTyroConfig

from viewnext_rerun.client import Example, render
from viewnext_rerun.rerun_log import log_run
from viewnext_rerun.studio import DEFAULT_PORT, Mode


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for rendering a ViewNeXt studio template and logging it to Rerun."""

    rr_config: RerunTyroConfig
    """Rerun recording configuration (required; pass e.g. ``--rr-config.save out.rrd`` or ``--rr-config.headless``)."""
    template: str = "courtyard-athens"
    """Studio template name (from ``viewnext-space/studio/templates``)."""
    mode: Mode = "image"
    """Generation mode (``image`` or ``video``)."""
    count: int | None = None
    """Number of target views (6-16) or video frames (22-145); defaults to template/mode default."""
    resolution: Literal["480p", "768p"] = "480p"
    """Target spatial resolution preset."""
    prompt: str | None = None
    """Optional text prompt override (skips Gemma captioning when set)."""
    seed: int = 0
    """Deterministic RNG seed."""
    fresh_caption: bool = False
    """Bypass server caption cache by perturbing uploaded image bytes."""
    url: str = f"http://127.0.0.1:{os.environ.get('VIEWNEXT_PORT', DEFAULT_PORT)}"
    """Base URL of the running ViewNeXt service."""
    out: Path | None = None
    """Output directory for rendered media (defaults to ``$VIEWNEXT_DATA/<name>``)."""
    timeout_s: float = 1800.0
    """Maximum request wait time in seconds."""


def main(config: Config) -> Path:
    """Execute generation via HTTP API and stream cameras/renders into Rerun.

    Args:
        config: Run and Rerun recording configuration.

    Returns:
        Output directory containing rendered media, ``cameras.json``, and ``summary.json``.
    """
    base_out: Path = Path(os.environ.get("VIEWNEXT_DATA", "data/outputs"))
    name: str = f"{config.template}-{config.mode}-{config.resolution}"
    out_dir: Path = config.out if config.out is not None else (base_out / name)
    example: Example = Example(
        name=name,
        template=config.template,
        mode=config.mode,
        count=config.count,
        resolution=config.resolution,
        fresh_caption=config.fresh_caption,
    )
    job: dict[str, Any] = render(config.url.rstrip("/"), example, out_dir, config.seed, config.prompt, config.timeout_s)
    if job.get("status") != "COMPLETED":
        raise RuntimeError(f"ViewNeXt render failed ({job.get('status')}): {job.get('error')}")
    logged: int = log_run(
        out_dir,
        mode=config.mode,
        prompt=job.get("prompt"),
        recording=config.rr_config.rec_stream,
    )
    print(f"rerun: logged {logged} {'frames' if config.mode == 'video' else 'views'} from {out_dir}", flush=True)
    return out_dir
