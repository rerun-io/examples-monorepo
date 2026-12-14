"""Gradio + Rerun web app API entry point."""

import os
from dataclasses import dataclass
from pathlib import Path

from viewnext_rerun.studio import DEFAULT_PORT


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for serving the interactive Gradio + Rerun web UI."""

    service_url: str = f"http://127.0.0.1:{os.environ.get('VIEWNEXT_PORT', DEFAULT_PORT)}"
    """Base URL of the running ViewNeXt model service."""
    server_name: str = "127.0.0.1"
    """Host interface for Gradio to bind."""
    server_port: int = 7872
    """TCP port for the Gradio UI."""
    share: bool = False
    """Whether to request a public Gradio share tunnel."""
    out_dir: Path | None = None
    """Directory for saved outputs and ``.rrd`` recordings (defaults to ``$VIEWNEXT_DATA/gradio``)."""


def main(config: Config) -> None:
    """Build and launch the Gradio + Rerun viewer app.

    Args:
        config: Web UI server configuration.
    """
    from viewnext_rerun.gradio_ui.app import build, launch

    demo = build(service_url=config.service_url, out_dir=config.out_dir)
    launch(demo, server_name=config.server_name, server_port=config.server_port, share=config.share)
