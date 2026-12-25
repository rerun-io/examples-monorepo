"""Gradio depth-comparison app: two depth models side by side in an embedded Rerun viewer."""

from dataclasses import dataclass
from pathlib import Path

import gradio as gr
from simplecv.app_theme import DARK_HEAD
from simplecv.rerun_web_assets import rerun_web_assets_kwargs

from monopriors.gradio_ui.depth_compare_ui import DEVICE, EXAMPLES_ROOT, PAGE_CSS, build_demo, load_default_models


@dataclass
class DepthCompareAppConfig:
    """Server settings for the depth-comparison Gradio app."""

    server_name: str = "127.0.0.1"
    """Interface to bind. Keep loopback and front it with ``tailscale serve --https=<port>`` for the tailnet."""

    port: int = 7861
    """Port to bind."""

    root_path: str = ""
    """Root path for reverse-proxy deployments that mount the app under a sub-path (e.g. ``/depth-compare``).
    Leave empty when the proxy forwards ``/`` unchanged, as ``tailscale serve --https=<port>`` does."""

    preload: bool = True
    """Load the default models before the page opens: about 30 s on a GPU that ran Marigold V2 before. Needs CUDA."""

    allowed_paths: tuple[Path, ...] = ()
    """Extra directories Gradio may serve files from; the example-image directory is always allowed."""


def main(config: DepthCompareAppConfig) -> None:
    """Serve the app, one run at a time."""
    if config.preload and DEVICE == "cuda":
        load_default_models()
    demo: gr.Blocks = build_demo()
    demo.queue(max_size=4, default_concurrency_limit=1)
    demo.launch(
        server_name=config.server_name,
        server_port=config.port,
        root_path=config.root_path or None,
        allowed_paths=[str(EXAMPLES_ROOT), *(str(p) for p in config.allowed_paths)],
        ssr_mode=False,
        css=PAGE_CSS,
        head=DARK_HEAD,
        show_error=True,
        app_kwargs=rerun_web_assets_kwargs(),
    )
