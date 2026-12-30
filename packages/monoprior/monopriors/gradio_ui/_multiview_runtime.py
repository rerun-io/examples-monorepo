"""Shared model lifecycle and launch settings of the multi-view Gradio applications."""

from collections.abc import Generator

import gradio as gr
from simplecv.app_theme import DARK_HEAD
from simplecv.rerun_web_assets import rerun_web_assets_kwargs

from monopriors.models.multiview.multiview_predictor import BACKENDS, BackendUnavailableError, MultiviewPredictorCache, MultiviewPredictorConfig

PREDICTOR_CACHE = MultiviewPredictorCache()
"""One atomic, single-resident predictor cache shared by both multi-view apps."""


def load_with_status(config: MultiviewPredictorConfig, *, num_photos: int) -> Generator[tuple[dict[str, object], str], None, None]:
    """Load the model if needed, and yield what the page says before each slow step; the viewer stays as it is.

    The cache is not locked while the page is told: a closed page would keep it locked. If another page takes the slot in
    between, the run itself loads the model again.
    """
    label: str = BACKENDS[config.model_name].label
    if not PREDICTOR_CACHE.holds(config):
        yield gr.skip(), f"Loading the model: {label}…"
        try:
            with PREDICTOR_CACHE.acquire(config):
                pass
        except BackendUnavailableError as error:
            raise gr.Error(str(error)) from error
    yield gr.skip(), f"Running {label} on {num_photos} photos…"


def launch(demo: gr.Blocks) -> None:
    """Serve an app. The viewer comes as a small script and a compressed, cached WASM file instead of 215 MB of text."""
    demo.queue().launch(ssr_mode=False, head=DARK_HEAD, app_kwargs=rerun_web_assets_kwargs())
