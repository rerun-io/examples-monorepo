"""The outpainting app: drop or paste a video, choose a shape, press Run, and watch the result grow in the Rerun viewer.

A run is :func:`h3_edit.apis.outpaint.run`, the command line's code. This module adds the widgets, the files
and the unloading of idle models; the worker thread is our apps' shared one (:mod:`simplecv.app_runner`).
"""

import contextlib
import functools
import os
import threading
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, get_args

import gradio as gr
from gradio_rerun import Rerun
from gradio_rerun.commands import set_time
from jaxtyping import UInt8
from minimax_h3.download import FL2V_TURBO, fetch
from numpy import ndarray
from simplecv.app_runner import MAX_RUNS, AppRunner, Finished
from simplecv.app_theme import APP_CSS, DARK_HEAD, app_title, run_table
from simplecv.rerun_web_assets import rerun_web_assets_kwargs

from h3_edit.apis.outpaint import OutpaintConfig, Quality, Shape, run, steps_for
from h3_edit.estimate import run_seconds, spoken
from h3_edit.gradio_ui.files import RESULTS, AppFiles, private_folder
from h3_edit.gradio_ui.preview import preview
from h3_edit.models import Models, OnStage
from h3_edit.outpaint import Plan, plan_run
from h3_edit.rerun_log import TIMELINE
from h3_edit.video import read_start

IDLE_SECONDS: float = 600.0
"""After this time without a run the models leave the RAM (45 GB)."""
READY: str = "Drop or paste a video, choose a shape, then press Run."
GONE: str = "This video is no longer here: uploads are deleted after a day. Drop or paste it again."
DESCRIPTION: str = (
    app_title("Video Outpaint") + "\n\n"
    "Make a video wider or taller: MiniMax H3 draws what the camera did not see. The source keeps its own pixels and its sound. "
    "**Drop a video or paste it with Ctrl+V, choose a shape, press Run.**"
)

Pixels: TypeAlias = int | float | None
"""What a number field gives; None when it is empty."""
Update: TypeAlias = str | dict[str, object]
"""A component's new value or properties; ``gr.skip()`` for no change."""
RunYield: TypeAlias = tuple[bytes | None | dict[str, object], Update, Update, Update]
"""One step of a run: Rerun bytes (or a command to the viewer), the status, the file and the summary."""


@dataclass(frozen=True, slots=True)
class Config:
    """Serve the outpainting app."""

    server_name: str = "127.0.0.1"
    """Interface on which Gradio listens."""
    server_port: int | None = None
    """HTTP port; by default the first free one from 7860."""
    results: Path = RESULTS
    """Folder for the finished videos, one folder per run. The app never deletes them."""


RUNNER: AppRunner = AppRunner("h3-edit")
IDLE: threading.Timer | None = None
"""The latest wait of :func:`release_when_idle`."""
STATE_LOCK: threading.Lock = threading.Lock()
"""Of the file ``$H3_APP_STATE``."""
FILES: AppFiles = AppFiles()
"""The folders of this process; :func:`main` sets them."""


@functools.cache
def models() -> Models:
    """The models of this process."""
    return Models()


def note_state() -> None:
    """Tell other programs, in the file ``$H3_APP_STATE``, whether a run is open; its time says when the app was used last."""
    name: str | None = os.environ.get("H3_APP_STATE")
    if name is not None:
        with STATE_LOCK:  # the last one to write has looked last
            Path(name).write_text("running" if RUNNER.open_runs else "idle")


def release_when_idle(seconds: float = IDLE_SECONDS) -> threading.Timer:
    """Unload the models later, unless a run is open then or this was called again since."""
    global IDLE

    def release() -> None:
        with RUNNER.lock:  # a run whose page has gone may still work
            if IDLE is timer and not RUNNER.open_runs:
                models().release()

    timer: threading.Timer = threading.Timer(seconds, release)
    IDLE = timer
    timer.daemon = True
    timer.start()
    return timer


def config_of(
    video: str, shape: Shape, place: float | int, left: Pixels, right: Pixels, top: Pixels, bottom: Pixels, prompt: str, seed: Pixels, quality: Quality
) -> OutpaintConfig:
    """The widgets' values as a run's settings."""
    margins: list[int] = [max(0, int(value or 0)) for value in (left, right, top, bottom)]
    folder: Path = FILES.results.expanduser() / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    return OutpaintConfig(Path(video), shape, float(place), *margins, prompt=prompt.strip(), seed=int(seed or 0), quality=quality, output_dir=folder)


def show_plan(
    video: str | None, shape: Shape, place: float | int, left: Pixels, right: Pixels, top: Pixels, bottom: Pixels, prompt: str, seed: Pixels, quality: Quality
) -> tuple[UInt8[ndarray, "h w 3"] | None, str]:
    """After a change: the first frame at its place in the result, and what a run will do and how long it takes."""
    note_state()
    if video is None:
        return None, READY
    if not Path(video).is_file():
        return None, GONE
    config: OutpaintConfig = config_of(video, shape, place, left, right, top, bottom, prompt, seed, quality)
    try:
        start, count = read_start(config.video)
        height, width = start.frames.shape[2:]
        plan: Plan = plan_run((width, height), count, config.margins((width, height)))
    except ValueError as error:
        return None, str(error)
    size: str = " × ".join(map(str, plan.margins.around((width, height))))
    parts: str = "in one part" if len(plan.windows) == 1 else f"in {len(plan.windows)} parts"
    seconds: float = run_seconds(plan, len(steps_for(quality)))
    load: str = "" if models().loaded else " The first run also loads the model, about 1 min."
    return preview(start.frames[0], plan.margins), f"{width} × {height} → {size}, {count} frames {parts}: about {spoken(seconds)}.{load}"


def run_app(
    video: str | None,
    shape: Shape,
    place: float | int,
    left: Pixels,
    right: Pixels,
    top: Pixels,
    bottom: Pixels,
    prompt: str,
    seed: Pixels,
    quality: Quality,
    request: gr.Request,
) -> Generator[RunYield, None, None]:
    """Outpaint one video."""
    skip: dict[str, object] = gr.skip()
    if video is None:
        yield None, "Choose a video first.", skip, skip
        return
    if not Path(video).is_file():
        yield None, GONE, skip, skip
        return
    try:
        with RUNNER.open_run(request.session_hash) as stop:
            note_state()
            try:
                FILES.used(Path(video))
                config: OutpaintConfig = config_of(video, shape, place, left, right, top, bottom, prompt, seed, quality)

                def work(on_stage: OnStage) -> Path:
                    try:
                        private_folder(private_folder(config.output_dir.parent) / config.output_dir.name)
                        return run(config, models(), on_stage)
                    finally:  # nothing here may hide the run's own error
                        with contextlib.suppress(OSError):
                            FILES.used(config.video)
                        with contextlib.suppress(OSError):  # the folder holds a result
                            config.output_dir.rmdir()
                        if stop is not None and stop.is_set():  # the page can be gone for long: its own wait may be over already
                            release_when_idle()

                end: Finished[Path] | None = yield from RUNNER.stream(stop, work, lambda data, status, summary: (data, status, skip, summary or skip))
                if end is None:
                    return
                rows: list[tuple[str, str]] = [("Video", config.video.name), ("Shape", config.shape), ("Seed", str(config.seed)), ("Elapsed", f"{end.seconds:.0f} s")]
                yield end.rest, f"Done in {end.seconds:.0f} s.", gr.update(value=str(FILES.for_page(end.result)), visible=True), run_table(rows)
                # A separate step: the finished frames must reach the viewer before the command to play.
                yield dict(set_time(TIMELINE, duration=0.0, play=True)), skip, skip, skip
            finally:  # before the run is no longer open, so that no older wait can end in between
                release_when_idle()
    finally:
        note_state()


def request_stop(request: gr.Request) -> None:
    """Ask this page's runs to stop."""
    RUNNER.stop_page(request.session_hash)


def build() -> gr.Blocks:
    """The page: the video, the shape, Run, Stop and the status on the left; the streaming Rerun viewer on the right."""
    with gr.Blocks(title="Rerun × Video Outpaint", fill_width=True, fill_height=True) as demo:
        gr.Markdown(DESCRIPTION, elem_id="app-description")
        with gr.Row(elem_id="main-row", equal_height=False, scale=1):
            with gr.Column(scale=1, min_width=360, elem_id="left-column"):
                with gr.Tabs(selected="input") as tabs:
                    with gr.Tab("Input", id="input"):
                        video: gr.Video = gr.Video(label="Video (drop, choose or paste)", sources=["upload"], height=200, elem_id="source-video")
                        shape: gr.Radio = gr.Radio(label="Shape of the result", choices=list(get_args(Shape)), value="16:9")
                        with gr.Group(visible=False) as margin_group, gr.Row():
                            left: gr.Number = gr.Number(label="Left, px", value=0, precision=0, minimum=0, min_width=70)
                            right: gr.Number = gr.Number(label="Right, px", value=0, precision=0, minimum=0, min_width=70)
                            top: gr.Number = gr.Number(label="Top, px", value=0, precision=0, minimum=0, min_width=70)
                            bottom: gr.Number = gr.Number(label="Bottom, px", value=0, precision=0, minimum=0, min_width=70)
                        place: gr.Slider = gr.Slider(label="Place of the source", minimum=0, maximum=1, step=0.05, value=0.5, info="0 is left or top, 1 is right or bottom.")
                        plan: gr.Image = gr.Image(label="The result's shape; H3 draws the hatched part", interactive=False, height=220, buttons=[])
                        prompt: gr.Textbox = gr.Textbox(
                            label="Prompt (optional)", lines=2, placeholder="What the scene shows, also beyond its edges: a street with old houses and trees."
                        )
                        with gr.Accordion("More: quality and seed", open=False):
                            quality: gr.Radio = gr.Radio(label="Quality", choices=list(get_args(Quality)), value="fast", info="Fine draws in 20 steps, about 5 times slower.")
                            seed: gr.Number = gr.Number(label="Seed", value=1, precision=0, minimum=0)
                    with gr.Tab("Outputs", id="outputs"):
                        summary: gr.Markdown = gr.Markdown("No run yet.", elem_id="run-summary")
                        result: gr.Video = gr.Video(label="Result", interactive=False, visible=False)
                with gr.Row(elem_id="run-row"):
                    run_button: gr.Button = gr.Button("Run", variant="primary")
                    stop_button: gr.Button = gr.Button("Stop", variant="stop")
                status: gr.Markdown = gr.Markdown(READY, elem_id="run-status")
            with gr.Column(scale=3):
                viewer: Rerun = Rerun(
                    streaming=True, panel_states={"time": "collapsed", "blueprint": "hidden", "selection": "hidden"}, height="100%", elem_id="viewer"
                )
        settings: list[gr.components.Component] = [video, shape, place, left, right, top, bottom, prompt, seed, quality]
        shape.change(lambda name: (gr.update(visible=name == "margins"), gr.update(visible=name != "margins")), shape, [margin_group, place], queue=False)
        for setting in (video, shape, place, left, right, top, bottom, quality):
            setting.change(show_plan, settings, [plan, status], queue=False, show_progress="hidden")
        run_button.click(  # the file of the last run goes: this one can fail
            lambda: (gr.Tabs(selected="outputs"), "No result yet.", gr.update(value=None, visible=False)), outputs=[tabs, summary, result], queue=False
        ).then(run_app, inputs=settings, outputs=[viewer, status, result, summary], concurrency_limit=MAX_RUNS)
        stop_button.click(request_stop, queue=False)  # no `cancels`: the cancelled run would write its last status over ours
    return demo


def main(config: Config) -> None:
    """Serve the app, one run at a time."""
    global FILES
    FILES = AppFiles(config.results)
    FILES.prepare()
    fetch("fl2va", [FL2V_TURBO])
    demo: gr.Blocks = build()
    demo.queue(max_size=MAX_RUNS)
    assets: Path = Path(__file__).parent
    demo.launch(
        server_name=config.server_name,
        server_port=config.server_port,
        ssr_mode=False,
        css=f"{APP_CSS}\n{(assets / 'page.css').read_text()}",
        head=f"{DARK_HEAD}\n<script>{(assets / 'paste.js').read_text()}</script>",
        show_error=True,
        app_kwargs=rerun_web_assets_kwargs(),
    )
