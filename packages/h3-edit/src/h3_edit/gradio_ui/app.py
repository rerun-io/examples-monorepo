"""The outpainting app: drop or paste a video, choose a shape, press Run, and watch the result grow in the Rerun viewer.

A run is :func:`h3_edit.apis.outpaint.run`, the command line's code. This module adds the widgets, a worker thread and the
pump that moves the recording's bytes into the viewer, as in photo-spin's app.
"""

import contextlib
import functools
import os
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, get_args

import gradio as gr
import rerun as rr
from gradio_rerun import Rerun
from gradio_rerun.commands import set_time
from jaxtyping import UInt8
from minimax_h3.download import FL2V_TURBO, fetch
from numpy import ndarray
from simplecv.app_theme import APP_CSS, DARK_HEAD, app_title, run_table
from simplecv.rerun_web_assets import rerun_web_assets_kwargs

from h3_edit.apis.outpaint import MAX_FRAMES, OutpaintConfig, Quality, Shape, run, settings_of
from h3_edit.canvas import Margins, fit_canvas
from h3_edit.estimate import run_seconds, spoken
from h3_edit.gradio_ui.files import RESULTS, AppFiles, private_folder
from h3_edit.gradio_ui.preview import preview
from h3_edit.models import Models, free_gpu
from h3_edit.rerun_log import TIMELINE
from h3_edit.video import read_start

# Beartype runs only under pytest; its violations must not become a message in the page.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

MAX_RUNS: int = 8
"""Runs that are open at once: one works, the others wait."""
PUMP_SECONDS: float = 0.2
"""How often new recording bytes go to the viewer."""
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


class RunStopped(Exception):
    """The user pressed Stop, or closed the page."""


class _RunSlot:
    """One run at a time. The worker frees the slot when it has really ended, which can be after its page has gone."""

    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.stops: set[tuple[str | None, threading.Event]] = set()
        """The page and the stop event of every open run, so that Stop ends only runs of the page that pressed it."""
        self.ended: int = 0
        """Runs that have ended."""


SLOT: _RunSlot = _RunSlot()
FILES: AppFiles = AppFiles()
"""The folders of this process; :func:`main` sets them."""


@functools.cache
def models() -> Models:
    """The models of this process."""
    return Models()


def note_state(state: Literal["running", "idle"]) -> None:
    """Tell other programs, in the file ``$H3_APP_STATE``, that the app is in use; its time says when it was used last."""
    name: str | None = os.environ.get("H3_APP_STATE")
    if name is not None:
        Path(name).write_text(state)


def release_when_idle(seconds: float = IDLE_SECONDS) -> threading.Timer:
    """Unload the models later, unless a run is open then or has ended since."""
    runs: int = SLOT.ended

    def release() -> None:
        if SLOT.ended == runs and not SLOT.stops and SLOT.lock.acquire(blocking=False):
            try:
                models().release()
            finally:
                SLOT.lock.release()

    timer: threading.Timer = threading.Timer(seconds, release)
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
    if not SLOT.stops:
        note_state("idle")
    if video is None:
        return None, READY
    if not Path(video).is_file():
        return None, GONE
    config: OutpaintConfig = config_of(video, shape, place, left, right, top, bottom, prompt, seed, quality)
    try:
        start, count = read_start(config.video)
        if count > MAX_FRAMES:
            return None, f"The video has {count} frames; at most {MAX_FRAMES} are possible."
        height, width = start.frames.shape[2:]
        margins: Margins = config.margins((width, height))
        picture: UInt8[ndarray, "h w 3"] = preview(start.frames[0], margins)
        windows, seconds = run_seconds(fit_canvas((width, height), margins), count, settings_of(quality))
    except ValueError as error:
        return None, str(error)
    size: str = f"{width + margins.left + margins.right} × {height + margins.top + margins.bottom}"
    parts: str = "in one part" if windows == 1 else f"in {windows} parts"
    load: str = "" if models().loaded else " The first run also loads the model, about 1 min."
    return picture, f"{width} × {height} → {size}, {count} frames {parts}: about {spoken(seconds)}.{load}"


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
    """Run in a worker thread and pump the recording into the viewer until it ends."""
    if video is None:
        yield None, "Choose a video first.", gr.skip(), gr.skip()
        return
    if not Path(video).is_file():
        yield None, GONE, gr.skip(), gr.skip()
        return
    stop: threading.Event = threading.Event()
    SLOT.stops.add((request.session_hash, stop))
    try:
        note_state("running")
        FILES.used(Path(video))
        yield from _run_in_turn(config_of(video, shape, place, left, right, top, bottom, prompt, seed, quality), stop)
    finally:
        stop.set()  # a closed page ends this generator: its worker stops at the next step and frees the slot
        SLOT.stops.discard((request.session_hash, stop))
        SLOT.ended += 1
        if not SLOT.stops:
            note_state("idle")
            release_when_idle()


def _run_in_turn(config: OutpaintConfig, stop: threading.Event) -> Generator[RunYield, None, None]:
    """Wait for the slot, then do the run of :func:`run_app`."""
    skip: dict[str, object] = gr.skip()
    results: list[Path] = []
    errors: list[Exception] = []
    stages: list[str] = ["Starting"]
    recording: rr.RecordingStream = rr.RecordingStream("h3-edit", recording_id=uuid.uuid4())
    viewer_bytes: rr.BinaryStream = recording.binary_stream()

    def on_stage(line: str) -> None:
        if stop.is_set():
            raise RunStopped
        stages.append(line)

    def failed(error: Exception) -> None:
        """Hand an error to the generator below, beartype violations included."""
        traceback.print_exc()
        errors.append(error.with_traceback(None))  # the frames would keep a whole video on the GPU

    def work() -> None:
        try:
            try:
                private_folder(private_folder(config.output_dir.parent) / config.output_dir.name)
                with recording:
                    results.append(run(config, models(), on_stage))
            except RunStopped:
                pass
            except Exception as error:
                failed(error)
            with contextlib.suppress(OSError):  # the folder holds a result
                config.output_dir.rmdir()
            FILES.used(config.video)
            free_gpu()  # after the except blocks: a live error holds on to what its frames hold
            recording.flush()
        except Exception as error:
            failed(error)
        finally:
            SLOT.lock.release()
            if stop.is_set():  # the page can be gone for long: its own wait may be over already
                release_when_idle()

    worker: threading.Thread = threading.Thread(target=work, name=f"h3-edit-{config.output_dir.name}", daemon=True)
    while not SLOT.lock.acquire(timeout=PUMP_SECONDS):
        if stop.is_set():
            yield b"", "Stopped.", skip, skip
            return
        yield b"", "Waiting for the previous run to end…", skip, skip
    started: float = time.perf_counter()
    try:
        worker.start()
    except BaseException:
        SLOT.lock.release()  # only a worker that runs can do it
        raise
    while worker.is_alive():
        worker.join(PUMP_SECONDS)
        line: str = "Stopping after this step…" if stop.is_set() else f"{stages[-1]} ({time.perf_counter() - started:.0f} s)"
        yield viewer_bytes.read(), line, skip, skip
    seconds: float = time.perf_counter() - started
    rest: bytes | None = viewer_bytes.read()
    if errors:
        if BeartypeException and isinstance(errors[0], BeartypeException):
            raise errors[0]
        yield rest, f"Failed: {errors[0]}", skip, f"Failed: {errors[0]}"
        return
    if not results:
        yield rest, f"Stopped after {seconds:.0f} s.", skip, "Stopped."
        return
    rows: list[tuple[str, str]] = [("Video", config.video.name), ("Shape", config.shape), ("Seed", str(config.seed)), ("Elapsed", f"{seconds:.0f} s")]
    yield rest, f"Done in {seconds:.0f} s.", gr.update(value=str(FILES.for_page(results[0])), visible=True), run_table(rows)
    # A separate step: the finished frames must reach the viewer before the command to play.
    yield dict(set_time(TIMELINE, duration=0.0, play=True)), skip, skip, skip


def request_stop(request: gr.Request) -> None:
    """Ask this page's runs to stop, the waiting ones too. A run reports it itself, at its next step."""
    for page, stop in list(SLOT.stops):
        if page == request.session_hash:
            stop.set()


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
