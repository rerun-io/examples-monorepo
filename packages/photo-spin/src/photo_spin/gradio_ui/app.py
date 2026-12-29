"""The photo-spin app: drop a photo of a person, press Spin, watch the turntable video in the embedded Rerun viewer.

A run is :func:`photo_spin.apis.run.run`, the CLI's code. This module adds the widgets, a worker thread and the pump that
moves the recording's bytes into the viewer. Each part has a switch; a part that is ready for the same photo and settings is
not run again, for as long as the page is open. A model loads with the first step that needs it and stays in RAM; between
two runs the GPU is almost empty. The look is our apps' shared one (:mod:`simplecv.app_theme`).
"""

import functools
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Generator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeAlias

import gradio as gr
import rerun as rr
from gradio_rerun import Rerun
from gradio_rerun.commands import set_time
from simplecv.app_theme import APP_CSS, DARK_HEAD, EXAMPLES_PER_PAGE, app_title, run_table
from simplecv.rerun_web_assets import rerun_web_assets_kwargs

from photo_spin.apis.download import EXAMPLES, EXAMPLES_DIR
from photo_spin.apis.run import RunResult, SpinConfig, run
from photo_spin.rerun_log import TIMELINE
from photo_spin.results import Results, VideoKey
from photo_spin.spin import ORIENTATIONS, Models, Orientation, free_gpu
from photo_spin.steps import LABELS, Steps, plan_line, resolve

# Beartype runs only under pytest; its violations must not become a message in the page.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

RUNS_DIR: Path = EXAMPLES_DIR.parent / "app-runs"
"""One directory per run: the videos and the frames. The app deletes nothing."""
SERVED: tuple[Path, ...] = (EXAMPLES_DIR,)
"""What anyone may fetch by path. Not the runs: they hold photos of people. A page gets copies of its own files; their addresses hold a
hash of the content, so another page can fetch one only if it is given the address."""
MAX_RUNS: int = 8
"""Runs that are open at once: one works, the others wait in :func:`run_app`, where they show it and Stop reaches them; one more is refused."""
PUMP_SECONDS: float = 0.2
"""How often new recording bytes go to the viewer."""
READY: str = "Drop a photo, or pick an example, then press Spin."
DESCRIPTION: str = (
    app_title("Photo Spin") + "\n\n"
    "One photo of a person becomes a cut-out, a turntable video, masks and a 3D view; switch on the parts that you want. "
    "**Pick an example or drop a photo, then press Spin.** One person, full body, works best. The side that the photo does not show is a guess: "
    "another seed gives another guess."
)

Update: TypeAlias = str | dict[str, object]
"""A component's new value or properties; ``gr.skip()`` for no change."""
RunYield: TypeAlias = tuple[bytes | None | dict[str, object], Update, Update, Update]
"""One step of a run: Rerun bytes (or a command to the viewer), the status, the summary and the files to download."""


@dataclass(frozen=True, slots=True)
class Config:
    """Serve the photo-spin app."""

    server_name: str = "127.0.0.1"
    """Interface on which Gradio listens."""
    server_port: int | None = None
    """HTTP port; by default the first free one from 7860."""


class RunStopped(Exception):
    """The user pressed Stop, or closed the page."""


class _RunSlot:
    """One run at a time. The worker frees the slot when it has really ended, which can be after its page has gone."""

    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.stops: set[tuple[str | None, threading.Event]] = set()
        """The page and the stop event of every open run, so that Stop ends only runs of the page that pressed it."""
        self._stops_lock: threading.Lock = threading.Lock()

    def enter(self, page: str | None) -> threading.Event | None:
        """The stop event of one more run; None when :data:`MAX_RUNS` are open."""
        with self._stops_lock:
            if len(self.stops) >= MAX_RUNS:
                return None
            stop: threading.Event = threading.Event()
            self.stops.add((page, stop))
            return stop

    def leave(self, page: str | None, stop: threading.Event) -> None:
        """Forget a run, and stop its worker if it still runs."""
        stop.set()
        with self._stops_lock:
            self.stops.discard((page, stop))

    def stop_page(self, page: str | None) -> None:
        """Ask all runs of a page to stop."""
        with self._stops_lock:
            for owner, stop in self.stops:
                if owner == page:
                    stop.set()


SLOT: _RunSlot = _RunSlot()


@functools.cache
def models() -> Models:
    """The models of this process; each loads with the first step that needs it."""
    return Models()


def fit_switches(
    photo: str | None,
    seed: int | float,
    orientation: Orientation,
    cut_out: bool,
    video: bool,
    masks: bool,
    scene: bool,
    follow: bool,
    results: Results,
    switched_off: bool,
) -> tuple[bool, bool, bool, bool, str]:
    """After a change: the four switches, made to fit together, and what Spin would do now."""
    steps: Steps = Steps(cut_out, video, masks, scene)
    key: VideoKey | None = (
        None if photo is None else SpinConfig(Path(photo), seed=int(seed or 0), orientation=orientation, follow_body=follow, steps=steps).key()
    )
    steps, note = resolve(steps, frozenset() if key is None else results.done(key, steps), switched_off)
    if key is not None:
        key = key._replace(cut_out=steps.cut_out, follow=follow and steps.cut_out)
    done = frozenset() if key is None else results.done(key, steps)  # which video counts depends on the switches
    new_body: bool = follow and steps.cut_out and (key is None or (key.photo, orientation) not in results.bodies)
    line: str = plan_line(steps, done, models().video_model_loaded, new_body)
    if follow and steps.video and not steps.cut_out:
        line += " Without the cut-out the video follows no 3D body."
    return steps.cut_out, steps.video, steps.masks, steps.scene, f"{note} {line}".strip()


def run_app(
    photo: str | None,
    seed: int | float,
    orientation: Orientation,
    cut_out: bool,
    video: bool,
    masks: bool,
    scene: bool,
    follow: bool,
    page_results: Results,
    request: gr.Request,
) -> Generator[RunYield, None, None]:
    """Run the parts in a worker thread and pump the recording into the viewer until it ends. New results go into ``page_results``."""
    skip: dict[str, object] = gr.skip()
    if photo is None:
        yield None, "Choose a photo first.", skip, skip
        return
    steps: Steps = Steps(cut_out, video, masks, scene)
    if not steps.on():
        yield None, "Switch on at least one part.", skip, skip
        return
    stop: threading.Event | None = SLOT.enter(request.session_hash)
    if stop is None:
        yield None, "Too many runs are waiting. Try again in a few minutes.", skip, skip
        return
    try:
        yield from _run_in_turn(SpinConfig(Path(photo), seed=int(seed or 0), orientation=orientation, follow_body=follow, steps=steps), page_results, stop)
    finally:
        SLOT.leave(request.session_hash, stop)  # a closed page ends this generator: its worker stops at the next step and frees the slot


def _run_in_turn(settings: SpinConfig, page_results: Results, stop: threading.Event) -> Generator[RunYield, None, None]:
    """Wait for the slot, then do the run of :func:`run_app`."""
    skip: dict[str, object] = gr.skip()
    results: list[RunResult] = []
    errors: list[Exception] = []
    stages: list[str] = ["Starting"]
    config: SpinConfig = replace(settings, output_dir=RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}")
    recording: rr.RecordingStream = rr.RecordingStream("photo-spin", recording_id=uuid.uuid4())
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
                with recording:
                    results.append(run(config, models(), page_results, on_stage))
            except RunStopped:
                pass
            except Exception as error:
                failed(error)
            free_gpu()  # after the except blocks: a live error holds on to what its frames hold
            recording.flush()
        except Exception as error:
            failed(error)
        finally:
            SLOT.lock.release()

    worker: threading.Thread = threading.Thread(target=work, name=f"photo-spin-{config.output_dir.name}", daemon=True)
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
        yield rest, f"Failed: {errors[0]}", f"Failed: {errors[0]}", skip
        return
    if not results:
        yield rest, f"Stopped after {seconds:.0f} s.", "Stopped.", skip
        return
    files: list[str] = [str(path) for path in results[0].files]
    ran: str = ", ".join(LABELS[name] for name in results[0].ran) or "nothing, all was ready"
    rows: list[tuple[str, str]] = [("Photo", config.image.name), ("Seed", str(config.seed)), ("Ran", ran), ("Elapsed", f"{seconds:.0f} s")]
    if results[0].body_note:
        rows.append(("3D body", results[0].body_note))
    if results[0].note:
        rows.append(("3D", results[0].note))
    summary: str = run_table(rows)
    yield rest, f"Done in {seconds:.0f} s.", summary, gr.update(value=files, visible=True)
    # A separate step: the finished layout must reach the viewer before the command to play.
    yield dict(set_time(TIMELINE, duration=0.0, play=True)), skip, skip, skip


def request_stop(request: gr.Request) -> None:
    """Ask this page's runs to stop, the waiting ones too. A run reports it itself, at its next step."""
    SLOT.stop_page(request.session_hash)


def build(examples: list[Path] | None = None) -> gr.Blocks:
    """The page: the photo, its settings, Spin, Stop and the status on the left; the streaming Rerun viewer on the right.

    Args:
        examples: The example photos; None: those that ``_photo-spin-download`` fetches.
    """
    photos: list[Path] = examples if examples is not None else [EXAMPLES_DIR / name for name in EXAMPLES]
    with gr.Blocks(title="Rerun × Photo Spin", fill_width=True, fill_height=True) as demo:
        gr.Markdown(DESCRIPTION, elem_id="app-description")
        with gr.Row(elem_id="main-row", equal_height=False, scale=1):
            with gr.Column(scale=1, min_width=360, elem_id="left-column"):
                with gr.Tabs(selected="input") as tabs:
                    with gr.Tab("Input", id="input"):
                        photo: gr.Image = gr.Image(label="Photo", type="filepath", sources=["upload", "clipboard"], height=200)
                        with gr.Group(elem_id="parts"):
                            cut_out: gr.Checkbox = gr.Checkbox(label="1. Remove the background of the photo", value=True)
                            video: gr.Checkbox = gr.Checkbox(label="2. Make the spinning video", value=True)
                            follow: gr.Checkbox = gr.Checkbox(
                                label="Follow a 3D body (depth + pose)", value=True, info="For the video: one even turn. Needs part 1.", elem_id="follow-body"
                            )
                            masks: gr.Checkbox = gr.Checkbox(label="3. Remove the background of the video", value=True)
                            scene: gr.Checkbox = gr.Checkbox(label="4. 3D: cameras, depth and points", value=True)
                        with gr.Accordion("More: seed and orientation", open=False):
                            seed: gr.Number = gr.Number(label="Seed", value=42, precision=0, minimum=0)
                            orientation: gr.Radio = gr.Radio(
                                label="Orientation", choices=list(ORIENTATIONS), value="auto", info="Auto takes the one that shows the person larger."
                            )
                        gr.Examples(
                            examples=[[str(path)] for path in photos], inputs=[photo], examples_per_page=EXAMPLES_PER_PAGE, cache_examples=False, elem_id="examples"
                        )
                    with gr.Tab("Outputs", id="outputs"):
                        summary: gr.Markdown = gr.Markdown("No run yet.", elem_id="run-summary")
                        files: gr.File = gr.File(label="Files of the parts that are on", file_count="multiple", interactive=False, visible=False)
                with gr.Row(elem_id="run-row"):
                    run_button: gr.Button = gr.Button("Spin", variant="primary")
                    stop_button: gr.Button = gr.Button("Stop", variant="stop")
                status: gr.Markdown = gr.Markdown(READY, elem_id="run-status")
            with gr.Column(scale=3):
                viewer: Rerun = Rerun(
                    streaming=True, panel_states={"time": "collapsed", "blueprint": "hidden", "selection": "hidden"}, height="100%", elem_id="viewer"
                )
        page_results: gr.State = gr.State(Results())
        parts: list[gr.Checkbox] = [cut_out, video, masks, scene]
        settings: list[gr.components.Component] = [photo, seed, orientation, *parts, follow, page_results]
        updates: dict[str, Any] = {"inputs": settings, "outputs": [*parts, status], "show_progress": "hidden", "queue": False}
        for part in parts:  # input: only the user's own changes, not ours

            def switched(*values: Any, index: int = settings.index(part)) -> tuple[bool, bool, bool, bool, str]:
                return fit_switches(*values, switched_off=not values[index])

            part.input(switched, **updates)
        for setting in (photo, seed, orientation):
            setting.change(lambda *values: fit_switches(*values, switched_off=False), **updates)
        follow.input(lambda *values: fit_switches(*values, switched_off=False), **updates)
        run_button.click(  # the files of the last run go: this one can fail
            lambda: (gr.Tabs(selected="outputs"), "No result yet.", gr.update(value=None, visible=False)), outputs=[tabs, summary, files], queue=False
        ).then(
            run_app, inputs=settings, outputs=[viewer, status, summary, files], concurrency_limit=None  # run_app has its own limit
        )
        stop_button.click(request_stop, queue=False)  # no `cancels`: the cancelled run would write its last status over ours
    return demo


def main(config: Config) -> None:
    """Serve the app, one run at a time."""
    demo: gr.Blocks = build()
    demo.queue()
    demo.launch(
        server_name=config.server_name,
        server_port=config.server_port,
        ssr_mode=False,
        allowed_paths=[str(path) for path in SERVED],
        css=APP_CSS,
        head=DARK_HEAD,
        show_error=True,
        app_kwargs=rerun_web_assets_kwargs(),
    )
