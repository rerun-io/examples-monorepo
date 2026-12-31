"""The 4DAnyone app: pick a clip, press Run, watch the phases stream into the embedded Rerun viewer.

The run is :class:`fdanyone_rerun.stream.RunStreamer`, the same core as ``fdanyone-run``; this module only adds
the widgets, a worker thread and the byte pump into the viewer. The widgets start at a short training run
(:data:`APP_STEPS`); everything else, the MoGe-2 prior included, is the CLI's default.

The page has our apps' shared look and layout (:mod:`simplecv.app_theme`): Input and Outputs tabs, Run, Stop and the status
on the left, the viewer filling the rest of the window. When the browser has no WebGPU, a notice above the viewer says so
(the gsplat renderer needs it).
"""

import dataclasses
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from collections import deque
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import gradio as gr
import rerun as rr
from gradio_rerun import Rerun
from simplecv.app_theme import APP_CSS, DARK_HEAD, EXAMPLES_PER_PAGE, app_title, run_table
from simplecv.rerun_web_assets import rerun_web_assets_kwargs
from simplecv.run_record import start_run

from fdanyone.errors import RunCancelled
from fdanyone_rerun.assets import EXAMPLE_VIDEO, PACKAGE_ROOT
from fdanyone_rerun.core import RunConfig, free_gpu
from fdanyone_rerun.gradio_ui.camera_layouts import CAMERA_LAYOUTS, DEFAULT_LAYOUT, CameraLayout, preview_js, settings_js, write_preview
from fdanyone_rerun.layers import LayerTarget, RunLayers, merge_layers
from fdanyone_rerun.person4d import PersonConfig, PersonSummary
from fdanyone_rerun.stream import RunStreamer

APPLICATION_ID: str = "fdanyone-rerun"
RUNS_DIR: Path = PACKAGE_ROOT / "data" / "app-runs"
"""``<segment>.rrd`` per click: the recording the viewer showed, 4D person (Animated SOG) included."""
PUMP_SECONDS: float = 0.5
"""How often new recording bytes go to the viewer."""
RUN_LOG_LINES: int = 100
"""Lines the run log keeps."""
APP_STEPS: int = 5_000
"""The steps setting's start value: a short training run (the CLI's default is :class:`PersonConfig`'s)."""
PRIOR_INFO: str = (
    "MoGe-2 depth and normals on every view shape the person's surface: on the 18-view example the held-out normal error "
    "falls from 30° to 16° at the same PSNR. Uses up to 11 GB of GPU memory; turn it off for a faster run."
)
"""The prior setting's hint: what it adds and what it costs."""
READY: str = "Upload a clip of one person (at least 121 frames), or pick an example, then press Run."
DESCRIPTION: str = (
    app_title("4DAnyone") + "\n\n"
    "One casual video of a person becomes synchronized videos from new cameras around them "
    "([4DAnyone](https://github.com/ant-research/4DAnyone)-Turbo), then a 4D Gaussian model of the person trains on those views "
    "([Open4DGS](https://github.com/ASU-NEM-Labs/open4dgs-trigs) TRiGS) and plays in 3D. **Pick an example or upload a clip, then "
    "press Run:** motion recovery, the views as they denoise, the camera rig, then the person training (the example takes about 3.5 min on "
    "an RTX 5090)."
)
"""Markdown above the app: Rerun's wordmark, then two short lines."""
NO_WEBGPU: str = (
    "<b>This browser has no WebGPU</b>, so the viewer cannot run the gsplat renderer: the 4D person is drawn with "
    "Rerun's basic splats and looks blurry. On Linux Chrome: enable <code>chrome://flags/#enable-vulkan</code> and "
    "relaunch. Or download the run's recording and open it in the native canonical viewer "
    "(<code>rerun-canonical &lt;run&gt;.rrd</code>)."
)
"""Shown above the viewer when the page finds no WebGPU adapter (the gsplat renderer needs WebGPU's compute limits)."""
WEBGPU_CHECK_JS: str = (
    "async () => { const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;"
    " if (adapter) return; const block = document.getElementById('webgpu-notice-block');"
    " const notice = document.getElementById('webgpu-notice'); if (!block || !notice) return;"
    f" notice.innerHTML = {json.dumps(NO_WEBGPU)}; block.style.display = 'block'; }}"
)
"""Runs once when the page loads: fills ``#webgpu-notice`` and shows its block when ``navigator.gpu`` gives no adapter."""
NOTICE_CSS: str = """
#webgpu-notice-block { display: none; }
#webgpu-notice { padding: 0.6rem 0.8rem; margin-bottom: 0.4rem; border: 1px solid #b45309; border-radius: var(--radius-lg);
    background: #2a1a05; color: #fde68a; font-size: 0.9rem; }
/* One column (a tablet held upright): the viewer goes on top, so the cameras of a picked layout are in sight. */
@media (max-width: 800px) { #main-row > .column:has(#viewer) { order: -1; } }
"""
"""The WebGPU notice and the narrow page's order, on top of :data:`simplecv.app_theme.APP_CSS`; its block takes no room until the check shows it."""

Update: TypeAlias = str | dict[str, object]
"""A Markdown or Textbox value, or ``gr.skip()`` (no change)."""
RunYield: TypeAlias = tuple[bytes | None, Update, Update, Update, bool | dict[str, object]]
"""One step of a run: Rerun bytes, the status box, the Outputs summary, the run log, and whether the viewer shows a run."""


@dataclass(frozen=True, slots=True)
class Config:
    """Serve the 4DAnyone app."""

    server_name: str = "127.0.0.1"
    """Interface on which Gradio listens."""
    server_port: int = 7873
    """Gradio HTTP port."""
    gpu_lock: Path | None = None
    """On a shared GPU host: a lock file held exclusively (flock) around each run, never while the app idles. Wrapping
    the whole app in ``flock`` would hold the GPU for the app's lifetime and block every other job."""


class _RunSlot:
    """One run on the GPU at a time. The slot is taken before a run's worker starts and released by that worker only
    when its run has returned: the prefetch closed, the stage's models freed and the observers detached. A Stop
    ends the request at once, so the slot, not Gradio's queue, keeps the next run out until then."""

    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.worker: threading.Thread | None = None
        """The worker of the latest run; Stop reports "Stopping…" while it is alive."""
        self.gpu_lock: Path | None = None
        """``Config.gpu_lock``."""
        self.recording: Path | None = None
        """The latest finished run's saved recording (offered for download)."""
        self.stop: threading.Event | None = None
        """The latest run's stop event. Stop sets it itself: cancelling the Gradio event does not close the run's
        generator, so the generator's ``finally`` cannot be relied on to stop the worker."""


SLOT: _RunSlot = _RunSlot()


def example_videos() -> list[Path]:
    """The example clips ``_fdanyone-download`` fetches, the README's first."""
    return sorted(EXAMPLE_VIDEO.parent.glob("*.mp4"), key=lambda path: path != EXAMPLE_VIDEO)


def summary_table(views: int, wall_s: float, person: PersonSummary | None, saved: Path) -> str:
    """The Outputs tab's table of a finished run."""
    rows: list[tuple[str, str]] = [("Views", f"{views}"), ("Elapsed", f"{wall_s:.0f} s")]
    if person is not None:
        rows += [
            ("4D person", f"{person.rows:,} Gaussians, {person.steps:,} steps at {person.it_per_s:.0f} it/s"),
            ("Animated SOG", f"{person.asog_bytes / 1e6:.1f} MB in the recording"),
        ]
    rows.append(("Recording", f"`{saved.name}`"))
    return run_table(rows)


def _release(gpu_lock: int | None) -> None:
    """Free the GPU flock (when held) and the run slot."""
    if gpu_lock is not None:
        os.close(gpu_lock)
    SLOT.lock.release()


def _wait_in_line(gpu_lock: int, stop: threading.Event) -> bool:
    """Take the flock on the open file ``gpu_lock`` in turn; False when ``stop`` was set first.

    A ``LOCK_NB`` poll never gets the lock while other jobs stand in the kernel's line for it, and a blocking
    :func:`fcntl.flock` cannot be cancelled. So a child process stands in line: the lock belongs to the open file, which
    it shares with us, so we hold the lock when the child exits, and killing the child gives up the place.
    """
    waiter: subprocess.Popen[bytes] = subprocess.Popen(["flock", "--exclusive", str(gpu_lock)], pass_fds=(gpu_lock,))
    while waiter.poll() is None:
        if stop.wait(PUMP_SECONDS):
            waiter.kill()
            waiter.wait()
            return False
    if waiter.returncode != 0:
        raise subprocess.CalledProcessError(waiter.returncode, waiter.args)
    return True


def run_app(
    video: str | None, layout: str, seed: int | float, train: bool, steps: int | float, prior: bool
) -> Generator[RunYield, None, None]:
    """Run 4DAnyone on ``video`` (then train its 4D person) in a worker thread and pump the recording into the viewer
    until it ends; the status line shows the newest progress line, the run log all of them (newest first). ``layout``: a
    name of :data:`CAMERA_LAYOUTS`."""
    skip: dict[str, object] = gr.skip()
    if video is None:
        yield None, "Choose a video first.", skip, skip, skip
        return
    choice: CameraLayout = CAMERA_LAYOUTS[layout]
    config: RunConfig = RunConfig(video=Path(video), layout=choice.layout, seed=int(seed))
    person: PersonConfig | None = dataclasses.replace(PersonConfig().with_steps(int(steps)), prior=prior) if train and choice.trains else None
    while not SLOT.lock.acquire(timeout=PUMP_SECONDS):
        yield b"", "Waiting for the previous run to stop…", skip, skip, skip
    # The slot is ours, and the worker's as soon as it starts: it waits for the GPU too, because a Stop leaves this
    # generator where it is, and whatever it held would stay held.
    SLOT.recording = None
    saved: Path = RUNS_DIR / f"{config.segment}.rrd"
    # Each stage's stream writes its layer file and the bytes the viewer gets (one byte stream per stage stream).
    streams: list[rr.BinaryStream] = []

    def live(recording: rr.RecordingStream) -> list[rr.BinaryStream]:
        streams.append(recording.binary_stream())
        return [streams[-1]]

    stop: threading.Event = threading.Event()
    queued: threading.Event = threading.Event()
    """Set while another job holds the GPU."""
    streamer: RunStreamer | None = None
    layers: RunLayers | None = None
    """The run and its layer files, once it has the GPU."""
    started: float = time.perf_counter()
    errors: list[BaseException] = []

    def work() -> None:
        nonlocal streamer, layers, started
        gpu_lock: int | None = None
        try:
            if SLOT.gpu_lock is not None:
                gpu_lock = os.open(SLOT.gpu_lock, os.O_RDWR | os.O_CREAT, 0o664)
                try:
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    queued.set()
                    if not _wait_in_line(gpu_lock, stop):
                        return
                    queued.clear()
            started = time.perf_counter()  # the wait is not the run's time
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            target: LayerTarget = LayerTarget(output_dir=RUNS_DIR, dataset=APPLICATION_ID, catalog_url=None)
            layers = RunLayers(config.segment, target, live, start_run(config, source=Path(__file__)))
            run: RunStreamer = RunStreamer(config, layers, previews=True, person=person)
            run.stop = stop
            streamer = run
            run.run()
        except RunCancelled:
            pass  # a Stop; keeping it would keep its frames, the trainer's GPU memory among them, alive
        except BaseException as error:  # re-raised by the generator below, beartype violations included
            traceback.clear_frames(error.__traceback__)  # the trace stays; the frames' tensors go
            errors.append(error)
        finally:
            free_gpu()  # a stopped or failed run leaves no cached GPU memory to the next job
            _release(gpu_lock)

    worker: threading.Thread = threading.Thread(target=work, name=f"fdanyone-{config.run_id}", daemon=True)
    try:
        worker.start()
    except BaseException:
        SLOT.lock.release()
        raise
    SLOT.worker = worker
    SLOT.stop = stop
    logged: int = 0
    lines_shown: deque[str] = deque(maxlen=RUN_LOG_LINES)

    def log_text() -> Update:
        """The run log textbox after this poll: new progress lines stamped with the seconds since Run, newest first."""
        nonlocal logged
        new: list[str] = streamer.messages[logged:] if streamer is not None else []
        if not new:
            return skip
        logged += len(new)
        stamp: float = time.perf_counter() - started
        lines_shown.extendleft(f"{stamp:6.1f} s  {line}" for line in new)
        return "\n".join(lines_shown)

    def pending() -> bytes:
        """The viewer's new bytes: every stage stream's, in the order the stages opened."""
        return b"".join(stream.read() or b"" for stream in list(streams))

    try:
        while worker.is_alive():
            worker.join(PUMP_SECONDS)
            if queued.is_set():
                yield b"", "Waiting for the GPU (another job holds it)…", skip, skip, skip
                continue
            latest: str = streamer.messages[-1] if streamer is not None and streamer.messages else "starting"
            yield pending(), f"{latest} ({time.perf_counter() - started:.0f} s)", skip, log_text(), streamer is not None
        wall_s: float = time.perf_counter() - started
        if errors and (streamer is None or layers is None or streamer.views_kept == 0):
            raise errors[0]
        if stop.is_set() or streamer is None or layers is None:
            yield pending(), f"Stopped after {wall_s:.0f} s", "Stopped.", log_text(), skip
            return
        merge_layers(layers, saved, streamer.final_layout)  # one file to download: every layer of the run
        shutil.rmtree(layers.directory)  # the app registers nothing: the merged file is the run's one copy
        SLOT.recording = saved
        views_made: int = config.layout.num_views
        if errors:  # it failed while making the views, but some were finished
            views_made = streamer.views_kept
        done: str = f"Done in {wall_s:.0f} s: {views_made} views{' and the 4D person' if person is not None else ''}."
        if errors:
            reason: str = str(errors[0]).partition("\n")[0] or type(errors[0]).__name__
            done = f"The run failed after {wall_s:.0f} s: {reason} The {views_made} of {config.layout.num_views} views it had finished are kept."
        elif streamer.person_error is not None:
            done = f"The {views_made} views are done ({wall_s:.0f} s), but the 4D person could not be trained: {streamer.person_error}"
        yield (
            pending(),
            done,
            summary_table(views_made, wall_s, streamer.person_summary, saved),
            log_text(),
            True,
        )
    finally:
        # A closed page ends this generator (a Stop sets the stop event in stop_status): the worker stops its subprocess
        # at once, the rest at the next stage, denoising step or training step, and frees the slot when it has.
        stop.set()


def latest_recording() -> gr.File:
    """The download box: shown with the latest finished run's recording, hidden until there is one."""
    path: Path | None = SLOT.recording if SLOT.recording is not None and SLOT.recording.is_file() else None
    return gr.File(value=str(path) if path is not None else None, visible=path is not None)


def stop_status() -> Iterator[str]:
    """Stop the latest run (its worker stops the subprocess at once, the rest at the next stage, denoising step or
    training step); the status line says "Stopping…" until the worker has exited."""
    if SLOT.stop is not None:
        SLOT.stop.set()
    worker: threading.Thread | None = SLOT.worker
    while worker is not None and worker.is_alive():
        yield "Stopping…"
        worker.join(PUMP_SECONDS)
    yield "Stopped."


def build(examples: list[Path] | None = None) -> gr.Blocks:
    """The shared app layout: Input and Outputs tabs, Run, Stop and the status on the left; the WebGPU notice and the
    streaming Rerun viewer on the right. Serve it with :func:`launch` (its look comes with the launch).

    Args:
        examples: The example clips; None: :func:`example_videos`.
    """
    clips: list[Path] = examples if examples is not None else example_videos()
    # Gradio copies the file into its cache as it builds the viewer.
    preview: Path = Path(tempfile.mkdtemp(prefix="fdanyone-layouts-")) / "layouts.rrd"
    write_preview(preview)
    # fill_width: Gradio caps the page at 1,536 px otherwise; fill_height with the main row's scale=1: the row takes the
    # height the header leaves (simplecv.app_theme), so the page fits the window.
    with gr.Blocks(title="Rerun × 4DAnyone", fill_width=True, fill_height=True) as demo:
        gr.Markdown(DESCRIPTION, elem_id="app-description")
        with gr.Row(elem_id="main-row", equal_height=False, scale=1):
            with gr.Column(scale=1, min_width=360, elem_id="left-column"):
                with gr.Tabs(selected="input") as tabs:
                    with gr.Tab("Input", id="input"):
                        # format=None: Gradio hands the upload over as it is.
                        video: gr.Video = gr.Video(
                            value=str(clips[0]) if clips else None, label="Source clip", sources=["upload"], format=None, elem_id="source-video"
                        )
                        layout: gr.Dropdown = gr.Dropdown(label="Camera layout", choices=list(CAMERA_LAYOUTS), value=DEFAULT_LAYOUT, info=CAMERA_LAYOUTS[DEFAULT_LAYOUT].hint, elem_id="layout")
                        with gr.Accordion("Advanced settings", open=False):
                            seed: gr.Number = gr.Number(label="Seed", value=RunConfig().seed, precision=0)
                            train: gr.Checkbox = gr.Checkbox(label="Train the 4D person after the views", value=True)
                            steps: gr.Number = gr.Number(label="Training steps", value=APP_STEPS, precision=0, minimum=100)
                            prior: gr.Checkbox = gr.Checkbox(label="Depth + normal prior (MoGe-2)", value=PersonConfig().prior, info=PRIOR_INFO)
                        gr.Examples(
                            examples=[[str(path)] for path in clips], inputs=[video], examples_per_page=EXAMPLES_PER_PAGE, cache_examples=False, elem_id="examples"
                        )
                    with gr.Tab("Outputs", id="outputs"):
                        run_summary: gr.Markdown = gr.Markdown("No run yet.", elem_id="run-summary")
                        recording: gr.File = gr.File(
                            label="Recording (.rrd)", interactive=False, visible=False, elem_id="recording"
                        )
                        run_log: gr.Textbox = gr.Textbox(
                            label="Run log (newest first)", lines=8, max_lines=8, autoscroll=False, interactive=False, elem_id="run-log"
                        )
                with gr.Row(elem_id="run-row"):
                    run_button: gr.Button = gr.Button("Run", variant="primary")
                    stop_button: gr.Button = gr.Button("Stop", variant="stop")
                status: gr.Markdown = gr.Markdown(READY, elem_id="run-status")
            with gr.Column(scale=3):
                gr.HTML('<div id="webgpu-notice"></div>', padding=False, elem_id="webgpu-notice-block")
                run_shows: gr.Checkbox = gr.Checkbox(value=False, visible="hidden", elem_id="run-shows")
                viewer: Rerun = Rerun(
                    value=preview, streaming=True, panel_states={"time": "collapsed", "blueprint": "hidden", "selection": "hidden"}, height="100%", elem_id="viewer"
                )
        run_event = run_button.click(lambda: gr.Tabs(selected="outputs"), outputs=[tabs]).then(
            run_app, inputs=[video, layout, seed, train, steps, prior], outputs=[viewer, status, run_summary, run_log, run_shows]
        )
        # In the browser alone (no fn): the cameras of a pick show at once, however far away the server is.
        gr.on([demo.load, layout.change], fn=None, js=preview_js(), inputs=[layout, run_shows], outputs=[viewer])
        layout.change(fn=None, js=settings_js(), inputs=[layout], outputs=[layout, train])
        run_event.success(latest_recording, outputs=[recording])
        stop_button.click(stop_status, outputs=[status], cancels=[run_event])
    return demo


def launch(demo: gr.Blocks, config: Config) -> None:
    """Serve ``demo`` with the shared look (forced dark), one run at a time (the GPU holds one pipeline)."""
    SLOT.gpu_lock = config.gpu_lock
    demo.queue(max_size=1, default_concurrency_limit=1)
    demo.launch(
        server_name=config.server_name,
        server_port=config.server_port,
        ssr_mode=False,
        allowed_paths=[str(EXAMPLE_VIDEO.parent), str(RUNS_DIR)],
        css=APP_CSS + NOTICE_CSS,
        head=DARK_HEAD,
        js=WEBGPU_CHECK_JS,
        app_kwargs=rerun_web_assets_kwargs(),  # the viewer as a cached file: an iPad cannot load it from the component's script
        show_error=True,
    )
