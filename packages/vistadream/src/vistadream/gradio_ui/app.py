"""The VistaDream app: pick a photo, press Run, watch its 3D Gaussian scene grow in the embedded Rerun viewer.

A run is :class:`vistadream.api.single_img_pipeline.SingleImagePipeline`, the CLI's code. This module adds the widgets, a
worker thread and the pump that moves the recording's bytes into the viewer. The models load at the start of a run and go
at its end, so an idle app holds no model. The look is our apps' shared one (:mod:`simplecv.app_theme`).
"""

import fcntl
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import gradio as gr
import rerun as rr
from gradio_rerun import Rerun
from gradio_rerun.commands import set_time
from simplecv.app_theme import APP_CSS, DARK_HEAD, EXAMPLES_PER_PAGE, app_title, run_table

from vistadream.api.single_img_pipeline import FLIGHT_TIMELINE, Resolution, SceneConfig, SceneResult, SingleImagePipeline, Stage, free_gpu
from vistadream.ops.flux import FluxInpaintingConfig

# Beartype runs only under pytest; its violations must not become a message in the page.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

DATA_DIR: Path = Path(__file__).resolve().parents[3] / "data"
RUNS_DIR: Path = DATA_DIR / "app-runs"
"""One directory per run: the recording and the splats."""
PUMP_SECONDS: float = 0.15
"""How often new recording bytes go to the viewer."""
RUN_LOG_LINES: int = 100
STAGES: list[tuple[str, Stage]] = [
    ("Photo only", "no-outpaint"),
    ("+ outpainted border", "outpaint"),
    ("+ filled holes", "coarse"),
]
READY: str = "Upload a photo, or pick an example, then press Run."
DESCRIPTION: str = (
    app_title("VistaDream") + "\n\n"
    "One photo becomes a 3D Gaussian scene ([VistaDream](https://github.com/WHU-USI3DV/VistaDream)). FLUX Fill paints a border around the "
    "photo, MoGe estimates depth, and FLUX fills the holes that show from new views. **Pick an example or upload a photo, then press Run.** "
    "The scene is one photo deep: it looks right from near the photo's camera and falls apart from the side or behind."
)

Update: TypeAlias = str | dict[str, object]
"""A component's new value or properties; ``gr.skip()`` for no change."""
RunYield: TypeAlias = tuple[bytes | None | dict[str, object], Update, Update, Update, Update]
"""One step of a run: Rerun bytes (or a command to the viewer), the status, the summary, the run log and the files to download."""


@dataclass(frozen=True, slots=True)
class Config:
    """Serve the VistaDream app."""

    server_name: str = "127.0.0.1"
    """Interface on which Gradio listens."""
    server_port: int | None = None
    """HTTP port; by default the first free one from 7860."""
    gpu_lock: Path | None = None
    """On a shared GPU host: a lock file held (flock) around each run and never while the app is idle."""


class RunStopped(Exception):
    """The user pressed Stop, or closed the page."""


class _RunSlot:
    """One run at a time. The run's worker frees the slot when it has really ended, which can be after its page has gone."""

    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.stop: threading.Event = threading.Event()
        """The latest run's stop event."""
        self.gpu_lock: Path | None = None


SLOT: _RunSlot = _RunSlot()


def example_photos() -> list[Path]:
    """The office photo in this repository, then those that ``_vistadream-download-examples`` fetches."""
    return [DATA_DIR / "office" / "IMG_4029.jpg", *sorted((DATA_DIR / "examples").glob("*.*g"))]


def summary_table(result: SceneResult, wall_s: float) -> str:
    """The Outputs tab's table of a finished run: the scene, then every stage that took a second or more."""
    rows: list[tuple[str, str]] = [("Splats", f"{result.num_splats:,}"), ("Views filled", f"{result.num_filled}"), ("Elapsed", f"{wall_s:.0f} s")]
    return run_table(rows + [(stage, f"{seconds:.1f} s") for stage, seconds in result.seconds.items() if seconds >= 1.0])


def clear_frames(error: BaseException | None) -> None:
    """Drop the local variables, and with them the models, that a held error and the errors behind it keep alive."""
    while error is not None:
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__


def optimize_recording(path: Path) -> None:
    """Merge the many small chunks of a live recording, in place: the viewer's frame rate falls with their number.

    The recording stays as it is when that fails; the reason is on the terminal.
    """
    optimized: Path = path.with_suffix(".optimized.rrd")
    if subprocess.run(["rerun", "rrd", "optimize", "--output", str(optimized), str(path)], check=False).returncode == 0:
        optimized.replace(path)


def run_app(
    photo: str | None,
    stage: Stage,
    expansion_percent: int | float,
    n_frames: int | float,
    max_resolution: Resolution,
    num_steps: int | float,
    guidance: int | float,
) -> Generator[RunYield, None, None]:
    """Build the photo's scene in a worker thread and pump its recording into the viewer until it ends."""
    skip: dict[str, object] = gr.skip()
    if photo is None:
        yield None, "Choose a photo first.", skip, skip, skip
        return
    stop: threading.Event = threading.Event()
    SLOT.stop = stop  # from here on Stop means this run, also while it waits
    while not SLOT.lock.acquire(timeout=PUMP_SECONDS):
        if stop.is_set():
            yield b"", "Stopped.", skip, skip, skip
            return
        yield b"", "Waiting for the previous run to stop…", skip, skip, skip
    # The slot is ours: whatever fails before the worker owns it frees it (and the GPU lock) here.
    gpu_lock: int | None = None

    def release() -> None:
        if gpu_lock is not None:
            os.close(gpu_lock)
        SLOT.lock.release()

    results: list[SceneResult] = []
    errors: list[Exception] = []
    messages: list[tuple[float, str]] = []
    started: float = time.perf_counter()
    try:
        if SLOT.gpu_lock is not None:
            gpu_lock = os.open(SLOT.gpu_lock, os.O_RDWR | os.O_CREAT, 0o664)
            while True:
                try:
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if stop.is_set():
                        raise RunStopped from None
                yield b"", "Waiting for the GPU (another job holds it)…", skip, skip, skip
                time.sleep(PUMP_SECONDS)
        run_dir: Path = RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        run_dir.mkdir(parents=True)
        config: SceneConfig = SceneConfig(
            image_path=Path(photo),
            output_dir=run_dir,
            stage=stage,
            max_resolution=max_resolution,
            expansion_percent=float(expansion_percent) / 100.0,
            n_frames=int(n_frames),
            flux=FluxInpaintingConfig(num_steps=int(num_steps), guidance=float(guidance)),
        )
        saved: Path = run_dir / f"{Path(photo).stem}.rrd"
        recording: rr.RecordingStream = rr.RecordingStream("vistadream", recording_id=uuid.uuid4())
        viewer_bytes: rr.BinaryStream = recording.binary_stream()
        recording.set_sinks(viewer_bytes, rr.FileSink(str(saved)))

        def on_progress(message: str) -> None:
            messages.append((time.perf_counter() - started, message))

        def check_stop() -> None:
            if stop.is_set():
                raise RunStopped

        def work() -> None:
            try:
                with recording:
                    results.append(SingleImagePipeline(config, on_progress, check_stop)())
            except RunStopped:
                pass
            except Exception as error:  # handed to the generator below, beartype violations included
                traceback.print_exc()
                clear_frames(error)
                errors.append(error)
            finally:
                free_gpu()
                recording.disconnect()  # completes the file however the run ended; the viewer's bytes stay readable
                release()

        worker: threading.Thread = threading.Thread(target=work, name=f"vistadream-{run_dir.name}", daemon=True)
        started = time.perf_counter()
        worker.start()
    except RunStopped:
        release()
        yield b"", "Stopped.", skip, skip, skip
        return
    except BaseException:
        release()
        raise

    log: deque[str] = deque(maxlen=RUN_LOG_LINES)
    num_logged: int = 0

    def log_text() -> Update:
        """The run log, newest line first; no change when nothing is new."""
        nonlocal num_logged
        new: list[tuple[float, str]] = messages[num_logged:]
        num_logged += len(new)
        log.extendleft(f"{at:6.1f} s  {message}" for at, message in new)
        return "\n".join(log) if new else skip

    try:
        while worker.is_alive():
            worker.join(PUMP_SECONDS)
            latest: str = messages[-1][1] if messages else "Starting"
            line: str = "Stopping…" if stop.is_set() else f"{latest} ({time.perf_counter() - started:.0f} s)"
            yield viewer_bytes.read(), line, skip, log_text(), skip
        wall_s: float = time.perf_counter() - started
        rest: bytes | None = viewer_bytes.read()
        if errors:
            if BeartypeException and isinstance(errors[0], BeartypeException):
                raise errors[0]
            raise gr.Error(f"The run failed: {errors[0]}") from errors[0]
        if not results:
            yield rest, f"Stopped after {wall_s:.0f} s.", "Stopped.", log_text(), skip
            return
        optimize_recording(saved)
        files: dict[str, object] = gr.update(value=[str(saved), str(results[0].sog), str(results[0].ply)], visible=True)
        yield rest, f"Done in {wall_s:.0f} s: {results[0].num_splats:,} splats.", summary_table(results[0], wall_s), log_text(), files
        # A separate step: the finished layout, with its paused clock, must reach the viewer before the command to play.
        yield dict(set_time(FLIGHT_TIMELINE, duration=0.0, play=True)), skip, skip, skip, skip
    finally:
        stop.set()  # a closed page ends this generator: its worker stops at the next step and frees the slot


def request_stop() -> None:
    """Ask the latest run to stop. The run itself reports "Stopping…" and "Stopped", at its next step."""
    SLOT.stop.set()


def build(examples: list[Path] | None = None) -> gr.Blocks:
    """The page: Input and Outputs tabs, Run, Stop and the status on the left; the streaming Rerun viewer on the right.

    Args:
        examples: The example photos; None: :func:`example_photos`.
    """
    photos: list[Path] = examples if examples is not None else example_photos()
    defaults: SceneConfig = SceneConfig(image_path=Path(), stage="coarse")
    with gr.Blocks(title="Rerun × VistaDream", fill_width=True, fill_height=True) as demo:
        gr.Markdown(DESCRIPTION, elem_id="app-description")
        with gr.Row(elem_id="main-row", equal_height=False, scale=1):
            with gr.Column(scale=1, min_width=360, elem_id="left-column"):
                with gr.Tabs(selected="input") as tabs:
                    with gr.Tab("Input", id="input"):
                        photo: gr.Image = gr.Image(
                            value=str(photos[0]) if photos else None, label="Photo", type="filepath", sources=["upload", "clipboard"], height=240, elem_id="source-photo"
                        )
                        stage: gr.Radio = gr.Radio(
                            label="Build", choices=STAGES, value=defaults.stage, info="Each choice adds to the one before it and takes longer."
                        )
                        with gr.Accordion("Advanced settings", open=False):
                            expansion: gr.Slider = gr.Slider(
                                10, 60, value=round(defaults.expansion_percent * 100), step=5, label="Border (%)", info="Total growth of each side."
                            )
                            n_frames: gr.Slider = gr.Slider(
                                3, 20, value=defaults.n_frames, step=1, label="Most views", info="Filling stops earlier when no large hole is left."
                            )
                            resolution: gr.Radio = gr.Radio(label="Longest side (px)", choices=[512, 1024], value=defaults.max_resolution)
                            num_steps: gr.Slider = gr.Slider(8, 50, value=defaults.flux.num_steps, step=1, label="FLUX steps")
                            guidance: gr.Slider = gr.Slider(1, 60, value=defaults.flux.guidance, step=1, label="FLUX guidance")
                        gr.Examples(
                            examples=[[str(path)] for path in photos], inputs=[photo], examples_per_page=EXAMPLES_PER_PAGE, cache_examples=False, elem_id="examples"
                        )
                    with gr.Tab("Outputs", id="outputs"):
                        summary: gr.Markdown = gr.Markdown("No run yet.", elem_id="run-summary")
                        files: gr.File = gr.File(label="Recording (.rrd) and splats (.sog, .ply)", file_count="multiple", interactive=False, visible=False)
                        run_log: gr.Textbox = gr.Textbox(
                            label="Run log (newest first)", lines=3, max_lines=3, autoscroll=False, interactive=False, elem_id="run-log"
                        )
                with gr.Row(elem_id="run-row"):
                    run_button: gr.Button = gr.Button("Run", variant="primary")
                    stop_button: gr.Button = gr.Button("Stop", variant="stop")
                status: gr.Markdown = gr.Markdown(READY, elem_id="run-status")
            with gr.Column(scale=3):
                viewer: Rerun = Rerun(
                    streaming=True, panel_states={"time": "collapsed", "blueprint": "hidden", "selection": "hidden"}, height="100%", elem_id="viewer"
                )
        run_button.click(lambda: gr.Tabs(selected="outputs"), outputs=[tabs]).then(
            run_app,
            inputs=[photo, stage, expansion, n_frames, resolution, num_steps, guidance],
            outputs=[viewer, status, summary, run_log, files],
        )
        stop_button.click(request_stop)  # no `cancels`: the cancelled run would write its last status over ours
    return demo


def main(config: Config) -> None:
    """Serve the app, one run at a time."""
    SLOT.gpu_lock = config.gpu_lock
    demo: gr.Blocks = build()
    demo.queue(max_size=4, default_concurrency_limit=1)
    demo.launch(
        server_name=config.server_name,
        server_port=config.server_port,
        ssr_mode=False,
        allowed_paths=[str(DATA_DIR)],
        css=APP_CSS,
        head=DARK_HEAD,
        show_error=True,
    )
