"""One run streamed live and written to the catalog stage by stage: the CLI and the Gradio app both run through this.

Each stage logs into its own catalog layer (``fdanyone_rerun.layers``) and switches the live viewer to its layout:

1. Motion (layer ``base``): the input clip, the run's input properties and the progress log ("1 Detect").
2. Conditioning (``body``): once GVHMR's motion is saved, the body in 3D and over the source ("2 Body").
3. Denoising (``denoise``): per-view previews on ``diffusion_step`` from upstream's step hook ("4 Denoising").
4. Result (``views``): the camera rig, the generated videos and the generation properties ("5 Views").
5. With a ``PersonConfig``: the 4D person trains on the views (``train``, "8 Training") and plays in 3D as Animated
   SOG (``asog``, "9 4D person"; ``fdanyone_rerun.person4d``).

Every stage's layout is made active when the stage starts; only the last one also becomes the viewer's default. A
6-view run with a catalog registers the layouts by name on its dataset at the end, "9 4D person" as the default.
"""

import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
import torch
from open4dgs.trigs_adapter import require_fused_ssim
from taehv import TAEHV

from fdanyone.assets import TAEW2_2
from fdanyone.errors import raise_if_stopped
from fdanyone.model.vae import load_tiny_decoder
from fdanyone_rerun.assets import model_dir
from fdanyone_rerun.catalog import FRAME_INDEX, VIDEO_TIME
from fdanyone_rerun.core import RunConfig, run_views
from fdanyone_rerun.layers import ASOG, BASE, BODY, DENOISE, TRAIN, VIEWS, RunLayers, register_blueprints
from fdanyone_rerun.outputs import CameraRig, RunMetadata, read_camera_rig
from fdanyone_rerun.person4d import PersonConfig, PersonSummary, TrainedPerson, log_person, train_person
from fdanyone_rerun.previews import decode_previews
from fdanyone_rerun.properties import send_input, send_person, send_timing, send_views
from fdanyone_rerun.rerun_log import (
    BODY_LAYOUT,
    CATALOG_VIEWS,
    DENOISING_LAYOUT,
    DETECT_LAYOUT,
    DIFFUSION_TIMELINE,
    PERSON_LAYOUT,
    PROGRESS,
    TRAIN_TIMELINE,
    TRAINING_LAYOUT,
    VIEWS_LAYOUT,
    load_body,
    log_body,
    log_cameras,
    log_canonical_clip,
    preview_entity,
    stage_layout,
    stage_layouts,
)

MOTION_STAGE: str = "Recovering human motion with GVHMR"
"""Upstream's progress label when the motion worker starts."""
CONDITIONING_STAGE: str = "Building foreground masks and skeletons"
"""Upstream's progress label once GVHMR's motion is saved in the run directory."""
GENERATION_STAGE: str = "Generating target-view videos"
"""Upstream's progress label when denoising starts."""
PUBLISH_STAGE: str = "Saving and validating generated videos"
"""Upstream's progress label when the generated videos are written."""
STAGE_TIMINGS: dict[str, str] = {MOTION_STAGE: "motion", CONDITIONING_STAGE: "conditioning", GENERATION_STAGE: "generation", PUBLISH_STAGE: "publish"}
"""The ``timing`` property's key for the stage each upstream label starts; other labels do not start a stage."""


class RunStreamer:
    """Logs one run into its layers (:class:`RunLayers`) as it happens."""

    def __init__(self, config: RunConfig, layers: RunLayers, previews: bool, person: PersonConfig | None = None) -> None:
        self.config: RunConfig = config
        self.layers: RunLayers = layers
        self.previews: bool = previews
        """Decode each denoising step's x_0 estimate with TAEW2.2 and log it."""
        self.person: PersonConfig | None = person
        """Train the 4D person after the views (None: views only)."""
        self.messages: list[str] = []
        """Every progress line so far (the app's status line and run log read it)."""
        self.person_summary: PersonSummary | None = None
        """The 4D person's training, once it has run."""
        self.stop: threading.Event = threading.Event()
        """Set from another thread to cancel: a worker subprocess is stopped at once, the rest at the next stage or step."""
        self.output_dir: Path = Path()
        """Upstream's run directory, in a temp directory that lives as long as :meth:`run`."""
        self.seconds: dict[str, float] = {}
        """Wall seconds per finished stage (the ``timing`` property)."""
        self._stage: tuple[str, float] = ("prepare", time.perf_counter())
        self.final_layout: rrb.Blueprint | None = None
        """The run's last layout, once it has ended (the app embeds it in its download)."""
        self._current: rr.RecordingStream | None = None
        """The layer of the stage under way: progress lines go there."""
        self._logger: ThreadPoolExecutor = ThreadPoolExecutor(1, thread_name_prefix="fdanyone-log")
        """Logs what needs seconds of decode and encode (source clip, body, generated videos) beside the pipeline."""
        self._logging: list[Future[None]] = []

    def message(self, text: str, step: int = 0) -> None:
        """One progress line, in the log view and on stdout.

        A log view lists only rows on its active timeline, so every line sits at the start of ``video_time``,
        ``frame_index`` and ``train_step`` and at its denoising step: it shows in every phase's layout.
        """
        print(f"[fdanyone-rerun] {text}")
        self.messages.append(text)
        recording: rr.RecordingStream | None = self._current
        if recording is None:
            return
        recording.set_time(VIDEO_TIME, duration=0.0)
        recording.set_time(FRAME_INDEX, sequence=0)
        recording.set_time(DIFFUSION_TIMELINE, sequence=step)
        recording.set_time(TRAIN_TIMELINE, sequence=0)
        recording.log(PROGRESS, rr.TextLog(text, level=rr.TextLogLevel.INFO))
        recording.reset_time()

    def _begin(self, layer: str, layout: str, *, rig: CameraRig | None = None, progress: bool = True) -> rr.RecordingStream:
        """Open ``layer`` for the stage that starts now and show its layout (active, not the default); with ``progress``
        the progress lines go to this layer from now on."""
        recording: rr.RecordingStream = self.layers.open(layer)
        if progress:
            self._current = recording
        self.layers.control.send_blueprint(stage_layout(layout, self.config.layout.num_views, rig), make_active=True, make_default=False)
        return recording

    def _end(self, layer: str) -> None:
        """Close (and register) ``layer`` on this thread; no progress line goes to it after."""
        if self._current is self.layers.stream(layer):
            self._current = None
        self.layers.close(layer)

    def _close_after(self, layer: str, work: Callable[[rr.RecordingStream], None]) -> None:
        """Run ``work`` on the logging thread, then close (and register) ``layer``."""

        recording: rr.RecordingStream = self.layers.stream(layer)

        def run() -> None:
            work(recording)
            self.layers.close(layer)

        self._logging.append(self._logger.submit(run))

    def on_stage(self, label: str, fraction: float, canonical_clip: Path | None) -> None:
        """Upstream's stage callback: log the canonical clip once it exists, and switch layer and layout at phase boundaries."""
        raise_if_stopped(self.stop)
        if label in STAGE_TIMINGS:
            self._next_stage(STAGE_TIMINGS[label])
        self.message(f"{fraction:4.0%} {label}")
        # Upstream starts its next worker when this returns: the clip and the body log beside GVHMR and the skeletons.
        if canonical_clip is not None:
            self._logging.append(self._logger.submit(log_canonical_clip, canonical_clip, self.layers.stream(BASE)))
        if label == CONDITIONING_STAGE:
            # The body logs on the logging thread and closes there: the progress lines stay on the base layer meanwhile.
            self._begin(BODY, BODY_LAYOUT, progress=False)
            self._close_after(BODY, self._log_body)
        elif label == GENERATION_STAGE:
            self._wait_for_logging()  # the canonical clip lives until the run ends, and the denoiser gets the CPU
            self._end(BASE)
            self._begin(DENOISE, DENOISING_LAYOUT)

    def on_step(self, step_index: int, view_indices: tuple[int, ...] | None, clean_estimate: torch.Tensor) -> None:
        """Upstream's step hook: decode and log each view's preview (the RCP proposals are not shown)."""
        raise_if_stopped(self.stop)
        if view_indices is None or not self.previews:
            return
        # Upstream's cached TAEW2.2, shared with its target decode; loaded here, after run_views set the allocator policy.
        decoder: TAEHV = load_tiny_decoder(model_dir() / TAEW2_2, str(clean_estimate.device))
        self.message(f"denoising step {step_index + 1}: views {', '.join(f'{view:02d}' for view in view_indices)}", step=step_index)
        recording: rr.RecordingStream = self.layers.stream(DENOISE)
        recording.set_time(DIFFUSION_TIMELINE, sequence=step_index)
        for view, image in zip(view_indices, decode_previews(decoder, clean_estimate), strict=True):
            recording.log(preview_entity(view), rr.Image(image).compress(jpeg_quality=85))
        recording.reset_time()

    def _log_body(self, recording: rr.RecordingStream) -> None:
        """The body and the source camera at the canonical clip rate, from GVHMR's saved motion."""
        from fdanyone.motion.result import MotionResult

        fps: float = float(MotionResult.load(self.output_dir / "gvhmr").fps)
        log_body(load_body(self.output_dir, model_dir()), fps, recording)

    def _next_stage(self, name: str) -> None:
        """The stage under way has ended: its seconds go to the live ``timing`` property; ``name`` starts now."""
        previous, started = self._stage
        now: float = time.perf_counter()
        self.seconds[previous] = now - started
        self._stage = (name, now)
        send_timing(self.layers.control, self.seconds)

    def _wait_for_logging(self) -> None:
        """Wait for the background logging so far; its first error is raised here."""
        pending, self._logging = self._logging, []
        for logged in pending:
            logged.result()

    def run(self) -> RunMetadata:
        """Run the pipeline and stream every phase into its layer; returns upstream's run summary.

        Raises:
            ValueError: If the layers are not the run's segment.
        """
        segment: str = self.config.segment
        if self.layers.segment != segment:
            raise ValueError(f"the layers are segment {self.layers.segment!r}, not the run's {segment!r}")
        scratch: Path = Path(tempfile.mkdtemp(prefix=f"fdanyone-{segment}-", dir=self.config.scratch_dir))
        self.output_dir = scratch / "run"  # upstream publishes the run directory there only on success
        try:
            if self.person is not None:
                require_fused_ssim()  # before the views: a missing kernel would otherwise fail the run minutes later, at training
            base: rr.RecordingStream = self._begin(BASE, DETECT_LAYOUT)
            base.log("/world", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
            send_input(base, video=self.config.video.expanduser().resolve(), clip=self.config.clip_name, run_id=self.config.run_id, start_time=self.config.start_time)
            metadata: RunMetadata = run_views(self.config, self.output_dir, on_stage=self.on_stage, on_step=self.on_step, cancel=self.stop)
            self._end(DENOISE)
            rig: CameraRig = read_camera_rig(self.output_dir)
            views: rr.RecordingStream = self._begin(VIEWS, VIEWS_LAYOUT)
            send_views(views, metadata=metadata, rig=rig, clip=self.config.clip_name)
            # Upstream's own breakdown of the views half, beside the stage clock (both go out with the next timing update).
            self.seconds.update({f"views_{name}": value for name, value in metadata.generation.elapsed_seconds.items()})
            self.seconds["views_total"] = metadata.generation.total_elapsed_seconds
            generation = metadata.generation
            self.message(
                f"views done in {generation.total_elapsed_seconds:.1f} s ({generation.attention_backend}, "
                f"{generation.peak_vram_reserved_bytes / 1e9:.2f} GB reserved)"
            )
            last: str = VIEWS
            if self.person is not None:
                # The views' B-frame mp4s are re-encoded for the recording (NVENC, seconds): that runs beside the person's mattes.
                self._close_after(VIEWS, lambda recording: log_cameras(rig, self.output_dir, recording))
                self._next_stage("person")
                train: rr.RecordingStream = self._begin(TRAIN, TRAINING_LAYOUT)
                person: TrainedPerson = train_person(self.output_dir, self.person, train, report=self.message, cancel=self.stop)
                self._end(TRAIN)
                self.person_summary = person.summary
                self.seconds.update({f"person_{name}": value for name, value in person.summary.seconds.items()})
                last = ASOG
                asog: rr.RecordingStream = self._begin(ASOG, PERSON_LAYOUT, rig=rig)
                log_person(person, asog)
                send_person(asog, person.summary)
            else:
                log_cameras(rig, self.output_dir, views)
            self._wait_for_logging()
            self._next_stage("done")
            send_timing(self.layers.stream(last), self.seconds)  # the run's final timing goes into its last layer, once
            layouts: list[tuple[str, rrb.Blueprint]] = stage_layouts(self.config.layout.num_views, rig if self.person is not None else None)
            final_name, final = layouts[-1]
            self.final_layout = final
            self.layers.control.send_blueprint(final, make_active=True, make_default=True)
            self._end(last)
            if self.layers.target.catalog_url is not None and self.config.layout.num_views == CATALOG_VIEWS:
                register_blueprints(self.layers, layouts, final_name)
                self.message(f"on the catalog: {self.layers.segment_url()}")
        finally:
            self._logger.shutdown(wait=True, cancel_futures=True)  # a failed or stopped run leaves no logging behind
            self.layers.abort()  # layers still open (a failed or stopped run) stay unregistered
            try:
                shutil.rmtree(scratch)  # no run directory outlives the run: the layers hold it all
            except OSError as error:  # a cleanup failure must not hide the run's own error, but it is reported
                print(f"[fdanyone-rerun] could not delete the run's scratch directory {scratch}: {error}")
        return metadata
