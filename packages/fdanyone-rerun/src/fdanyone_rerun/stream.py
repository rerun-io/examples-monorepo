"""One run streamed live and written to the catalog stage by stage: the CLI and the Gradio app both run through this.

Each stage logs into its own catalog layer (``fdanyone_rerun.layers``) and switches the live viewer to its layout:

1. Motion (layer ``base``): the input clip, the run's input properties and the progress log ("1 Detect"); once GVHMR's
   motion is saved, its person box, ViTPose crop and keypoints over the source (``detect``).
2. Conditioning (``body``): the body in 3D and over the source ("2 Body").
3. Skeletons (``skeletons``): once the skeleton stage is done, the planned ring, each view's skeleton video, the source
   crop and BiRefNet's source mask ("3 Skeletons", until the first denoising step).
4. Denoising (``denoise``): per-view previews on ``diffusion_step`` from upstream's step hook, the RCP reference
   proposals' too ("4 Denoising").
5. Result (``views``): the camera rig, the generated videos and the generation properties ("5 Views").
6. With a ``PersonConfig``: the 4D person trains on the views (``train``, "8 Training") and plays in 3D as Animated
   SOG (``asog``, "9 4D person"; ``fdanyone_rerun.person4d``).

Every stage's layout is made active when the stage starts; only the last one also becomes the viewer's default. A
6-view run with a catalog registers the layouts by name on its dataset at the end, "9 4D person" as the default.
"""

import dataclasses
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
import torch
from jaxtyping import Float16, UInt8
from open4dgs.trigs_adapter import require_fused_ssim
from simplecv.gpu_handoff import DeviceHandoff, side_stream
from torch import Tensor
from trtkit.on_demand import clear_error_frames

from fdanyone.errors import RunCancelled, raise_if_stopped
from fdanyone.inputs import normalize_reference_paths, validate_input_files
from fdanyone.motion.result import MotionResult
from fdanyone_rerun.assets import model_dir
from fdanyone_rerun.catalog import FRAME_INDEX, VIDEO_TIME
from fdanyone_rerun.core import RunConfig, StageRecord, ViewsRun, free_gpu, run_views
from fdanyone_rerun.layers import ASOG, BASE, BODY, DENOISE, DETECT, MATTES, PRIOR, SKELETONS, TRAIN, VIEWS, RunLayers, register_blueprints
from fdanyone_rerun.outputs import CameraRig, RunMetadata, read_camera_rig, read_conditioning
from fdanyone_rerun.person4d import PersonConfig, PersonObserver, PersonSummary, TrainedPerson, log_person, train_person
from fdanyone_rerun.previews import log_previews, preview_latents
from fdanyone_rerun.properties import send_input, send_person, send_timing, send_views
from fdanyone_rerun.rerun_log import (
    BODY_LAYOUT,
    CATALOG_VIEWS,
    DENOISING_LAYOUT,
    DETECT_LAYOUT,
    DIFFUSION_TIMELINE,
    MATTES_LAYOUT,
    PERSON_LAYOUT,
    PRIOR_LAYOUT,
    PROGRESS,
    SKELETONS_LAYOUT,
    TRAIN_TIMELINE,
    TRAINING_LAYOUT,
    VIEWS_LAYOUT,
    BodyTrack,
    TrainStep,
    load_body,
    log_body,
    log_cameras,
    log_canonical_clip,
    log_conditioning,
    log_detections,
    log_matte,
    log_prior_view,
    log_ring,
    log_train_step,
    log_view_video,
    log_view_videos,
    preview_entity,
    reference_preview_entity,
    stage_layout,
    stage_layouts,
)

BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()
"""A type violation found under pytest, which no broad ``except`` may swallow; none when beartype is not loaded."""

MOTION_STAGE: str = "Recovering human motion with GVHMR"
"""Upstream's progress label when GVHMR starts."""
CONDITIONING_STAGE: str = "Building foreground masks and skeletons"
"""Upstream's progress label once GVHMR's motion is saved in the run directory."""
GENERATION_STAGE: str = "Generating target-view videos"
"""Upstream's progress label when denoising starts."""
PUBLISH_STAGE: str = "Saving and validating generated videos"
"""Upstream's progress label when the generated videos are written."""
STAGE_TIMINGS: dict[str, str] = {MOTION_STAGE: "motion", CONDITIONING_STAGE: "conditioning", GENERATION_STAGE: "generation", PUBLISH_STAGE: "publish"}
"""The ``timing`` property's key for the stage each upstream label starts; other labels do not start a stage."""


PRIOR_VIEWS_IN_FLIGHT: int = 4
"""Views whose MoGe-2 maps (GPU memory, ~540 MB each) may wait for the logging thread at once."""
MATTES_IN_FLIGHT: int = 6
"""Views whose mattes (GPU memory, ~110 MB each) may wait for the logging thread at once."""
PREVIEWS_IN_FLIGHT: int = 4
"""Denoising steps whose previews may wait for the logging thread; beyond that a step's previews are dropped."""
TRAIN_STEPS_IN_FLIGHT: int = 4
"""Training steps whose renders or snapshot (GPU memory) may wait for the logging thread; beyond that they are dropped."""
LOGGER_NICENESS: int = 10
"""How much lower than the pipeline the logging thread runs (Linux nice increment)."""


def _admit(jobs: list[Future[None]], limit: int) -> bool:
    """Whether one more job fits beside ``jobs``' unfinished ones (finished ones are dropped from the list)."""
    jobs[:] = [job for job in jobs if not job.done()]
    return len(jobs) < limit


def _logging_thread() -> None:
    """The logging thread: a lower CPU priority (on Linux a thread is a task with its own nice value) and its own CUDA
    stream, so its encodes queue beside the pipeline's kernels instead of behind them."""
    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), os.getpriority(os.PRIO_PROCESS, 0) + LOGGER_NICENESS)
    side_stream()


def _link_or_copy(source: str, target: str) -> None:
    """A hard link (no bytes move; upstream's scratch is on the same filesystem), a copy across filesystems."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _nothing_left(_rig: CameraRig, _output_dir: Path, _recording: rr.RecordingStream) -> None:
    """The views layer has its cameras and videos already."""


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
        self.person_error: str | None = None
        """Why the 4D person's training failed (its error's first line); the run then ends with its views."""
        self.views_kept: int = 0
        """Views that a run which failed while making them left in the views layer; 0 for every other run."""
        self._view_jobs: dict[int, Future[None]] = {}
        """The logging of each view that came straight from the decoder."""
        self._view_lock: threading.Lock = threading.Lock()
        """Views finish on several codec threads."""
        self.stop: threading.Event = threading.Event()
        """Set from another thread to cancel: the run stops at its next stage boundary, batch or step."""
        self.output_dir: Path = Path()
        """Upstream's run directory, in a temp directory that lives as long as :meth:`run`."""
        self.seconds: dict[str, float] = {}
        """Wall seconds per finished stage (the ``timing`` property)."""
        self._stage: tuple[str, float] = ("prepare", time.perf_counter())
        self.final_layout: rrb.Blueprint | None = None
        """The run's last layout, once it has ended (the app embeds it in its download)."""
        self._references: int = 0
        """RCP reference proposals of the run (from its camera plan); their previews sit above the targets'."""
        self._denoising_shown: bool = False
        self._fps: Fraction = Fraction(25)
        """The clip's frame rate, once known (the person's matte and prior videos use it)."""
        self._failed: set[str] = set()
        """Layers whose logging failed on the logging thread: they are never registered."""
        self._matte_jobs: list[Future[None]] = []
        self._prior_jobs: list[Future[None]] = []
        self._skeletons: Path | None = None
        """The run's copy of the conditioning, once logged (the skeletons layer carries the camera ring)."""
        self._body_track: BodyTrack | None = None
        """The body track computed once for the body layer and reused by person training."""
        self._current: rr.RecordingStream | None = None
        """The layer of the stage under way: progress lines go there."""
        # Below the pipeline's priority: its video transcodes (and their FFmpeg children, which inherit it) must not slow
        # upstream's own encodes and the denoiser's CPU side.
        self._logger: ThreadPoolExecutor = ThreadPoolExecutor(1, thread_name_prefix="fdanyone-log", initializer=_logging_thread)
        """Logs what needs seconds of decode and encode (source clip, body, generated videos) beside the pipeline, on
        its own CUDA stream: GPU frames arrive as :class:`DeviceHandoff`, never through a host sync on the pipeline."""
        self._preview_jobs: list[Future[None]] = []
        self._train_jobs: list[Future[None]] = []
        self.dropped_previews: int = 0
        """Denoising steps whose previews were dropped because the logging thread was behind (a step never waits)."""
        self.dropped_train_visuals: int = 0
        """Training steps whose renders and snapshot were dropped for the same reason (their scalars were logged)."""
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

    def _begin(self, layer: str, layout: str | None, *, rig: CameraRig | None = None, progress: bool = True) -> rr.RecordingStream:
        """Open ``layer`` (unless its first data came earlier) for the stage that starts now and show ``layout`` (active, not the default; None keeps the
        current one); with ``progress`` the progress lines go to this layer from now on."""
        recording: rr.RecordingStream = self.layers.stream(layer) if self.layers.is_open(layer) else self.layers.open(layer)
        if progress:
            self._current = recording
        if layout is not None:
            self._show(layout, rig)
        return recording

    def _show(self, layout: str, rig: CameraRig | None = None) -> None:
        """Make the stage layout ``layout`` the viewer's active one (not its default)."""
        blueprint: rrb.Blueprint = stage_layout(layout, self.config.layout.num_views, rig, self._references, len(self.config.reference_video_paths))
        self.layers.control.send_blueprint(blueprint, make_active=True, make_default=False)

    def _end(self, layer: str) -> None:
        """Close (and register) ``layer`` on this thread; no progress line goes to it after."""
        if self._current is self.layers.stream(layer):
            self._current = None
        self.layers.close(layer)

    def _close_after(self, layer: str, work: Callable[[rr.RecordingStream], None]) -> Future[None]:
        """Run ``work`` on the logging thread, then close (and register) ``layer``."""

        recording: rr.RecordingStream = self.layers.stream(layer)

        def run() -> None:
            if layer in self._failed:  # its logging failed: it stays unregistered (abort disconnects it)
                return
            work(recording)
            self.layers.close(layer)

        job: Future[None] = self._logger.submit(run)
        self._logging.append(job)
        return job

    def on_stage(self, label: str, fraction: float, record: StageRecord) -> None:
        """Upstream's stage callback: log the canonical clip and the conditioning once each exists, and switch layer and
        layout at phase boundaries."""
        raise_if_stopped(self.stop)
        if label in STAGE_TIMINGS:
            self._next_stage(STAGE_TIMINGS[label])
        self.message(f"{fraction:4.0%} {label}")
        # GVHMR starts when this returns: the clip logs beside it (NVENC, on the logging thread), the body beside the skeletons.
        if record.canonical_clip is not None:
            self._submit(BASE, log_canonical_clip, record.canonical_clip, gpu=(record.canonical_clip.pixels,))
        if label == CONDITIONING_STAGE:
            # Detection and body log on the logging thread and close there: the progress lines stay on the base layer.
            self._begin(DETECT, None, progress=False)
            self._close_after(DETECT, lambda recording: log_detections(MotionResult.load(self.output_dir / "gvhmr"), recording))
            self._begin(BODY, BODY_LAYOUT, progress=False)
            self._close_after(BODY, self._log_body)
        elif label == GENERATION_STAGE:
            self._wait_for_logging()  # the canonical clip's GPU frames are released before the DiT, and the denoiser gets the CPU
            self._end(BASE)
            if record.conditioning is not None:
                # Upstream deletes its scratch when the run ends: hard links keep what the logging reads, beside the denoiser.
                copy: Path = shutil.copytree(
                    record.conditioning, self.output_dir.parent / "conditioning", ignore=shutil.ignore_patterns("*.npy", "rcp_*", "source.mkv"), copy_function=_link_or_copy
                )
                self._references = len(read_conditioning(copy)[0].rcp_cameras)
                self._skeletons = copy
                self._begin(SKELETONS, SKELETONS_LAYOUT, progress=False)
                self._close_after(SKELETONS, lambda recording: log_conditioning(copy, recording))
            self._begin(DENOISE, None)  # its layout comes with the first denoising step

    def on_step(self, step_index: int, view_indices: tuple[int, ...] | None, clean_estimate: torch.Tensor) -> None:
        """Upstream's step hook: decode and log each view's preview (the RCP proposals are not shown)."""
        raise_if_stopped(self.stop)
        if not self.previews:
            return
        if not self._denoising_shown:
            self._denoising_shown = True
            self._show(DENOISING_LAYOUT)
        shown: str = "reference proposals" if view_indices is None else f"views {', '.join(f'{view:02d}' for view in view_indices)}"
        self.message(f"denoising step {step_index + 1}: {shown}", step=step_index)
        # The hook only slices the preview frame (a copy on the DiT's stream): TAEW2.2, the JPEG and the log run on the
        # logging thread's stream, so a step never waits for them; a backlog drops a step's previews instead.
        if not _admit(self._preview_jobs, PREVIEWS_IN_FLIGHT):
            self.dropped_previews += 1
            return
        latents: Tensor = preview_latents(clean_estimate)
        count: int = latents.shape[0]
        entities: list[str] = [reference_preview_entity(index) for index in range(count)] if view_indices is None else [preview_entity(view) for view in view_indices]
        self._preview_jobs.append(self._submit(DENOISE, log_previews, step_index, entities, latents, gpu=(latents,)))

    def on_view(self, view: int, video: Path) -> None:
        """Upstream's view hook: a finished view goes into the views layer at once, so a later failure cannot take it."""
        kept: Path = self.output_dir.parent / "views" / f"{view:02d}.mp4"
        kept.parent.mkdir(exist_ok=True)
        _link_or_copy(str(video), str(kept))
        with self._view_lock:
            if not self.layers.is_open(VIEWS):
                self.layers.open(VIEWS)
            self._view_jobs[view] = self._submit(VIEWS, log_view_video, view, kept)

    def _save_finished_views(self) -> None:
        """The run failed while it made its views: end the views layer with those that are in it, and show them."""
        made: list[int] = [view for view, job in sorted(self._view_jobs.items()) if job.exception() is None]
        if not made:
            return
        self.views_kept = len(made)
        num_views: int = self.config.layout.num_views
        self.message(f"the run failed; the {len(made)} of {num_views} views it had finished are kept")
        for layer in (DENOISE, VIEWS):
            if self.layers.is_open(layer):
                self._end(layer)
        self.final_layout = stage_layout(VIEWS_LAYOUT, num_views)
        self.layers.control.send_blueprint(self.final_layout, make_active=True, make_default=True)

    def _person_stage(self, name: str) -> None:
        """A stage of the person's training starts: its layer opens (the one before closes once its logging is done) and
        its layout shows."""
        if name == "read_and_masks":
            self._begin(MATTES, MATTES_LAYOUT, progress=False)
        elif name == "init":
            self._close_after(MATTES, lambda _recording: None)  # after the queued matte videos
        elif name == "prior":
            self._begin(PRIOR, PRIOR_LAYOUT, progress=False)
        elif name == "train":
            if self.layers.is_open(PRIOR):
                self._close_after(PRIOR, lambda _recording: None)
            self._show(TRAINING_LAYOUT)

    def _on_matte(self, view: int, mattes: UInt8[Tensor, "frames h w"]) -> None:
        # At most MATTES_IN_FLIGHT views' mattes wait for the logging thread (GPU memory); beyond that the training waits.
        while len(self._matte_jobs) >= MATTES_IN_FLIGHT:
            self._matte_jobs.pop(0).result()
        self._matte_jobs.append(self._submit(MATTES, log_matte, view, mattes, self._fps, gpu=(mattes,)))

    def _on_prior_view(self, view: int, depth: Float16[Tensor, "frames h w"], normals: UInt8[Tensor, "frames h w 3"]) -> None:
        # Each view encodes while MoGe-2 predicts the next (GPU-bound), not at the start of training (host-bound). MoGe-2
        # waits once PRIOR_VIEWS_IN_FLIGHT views' maps are queued (GPU memory).
        while len(self._prior_jobs) >= PRIOR_VIEWS_IN_FLIGHT:
            self._prior_jobs.pop(0).result()
        self._prior_jobs.append(self._submit(PRIOR, log_prior_view, view, depth, normals, self._fps, gpu=(depth, normals)))

    def _on_train_step(self, step: TrainStep) -> None:
        # Scalars always go; renders and snapshots (GPU memory until logged) are dropped while the backlog is full, so
        # the training never waits and the queued GPU payloads stay bounded.
        if step.tensors and not _admit(self._train_jobs, TRAIN_STEPS_IN_FLIGHT):
            self.dropped_train_visuals += 1
            step = dataclasses.replace(step, renders={}, snapshot=None)
        job: Future[None] = self._submit(TRAIN, log_train_step, step, gpu=step.tensors)
        if step.tensors:
            self._train_jobs.append(job)

    def _submit(self, layer: str, work: Callable[..., None], *args: object, gpu: tuple[Tensor, ...] = ()) -> Future[None]:
        """``work(*args, <layer's stream>)`` on the logging thread; a failure marks the layer, which then never registers.

        ``gpu``: the GPU tensors among (or inside) ``args``; the logging thread's stream waits for the kernels that wrote
        them, and their memory stays allocated until its work on them is done (the pipeline never waits).
        """
        recording: rr.RecordingStream = self.layers.stream(layer)
        handoff: DeviceHandoff = DeviceHandoff.of(*gpu)

        def run() -> None:
            try:
                handoff.take()
                work(*args, recording)
            except BaseException:
                self._failed.add(layer)
                raise

        job: Future[None] = self._logger.submit(run)
        self._logging.append(job)
        return job

    def _log_body(self, recording: rr.RecordingStream) -> None:
        """The body and the source camera at the canonical clip rate, from GVHMR's saved motion."""
        fps: float = float(MotionResult.load(self.output_dir / "gvhmr").fps)
        body: BodyTrack = load_body(self.output_dir, model_dir())
        self._body_track = body
        log_body(body, fps, recording)

    def _keep_the_views(self, error: Exception, views_logged: Future[None]) -> None:
        """The person's training failed: end its layers with what they have, show the views, and let the run finish. An
        error of the views' own logging is raised here."""
        print("".join(traceback.format_exception(error)))
        clear_error_frames(error)  # the trace is printed; the frames' GPU tensors go
        free_gpu()
        self.person_error = str(error).partition("\n")[0] or type(error).__name__
        views_logged.result()
        pending, self._logging = self._logging, []
        for job in pending:
            job.exception()  # waits; what the training still had to show may have failed with it
        for layer in (MATTES, PRIOR):
            if self.layers.is_open(layer) and layer not in self._failed:
                self.layers.close(layer)
        self._show(VIEWS_LAYOUT)
        self.message(f"the 4D person's training failed, the views are kept: {self.person_error}")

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
        references: tuple[Path, ...] = normalize_reference_paths(self.config.reference_video_paths)
        validate_input_files(self.config.video, references)
        scratch: Path = Path(tempfile.mkdtemp(prefix=f"fdanyone-{segment}-", dir=self.config.scratch_dir))
        self.output_dir = scratch / "run"  # upstream publishes the run directory there only on success
        try:
            if self.person is not None:
                require_fused_ssim()  # before the views: a missing kernel would otherwise fail the run minutes later, at training
            base: rr.RecordingStream = self._begin(BASE, DETECT_LAYOUT)
            base.log("/world", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
            send_input(
                base, video=self.config.video.expanduser().resolve(), references=references, clip=self.config.clip_name,
                run_id=self.config.run_id, start_time=self.config.start_time,
            )  # fmt: skip
            try:
                result: ViewsRun = run_views(
                    self.config, self.output_dir, on_stage=self.on_stage, on_step=self.on_step, on_view=self.on_view, keep_views=self.person is not None, cancel=self.stop
                )
            except (RunCancelled, *BeartypeException):
                raise
            except Exception:
                self._save_finished_views()
                raise
            metadata: RunMetadata = result.metadata
            self._end(DENOISE)
            rig: CameraRig = read_camera_rig(self.output_dir)
            # The ring is in the skeletons layer since the conditioning, and each view's video in the views layer since it was made.
            log_views = log_cameras if self._skeletons is None else log_view_videos
            if len(self._view_jobs) == len(rig.cameras):
                log_views = log_ring if self._skeletons is None else _nothing_left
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
                views_logged: Future[None] = self._close_after(VIEWS, lambda recording: log_views(rig, self.output_dir, recording))
                self._next_stage("person")
                self._fps = metadata.input.frame_rate
                self._begin(TRAIN, None)  # each person stage shows its own layout (_person_stage)
                observer = PersonObserver(
                    on_stage=self._person_stage,
                    on_matte=self._on_matte,
                    on_prior_view=self._on_prior_view,
                    on_train_step=self._on_train_step,
                )
                # Hand off the cached body track once so RunStreamer does not keep its arrays through ASOG/logging.
                body_track: BodyTrack | None = self._body_track
                self._body_track = None
                # train_person pops each view as it reads it: no reference outlives its use.
                person: TrainedPerson | None = None
                try:
                    person = train_person(
                        self.output_dir,
                        self.person,
                        segment,
                        report=self.message,
                        cancel=self.stop,
                        observer=observer,
                        views=result.views,
                        body=body_track,
                    )
                except (RunCancelled, *BeartypeException):
                    raise
                except Exception as error:  # above all too little GPU memory or RAM: the views took minutes and are good
                    self._keep_the_views(error, views_logged)
                del body_track
                if result.views is not None:
                    result.views.clear()
                if person is None:
                    last = TRAIN
                else:
                    self._current = None
                    self._close_after(TRAIN, lambda _recording: None)  # after the queued training steps
                    self.person_summary = person.summary
                    self.seconds.update({f"person_{name}": value for name, value in person.summary.seconds.items()})
                    last = ASOG
                    asog: rr.RecordingStream = self._begin(ASOG, PERSON_LAYOUT, rig=rig)
                    log_person(person, asog)
                    send_person(asog, person.summary)
            else:
                log_views(rig, self.output_dir, views)
            self._wait_for_logging()
            self._next_stage("done")
            send_timing(self.layers.stream(last), self.seconds)  # the run's final timing goes into its last layer, once
            layouts: list[tuple[str, rrb.Blueprint]] = stage_layouts(
                self.config.layout.num_views, rig if self.person_summary is not None else None, self._references, len(self.config.reference_video_paths)
            )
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
