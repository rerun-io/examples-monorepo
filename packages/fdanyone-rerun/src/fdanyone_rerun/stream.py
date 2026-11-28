"""One run streamed into a Rerun recording, phase by phase: the CLI and the Gradio app both run through this.

1. Motion: the input clip and the progress log (``motion_blueprint``).
2. Conditioning: once GVHMR's motion is saved, the body in 3D and over the source (``body_blueprint``).
3. Denoising: per-view previews on ``diffusion_step`` from upstream's step hook (``diffusion_blueprint``).
4. Result: the camera rig and the generated videos (``result_blueprint``).
5. With a ``PersonConfig``: the 4D person trains on the views (``training_blueprint``: preview, loss, progress) and
   plays in 3D as Animated SOG (``person_blueprint``; ``fdanyone_rerun.person4d``).
"""

import shutil
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import rerun as rr
import torch
from open4dgs.trigs_adapter import require_fused_ssim
from taehv import TAEHV

from fdanyone.assets import TAEW2_2
from fdanyone.errors import raise_if_stopped
from fdanyone.model.vae import load_tiny_decoder
from fdanyone_rerun.assets import model_dir
from fdanyone_rerun.catalog import FRAME_INDEX, VIDEO_TIME
from fdanyone_rerun.core import RunConfig, run_views
from fdanyone_rerun.outputs import CameraRig, RunMetadata, read_camera_rig
from fdanyone_rerun.person4d import PersonConfig, PersonSummary, train_person
from fdanyone_rerun.previews import decode_previews
from fdanyone_rerun.properties import send_input, send_person, send_timing, send_views
from fdanyone_rerun.rerun_log import (
    DIFFUSION_TIMELINE,
    PROGRESS,
    TRAIN_TIMELINE,
    body_blueprint,
    diffusion_blueprint,
    load_body,
    log_body,
    log_cameras,
    log_canonical_clip,
    motion_blueprint,
    preview_entity,
    result_blueprint,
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
    """Logs one run into ``recording`` as it happens."""

    def __init__(self, config: RunConfig, recording: rr.RecordingStream, previews: bool, person: PersonConfig | None = None) -> None:
        self.config: RunConfig = config
        self.recording: rr.RecordingStream = recording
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
        self._logger: ThreadPoolExecutor = ThreadPoolExecutor(1, thread_name_prefix="fdanyone-log")
        """Logs what needs seconds of decode and encode (source clip, body, generated videos) beside the pipeline."""
        self._logging: list[Future[None]] = []

    def message(self, text: str, step: int = 0) -> None:
        """One progress line, in the log view and on stdout.

        A log view lists only rows on its active timeline, so every line sits at the start of ``video_time``, ``frame_index`` and
        ``train_step`` and at its denoising step: it shows in every phase's layout.
        """
        print(f"[fdanyone-rerun] {text}")
        self.messages.append(text)
        self.recording.set_time(VIDEO_TIME, duration=0.0)
        self.recording.set_time(FRAME_INDEX, sequence=0)
        self.recording.set_time(DIFFUSION_TIMELINE, sequence=step)
        self.recording.set_time(TRAIN_TIMELINE, sequence=0)
        self.recording.log(PROGRESS, rr.TextLog(text, level=rr.TextLogLevel.INFO))
        self.recording.reset_time()

    def on_stage(self, label: str, fraction: float, canonical_clip: Path | None) -> None:
        """Upstream's stage callback: log the canonical clip once it exists, and switch the layout at phase boundaries."""
        raise_if_stopped(self.stop)
        if label in STAGE_TIMINGS:
            self._next_stage(STAGE_TIMINGS[label])
        self.message(f"{fraction:4.0%} {label}")
        # Upstream starts its next worker when this returns: the clip and the body log beside GVHMR and the skeletons.
        if canonical_clip is not None:
            self._logging.append(self._logger.submit(log_canonical_clip, canonical_clip, self.recording))
        if label == CONDITIONING_STAGE:
            self._logging.append(self._logger.submit(self._log_body))
            self.recording.send_blueprint(body_blueprint())
        elif label == GENERATION_STAGE:
            self._wait_for_logging()  # the canonical clip lives until the run ends, and the denoiser gets the CPU
            self.recording.send_blueprint(diffusion_blueprint(self.config.layout.num_views))

    def on_step(self, step_index: int, view_indices: tuple[int, ...] | None, clean_estimate: torch.Tensor) -> None:
        """Upstream's step hook: decode and log each view's preview (the RCP proposals are not shown)."""
        raise_if_stopped(self.stop)
        if view_indices is None or not self.previews:
            return
        # Upstream's cached TAEW2.2, shared with its target decode; loaded here, after run_views set the allocator policy.
        decoder: TAEHV = load_tiny_decoder(model_dir() / TAEW2_2, str(clean_estimate.device))
        self.message(f"denoising step {step_index + 1}: views {', '.join(f'{view:02d}' for view in view_indices)}", step=step_index)
        self.recording.set_time(DIFFUSION_TIMELINE, sequence=step_index)
        for view, image in zip(view_indices, decode_previews(decoder, clean_estimate), strict=True):
            self.recording.log(preview_entity(view), rr.Image(image).compress(jpeg_quality=85))
        self.recording.reset_time()

    def _log_body(self) -> None:
        """The body and the source camera at the canonical clip rate, from GVHMR's saved motion."""
        from fdanyone.motion.result import MotionResult

        fps: float = float(MotionResult.load(self.output_dir / "gvhmr").fps)
        log_body(load_body(self.output_dir, model_dir()), fps, self.recording)

    def _next_stage(self, name: str) -> None:
        """The stage under way has ended: its seconds go to the ``timing`` property; ``name`` starts now."""
        previous, started = self._stage
        now: float = time.perf_counter()
        self.seconds[previous] = now - started
        self._stage = (name, now)
        send_timing(self.recording, self.seconds)

    def _wait_for_logging(self) -> None:
        """Wait for the background logging so far; its first error is raised here."""
        pending, self._logging = self._logging, []
        for logged in pending:
            logged.result()

    def run(self) -> RunMetadata:
        """Run the pipeline and stream every phase; returns upstream's run summary.

        Raises:
            ValueError: If the recording's id is not the run's segment id (the recording is the catalog segment).
        """
        segment: str = self.config.segment
        if self.recording.get_recording_id() != segment:
            raise ValueError(f"recording id {self.recording.get_recording_id()!r} is not the run's segment id {segment!r}")
        scratch: Path = Path(tempfile.mkdtemp(prefix=f"fdanyone-{segment}-", dir=self.config.scratch_dir))
        self.output_dir = scratch / "run"  # upstream publishes the run directory there only on success
        try:
            if self.person is not None:
                require_fused_ssim()  # before the views: a missing kernel would otherwise fail the run minutes later, at training
            self.recording.send_blueprint(motion_blueprint())
            self.recording.log("/world", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
            send_input(self.recording, video=self.config.video.expanduser().resolve(), clip=self.config.clip_name, run_id=self.config.run_id, start_time=self.config.start_time)
            metadata: RunMetadata = run_views(self.config, self.output_dir, on_stage=self.on_stage, on_step=self.on_step, cancel=self.stop)
            rig: CameraRig = read_camera_rig(self.output_dir)
            send_views(self.recording, metadata=metadata, rig=rig, clip=self.config.clip_name)
            # Upstream's own breakdown of the views half, beside the stage clock (both go out with the next timing update).
            self.seconds.update({f"views_{name}": value for name, value in metadata.generation.elapsed_seconds.items()})
            self.seconds["views_total"] = metadata.generation.total_elapsed_seconds
            # The views' B-frame mp4s are re-encoded for the recording (NVENC, seconds): that runs beside the person's mattes.
            self._logging.append(self._logger.submit(log_cameras, rig, self.output_dir, self.recording))
            self.recording.send_blueprint(result_blueprint(self.config.layout.num_views))
            generation = metadata.generation
            self.message(
                f"views done in {generation.total_elapsed_seconds:.1f} s ({generation.attention_backend}, "
                f"{generation.peak_vram_reserved_bytes / 1e9:.2f} GB reserved)"
            )
            if self.person is not None:
                self._next_stage("person")
                self.person_summary = train_person(self.output_dir, self.person, self.recording, report=self.message, cancel=self.stop)
                send_person(self.recording, self.person_summary)
                self.seconds.update({f"person_{name}": value for name, value in self.person_summary.seconds.items()})
            self._wait_for_logging()
            self._next_stage("done")
        finally:
            self._logger.shutdown(wait=True, cancel_futures=True)  # a failed or stopped run leaves no logging behind
            try:
                shutil.rmtree(scratch)  # no run directory outlives the run: the recording holds it all
            except OSError as error:  # a cleanup failure must not hide the run's own error, but it is reported
                print(f"[fdanyone-rerun] could not delete the run's scratch directory {scratch}: {error}")
        return metadata
