"""The one run core the CLI and the app share: upstream 4DAnyone's pipeline with our observers attached.

Upstream reports coarse progress on the ``fdanyone.progress`` logger and, with the STEP_HOOKS seam in src/fdanyone, every
denoising group step through ``fdanyone.model.denoise.STEP_HOOKS``. :func:`run_views` attaches a stage callback and a
step callback for one run and always detaches them.
"""

import gc
import logging
import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import Literal, TypeAlias

import torch
from simplecv.host_memory import SPARE_BYTES, available_bytes

from fdanyone.errors import ConfigurationError
from fdanyone.inputs import normalize_reference_paths
from fdanyone.motion.result import MotionResult
from fdanyone.video import CanonicalClip, validate_clip_options
from fdanyone.views import VIEWS_PER_GROUP, ViewPlan, resolve_view_plan
from fdanyone_rerun.assets import EXAMPLE_VIDEO, gvhmr_root, model_dir
from fdanyone_rerun.body_motion import BodyMotionFile, motion_for_clip, read_body_motion, refuse_overwriting, write_body_motion
from fdanyone_rerun.catalog import clip_name, segment_id
from fdanyone_rerun.outputs import RunMetadata, read_run_metadata

AttentionChoice: TypeAlias = Literal["auto", "sageattention", "sdpa", "flash_attn_3"]
@dataclass(frozen=True, slots=True)
class StageRecord:
    """What an upstream stage hands its observers (each None except on the stage that publishes it)."""

    canonical_clip: CanonicalClip | None = None
    """The run's 121-frame clip, its decoded frames on the GPU (frame k at k / fps): on the motion stage. Its frames are
    freed before generation, so an observer must not keep them past the conditioning."""
    conditioning: Path | None = None
    """The skeleton stage's output directory (camera ring, skeleton videos, source crop and mask), in upstream's scratch
    directory (read it before the run ends: it is deleted): on the generation stage."""


StageCallback: TypeAlias = Callable[[str, float, StageRecord], None]
"""``on_stage(label, fraction, record)``: an upstream stage starts; ``fraction`` is its 0-1 position in the run."""
StepCallback: TypeAlias = Callable[[int, tuple[int, ...] | None, torch.Tensor], None]
"""``on_step(step_index, view_indices, clean_estimate)``: one group finished a denoising step (STEP_HOOKS)."""
ViewCallback: TypeAlias = Callable[[int, Path], None]
"""``on_view(view, video)``: a view is finished and its MP4 written; called on a codec thread. The file is deleted with
upstream's scratch directory, so an observer that reads it later links it first."""


def free_gpu() -> tuple[float, float]:
    """Collect garbage and return cached CUDA blocks; returns (allocated, reserved) GB after."""
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9

@dataclass(frozen=True, slots=True)
class ViewLayout:
    """Where the generated cameras sit around the person."""

    views_per_layer: int = 6
    """Evenly spaced views on each pitch ring; the total must be divisible by six (upstream's group size)."""
    layer_pitches: tuple[int, ...] = (15,)
    """Ring pitch per layer, degrees, -15..45; positive is above the subject."""
    start_yaw: int = 0
    """Yaw of the first view on every ring, degrees; 0 faces the person."""
    yaw_span: int = 360
    """Yaw range of each ring, degrees, 1..360 (the end is excluded)."""

    def __post_init__(self) -> None:
        self.plan()  # upstream's checks, when the layout is made: before any output is deleted or work starts

    def plan(self, references: int = 0) -> ViewPlan:
        """Upstream's view plan of this layout beside ``references`` input videos."""
        return resolve_view_plan(
            views_per_layer=self.views_per_layer,
            layer_pitches=self.layer_pitches,
            start_yaw=self.start_yaw,
            yaw_span=self.yaw_span,
            enable_rcp=True,
            enable_tcr=True,
            external_reference_count=references,
        )

    @property
    def num_views(self) -> int:
        """Total generated views."""
        return self.views_per_layer * len(self.layer_pitches)


@dataclass(frozen=True, slots=True)
class RunConfig:
    """One 4DAnyone run (4DAnyone-Turbo: four denoising steps)."""

    video: Path = EXAMPLE_VIDEO
    """Input video: one person, full or upper body, mild camera motion, at least 121 frames."""
    reference_video_paths: tuple[Path, ...] = ()
    """Up to four more videos of the same performance from other cameras (upstream's ``--reference_video_paths``): they
    show the model how the person looks from there. They start at the same moment as ``video`` and last as long; frame
    rate and size may differ, and no calibration is needed. Generated reference views fill the places up to four."""
    motion: Path | None = None
    """A body motion fitted elsewhere, instead of the run's own GVHMR estimate: an SMPL-X sequence in the JSON format of
    ``fdanyone_rerun.body_motion`` (README, "External body motion")."""
    save_motion: Path | None = None
    """Write the run's body motion to this file, in the format ``motion`` reads."""
    clip: str | None = None
    """Short name of the clip, the first part of the segment id (lower-case letters, digits, dashes); None: the video's
    file name."""
    run_id: str = field(default_factory=lambda: secrets.token_hex(3))
    """Six hex digits that make the segment id unique per run (a rerun of the same clip and seed is a new segment)."""
    scratch_dir: Path | None = None
    """Where upstream's run directory goes while the run lasts (deleted at its end); None: the system temp directory."""
    layout: ViewLayout = field(default_factory=ViewLayout)
    """The generated camera rig."""
    seed: int = 42
    """Noise seed."""
    start_time: float = 0.0
    """Clip start on the input timeline, seconds."""
    attention: AttentionChoice = "auto"
    """Attention backend; auto prefers FlashAttention-3, then SageAttention, then SDPA (SDPA on GPUs <= 24 GiB)."""

    def __post_init__(self) -> None:
        # Upstream's input checks, and the segment id's, here so the CLI and the app reject a bad run before it starts.
        if self.seed < 0:
            raise ConfigurationError(f"seed must be non-negative, got {self.seed}.")
        validate_clip_options(start_time=self.start_time, fps=None)
        normalize_reference_paths(self.reference_video_paths)
        if self.motion is not None:
            read_body_motion(self.motion)
        if self.save_motion is not None:
            refuse_overwriting(self.save_motion, (self.video, *self.reference_video_paths, *(() if self.motion is None else (self.motion,))))
        segment_id(self.clip_name, self.layout.num_views, self.seed, self.run_id)

    @property
    def clip_name(self) -> str:
        """``clip``, else the video's file name made into a clip name."""
        return self.clip if self.clip is not None else clip_name(self.video.stem)

    @property
    def segment(self) -> str:
        """The run's segment id: the recording id of everything the run logs."""
        return segment_id(self.clip_name, self.layout.num_views, self.seed, self.run_id)


class _ProgressHandler(logging.Handler):
    """Forwards upstream's ``fdanyone.progress`` records to a stage callback."""

    def __init__(self, on_stage: StageCallback) -> None:
        super().__init__(level=logging.INFO)
        self.on_stage: StageCallback = on_stage

    def emit(self, record: logging.LogRecord) -> None:
        fraction: float = float(getattr(record, "fraction", 0.0))
        conditioning: str | None = getattr(record, "conditioning", None)
        stage = StageRecord(
            canonical_clip=getattr(record, "canonical_clip", None),
            conditioning=None if conditioning is None else Path(conditioning),
        )
        self.on_stage(record.getMessage(), fraction, stage)


@contextmanager
def observers(on_stage: StageCallback | None, on_step: StepCallback | None) -> Iterator[None]:
    """Attach the callbacks to upstream for the duration of the block."""
    from fdanyone.model.denoise import STEP_HOOKS

    progress: logging.Logger = logging.getLogger("fdanyone.progress")
    level: int = progress.level
    handler: _ProgressHandler | None = _ProgressHandler(on_stage) if on_stage is not None else None
    if handler is not None:
        # Upstream's records are INFO; the logger would otherwise inherit the root's WARNING outside run_pipeline.
        progress.setLevel(logging.INFO)
        progress.addHandler(handler)
    if on_step is not None:
        STEP_HOOKS.append(on_step)
    try:
        yield
    finally:
        if handler is not None:
            progress.removeHandler(handler)
            progress.setLevel(level)
        if on_step is not None:
            STEP_HOOKS.remove(on_step)


@dataclass(slots=True)
class ViewsRun:
    """A finished views run."""

    metadata: RunMetadata
    views: list[torch.Tensor] | None
    """The generated views' uint8 ``[frames, H, W, 3]`` frames in camera order (the 4D person trains on them; take them
    out of the list, so the frames go once used): on the GPU for one group of views, in host memory for more. None: not
    kept (nobody trains on them, or too little RAM was free); the run directory's MP4s hold them."""


def _frame_keeper(num_views: int) -> Callable[[torch.Tensor], torch.Tensor | None]:
    """Where a finished view's frames wait for the training. One group of views stays on the GPU; the frames of more would fill
    it before the run ends (0.33 GB a view), so they go to host memory. The first view decides, for all: a part is of no use."""

    @cache
    def fits_in_host(view_bytes: int) -> bool:
        return available_bytes() >= num_views * view_bytes + SPARE_BYTES

    def keep(frames: torch.Tensor) -> torch.Tensor | None:
        if num_views <= VIEWS_PER_GROUP:
            return frames
        return frames.cpu() if fits_in_host(frames.nbytes) else None

    return keep


def run_views(
    config: RunConfig,
    output_dir: Path,
    *,
    on_stage: StageCallback | None = None,
    on_step: StepCallback | None = None,
    on_view: ViewCallback | None = None,
    keep_views: bool = True,
    cancel: threading.Event | None = None,
) -> ViewsRun:
    """Run upstream 4DAnyone on ``config`` into ``output_dir`` (upstream's run directory, which must not exist yet) and
    return the run's metadata and, with ``keep_views``, its views' frames."""
    from fdanyone.device import configure_inference_cuda_allocator, has_low_memory_gpu

    # As upstream's inference.py: the allocator policy must be set before the first CUDA allocation.
    low_memory: bool = has_low_memory_gpu(None)
    configure_inference_cuda_allocator(use_expandable_segments=low_memory)
    attention: str = "sdpa" if config.attention == "auto" and low_memory else config.attention
    from fdanyone.pipeline import run_pipeline

    models: Path = model_dir()
    external: BodyMotionFile | None = None if config.motion is None else read_body_motion(config.motion)
    keep: Callable[[torch.Tensor], torch.Tensor | None] = _frame_keeper(config.layout.num_views)

    def finish(view: int, video: Path, frames: torch.Tensor) -> torch.Tensor | None:
        if on_view is not None:
            on_view(view, video)
        return keep(frames) if keep_views else None

    with observers(on_stage, on_step):
        result = run_pipeline(
            video_path=str(config.video.expanduser().resolve()),
            output_dir=str(output_dir),
            model_dir=str(models),
            checkpoint_path=None,
            mhr70_regressor_path=None,
            gvhmr_root=str(gvhmr_root(models)),
            gpu_ids=None,
            attention_backend=attention,
            start_time=config.start_time,
            target_fps="auto",
            seed=config.seed,
            views_per_layer=config.layout.views_per_layer,
            layer_pitches=list(config.layout.layer_pitches),
            start_yaw=config.layout.start_yaw,
            yaw_span=config.layout.yaw_span,
            enable_rcp=True,
            enable_tcr=True,
            enable_turbo=True,
            reference_video_paths=[str(path) for path in config.reference_video_paths],
            external_motion=None if external is None else partial(motion_for_clip, external),
            cancel=cancel,
            finish_view=finish,
        )
    if config.save_motion is not None:
        write_body_motion(MotionResult.load(output_dir / "gvhmr"), config.save_motion)
    return ViewsRun(metadata=read_run_metadata(output_dir), views=result.views)
