"""Top-level inference orchestration."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from fdanyone.assets import (
    CHECKPOINT,
    HF_REPO_ID,
    HF_REVISION,
    TURBO_LORA,
    TURBO_LORA_NAME,
    TURBO_LORA_SHA256,
    resolve_base_assets,
    resolve_checkpoint,
    resolve_foreground_model,
    resolve_regressor,
    resolve_turbo_lora,
)
from fdanyone.config import BASE24, INFERENCE, RANK64_DELTA4
from fdanyone.device import select_cuda_devices
from fdanyone.download import create_classic_gvhmr_links
from fdanyone.errors import ConfigurationError, raise_if_stopped
from fdanyone.inputs import normalize_reference_paths, validate_input_files
from fdanyone.io import remove_tree, resolve_output_path
from fdanyone.motion.gvhmr import preload_gvhmr, run_gvhmr, validate_gvhmr
from fdanyone.motion.result import MotionResult
from fdanyone.output_directory import OutputDirectory
from fdanyone.run_request import save_run_request
from fdanyone.video import CanonicalClip, decode_canonical_clip, validate_clip_options
from fdanyone.views import resolve_view_plan

if TYPE_CHECKING:
    from torch import Tensor

LOGGER = logging.getLogger("fdanyone")
PROGRESS = logging.getLogger("fdanyone.progress")
PROGRESS.addHandler(logging.NullHandler())
PROGRESS.propagate = False


def _resolve_output_dir(output_dir: str | None, video_path: str) -> Path:
    """Resolve the output directory without following its final path component."""

    target = Path("data/fdanyone") / Path(video_path).stem if output_dir is None else Path(output_dir)
    return resolve_output_path(target)


def _discard_scratch(path: Path) -> None:
    """Best-effort cleanup that can never invalidate a published result.

    Some network filesystems keep an open, hidden tombstone after a file is
    unlinked.  Such a tombstone may remain ``EBUSY`` until this process exits,
    so cleanup must not be part of the atomic publication transaction.
    """

    try:
        remove_tree(path)
    except OSError as exc:
        LOGGER.warning(
            "Could not remove temporary files at %s (%s). "
            "The result is unaffected; the hidden scratch directory can be removed after this process exits.",
            path,
            exc,
        )


def _free_cuda() -> None:
    """Return a finished stage's cached blocks (its models are gone): the next stage's models get the memory back, as
    they did when each stage was a process of its own."""

    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class PipelineResult:
    """A finished run: its summary, and the generated views' frames."""

    summary: dict
    views: list[Tensor] | None
    """Each view's uint8 ``[frames, H, W, 3]`` frames as the decoder made them (the published MP4s are NVENC copies),
    in camera order, where ``finish_view`` put them; None when it did not keep every view. A consumer takes them out of
    the list (``pop``) so no reference outlives its use."""


def run_pipeline(
    *,
    video_path: str,
    output_dir: str | None,
    model_dir: str,
    checkpoint_path: str | None,
    mhr70_regressor_path: str | None,
    gvhmr_root: str,
    gpu_ids: list[int] | None,
    attention_backend: str,
    start_time: float,
    target_fps: str | int | float,
    seed: int,
    views_per_layer: int,
    layer_pitches: list[int],
    start_yaw: int,
    yaw_span: int,
    enable_rcp: bool,
    enable_tcr: bool,
    enable_turbo: bool,
    reference_video_paths: list[str] | None = None,
    external_motion: Callable[[CanonicalClip, Path, Path, str], MotionResult] | None = None,
    cancel: Event | None = None,
    finish_view: Callable[[int, Path, Tensor], Tensor | None] = lambda _view, _video, frames: frames,
) -> PipelineResult:
    """Execute inference for one clip, retaining reusable motion, in this process; a set ``cancel`` stops the run at the
    next stage boundary (``RunCancelled``). ``external_motion(clip, gvhmr_root, regressor, gvhmr_revision)`` gives the
    body motion in place of GVHMR's estimate. ``finish_view(view, video, frames)`` takes each finished view, on the thread that wrote its
    video, and returns what the result keeps of its GPU frames (other memory, or None). The video goes with the scratch directory."""

    request_options = locals().copy()
    request_options.pop("external_motion")
    request_options.pop("cancel")
    request_options.pop("finish_view")
    references = normalize_reference_paths(reference_video_paths)
    pipeline_started = time.monotonic()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    PROGRESS.info("Checking input and settings", extra={"fraction": 0.02})
    if seed < 0:
        raise ConfigurationError(f"seed must be non-negative, got {seed}.")
    if not isinstance(enable_turbo, bool):
        raise ConfigurationError(f"enable_turbo must be True or False, got {enable_turbo!r}.")
    denoising_profile = RANK64_DELTA4 if enable_turbo else BASE24
    view_plan = resolve_view_plan(
        views_per_layer=views_per_layer,
        layer_pitches=layer_pitches,
        start_yaw=start_yaw,
        yaw_span=yaw_span,
        enable_rcp=enable_rcp,
        enable_tcr=enable_tcr,
        external_reference_count=len(references),
    )
    canonical_fps = validate_clip_options(
        start_time=start_time,
        fps=None if str(target_fps).lower() == "auto" else target_fps,
    )
    validate_input_files(video_path, references)
    if references:
        LOGGER.info("Using %d input videos; RCP %s", 1 + len(references), "on" if view_plan.enable_rcp else "off")
    checkpoint = resolve_checkpoint(checkpoint_path, model_dir=model_dir) if checkpoint_path is not None else None
    destination = _resolve_output_dir(output_dir, video_path)
    clip_name = Path(video_path).stem
    output = OutputDirectory(destination)
    # Check before downloads and decoding, then again when locking the output.
    output.validate_available()
    devices = select_cuda_devices(gpu_ids)
    device = devices[0]

    from fdanyone.vendor.diffsynth.models.wan_video_dit import get_attention_backend

    # Resolve once, before downloading assets or preparing conditioning. Every
    # DiT, including spawned replicas, receives this concrete backend.
    attention_backend = get_attention_backend(attention_backend)
    LOGGER.info("Using attention backend: %s", attention_backend)

    PROGRESS.info("Preparing model assets", extra={"fraction": 0.05})
    # The weights come from the pixi download tasks; GVHMR reads some of them, SMPL-X included, from its own tree.
    create_classic_gvhmr_links(model_dir, gvhmr_root)
    turbo_lora = resolve_turbo_lora(model_dir) if enable_turbo else None
    gvhmr_root, gvhmr_revision = validate_gvhmr(gvhmr_root)

    # GVHMR's imports (torch, Hydra, Lightning, ultralytics; ~3 s) start before asset resolution and clip decode,
    # and continue beside YOLO tracking and GPU cropping inside ``run_gvhmr``.
    gvhmr_imports = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gvhmr-imports")
    prefetch = None
    scratch = None
    try:
        imported = gvhmr_imports.submit(preload_gvhmr, gvhmr_root) if external_motion is None and not output.motion_dir.exists() else None
        if checkpoint is None:
            checkpoint = resolve_checkpoint(model_dir=model_dir)
        base_assets = resolve_base_assets(model_dir)
        regressor = resolve_regressor(mhr70_regressor_path, model_dir=model_dir)
        foreground_model = resolve_foreground_model(model_dir)
        PROGRESS.info("Preparing the 121-frame clip", extra={"fraction": 0.10})
        # Decoded once, on NVDEC; every stage reads these GPU frames.
        clip = decode_canonical_clip(
            video_path,
            num_frames=INFERENCE.num_frames,
            start_time=start_time,
            fps=canonical_fps,
            device=device,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=f".{clip_name}.scratch-", dir=destination.parent))

        with output.stage() as work:
            # The canonical clip (frame k at k / fps from start_time) rides on the record: observers log it on the run clock.
            PROGRESS.info("Recovering human motion with GVHMR", extra={"fraction": 0.15, "canonical_clip": clip})
            if output.motion_dir.exists():
                LOGGER.info("Reusing GVHMR motion from %s", output.motion_dir)
                motion = MotionResult.load(output.motion_dir)
                # The saved motion must be the one this request asks for: a retry may bring another motion file, or none.
                if (motion.method != "GVHMR") if external_motion is None else not motion.same_body(
                    external_motion(clip, gvhmr_root, regressor, gvhmr_revision)
                ):
                    raise ConfigurationError(
                        f"{output.motion_dir} holds another body motion ({motion.method}) than this run asks for. Choose a new output directory."
                    )
            elif external_motion is not None:
                save_run_request(destination, request_options)
                motion = external_motion(clip, gvhmr_root, regressor, gvhmr_revision)
                LOGGER.info("Using the external body motion (%s); GVHMR does not run", motion.method)
                _free_cuda()
            else:
                save_run_request(destination, request_options)
                raise_if_stopped(cancel)
                motion = run_gvhmr(
                    clip=clip,
                    output_dir=scratch / "gvhmr",
                    gvhmr_root=gvhmr_root,
                    device=device,
                    cancel=cancel,
                    imported=imported,
                )
                _free_cuda()
            if motion.gvhmr_revision != gvhmr_revision:
                raise ConfigurationError(
                    f"GVHMR motion has revision {motion.gvhmr_revision}, expected {gvhmr_revision}. "
                    "Choose a new --output_dir to recover motion with the current GVHMR version."
                )
            motion.validate_against_clip(clip)
            if output.motion_dir.exists():
                save_run_request(destination, request_options)
            else:
                output.save_motion(motion)

            # Record the published identity only for the published checkpoint; an
            # explicit override must not claim the frozen Hugging Face coordinates.
            if checkpoint_path is None:
                model_identity = {"checkpoint": CHECKPOINT, "repo_id": HF_REPO_ID, "revision": HF_REVISION}
            else:
                model_identity = {"checkpoint": checkpoint.name, "source": "local_override"}
            if turbo_lora is not None:
                model_identity["turbo_lora"] = {
                    "name": TURBO_LORA_NAME,
                    "file": TURBO_LORA,
                    "sha256": TURBO_LORA_SHA256,
                }

            # Heavy rendering and generation are imported only after the motion
            # contract has been materialized, keeping CLI/help and CPU tests light.
            from fdanyone.model.inference import generate_views
            from fdanyone.output_writer import write_output
            from fdanyone.skeleton.pipeline import build_skeleton_conditioning

            if len(devices) == 1:
                # The DiT and VAE load on the CPU (a thread) while the conditioning is built.
                from fdanyone.model.loader import GenerationPrefetch

                prefetch = GenerationPrefetch(
                    checkpoint_path=checkpoint,
                    turbo_lora_path=turbo_lora,
                    profile=denoising_profile,
                    attention_backend=attention_backend,
                    vae_path=base_assets.vae,
                )
            PROGRESS.info("Building foreground masks and skeletons", extra={"fraction": 0.30})
            raise_if_stopped(cancel)
            conditioning = build_skeleton_conditioning(
                motion=motion,
                clip=clip,
                regressor_path=regressor,
                foreground_model_path=foreground_model,
                gvhmr_root=gvhmr_root,
                output_dir=scratch / "conditioning",
                device=device,
                view_plan=view_plan,
                reference_video_paths=references,
                cancel=cancel,
                checkpoint_path=checkpoint if len(devices) == 1 else None,
            )
            _free_cuda()
            # Generation reads the conditioning's GPU source view; only provenance is needed from the clip now. Its
            # frames (~3 GB at 4K) go before the DiT loads: observers hold no reference past their stage.
            clip_info = clip.info
            del clip
            _free_cuda()
            # The conditioning (camera ring, skeleton videos, source crop and mask) rides on the record: observers log it.
            raise_if_stopped(cancel)
            PROGRESS.info("Generating target-view videos", extra={"fraction": 0.45, "conditioning": str(conditioning.root)})
            generated = generate_views(
                conditioning=conditioning,
                checkpoint_path=checkpoint,
                turbo_lora_path=turbo_lora,
                denoising_profile=denoising_profile,
                attention_backend=attention_backend,
                assets=base_assets,
                output_dir=scratch / "generation",
                devices=devices,
                seed=seed,
                prefetch=prefetch,
                finish_view=finish_view,
            )
            PROGRESS.info("Saving and validating generated videos", extra={"fraction": 0.92})
            summary = write_output(
                clip=clip_info,
                conditioning=conditioning,
                generated=generated,
                destination=work,
                motion=motion,
                model_identity=model_identity,
                pipeline_started=pipeline_started,
            )
    finally:
        gvhmr_imports.shutdown(wait=True, cancel_futures=True)
        if prefetch is not None:
            prefetch.close()
        if scratch is not None:
            _discard_scratch(scratch)
    summary["output_dir"] = str(destination)
    PROGRESS.info("Inference complete", extra={"fraction": 1.0})
    views = [frames for frames in generated.target_frames if frames is not None]
    return PipelineResult(summary=summary, views=views if len(views) == len(generated.targets) else None)
