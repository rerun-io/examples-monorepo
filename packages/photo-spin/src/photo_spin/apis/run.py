"""The run that the CLI and the app share: a photo in; the parts that are switched on out, as files and in Rerun."""

import functools
import hashlib
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import tyro
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image, ImageOps
from simplecv.gpu_memory import free_gpu_gb
from simplecv.rerun_log_utils import RerunTyroConfig
from simplecv.video_encoder import encode_h264

from photo_spin.control import Control
from photo_spin.h3 import FPS, OnStage
from photo_spin.matte import CutOut, composite, cut_out
from photo_spin.rerun_log import log_photo, log_reference, log_scene, log_video_part, save_scene
from photo_spin.results import Made, Masks, Results, SceneFile, VideoKey
from photo_spin.scene import Scene, solve_scene
from photo_spin.spin import Models, Orientation, Reference, draw, follow_body, png, reference_picture, require_free_gpu
from photo_spin.steps import StepName, Steps, plan_line, resolve

WHITE: tuple[int, int, int] = (255, 255, 255)
"""Behind the person in the cut-out video."""
NO_CUT_OUT: str = "it needs the photo without its background"


@dataclass(frozen=True, slots=True)
class SpinConfig:
    """What to make of one photo."""

    image: Annotated[Path, tyro.conf.Positional]
    """The photo: one person, full body."""
    output_dir: Path = Path("outputs/photo-spin")
    """Where the files go."""
    seed: int = 42
    """Another seed gives another guess of the unseen side."""
    orientation: Orientation = "auto"
    """Shape of the video; auto takes the one that shows the person larger."""
    follow_body: bool = True
    """Let the video follow a 3D body (depth and pose), so that the person turns once, evenly. Needs the cut-out."""
    steps: Annotated[Steps, tyro.conf.arg(name="")] = field(default_factory=Steps)
    """The parts to run."""

    def key(self) -> VideoKey:
        """What decides whether a finished video can be used again."""
        return VideoKey(hashlib.sha256(self.image.read_bytes()).hexdigest(), self.orientation, self.seed, self.steps.cut_out, self.follow_body and self.steps.cut_out)


@dataclass(frozen=True, slots=True)
class RunResult:
    """What a run gives back."""

    files: list[Path]
    """For download: only the parts that are switched on."""
    ran: list[StepName]
    """The steps that were run; the others were ready or off."""
    note: str = ""
    """What to know about the 3D part; empty when it went well."""
    body_note: str = ""
    """Why the video follows no 3D body; empty if it does, or if that is switched off."""


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Turn the person in one photo once around. Every part has a switch."""

    spin: Annotated[SpinConfig, tyro.conf.arg(name="")]
    rr_config: RerunTyroConfig
    """The Rerun viewer or file that shows the run. No default: making one opens a viewer, before tyro has read the flags."""


def run(config: SpinConfig, models: Models, results: Results, on_stage: OnStage) -> RunResult:
    """Do the steps that are switched on and not ready yet, and log all that are switched on to the current recording.

    Args:
        config: The photo, the settings and the switches.
        models: Loaded by the steps that need them.
        results: What is ready from before; new results are added.
        on_stage: Told about the progress.

    Raises:
        GpuBusyError: If another program holds the GPU.
        ValueError: If there is no person in the photo.
    """
    key: VideoKey = config.key()
    steps: Steps = resolve(config.steps, results.done(key, config.steps))[0]
    todo: list[StepName] = [name for name in steps.on() if name not in results.done(key, steps)]
    no_body: bool = isinstance(results.bodies.get((key.photo, config.orientation)), str)  # known from an earlier run
    require_free_gpu(free_gpu_gb(), todo, follow=key.follow and not no_body)
    photo: UInt8[ndarray, "h w 3"] = np.asarray(ImageOps.exif_transpose(Image.open(config.image)).convert("RGB"))
    stem: str = f"{config.image.stem}-seed{config.seed}"
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_photo(photo)
    shown: list[StepName] = []
    files: list[Path] = []

    reference: Reference | None = None
    if steps.cut_out:
        if "cut_out" in todo:
            on_stage("Removing the background of the photo")
            results.add_cut(key.photo, cut_out(models.birefnet, torch.from_numpy(photo.copy()).permute(2, 0, 1)[None]))
        cut = results.cuts[key.photo]
        shown.append("cut_out")
        reference = reference_picture(photo, cut, config.orientation)
        log_reference(reference.picture, shown)
        files.append(config.output_dir / f"{config.image.stem}-cut-out.png")
        files[-1].write_bytes(png(cut, 0))

    if "video" in todo:
        body: list[Control] | str = NO_CUT_OUT if config.follow_body else ""
        if reference is None:
            reference = reference_picture(photo, None, config.orientation)
        if key.follow:
            assert reference.person is not None  # a body is followed only with the cut-out
            if (key.photo, config.orientation) not in results.bodies:
                results.add_body(key.photo, config.orientation, follow_body(models, reference.picture, reference.person, on_stage))
            body = results.bodies[key.photo, config.orientation]
        controls, body_note = ([], body) if isinstance(body, str) else (body, "")
        if body_note:
            body_note = f"The video may zoom or turn unevenly, because it follows no 3D body: {body_note}."
            on_stage(body_note)
        if not models.video_model_loaded:
            on_stage("Loading the video model, only for the first video")
        frames = draw(models.h3, reference.picture, config.seed, config.orientation, on_stage, controls)
        results.add_video(key, Made(frames, encode_h264(frames, FPS, config.output_dir / f"{stem}.mp4"), body_note=body_note))
    made: Made | None = results.find(key, steps)
    if made is None:  # only the cut-out, or nothing
        return RunResult(files, todo)
    if steps.video:
        shown.append("video")
        log_video_part(made.video, "video", shown)
        files.append(made.video)

    if "masks" in todo:
        on_stage("Removing the background of every frame")
        assert made.frames is not None  # only finished masks release them
        frames_cut: CutOut = cut_out(models.birefnet, made.frames)
        on_stage("Writing the frames")
        cut_video: Path = encode_h264(composite(frames_cut, WHITE), FPS, config.output_dir / f"{stem}-cut-out.mp4", cpu_threads=8)
        rgba: Path = config.output_dir / f"{stem}-rgba.zip"
        with zipfile.ZipFile(rgba, "w") as archive, ThreadPoolExecutor(8) as pool:  # stored: the PNGs are compressed already
            for index, data in enumerate(pool.map(functools.partial(png, frames_cut), range(len(frames_cut.rgb)))):
                archive.writestr(f"{index:04d}.png", data)
        made.masks = Masks(frames_cut, [cut_video, rgba])
        made.frames = None
    if steps.masks:
        assert made.masks is not None
        shown.append("masks")
        log_video_part(made.masks.files[0], "cut_out", shown)
        files += made.masks.files

    if "scene" in todo:
        assert made.masks is not None and made.masks.cut is not None  # resolve() sees to it
        on_stage("Finding cameras, depth and points")
        scene: Scene = solve_scene(made.masks.cut)
        made.scene = SceneFile(scene, save_scene(scene, config.output_dir / f"{stem}-3d.rrd"))
        made.masks = replace(made.masks, cut=None)
    if steps.scene:
        assert made.scene is not None
        shown.append("scene")
        log_scene(made.scene.scene, shown)
        files.append(made.scene.file)
        return RunResult(files, todo, made.scene.scene.note, made.body_note)
    return RunResult(files, todo, body_note=made.body_note)


def main(config: RunConfig) -> None:
    """The CLI."""
    started: float = time.perf_counter()

    def on_stage(line: str) -> None:
        print(f"{time.perf_counter() - started:6.1f} s  {line}", flush=True)

    steps, note = resolve(config.spin.steps, frozenset())
    if note:
        on_stage(note)
    on_stage(plan_line(steps, frozenset(), video_model_loaded=False, new_body=config.spin.follow_body and steps.cut_out))
    result: RunResult = run(config.spin, Models(), Results(), on_stage)
    if result.note:
        on_stage(result.note)
    if result.body_note:
        on_stage(result.body_note)
    on_stage("Done: " + ", ".join(str(path) for path in result.files))
