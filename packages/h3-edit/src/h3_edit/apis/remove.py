"""Remove a masked person from one video file: the command line."""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

import rerun as rr
import torch
import tyro
from jaxtyping import Bool
from minimax_h3.download import PERSON_REMOVER, fetch
from minimax_h3.layout import CLIP_FRAMES
from simplecv.rerun_log_utils import RerunTyroConfig
from torch import Tensor

from h3_edit.models import Models, OnStage
from h3_edit.parts import Part, gpu_parts, write_parts
from h3_edit.people import PeopleMasks, read_people
from h3_edit.plate import clean_plate, fill_from_plate, is_fixed
from h3_edit.remove import remove_person
from h3_edit.rerun_log import blueprint, log_frames
from h3_edit.shadow import with_shadow
from h3_edit.video import Video, read_video

View: TypeAlias = Literal["auto", "fixed", "moving"]
"""Whether the camera stands still; ``auto`` looks at the video."""


@dataclass(frozen=True, slots=True)
class RemoveConfig:
    """Whom to remove from one video: a mask video, or people of a ``people_masks`` layer."""

    video: Annotated[Path, tyro.conf.Positional]
    """The video."""
    mask: Path | None = None
    """A video of the same size and length: white where the person is, black elsewhere."""
    people: Path | None = None
    """A ``people_masks`` layer (.rrd) instead of the mask."""
    camera: str = "rig_01/cam_00"
    """The video's camera in the layer."""
    person: tuple[int, ...] = ()
    """The numbers of the people to remove, as in the layer; empty takes all."""
    first_frame: int = 0
    """The layer's ``frame_index`` of the video's first frame."""
    view: View = "auto"
    """Whether the camera stands still. Then the background comes from the frames that show it, and H3 draws only the rest."""
    shadow: bool = False
    """Experimental, for a camera that moves: SAM 3 looks for the person's shadow on the ground, and it goes too. Finds hard shadows only.
    With a fixed camera the shadow goes in any case."""
    seed: int = 1
    """Another seed draws another background."""
    output_dir: Path = Path("outputs/h3-edit")
    """Where the result goes."""

    def masks(self, count: int) -> PeopleMasks:
        """Read whom to remove and whom to keep.

        Raises:
            ValueError: If there is not exactly one source of masks, or it does not have what is asked for.
        """
        if (self.mask is None) == (self.people is None):
            raise ValueError("Give either a mask video or a people layer.")
        if self.people is not None:
            return read_people(self.people, self.camera, self.person or None, self.first_frame, count)
        assert self.mask is not None
        chosen: Bool[Tensor, "n h w"] = read_video(self.mask).frames.amax(dim=1) > 127
        return PeopleMasks(chosen, torch.zeros_like(chosen))


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Remove a masked person from a video: H3 draws what is behind."""

    remove: Annotated[RemoveConfig, tyro.conf.arg(name="")]
    rr_config: RerunTyroConfig
    """The Rerun viewer or file that shows the run."""


def run(config: RemoveConfig, models: Models, on_stage: OnStage) -> Path:
    """Remove, show the parts in the current recording, and write the file.

    Args:
        config: The videos and the seed.
        models: Loaded here if they are not.
        on_stage: Called with one line at every stage and step; what it raises ends the run.

    Returns:
        The path of the finished video.

    Raises:
        GpuBusyError: If another program holds the GPU.
        ValueError: If a video cannot be read or is too long, or the mask does not fit.
    """
    on_stage("Reading the video")
    video: Video = read_video(config.video)
    height, width = video.frames.shape[2:]
    if width % 2 or height % 2:
        raise ValueError(f"The video is {width}x{height}; both sides must be even.")
    masks: PeopleMasks = config.masks(len(video.frames))
    if masks.chosen.shape != (len(video.frames), height, width):
        raise ValueError(f"The mask has {tuple(masks.chosen.shape)} (frames, height, width), the video {(len(video.frames), height, width)}.")
    rr.send_blueprint(blueprint())
    log_frames("source", video.frames, 0, video.fps)
    path: Path = config.output_dir / f"{config.video.stem}-removed-seed{config.seed}.mp4"
    frames, left = video.frames, masks.chosen
    if config.view == "fixed" or (config.view == "auto" and is_fixed(frames, masks.chosen | masks.others)):
        on_stage("The camera stands still: taking the background from the other frames")
        frames, left = fill_from_plate(frames, masks.chosen, clean_plate(frames, masks.chosen | masks.others), keep=masks.others)
    elif config.shadow and left.any():
        left = with_shadow(frames, left, masks.others, on_stage)
    parts: Iterator[Part] = (Part(start, frames[start : start + CLIP_FRAMES]) for start in range(0, len(frames), CLIP_FRAMES))
    if left.any():
        if not models.loaded:
            on_stage("Loading the video model, only for the first video")
        fetch("ref2va", [PERSON_REMOVER])
        parts = gpu_parts(remove_person(models.remover, frames, left, seed=config.seed, keep=masks.others, on_stage=on_stage), on_stage)
    write_parts(parts, path, (width, height), video, config.video, on_stage)
    return path


def main(config: RunConfig) -> None:
    """The command line."""
    started: float = time.perf_counter()

    def on_stage(line: str) -> None:
        print(f"{time.perf_counter() - started:6.1f} s  {line}", flush=True)

    path: Path = run(config.remove, Models(), on_stage)
    on_stage(f"Done: {path}")
