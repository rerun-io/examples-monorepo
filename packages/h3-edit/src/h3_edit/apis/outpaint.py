"""Outpaint one video file: the run that the command line and the app share."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

import rerun as rr
import tyro
from minimax_h3.download import FL2V_TURBO, fetch
from minimax_h3.sampler import Schedule, euler, res_multistep
from simplecv.rerun_log_utils import RerunTyroConfig

from h3_edit.canvas import Margins, fit_canvas, margins_for
from h3_edit.models import Models
from h3_edit.outpaint import OnStage, Settings, outpaint
from h3_edit.parts import write_parts
from h3_edit.rerun_log import blueprint, log_frames
from h3_edit.video import Video, read_video

Quality: TypeAlias = Literal["fast", "fine"]
"""``fast`` draws in 4 steps with a LoRA; ``fine`` in 20 without."""
Shape: TypeAlias = Literal["16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "margins"]
"""Width to height of the result; ``margins`` takes the four margins instead."""
MAX_FRAMES: int = 1500
"""A minute at 24 fps."""


@dataclass(frozen=True, slots=True)
class OutpaintConfig:
    """What to add to one video."""

    video: Annotated[Path, tyro.conf.Positional]
    """The video."""
    shape: Shape = "16:9"
    """Shape of the result."""
    place: float = 0.5
    """Where the source goes along the side that grows: 0 left or top, 0.5 the middle, 1 right or bottom."""
    left: int = 0
    """Pixels to add on the left, with ``--shape margins``."""
    right: int = 0
    """Pixels to add on the right."""
    top: int = 0
    """Pixels to add above."""
    bottom: int = 0
    """Pixels to add below."""
    prompt: str = ""
    """What the scene shows, also beyond the edges. It may stay empty."""
    seed: int = 1
    """Another seed gives another border."""
    quality: Quality = "fast"
    """Fast or fine."""
    output_dir: Path = Path("outputs/h3-edit")
    """Where the result goes."""

    def margins(self, size: tuple[int, int]) -> Margins:
        """The pixels to add around a video of ``size`` (width, height); both sides of the result are even."""
        if self.shape != "margins":
            width, height = (int(side) for side in self.shape.split(":"))
            return margins_for(size, (width, height), self.place)
        odd_x, odd_y = (size[0] + self.left + self.right) % 2, (size[1] + self.top + self.bottom) % 2
        wider_right, taller_below = self.right > 0 or self.left == 0, self.bottom > 0 or self.top == 0
        return Margins(self.left + odd_x * (not wider_right), self.top + odd_y * (not taller_below), self.right + odd_x * wider_right, self.bottom + odd_y * taller_below)


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Make a video wider or taller: H3 draws what the camera did not see."""

    outpaint: Annotated[OutpaintConfig, tyro.conf.arg(name="")]
    rr_config: RerunTyroConfig
    """The Rerun viewer or file that shows the run."""


def settings_of(quality: Quality) -> Settings:
    """How H3 draws."""
    if quality == "fast":
        return Settings(steps=euler(Schedule.linear(4, 6.0)))
    return Settings(steps=res_multistep(Schedule.linear(20, 12.0)))


def run(config: OutpaintConfig, models: Models, on_stage: OnStage) -> Path:
    """Outpaint, show the parts in the current recording, and write the file.

    Raises:
        GpuBusyError: If another program holds the GPU.
        ValueError: If the video cannot be read, is too long, or the shape adds nothing or too much.
    """
    on_stage("Reading the video")
    video: Video = read_video(config.video, MAX_FRAMES)
    height, width = video.frames.shape[2:]
    margins: Margins = config.margins((width, height))
    fit_canvas((width, height), margins)  # a shape that is not possible stops here, before the models load
    rr.send_blueprint(blueprint())
    log_frames("source", video.frames, 0, video.fps)
    path: Path = config.output_dir / f"{config.video.stem}-{config.shape.replace(':', 'x')}-seed{config.seed}.mp4"
    size: tuple[int, int] = (width + margins.left + margins.right, height + margins.top + margins.bottom)
    if not models.loaded:
        on_stage("Loading the video model, only for the first video")
    painter = models.painter
    painter.use_loras(config.quality == "fast")
    parts = outpaint(painter, video.frames, margins, config.prompt, config.seed, settings_of(config.quality), on_stage)
    write_parts(parts, path, size, video, config.video, on_stage)
    return path


def main(config: RunConfig) -> None:
    """The command line."""
    started: float = time.perf_counter()

    def on_stage(line: str) -> None:
        print(f"{time.perf_counter() - started:6.1f} s  {line}", flush=True)

    fetch("fl2va", [FL2V_TURBO])
    path: Path = run(config.outpaint, Models(), on_stage)
    on_stage(f"Done: {path}")
