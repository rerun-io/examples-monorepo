"""What one page (or one CLI run) has made so far, so that a finished step is not run again."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from jaxtyping import UInt8
from torch import Tensor

from photo_spin.control import Control
from photo_spin.matte import CutOut
from photo_spin.scene import Scene
from photo_spin.spin import Orientation
from photo_spin.steps import StepName, Steps

KEEP: int = 3
"""Photos and videos kept for each page; a video takes up to 0.5 GB of RAM until its 3D step is done, then little."""


class VideoKey(NamedTuple):
    """Everything that changes the video."""

    photo: str
    """Hash of the photo's file."""
    orientation: Orientation
    seed: int
    cut_out: bool
    follow: bool
    """Follow a 3D body; False without the cut-out, which it needs."""


@dataclass(frozen=True, slots=True)
class Masks:
    """The person in every frame, with the files."""

    cut: CutOut | None
    """For the 3D step; None once that is done."""
    files: list[Path]
    """The cut-out video and the zip of RGBA frames."""


@dataclass(frozen=True, slots=True)
class SceneFile:
    """The 3D part, with its recording."""

    scene: Scene
    file: Path


@dataclass(slots=True)
class Made:
    """One video and what came from it. Each part is set once it is complete, files included: a stopped run leaves nothing half done."""

    frames: UInt8[Tensor, "n 3 h w"] | None
    """For the masks; None once they are done."""
    video: Path
    masks: Masks | None = None
    scene: SceneFile | None = None
    body_note: str = ""
    """Why the video follows no 3D body although it should; empty if it does."""


@dataclass(slots=True)
class Results:
    """The latest photos and videos.

    Only the run that holds the app's slot writes here, and the page reads with single look-ups; so there is no lock. (Gradio copies
    the first one for every page, and a lock cannot be copied.)
    """

    cuts: dict[str, CutOut] = field(default_factory=dict)
    videos: dict[VideoKey, Made] = field(default_factory=dict)
    bodies: dict[tuple[str, Orientation], list[Control] | str] = field(default_factory=dict)
    """What :func:`photo_spin.spin.follow_body` said about a photo: a new seed does not ask again."""

    def add_cut(self, photo: str, cut: CutOut) -> None:
        """Keep a cut-out photo, and forget the oldest."""
        self.cuts[photo] = cut
        if len(self.cuts) > KEEP:
            del self.cuts[next(iter(self.cuts))]

    def add_body(self, photo: str, orientation: Orientation, body: list[Control] | str) -> None:
        """Keep the 3D body of a photo, and forget the oldest."""
        self.bodies[photo, orientation] = body
        if len(self.bodies) > KEEP:
            del self.bodies[next(iter(self.bodies))]

    def add_video(self, key: VideoKey, made: Made) -> None:
        """Keep a video, and forget the oldest."""
        self.videos[key] = made
        if len(self.videos) > KEEP:
            del self.videos[next(iter(self.videos))]

    def find(self, key: VideoKey, steps: Steps) -> Made | None:
        """The video for these settings. With the video step off, a video made with other settings for the cut-out and the 3D body will do too."""
        if key in self.videos or steps.video:
            return self.videos.get(key)
        others: list[VideoKey] = [key._replace(cut_out=cut_out, follow=follow) for cut_out, follow in ((True, True), (True, False), (False, False))]
        return next((self.videos[other] for other in others if other in self.videos), None)

    def done(self, key: VideoKey, steps: Steps) -> frozenset[StepName]:
        """The steps that are ready for these settings."""
        made: Made | None = self.find(key, steps)
        ready: dict[StepName, bool] = {
            "cut_out": key.photo in self.cuts,
            "video": made is not None,
            "masks": made is not None and made.masks is not None,
            "scene": made is not None and made.scene is not None,
        }
        return frozenset(name for name, is_ready in ready.items() if is_ready)
