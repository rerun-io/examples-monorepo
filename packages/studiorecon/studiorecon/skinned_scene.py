"""The scene of a window when its people are splats on bodies: the room's splats and theirs, drawn in one pass, so that they hide each other.

``scene.join_models`` cannot make it: its one model moves every splat on a curve of its own, and no such curve follows a limb for longer than a frame
or two (on Sword 11 to 15 mm off after two frames, 21 to 27 mm after three)."""

from dataclasses import dataclass
from pathlib import Path

import torch
from gsplat.cuda._wrapper import spherical_harmonics
from jaxtyping import Float32
from open4dgs.trigs_adapter import GSPLAT_NEAR_M, TrainedClip
from torch import Tensor
from trigs.core.camera import CameraConfig

from studiorecon.people_on_bodies import SkinnedClip, draw, eye_of, load_people
from studiorecon.scene import join_models
from studiorecon.skinned import FrameOfSplats


@dataclass(frozen=True, slots=True)
class SkinnedScene:
    """Room and people, with the calls that the scorer makes on a ``TrainedClip``."""

    room: TrainedClip
    people: SkinnedClip

    @property
    def num_frames(self) -> int:
        return self.people.num_frames

    def render(
        self, cameras: CameraConfig, cam: int, frame: int, near_m: float = GSPLAT_NEAR_M
    ) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w 1"]]:
        """RGB (premultiplied over black) and alpha of camera ``cam`` at clip frame ``frame``, as ``TrainedClip.render``; nothing nearer than
        ``near_m`` is drawn."""
        with torch.no_grad():
            eye: Float32[Tensor, "3"] = eye_of(cameras, cam)
            still, moving = room_splats(self.room, eye), self.people.people.splats(eye, frame)
            both = FrameOfSplats(*(torch.cat([getattr(still, name), getattr(moving, name)]) for name in FrameOfSplats.__slots__))
            return draw(both, cameras, cam, near_m)


def room_splats(room: TrainedClip, eye: Float32[Tensor, "3"]) -> FrameOfSplats:
    """The room's splats, which stand still, with the colours that the trainer's rasterizer gives them from ``eye``."""
    places, turns, gamma = room.deform(0.0)
    waves: Float32[Tensor, "n k 3"] = room.params["sh0"][:, None]
    degree: int = room.sh_degree if "shN" in room.params else 0
    if degree:
        waves = torch.cat([waves, room.params["shN"]], dim=1)
    colour: Float32[Tensor, "n 3"] = (spherical_harmonics(degree, places - eye, waves) + 0.5).clamp(min=0.0)
    opacity: Float32[Tensor, " n"] = room.params["opacities"].sigmoid().reshape(-1) * gamma.reshape(-1)
    return FrameOfSplats(places, turns, room.params["scales"].exp(), opacity, colour)


def load_models(room: TrainedClip, people: Path, device: torch.device) -> tuple[TrainedClip | SkinnedScene, TrainedClip | SkinnedClip]:
    """A room joined with the people of a checkpoint, and these people alone, whichever way they were made."""
    alone: TrainedClip | SkinnedClip = load_people(people, device)
    return (SkinnedScene(room, alone) if isinstance(alone, SkinnedClip) else join_models(room, alone)), alone
