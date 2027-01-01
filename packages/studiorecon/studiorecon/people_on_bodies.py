"""The stage ``people`` the other way: splats on every person's fitted body (``skinned``), carried by its skeleton. It needs the layer ``bodies``."""

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip
from open4dgs.prior import ClipPriors
from open4dgs.prior_layer import compute_clip_priors
from open4dgs.trigs_adapter import GSPLAT_NEAR_M, TrainedClip
from rerun import AnyValues
from serde import serde
from serde.json import from_json, to_json
from simplecv.catalog_layers import atomic_recording
from simplecv.gpu_memory import free_gpu
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor
from trigs.core.camera import CameraConfig

from studiorecon.body import Body
from studiorecon.body_fit import denied_by, read_bodies
from studiorecon.clip import raster_clip, read_clip, serve_clip
from studiorecon.contract import BODIES_LAYER, HELD_LAYER, PEOPLE_LAYER, checkpoint_file, layer_file, window_layer
from studiorecon.held import HELD_ID, read_held, rod_body
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks
from studiorecon.skinned import Film, SkinnedConfig, SkinnedPeople, train_skinned


@serde
@dataclass(frozen=True, slots=True)
class SkinnedMeta:
    """What a checkpoint of skinned people says of its making; the same names as ``CheckpointMeta`` where a scene folder is checked."""

    train: SkinnedConfig
    fps: float
    num_frames: int
    world_T_cam: Float32[ndarray, "c 4 4"]
    """The training cameras, in the clip's order."""
    K: Float32[ndarray, "c 3 3"]
    """The first pixel's centre is at 0.5."""
    sizes: tuple[tuple[int, int], ...]
    """(width, height) per camera."""


@dataclass(frozen=True, slots=True)
class SkinnedClip:
    """Trained people on their bodies, with the calls that the scorer makes on a ``TrainedClip``."""

    people: SkinnedPeople
    meta: SkinnedMeta
    train_seconds: float = 0.0

    @property
    def num_frames(self) -> int:
        return self.meta.num_frames

    @classmethod
    def for_clip(cls, people: SkinnedPeople, clip: MultiViewClip, train_seconds: float = 0.0) -> "SkinnedClip":
        """The people who were trained on ``clip``."""
        raster: MultiViewClip = raster_clip(clip)
        meta = SkinnedMeta(
            train=people.config, fps=float(clip.fps), num_frames=len(clip.frame_indices), sizes=tuple(clip.sizes),
            world_T_cam=clip.world_T_cam.float().cpu().numpy(), K=raster.K.float().cpu().numpy(),
        )  # fmt: skip
        return cls(people, meta, train_seconds)

    def render(
        self, cameras: CameraConfig, cam: int, frame: int, near_m: float = GSPLAT_NEAR_M
    ) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w 1"]]:
        """RGB (premultiplied over black) and alpha of camera ``cam`` at clip frame ``frame``, as ``TrainedClip.render``; nothing nearer than ``near_m`` is drawn."""
        size: tuple[int, int] = (int(cameras.widths[cam]), int(cameras.heights[cam]))
        with torch.no_grad():
            rgb, alpha = self.people.render(torch.linalg.inv(cameras.viewmats[cam]), cameras.Ks[cam], size, frame, near_m)
        return rgb.clamp(0.0, 1.0), alpha[..., None]

    def save(self, path: Path) -> None:
        """One file: the bodies, what was trained on them, and ``meta`` as JSON. ``load_people`` reads it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        part: Path = path.with_suffix(".part")
        bodies: list[dict[str, Tensor | int]] = [
            {name: getattr(body, name) for name in Body.__slots__} for body in (b.to(torch.device("cpu")) for b in self.people.bodies)
        ]
        state: dict[str, Tensor] = {name: value.cpu() for name, value in self.people.state_dict().items()}
        torch.save(
            {"skinned": bodies, "state": state, "degree": self.people.degree, "with_time": self.people.with_time, "meta": to_json(self.meta)}, part
        )
        part.replace(path)


def load_people(path: Path, device: torch.device) -> TrainedClip | SkinnedClip:
    """The people of a checkpoint, whichever way they were made."""
    held = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "skinned" not in held:
        return TrainedClip.load(path, device)
    meta: SkinnedMeta = from_json(SkinnedMeta, held["meta"])
    people = SkinnedPeople([Body(**body) for body in held["skinned"]], meta.train, device)
    people.load_state_dict(held["state"])
    people.degree, people.with_time = held["degree"], held["with_time"]
    return SkinnedClip(people.requires_grad_(False), meta)


def films_of(
    clip: MultiViewClip, people: ClipPeople, priors: ClipPriors, who: tuple[int, ...], held: tuple[UInt8[Tensor, "frames h w"], ...] | None = None
) -> list[Film]:
    """The input cameras as the trainer takes them, showing the people in ``who``, and the things in ``who`` by their id images ``held``."""
    holders: tuple[int, ...] = tuple(person - HELD_ID for person in who if person >= HELD_ID)

    def shown(camera: int) -> Bool[Tensor, "frames h w"]:
        mask: Bool[Tensor, "frames h w"] = people.mask(camera, tuple(person for person in who if person < HELD_ID))
        return mask if held is None else mask | torch.isin(held[camera], torch.tensor([holder + 1 for holder in holders], dtype=torch.uint8))

    frames: int = len(clip.frame_indices)
    K: Float32[Tensor, "c 3 3"] = raster_clip(clip).K.float()
    return [
        Film(
            pictures=clip.frames[camera],
            masks=shown(camera),
            world_T_cam=clip.world_T_cam[camera].float().expand(frames, -1, -1),
            K=K[camera].expand(frames, -1, -1),
            people=tuple(range(len(who))),
            depth=priors.depth[camera].float(),
            normals=priors.normals[camera],
        )
        for camera in range(len(clip.camera_names))
    ]


def train_on_bodies(
    clip: MultiViewClip,
    people: ClipPeople,
    bodies: tuple[Body, ...],
    priors: ClipPriors,
    config: SkinnedConfig,
    device: torch.device,
    held: tuple[UInt8[Tensor, "frames h w"], ...] | None = None,
) -> SkinnedClip:
    """Splats on the bodies, from the colours that the cameras show there, trained on every frame of every camera. Held things are bodies too
    (``held.rod_body``), and ``held`` has their pixels."""
    started: float = time.perf_counter()
    films: list[Film] = [
        dataclasses.replace(
            film,
            **{
                name: value.to(device)
                for name in ("pictures", "masks", "world_T_cam", "K", "depth", "normals")
                if (value := getattr(film, name)) is not None
            },
        )
        for film in films_of(clip, people, priors, tuple(body.person for body in bodies), held)
    ]
    model = SkinnedPeople(list(bodies), config, device)
    model.start_colours(films)
    train_skinned(model, films)
    return SkinnedClip.for_clip(model, clip, time.perf_counter() - started)


def build_people_on_bodies(
    folder: Path, segment: str, window: int, frames: tuple[int, int], config: SkinnedConfig, seed: int, held: bool = False
) -> None:
    """Reconstruct the people of one window of a scene folder on their fitted bodies, with what they hold when ``held`` (it needs that layer).

    Raises:
        ValueError: If nobody in the window has a body.
    """
    config = dataclasses.replace(config, seed=seed)
    run: RunStart = start_run(config, source=Path(__file__))
    with serve_clip(folder, (MASKS_LAYER, BODIES_LAYER, *((HELD_LAYER,) if held else ()))) as local:
        clip: MultiViewClip = read_clip(local, frames)
        people: ClipPeople = read_people_masks(local, clip)
        bodies: tuple[Body, ...] = tuple(body for body in read_bodies(local, clip) if body.person in people.people and body.present.any())
        rods, held_ids = read_held(local, clip) if held else ((), None)
    left_out: dict[int, str] = {person: "no body was fitted" for person in people.people if person not in {body.person for body in bodies}}
    left_out |= {body.person: f"the body stands before {name}, which never shows them" for body in bodies if (name := denied_by(body, clip, people))}
    bodies = tuple(body for body in bodies if body.person not in left_out)
    rods = tuple(rod for rod in rods if rod.person not in left_out)
    if not bodies:
        raise ValueError(f"{segment}: nobody has a body in the frames {frames}")
    from monopriors.models.moge_v2 import MoGeV2TorchPredictor

    priors: ClipPriors = compute_clip_priors(clip, clip.camera_names, MoGeV2TorchPredictor())
    free_gpu()
    things: tuple[Body, ...] = tuple(rod_body(rod, bodies[0].parents) for rod in rods)
    trained: SkinnedClip = train_on_bodies(clip, people, (*bodies, *things), priors, config, torch.device("cuda"), held_ids)
    write_skinned_people(folder, segment, window, frames, trained, left_out, run)


def write_skinned_people(
    folder: Path, segment: str, window: int, frames: tuple[int, int], trained: SkinnedClip, left_out: dict[int, str], run: RunStart
) -> None:
    """Write the checkpoint, then the layer: who is in the model, who is not and why, and the run record."""
    layer: str = window_layer(PEOPLE_LAYER, window)
    trained.save(checkpoint_file(folder, layer, segment))
    values = AnyValues(
        frames=list(frames),
        people=np.array([body.person for body in trained.people.bodies if body.person < HELD_ID], dtype=np.int64),
        holders=np.array([body.person - HELD_ID for body in trained.people.bodies if body.person >= HELD_ID], dtype=np.int64),
        left_out=np.array(list(left_out), dtype=np.int64),
        left_out_why=list(left_out.values()),
        rows=len(trained.people.places),
        train_seconds=trained.train_seconds,
    )
    with atomic_recording(layer_file(folder, layer, segment), application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        recording.send_property(layer, values)
        write_run_record(recording, run.finish(layer, segment))
