"""The stage ``people`` the other way: splats on every person's fitted body (``skinned``), carried by its skeleton. It needs the layer ``bodies``."""

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Bool, Float32, UInt8
from monopriors.models.moge_v2 import MoGeV2TorchPredictor
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip
from open4dgs.prior import ClipPriors
from open4dgs.prior_layer import compute_clip_priors
from open4dgs.trigs_adapter import GSPLAT_NEAR_M, CheckpointMeta, TrainedClip
from rerun import AnyValues
from serde import serde
from serde.json import from_json, to_json
from simplecv.catalog_layers import atomic_recording, atomic_write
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
from studiorecon.skinned import Film, FrameOfSplats, SkinnedConfig, SkinnedPeople, rasterize, train_skinned


@serde
@dataclass(frozen=True, slots=True)
class SkinnedMeta:
    """What a checkpoint of skinned people says of its making; the same names as ``CheckpointMeta`` where a scene folder is checked."""

    train: SkinnedConfig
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
            train=people.config, num_frames=people.frames, sizes=tuple(clip.sizes),
            world_T_cam=clip.world_T_cam.float().cpu().numpy(), K=raster.K.float().cpu().numpy(),
        )  # fmt: skip
        return cls(people, meta, train_seconds)

    def render(
        self, cameras: CameraConfig, cam: int, frame: int, near_m: float = GSPLAT_NEAR_M
    ) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w 1"]]:
        """RGB (premultiplied over black) and alpha of camera ``cam`` at clip frame ``frame``, as ``TrainedClip.render``; nothing nearer than ``near_m`` is drawn."""
        with torch.no_grad():
            return draw(self.people.splats(eye_of(cameras, cam), frame), cameras, cam, near_m)

    def save(self, path: Path) -> None:
        """One file: the bodies, what was trained on them, and ``meta`` as JSON. ``load_people`` reads it."""
        bodies: list[Body] = [body.to(torch.device("cpu")) for body in self.people.bodies]
        state: dict[str, Tensor] = {name: value.cpu() for name, value in self.people.state_dict().items()}
        with atomic_write(path) as part:
            torch.save({"skinned": [dict_of(body) for body in bodies], "state": state, "meta": to_json(self.meta)}, part)


def dict_of(body: Body) -> dict[str, Tensor | int]:
    return {field.name: getattr(body, field.name) for field in dataclasses.fields(body)}


def eye_of(cameras: CameraConfig, cam: int) -> Float32[Tensor, "3"]:
    """Where a camera stands."""
    return torch.linalg.inv(cameras.viewmats[cam])[:3, 3]


def draw(splats: FrameOfSplats, cameras: CameraConfig, cam: int, near_m: float) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w 1"]]:
    """RGB (premultiplied over black) and alpha of splats in camera ``cam``."""
    size: tuple[int, int] = (int(cameras.widths[cam]), int(cameras.heights[cam]))
    rgb, alpha = rasterize(splats, cameras.viewmats[cam], cameras.Ks[cam], size, near_m)
    return rgb.clamp(0.0, 1.0), alpha


def read_meta(path: Path) -> CheckpointMeta | SkinnedMeta:
    """What a checkpoint of a room or of people, made either way, says of its making."""
    held = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return from_json(SkinnedMeta, held["meta"]) if "skinned" in held else TrainedClip.load(path, torch.device("cpu")).meta


def load_people(path: Path, device: torch.device) -> TrainedClip | SkinnedClip:
    """The people of a checkpoint, whichever way they were made."""
    held = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "skinned" not in held:
        return TrainedClip.load(path, device)
    meta: SkinnedMeta = from_json(SkinnedMeta, held["meta"])
    people = SkinnedPeople([Body(**body) for body in held["skinned"]], meta.train, device)
    people.load_state_dict(held["state"])
    return SkinnedClip(people.requires_grad_(False), meta)


def shown_masks(people: ClipPeople, bodies: list[Body], held: tuple[UInt8[Tensor, "frames h w"], ...] | None) -> list[Bool[Tensor, "frames h w"]]:
    """Per camera the pixels of every body in the frames in which it is there: people's from their masks, held things' from the id images of
    ``held.read_held``. In the other frames the model draws nothing of them, so nothing may ask for them."""
    masks: list[Bool[Tensor, "frames h w"]] = []
    for camera, ids in enumerate(people.ids):
        shown: Bool[Tensor, "frames h w"] = torch.zeros(ids.shape, dtype=torch.bool)
        for body in bodies:
            pixels: UInt8[Tensor, "frames h w"] = held[camera] if held is not None and body.person >= HELD_ID else ids
            shown |= (pixels == body.person % HELD_ID + 1) & body.present[:, None, None]
        masks.append(shown)
    return masks


def train_on_bodies(
    clip: MultiViewClip,
    masks: list[Bool[Tensor, "frames h w"]],
    bodies: list[Body],
    priors: ClipPriors,
    config: SkinnedConfig,
    device: torch.device,
) -> SkinnedClip:
    """Splats on the bodies, from the colours that the cameras show there, trained on every frame of every camera. Held things are bodies too
    (``held.rod_body``); ``masks`` has the pixels of all bodies, per camera."""
    started: float = time.perf_counter()
    K: Float32[Tensor, "c 3 3"] = raster_clip(clip).K.float()
    films: list[Film] = [
        Film(
            pictures=clip.frames[camera].to(device),
            masks=mask.to(device),
            world_T_cam=clip.world_T_cam[camera].float().to(device),
            K=K[camera].to(device),
            depth=priors.depth[camera].float().to(device),
            normals=priors.normals[camera].to(device),
        )
        for camera, mask in enumerate(masks)
    ]
    model = SkinnedPeople(bodies, config, device)
    model.start_colours(films)
    train_skinned(model, films)
    return SkinnedClip.for_clip(model, clip, time.perf_counter() - started)


def build_people_on_bodies(
    folder: Path, segment: str, window: int, frames: tuple[int, int], config: SkinnedConfig, seed: int
) -> None:
    """Reconstruct the people of one window of a scene folder on their fitted bodies, with what they hold when ``config.held`` (it needs that layer).

    Raises:
        ValueError: If nobody in the window has a body.
    """
    config = dataclasses.replace(config, seed=seed)
    run: RunStart = start_run(config, source=Path(__file__))
    with serve_clip(folder, (MASKS_LAYER, BODIES_LAYER, *((HELD_LAYER,) if config.held else ()))) as local:
        clip: MultiViewClip = read_clip(local, frames)
        people: ClipPeople = read_people_masks(local, clip)
        bodies: list[Body] = [body for body in read_bodies(local, clip) if body.person in people.people and body.present.any()]
        rods, held_ids = read_held(local, clip) if config.held else ((), None)
    left_out: dict[int, str] = {person: "no body was fitted" for person in people.people if person not in {body.person for body in bodies}}
    left_out |= {body.person: f"the body stands before {name}, which never shows them" for body in bodies if (name := denied_by(body, clip, people))}
    bodies = [body for body in bodies if body.person not in left_out]
    if not bodies:
        raise ValueError(f"{segment}: nobody has a body in the frames {frames}")
    holders: set[int] = {body.person for body in bodies}
    bodies += [rod_body(rod, bodies[0].parents) for rod in rods if rod.person in holders]
    priors: ClipPriors = compute_clip_priors(clip, clip.camera_names, MoGeV2TorchPredictor())
    free_gpu()
    trained: SkinnedClip = train_on_bodies(clip, shown_masks(people, bodies, held_ids), bodies, priors, config, torch.device("cuda"))
    write_skinned_people(folder, segment, window, frames, trained, left_out, run)


def write_skinned_people(
    folder: Path, segment: str, window: int, frames: tuple[int, int], trained: SkinnedClip, left_out: dict[int, str], run: RunStart
) -> None:
    """Write the checkpoint, then the layer: who is in the model, who is not and why, and the run record."""
    layer: str = window_layer(PEOPLE_LAYER, window)
    persons: list[int] = [body.person for body in trained.people.bodies]
    trained.save(checkpoint_file(folder, layer, segment))
    values = AnyValues(
        frames=list(frames),
        people=np.array([person for person in persons if person < HELD_ID], dtype=np.int64),
        holders=np.array([person - HELD_ID for person in persons if person >= HELD_ID], dtype=np.int64),
        left_out=np.array(list(left_out), dtype=np.int64),
        left_out_why=list(left_out.values()),
        rows=len(trained.people.places),
        train_seconds=trained.train_seconds,
    )
    with atomic_recording(layer_file(folder, layer, segment), application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        recording.send_property(layer, values)
        write_run_record(recording, run.finish(layer, segment))
