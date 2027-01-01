"""The people: 4D Gaussians of one window, trained by open4dgs on everybody at once.

Every person gets a start cloud of their own (MoGe-2 depth, scaled to that person's joints); the trainer sees the joined
cloud and the union of the masks. Somebody whom no camera can place in the world is left out, and the layer says so.
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float32, Int64
from monopriors.models.moge_v2 import MoGeV2TorchPredictor
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip
from open4dgs.init_cloud import InitCloud, log_init_cloud
from open4dgs.prior import ClipPriors, MonoPriorLoss, PriorConfig
from open4dgs.prior_layer import compute_clip_priors
from open4dgs.properties import rrd_cells
from open4dgs.run_log import log_scalars
from open4dgs.selfcap_init import moge_lift_init
from open4dgs.trigs_adapter import TrainConfig, TrainedClip, train_clip
from rerun import AnyValues
from rerun.chunk import RrdReader
from simplecv.catalog_layers import atomic_recording
from simplecv.gpu_memory import free_gpu
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor

from studiorecon.clip import DATASET, raster_clip, read_clip, serve_clip
from studiorecon.contract import JOINTS_LAYER, PEOPLE_LAYER, PRED_ROOT, Joints, checkpoint_file, layer_file, window_layer
from studiorecon.joints import read_joints
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks


@dataclass(frozen=True, slots=True)
class PeopleConfig:
    """Start cloud and training of the people."""

    keyframe_step: int = 3
    """Frames between the start cloud's keyframes."""
    points_per_view: int = 2000
    """Start points per person, camera and keyframe, before carving. The trainer keeps the number of rows."""
    min_pairs: int = 60
    """Joints on a person's own depth, over all keyframes, that a camera needs before its depth is scaled to them."""
    train: TrainConfig = field(default_factory=TrainConfig)
    """Trainer settings."""
    prior: PriorConfig = field(default_factory=PriorConfig)
    """MoGe-2 depth and normal losses."""


@dataclass(frozen=True, slots=True)
class PeopleStart:
    """Where the training starts, and who is in it."""

    cloud: InitCloud
    people: tuple[int, ...]
    """The people in the cloud."""
    left_out: dict[int, str]
    """People to reconstruct who are not in it, and why."""


def start_people(
    segment: str, clip: MultiViewClip, people: ClipPeople, joints: Joints, priors: ClipPriors, config: PeopleConfig, device: torch.device
) -> PeopleStart:
    """Lift every person from their own pixels and joints, and join the clouds.

    Raises:
        ValueError: If nobody can be lifted.
    """
    depths: dict[str, Tensor] = dict(zip(priors.camera_names, priors.depth, strict=True))
    clouds: dict[int, InitCloud] = {}
    left_out: dict[int, str] = {}
    for person, xyz in zip(joints.people, joints.xyz, strict=True):
        cloud, fits = moge_lift_init(
            clip,
            clip.camera_names,
            tuple(people.mask(camera, (person,)).float() for camera in range(len(clip.camera_names))),
            depths,
            np.repeat(xyz[None], len(clip.camera_names), axis=0),
            dataset=DATASET,
            segment_id=segment,
            keyframe_step=config.keyframe_step,
            points_per_view=config.points_per_view,
            min_pairs=config.min_pairs,
            seed=config.train.seed,
            device=device,
        )
        if cloud.num_rows:
            clouds[person] = cloud
        else:
            best: int = max(sum(pairs for _, _, pairs in rows[:-1]) for rows in fits.values())
            left_out[person] = f"no start points; {best} joints on own depth in the best camera, {config.min_pairs} needed"
    if not clouds:
        raise ValueError(f"nobody to reconstruct in frames {clip.frame_indices[0]} to {clip.frame_indices[-1]}: {left_out}")
    parts: list[InitCloud] = list(clouds.values())
    order: Int64[ndarray, " n"] = np.argsort(np.concatenate([part.frames for part in parts]), kind="stable")

    def joined(name: str) -> ndarray:
        return np.concatenate([getattr(part, name) for part in parts])[order]

    cloud = dataclasses.replace(
        parts[0],
        positions=joined("positions"),
        velocities=joined("velocities"),
        colors=joined("colors"),
        times=joined("times"),
        frames=joined("frames"),
        has_velocity=joined("has_velocity"),
        is_static=joined("is_static"),
        dynamic_allowed=joined("dynamic_allowed"),
    )
    return PeopleStart(cloud=cloud, people=tuple(clouds), left_out=left_out)


def train_people(clip: MultiViewClip, people: ClipPeople, start: PeopleStart, priors: ClipPriors, config: PeopleConfig) -> TrainedClip:
    """Train the start cloud on the people in it, matted onto black."""
    masks: tuple[Float32[Tensor, "t h w"], ...] = tuple(people.mask(camera, start.people).float() for camera in range(len(clip.camera_names)))
    raster: MultiViewClip = raster_clip(clip)
    loss = MonoPriorLoss(config.prior.at_steps(config.train.horizon), priors, masks, tuple(range(len(masks))), raster.K)
    return train_clip(raster, masks, start.cloud, config.train, holdout_names=(), prior=loss)


def write_people(folder: Path, segment: str, window: int, start: PeopleStart, trained: TrainedClip, run: RunStart) -> None:
    """Write the checkpoint, then the layer: who is in the model, the start cloud, the losses and the run record."""
    layer: str = window_layer(PEOPLE_LAYER, window)
    trained.save(checkpoint_file(folder, layer, segment))
    with atomic_recording(layer_file(folder, layer, segment), application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        recording.send_property(
            layer,
            AnyValues(
                frames=[start.cloud.source_frame_start, start.cloud.source_frame_start + trained.num_frames],
                people=np.array(start.people, dtype=np.int64),
                left_out=np.array(list(start.left_out), dtype=np.int64),
                left_out_why=list(start.left_out.values()),
                rows=start.cloud.num_rows,
                train_seconds=trained.train_seconds,
                peak_gpu_bytes=trained.peak_gpu_bytes,
            ),
        )
        log_init_cloud(start.cloud, recording, f"{PRED_ROOT}/window_{window:03d}/start_cloud")
        log_scalars(recording, {f"{layer}/{tag}": rows for tag, rows in trained.scalars.items()})
        write_run_record(recording, run.finish(layer, segment))


def read_people_layer(folder: Path, segment: str, window: int) -> tuple[tuple[int, ...], dict[int, str]]:
    """Who is in the model of a window, and who is not and why."""
    layer: str = window_layer(PEOPLE_LAYER, window)
    cells: dict[str, list] = rrd_cells(RrdReader(layer_file(folder, layer, segment)), layer)
    return tuple(cells["people"]), dict(zip(cells.get("left_out", []), cells.get("left_out_why", []), strict=True))


def build_people(folder: Path, segment: str, window: int, frames: tuple[int, int], config: PeopleConfig, seed: int) -> None:
    """Reconstruct the people of one window of a scene folder."""
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed))
    run: RunStart = start_run(config, source=Path(__file__))
    with serve_clip(folder, (MASKS_LAYER, JOINTS_LAYER)) as local:
        clip: MultiViewClip = read_clip(local, frames)
        people: ClipPeople = read_people_masks(local, clip)
        joints: Joints = read_joints(local, clip)
    priors: ClipPriors = compute_clip_priors(clip, clip.camera_names, MoGeV2TorchPredictor())
    free_gpu()
    start: PeopleStart = start_people(segment, clip, people, joints, priors, config, torch.device("cuda"))
    write_people(folder, segment, window, start, train_people(clip, people, start, priors, config), run)
