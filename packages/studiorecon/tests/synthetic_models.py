"""Room and people of the synthetic scene as Gaussian models: points of the true surfaces, no training."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from synthetic_scene import COLOURS, RADII, SyntheticScene

if TYPE_CHECKING:
    from open4dgs.init_cloud import InitCloud
    from open4dgs.trigs_adapter import TrainedClip


def room_model(scene: SyntheticScene, *, sh_degree: int = 1, points_per_camera: int = 6000) -> "TrainedClip":
    """Static Gaussians on the walls that the cameras see."""
    from open4dgs.trigs_adapter import TrainConfig, untrained_clip

    from studiorecon.room import Plates, RoomConfig, lift_plates, raster_clip, room_clip

    plates = Plates(rgb=tuple(torch.from_numpy(scene.empty_rgb)), seen=scene.clip.valid)
    cloud = lift_plates(scene.clip, plates, torch.from_numpy(scene.empty_depth_m), RoomConfig(points_per_camera=points_per_camera), seed=0)
    model = untrained_clip(raster_clip(room_clip(scene.clip, plates)), cloud, TrainConfig(sh_degree=sh_degree), (), torch.device("cpu"))
    return model.with_params({**model.params, "opacities": torch.full_like(model.params["opacities"], 4.0)})


def people_cloud(scene: SyntheticScene, *, points: int = 600) -> "InitCloud":
    """Moving points on the bodies' surfaces, a fresh set at every second frame."""
    from open4dgs.init_cloud import InitCloud

    count = len(scene.clip.frame_indices)
    directions = np.random.default_rng(0).normal(size=(points, 3))
    surface = directions / np.linalg.norm(directions, axis=1, keepdims=True) * RADII
    middles = scene.joints.xyz.mean(axis=2) - scene.joints.xyz.mean(axis=2)[:, :1]  # how far each person has walked
    starts = np.array([[-0.7, -0.5, RADII[2]], [0.6, 0.7, RADII[2]]])
    keyframes = np.arange(0, count, 2)
    # Rows are grouped by keyframe, then by person.
    positions = np.concatenate([starts[p] + middles[p, k] + surface for k in keyframes for p in range(2)])
    velocities = np.concatenate([np.tile(middles[p, 1], (points, 1)) for _ in keyframes for p in range(2)])
    frames = np.repeat(keyframes, 2 * points)
    return InitCloud(
        positions=positions.astype(np.float32),
        velocities=velocities.astype(np.float32),
        colors=np.tile(np.repeat(COLOURS, points, axis=0), (len(keyframes), 1)).astype(np.float32),
        times=(frames[:, None] / (count - 1)).astype(np.float32),
        frames=frames.astype(np.int32),
        frame_start=0,
        frame_end=count - 1,
        keyframe_step=2,
        fps=scene.clip.fps,
        source_frame_start=int(scene.clip.frame_indices[0]),
        dataset="",
        segment_id="",
        method="synthetic",
    )


def people_model(scene: SyntheticScene, *, sh_degree: int = 3) -> "TrainedClip":
    """The points of ``people_cloud`` as Gaussians."""
    from open4dgs.trigs_adapter import TrainConfig, untrained_clip

    from studiorecon.room import raster_clip

    cloud = people_cloud(scene)
    model = untrained_clip(raster_clip(scene.clip), cloud, TrainConfig(sh_degree=sh_degree), (), torch.device("cpu"))
    # .asog keeps the translation of a row only along its rotation axis: turn a little about the walk, as trained rows do.
    walk = torch.nn.functional.normalize(torch.from_numpy(cloud.velocities), dim=1)
    return model.with_params({**model.params, "opacities": torch.full_like(model.params["opacities"], 4.0), "zeta_base_r": 1e-3 * walk})


def write_models(folder: Path, segment: str, scene: SyntheticScene) -> None:
    """Room and people of window 0 as their stages leave them: checkpoints, layers and run records. Person 1 is left out."""
    from open4dgs.prior import ClipPriors
    from simplecv.run_record import start_run

    from studiorecon.clip import layer_file
    from studiorecon.contract import ROOM_LAYER, checkpoint_file
    from studiorecon.people import PeopleStart, write_people
    from studiorecon.room import Plates, write_room

    run = start_run("synthetic", source=Path(__file__))
    plates = Plates(rgb=tuple(torch.from_numpy(scene.empty_rgb)), seen=scene.clip.valid)
    grey = tuple(torch.full((2, *seen.shape, 3), 128, dtype=torch.uint8) for seen in plates.seen)
    priors = ClipPriors(scene.clip.camera_names, scene.clip.frame_indices[:2], tuple(image[..., 0].half() for image in grey), grey)
    room_model(scene).save(checkpoint_file(folder, ROOM_LAYER, segment))
    write_room(layer_file(folder, ROOM_LAYER, segment), segment, scene.clip, plates, torch.from_numpy(scene.empty_depth_m), priors, run)
    start = PeopleStart(cloud=people_cloud(scene), people=(0,), left_out={1: "no start points"})
    write_people(folder, segment, 0, start, people_model(scene), run)
