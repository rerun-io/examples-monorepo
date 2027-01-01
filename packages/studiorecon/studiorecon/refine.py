"""Cleaned views of the half-trained room, for the second half of its training, as StudioRecon refines its background.

The camera goes once more around the loop of the generated views, and up and down on the way, so it sees the room from places that
neither the plates nor the generated views show. The half-trained room is drawn there and cleaned by ArtiFixer with the plates as
references. The people are in none of it: the room is trained without them.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dataforge.interpolation import interpolate_positions, slerp
from jaxtyping import Float64, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip, scale_intrinsics
from open4dgs.evaluate import cameras_up
from open4dgs.trigs_adapter import TrainedClip, camera_config
from scipy.spatial.transform import Rotation
from simplecv.catalog_layers import LocalSegment, atomic_recording
from simplecv.run_record import RunStart, write_run_record
from torch import Tensor

from studiorecon.clean_up import clean_pictures
from studiorecon.clip import HALF_PIXEL, NEAR_M
from studiorecon.contract import PRED_ROOT, REFINED_ROOM_LAYER
from studiorecon.generated_room import VIEW_TIMELINE, log_pictures, read_pictures
from studiorecon.view_path import CameraPath

CAMERA: str = f"{PRED_ROOT}/{REFINED_ROOM_LAYER}/camera"
"""The camera of the cleaned views."""


@dataclass(frozen=True, slots=True)
class RefineConfig:
    """StudioRecon's numbers (arXiv 2607.09125), which trains its background for 7,000 steps; ours are the same shares of a training."""

    views: int = 240
    """Cleaned views, all added at once."""
    at: float = 0.5
    """Share of the room's training before they come in: its iteration 3,500 of 7,000."""
    height: float = 0.15
    """How far the camera goes up and down, as a part of the loop's radius."""
    waves: int = 4
    """How often it does so on the way around. The paper does not say."""
    weight: float = 0.7
    """Weight of a cleaned view, the paper's number. Its real pictures weigh 3 to 5 and ours 1 (``room.ViewsConfig``), so the same share
    would be 0.14; 0.7 scored better at three left-out input cameras."""


def refine_path(loop: CameraPath, world_T_cam: Float64[ndarray, "c 4 4"], config: RefineConfig) -> CameraPath:
    """The closed loop in even steps, with a wave of its height. A camera that is higher looks down by as much as it takes to see the
    same point, one radius ahead.

    Args:
        loop: The asked cameras of the generated views, the closing one included.
        world_T_cam: The input cameras: which way is up.
        config: Number of views, and the wave.
    """
    stamps: Float64[ndarray, " k"] = np.arange(len(loop.K), dtype=np.float64)
    share: Float64[ndarray, " n"] = np.arange(config.views) / config.views
    at: Float64[ndarray, " n"] = share * stamps[-1]
    eyes: Float64[ndarray, "n 3"] = interpolate_positions(stamps, loop.world_T_cam[:, :3, 3], at, np.inf)
    turns: Float64[ndarray, "n 3 3"] = slerp(stamps, Rotation.from_matrix(loop.world_T_cam[:, :3, :3]), at)
    up: Float64[ndarray, "3"] = cameras_up(torch.from_numpy(world_T_cam).float()).numpy().astype(np.float64)
    radius: float = float(np.linalg.norm(eyes - eyes.mean(axis=0), axis=1).mean())
    lift: Float64[ndarray, "n 3"] = config.height * radius * np.sin(2.0 * np.pi * config.waves * share)[:, None] * up
    before: Float64[ndarray, "n 3"] = turns[:, :, 2]
    after: Float64[ndarray, "n 3"] = radius * before - lift
    axis: Float64[ndarray, "n 3"] = np.cross(before, after)
    sine: Float64[ndarray, " n"] = np.linalg.norm(axis, axis=1)
    angle: Float64[ndarray, " n"] = np.arctan2(sine, (before * after).sum(axis=1))
    pitch: Float64[ndarray, "n 3 3"] = Rotation.from_rotvec(axis * (angle / np.maximum(sine, 1e-12))[:, None]).as_matrix()
    poses: Float64[ndarray, "n 4 4"] = np.tile(np.eye(4), (config.views, 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = pitch @ turns, eyes + lift
    return CameraPath(poses, interpolate_positions(stamps, loop.K, at, np.inf))


def clean_path(room: TrainedClip, path: CameraPath, references: MultiViewClip, caption: str) -> UInt8[ndarray, "n h w 3"]:
    """The room alone, drawn along a path in the size of the references, and cleaned. Needs the GPU."""
    lenses, poses = torch.from_numpy(path.K).float(), torch.from_numpy(path.world_T_cam).float()
    cameras = camera_config(poses, lenses + torch.from_numpy(HALF_PIXEL).float(), references.sizes[:1] * len(lenses), room.params["means"].device)
    renders: list[tuple[Tensor, Tensor]] = [
        ((rgb * 255.0).round().to(torch.uint8).cpu(), alpha[..., 0].cpu()) for rgb, alpha in (room.render(cameras, view, 0, near_m=NEAR_M) for view in range(len(lenses)))
    ]
    return clean_pictures(torch.stack([rgb for rgb, _ in renders]), torch.stack([alpha for _, alpha in renders]), lenses, poses, references, caption).numpy()


def scale_path(path: CameraPath, source_wh: tuple[int, int], target_wh: tuple[int, int]) -> CameraPath:
    """The same cameras for pictures of another size."""
    return CameraPath(path.world_T_cam, np.stack([scale_intrinsics(k, source_wh, target_wh) for k in path.K]))


def write_refined_room(path: Path, segment: str, rgb: UInt8[ndarray, "n h w 3"], cameras: CameraPath, run: RunStart) -> None:
    """The layer: the cleaned views with their cameras on the timeline ``view``."""
    with atomic_recording(path, application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        log_pictures(recording, CAMERA, rgb, cameras)
        write_run_record(recording, run.finish(REFINED_ROOM_LAYER, segment))


def read_refined_room(local: LocalSegment) -> tuple[UInt8[ndarray, "n h w 3"], CameraPath]:
    """The cleaned views of a served clip's ``refined_room`` layer."""
    view = local.dataset.filter_segments(local.segment).filter_contents(f"{CAMERA}/**")
    return read_pictures(view.reader(index=VIEW_TIMELINE).to_arrow_table(), CAMERA)
