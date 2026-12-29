"""3D from the turntable video: cameras, depth and points, from monoprior's multi-view model on the masked frames.

The camera of the video stands still and the person turns. Without the background that is the same as a person who stands
still and a camera that circles them.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from jaxtyping import Float32, Float64, UInt8
from monopriors.models.multiview.multiview_model import MultiviewPred
from monopriors.models.multiview.multiview_pointcloud import mv_pred_to_filtered_pointcloud
from monopriors.models.multiview.multiview_predictor import DMapConfig, MultiviewPredictor, MultiviewPredictorConfig, refinement_note
from numpy import ndarray

from photo_spin.matte import GREY, CutOut, composite

STEP: int = 2
"""Every second frame: 5.8 degrees apart, and half the work."""
SHRINK: int = 4
"""The pictures and depth maps of the result are this much smaller than the video."""


@dataclass(frozen=True, slots=True)
class Scene:
    """World: the first camera's axes (x right, y down, z forward), the origin at the person, the cameras at a mean distance of 1."""

    frames: list[int]
    """Index in the video of each camera's frame."""
    world_T_cam: Float64[ndarray, "n 4 4"]
    """Camera poses."""
    k_matrices: Float64[ndarray, "n 3 3"]
    """Pinholes, in pixels of ``pictures``."""
    pictures: UInt8[ndarray, "n h w 3"]
    """The person on grey, small."""
    depth: Float32[ndarray, "n h w"]
    """Depth along the camera axis, in the units of the world; 0 outside the person."""
    points: Float64[ndarray, "p 3"]
    """Points on the person."""
    colours: UInt8[ndarray, "p 3"]
    """RGB of the points."""
    note: str
    """Which cameras DMap could not refine, and why; empty when it refined all."""


def person_frame(
    world_T_cam: Float64[ndarray, "n 4 4"], points: Float64[ndarray, "p 3"]
) -> tuple[float, Float64[ndarray, "n 4 4"], Float64[ndarray, "p 3"]]:
    """Move a free coordinate system to the one of :class:`Scene`; the first value is the scale that this took."""
    person: Float64[ndarray, "3"] = np.median(points, axis=0)
    scale: float = 1.0 / float(np.linalg.norm(world_T_cam[:, :3, 3] - person, axis=1).mean())
    first_R_world: Float64[ndarray, "3 3"] = world_T_cam[0, :3, :3].T
    moved: Float64[ndarray, "n 4 4"] = world_T_cam.copy()
    moved[:, :3, :3] = first_R_world @ world_T_cam[:, :3, :3]
    moved[:, :3, 3] = scale * (world_T_cam[:, :3, 3] - person) @ first_R_world.T
    return scale, moved, scale * (points - person) @ first_R_world.T


def solve_scene(cut: CutOut) -> Scene:
    """Run the multi-view model on the GPU. It is loaded for this call only: that is short, and the video model needs the space."""
    kept: CutOut = CutOut(cut.rgb[::STEP], cut.alpha[::STEP])
    photos: UInt8[ndarray, "n h w 3"] = composite(kept, GREY).permute(0, 2, 3, 1).contiguous().numpy()
    # one camera with a fixed zoom
    predictor: MultiviewPredictor = MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", dmap=DMapConfig(focal="shared")))
    try:
        views: list[MultiviewPred] = predictor(list(photos))
    finally:
        predictor.close()
    solid: list[UInt8[ndarray, "h w"]] = []
    for alpha, view in zip(kept.alpha.numpy(), views, strict=True):
        inside: UInt8[ndarray, "h w"] = cv2.erode((alpha > 200).astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
        solid.append(inside if view.valid_mask is None else np.where(view.valid_mask, inside, np.uint8(0)))
    cloud, colours = mv_pred_to_filtered_pointcloud(views, solid)
    if len(cloud) == 0:
        raise ValueError("No 3D points on the person: the masks of the video are empty or too thin. Look at the masks, or try another seed.")
    poses: Float64[ndarray, "n 4 4"] = np.stack([np.asarray(view.pinhole_param.extrinsics.world_T_cam, dtype=np.float64) for view in views])
    scale, poses, points = person_frame(poses, cloud.astype(np.float64))
    k_matrices: Float64[ndarray, "n 3 3"] = np.stack([np.asarray(view.pinhole_param.intrinsics.k_matrix, dtype=np.float64) for view in views])
    small: tuple[int, int] = (photos.shape[2] // SHRINK, photos.shape[1] // SHRINK)
    return Scene(
        frames=list(range(0, len(cut.rgb), STEP)),
        world_T_cam=poses,
        k_matrices=np.diag([1 / SHRINK, 1 / SHRINK, 1.0]) @ k_matrices,
        pictures=np.stack([cv2.resize(photo, small, interpolation=cv2.INTER_AREA) for photo in photos]),
        depth=np.stack(
            [
                cv2.resize(view.depth_map * (alpha > 128), small, interpolation=cv2.INTER_NEAREST).astype(np.float32) * np.float32(scale)
                for view, alpha in zip(views, kept.alpha.numpy(), strict=True)
            ]
        ),
        points=points,
        colours=colours,
        note=refinement_note(views),
    )
