"""The 3D body of the person on the canvas, with SAM 3D Body, and whether it fits the photo well enough to follow it."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from simplecv.data.skeleton.mhr70 import MHR70_NAMES

BODY_REPO: str = "facebook/sam-3d-body-dinov3"
"""Gated: a user must request access. posekit downloads it into the Hugging Face cache on first use (2.8 GB)."""
MIN_BODY_INSIDE: float = 0.85
"""Smallest part of the body's outline that must lie on the person. On 21 public photos good fits had 0.92 or more, a bad one 0.83."""
MIN_JOINTS_INSIDE: float = 0.90
"""Smallest part of the joints that must lie on the person. On the same photos good fits had 1.0, close portraits up to 0.86."""
NEAR_PX: int = 12
"""A joint this near to the person still counts as on it."""
CHECKED_JOINTS: tuple[int, ...] = tuple(
    MHR70_NAMES.index(name)
    for name in ("nose", *(f"{side}_{part}" for side in ("left", "right") for part in ("ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")))
)


@dataclass(frozen=True, slots=True)
class Body:
    """One person in the camera of the canvas: x right, y down, z forward, in metres, the principal point in the middle."""

    vertices: Float32[ndarray, "v 3"]
    faces: Int64[ndarray, "f 3"]
    joints: Float32[ndarray, "70 3"]
    """MHR-70 (``simplecv.data.skeleton.mhr70``)."""
    joints_xy: Float32[ndarray, "70 2"]
    """The same in pixels of the canvas."""
    focal_px: float


class BodyModel:
    """SAM 3D Body; it waits in RAM and visits the GPU for each call."""

    def __init__(self) -> None:
        from posekit.models.sam3d_body import Sam3dBodyConfig

        self.predictor: Any = Sam3dBodyConfig(hf_repo_id=BODY_REPO).setup()
        self.predictor.estimator.model.cpu()

    def __call__(self, picture: UInt8[ndarray, "h w 3"], mask: Bool[ndarray, "h w"]) -> Body:
        """Fit the one person of ``mask``."""
        from posekit.predictions import BoxDetections

        ys, xs = np.nonzero(mask)
        box: Float32[ndarray, "1 4"] = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float32)
        found: Any = BoxDetections(
            xyxy=torch.from_numpy(box).cuda(),
            scores=torch.ones(1, device="cuda"),
            frame_indices=torch.zeros(1, dtype=torch.int64, device="cuda"),
            masks=torch.from_numpy(mask.copy())[None].cuda(),
        )
        model: torch.nn.Module = self.predictor.estimator.model
        try:
            model.cuda()
            person: Any = self.predictor(torch.from_numpy(picture.copy())[None].cuda(), found)
        finally:
            model.cpu()
            torch.cuda.empty_cache()
        return Body(
            vertices=person.vertices[0].cpu().numpy(),
            faces=person.faces.cpu().numpy(),
            joints=person.keypoints.xyz_camera[0].cpu().numpy(),
            joints_xy=person.keypoints.xy[0].cpu().numpy(),
            focal_px=float(person.focal_length[0]),
        )


def fit_problem(outline: Bool[ndarray, "h w"], joints_xy: Float32[ndarray, "70 2"], mask: Bool[ndarray, "h w"]) -> str:
    """Why the body does not fit the person, or an empty string. The model always returns a body, so this must be asked.

    What lies below the person's lowest pixel does not count: a photo can end at the knees, a body never does.

    Args:
        outline: Where the body covers the canvas.
        joints_xy: The body's joints on the canvas.
        mask: Where the person is.
    """
    lowest: int = int(np.nonzero(mask.any(axis=1))[0].max())
    above: Bool[ndarray, "r w"] = outline[: lowest + 1]
    body_inside: float = float((above & mask[: lowest + 1]).sum() / max(1, above.sum()))
    near: Bool[ndarray, "h w"] = cv2.dilate(mask.astype(np.uint8), np.ones((2 * NEAR_PX + 1, 2 * NEAR_PX + 1), dtype=np.uint8)) > 0
    points: Float32[ndarray, "j 2"] = joints_xy[list(CHECKED_JOINTS)]
    points = points[points[:, 1] <= lowest]
    limit: Float64[ndarray, "2"] = np.array([mask.shape[1] - 1, mask.shape[0] - 1], dtype=np.float64)
    pixels: Int64[ndarray, "k 2"] = points.clip(0, limit).astype(np.int64)
    joints_inside: float = float(near[pixels[:, 1], pixels[:, 0]].mean()) if len(pixels) else 0.0
    if body_inside >= MIN_BODY_INSIDE and joints_inside >= MIN_JOINTS_INSIDE:
        return ""
    return f"the 3D body does not fit the photo ({body_inside:.0%} of the body and {joints_inside:.0%} of the joints lie on the person)"
