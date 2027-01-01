"""The path of the generated views: one closed loop of cameras through the input cameras, for ViewNeXt's 16:9 picture."""

from dataclasses import dataclass

import numpy as np
import torch
from dataforge.interpolation import interpolate_positions, slerp
from jaxtyping import Float64, Int64
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip, scale_intrinsics
from open4dgs.evaluate import cameras_up, look_at
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation

from studiorecon.clip import rig_focus

CANVAS_WH: tuple[int, int] = (1376, 768)
"""ViewNeXt's 16:9 picture. Photos and cameras are scaled to it before they are sent, so it neither crops nor scales."""
VIEWS: int = 145
"""Views on the loop, the closing one included: the longest video of ViewNeXt."""
CLEARANCE_M: float = 1.0
"""How far inside the camera stands the loop runs: a tripod close to a view hides the room, and its shape gets into the room."""
SMOOTH_DEG: float = 12.0
"""The stands are uneven: the loop takes the least radius within this angle and blurs it with this standard deviation."""
OUT_DEG: float = 9.0
"""The loop leaves for an input camera this angle before it and is back this angle after it."""
SAMPLES: int = 20001
"""Points of the curve on which the views are placed."""


@dataclass(frozen=True, slots=True)
class CameraPath:
    """Cameras along a path."""

    world_T_cam: Float64[ndarray, "n 4 4"]
    """OpenCV axes, metres."""
    K: Float64[ndarray, "n 3 3"]
    """For pictures of ``CANVAS_WH``, pixel centres at integers."""


def camera_loop(clip: MultiViewClip, stands: Float64[ndarray, "m 3"]) -> CameraPath:
    """Once around the middle of the camera stands, inside them, and out to every input camera on the way.

    The views look at that middle at the height where the input cameras look, and at an input camera they look as it does.
    The loop starts before the widest gap between the inputs, while the generator still holds its first photo.

    Args:
        clip: The input cameras, of one image size.
        stands: Positions of all cameras that stand in the room, inputs included; the inputs alone will do.

    Raises:
        ValueError: If the loop cannot go through every input camera inside the stands.
    """
    poses: Float64[ndarray, "c 4 4"] = clip.world_T_cam.numpy().astype(np.float64)
    eyes: Float64[ndarray, "c 3"] = poses[:, :3, 3]
    up: Float64[ndarray, "3"] = cameras_up(clip.world_T_cam).numpy().astype(np.float64)
    middle: Float64[ndarray, "3"] = (stands.max(axis=0) + stands.min(axis=0)) / 2.0
    focus: Float64[ndarray, "3"] = rig_focus(poses)
    centre: Float64[ndarray, "3"] = middle + (focus - middle) @ up * up
    across: Float64[ndarray, "3"] = eyes[0] - focus
    across -= across @ up * up
    across /= np.linalg.norm(across)
    ahead: Float64[ndarray, "3"] = np.cross(up, across)

    def cylinder(points: Float64[ndarray, "n 3"]) -> tuple[Float64[ndarray, " n"], Float64[ndarray, " n"], Float64[ndarray, " n"]]:
        """Angle, radius and height around the centre."""
        x, y, z = ((points - centre) @ np.stack([across, ahead, up], axis=1)).T
        return np.arctan2(y, x) % (2.0 * np.pi), np.hypot(x, y), z

    angle, radius, height = cylinder(eyes)
    order: Int64[ndarray, " c"] = np.argsort(angle)
    gaps: Float64[ndarray, " c"] = np.diff(angle[order], append=angle[order[0]] + 2.0 * np.pi)
    widest: int = int(np.argmax(gaps))
    ring: Int64[ndarray, " k"] = np.roll(order, -widest)[[*range(len(eyes)), 0]]
    stops: Float64[ndarray, " k"] = angle[ring[0]] + np.append(0.0, np.cumsum(np.roll(gaps, -widest)))

    # The curve: its radius from the stands, then out to the inputs.
    stand_angle, stand_radius, _ = cylinder(stands)
    even: Float64[ndarray, " s"] = np.linspace(stops[0], stops[0] + 2.0 * np.pi, SAMPLES)
    inside: Float64[ndarray, " s"] = np.interp(even, stand_angle, stand_radius, period=2.0 * np.pi) - CLEARANCE_M
    width: int = int(SAMPLES * SMOOTH_DEG / 360.0)
    inside = gaussian_filter1d(minimum_filter1d(inside, 2 * width, mode="wrap"), width, mode="wrap")
    turned: Float64[ndarray, " t"] = np.unique(np.append(even, stops))
    base: Float64[ndarray, " t"] = np.interp(turned, even, inside)
    near: Float64[ndarray, "k t"] = np.cos(np.pi / 2.0 * np.minimum(np.abs(turned - stops[:, None]) / np.radians(OUT_DEG), 1.0)) ** 2
    reach: Float64[ndarray, "k t"] = near * (radius[ring][:, None] - base)
    reached: Float64[ndarray, " t"] = base + reach.max(axis=0).clip(min=0.0) + reach.min(axis=0).clip(max=0.0)
    flat: Float64[ndarray, "t 3"] = np.cos(turned)[:, None] * across + np.sin(turned)[:, None] * ahead
    curve: Float64[ndarray, "t 3"] = centre + reached[:, None] * flat + np.interp(turned, stops, height[ring])[:, None] * up

    # The views: at the inputs, and in even steps between two of them.
    way: Float64[ndarray, " t"] = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
    way_to_stop: Float64[ndarray, " k"] = way[np.searchsorted(turned, stops - 1e-12)]
    stamps: Float64[ndarray, " k"] = np.round(way_to_stop / way[-1] * (VIEWS - 1))
    at: list[int] = stamps.astype(int).tolist()
    times: Float64[ndarray, " n"] = np.arange(VIEWS, dtype=np.float64)
    positions: Float64[ndarray, "n 3"] = interpolate_positions(way, curve, np.interp(times, stamps, way_to_stop), np.inf)
    if inside.min() <= 0.0 or np.diff(stamps).min() < 1.0 or not np.allclose(positions[at], eyes[ring], atol=1e-3):
        raise ValueError(
            f"no loop of {VIEWS} views goes through {clip.camera_names} and {CLEARANCE_M} m inside the {len(stands)} camera stands: "
            "two inputs stand too close together, or the stands are too close to their middle"
        )
    world_T_cam: Float64[ndarray, "n 4 4"] = np.stack([look_at(*torch.from_numpy(np.stack([eye, centre, up]))).numpy() for eye in positions])
    # How far each input camera looks past the middle, spread over the views between them.
    own: Float64[ndarray, "k 3 3"] = np.swapaxes(world_T_cam[at, :3, :3], 1, 2) @ poses[ring, :3, :3]
    world_T_cam[:, :3, :3] = world_T_cam[:, :3, :3] @ slerp(stamps, Rotation.from_matrix(own), times)
    K: Float64[ndarray, "n 3 3"] = interpolate_positions(stamps, clip.K.numpy()[ring], times, np.inf)
    return CameraPath(world_T_cam, np.stack([scale_intrinsics(k, clip.sizes[0], CANVAS_WH) for k in K]))
