"""LoopMap's depth-edge rule in PyTorch, for depth that is already on the GPU.

The rule is that of ``loopmap.utils.edges.non_edge_masks``: a pixel is an edge where the depth jumps and the surface
bends. LoopMap reads world points in NumPy, one camera after the other; a rigid motion changes neither angles nor depth
ranges, so camera points give the same mask and no point has to leave the device.
"""

import math

import torch
from jaxtyping import Bool, Float32
from torch import Tensor
from torch.nn.functional import max_pool2d, normalize, pad

MAX_BEND_DEG: float = 5.0
"""Largest angle between the normals of a smooth 3x3 window."""
MAX_DEPTH_STEP: float = 0.03
"""Largest depth range of a smooth 3x3 window, relative to the depth of its centre."""
CAMERAS_PER_BATCH: int = 8
"""Bounds the temporary memory; more cameras take several batches."""


def edge_free_mask(depth: Float32[Tensor, "num_cams h w"], intrinsics: Float32[Tensor, "num_cams 3 3"]) -> Bool[Tensor, "num_cams h w"]:
    """Mark the pixels that lie on no depth edge, on the device of ``depth``.

    Args:
        depth: Z-depth; pixels that are not finite or not positive are left out of every window, and kept in the mask.
        intrinsics: Pinhole intrinsics without skew in pixels of ``depth``; the first pixel's centre is (0.5, 0.5).

    Returns:
        False on the edges, True elsewhere.
    """
    batches = zip(depth.split(CAMERAS_PER_BATCH), intrinsics.split(CAMERAS_PER_BATCH), strict=True)
    return torch.cat([_edge_free(batch_depth, batch_intrinsics) for batch_depth, batch_intrinsics in batches])


def _edge_free(depth: Float32[Tensor, "n h w"], intrinsics: Float32[Tensor, "n 3 3"]) -> Bool[Tensor, "n h w"]:
    height, width = depth.shape[1:]
    valid: Bool[Tensor, "n h w"] = torch.isfinite(depth) & (depth > 0.0)
    z: Float32[Tensor, "n h w"] = torch.where(valid, depth, 0.0)
    columns: Float32[Tensor, "1 1 w"] = torch.arange(width, device=depth.device, dtype=torch.float32)[None, None, :] + 0.5
    rows: Float32[Tensor, "1 h 1"] = torch.arange(height, device=depth.device, dtype=torch.float32)[None, :, None] + 0.5
    K: Float32[Tensor, "3 3 n 1 1"] = intrinsics.permute(1, 2, 0)[..., None, None]
    points: Float32[Tensor, "n 3 h w"] = torch.stack([(columns - K[0, 2]) / K[0, 0] * z, (rows - K[1, 2]) / K[1, 1] * z, z], dim=1)

    # The normal is the mean over the four pairs of neighbours that follow each other around the pixel.
    around = ((slice(None, -2), slice(1, -1)), (slice(1, -1), slice(None, -2)), (slice(2, None), slice(1, -1)), (slice(1, -1), slice(2, None)))
    padded_points: Float32[Tensor, "n 3 h2 w2"] = pad(points, (1, 1, 1, 1))
    padded_valid: Bool[Tensor, "n h2 w2"] = pad(valid, (1, 1, 1, 1))
    offsets: list[Float32[Tensor, "n 3 h w"]] = [padded_points[:, :, dy, dx] - points for dy, dx in around]
    usable: list[Bool[Tensor, "n h w"]] = [padded_valid[:, dy, dx] & valid for dy, dx in around]
    normal: Float32[Tensor, "n 3 h w"] = torch.zeros_like(points)
    has_normal: Bool[Tensor, "n h w"] = torch.zeros_like(valid)
    for index in range(4):
        following: int = (index + 1) % 4
        both: Bool[Tensor, "n h w"] = usable[index] & usable[following]
        normal += normalize(torch.linalg.cross(offsets[index], offsets[following], dim=1), dim=1) * both[:, None]
        has_normal |= both
    normal = normalize(normal, dim=1)

    smallest_cosine: Float32[Tensor, "n h w"] = torch.ones_like(z)
    padded_normal: Float32[Tensor, "n 3 h2 w2"] = pad(normal, (1, 1, 1, 1), mode="replicate")
    padded_has_normal: Bool[Tensor, "n 1 h2 w2"] = pad(has_normal[:, None].float(), (1, 1, 1, 1), mode="replicate") > 0.0
    for dy in range(3):
        for dx in range(3):
            window = (..., slice(dy, dy + height), slice(dx, dx + width))
            cosine: Float32[Tensor, "n h w"] = (normal * padded_normal[window]).sum(dim=1)
            smallest_cosine = torch.minimum(smallest_cosine, torch.where(padded_has_normal[window][:, 0], cosine, 1.0))
    bends: Bool[Tensor, "n h w"] = smallest_cosine < math.cos(math.radians(MAX_BEND_DEG))
    near_bend: Bool[Tensor, "n h w"] = max_pool2d(bends.float(), kernel_size=3, stride=1, padding=1) > 0.0

    farthest: Float32[Tensor, "n h w"] = max_pool2d(torch.where(valid, z, -torch.inf), kernel_size=3, stride=1, padding=1)
    nearest: Float32[Tensor, "n h w"] = -max_pool2d(torch.where(valid, -z, -torch.inf), kernel_size=3, stride=1, padding=1)
    jumps: Bool[Tensor, "n h w"] = valid & (farthest - nearest > MAX_DEPTH_STEP * z)
    return ~(near_bend & jumps)
