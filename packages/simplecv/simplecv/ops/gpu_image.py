"""GPU image operations on uint8 frame batches."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float32, UInt8


def area_downscale_uint8(frames: UInt8[torch.Tensor, "b 3 h w"], size_hw: tuple[int, int]) -> UInt8[torch.Tensor, "b 3 hh ww"]:
    """Area (box-filter) resize of uint8 frames, as ``interpolate(mode="area")``, rounded back to uint8.

    For an integer factor (3840x2160 -> 1280x720 is exactly 3x) area interpolation is the mean of each
    factor x factor block, i.e. ``avg_pool2d`` with that kernel and stride; torch runs ``mode="area"`` as
    ``adaptive_avg_pool2d``, whose kernel fills a few percent of an RTX 5090 at 4K (1.2 ms for 4 frames).
    Other sizes keep ``interpolate(mode="area")``. (Not cv2's INTER_AREA, which rounds half up on integer
    ratios.)
    """
    h, w = int(frames.shape[2]), int(frames.shape[3])
    factor_h, factor_w = h // size_hw[0], w // size_hw[1]
    if factor_h >= 1 and factor_h == factor_w and h == size_hw[0] * factor_h and w == size_hw[1] * factor_w:
        pooled: torch.Tensor = torch.nn.functional.avg_pool2d(frames.float(), kernel_size=factor_h, stride=factor_h)
    else:
        pooled = torch.nn.functional.interpolate(frames.float(), size=size_hw, mode="area")
    return pooled.round_().clamp_(0, 255).to(torch.uint8)


def pil_resize(images: Float32[torch.Tensor, "b c h w"], size_hw: tuple[int, int], mode: str) -> Float32[torch.Tensor, "b c hh ww"]:
    """Pillow's ``Image.resize`` of 8-bit images (``mode`` ``bilinear`` or ``bicubic``) on float 0-255 values, on their
    device: two separable antialiased passes, width first, each rounded and clipped to 8 bits as Pillow stores them.

    Torch's antialiased kernels are Pillow's (bicubic a = -0.5); one 2D pass instead keeps the overshoot Pillow clips
    between its passes (bicubic up to 17 levels apart). Matches Pillow within one level per pass (float, not Pillow's
    22-bit fixed point; ``posekit.ops.pil_resize`` reproduces that for bilinear RGB).
    """
    wide = F.interpolate(images, size=(images.shape[2], size_hw[1]), mode=mode, antialias=True, align_corners=False).round_().clamp_(0, 255)
    return F.interpolate(wide, size=size_hw, mode=mode, antialias=True, align_corners=False).round_().clamp_(0, 255)


@lru_cache(maxsize=16)
def _area_weights(source: int, target: int, device: torch.device) -> Float32[torch.Tensor, "t s"]:
    """INTER_AREA weights ``[target, source]``: each output pixel averages the span ``[i s, (i + 1) s)`` (``s = source /
    target``), partial pixels by their covered fraction."""
    scale: float = source / target
    weights: np.ndarray = np.zeros((target, source), dtype=np.float64)
    for index in range(target):
        start, stop = index * scale, (index + 1) * scale
        for pixel in range(int(np.floor(start)), min(source, int(np.ceil(stop)))):
            weights[index, pixel] = min(stop, pixel + 1) - max(start, pixel)
    return torch.from_numpy(weights / scale).float().to(device)


def opencv_area_downscale_uint8(
    frames: UInt8[torch.Tensor, "b h w c"], size_hw: tuple[int, int], chunk: int = 16
) -> UInt8[torch.Tensor, "b hh ww c"]:
    """``cv2.resize(INTER_AREA)`` of uint8 ``[b, h, w, c]`` frames, pixel for pixel, on their device (``chunk`` frames at
    a time bound the float scratch). OpenCV's exact 2x path rounds a half up; every other scale weighs partial pixels
    by their coverage and rounds half to even (``saturate_cast``). Unlike :func:`area_downscale_uint8` (torch's area
    mode), the weights are OpenCV's at any scale."""
    height, width = int(frames.shape[1]), int(frames.shape[2])
    if (height, width) == size_hw:
        return frames
    out: torch.Tensor = torch.empty((frames.shape[0], *size_hw, frames.shape[3]), dtype=torch.uint8, device=frames.device)
    if (height, width) == (2 * size_hw[0], 2 * size_hw[1]):
        for start in range(0, frames.shape[0], chunk):
            block = frames[start : start + chunk].to(torch.int32)
            total = block.view(block.shape[0], size_hw[0], 2, size_hw[1], 2, block.shape[3]).sum(dim=(2, 4))
            out[start : start + chunk] = ((total + 2) // 4).to(torch.uint8)
        return out
    rows = _area_weights(height, size_hw[0], frames.device)
    columns = _area_weights(width, size_hw[1], frames.device)
    for start in range(0, frames.shape[0], chunk):
        resized = torch.einsum("oh,fhwc,pw->fopc", rows, frames[start : start + chunk].float(), columns)
        out[start : start + chunk] = resized.round_().clamp_(0, 255).to(torch.uint8)
    return out


__all__ = ("area_downscale_uint8", "opencv_area_downscale_uint8", "pil_resize")
