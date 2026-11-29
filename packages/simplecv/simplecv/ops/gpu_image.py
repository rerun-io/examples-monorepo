"""GPU image operations on uint8 frame batches."""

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


__all__ = ("area_downscale_uint8", "pil_resize")
