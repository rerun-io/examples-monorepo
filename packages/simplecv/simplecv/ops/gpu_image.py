"""GPU image operations on uint8 frame batches."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float32, UInt8


def area_downscale_uint8(frames: UInt8[torch.Tensor, "b c h w"], size_hw: tuple[int, int]) -> UInt8[torch.Tensor, "b c hh ww"]:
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


BT709: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)
"""Luma weights of R, G, B (BT.709)."""
GREY_CHUNK: int = 4
"""Frames converted at once by :func:`grey_from_rgb`. A whole 64-frame 1080p decode slice in float took 3.5 GiB per producer
thread, and six camera threads filled a 32 GB card. Per-pixel results do not depend on it."""


@lru_cache(maxsize=16)
def _bt709(device: torch.device) -> tuple[Float32[torch.Tensor, ""], Float32[torch.Tensor, ""], Float32[torch.Tensor, ""]]:
    """The BT.709 weights on ``device`` as three scalars, uploaded once per device instead of once per call."""
    weights: Float32[torch.Tensor, "3"] = torch.tensor(BT709, device=device)
    return weights[0], weights[1], weights[2]


def grey_from_rgb(rgb: UInt8[torch.Tensor, "n 3 h w"]) -> UInt8[torch.Tensor, "n h w"]:
    """BT.709 luma of RGB frames on their device, rounded; a grey camera's frames (R = G = B) pass through unchanged.

    Two fused multiply-adds on the uint8 channels (``R wr``, ``+ G wg``, ``+ B wb``; the conversion to float happens inside each
    kernel). Within one level of the exact ``einsum("nchw,c->nhw", rgb.float(), weights)``, which sums in another order: 391 of 133 M
    random 1080p pixels and 16 of 373 M pixels of a six-camera RoboCap episode round one level apart. 0.25 ms per six 1080p frames
    on an RTX 5090, where the einsum (a float copy and a cuBLAS gemv) takes 0.71 ms.
    """
    red, green, blue = _bt709(rgb.device)
    grey: UInt8[torch.Tensor, "n h w"] = torch.empty((rgb.shape[0], *rgb.shape[2:]), dtype=torch.uint8, device=rgb.device)
    for start in range(0, rgb.shape[0], GREY_CHUNK):
        part: UInt8[torch.Tensor, "m 3 h w"] = rgb[start : start + GREY_CHUNK]
        luma: Float32[torch.Tensor, "m h w"] = torch.addcmul(torch.addcmul(part[:, 0] * red, part[:, 1], green), part[:, 2], blue)
        grey[start : start + GREY_CHUNK] = luma.round_().clamp_(0.0, 255.0).to(torch.uint8)
    return grey


def letterbox_pool_uint8(
    images: UInt8[torch.Tensor, "n h w"], scale: float, pad_xy: tuple[int, int], size_hw: tuple[int, int], pool: int
) -> UInt8[torch.Tensor, "n hh ww"]:
    """A letterbox (scale by ``scale``, place at ``pad_xy`` on a zero ``size_hw`` canvas) followed by a rounded ``pool`` x ``pool``
    mean, on the images' device.

    When the source block of one output pixel is a whole number of source pixels (``pool / scale`` an integer that divides the
    image, both pads multiples of ``pool``) the two steps are one area mean of that block (:func:`area_downscale_uint8`), written into
    the canvas: 1920 x 1080 with scale 1/3 into 480 x 640, pooled 4, is one 12 x 12 mean. That path rounds once where the two-step one
    rounds twice: on real 1080p camera frames it is within 7 levels of it (99th percentile 2, mean 0.18). Other geometries take the
    two steps: antialiased bilinear resize, rounded to uint8, zero padding, then the rounded mean.
    """
    height, width = int(images.shape[-2]), int(images.shape[-1])
    pad_x, pad_y = pad_xy
    factor: float = pool / scale
    block: int = round(factor)
    if abs(factor - block) < 1e-9 and height % block == 0 and width % block == 0 and pad_x % pool == 0 and pad_y % pool == 0:
        out: UInt8[torch.Tensor, "n hh ww"] = torch.zeros((images.shape[0], size_hw[0] // pool, size_hw[1] // pool), dtype=torch.uint8, device=images.device)
        top, left = pad_y // pool, pad_x // pool
        out[:, top : top + height // block, left : left + width // block] = area_downscale_uint8(images[:, None], (height // block, width // block))[:, 0]
        return out
    resized: torch.Tensor = images[:, None].float()
    if scale != 1.0:
        resized = F.interpolate(resized, size=(round(height * scale), round(width * scale)), mode="bilinear", antialias=True, align_corners=False).round()
    canvas: torch.Tensor = F.pad(resized, (pad_x, size_hw[1] - resized.shape[-1] - pad_x, pad_y, size_hw[0] - resized.shape[-2] - pad_y))
    return F.avg_pool2d(canvas, pool)[:, 0].round().to(torch.uint8)


__all__ = ("BT709", "area_downscale_uint8", "grey_from_rgb", "letterbox_pool_uint8", "opencv_area_downscale_uint8", "pil_resize")
