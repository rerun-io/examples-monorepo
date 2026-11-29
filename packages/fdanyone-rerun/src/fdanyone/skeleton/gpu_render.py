"""The Goliath40 skeleton videos drawn on the GPU, straight into the model's input.

The primitives come from the reference renderer (``renderer.goliath40_primitives``: sizes, colours, draw order); one
Triton program per frame tile walks them in draw order with a z-buffer, the coverage test exact in integer arithmetic,
then OpenCV's INTER_AREA downscale (``simplecv.ops.gpu_image.opencv_area_downscale_uint8``) gives the output size. No canvas, no
encode/decode round trip: the frames stay on the GPU for the pose encoder, the published MP4 (NVENC) and the viewer.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from simplecv.ops.gpu_image import opencv_area_downscale_uint8
from torch import Tensor

from fdanyone.skeleton.renderer import PRIMITIVE_FIELDS, render_size

TILE: int = 32
"""Pixels per side of a program's tile."""


@triton.jit
def _raster_kernel(
    primitives,  # float32 [frames, count, PRIMITIVE_FIELDS]
    counts,  # int32 [frames]
    out,  # uint8 [frames, height, width, 3]
    count_stride,
    height,
    width,
    tiles_x,
    TILE: tl.constexpr,
):
    frame = tl.program_id(0)
    tile = tl.program_id(1)
    ty = tile // tiles_x
    tx = tile % tiles_x
    ys = ty * TILE + tl.arange(0, TILE)[:, None]
    xs = tx * TILE + tl.arange(0, TILE)[None, :]
    best = tl.full((TILE, TILE), float("inf"), tl.float32)
    color = tl.zeros((TILE, TILE), tl.int32)
    base = primitives + frame * count_stride * 10
    for index in range(0, tl.load(counts + frame)):
        row = base + index * 10
        x1 = tl.load(row + 0).to(tl.int64)
        y1 = tl.load(row + 1).to(tl.int64)
        x2 = tl.load(row + 2).to(tl.int64)
        y2 = tl.load(row + 3).to(tl.int64)
        d1 = tl.load(row + 4)
        d2 = tl.load(row + 5)
        radius = tl.load(row + 6)
        rgb = (tl.load(row + 7).to(tl.int32) << 16) | (tl.load(row + 8).to(tl.int32) << 8) | tl.load(row + 9).to(tl.int32)
        reach = tl.ceil(radius).to(tl.int64) + 1
        # Skip a primitive whose box misses the tile (most of them).
        if (tl.maximum(x1, x2) + reach >= tx * TILE) & (tl.minimum(x1, x2) - reach < tx * TILE + TILE) & (
            tl.maximum(y1, y2) + reach >= ty * TILE
        ) & (tl.minimum(y1, y2) - reach < ty * TILE + TILE):
            dx = x2 - x1
            dy = y2 - y1
            length_sq = dx * dx + dy * dy
            vx = xs.to(tl.int64) - x1
            vy = ys.to(tl.int64) - y1
            along = vx * dx + vy * dy  # the projection, times length_sq
            ex = vx - dx
            ey = vy - dy
            # Squared distance to the segment, times 4 * length_sq (integers, so the radius test is exact):
            # before the start |v|^2, past the end |v - d|^2, between them |v|^2 - along^2 / length_sq.
            inner = (vx * vx + vy * vy) * length_sq - along * along
            dist4 = tl.where(along <= 0, 4 * (vx * vx + vy * vy) * length_sq, tl.where(along >= length_sq, 4 * (ex * ex + ey * ey) * length_sq, 4 * inner))
            radius4 = (4.0 * radius * radius).to(tl.int64)  # radius is a whole or half pixel: 4 r^2 is an integer
            limit = radius4 * tl.maximum(length_sq, 1)
            dist4 = tl.where(length_sq == 0, 4 * (vx * vx + vy * vy), dist4)
            t = tl.where(length_sq == 0, 0.0, tl.minimum(tl.maximum(along.to(tl.float32) / tl.maximum(length_sq, 1).to(tl.float32), 0.0), 1.0))
            depth = d1 + t * (d2 - d1)
            hit = (dist4 <= limit) & (depth > 0) & (depth <= best)
            best = tl.where(hit, depth, best)
            color = tl.where(hit, rgb, color)
    inside = (ys < height) & (xs < width)
    pixel = out + ((frame * height + ys) * width + xs) * 3
    tl.store(pixel + 0, ((color >> 16) & 255).to(tl.uint8), mask=inside)
    tl.store(pixel + 1, ((color >> 8) & 255).to(tl.uint8), mask=inside)
    tl.store(pixel + 2, (color & 255).to(tl.uint8), mask=inside)


def rasterize(primitives: list[np.ndarray], height: int, width: int, device: torch.device) -> Tensor:
    """Each frame's primitives (``goliath40_primitives``) rasterized: RGB uint8 ``[frames, height, width, 3]`` on
    ``device``. Only the primitive table (kilobytes) is uploaded."""

    count = max(1, max(len(frame) for frame in primitives))
    table = np.zeros((len(primitives), count, PRIMITIVE_FIELDS), dtype=np.float32)
    for index, frame in enumerate(primitives):
        table[index, : len(frame)] = frame
    counts = torch.tensor([len(frame) for frame in primitives], dtype=torch.int32, device=device)
    out = torch.empty((len(primitives), height, width, 3), dtype=torch.uint8, device=device)
    tiles_x, tiles_y = triton.cdiv(width, TILE), triton.cdiv(height, TILE)
    _raster_kernel[(len(primitives), tiles_x * tiles_y)](torch.from_numpy(table).to(device), counts, out, count, height, width, tiles_x, TILE=TILE)
    return out


BT601_RGB_TO_YCBCR: tuple[tuple[float, float, float], ...] = ((0.299, 0.587, 0.114), (-0.168736, -0.331264, 0.5), (0.5, -0.418688, -0.081312))
"""BT.601 (swscale's default for untagged RGB, which upstream's PyAV/x264 skeleton videos used), full-range coefficients."""


def chroma_420(frames: Tensor) -> Tensor:
    """The 4:2:0 chroma loss of upstream's skeleton videos (rgb24 -> yuv420p -> rgb24 through swscale before x264),
    applied to uint8 RGB ``[frames, h, w, 3]`` on the GPU: BT.601 limited-range 8-bit YCbCr (luma 16-235, chroma
    16-240), chroma averaged over 2x2 blocks and replicated back (swscale's defaults), to RGB, rounded. Within 1.7
    levels of swscale's trip on skeleton pixels (lossless: 8.0). The pose encoder was trained on such codec-compressed
    skeletons; lossless drawings move the generated views away from the reference."""

    matrix = torch.tensor(BT601_RGB_TO_YCBCR, device=frames.device)
    out = torch.empty_like(frames)
    for start in range(0, frames.shape[0], 16):  # bounds the float scratch
        ycc = torch.einsum("fhwc,kc->fkhw", frames[start : start + 16].float() / 255.0, matrix)
        luma = (16.0 + 219.0 * ycc[:, :1]).round_()
        chroma = F.avg_pool2d(128.0 + 224.0 * ycc[:, 1:], 2, ceil_mode=True).round_()
        chroma = chroma.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)[:, :, : luma.shape[2], : luma.shape[3]]
        y = (luma - 16.0) / 219.0
        cb, cr = (chroma[:, 0:1] - 128.0) / 224.0, (chroma[:, 1:2] - 128.0) / 224.0
        rgb = torch.cat([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], dim=1)
        out[start : start + 16] = (rgb * 255.0).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    return out


def render_skeleton_video(primitives: list[np.ndarray], output_height: int, output_width: int, device: torch.device) -> Tensor:
    """One view's skeleton frames, RGB uint8 ``[frames, output_height, output_width, 3]`` on ``device``: drawn on the
    reference canvas, then area-downscaled to the output size, as the reference renderer does."""

    render_height, render_width = render_size(output_height, output_width)
    return opencv_area_downscale_uint8(rasterize(primitives, render_height, render_width, device), (output_height, output_width))
