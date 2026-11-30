"""NVDEC decoding through the shared SimpleCV reader, with grayscale batches for Rust."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float32, UInt8
from numpy import ndarray
from simplecv.stage_times import StageTimes
from simplecv.video_io import TorchCodecVideoReader
from torch import Tensor

from slam_rs.catalog_feed import ColorCopy, color_copy_size

DECODE_BATCH_PIXELS: int = 32 * 1920 * 1920
"""Pixels per NVDEC batch: 32 frames of a 1920 px lens (the float RGB of one batch is 12 bytes per pixel)."""


def decode_batch_frames(resize_hw: tuple[int, int]) -> int:
    """Frames per NVDEC batch: 32 up to 1920 x 1920, fewer for larger frames (8 at 3840 x 3840, where 32 frames of float
    RGB alone are 5.7 GB and a 12 GB card runs out), at least one."""
    return max(1, min(32, DECODE_BATCH_PIXELS // (resize_hw[0] * resize_hw[1])))


def decode_gray_cuda(
    payload: bytes, resize_hw: tuple[int, int], downscale: int = 1, color_downscale: int | None = None,
    timings: StageTimes | None = None,
) -> Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]:
    """Decode sequential batches, resize and convert RGB to gray on CUDA, then copy the small images to Rust's CPU input.

    Uses RGB luminance weights after NVDEC color conversion, so rounding and
    clipped chroma can differ from PyAV's direct YUV-to-gray path.
    The native dimensions after integer downscaling must match calibration;
    resizing must not make an incompatible source look valid. With ``color_downscale`` each gray frame comes with an RGB
    copy area-resampled to :func:`~slam_rs.catalog_feed.color_copy_size` on the GPU, the CPU decoder's size and filter,
    copied to the host when called; otherwise the pair's second item is None.
    """
    reader: TorchCodecVideoReader = TorchCodecVideoReader(payload, device="cuda", seek_mode="exact", resize_hw=resize_hw)
    try:
        source_resize_hw: tuple[int, int] = (max(1, reader.source_height // downscale), max(1, reader.source_width // downscale))
        if source_resize_hw != resize_hw:
            raise ValueError(f"video resolution after downscale {downscale} is {source_resize_hw}, calibration says {resize_hw}")
        weights: Float32[Tensor, "1 3 1 1"] = rearrange(torch.tensor([0.299, 0.587, 0.114], device="cuda"), "c -> 1 c 1 1")
        color_wh: tuple[int, int] | None = None if color_downscale is None else color_copy_size(resize_hw[1], resize_hw[0], color_downscale)
        batch: int = decode_batch_frames(resize_hw)
        resize_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = (
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if timings is not None else None
        )
        for start in range(0, len(reader), batch):
            rgb: UInt8[Tensor, "b 3 h w"] = reader.get_frames_in_range(start, min(start + batch, len(reader)))
            rgb_float: Float32[Tensor, "b 3 h w"] = rgb.float()
            gray: UInt8[Tensor, "b h w"] = (rgb_float * weights).sum(dim=1).round().clamp(0, 255).to(dtype=torch.uint8)
            # One host copy per frame: a view into one batch array would leave its last holder (the consumer, behind
            # the feed's prefetch) to unmap a whole batch at once (118 MB for 32 frames of a 1920 px lens).
            if color_wh is None:
                for frame in gray:
                    yield frame.cpu().numpy(), None
                continue
            if resize_events is not None:
                resize_events[0].record()
            small: UInt8[Tensor, "b ch cw 3"] = rearrange(
                F.interpolate(rgb_float, size=(color_wh[1], color_wh[0]), mode="area").round().clamp(0, 255).to(dtype=torch.uint8),
                "b c h w -> b h w c",
            ).contiguous()
            if resize_events is not None:
                resize_events[1].record()
            for index, (frame, color) in enumerate(zip(gray, small, strict=True)):
                image: UInt8[ndarray, "h w"] = frame.cpu().numpy()
                if timings is not None and resize_events is not None and index == 0:
                    # The already-required synchronous gray copy waits for both events on this stream.
                    timings.add("RGB resize", resize_events[0].elapsed_time(resize_events[1]))
                yield image, partial(_host_copy, color)
    finally:
        reader.close()


def _host_copy(color: UInt8[Tensor, "ch cw 3"]) -> UInt8[ndarray, "ch cw 3"]:
    return color.cpu().numpy()
