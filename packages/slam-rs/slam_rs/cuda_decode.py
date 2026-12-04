"""NVDEC decoding through simplecv's packet decoder, with grayscale batches for Rust."""

from collections.abc import Iterator, Sequence
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float32, UInt8
from numpy import ndarray
from simplecv.catalog_video_codec import CatalogCodecName
from simplecv.nvdec_color import StreamFormat, rgb_from_frame
from simplecv.ops.gpu_image import area_downscale_uint8
from simplecv.packet_decode import EncodedSample, PacketWindow, RunFormat, open_stream, probe_run
from torch import Tensor

from slam_rs.catalog_feed import ColorCopy, color_copy_size

DECODE_BATCH_PIXELS: int = 32 * 1920 * 1920
"""Pixels per NVDEC batch: 32 frames of a 1920 px lens (the float RGB of one batch is 12 bytes per pixel)."""


def decode_batch_frames(native_hw: tuple[int, int]) -> int:
    """Frames per NVDEC batch, from the decoded (native) frame size: 32 up to 1920 x 1920, fewer for larger frames (8 at
    3840 x 3840, where 32 frames of float RGB alone are 5.7 GB and a 12 GB card runs out), at least one."""
    return max(1, min(32, DECODE_BATCH_PIXELS // (native_hw[0] * native_hw[1])))


class CudaGrayDecoder:
    """One camera stream's chunks, each a window of samples from a keyframe, decoded on NVDEC in sequential batches, resized
    and converted from RGB to gray on CUDA, then copied to Rust's CPU input (a ``catalog_feed.ChunkDecoder``).

    Decodes through ``simplecv.packet_decode`` (``rgb_from_frame``'s colour). Uses RGB luminance weights after the colour
    conversion, so rounding and clipped chroma can differ from PyAV's direct YUV-to-gray path. The native dimensions after
    integer downscaling must match calibration; resizing must not make an incompatible source look valid. With
    ``color_downscale`` each gray frame comes with an RGB copy area-resampled to :func:`~slam_rs.catalog_feed.color_copy_size`
    on the GPU, the CPU decoder's size and filter, copied to the host when called; otherwise the pair's second item is None.

    The stream's format is probed once and carried from chunk to chunk (``packet_decode.probe_run``): a chunk whose keyframes
    describe no colour converts with what an earlier chunk described, and later chunks probe on only while none has. Batches
    are sized from the native frame size, which the decoded RGB has before any downscale.
    """

    def __init__(self, codec: CatalogCodecName, resize_hw: tuple[int, int], downscale: int = 1, color_downscale: int | None = None) -> None:
        self.codec: CatalogCodecName = codec
        self.resize_hw: tuple[int, int] = resize_hw
        self.downscale: int = downscale
        self.color_downscale: int | None = color_downscale
        self.run: RunFormat | None = None
        """The stream's format so far; None before the first chunk."""

    def __call__(self, samples: Sequence[EncodedSample], keyframes: Sequence[bool]) -> Iterator[tuple[UInt8[ndarray, "h w"], ColorCopy | None]]:
        """One chunk's frames, paired with their RGB copies or None.

        Raises:
            ValueError: If the frame size after ``downscale`` is not ``resize_hw``, or NVDEC cannot decode the pixel format.
        """
        self.run = probe_run(self.codec, [sample for sample, key in zip(samples, keyframes, strict=True) if key], self.run)
        stream: StreamFormat = self.run.stream
        source_resize_hw: tuple[int, int] = (max(1, stream.height // self.downscale), max(1, stream.width // self.downscale))
        if source_resize_hw != self.resize_hw:
            raise ValueError(f"video resolution after downscale {self.downscale} is {source_resize_hw}, calibration says {self.resize_hw}")
        weights: Float32[Tensor, "1 3 1 1"] = rearrange(torch.tensor([0.299, 0.587, 0.114], device="cuda"), "c -> 1 c 1 1")
        color_wh: tuple[int, int] | None = None if self.color_downscale is None else color_copy_size(self.resize_hw[1], self.resize_hw[0], self.color_downscale)
        batch: int = decode_batch_frames((stream.height, stream.width))
        with PacketWindow(open_stream(self.codec, torch.device("cuda"), stream), samples) as window:
            for start in range(0, len(samples), batch):
                rgb: UInt8[Tensor, "b 3 h w"] = torch.stack(
                    [rgb_from_frame(raw, stream) for _, raw in window.frames(list(range(start, min(start + batch, len(samples)))))]
                )
                if rgb.shape[2:] != self.resize_hw:
                    rgb = area_downscale_uint8(rgb, self.resize_hw)
                rgb_float: Float32[Tensor, "b 3 h w"] = rgb.float()
                gray: UInt8[Tensor, "b h w"] = (rgb_float * weights).sum(dim=1).round().clamp(0, 255).to(dtype=torch.uint8)
                # One host copy per frame: a view into one batch array would leave its last holder (the consumer, behind
                # the feed's prefetch) to unmap a whole batch at once (118 MB for 32 frames of a 1920 px lens).
                if color_wh is None:
                    for frame in gray:
                        yield frame.cpu().numpy(), None
                    continue
                small: UInt8[Tensor, "b ch cw 3"] = rearrange(
                    F.interpolate(rgb_float, size=(color_wh[1], color_wh[0]), mode="area").round().clamp(0, 255).to(dtype=torch.uint8),
                    "b c h w -> b h w c",
                ).contiguous()
                for frame, color in zip(gray, small, strict=True):
                    yield frame.cpu().numpy(), partial(_host_copy, color)


def _host_copy(color: UInt8[Tensor, "ch cw 3"]) -> UInt8[ndarray, "ch cw 3"]:
    return color.cpu().numpy()
