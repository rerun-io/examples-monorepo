"""RGB from torchcodec 1.0 NVDEC frames with the stream's own colour range and matrix.

torchcodec's ``ColorConverter`` converts with the range and matrix tagged on the frame. On NVDEC those tags come from nvcuvid alone,
which reports AV1 full range as limited: ARKitScenes RGB and luma come out up to 21/255 off, and a ``color_range`` in
``VideoCodecParameters`` is ignored. The CPU decoder reads them right. So a consumer reads the stream's format once, from a keyframe
on the CPU (``probe_stream``), builds its NVDEC decoder from it (``StreamFormat.codec_parameters``: NVDEC also needs the size and
pixel format up front, or torchcodec decodes on the CPU), and converts each frame with ``rgb_from_frame``.

Needs torchcodec >= 1.0 (``VideoPacketDecoder``, ``RawFrame``, ``ColorConverter``).
"""

from fractions import Fraction
from threading import local
from typing import NamedTuple, TypeAlias

import torch
from jaxtyping import UInt8
from torch import Tensor
from torchcodec.decoders import ColorConverter, Packet, RawFrame, VideoCodecParameters, VideoPacketDecoder

FrameRgb: TypeAlias = UInt8[Tensor, "3 h w"]
"""One frame, channels-first RGB on the frame's device."""


class StreamFormat(NamedTuple):
    """A video stream's frame size, pixel format and colour, as the CPU decoder reads them from a keyframe."""

    width: int
    height: int
    pixel_format: str
    """FFmpeg's name, e.g. ``yuv420p``."""
    bit_depth: int
    color_space: str
    """The matrix, FFmpeg's name: ``bt709``, ``smpte170m`` (BT.601), ...; ``unknown`` converts as BT.601."""
    color_range: str
    """``tv`` (limited) or ``pc`` (full)."""

    def codec_parameters(self, codec: str) -> VideoCodecParameters:
        """Parameters for a ``VideoPacketDecoder`` of this stream: with the size and pixel format NVDEC needs up front."""
        return VideoCodecParameters(codec, time_base=Fraction(1, 1), width=self.width, height=self.height, pixel_format=self.pixel_format)


def probe_stream(codec: str, keyframe: bytes | memoryview) -> StreamFormat:
    """The format of the stream that ``keyframe`` (one access unit) opens, from one decode on the CPU.

    Args:
        codec: FFmpeg's codec name (``h264``, ``hevc``, ``av1``).
        keyframe: The stream's keyframe access unit.

    Returns:
        Its frame size, pixel format, bit depth, matrix and range.
    """
    decoder = VideoPacketDecoder(VideoCodecParameters(codec, time_base=Fraction(1, 1)), "cpu")
    frames: list[RawFrame] = [*decoder.decode(Packet.from_bytes(keyframe, pts=0)), *decoder.drain()]
    if not frames:
        raise ValueError(f"a {codec} keyframe decoded to no frame")
    frame: RawFrame = frames[0]
    return StreamFormat(frame.width, frame.height, frame.pixel_format, frame.bit_depth, frame.color_space, frame.color_range)


_converters: local = local()


def rgb_from_frame(frame: RawFrame, stream: StreamFormat) -> FrameRgb:
    """RGB on the frame's device, with ``stream``'s range and matrix.

    An NVDEC frame of a full-range stream that nvcuvid tagged limited (AV1) has its Y, U and V planes rescaled to limited range in
    place first, so ``ColorConverter`` converts it right (within 2/255 of the CPU decoder). A matrix NVDEC got wrong has no such fix
    and raises. Other frames convert as tagged.

    Args:
        frame: A decoded frame (CPU or NVDEC); modified in place when rescaled.
        stream: The format ``probe_stream`` read from the stream's keyframe.

    Returns:
        The frame as uint8 RGB, channels first, on the frame's device.
    """
    if frame.storage_cuda is not None:
        if stream.color_space not in ("unknown", "unspecified") and frame.color_space != stream.color_space:
            raise ValueError(f"NVDEC tagged matrix {frame.color_space}, the stream is {stream.color_space}")
        if stream.color_range == "pc" and frame.color_range == "tv":
            _limit_range(frame)
    device: str = str(frame.storage_cuda.device) if frame.storage_cuda is not None else "cpu"
    converters: dict[str, ColorConverter] = _converters.__dict__.setdefault("by_device", {})
    if device not in converters:
        converters[device] = ColorConverter(device)
    return converters[device].convert(frame).data


def _limit_range(frame: RawFrame) -> None:
    """Rescale a full-range 8-bit frame's Y, U and V planes, in place, to limited range (Y 16-235, chroma 16-240)."""
    if frame.bit_depth != 8:
        raise ValueError(f"no range fix for {frame.bit_depth}-bit frames")
    planes: tuple[UInt8[Tensor, "rows cols"], ...] = tuple(frame.planes)
    planes[0].copy_((planes[0].float() * (219.0 / 255.0) + 16.0).round().to(torch.uint8))
    for chroma in planes[1:]:
        chroma.copy_(((chroma.float() - 128.0) * (224.0 / 255.0) + 128.0).round().to(torch.uint8))
