"""RGB from torchcodec 1.0 NVDEC frames with the stream's own colour range and matrix.

torchcodec's ``ColorConverter`` converts with the range and matrix tagged on the frame. On NVDEC those tags come from nvcuvid alone,
which reports AV1 full range as limited: ARKitScenes RGB and luma come out up to 21/255 off, and a ``color_range`` in
``VideoCodecParameters`` is ignored. The CPU decoder reads them right. So a consumer reads the stream's format once, from a keyframe
on the CPU (``probe_stream``), builds its NVDEC decoder from it (``StreamFormat.codec_parameters``: NVDEC also needs the size and
pixel format up front, or torchcodec decodes on the CPU), and converts each frame with ``rgb_from_frame``.

Tags also go wrong within a stream. An H.264 encoder may write the colour description (VUI) into some SPS only: GenRobot
(``genrobot__0002632896e944f7a7127c7a00c253c7``, every camera) writes ``bt709``/``pc`` into most SPS and none into runs of up to
five GOPs (cam_05: GOPs 1-5). FFmpeg's CPU decoder keeps the description it read last when it runs on from a described GOP, and tags
``unknown`` when its window opens on an undescribed one; nvcuvid tags the undescribed GOPs ``smpte170m``/``tv``. Converted as
tagged, those GOPs come out up to 47/255 off. So ``probe_stream`` takes the first few keyframes of a stream run and returns
the first described format, and ``rgb_from_frame`` decides the matrix in one place, for both decoders: a frame whose matrix tag
names another matrix than the stream's described one converts from its planes with the stream's matrix and range.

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


def probe_stream(codec: str, *keyframes: bytes | memoryview) -> StreamFormat:
    """The format of the stream that ``keyframes`` open, from CPU decodes: the first keyframe whose SPS describes a matrix.

    An encoder may describe the colour in some SPS only (GenRobot, see the module docstring): pass the first few keyframes of
    the stream run, and the first described one gives the stream's matrix and range. A stream none of them describes keeps
    the first keyframe's format (``unknown``). Each keyframe probed costs one CPU decode; a described first keyframe costs one.

    Args:
        codec: FFmpeg's codec name (``h264``, ``hevc``, ``av1``).
        keyframes: Keyframe access units of one stream run, in stream order; at least one.

    Returns:
        The frame size, pixel format, bit depth, matrix and range.
    """
    if not keyframes:
        raise ValueError("probe_stream needs at least one keyframe")
    formats: list[StreamFormat] = []
    for keyframe in keyframes:
        decoder = VideoPacketDecoder(VideoCodecParameters(codec, time_base=Fraction(1, 1)), "cpu")
        frames: list[RawFrame] = [*decoder.decode(Packet.from_bytes(keyframe, pts=0)), *decoder.drain()]
        if not frames:
            raise ValueError(f"a {codec} keyframe decoded to no frame")
        frame: RawFrame = frames[0]
        formats.append(StreamFormat(frame.width, frame.height, frame.pixel_format, frame.bit_depth, frame.color_space, frame.color_range))
        if formats[-1].color_space not in _UNDESCRIBED:
            return formats[-1]
    return formats[0]


_UNDESCRIBED: tuple[str, ...] = ("unknown", "unspecified")
"""FFmpeg's matrix names for a frame whose SPS describes no matrix."""
_converters: local = local()


def rgb_from_frame(frame: RawFrame, stream: StreamFormat) -> FrameRgb:
    """RGB on the frame's device, with ``stream``'s range and matrix.

    An NVDEC frame of a full-range stream that nvcuvid tagged limited (AV1) has its Y, U and V planes rescaled to limited range in
    place first, so ``ColorConverter`` converts it right (within 2/255 of the CPU decoder). A frame (CPU or NVDEC) whose matrix tag names
    another matrix than the stream's described one converts from its planes with the stream's matrix and range (:func:`_rgb_as_stream`): an
    H.264 stream whose alternate SPS omit the colour description (GenRobot) has the frames of its undescribed GOPs tagged
    ``smpte170m``/``tv`` by nvcuvid, and ``unknown`` by the CPU decoder when its window opens on such a GOP (one that runs on from
    a described GOP keeps ``bt709``/``pc``). A stream whose probed keyframe describes no matrix converts each frame as tagged.
    Two names of one matrix (nvcuvid's ``smpte170m`` for the CPU decoder's ``bt470bg``) are not a mismatch. Other frames convert
    as tagged.

    Args:
        frame: A decoded frame (CPU or NVDEC); modified in place when rescaled.
        stream: The format ``probe_stream`` read from the stream's keyframe.

    Returns:
        The frame as uint8 RGB, channels first, on the frame's device.
    """
    # The one place the matrix is decided, for both decoders.
    if stream.color_space not in _UNDESCRIBED and not _same_matrix(frame.color_space, stream.color_space):
        return _rgb_as_stream(frame, stream)
    if frame.storage_cuda is not None and stream.color_range == "pc" and frame.color_range == "tv":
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


_MATRIX: dict[str, tuple[float, float]] = {
    "bt709": (0.2126, 0.0722),
    "smpte170m": (0.299, 0.114),
    "bt470bg": (0.299, 0.114),
    "bt2020nc": (0.2627, 0.0593),
}
"""``(Kr, Kb)`` per FFmpeg matrix name."""


def _same_matrix(tagged: str, described: str) -> bool:
    """Whether two FFmpeg matrix names are one matrix: nvcuvid names BT.601 ``smpte170m`` where the CPU decoder reads ``bt470bg``
    (OAK's AV1), and converting such a frame from its planes instead of with ``ColorConverter`` moves it by a level for nothing."""
    return tagged == described or (tagged in _MATRIX and _MATRIX[tagged] == _MATRIX.get(described))


def _rgb_as_stream(frame: RawFrame, stream: StreamFormat) -> FrameRgb:
    """RGB from an 8-bit 4:2:0 frame's planes with ``stream``'s matrix and range (chroma upsampled by repetition), ignoring the tags.

    Raises:
        ValueError: If the frame is not 8-bit 4:2:0 or the stream's matrix has no coefficients here.
    """
    if frame.bit_depth != 8 or frame.pixel_format not in ("nv12", "yuv420p", "yuvj420p"):
        raise ValueError(f"NVDEC tagged matrix {frame.color_space}, the stream is {stream.color_space}: no conversion for {frame.pixel_format}")
    if stream.color_space not in _MATRIX:
        raise ValueError(f"NVDEC tagged matrix {frame.color_space}, the stream is {stream.color_space}: no coefficients for it")
    kr, kb = _MATRIX[stream.color_space]
    y_plane, u_plane, v_plane = frame.planes
    height, width = y_plane.shape
    luma: Tensor = y_plane.float()
    cb: Tensor = u_plane.float().repeat_interleave(2, 0).repeat_interleave(2, 1)[:height, :width] - 128.0
    cr: Tensor = v_plane.float().repeat_interleave(2, 0).repeat_interleave(2, 1)[:height, :width] - 128.0
    if stream.color_range != "pc":
        luma = (luma - 16.0) * (255.0 / 219.0)
        cb, cr = cb * (255.0 / 224.0), cr * (255.0 / 224.0)
    red: Tensor = luma + 2.0 * (1.0 - kr) * cr
    blue: Tensor = luma + 2.0 * (1.0 - kb) * cb
    green: Tensor = (luma - kr * red - kb * blue) / (1.0 - kr - kb)
    return torch.stack([red, green, blue]).round().clamp(0, 255).to(torch.uint8)
