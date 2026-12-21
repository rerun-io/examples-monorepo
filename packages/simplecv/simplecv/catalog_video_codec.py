"""The catalog's ``VideoStream:codec`` component, and the PyAV packet decoder of the CPU lanes without torchcodec.

Rerun stores the codec as a big-endian FourCC integer (``rr.VideoCodec``). Both
video paths in the workspace — simplecv's packet decoder (:mod:`simplecv.packet_decode`)
and rerun's ``VideoFrameDecoder`` — accept the same three names. This module is
deliberately light: a CPU lane must not be made to install torchcodec and
torchvision to decode, which is why :func:`decode_on_cpu` lives here.
"""

from collections.abc import Buffer, Iterable, Iterator
from typing import Literal, TypeAlias

import av
import rerun as rr

CatalogCodecName: TypeAlias = Literal["av1", "h264", "hevc"]
"""Codec names shared by PyAV, torchcodec and ``VideoFrameDecoder`` (which aliases ``hevc`` to its H.265 decoder)."""

_CODEC_NAME: dict[rr.VideoCodec, CatalogCodecName] = {rr.VideoCodec.AV1: "av1", rr.VideoCodec.H264: "h264", rr.VideoCodec.H265: "hevc"}


def catalog_codec_name(fourcc: int) -> CatalogCodecName:
    """Map a ``VideoStream:codec`` FourCC integer to a decoder codec name.

    Raises:
        ValueError: If the FourCC is not a Rerun video codec, or one the workspace decoders cannot handle (VP8, VP9).
    """
    codec: rr.VideoCodec = rr.VideoCodec(int(fourcc))
    if codec not in _CODEC_NAME:
        raise ValueError(f"unsupported catalog video codec {codec.name} ({int(fourcc):#x})")
    return _CODEC_NAME[codec]


SOFTWARE_DECODERS: dict[CatalogCodecName, str] = {"av1": "libdav1d", "h264": "h264", "hevc": "hevc"}
"""FFmpeg decoder that decodes each codec on the CPU: its native ``av1`` decoder decodes only through a hardware accelerator."""


def video_codec(name: str | None) -> rr.VideoCodec:
    """The ``rr.VideoCodec`` for a decoder codec name (inverse of :func:`catalog_codec_name`; torchcodec's
    ``metadata.codec`` uses the same names).

    Raises:
        ValueError: If ``name`` is not one of the workspace's codec names.
    """
    codecs: dict[str, rr.VideoCodec] = {codec_name: codec for codec, codec_name in _CODEC_NAME.items()}
    if name not in codecs:
        raise ValueError(f"unsupported video codec {name!r}; expected one of {sorted(codecs)}")
    return codecs[name]


def decode_on_cpu(samples: Iterable[Buffer], codec: CatalogCodecName, threads: int = 1) -> Iterator[av.VideoFrame]:
    """Decode access units on the CPU with PyAV, one ``av.Packet`` each and no container, then drain.

    For the CPU lanes that run without torchcodec (slam-rs's reference gray, robocap-live's luma, the Insta360 CPU lane):
    every other catalog path decodes through :mod:`simplecv.packet_decode`.

    Args:
        samples: Access units in decode order from a keyframe, read lazily; anything with a buffer (``av.Packet`` copies it).
        codec: Codec of the samples; decoded by :data:`SOFTWARE_DECODERS`.
        threads: Decoder threads; above one, frame threading (the same pixels, more latency).

    Yields:
        The decoded frames, in order.
    """
    decoder = av.CodecContext.create(SOFTWARE_DECODERS[codec], "r")
    if not isinstance(decoder, av.VideoCodecContext):
        raise TypeError(f"{codec} is not a video codec")
    decoder.thread_count = threads
    decoder.thread_type = "NONE" if threads == 1 else "FRAME"
    for sample in samples:
        # PyAV's stub says `bytes`; the constructor takes any buffer and copies it into the packet.
        yield from decoder.decode(av.Packet(sample))  # pyrefly: ignore[bad-argument-type]
    yield from decoder.decode(None)
