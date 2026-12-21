"""An H.264 stream whose SPS describe the colour in every other GOP only must convert with the stream's format in every GOP.

x264 writes the colour description into the SPS only when the encoder is told one: three encoders over the same bt709
full-range YUV, told alternately, give the stream GenRobot records. nvcuvid tags an undescribed GOP ``smpte170m``/``tv``;
FFmpeg's CPU decoder keeps the description it read last, and tags ``unknown`` when its window opens on such a GOP.
"""

from collections.abc import Iterator
from fractions import Fraction

import numpy as np
import pytest
import torch
from jaxtyping import UInt8
from numpy import ndarray

pytest.importorskip("torchcodec.decoders", reason="torchcodec >= 1.0 is required by this test module")

from torchcodec.decoders import RawFrame  # noqa: E402

DEVICES: list[object] = [
    "cpu",
    pytest.param("cuda", marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device (NVDEC)")]),
]
GOP: int = 5


def _picture() -> UInt8[ndarray, "64 96 3"]:
    """Flat patches from dark to bright: a matrix or range read wrong moves them by 10 levels or more."""
    picture: UInt8[ndarray, "64 96 3"] = np.zeros((64, 96, 3), dtype=np.uint8)
    for column, colour in enumerate([(20, 30, 40), (200, 60, 30), (40, 180, 220), (230, 230, 220)]):
        picture[:, column * 24 : (column + 1) * 24] = colour
    return picture


def _gop(yuv: UInt8[ndarray, "96 96"], described: bool) -> list[bytes]:
    """One closed, lossless H.264 GOP of ``yuv``; its SPS says bt709/full only when ``described``."""
    import av

    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = 96, 64, "yuv420p"
    codec.time_base = Fraction(1, 30)
    if described:
        codec.color_range = 2
        codec.colorspace = codec.color_primaries = codec.color_trc = 1  # BT.709
    codec.options = {"crf": "0", "bf": "0"}
    samples: list[bytes] = []
    for index in range(GOP):
        frame = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
        frame.pts = index
        samples += [bytes(packet) for packet in codec.encode(frame)]
    return samples + [bytes(packet) for packet in codec.encode(None)]


def _clip(first_described: bool) -> list[bytes]:
    """Three GOPs of the picture as bt709 full-range YUV whose SPS describe the colour alternately, from ``first_described``."""
    import av

    yuv = av.VideoFrame.from_ndarray(_picture(), format="rgb24").reformat(format="yuv420p", dst_colorspace=1, dst_color_range=2).to_ndarray()
    return _gop(yuv, first_described) + _gop(yuv, not first_described) + _gop(yuv, first_described)


def _decode(samples: list[bytes], device: str, width: int, height: int) -> Iterator[RawFrame]:
    from torchcodec.decoders import Packet, VideoCodecParameters, VideoPacketDecoder

    decoder = VideoPacketDecoder(VideoCodecParameters("h264", time_base=Fraction(1, 1), width=width, height=height, pixel_format="yuv420p"), device)
    for index, sample in enumerate(samples):
        yield from decoder.decode(Packet.from_bytes(sample, pts=index))
    yield from decoder.drain()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("first_described", [True, False], ids=["opens-described", "opens-undescribed"])
@pytest.mark.parametrize("opens_at", [0, GOP], ids=["window-from-the-start", "window-from-the-second-gop"])
def test_every_gop_converts_with_the_streams_format(device: str, first_described: bool, opens_at: int) -> None:
    from simplecv.nvdec_color import probe_stream, rgb_from_frame

    samples: list[bytes] = _clip(first_described)
    undescribed: int = GOP if first_described else 0
    assert probe_stream("h264", samples[undescribed]).color_space == "unknown", "that GOP's SPS must describe no colour"
    stream = probe_stream("h264", samples[0], samples[GOP], samples[2 * GOP])
    assert (stream.color_space, stream.color_range) == ("bt709", "pc")
    picture: torch.Tensor = torch.from_numpy(_picture()).int()
    frames: int = 0
    for frame in _decode(samples[opens_at:], device, 96, 64):
        rgb: torch.Tensor = rgb_from_frame(frame, stream)
        assert rgb.device.type == device
        error: int = int((rgb.permute(1, 2, 0).cpu().int() - picture).abs().max())
        assert error <= 3, f"frame {opens_at + frames} ({frame.color_space}/{frame.color_range}) is {error} levels off"
        frames += 1
    assert frames == len(samples) - opens_at


@pytest.mark.integration
def test_a_matrix_nvdec_names_differently_converts_as_tagged() -> None:
    """nvcuvid names BT.601 ``smpte170m`` where the CPU decoder reads ``bt470bg`` (SelfCap's OAK cameras): one matrix, so the frame
    must go through ``ColorConverter`` unchanged, not the plane conversion (a level off, enough to move SelfCap's link lags)."""
    import av
    from torchcodec.decoders import ColorConverter

    from simplecv.nvdec_color import probe_stream, rgb_from_frame

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = 96, 64, "yuv420p"
    codec.time_base = Fraction(1, 30)
    codec.color_range, codec.colorspace, codec.color_primaries, codec.color_trc = 1, 5, 5, 6  # limited, BT.470BG
    codec.options = {"crf": "0", "bf": "0"}
    noise: UInt8[ndarray, "64 96 3"] = np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    frame = av.VideoFrame.from_ndarray(noise, format="rgb24")
    frame.pts = 0
    samples: list[bytes] = [bytes(packet) for packet in [*codec.encode(frame), *codec.encode(None)]]
    stream = probe_stream("h264", samples[0])
    assert stream.color_space == "bt470bg"
    decoded = next(_decode(samples, "cuda", 96, 64))
    assert decoded.color_space == "smpte170m", "nvcuvid names BT.601 smpte170m"
    assert torch.equal(rgb_from_frame(decoded, stream), ColorConverter("cuda").convert(decoded).data)
