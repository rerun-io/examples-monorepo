"""``simplecv.packet_decode``: a stream run's own format, decoded on NVDEC without a CPU fallback, only the frames asked for."""

from fractions import Fraction

import numpy as np
import pytest
import torch
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray

from simplecv.testing import encode_h264, encode_picture_h264, patch_picture

pytest.importorskip("torchcodec.decoders", reason="torchcodec >= 1.0 is required by this test module")

from torchcodec.decoders import Packet, RawFrame, VideoPacketDecoder  # noqa: E402

from simplecv.nvdec_color import StreamFormat  # noqa: E402

CUDA: object = pytest.param(
    "cuda", marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device (NVDEC)")]
)
DEVICES: list[object] = ["cpu", CUDA]


@pytest.mark.parametrize("device", DEVICES)
def test_two_streams_with_different_ranges_each_decode_with_their_own_probe(device: str) -> None:
    from simplecv.packet_decode import decode_rgb, probe_run

    picture: UInt8[ndarray, "64 96 3"] = patch_picture()
    full: list[bytes] = encode_picture_h264(picture, full_range=True)
    limited: list[bytes] = encode_picture_h264(picture, full_range=False)
    assert probe_run("h264", [full[0]]).stream.color_range == "pc"
    assert probe_run("h264", [limited[0]]).stream.color_range == "tv"
    for samples in (full, limited, full):
        rgb = decode_rgb("h264", torch.device(device), samples, [0, 3])
        assert rgb.device.type == device
        error: int = int((rgb.permute(0, 2, 3, 1).cpu().int() - torch.from_numpy(picture).int()).abs().max())
        assert error <= 3, f"decoded {error} levels away from the picture"


def test_a_run_probes_on_past_undescribed_keyframes_until_one_describes_its_colour() -> None:
    """A run whose first keyframes describe no colour is not frozen as ``unknown``: later keyframes are probed, up to the cap."""
    from simplecv.packet_decode import PROBE_KEYFRAMES, probe_run

    picture: UInt8[ndarray, "64 96 3"] = patch_picture()
    undescribed: bytes = encode_picture_h264(picture, full_range=None)[0]
    described: bytes = encode_picture_h264(picture, full_range=True)[0]
    first = probe_run("h264", [undescribed, undescribed])
    assert (first.stream.described, first.probed, first.settled) == (False, 2, False)
    later = probe_run("h264", [undescribed, described], first)
    assert (later.stream.color_space, later.stream.color_range, later.probed, later.settled) == ("bt709", "pc", 4, True)
    assert probe_run("h264", [undescribed], later) is later, "a settled run probes nothing more"
    spent = probe_run("h264", [undescribed] * PROBE_KEYFRAMES, first)
    assert (spent.stream.described, spent.probed, spent.settled) == (False, PROBE_KEYFRAMES, True)
    assert probe_run("h264", [described], spent) is spent, "an undescribed run stops probing at the cap"


class _FakeFrame(RawFrame):
    """A frame that carries only its packet's pts."""

    def __init__(self, pts: int) -> None:  # no decoded frame behind it
        self._fake_pts: int = pts

    @property
    def pts(self) -> int:
        return self._fake_pts


class _RecordingDecoder(VideoPacketDecoder):
    """A stand-in decoder that records each packet's pts and flags and returns each frame ``delay`` packets late (H.264 on
    NVDEC: one), never a discarded one; ``drain`` hands out what is still inside."""

    def __init__(self, delay: int) -> None:  # no torchcodec decoder behind it
        self.delay: int = delay
        self.fed: list[tuple[int, int]] = []
        self.inside: list[int] = []
        self.resets: int = 0

    def decode(self, packet: Packet) -> list[RawFrame]:
        assert packet.pts is not None
        self.fed.append((packet.pts, packet.flags))
        if not packet.flags & 4:  # DISCARD: decoded for reference, never handed out
            self.inside.append(packet.pts)
        out, self.inside = self.inside[: max(0, len(self.inside) - self.delay)], self.inside[max(0, len(self.inside) - self.delay) :]
        return [_FakeFrame(pts) for pts in out]

    def drain(self) -> list[RawFrame]:
        out, self.inside = self.inside, []
        return [_FakeFrame(pts) for pts in out]

    def reset(self) -> None:
        self.resets += 1
        self.inside = []


@pytest.mark.parametrize("delay", [0, 1])
def test_a_window_feeds_every_packet_discards_the_unwanted_and_waits_for_late_frames(delay: int) -> None:
    """Every packet from the keyframe is fed, with its position as pts; only the asked-for ones go without FFmpeg's
    ``AV_PKT_FLAG_DISCARD`` (4), and packets past the last asked one are fed (kept) only while an asked frame is still inside
    the decoder. Positions must increase strictly; a closed window holds no packets and decodes nothing."""
    from simplecv.packet_decode import PacketWindow

    decoder = _RecordingDecoder(delay)
    with PacketWindow(decoder, [b"x"] * 8) as window:
        for wrong in ([2, 2], [3, 1]):
            with pytest.raises(ValueError, match="strictly increasing"):
                list(window.frames(wrong))
        assert [position for position, _ in window.frames([1, 3])] == [1, 3]
        assert decoder.fed == [(0, 4), (1, 0), (2, 4), (3, 0), *[(4, 0)] * delay], "fed on only for the late frame"
        assert [position for position, _ in window.frames([7])] == [7], "the window goes on; the end drains"
        assert decoder.fed[4 + delay :] == [*[(position, 4) for position in range(4 + delay, 7)], (7, 0)]
    assert decoder.resets == 1 and len(window.packets) == 0
    with pytest.raises(ValueError, match="closed"):
        list(window.frames([5]))
    window.close()  # closing twice is harmless

@pytest.mark.integration
def test_nvdec_decodes_without_copying_a_frame_from_the_host_and_the_count_catches_a_cpu_fallback() -> None:
    """torchcodec 1.0 hands CPU-decoded frames out on CUDA (``storage_cuda`` set), so only the copies tell: a fallback uploads
    every frame, NVDEC uploads none."""
    from torchcodec.decoders import Packet, VideoCodecParameters, VideoPacketDecoder

    from simplecv.gpu_residency import CopyCounter
    from simplecv.packet_decode import decode_rgb

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    samples: list[bytes] = encode_picture_h264(patch_picture(480, 640), full_range=True, frames=12)
    frame_bytes: int = 640 * 480 * 3 // 2
    decode_rgb("h264", torch.device("cuda"), samples, [0])  # warm up: the converter's tables, the CUDA context
    with CopyCounter() as nvdec:
        rgb = decode_rgb("h264", torch.device("cuda"), samples, list(range(12)))
        torch.cuda.synchronize()
    assert rgb.is_cuda and nvdec.count("HtoD", min_bytes=frame_bytes // 4) == 0, nvdec.summary()
    # The fallback the core avoids: no size or pixel format up front.
    fallback = VideoPacketDecoder(VideoCodecParameters("h264", time_base=Fraction(1, 1)), "cuda")
    with CopyCounter() as cpu:
        frames = [frame for index, sample in enumerate(samples) for frame in fallback.decode(Packet.from_bytes(sample, pts=index))]
        frames += fallback.drain()
        torch.cuda.synchronize()
    assert all(frame.storage_cuda is not None for frame in frames), "the fallback frames look like NVDEC's"
    assert cpu.count("HtoD", min_bytes=frame_bytes // 4) >= len(frames), cpu.summary()


@pytest.mark.integration
def test_nvdec_refuses_a_pixel_format_it_would_decode_on_the_cpu() -> None:
    """H.264 4:4:4 is beyond NVDEC: torchcodec would decode it on the CPU and upload it; the core refuses it up front."""
    from torchcodec.decoders import Packet, VideoPacketDecoder

    from simplecv.gpu_residency import CopyCounter
    from simplecv.packet_decode import open_stream, probe_run

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    samples: list[bytes] = encode_picture_h264(patch_picture(480, 640), full_range=False, frames=4, pix_fmt="yuv444p")
    stream = probe_run("h264", [samples[0]]).stream
    assert stream.pixel_format == "yuv444p"
    with pytest.raises(ValueError, match="NVDEC cannot decode h264 yuv444p"):
        open_stream("h264", torch.device("cuda"), stream)
    decoder = VideoPacketDecoder(stream.codec_parameters("h264"), "cuda")
    with CopyCounter() as copies:
        frames = [frame for index, sample in enumerate(samples) for frame in decoder.decode(Packet.from_bytes(sample, pts=index))]
        frames += decoder.drain()
        torch.cuda.synchronize()
    assert copies.count("HtoD", min_bytes=640 * 480) >= len(frames), "torchcodec decodes 4:4:4 on the CPU and uploads it"
    assert open_stream("h264", torch.device("cpu"), stream) is not None, "the CPU decodes it"


@pytest.mark.parametrize("device", DEVICES)
def test_each_kept_frame_is_the_picture_its_packet_carries(device: str) -> None:
    """Every frame differs (moving noise), so a frame filed under the wrong packet, a discarded frame handed out, or a window
    that skipped a packet shows up as the wrong picture. Two windows on one decoder: the reset between them holds."""
    from simplecv.catalog_video_codec import decode_on_cpu
    from simplecv.nvdec_color import rgb_from_frame
    from simplecv.packet_decode import decode_window, open_stream, probe_run

    coded: list[tuple[bytes, bool]] = encode_h264(24, gop=8, seed=3)
    samples: list[bytes] = [sample for sample, _ in coded]
    reference: Float32[ndarray, "n h w 3"] = np.stack([frame.to_ndarray(format="rgb24") for frame in decode_on_cpu(samples, "h264")]).astype(np.float32)
    stream = probe_run("h264", [samples[0]]).stream
    decoder = open_stream("h264", torch.device(device), stream)
    for first, keep in ((8, {0, 3, 15}), (0, {1, 2, 9, 23})):
        frames = decode_window(decoder, samples[first:], keep)
        assert sorted(frames) == sorted(keep)
        for position, frame in frames.items():
            rgb: Float32[ndarray, "h w 3"] = rgb_from_frame(frame, stream).permute(1, 2, 0).cpu().numpy().astype(np.float32)
            nearest: int = int(np.abs(reference - rgb).mean(axis=(1, 2, 3)).argmin())
            assert nearest == first + position, f"packet {first + position} decoded as picture {nearest}"


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device (NVDEC)")
def test_a_window_across_a_new_sps_gets_every_frame_on_nvdec() -> None:
    """GenRobot switches encoders mid-segment: a keyframe brings an SPS with more reference frames (1 to 3). torchcodec keeps
    the NVDEC decoder sized for the first SPS, and NVDEC silently drops pictures after the switch. The window reopens a
    decoder at the new SPS, and every frame is the picture its packet carries."""
    from simplecv.catalog_video_codec import decode_on_cpu
    from simplecv.nvdec_color import rgb_from_frame
    from simplecv.packet_decode import PacketWindow, open_stream, probe_run, sequence_header

    samples: list[bytes] = [sample for sample, _ in encode_h264(16, gop=8, seed=1, refs=1) + encode_h264(16, gop=8, seed=2, refs=3)]
    assert sequence_header("h264", samples[16]) not in (None, sequence_header("h264", samples[0])), "the second half has its own SPS"
    reference: Float32[ndarray, "n h w 3"] = np.stack([frame.to_ndarray(format="rgb24") for frame in decode_on_cpu(samples, "h264")]).astype(np.float32)
    stream = probe_run("h264", [samples[0]]).stream

    def decoder() -> VideoPacketDecoder:
        return open_stream("h264", torch.device("cuda"), stream)

    with PacketWindow(decoder(), samples, codec="h264", reopen=decoder) as window:
        for position, frame in window.frames(list(range(len(samples)))):
            rgb: Float32[ndarray, "h w 3"] = rgb_from_frame(frame, stream).permute(1, 2, 0).cpu().numpy().astype(np.float32)
            nearest: int = int(np.abs(reference - rgb).mean(axis=(1, 2, 3)).argmin())
            assert nearest == position, f"packet {position} decoded as picture {nearest}"


@pytest.mark.parametrize("device", DEVICES)
def test_a_repeated_position_converts_its_frame_once(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """NVDEC full-range frames are corrected in place on conversion: a second conversion of the same frame would compress
    its range again. Each decoded frame converts exactly once, on any device, and a repeat is the same picture."""
    from simplecv import packet_decode

    conversions: list[int] = []
    convert = packet_decode.rgb_from_frame

    def counted(frame: RawFrame, stream: StreamFormat) -> torch.Tensor:
        conversions.append(int(frame.pts or 0))
        return convert(frame, stream)

    monkeypatch.setattr(packet_decode, "rgb_from_frame", counted)
    picture: UInt8[ndarray, "64 96 3"] = patch_picture()
    rgb = packet_decode.decode_rgb("h264", torch.device(device), encode_picture_h264(picture, full_range=True), [1, 1, 2, 1])
    assert sorted(conversions) == [1, 2], f"converted {conversions}"
    assert torch.equal(rgb[0], rgb[1]) and torch.equal(rgb[0], rgb[3])
    error: int = int((rgb.permute(0, 2, 3, 1).cpu().int() - torch.from_numpy(picture).int()).abs().max())
    assert error <= 3, f"decoded {error} levels away from the picture"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("order", [[2, 12, 7], [12, 2, 12, 7]])
def test_stream_frames_take_the_streams_description_in_either_seek_order(device: str, order: list[int]) -> None:
    """GOPs described (0), undescribed (5), undescribed (10), one span each. Whichever GOP is read first, once the described
    one has been opened the undescribed ones convert as bt709/full; a high-water mark of probed keyframes skipped GOP 0 after
    a seek back from GOP 2 and froze the stream as undescribed."""
    from simplecv.packet_decode import StreamFrames

    picture: UInt8[ndarray, "64 96 3"] = patch_picture()
    gops: list[list[bytes]] = [encode_picture_h264(picture, full, frames=5) for full in (True, None, None)]
    assert [len(gop) for gop in gops] == [5, 5, 5]
    samples: list[bytes] = [sample for gop in gops for sample in gop]
    keyframes: Bool[ndarray, "15"] = np.arange(15) % 5 == 0
    frames = StreamFrames("h264", torch.device(device), keyframes, lambda sample: sample // 5, lambda keyframe: samples[keyframe : keyframe + 5], "synthetic")
    seen_described: bool = False
    for sample in order:
        seen_described |= sample < 5
        rgb = frames.rgb_at([sample])[0]
        error: int = int((rgb.permute(1, 2, 0).cpu().int() - torch.from_numpy(picture).int()).abs().max())
        if seen_described:
            assert error <= 3, f"sample {sample} after {order}: {error} levels away from the picture"
    frames.close()


def test_the_range_tables_give_the_formulas_bytes_on_contiguous_and_strided_planes() -> None:
    """Full to limited range by table lookup is bit-exact with the float formula for every byte, also on an NV12-like
    interleaved chroma view (stride 2)."""
    from simplecv.nvdec_color import _to_limited

    values: torch.Tensor = torch.arange(256, dtype=torch.float32)
    luma_formula: torch.Tensor = (values * (219.0 / 255.0) + 16.0).round().to(torch.uint8)
    chroma_formula: torch.Tensor = ((values - 128.0) * (224.0 / 255.0) + 128.0).round().to(torch.uint8)
    every: torch.Tensor = torch.arange(256, dtype=torch.uint8)
    luma: torch.Tensor = every.reshape(16, 16).clone()
    interleaved: torch.Tensor = torch.stack([every, every.flip(0)], dim=1).reshape(16, 32).clone()
    _to_limited((luma, interleaved[:, 0::2], interleaved[:, 1::2]))
    assert torch.equal(luma.reshape(-1), luma_formula)
    assert torch.equal(interleaved[:, 0::2].reshape(-1), chroma_formula)
    assert torch.equal(interleaved[:, 1::2].reshape(-1), chroma_formula.flip(0))


def test_closing_stream_frames_lets_go_of_the_decoder_and_a_later_read_builds_one() -> None:
    """Callers close a stream on the thread that decodes it so its decoder (and NVDEC session) goes there, stream by stream."""
    import gc
    import weakref

    from simplecv.packet_decode import StreamFrames

    coded: list[tuple[bytes, bool]] = encode_h264(16, gop=8, seed=1)
    samples: list[bytes] = [sample for sample, _ in coded]
    keyframes: Bool[ndarray, "16"] = np.array([key for _, key in coded])
    frames = StreamFrames("h264", torch.device("cpu"), keyframes, lambda sample: sample // 8, lambda keyframe: samples[keyframe : keyframe // 8 * 8 + 8], "synthetic")
    frames.rgb_at([2, 9])  # crosses a span: one decoder, reset between the windows
    assert frames._decoder is not None
    decoder = weakref.ref(frames._decoder[1])
    gc.disable()
    try:
        frames.close()
        assert decoder() is None, "close() let go of the decoder without the garbage collector"
    finally:
        gc.enable()
    assert len(frames.rgb_at([3])) == 1 and frames._decoder is not None
    frames.close()


def test_sequence_header_reads_only_the_units_before_the_first_slice() -> None:
    from simplecv.packet_decode import sequence_header

    sps, pps = b"\x67\x42\x00\x1f\xaa", b"\x68\xce\x3c\x80"
    slice_payload: bytes = b"\x65\x88" + b"\x11" * 100_000
    access_unit: bytes = b"\x00\x00\x00\x01" + sps + b"\x00\x00\x00\x01" + pps + b"\x00\x00\x01" + slice_payload
    assert sequence_header("h264", access_unit) == sps
    assert sequence_header("h264", access_unit + b"\x00\x00\x01\x67\xff") == sps  # nothing after the slice counts
    assert sequence_header("h264", b"\x00\x00\x01" + slice_payload) is None
    assert sequence_header("hevc", b"\x00\x00\x01\x40\x01\x0c" + b"\x00\x00\x01\x42\x01\x01" + b"\x00\x00\x01\x26\x01" + b"\x22" * 10) == b"\x40\x01\x0c\x42\x01\x01"
