"""``KeyedBatchNvdecDecoder``'s decoders take each segment's own stream format: one column can hold streams of one codec and bit
depth with another colour range or matrix (a format probed once per column converted the next stream wrongly or raised)."""

import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("torchcodec.decoders", reason="torchcodec >= 1.0 is required by this test module")
pytestmark = pytest.mark.integration

CLIPS: dict[str, tuple[str, str, str, str]] = {
    # name: (swscale matrix, swscale range, container range tag, container matrix tag)
    "full601": ("bt601", "full", "pc", "smpte170m"),
    "full709": ("bt709", "full", "pc", "bt709"),
    "limited709": ("bt709", "tv", "tv", "bt709"),
}


def _encode(root: Path) -> dict[str, list[bytes]]:
    """Six 8-bit AV1 access units per clip, one keyframe first."""
    from torchcodec.decoders import Demuxer

    clips: dict[str, list[bytes]] = {}
    for name, (matrix, scale_range, tag_range, tag_space) in CLIPS.items():
        path: Path = root / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x480:rate=30", "-frames:v", "6",
                        "-vf", f"scale=out_color_matrix={matrix}:out_range={scale_range},format=yuv420p", "-color_range", tag_range,
                        "-colorspace", tag_space, "-c:v", "libsvtav1", "-g", "6", str(path)], check=True)
        clips[name] = [bytes(packet.data) for packet in Demuxer(str(path))]
    return clips


@pytest.mark.parametrize("order", [("full601", "limited709", "full709"), ("full709", "limited709", "full601")])
def test_each_segment_converts_with_its_own_range_and_matrix_in_any_order(tmp_path: Path, order: tuple[str, ...]) -> None:
    from torchcodec.decoders import Packet, VideoCodecParameters, VideoPacketDecoder

    from simplecv.nvdec_color import probe_stream, rgb_from_frame
    from simplecv.rerun_dataloader import _Decoders, decode_window

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    clips: dict[str, list[bytes]] = _encode(tmp_path)
    decoders = _Decoders("av1", torch.device("cuda"))
    for name in order:  # one column, one segment per clip, as in a fetched block
        cpu = VideoPacketDecoder(VideoCodecParameters("av1", time_base=Fraction(1, 1)), "cpu")
        references = {f.pts: f for i, p in enumerate(clips[name]) for f in cpu.decode(Packet.from_bytes(p, pts=i))} | {f.pts: f for f in cpu.drain()}
        own = probe_stream("av1", clips[name][0])
        built = decoders.decoder(name, [np.frombuffer(clips[name][0], dtype=np.uint8)])
        assert built.stream == own
        frames = decode_window(built.decoder, [np.frombuffer(p, dtype=np.uint8) for p in clips[name]], keep=set(range(len(clips[name]))))
        assert frames.keys() == references.keys()
        decoders.check(name, next(iter(frames.values())), built.stream)
        for index, frame in frames.items():
            error: int = int((rgb_from_frame(frame, built.stream).cpu().int() - rgb_from_frame(references[index], own).int()).abs().max())
            assert error <= 2, f"{name} after {order[: order.index(name)]}: frame {index} is {error}/255 off the CPU decode"


def _picture(height: int = 64, width: int = 96) -> np.ndarray:
    """Four flat patches from dark to bright (as ``simplecv.packet_decode``'s tests on the packet-decode-everywhere branch)."""
    picture: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
    for column, colour in enumerate([(20, 30, 40), (200, 60, 30), (40, 180, 220), (230, 230, 220)]):
        picture[:, column * width // 4 : (column + 1) * width // 4] = colour
    return picture


def _encode_h264(picture: np.ndarray, full_range: bool | None, frames: int = 4, pix_fmt: str = "yuv420p") -> list[bytes]:
    """Lossless H.264 access units of ``picture`` as BT.709 YUV; the SPS describes full or limited range, or (None) nothing."""
    import av

    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = picture.shape[1], picture.shape[0], pix_fmt
    codec.time_base = Fraction(1, 30)
    if full_range is not None:
        codec.color_range = 2 if full_range else 1
        codec.colorspace = codec.color_primaries = codec.color_trc = 1  # BT.709
    codec.options = {"crf": "0", "bf": "0"}
    yuv = av.VideoFrame.from_ndarray(picture, format="rgb24").reformat(format=pix_fmt, dst_colorspace=1, dst_color_range=1 if full_range is False else 2)
    samples: list[bytes] = []
    for index in range(frames):
        frame = av.VideoFrame.from_ndarray(yuv.to_ndarray(), format=pix_fmt)
        frame.pts = index
        samples += [bytes(packet) for packet in codec.encode(frame)]
    return samples + [bytes(packet) for packet in codec.encode(None)]


def test_a_run_probes_on_past_undescribed_keyframes_until_one_describes_its_colour() -> None:
    """A segment whose first keyframes describe no colour is not frozen as ``unknown``: later keyframes are probed, up to the cap
    (the semantics of ``simplecv.packet_decode.probe_run``, which replaces this code)."""
    from simplecv.rerun_dataloader import PROBE_KEYFRAMES, probe_run

    picture: np.ndarray = _picture()
    undescribed: bytes = _encode_h264(picture, full_range=None)[0]
    described: bytes = _encode_h264(picture, full_range=True)[0]
    first = probe_run("h264", [undescribed, undescribed])
    assert (first.stream.color_space, first.probed, first.settled) == ("unknown", 2, False)
    later = probe_run("h264", [undescribed, described], first)
    assert (later.stream.color_space, later.stream.color_range, later.probed, later.settled) == ("bt709", "pc", 4, True)
    assert probe_run("h264", [undescribed], later) is later, "a settled run probes nothing more"
    spent = probe_run("h264", [undescribed] * PROBE_KEYFRAMES, first)
    assert (spent.stream.color_space, spent.probed, spent.settled) == ("unknown", PROBE_KEYFRAMES, True)
    assert probe_run("h264", [described], spent) is spent, "an undescribed run stops probing at the cap"


def test_nvdec_decodes_without_copying_a_frame_from_the_host_and_the_count_catches_a_cpu_fallback() -> None:
    """torchcodec 1.0 hands CPU-decoded frames out on CUDA (``storage_cuda`` set), so only the copies tell: a fallback uploads every
    frame, NVDEC uploads none."""
    from torchcodec.decoders import Packet, VideoCodecParameters, VideoPacketDecoder

    from simplecv.gpu_residency import CopyCounter
    from simplecv.nvdec_color import rgb_from_frame
    from simplecv.rerun_dataloader import _Decoders, decode_window

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    samples: list[np.ndarray] = [np.frombuffer(s, dtype=np.uint8) for s in _encode_h264(_picture(480, 640), full_range=True, frames=12)]
    frame_bytes: int = 640 * 480 * 3 // 2
    decoders = _Decoders("h264", torch.device("cuda"))

    def decode() -> list[torch.Tensor]:
        built = decoders.decoder("s", samples[:1])
        return [rgb_from_frame(frame, built.stream) for frame in decode_window(built.decoder, samples, keep=set(range(len(samples)))).values()]

    decode()  # warm up: the converter's tables, the CUDA context
    with CopyCounter() as nvdec:
        rgb = decode()
        torch.cuda.synchronize()
    assert len(rgb) == 12 and all(image.is_cuda for image in rgb) and nvdec.count("HtoD", min_bytes=frame_bytes // 4) == 0, nvdec.summary()
    fallback = VideoPacketDecoder(VideoCodecParameters("h264", time_base=Fraction(1, 1)), "cuda")  # no size or pixel format up front
    with CopyCounter() as cpu:
        frames = [frame for index, sample in enumerate(samples) for frame in fallback.decode(Packet.from_bytes(memoryview(sample), pts=index))]
        frames += fallback.drain()
        torch.cuda.synchronize()
    assert all(frame.storage_cuda is not None for frame in frames), "the fallback frames look like NVDEC's"
    assert cpu.count("HtoD", min_bytes=frame_bytes // 4) >= len(frames), cpu.summary()


def test_nvdec_refuses_a_pixel_format_it_would_decode_on_the_cpu() -> None:
    """H.264 4:4:4 is beyond NVDEC: torchcodec would decode it on the CPU and upload it; the decoder refuses it up front."""
    from simplecv.rerun_dataloader import _Decoders

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    samples: list[np.ndarray] = [np.frombuffer(s, dtype=np.uint8) for s in _encode_h264(_picture(480, 640), full_range=False, pix_fmt="yuv444p")]
    with pytest.raises(ValueError, match="NVDEC cannot decode h264 yuv444p"):
        _Decoders("h264", torch.device("cuda")).decoder("s", samples[:1])
