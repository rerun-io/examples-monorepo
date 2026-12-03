"""``KeyedBatchNvdecDecoder``'s decoders take each segment's own stream format: one column can hold streams of one codec and bit
depth with another colour range or matrix (a format probed once per column converted the next stream wrongly or raised)."""

import subprocess
import sys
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


UNDESCRIBED_GOP: tuple[str, str] = (
    "scale=out_color_matrix=bt709:out_range=full,format=yuvj420p,setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown:range=unknown",
    ":colorprim=undef:transfer=undef:colormatrix=undef")
DESCRIBED_GOP: tuple[str, str] = ("scale=out_color_matrix=bt709:out_range=full,format=yuvj420p", "")
"""Two 4-frame H.264 GOPs of one BT.709 full-range camera; only the second SPS describes it (as GenRobot's every other GOP)."""


def test_a_segment_that_opens_on_an_undescribed_gop_takes_the_format_from_its_next_keyframes_in_this_or_a_later_block(tmp_path: Path) -> None:
    from simplecv.rerun_dataloader import _Decoders

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    keyframes: list[np.ndarray] = []
    for index, (scale, params) in enumerate((UNDESCRIBED_GOP, DESCRIBED_GOP)):
        path: Path = tmp_path / f"gop{index}.h264"
        tags: list[str] = ["-colorspace", "bt709", "-color_range", "pc"] if not params else []
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x480:rate=30", "-frames:v", "4", "-vf", scale,
                        *tags, "-c:v", "libx264", "-bf", "0", "-g", "4", "-x264-params", f"keyint=4{params}", "-bsf:v", "h264_mp4toannexb",
                        "-f", "h264", str(path)], check=True)
        from torchcodec.decoders import Demuxer

        keyframes.append(np.frombuffer(bytes(next(iter(Demuxer(str(path)))).data), dtype=np.uint8))
    built = _Decoders("h264", torch.device("cuda")).decoder("genrobot-like", keyframes)
    assert (built.stream.color_space, built.stream.color_range) == ("bt709", "pc")
    # A segment whose first block holds only undescribed GOPs takes the format from a later block's described keyframe.
    decoders = _Decoders("h264", torch.device("cuda"))
    assert decoders.decoder("later", keyframes[:1]).stream.color_space == "unknown"
    later = decoders.decoder("later", keyframes[1:]).stream
    assert (later.color_space, later.color_range) == ("bt709", "pc")


_NVDEC_USE: str = """
import sys
from fractions import Fraction

import numpy as np
import torch
from torchcodec import _core
from torchcodec.decoders import Demuxer, VideoCodecParameters, VideoPacketDecoder

from simplecv.rerun_dataloader import _Decoders, decode_window

packets = [np.frombuffer(bytes(p.data), dtype=np.uint8) for p in Demuxer(sys.argv[1])]
if sys.argv[2] == "decoders":
    decoder = _Decoders("av1", torch.device("cuda")).decoder("s", packets[:1]).decoder
else:  # no size or pixel format: torchcodec decodes on the CPU and uploads the frames
    decoder = VideoPacketDecoder(VideoCodecParameters("av1", time_base=Fraction(1, 1)), "cuda")
assert decode_window(decoder, packets, keep=set(range(len(packets))))
del decoder  # a closed NVDEC decoder returns its session to torchcodec's cache
print(_core._get_nvdec_cache_size(0))
"""


def test_the_decoders_parameters_reach_nvdec_and_omitted_ones_do_not(tmp_path: Path) -> None:
    # The only signal torchcodec 1.0 gives for a packet decoder: an NVDEC session enters its cache when the decoder closes; a decoder
    # that fell back to the CPU never opens one. Each case runs in a fresh process, so the cache starts empty.
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    path: Path = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x480:rate=30", "-frames:v", "6", "-c:v", "libsvtav1",
                    "-g", "6", str(path)], check=True)
    sessions: dict[str, int] = {}
    for case in ("decoders", "no size"):
        done = subprocess.run([sys.executable, "-c", _NVDEC_USE, str(path), case], capture_output=True, text=True, check=True)
        sessions[case] = int(done.stdout.split()[-1])
    assert sessions == {"decoders": 1, "no size": 0}
