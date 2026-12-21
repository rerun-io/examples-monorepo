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
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x480:rate=30",
                "-frames:v",
                "6",
                "-vf",
                f"scale=out_color_matrix={matrix}:out_range={scale_range},format=yuv420p",
                "-color_range",
                tag_range,
                "-colorspace",
                tag_space,
                "-c:v",
                "libsvtav1",
                "-g",
                "6",
                str(path),
            ],
            check=True,
        )
        clips[name] = [bytes(packet.data) for packet in Demuxer(str(path))]
    return clips


@pytest.mark.parametrize("order", [("full601", "limited709", "full709"), ("full709", "limited709", "full601")])
def test_each_segment_converts_with_its_own_range_and_matrix_in_any_order(tmp_path: Path, order: tuple[str, ...]) -> None:
    from torchcodec.decoders import Packet, VideoCodecParameters, VideoPacketDecoder

    from simplecv.nvdec_color import probe_stream, rgb_from_frame
    from simplecv.packet_decode import decode_window
    from simplecv.rerun_dataloader import _Decoders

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

