"""NVDEC reports ARKitScenes' AV1 full range as limited; ``rgb_from_frame`` must convert it as the CPU decoder does."""

from fractions import Fraction
from pathlib import Path

import pytest
import torch

pytest.importorskip("torchcodec.decoders", reason="torchcodec >= 1.0 is required by this test module")
pytestmark = pytest.mark.integration

CAPTURE: Path = Path("/mnt/nas/datasets/arkitscenes/arkitscenes.2026.07.22/video_wide/42444499.rrd")
VIDEO: str = "/world/rig_00/cam_00/pinhole/video"


def test_full_range_av1_nvdec_frames_convert_like_the_cpu_decoder() -> None:
    import rerun as rr
    from torchcodec.decoders import ColorConverter, VideoCodecParameters, VideoPacketDecoder

    from simplecv.nvdec_color import probe_stream, rgb_from_frame

    if not CAPTURE.is_file():
        pytest.skip(f"needs the ARKitScenes v2 capture {CAPTURE} (NAS)")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    with rr.server.Server(datasets={"arkit": [CAPTURE]}) as server:
        client = server.client()  # a dataset's query fails once its client is collected
        table = client.get_dataset("arkit").filter_contents([VIDEO]).reader(index="video_time").select(f"{VIDEO}:VideoStream:sample").to_arrow_table()
    samples: list[bytes] = [bytes(cell[0]) for cell in table.column(0).to_pylist()[:6]]
    stream = probe_stream("av1", samples[0])
    assert (stream.color_range, stream.pixel_format) == ("pc", "yuv420p")
    references = _decode_all(VideoPacketDecoder(VideoCodecParameters("av1", time_base=Fraction(1, 1)), "cpu"), samples)
    frames = _decode_all(VideoPacketDecoder(stream.codec_parameters("av1"), "cuda"), samples)
    assert references.keys() == frames.keys() == set(range(len(samples)))
    naive = ColorConverter("cuda")
    for index, frame in frames.items():
        expected = rgb_from_frame(references[index], stream).cuda().int()
        assert (naive.convert(frame).data.int() - expected).abs().max() > 10  # the tagged-as-limited conversion this guards against
        assert (rgb_from_frame(frame, stream).int() - expected).abs().max() <= 2


def _decode_all(decoder, samples: list[bytes]) -> dict:
    """Every frame of ``samples``, keyed by the index of its packet."""
    from torchcodec.decoders import Packet

    frames = [frame for index, sample in enumerate(samples) for frame in decoder.decode(Packet.from_bytes(sample, pts=index))]
    return {frame.pts: frame for frame in [*frames, *decoder.drain()]}
