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


GENROBOT: Path = Path("/mnt/nas/datasets/dataforge-genrobot-rrd/base/genrobot__0002632896e944f7a7127c7a00c253c7.rrd")


def test_genrobot_h264_converts_within_two_levels_of_a_cpu_decode_in_every_gop_of_every_camera() -> None:
    """GenRobot describes bt709/full in most SPS only, with runs of up to five undescribed GOPs (see the module docstring). Each camera is decoded
    whole, front to back, on NVDEC and on the CPU; two frames of every GOP are compared, and a CPU window that opens on the
    second GOP must give that GOP's frames too. cam_00 opens on an undescribed GOP, cam_01 on a described one."""
    import rerun as rr
    from torchcodec.decoders import VideoPacketDecoder

    from simplecv.nvdec_color import probe_stream

    if not GENROBOT.is_file():
        pytest.skip(f"needs the GenRobot base recording {GENROBOT} (NAS)")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device (NVDEC)")
    with rr.server.Server(datasets={"genrobot": [GENROBOT]}) as server:
        dataset = server.client().get_dataset("genrobot")
        segment: str = dataset.segment_ids()[0]
        for camera in range(6):
            entity: str = f"/world/rig_00/cam_{camera:02d}/pinhole/video"
            columns: list[str] = [f"{entity}:VideoStream:sample", f"{entity}:VideoStream:is_keyframe"]
            table = dataset.filter_segments(segment).filter_contents([entity]).reader(index="video_time").select(*columns).to_arrow_table()
            samples: list[bytes] = [bytes(cell[0]) for cell in table.column(0).to_pylist()]
            keyframes: list[int] = [row for row, flag in enumerate(table.column(1).to_pylist()) if flag and flag[0]]
            stream = probe_stream("h264", *[samples[start] for start in keyframes[:8]])
            assert (stream.color_space, stream.color_range) == ("bt709", "pc")
            checked: set[int] = {index for start in keyframes for index in (start, start + 15) if index < len(samples)}
            nvdec = _decode_checked(VideoPacketDecoder(stream.codec_parameters("h264"), "cuda"), samples, checked, stream)
            cpu = _decode_checked(VideoPacketDecoder(stream.codec_parameters("h264"), "cpu", num_ffmpeg_threads=8), samples, checked, stream)
            assert nvdec.keys() == cpu.keys() == checked
            worst: int = max(int((nvdec[index].cuda().int() - cpu[index].cuda().int()).abs().max()) for index in checked)
            assert worst <= 2, f"{entity}: NVDEC is {worst} levels from the CPU decode"
            second: int = keyframes[1]
            opened = _decode_checked(VideoPacketDecoder(stream.codec_parameters("h264"), "cpu"), samples[second : second + 16], {0, 15}, stream)
            for offset in (0, 15):
                assert int((opened[offset].int() - cpu[second + offset].int()).abs().max()) <= 2, f"{entity}: a CPU window opening at {second}"


def _decode_checked(decoder, samples: list[bytes], checked: set[int], stream) -> dict[int, torch.Tensor]:
    """RGB of the frames at ``checked``, decoding every sample front to back (the other frames are dropped unconverted)."""
    from torchcodec.decoders import Packet

    from simplecv.nvdec_color import rgb_from_frame

    kept: dict[int, torch.Tensor] = {}
    for index, sample in enumerate([*samples, None]):
        frames = decoder.drain() if sample is None else decoder.decode(Packet.from_bytes(sample, pts=index))
        kept.update((frame.pts, rgb_from_frame(frame, stream)) for frame in frames if frame.pts in checked)
    return kept
