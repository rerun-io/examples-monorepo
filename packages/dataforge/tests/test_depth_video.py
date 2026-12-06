"""DepthVideoStream layers: the descriptors rerun-canonical draws, and the 10-bit NVENC encode."""

import struct
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import UInt16
from numpy import ndarray


def test_static_components_use_the_canonical_viewer_descriptors() -> None:
    from dataforge.depth_video import static_components

    batches = static_components(meter=511.5, color_reference="/world/rig_00/cam_00/pinhole/video")
    described = [(b.component_descriptor().component, b.component_descriptor().archetype, b.as_arrow_array().to_pylist()) for b in batches]
    # The names the viewer extension queries (packages/depth-video-viewer/src/archetype.rs).
    assert described == [
        ("DepthVideoStream:codec", "rerun.archetypes.DepthVideoStream", [rr.components.VideoCodec.AV1.value]),
        ("DepthVideoStream:meter", "rerun.archetypes.DepthVideoStream", [511.5]),
        ("DepthVideoStream:color_reference", "rerun.archetypes.DepthVideoStream", ["/world/rig_00/cam_00/pinhole/video"]),
    ]


def test_ivf_frames_split_into_one_sample_each() -> None:
    from dataforge.depth_video import split_ivf

    header = b"DKIF" + bytes(28)
    frames = [b"abc", b"", b"defgh"]
    ivf = header + b"".join(struct.pack("<IQ", len(f), i) + f for i, f in enumerate(frames))
    assert split_ivf(ivf) == frames


def test_samples_land_on_both_timelines(tmp_path: Path) -> None:
    from dataforge.depth_video import log_depth_video

    path = tmp_path / "depth.rrd"
    rec = rr.RecordingStream("dataforge_test")
    rec.save(path)
    log_depth_video(
        rec, "/world/rig_00/cam_00/pinhole/depth", [b"a", b"b"], times_ns=np.array([0, 33_333_333], np.int64),
        frame_indices=np.array([4, 5], np.int64), meter=511.5, color_reference="/world/rig_00/cam_00/pinhole/video", chunk_frames=200,
    )  # fmt: skip
    rec.disconnect()
    rows = [
        (t, f)
        for chunk in rrc.RrdReader(path).store().stream()
        if "DepthVideoStream:sample" in (batch := chunk.to_record_batch()).schema.names
        for t, f in zip(batch.column("video_time").cast("int64").to_pylist(), batch.column("frame_index").to_pylist(), strict=True)
    ]
    assert rows == [(0, 4), (33_333_333, 5)]


@pytest.mark.integration
def test_nvenc_qp16_keeps_ten_bit_codes_within_a_few_units(nvenc_ffmpeg: Path) -> None:
    import io

    import av

    from dataforge.depth_video import encode_depth_av1, join_ivf

    y, x = np.mgrid[0:240, 0:320]
    codes: UInt16[ndarray, "n h w"] = np.stack([(200 + 2 * x + y + 9 * k) % 1024 for k in range(12)]).astype(np.uint16)
    codes[:, :32, :32] = 0  # a hole
    samples = encode_depth_av1(lambda: iter(codes), count=len(codes), width=320, height=240, qp=16, gop=10)
    assert len(samples) == len(codes)
    with av.open(io.BytesIO(join_ivf(samples, 240, 320)), mode="r", format="ivf") as container:
        decoded = np.stack([frame.to_ndarray(format="gray10le") for frame in container.decode(video=0)])
    assert decoded.shape == codes.shape
    error = np.abs(decoded.astype(np.int32) - codes.astype(np.int32))
    assert np.median(error) <= 2 and np.percentile(error, 99) <= 16, (np.median(error), np.percentile(error, 99))


def test_samples_are_chunked_in_whole_gops(tmp_path: Path) -> None:
    from dataforge.depth_video import log_depth_video

    path = tmp_path / "depth.rrd"
    rec = rr.RecordingStream("dataforge_test")
    rec.save(path)
    count = 450
    log_depth_video(
        rec, "/depth", [b"x"] * count, times_ns=np.arange(count, dtype=np.int64), frame_indices=np.arange(count, dtype=np.int64),
        meter=511.5, color_reference=None, chunk_frames=200,
    )  # fmt: skip
    rec.disconnect()
    rows = [c.num_rows for c in rrc.RrdReader(path).store().stream() if "DepthVideoStream:sample" in c.to_record_batch().schema.names]
    assert rows == [200, 200, 50]
