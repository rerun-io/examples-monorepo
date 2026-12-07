"""DepthVideoStream layers: the descriptors rerun-canonical draws, the chunked samples, and the 10-bit NVENC encode."""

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


def test_a_fixed_colormap_range_is_logged_in_codes() -> None:
    from dataforge.depth_video import static_components

    batches = static_components(meter=166.0, color_reference=None, depth_range=(0.0, 666.0))
    assert [(b.component_descriptor().component, b.as_arrow_array().to_pylist()) for b in batches][-1] == ("DepthVideoStream:depth_range", [[0.0, 666.0]])


def test_samples_land_on_both_timelines_in_whole_gop_chunks(tmp_path: Path) -> None:
    from dataforge.depth_video import log_depth_video

    path = tmp_path / "depth.rrd"
    rec = rr.RecordingStream("dataforge_test")
    rec.save(path)
    count = 450
    log_depth_video(
        rec, "/depth", [b"x"] * count, times_ns=np.arange(count, dtype=np.int64) * 33, frame_indices=np.arange(count, dtype=np.int64) + 4,
        meter=511.5, color_reference=None, chunk_frames=200,
    )  # fmt: skip
    rec.disconnect()
    chunks = [b for c in rrc.RrdReader(path).store().stream() if "DepthVideoStream:sample" in (b := c.to_record_batch()).schema.names]
    assert [b.num_rows for b in chunks] == [200, 200, 50]
    rows = [(t, f) for b in chunks for t, f in zip(b.column("video_time").cast("int64").to_pylist(), b.column("frame_index").to_pylist(), strict=True)]
    assert rows[:2] == [(0, 4), (33, 5)] and rows[-1] == (449 * 33, 453)


@pytest.mark.parametrize(
    ("times", "meter", "reference", "message"),
    [([0, 33], 0.0, None, "meter"), ([33, 0], 511.5, None, "decrease"), ([0, 33], 511.5, "", "color_reference")],
)
def test_samples_the_viewer_cannot_draw_are_refused(times: list[int], meter: float, reference: str | None, message: str) -> None:
    from dataforge.depth_video import log_depth_video

    with pytest.raises(ValueError, match=message):
        log_depth_video(
            rr.RecordingStream("dataforge_test"), "/depth", [b"a", b"b"], times_ns=np.array(times, np.int64),
            frame_indices=np.arange(2, dtype=np.int64), meter=meter, color_reference=reference, chunk_frames=200,
        )  # fmt: skip


def join_ivf(samples: list[bytes], height: int, width: int) -> bytes:
    """An IVF stream of ``samples``, for decoding the encoder's output."""
    header: bytes = b"DKIF" + struct.pack("<HH4sHHIIII", 0, 32, b"AV01", width, height, 30, 1, len(samples), 0)
    return header + b"".join(struct.pack("<IQ", len(sample), index) + sample for index, sample in enumerate(samples))


@pytest.mark.integration
def test_nvenc_qp16_keeps_ten_bit_codes_within_a_few_units(nvenc_ffmpeg: Path) -> None:
    import io

    import av

    from dataforge.depth_video import encode_depth_av1

    y, x = np.mgrid[0:240, 0:320]
    codes: UInt16[ndarray, "n h w"] = np.stack([(200 + 2 * x + y + 9 * k) % 1024 for k in range(12)]).astype(np.uint16)
    codes[:, :32, :32] = 0  # a hole
    samples = encode_depth_av1(list(codes), qp=16, gop=10)
    assert len(samples) == len(codes)
    with av.open(io.BytesIO(join_ivf(samples, 240, 320)), mode="r", format="ivf") as container:
        decoded = np.stack([frame.to_ndarray(format="gray10le") for frame in container.decode(video=0)])
    assert decoded.shape == codes.shape
    error = np.abs(decoded.astype(np.int32) - codes.astype(np.int32))
    assert np.median(error) <= 2 and np.percentile(error, 99) <= 16, (np.median(error), np.percentile(error, 99))


def test_codes_beyond_ten_bits_are_refused_before_encoding() -> None:
    from dataforge.depth_video import encode_depth_av1

    with pytest.raises(ValueError, match="1024"):
        encode_depth_av1([np.full((48, 64), 1024, np.uint16)], qp=16, gop=10)
