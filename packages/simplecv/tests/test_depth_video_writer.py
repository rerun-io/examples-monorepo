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
    from simplecv.depth_video import static_components

    batches = static_components(meter=511.5, color_reference="/world/rig_00/cam_00/pinhole/video")
    described = [(b.component_descriptor().component, b.component_descriptor().archetype, b.as_arrow_array().to_pylist()) for b in batches]
    # The names the viewer extension queries (packages/depth-video-viewer/src/archetype.rs).
    assert described == [
        ("DepthVideoStream:codec", "rerun.archetypes.DepthVideoStream", [rr.components.VideoCodec.AV1.value]),
        ("DepthVideoStream:meter", "rerun.archetypes.DepthVideoStream", [511.5]),
        ("DepthVideoStream:color_reference", "rerun.archetypes.DepthVideoStream", ["/world/rig_00/cam_00/pinhole/video"]),
    ]


def test_a_fixed_colormap_range_is_logged_in_codes() -> None:
    from simplecv.depth_video import static_components

    batches = static_components(meter=166.0, color_reference=None, depth_range=(0.0, 666.0))
    assert [(b.component_descriptor().component, b.as_arrow_array().to_pylist()) for b in batches][-1] == ("DepthVideoStream:depth_range", [[0.0, 666.0]])


def test_samples_land_on_both_timelines_in_whole_gop_chunks(tmp_path: Path) -> None:
    from simplecv.depth_video import log_depth_video

    path = tmp_path / "depth.rrd"
    rec = rr.RecordingStream("simplecv_test")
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


def test_a_stream_logged_in_several_calls_logs_its_static_components_once(tmp_path: Path) -> None:
    from simplecv.depth_video import log_depth_video

    path = tmp_path / "depth.rrd"
    rec = rr.RecordingStream("simplecv_test")
    rec.save(path)
    for call in range(3):
        times = np.arange(2, dtype=np.int64) + 10 * call
        log_depth_video(rec, "/depth", [b"x"] * 2, times_ns=times, frame_indices=None, meter=511.5, color_reference=None, chunk_frames=200, with_static=call == 0)
    rec.disconnect()
    static_rows = sum(b.num_rows for c in rrc.RrdReader(path).stream() if c.is_static and "DepthVideoStream:meter" in (b := c.to_record_batch()).schema.names)
    assert static_rows == 1  # the batcher merges static rows into one chunk, so count rows


@pytest.mark.parametrize(
    ("times", "meter", "reference", "message"),
    [([0, 33], 0.0, None, "meter"), ([33, 0], 511.5, None, "decrease"), ([0, 33], 511.5, "", "color_reference")],
)
def test_samples_the_viewer_cannot_draw_are_refused(times: list[int], meter: float, reference: str | None, message: str) -> None:
    from simplecv.depth_video import log_depth_video

    with pytest.raises(ValueError, match=message):
        log_depth_video(
            rr.RecordingStream("simplecv_test"), "/depth", [b"a", b"b"], times_ns=np.array(times, np.int64),
            frame_indices=np.arange(2, dtype=np.int64), meter=meter, color_reference=reference, chunk_frames=200,
        )  # fmt: skip


def join_ivf(samples: list[bytes], height: int, width: int) -> bytes:
    """An IVF stream of ``samples``, for decoding the encoder's output."""
    header: bytes = b"DKIF" + struct.pack("<HH4sHHIIII", 0, 32, b"AV01", width, height, 30, 1, len(samples), 0)
    return header + b"".join(struct.pack("<IQ", len(sample), index) + sample for index, sample in enumerate(samples))


@pytest.mark.integration
def test_nvenc_qp16_keeps_ten_bit_codes_within_a_few_units() -> None:
    import io

    import av

    from simplecv.depth_video import encode_depth_av1
    from simplecv.nvenc import require_av1_nvenc, resolve_ffmpeg

    try:
        require_av1_nvenc(resolve_ffmpeg())
    except (FileNotFoundError, RuntimeError) as error:
        pytest.skip(f"no av1_nvenc ffmpeg: {error}")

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
    from simplecv.depth_video import encode_depth_av1

    with pytest.raises(ValueError, match="1024"):
        encode_depth_av1([np.full((48, 64), 1024, np.uint16)], qp=16, gop=10)


def test_keyframe_markers_follow_the_bitstream_and_frame_index_is_optional(tmp_path: Path) -> None:
    from simplecv.depth_video import log_depth_video
    from simplecv.testing import encode_depth_av1

    codes: UInt16[ndarray, "n h w"] = np.random.default_rng(3).integers(0, 1024, (12, 16, 24), dtype=np.uint16)
    encoded: list[tuple[bytes, bool]] = encode_depth_av1(codes, 5)
    path = tmp_path / "depth.rrd"
    rec = rr.RecordingStream("simplecv_test")
    rec.save(path)
    log_depth_video(
        rec, "/depth", [sample for sample, _ in encoded], times_ns=np.arange(len(encoded), dtype=np.int64) * 33, frame_indices=None,
        meter=166.0, color_reference=None, chunk_frames=10,
    )  # fmt: skip
    rec.disconnect()
    chunks = [b for c in rrc.RrdReader(path).store().stream() if "DepthVideoStream:sample" in (b := c.to_record_batch()).schema.names]
    assert "frame_index" not in chunks[0].schema.names
    markers = [flag for b in chunks for flag in b.column("DepthVideoStream:is_keyframe").flatten().to_pylist()]
    assert markers == [flag for _, flag in encoded] and markers[:6] == [True, False, False, False, False, True]
