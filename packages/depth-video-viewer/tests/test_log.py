from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc

from depth_video_viewer.encode import LinearCodes, LogCodes
from depth_video_viewer.log import ARCHETYPE, DepthVideoProperties, log_depth_video, static_components


def test_static_components_use_the_viewer_descriptors() -> None:
    props = DepthVideoProperties(LinearCodes(meter=500.0), colormap=rr.components.Colormap.Turbo, depth_range=(0.0, 1000.0), point_fill_ratio=0.5)
    descriptors = [b.component_descriptor() for b in static_components(props)]
    assert [d.component for d in descriptors] == [
        "DepthVideoStream:codec",
        "DepthVideoStream:meter",
        "DepthVideoStream:colormap",
        "DepthVideoStream:depth_range",
        "DepthVideoStream:point_fill_ratio",
    ]
    assert {d.archetype for d in descriptors} == {ARCHETYPE}
    assert descriptors[0].component_type == "rerun.components.VideoCodec"
    defaults = static_components(DepthVideoProperties(LinearCodes(meter=1000.0)))
    assert [b.component_descriptor().component for b in defaults] == ["DepthVideoStream:codec", "DepthVideoStream:meter"]


def test_color_reference_is_an_entity_path_under_the_viewer_descriptor() -> None:
    props = DepthVideoProperties(LinearCodes(meter=1000.0), color_reference="/world/cam/pinhole/video")
    batch = static_components(props)[-1]
    descriptor = batch.component_descriptor()
    assert (descriptor.component, descriptor.archetype, descriptor.component_type) == (
        "DepthVideoStream:color_reference",
        ARCHETYPE,
        "rerun.components.EntityPath",
    )
    assert batch.as_arrow_array().to_pylist() == ["/world/cam/pinhole/video"]


def test_empty_color_reference_is_rejected() -> None:
    rec = rr.RecordingStream("depth_video_viewer_test")
    with pytest.raises(ValueError, match="color_reference must name an entity"):
        log_depth_video("depth", [b"a"], np.array([0], np.int64), DepthVideoProperties(LinearCodes(meter=1000.0), color_reference=""), recording=rec)


def test_sample_count_must_match_timestamps() -> None:
    rec = rr.RecordingStream("depth_video_viewer_test")
    with pytest.raises(ValueError, match="2 samples for 1 timestamps"):
        log_depth_video("depth", [b"a", b"b"], np.array([0], np.int64), DepthVideoProperties(LinearCodes(meter=1000.0)), recording=rec)


def test_decreasing_timestamps_are_rejected() -> None:
    rec = rr.RecordingStream("depth_video_viewer_test")
    props = DepthVideoProperties(LinearCodes(meter=1000.0))
    with pytest.raises(ValueError, match="timestamps decrease"):
        log_depth_video("depth", [b"a", b"b", b"c"], np.array([0, 2, 1], np.int64), props, recording=rec)
    log_depth_video("depth", [b"a", b"b"], np.array([1, 1], np.int64), props, recording=rec)  # equal times keep their order


def test_zero_byte_samples_are_rejected() -> None:
    rec = rr.RecordingStream("depth_video_viewer_test")
    with pytest.raises(ValueError, match="zero-byte sample"):
        log_depth_video("depth", [b"a", b""], np.array([0, 1], np.int64), DepthVideoProperties(LinearCodes(meter=1000.0)), recording=rec)


def test_log_codes_are_written_as_use_log_and_their_range_in_metres() -> None:
    written = {b.component_descriptor().component: b for b in static_components(DepthVideoProperties(LogCodes(depth_min=0.1, depth_max=10.0)))}
    assert set(written) == {f"DepthVideoStream:{f}" for f in ("codec", "use_log", "depth_min", "depth_max")}
    assert written["DepthVideoStream:use_log"].as_arrow_array().to_pylist() == [True]
    assert written["DepthVideoStream:depth_min"].as_arrow_array().to_pylist() == [0.1]  # float64: no rounding on the wire
    assert written["DepthVideoStream:depth_max"].component_descriptor().component_type == "rerun.components.Scalar"


def test_timestamps_survive_an_rrd_round_trip(tmp_path: Path) -> None:
    # Nanosecond timestamps that a float64 in seconds cannot hold exactly.
    times = np.array([1_700_000_000_123_456_789, 1_700_000_000_156_790_123], np.int64)
    path = tmp_path / "times.rrd"
    rec = rr.RecordingStream("depth_video_viewer_test")
    rec.save(path)
    log_depth_video("depth", [b"a", b"b"], times, DepthVideoProperties(LinearCodes(meter=1000.0)), recording=rec)
    rec.disconnect()  # closes the file, footer included
    written = [
        t
        for chunk in rrc.RrdReader(path).store().stream()
        if "DepthVideoStream:sample" in (batch := chunk.to_record_batch()).schema.names
        for t in batch.column("video_time").cast("int64").to_pylist()
    ]
    assert written == times.tolist()
