from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc

from depth_video_viewer.encode import Libaom, LinearCodes, LogCodes, Nvenc
from depth_video_viewer.log import ARCHETYPE, DepthVideoProperties, log_depth_video, static_components


def test_static_components_use_the_viewer_descriptors() -> None:
    props = DepthVideoProperties(
        LinearCodes(meter=500.0), Libaom(), colormap=rr.components.Colormap.Turbo, depth_range=(0.0, 1000.0), point_fill_ratio=0.5
    )
    descriptors = {b.component_descriptor().component: b.component_descriptor() for b in static_components(props)}
    fields = ("codec", "meter", "encoder", "exact", "colormap", "depth_range", "point_fill_ratio")
    assert set(descriptors) == {f"DepthVideoStream:{f}" for f in fields}
    assert {d.archetype for d in descriptors.values()} == {ARCHETYPE}
    assert descriptors["DepthVideoStream:codec"].component_type == "rerun.components.VideoCodec"
    defaults = static_components(DepthVideoProperties(LinearCodes(meter=1000.0), Libaom()))
    assert {b.component_descriptor().component for b in defaults} == {f"DepthVideoStream:{f}" for f in ("codec", "meter", "encoder", "exact")}


def test_sample_count_must_match_timestamps() -> None:
    rec = rr.RecordingStream("depth_video_viewer_test")
    with pytest.raises(ValueError, match="2 samples for 1 timestamps"):
        log_depth_video("depth", [b"a", b"b"], np.array([0], np.int64), DepthVideoProperties(LinearCodes(meter=1000.0), Libaom()), recording=rec)


def test_decreasing_timestamps_are_rejected() -> None:
    rec = rr.RecordingStream("depth_video_viewer_test")
    props = DepthVideoProperties(LinearCodes(meter=1000.0), Libaom())
    with pytest.raises(ValueError, match="timestamps decrease"):
        log_depth_video("depth", [b"a", b"b", b"c"], np.array([0, 2, 1], np.int64), props, recording=rec)
    log_depth_video("depth", [b"a", b"b"], np.array([1, 1], np.int64), props, recording=rec)  # equal times keep their order


def test_zero_byte_samples_are_rejected() -> None:
    rec = rr.RecordingStream("depth_video_viewer_test")
    with pytest.raises(ValueError, match="zero-byte sample"):
        log_depth_video("depth", [b"a", b""], np.array([0, 1], np.int64), DepthVideoProperties(LinearCodes(meter=1000.0), Libaom()), recording=rec)


def test_timestamps_survive_an_rrd_round_trip(tmp_path: Path) -> None:
    # Nanosecond timestamps that a float64 in seconds cannot hold exactly.
    times = np.array([1_700_000_000_123_456_789, 1_700_000_000_156_790_123], np.int64)
    path = tmp_path / "times.rrd"
    rec = rr.RecordingStream("depth_video_viewer_test")
    rec.save(path)
    log_depth_video("depth", [b"a", b"b"], times, DepthVideoProperties(LinearCodes(meter=1000.0), Libaom()), recording=rec)
    rec.disconnect()  # closes the file, footer included
    written = [
        t
        for chunk in rrc.RrdReader(path).store().stream()
        if "DepthVideoStream:sample" in (batch := chunk.to_record_batch()).schema.names
        for t in batch.column("video_time").cast("int64").to_pylist()
    ]
    assert written == times.tolist()


def test_log_codes_are_written_with_lerobots_parameter_names_in_metres() -> None:
    props = DepthVideoProperties(LogCodes(depth_min=0.01, depth_max=10.0, shift=3.5), Libaom(), depth_range=(0.2, 5.0))
    written = {b.component_descriptor().component: b for b in static_components(props)}
    fields = ("codec", "use_log", "depth_min", "depth_max", "shift", "encoder", "exact", "depth_range")
    assert set(written) == {f"DepthVideoStream:{f}" for f in fields}
    assert written["DepthVideoStream:use_log"].as_arrow_array().to_pylist() == [True]
    values = {f: written[f"DepthVideoStream:{f}"].as_arrow_array().to_pylist() for f in ("depth_min", "depth_max", "shift")}
    assert values == {"depth_min": [0.01], "depth_max": [10.0], "shift": [3.5]}  # float64: no rounding on the wire
    assert written["DepthVideoStream:shift"].component_descriptor().component_type == "rerun.components.Scalar"


def test_the_guard_and_the_encoder_are_recorded() -> None:
    props = DepthVideoProperties(LogCodes(guard=24), encoder=Nvenc(qp=2))
    written = {b.component_descriptor().component: b.as_arrow_array().to_pylist() for b in static_components(props)}
    assert written["DepthVideoStream:guard"] == [24.0]
    assert written["DepthVideoStream:exact"] == [False]
    assert written["DepthVideoStream:encoder"] == ["av1_nvenc constqp 2 preset p4 (p010le, lossy)"]
    lossless = {
        b.component_descriptor().component: b.as_arrow_array().to_pylist()
        for b in static_components(DepthVideoProperties(LinearCodes(500.0), encoder=Libaom()))
    }
    assert lossless["DepthVideoStream:exact"] == [True]
    assert "DepthVideoStream:guard" not in lossless


def test_a_lossy_encoder_needs_a_guard() -> None:
    with pytest.raises(ValueError, match="guard"):
        DepthVideoProperties(LogCodes(), encoder=Nvenc())
    DepthVideoProperties(LogCodes(), encoder=Libaom())  # lossless: holes stay code 0


@pytest.mark.parametrize("meter", [0.0, -1.0, float("nan"), float("inf")])
def test_linear_meter_must_be_finite_and_positive(meter: float) -> None:
    with pytest.raises(ValueError, match="meter"):
        LinearCodes(meter=meter)
