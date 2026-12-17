"""DepthVideoStream depth read back exactly: the 10-bit codes of the luma plane, as codes or metres."""

from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
from jaxtyping import Float32, Int64, UInt16
from numpy import ndarray
from rerun.catalog import DatasetSelection

from simplecv.depth_video import (
    DEFAULT_METER,
    DepthVideo,
    codes_from_millimetres,
    depth_codes_at,
    depth_meters,
    described,
    iter_depth_codes,
    log_depth_video,
    luma_codes,
    millimetres_per_code,
    read_catalog_depth_meters,
    read_catalog_depth_video,
    read_depth_video,
)
from simplecv.testing import encode_depth_av1

GOP: int = 10


def _codes(frames: int = 25, height: int = 48, width: int = 64) -> UInt16[ndarray, "n h w"]:
    """Every code from 0 (no depth) to 1023, a different picture each frame."""
    codes: UInt16[ndarray, "n h w"] = np.random.default_rng(3).integers(0, 1024, (frames, height, width), dtype=np.uint16)
    codes[:, 0, :4] = [0, 1, 1022, 1023]
    return codes


@pytest.mark.parametrize("pix_fmt", ["yuv420p10le", "gray10le"])
def test_a_whole_stream_decodes_to_the_codes_written(pix_fmt: str) -> None:
    codes: UInt16[ndarray, "n h w"] = _codes()
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(codes, GOP, pix_fmt=pix_fmt)]

    decoded: UInt16[ndarray, "n h w"] = np.stack(list(iter_depth_codes(samples)))

    np.testing.assert_array_equal(decoded, codes)


def test_metres_are_codes_over_meter_and_no_depth_stays_zero() -> None:
    codes: UInt16[ndarray, "1 2 2"] = np.array([[[0, 6], [500, 1023]]], dtype=np.uint16)

    metres: Float32[ndarray, "1 2 2"] = depth_meters(codes, meter=1000.0 / 6.0)

    np.testing.assert_allclose(metres, [[[0.0, 0.036], [3.0, 6.138]]], rtol=1e-6)


def _write_depth_rrd(
    path: Path,
    entity: str,
    samples: list[bytes],
    times_ns: Int64[ndarray, "n"],
    meter: float | None,
    frame_indices: Int64[ndarray, "n"] | None = None,
) -> None:
    """The descriptors dataforge's ``log_depth_video`` writes, in two chunks logged out of time order."""

    def described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
        return batch.described(
            rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype="rerun.archetypes.DepthVideoStream", component_type=batch.component_type())
        )

    with rr.RecordingStream("depth-video-test", recording_id="depth") as rec:
        rec.save(path)
        static: list[rr.DescribedComponentBatch] = [described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]), "codec")]
        if meter is not None:
            static.append(described(rr.components.DepthMeterBatch([meter]), "meter"))
        rec.log(entity, static, static=True)
        half: int = len(samples) // 2
        for rows in (slice(half, None), slice(0, half)):
            indexes: list[rr.TimeColumn] = [rr.TimeColumn("video_time", duration=times_ns[rows].astype("timedelta64[ns]"))]
            if frame_indices is not None:
                indexes.append(rr.TimeColumn("frame_index", sequence=frame_indices[rows]))
            rec.send_columns(
                entity,
                indexes=indexes,
                columns=[described(rr.components.VideoSampleBatch(samples[rows]), "sample").partition()],
            )


def test_an_rrd_stream_reads_back_in_time_order_with_its_meter_and_frame_indices(tmp_path: Path) -> None:
    codes: UInt16[ndarray, "n h w"] = _codes()
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(codes, GOP)]
    times_ns: Int64[ndarray, "n"] = 1_000_000 + 16_666_667 * np.arange(len(samples), dtype=np.int64)
    frame_indices: Int64[ndarray, "n"] = 40 + 2 * np.arange(len(samples), dtype=np.int64)
    path: Path = tmp_path / "depth.rrd"
    _write_depth_rrd(path, "/world/cam/depth", samples, times_ns, meter=1000.0 / 6.0, frame_indices=frame_indices)

    video: DepthVideo = read_depth_video(path, "/world/cam/depth")

    np.testing.assert_array_equal(video.times_ns, times_ns)
    assert video.frame_indices is not None
    np.testing.assert_array_equal(video.frame_indices, frame_indices)
    assert video.meter == pytest.approx(1000.0 / 6.0)
    np.testing.assert_array_equal(np.stack(list(iter_depth_codes(video.samples))), codes)


@pytest.mark.integration
def test_a_stream_written_at_a_non_millimetre_meter_reads_back_in_metres_through_the_catalog(tmp_path: Path) -> None:
    """catches: a reader that scales codes by a hard-coded step instead of the stream's meter, a writer whose codes and
    logged meter disagree, or the float32-stored 1000/6 meter not read back as 6 mm per code."""
    meter: float = 1000.0 / 6.0
    depth_mm: UInt16[ndarray, "n h w"] = np.random.default_rng(5).integers(0, 6000, (12, 48, 64), dtype=np.uint16)
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(codes_from_millimetres(depth_mm, meter), GOP)]
    times_ns: Int64[ndarray, "n"] = 1_000_000 + 16_666_667 * np.arange(len(samples), dtype=np.int64)
    path: Path = tmp_path / "depth.rrd"
    with rr.RecordingStream("depth-video-test", recording_id="depth") as recording:
        recording.save(path)
        log_depth_video(recording, "/world/cam/depth", samples, times_ns=times_ns, frame_indices=None, meter=meter, color_reference=None, chunk_frames=5)

    with rr.server.Server(datasets={"depth": [path]}) as server:
        video: DepthVideo = read_catalog_depth_video(server.client().get_dataset("depth").filter_segments("depth"), "world/cam/depth")

    np.testing.assert_array_equal(video.times_ns, times_ns)
    metres: Float32[ndarray, "n h w"] = depth_meters(np.stack(list(iter_depth_codes(video.samples))), video.meter)
    np.testing.assert_allclose(metres, depth_mm / 1000.0, atol=0.003 + 1e-6)  # half a 6 mm code (lossless encode)
    assert millimetres_per_code(video.meter) == 6


def _write_depth_rrd_without_statics(path: Path, entity: str, temporal_meter: float) -> None:
    """A stream whose codec and meter are logged per sample (temporal), with nothing static on the entity."""
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(_codes(frames=3), GOP)]
    with rr.RecordingStream("depth-video-test", recording_id="depth") as rec:
        rec.save(path)
        rec.send_columns(
            entity,
            indexes=[rr.TimeColumn("video_time", duration=np.arange(3, dtype=np.int64).astype("timedelta64[ns]"))],
            columns=[
                described(rr.components.VideoSampleBatch(samples), "sample").partition(),
                described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1] * 3), "codec").partition(),
                described(rr.components.DepthMeterBatch([temporal_meter] * 3), "meter").partition(),
            ],
        )


@pytest.mark.integration
def test_the_catalog_reader_takes_only_the_static_meter_as_the_rrd_reader_does(tmp_path: Path) -> None:
    """catches: the catalog reader taking its scale from a temporal meter row, so it reads another depth than
    read_depth_video and the dataloader path (both static only) for the same stream."""
    path: Path = tmp_path / "depth.rrd"
    _write_depth_rrd_without_statics(path, "/world/cam/depth", temporal_meter=250.0)

    with rr.server.Server(datasets={"depth": [path]}) as server:
        video: DepthVideo = read_catalog_depth_video(server.client().get_dataset("depth").filter_segments("depth"), "world/cam/depth")

    assert video.meter == read_depth_video(path, "/world/cam/depth").meter == DEFAULT_METER


@pytest.mark.integration
def test_a_segment_whose_stream_has_no_static_rows_gets_the_default_meter(tmp_path: Path) -> None:
    """catches: read_catalog_depth_meters leaving out a segment whose stream logs nothing static, so the dataloader
    path fails on a missing key instead of decoding at the viewer's default 1000 codes per metre."""
    path: Path = tmp_path / "depth.rrd"
    _write_depth_rrd_without_statics(path, "/world/cam/depth", temporal_meter=250.0)

    with rr.server.Server(datasets={"depth": [path]}) as server:
        dataset = server.client().get_dataset("depth")
        meters: dict[str, float] = read_catalog_depth_meters(dataset.filter_segments("depth"), "world/cam/depth", ["depth"])

    assert meters == {"depth": DEFAULT_METER}


def test_a_stream_without_meter_takes_the_viewer_default_of_millimetre_codes(tmp_path: Path) -> None:
    codes: UInt16[ndarray, "n h w"] = _codes(frames=3)
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(codes, GOP)]
    path: Path = tmp_path / "depth.rrd"
    _write_depth_rrd(path, "depth", samples, np.arange(3, dtype=np.int64), meter=None)

    video: DepthVideo = read_depth_video(path, "/depth")
    assert video.meter == 1000.0 and video.frame_indices is None


def test_an_entity_without_depth_video_is_an_error(tmp_path: Path) -> None:
    path: Path = tmp_path / "depth.rrd"
    _write_depth_rrd(path, "/depth", [sample for sample, _ in encode_depth_av1(_codes(frames=2), GOP)], np.arange(2, dtype=np.int64), meter=None)

    with pytest.raises(ValueError, match="/elsewhere"):
        read_depth_video(path, "/elsewhere")


def test_an_eight_bit_frame_is_not_depth() -> None:
    with pytest.raises(ValueError, match="10-bit"):
        luma_codes(av.VideoFrame(64, 48, "yuv420p"))


def test_latest_at_codes_for_query_times_between_and_on_samples() -> None:
    codes: UInt16[ndarray, "n h w"] = _codes(frames=15)
    samples: list[bytes] = [sample for sample, _ in encode_depth_av1(codes, GOP)]
    times_ns: Int64[ndarray, "n"] = 100 * np.arange(15, dtype=np.int64)

    picked: UInt16[ndarray, "q h w"] = depth_codes_at(samples, times_ns, np.array([1250, 0, 399, 1250], dtype=np.int64))

    np.testing.assert_array_equal(picked, codes[[12, 0, 3, 12]])
    with pytest.raises(ValueError, match="precedes"):
        depth_codes_at(samples, times_ns + 10, np.array([5], dtype=np.int64))


def test_latest_at_fails_when_the_decoder_yields_fewer_frames_than_a_query_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    """One decoded picture for two samples: the second query has no frame, never uninitialised memory."""
    import simplecv.depth_video as depth_video

    monkeypatch.setattr(depth_video, "iter_depth_codes", lambda samples, *, threads=1: iter([np.ones((2, 3), np.uint16)]))
    with pytest.raises(ValueError, match="decoded 1 of the 2 frames"):
        depth_codes_at([b"a", b"b"], np.array([0, 100], np.int64), np.array([0, 100], np.int64))


def test_latest_at_forwards_threads_and_rejects_short_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-threaded latest-at forwards ``threads`` to ``decode_on_cpu`` and still rejects short decodes."""
    import simplecv.depth_video as depth_video

    seen_threads: list[int] = []
    frame = av.VideoFrame(4, 4, "gray10le")

    def fake_decode(samples: object, codec: str, *, threads: int = 1) -> object:
        assert codec == "av1"
        seen_threads.append(threads)
        return iter([frame])

    monkeypatch.setattr(depth_video, "decode_on_cpu", fake_decode)
    out: UInt16[ndarray, "q h w"] = depth_codes_at([b"a"], np.array([0], np.int64), np.array([0], np.int64), threads=6)
    assert out.shape == (1, 4, 4)
    assert seen_threads == [6]

    with pytest.raises(ValueError, match="decoded 1 of the 2 frames"):
        depth_codes_at([b"a", b"b"], np.array([0, 100], np.int64), np.array([0, 100], np.int64), threads=6)
    assert seen_threads == [6, 6]


def test_latest_at_refuses_samples_and_times_of_different_lengths() -> None:
    with pytest.raises(ValueError, match="2 samples for 3 timestamps"):
        depth_codes_at([b"a", b"b"], np.array([0, 100, 200], np.int64), np.array([0], np.int64))


@pytest.mark.parametrize("field", ["codec", "use_log", "shift"])
def test_file_refuses_non_linear_av1_streams(tmp_path: Path, field: str) -> None:
    """Defaulting a log or zero-shift stream to millimetres changes depths, and H265 cannot decode as AV1."""
    path: Path = tmp_path / "mapped.rrd"
    components: dict[str, rr.ComponentBatchMixin] = {
        "codec": rr.components.VideoCodecBatch([rr.components.VideoCodec.H265]),
        "use_log": rr.components.BoolBatch([True]),
        "shift": rr.components.ScalarBatch([0.0]),
    }
    with rr.RecordingStream("mapped") as rec:
        rec.save(path)
        rec.log("/d", [described(components[field], field)], static=True)
        rec.send_columns(
            "/d",
            indexes=[rr.TimeColumn("video_time", sequence=[0])],
            columns=[described(rr.components.VideoSampleBatch([b"a"]), "sample").partition()],
        )
    with pytest.raises(ValueError, match=r"/d.*linear AV1"):
        read_depth_video(path, "/d")


def _catalog_segment(statics: pa.Table) -> DatasetSelection:
    samples: pa.Table = pa.table({"video_time": [0], "/d:DepthVideoStream:sample": pa.array([[[1]]], type=pa.list_(pa.list_(pa.uint8())))})
    selection = Mock(spec=DatasetSelection)

    def reader(*, index: str | None) -> Mock:
        table: pa.Table = statics if index is None else samples
        result = Mock()
        result.schema.return_value = table.schema
        result.select.side_effect = lambda *names: Mock(to_arrow_table=lambda: table.select(names))
        return result

    selection.filter_contents.return_value.reader.side_effect = reader
    return selection


@pytest.mark.parametrize(("field", "value"), [("codec", rr.components.VideoCodec.H265.value), ("use_log", True), ("shift", 0.0)])
def test_catalog_refuses_unsupported_depth(field: str, value: int | bool | float) -> None:
    """Both catalog readers must reject unsupported mappings even when no meter column exists."""
    segment: DatasetSelection = _catalog_segment(pa.table({"rerun_segment_id": ["bad"], f"/d:DepthVideoStream:{field}": [[value]]}))
    with pytest.raises(ValueError, match=r"bad.*/d.*linear AV1"):
        read_catalog_depth_video(segment, "/d")
    with pytest.raises(ValueError, match=r"bad.*/d.*linear AV1"):
        read_catalog_depth_meters(segment, "/d", ["bad"])


def test_catalog_preserves_legacy_scale() -> None:
    """Missing meter on a linear stream must still mean millimetres."""
    segment: DatasetSelection = _catalog_segment(pa.table({"rerun_segment_id": ["old"], "/d:DepthVideoStream:use_log": [[False]]}))
    assert read_catalog_depth_video(segment, "/d").meter == DEFAULT_METER
    assert read_catalog_depth_meters(segment, "/d", ["old"]) == {"old": DEFAULT_METER}


def test_catalog_checks_only_requested_segments() -> None:
    """A zero shift on a neighbouring segment must neither poison a linear stream nor escape validation."""
    selection: DatasetSelection = _catalog_segment(
        pa.table({"rerun_segment_id": ["linear", "mapped"], "/d:DepthVideoStream:meter": [[500.0], None], "/d:DepthVideoStream:shift": [None, [0.0]]})
    )
    assert read_catalog_depth_meters(selection, "/d", ["linear"]) == {"linear": 500.0}
    with pytest.raises(ValueError, match=r"mapped.*/d.*shift"):
        read_catalog_depth_meters(selection, "/d", ["linear", "mapped"])


def test_encode_depth_batches_keeps_order_and_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug: the double-buffered encode yields a batch twice, drops the last one, or pairs samples with another batch's rows,
    so depth frames land on the wrong video_time."""
    import simplecv.depth_video as depth_video

    def fake_encode(codes: list[UInt16[ndarray, "h w"]], **_: object) -> list[bytes]:
        return [bytes([int(frame[0, 0])]) for frame in codes]

    monkeypatch.setattr(depth_video, "encode_depth_av1", fake_encode)
    frames: list[UInt16[ndarray, "h w"]] = [np.full((2, 2), index, dtype=np.uint16) for index in range(7)]
    batches = (frames[start : start + 3] for start in range(0, 7, 3))
    got = list(depth_video.encode_depth_batches(batches))
    assert [rows for rows, _ in got] == [slice(0, 3), slice(3, 6), slice(6, 7)]
    assert [sample for _, samples in got for sample in samples] == [bytes([index]) for index in range(7)]
