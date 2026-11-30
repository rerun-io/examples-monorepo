"""The column log writes the rows ``rr.log`` would have written, one chunk per entity per flush."""

from pathlib import Path
from threading import Event

import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc
from fixture_types import RowsReader
from simplecv.catalog_layers import atomic_recording

from slam_rs.columns import ColumnLog
from slam_rs.stage_worker import StageWorker


def test_rejected_column_batch_cannot_replace_a_complete_recording(tmp_path: Path) -> None:
    output: Path = tmp_path / "result.rrd"
    output.write_bytes(b"previous complete layer")

    def invalid_scalars(**_fields: object) -> rr.ComponentColumnList:
        return rr.Scalars.columns(scalars=[1, 2])

    with pytest.raises(ValueError), atomic_recording(output, application_id="test", recording_id="test") as recording:
        log = ColumnLog(recording=recording)
        log.add("/stats/invalid", invalid_scalars, 1, scalars=1)
        worker: StageWorker[ColumnLog] = StageWorker(ColumnLog.flush, capacity=1)
        assert worker.submit(log)
        worker.close()

    assert output.read_bytes() == b"previous complete layer"


def test_a_held_telemetry_writer_drops_new_packets_without_waiting() -> None:
    started, release = Event(), Event()
    written: list[int] = []

    def write(packet: int) -> None:
        started.set()
        assert release.wait(timeout=5)
        written.append(packet)

    worker: StageWorker[int] = StageWorker(write, capacity=1)
    try:
        assert worker.submit(1)
        assert started.wait(timeout=5)
        assert worker.submit(2)
        assert not worker.submit(3)
        assert worker.dropped == 1
    finally:
        release.set()
        worker.close()
    assert written == [1, 2]


def test_held_rows_reach_the_recording_at_their_own_stamps_in_one_chunk_per_entity(tmp_path: Path, read_rows: RowsReader) -> None:
    output: Path = tmp_path / "columns.rrd"
    with rr.RecordingStream("slam-rs-columns-test", recording_id="columns") as recording:
        recording.save(output)
        log: ColumnLog = ColumnLog(recording=recording)
        for step, count in enumerate((3, 0, 2)):
            t_ns: int = 1_000 * (step + 1)
            log.add("/rig", rr.Transform3D.columns, t_ns, translation=np.array([step, 0.0, 0.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0]))
            log.add("/stats/count", rr.Scalars.columns, t_ns, scalars=float(count))
            log.add_batch("/points", rr.Points3D.columns, t_ns, positions=np.full((count, 3), step, dtype=np.float32), colors=np.full(count, 0xFF0000FF, dtype=np.uint32))
        log.add_batch("/strips", rr.LineStrips3D.columns, 4_000, strips=[np.zeros((2, 3)), np.ones((5, 3))])
        log.flush()

    rows = read_rows(output)
    assert [row.t_ns for row in rows["/rig"]] == [1_000, 2_000, 3_000]
    assert [row.values["Transform3D:translation"] for row in rows["/rig"]] == [[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]]
    assert [row.values["Scalars:scalars"] for row in rows["/stats/count"]] == [[3.0], [0.0], [2.0]]
    assert [len(row.values["Points3D:positions"]) for row in rows["/points"]] == [3, 0, 2]
    assert rows["/points"][2].values["Points3D:positions"] == [[2.0, 2.0, 2.0]] * 2
    assert [len(strip) for strip in rows["/strips"][0].values["LineStrips3D:strips"]] == [2, 5]
    chunks: dict[str, int] = {}
    for chunk in rrc.RrdReader(output).stream():
        chunks[chunk.entity_path] = chunks.get(chunk.entity_path, 0) + 1
    assert {entity: chunks[entity] for entity in ("/rig", "/stats/count", "/points", "/strips")} == {"/rig": 1, "/stats/count": 1, "/points": 1, "/strips": 1}


def test_a_flush_forgets_what_it_sent(tmp_path: Path, read_rows: RowsReader) -> None:
    output: Path = tmp_path / "columns.rrd"
    with rr.RecordingStream("slam-rs-columns-test", recording_id="columns") as recording:
        recording.save(output)
        log: ColumnLog = ColumnLog(recording=recording)
        log.add("/stats/a", rr.Scalars.columns, 1_000, scalars=1.0)
        log.flush()
        log.add("/stats/a", rr.Scalars.columns, 2_000, scalars=2.0)
        log.flush()
        log.flush()
    assert [(row.t_ns, row.values["Scalars:scalars"]) for row in read_rows(output)["/stats/a"]] == [(1_000, [1.0]), (2_000, [2.0])]


def test_required_rows_cannot_be_silently_dropped(tmp_path: Path) -> None:
    """A full-detail export with a stalled writer preserves its previous file."""
    output: Path = tmp_path / "required.rrd"
    output.write_bytes(b"previous layer")
    started, release = Event(), Event()

    def write(_packet: int) -> None:
        started.set()
        assert release.wait(timeout=5)

    with pytest.raises(RuntimeError, match="required full-detail telemetry overflow"), atomic_recording(
        output, application_id="test", recording_id="test"
    ):
        worker: StageWorker[int] = StageWorker(write, capacity=1)
        try:
            assert worker.submit(1, required=True)
            assert started.wait(timeout=5)
            assert worker.submit(2, required=True)
            worker.submit(3, required=True)
        finally:
            release.set()
            worker.close()
    assert output.read_bytes() == b"previous layer"
