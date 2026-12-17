"""Behavior contracts for composable catalog segment reads."""

from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch
from datafusion import DataFrame, Expr, SessionContext
from jaxtyping import UInt8

pytest.importorskip("rerun.catalog", reason="requires the rerun.catalog dependency in this environment")
pytest.importorskip("rerun.experimental.dataloader", reason="requires the rerun.experimental.dataloader dependency in this environment")
pytest.importorskip("torchcodec", reason="requires the torchcodec dependency in this environment")

from rerun.catalog import DatasetEntry
from simplecv.catalog_video_reader import ChunkedVideoDecoder, StreamIndex
from torch import Tensor

from gauss_surf.catalog import SegmentReader


class _CollectedSegmentTable(DataFrame):
    """Minimal catalog segment-table query used by reader tests."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._table: pa.Table = pa.Table.from_pylist(rows)
        self.collect_count: int = 0

        self.query: DataFrame = SessionContext().from_arrow(self._table)
        self.materialized_rows: int = 0

    def filter(self, predicate: Expr) -> "_CollectedSegmentTable":
        self.query = self.query.filter(predicate)
        return self

    def select(self, name: str) -> DataFrame:
        return SessionContext().from_arrow(self._table).select(name)

    def collect(self) -> list[pa.RecordBatch]:
        """Return Arrow batches and record how often the table was read."""
        self.collect_count += 1
        batches: list[pa.RecordBatch] = self.query.collect()
        self.materialized_rows += sum(batch.num_rows for batch in batches)
        return batches


class _Dataset(DatasetEntry):
    """Minimal dataset boundary for segment-row behavior."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        """Create a dataset-entry test double without an SDK backend."""
        self.table: _CollectedSegmentTable = _CollectedSegmentTable(rows)

    def segment_table(self) -> _CollectedSegmentTable:
        """Return the fake segment-table query."""
        return self.table


def _row(orientation: Any = 0, layers: list[str] | None = None) -> dict[str, Any]:
    """Build one segment-table row with catalog-shaped cells."""
    return {
        "rerun_segment_id": "segment-a",
        "rerun_layer_names": layers if layers is not None else ["base", "frame_selection"],
        "property:capture:orientation_quarter_turns_ccw": orientation,
    }


def test_segment_reader_returns_and_caches_the_unique_row() -> None:
    """Repeated reads do not rescan the catalog segment table."""
    dataset: _Dataset = _Dataset([_row()])
    reader: SegmentReader = SegmentReader(dataset, "segment-a")

    assert reader.row()["rerun_segment_id"] == "segment-a"
    assert reader.row()["rerun_segment_id"] == "segment-a"
    assert dataset.table.collect_count == 1


def test_segment_reader_absent_id_exits_cleanly_with_available_ids() -> None:
    """A missing segment is a clean CLI error rather than an index failure."""
    reader: SegmentReader = SegmentReader(_Dataset([_row()]), "missing")

    with pytest.raises(SystemExit, match="available ids: segment-a"):
        reader.row()


def test_segment_reader_rejects_duplicate_segment_rows() -> None:
    """Ambiguous catalog identity is refused before a stage reads data."""
    reader: SegmentReader = SegmentReader(_Dataset([_row(), _row()]), "segment-a")

    with pytest.raises(SystemExit, match="2 rows"):
        reader.row()


def test_segment_reader_reports_missing_upstream_layers() -> None:
    """Layer prerequisites share one clean error path across stages."""
    reader: SegmentReader = SegmentReader(_Dataset([_row(layers=["base"])]), "segment-a")

    with pytest.raises(SystemExit, match=r"missing required layers: \['frame_selection', 'promptda'\]"):
        reader.require_layers(("frame_selection", "promptda"))


@pytest.mark.parametrize("stage_context", ["MoGe normal inference", "ultrawide rectification"])
def test_none_orientation_cell_exits_cleanly_for_both_stage_contexts(stage_context: str) -> None:
    """A catalog ``[None]`` orientation cell never reaches ``int(None)``."""
    reader: SegmentReader = SegmentReader(_Dataset([_row(orientation=[None])]), "segment-a")

    with pytest.raises(SystemExit, match="missing required catalog property"):
        reader.require_zero_orientation(stage_context)


def test_segment_reader_accepts_scalar_and_singleton_zero_orientation() -> None:
    """Both catalog encodings of the supported orientation remain valid."""
    for orientation in (0, [0], np.asarray([0])):
        reader: SegmentReader = SegmentReader(_Dataset([_row(orientation=orientation)]), "segment-a")
        reader.require_zero_orientation("test stage")


def test_segment_reader_rejects_nonzero_orientation_with_stage_context() -> None:
    """Unsupported orientation errors name the stage that imposed the limit."""
    reader: SegmentReader = SegmentReader(_Dataset([_row(orientation=[1])]), "segment-a")

    with pytest.raises(SystemExit, match="test stage supports only zero quarter-turns"):
        reader.require_zero_orientation("test stage")


class _Decoder(ChunkedVideoDecoder):
    """A stream at 10 and 20 ns whose frame ``i`` holds the value ``i``; records the frames asked of it."""

    def __init__(self) -> None:
        self.asked: list[int] = []

    @property
    def index(self) -> StreamIndex:
        times: np.ndarray = np.asarray([10, 20], dtype=np.int64).astype("timedelta64[ns]")
        return StreamIndex(entity="/video/wide", times=times, keyframes=np.ones(2, dtype=bool), codec="h264")

    def get_frame_at(self, index: int) -> UInt8[Tensor, "3 h w"]:
        self.asked.append(index)
        return torch.full((3, 1, 1), index, dtype=torch.uint8)


def _opened(monkeypatch: pytest.MonkeyPatch) -> list[_Decoder]:
    opened: list[_Decoder] = []

    def open_decoders(*_args: Any) -> tuple[ChunkedVideoDecoder, ...]:
        opened.append(_Decoder())
        return (opened[-1],)

    monkeypatch.setattr("gauss_surf.catalog.open_decoders", open_decoders)
    return opened


def test_decode_frames_refuses_timestamp_drift_before_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[_Decoder] = _opened(monkeypatch)
    reader: SegmentReader = SegmentReader(_Dataset([_row()]), "segment-a")
    drifted_n: np.ndarray = np.asarray([10, 21], dtype=np.int64).astype("timedelta64[ns]")

    with pytest.raises(ValueError, match="no exact video-packet match"):
        list(reader.decode_frames("video/wide", drifted_n, device=torch.device("cpu")))
    assert opened[0].asked == []


def test_decode_frames_preserves_requested_timestamp_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _opened(monkeypatch)
    reader: SegmentReader = SegmentReader(_Dataset([_row()]), "segment-a")
    requested_n: np.ndarray = np.asarray([20, 10], dtype=np.int64).astype("timedelta64[ns]")

    frames: list[UInt8[Tensor, "3 h w"]] = list(reader.decode_frames("video/wide", requested_n, device=torch.device("cpu")))

    assert [int(frame[0, 0, 0]) for frame in frames] == [1, 0]


def test_decode_frames_of_no_timestamps_opens_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[_Decoder] = _opened(monkeypatch)
    reader: SegmentReader = SegmentReader(_Dataset([_row()]), "segment-a")

    assert list(reader.decode_frames("video/wide", np.empty(0, dtype="timedelta64[ns]"), device=torch.device("cpu"))) == []
    assert opened == []


def test_segment_reader_materializes_only_the_requested_segment() -> None:
    dataset: _Dataset = _Dataset([_row(), {**_row(), "rerun_segment_id": "segment-b"}])
    reader: SegmentReader = SegmentReader(dataset, "segment-b")

    assert reader.row()["rerun_segment_id"] == "segment-b"
    assert dataset.table.materialized_rows == 1


def test_decode_batches_of_no_timestamps_opens_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[_Decoder] = _opened(monkeypatch)
    reader: SegmentReader = SegmentReader(_Dataset([_row()]), "segment-a")

    assert list(reader.decode_batches("video/wide", np.empty(0, dtype="timedelta64[ns]"), device=torch.device("cpu"), batch_size=8)) == []
    assert opened == []
