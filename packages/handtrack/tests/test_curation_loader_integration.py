"""A frozen curation file loads against a re-registered dataset (a restored or rebuilt OSS catalog gives the same recordings a new
dataset id); a segment the dataset does not hold fails with its id. A local server, no GPU."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

rr = pytest.importorskip("rerun", reason="needs rerun-sdk")
pytest.importorskip("rerun.experimental.spans", reason="needs rerun.experimental.spans")


def _recording(path: Path, segment: str, frames: int) -> Path:
    stream = rr.RecordingStream("curation-test", recording_id=segment)
    for frame in range(frames):
        stream.set_time("frame_index", sequence=frame)
        stream.log("/value", rr.Scalars([float(frame)]))
    stream.save(path)
    stream.flush()
    return path


def test_a_curation_written_for_one_registration_loads_against_another_and_a_missing_segment_raises(tmp_path: Path) -> None:
    from rerun.experimental.spans import Curation

    from handtrack.data.rerun_source import load_curation

    first: Path = _recording(tmp_path / "s1.rrd", "s1", 30)
    second: Path = _recording(tmp_path / "s2.rrd", "s2", 20)
    with rr.server.Server(datasets={"a": [first, second], "b": [first, second], "c": [first]}) as server:
        client = server.client()  # a dataset's query fails once its client is collected
        a, b, c = (client.get_dataset(name) for name in ("a", "b", "c"))
        assert a.id != b.id
        path: Path = tmp_path / "a.spans.parquet"
        Curation.from_arrow(a, Curation.from_source(a, index="frame_index").to_arrow()).write_parquet(path)
        with pytest.raises(ValueError, match="identity"):
            Curation.from_parquet(b, path)  # what train.py and detector_eval did
        spans = load_curation(b, path, index="frame_index").to_arrow()
        assert spans.select(["segment_id", "start", "end"]).to_pylist() == Curation.from_parquet(a, path).to_arrow().select(["segment_id", "start", "end"]).to_pylist()
        assert load_curation(a, path, index="frame_index").to_arrow().num_rows == spans.num_rows  # the same registration loads as before
        with pytest.raises(ValueError, match=r"\['s2'\]"):
            load_curation(c, path, index="frame_index")
        with pytest.raises(ValueError, match="video_time"):
            load_curation(b, path, index="video_time")
