import numpy as np
import pyarrow as pa
import pytest

from handtrack.data.rerun_source import curation_spans, nonempty_pass


def test_a_pass_that_yields_no_sample_raises_with_the_dataset_and_its_segments() -> None:
    # An endless producer re-runs passes forever: an empty one must fail, not spin.
    with pytest.raises(ValueError, match=r"gsi: .*no sample.*\['a', 'b'\]"):
        list(nonempty_pass([], "gsi", ["a", "b"]))


def test_a_pass_with_samples_yields_them_all() -> None:
    assert list(nonempty_pass([{"x": 1}, {"x": 2}], "gsi", ["a"])) == [{"x": 1}, {"x": 2}]


def _ranges(rows: list[tuple[str, int, int]]) -> pa.Table:
    return pa.table({"segment_id": [r[0] for r in rows], "start": pa.array([r[1] for r in rows], pa.int64()), "end": pa.array([r[2] for r in rows], pa.int64())})


def test_a_requested_segment_without_frames_fails_instead_of_dropping_out() -> None:
    # A segment with no base layer has no frame_index range, so Curation.from_source leaves it out.
    with pytest.raises(ValueError, match=r"no frame_index range.*\['gone'\]"):
        curation_spans(_ranges([("a", 0, 599)]), ["a", "gone"], np.random.default_rng(0), reach=0)


def test_curation_spans_keep_the_reach_free_and_skip_only_short_segments() -> None:
    spans = curation_spans(_ranges([("a", 0, 599), ("short", 0, 10)]), ["a", "short"], np.random.default_rng(0), reach=20)
    assert set(spans["segment_id"].to_pylist()) == {"a"}, "a segment shorter than the reach keeps no frame"
    assert min(spans["start"].to_pylist()) >= 20
