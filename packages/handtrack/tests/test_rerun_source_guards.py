from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from handtrack.data.rerun_source import curation_spans, productive_pass


def _labelled_pass(frames: list[dict], valid: set[int]) -> Iterator[list[dict]]:
    """A producer pass as nvdec_producer and stream_cuts run it: every frame decodes, then a frame whose labels (or crops) were
    rejected is dropped; kept frames leave in chunks of two, the last partial chunk in the final flush."""
    kept: list[dict] = []
    for frame in frames:
        if frame["index"] in valid:
            kept.append(frame)
        if len(kept) == 2:
            yield kept
            kept = []
    if kept:
        yield kept


def test_an_endless_pass_whose_decoded_frames_all_lose_their_labels_raises_with_the_dataset_and_its_segments() -> None:
    # The frames decoded (the raw dataloader pass was not empty), but nothing reaches training: an endless producer would re-run
    # such passes forever while the trainer waits.
    frames = [{"index": i} for i in range(5)]
    with pytest.raises(ValueError, match=r"gsi: .*no training sample.*\['a', 'b'\]"):
        list(productive_pass(_labelled_pass(frames, valid=set()), "gsi", ["a", "b"], endless=True))


def test_a_pass_counts_its_final_flush_and_a_finite_pass_may_be_empty() -> None:
    frames = [{"index": i} for i in range(5)]
    assert list(productive_pass(_labelled_pass(frames, valid={4}), "gsi", ["a"], endless=True)) == [[{"index": 4}]]
    assert list(productive_pass(_labelled_pass(frames, valid=set()), "gsi", ["a"], endless=False)) == []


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
