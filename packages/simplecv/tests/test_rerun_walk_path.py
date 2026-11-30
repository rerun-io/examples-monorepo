"""The walk path every run writer shares: the gradient, the trail's one-row-per-frame rule, the whole path, the endpoints."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from jaxtyping import Float64, Int64
from numpy import ndarray

rr = pytest.importorskip("rerun", reason="rerun-sdk is required by this test module")
import rerun.chunk as rrc  # noqa: E402

from simplecv.rerun_walk_path import (  # noqa: E402
    ENDPOINTS,
    PATH_RADIUS_UI,
    TIMELINE,
    TRAIL,
    TRAJECTORY,
    path_indices,
    segments,
    send_trail,
    send_walk_path,
    trail_row_ends,
    walk_colors,
)

RUN: str = "/world/runs/test"
"""The run every test writes under."""


def _store(tmp_path: Path, times_ns: Int64[ndarray, " n"], positions: Float64[ndarray, "n 3"], color: tuple[int, int, int] | None) -> rrc.ChunkStore:
    target: Path = tmp_path / "walk.rrd"
    with rr.RecordingStream("simplecv-test", recording_id="walk") as recording:
        recording.save(target)
        send_walk_path(RUN, times_ns, positions, color, recording=recording)
    return rrc.ChunkStore.from_chunks(list(rrc.RrdReader(target).stream().collect().stream()))


def _rows(store: rrc.ChunkStore, column: str) -> pa.Table:
    table: pa.Table = store.reader(index=TIMELINE).to_arrow_table().sort_by(TIMELINE)
    return table.select([TIMELINE, column]).drop_null()


def _walk(count: int, period_ns: int = 50_000_000) -> tuple[Int64[ndarray, " n"], Float64[ndarray, "n 3"]]:
    """``count`` poses ``period_ns`` apart (20 Hz by default: slower than any camera, so one trail row per pose)."""
    step: Float64[ndarray, " n"] = np.arange(count, dtype=np.float64)
    return np.arange(count, dtype=np.int64) * period_ns, np.column_stack([step, np.sin(step), np.zeros(count)])


def _trail(tmp_path: Path, times_ns: Int64[ndarray, " n"], positions: Float64[ndarray, "n 3"], frame_times_ns: Int64[ndarray, " f"] | None) -> pa.Table:
    """The trail ``send_trail`` writes in one flat colour: one row per stamp, its strip in column 1."""
    target: Path = tmp_path / "trail.rrd"
    with rr.RecordingStream("simplecv-test", recording_id="trail") as recording:
        recording.save(target)
        send_trail(f"{RUN}/{TRAIL}", times_ns, positions, (10, 20, 30), frame_times_ns=frame_times_ns, recording=recording)
    store = rrc.ChunkStore.from_chunks(list(rrc.RrdReader(target).stream().collect().stream()))
    return _rows(store, f"{RUN}/{TRAIL}:LineStrips3D:strips")


def test_the_walk_gradient_runs_green_through_yellow_to_red() -> None:
    """The one pin of the gradient slam-rs, colsfm and dataforge's layouts share."""
    t_ns: Int64[ndarray, " n"] = np.array([0, 25, 50, 75, 100], dtype=np.int64)
    np.testing.assert_array_equal(walk_colors(t_ns, 0, 100), [[38, 255, 38], [147, 255, 38], [255, 255, 38], [255, 147, 38], [255, 38, 38]])


def test_the_leaf_names_are_dataforge_s() -> None:
    """dataforge's ``schema.trail_path`` / ``trajectory_path`` end in these leaves (dataforge depends on simplecv, not back)."""
    assert (TRAIL, TRAJECTORY, ENDPOINTS, TIMELINE) == ("trail", "trajectory", "endpoints", "video_time")


def test_the_trail_has_one_row_per_pose_the_first_a_zero_length_segment(tmp_path: Path) -> None:
    """One rule for every writer: row ``k`` at ``t_ns[k]`` is the step from pose ``k - 1`` to ``k``, so a cursor window
    over the trail holds as many rows as the pose track; each row takes the gradient at its own pose."""
    times_ns, positions = _walk(6)
    store: rrc.ChunkStore = _store(tmp_path, times_ns, positions, None)
    strips: pa.Table = _rows(store, f"{RUN}/{TRAIL}:LineStrips3D:strips")
    assert strips.column(0).cast(pa.int64()).to_pylist() == times_ns.tolist()
    drawn: list[list[list[float]]] = [row[0] for row in strips.column(1).to_pylist()]
    np.testing.assert_allclose(drawn[0], [positions[0], positions[0]])
    for k in range(1, 6):
        np.testing.assert_allclose(drawn[k], [positions[k - 1], positions[k]])
    colors: list[int] = [row[0] for row in _rows(store, f"{RUN}/{TRAIL}:LineStrips3D:colors").column(1).to_pylist()]
    expected = walk_colors(times_ns, int(times_ns[0]), int(times_ns[-1]))
    assert colors == [(int(r) << 24) | (int(g) << 16) | (int(b) << 8) | 255 for r, g, b in expected]


def test_a_flat_trail_carries_its_colour_and_ui_radius_once_static(tmp_path: Path) -> None:
    times_ns, positions = _walk(4)
    target: Path = tmp_path / "flat.rrd"
    with rr.RecordingStream("simplecv-test", recording_id="flat") as recording:
        recording.save(target)
        send_trail(f"{RUN}/{TRAIL}", times_ns, positions, (10, 20, 30), radius_ui=3.0, recording=recording)
    store = rrc.ChunkStore.from_chunks(list(rrc.RrdReader(target).stream().collect().stream()))
    static: pa.Table = store.reader(index=None).to_arrow_table()
    assert static.column(f"{RUN}/{TRAIL}:LineStrips3D:colors").to_pylist() == [[(10 << 24) | (20 << 16) | (30 << 8) | 255]]
    assert static.column(f"{RUN}/{TRAIL}:LineStrips3D:radii").to_pylist() == [[-3.0]], "a negative radius is ui points"
    assert len(_rows(store, f"{RUN}/{TRAIL}:LineStrips3D:strips")) == 4


def test_the_whole_path_and_the_end_dot_come_once_at_the_last_pose(tmp_path: Path) -> None:
    times_ns, positions = _walk(5)
    store: rrc.ChunkStore = _store(tmp_path, times_ns, positions, (1, 2, 3))
    whole: pa.Table = _rows(store, f"{RUN}/{TRAJECTORY}:LineStrips3D:strips")
    assert whole.column(0).cast(pa.int64()).to_pylist() == [times_ns[-1]]
    np.testing.assert_allclose(np.asarray(whole.column(1).to_pylist()[0]), segments(positions))
    end: pa.Table = _rows(store, f"{RUN}/{ENDPOINTS}/end:Points3D:positions")
    assert end.column(0).cast(pa.int64()).to_pylist() == [times_ns[-1]]
    static: pa.Table = store.reader(index=None).to_arrow_table()
    np.testing.assert_allclose(static.column(f"{RUN}/{ENDPOINTS}/start:Points3D:positions").to_pylist()[0], [positions[0]])
    assert len(static.column(f"{RUN}/{ENDPOINTS}/start_ring:LineStrips3D:strips").to_pylist()[0][0]) == 49


def test_a_path_of_one_pose_writes_nothing(tmp_path: Path) -> None:
    times_ns, positions = _walk(1)
    store: rrc.ChunkStore = _store(tmp_path, times_ns, positions, None)
    assert not any(column.startswith(RUN) for column in store.reader(index=None).to_arrow_table().column_names)


def test_a_fast_trail_has_one_row_per_camera_frame_holding_every_pose_since_the_previous_frame(tmp_path: Path) -> None:
    """A 1 kHz track under 25 fps video: a row per frame, stamped at the frame's last pose, its strip every pose since the
    previous row's last pose; the poses after the last frame close one more row, and the first pose stands alone."""
    times_ns, positions = _walk(1000, period_ns=1_000_000)
    frame_times_ns: Int64[ndarray, " f"] = np.arange(25, dtype=np.int64) * 40_000_000
    trail: pa.Table = _trail(tmp_path, times_ns, positions, frame_times_ns)
    assert trail.column(0).cast(pa.int64()).to_pylist() == [ms * 1_000_000 for ms in [*range(0, 961, 40), 999]]
    drawn: list[Float64[ndarray, "p 3"]] = [np.asarray(row) for (row,) in trail.column(1).to_pylist()]
    np.testing.assert_allclose(drawn[0], positions[[0, 0]])
    np.testing.assert_allclose(drawn[1], positions[0:41], err_msg="poses 1..40 ms, joined to pose 0")
    np.testing.assert_allclose(drawn[25], positions[960:1000], err_msg="poses 961..999 ms after the last frame, joined to 960 ms")


@pytest.mark.parametrize(
    "frame_ms",
    [
        pytest.param([500], id="one frame mid-track"),
        pytest.param([-100, 2_000], id="frames outside the track"),
        pytest.param([0, 1, 2, 3, 300, 301, 999], id="dense, then a long gap"),
        pytest.param(list(range(0, 1000, 7)), id="frames off the pose grid"),
    ],
)
def test_the_trail_rows_together_draw_every_pose_once_in_order(tmp_path: Path, frame_ms: list[int]) -> None:
    """Joined end to end (each row after the first drops the point it shares with the row before), the rows are the track."""
    times_ns, positions = _walk(1000, period_ns=1_000_000)
    trail: pa.Table = _trail(tmp_path, times_ns, positions, np.asarray(frame_ms, dtype=np.int64) * 1_000_000)
    drawn: list[Float64[ndarray, "p 3"]] = [np.asarray(row) for (row,) in trail.column(1).to_pylist()]
    np.testing.assert_allclose(np.concatenate([drawn[0][1:], *(strip[1:] for strip in drawn[1:])]), positions)


def test_one_frame_splits_the_trail_at_it() -> None:
    """A single frame has no rate to compare against, but still groups: the poses up to it, then the poses after it."""
    times_ns, _ = _walk(1000, period_ns=1_000_000)
    assert trail_row_ends(times_ns, np.array([500_000_000], dtype=np.int64)).tolist() == [500, 999]


@pytest.mark.parametrize("frame_times_ns", [pytest.param(None, id="fallback"), pytest.param(np.arange(30, dtype=np.int64) * 33_333_333, id="30 fps video")])
def test_a_trail_a_little_faster_than_the_camera_is_grouped_a_row_per_frame(frame_times_ns: Int64[ndarray, " f"] | None) -> None:
    """40 poses a second under 30 frames a second: a row per frame (31 over the 975 ms: the first pose stands alone on
    the first frame), not a row per pose."""
    times_ns, _ = _walk(40, period_ns=25_000_000)
    assert len(trail_row_ends(times_ns, frame_times_ns)) == 31


def test_an_empty_trail_writes_its_style_and_no_rows(tmp_path: Path) -> None:
    """A track whose every pose was dropped (GSI's dropout filter) still logs, as it did before the per-frame rows."""
    times_ns, positions = _walk(0)
    target: Path = tmp_path / "empty.rrd"
    with rr.RecordingStream("simplecv-test", recording_id="empty") as recording:
        recording.save(target)
        send_trail(f"{RUN}/{TRAIL}", times_ns, positions, (10, 20, 30), recording=recording)
    static: pa.Table = rrc.ChunkStore.from_chunks(list(rrc.RrdReader(target).stream().collect().stream())).reader(index=None).to_arrow_table()
    assert static.column(f"{RUN}/{TRAIL}:LineStrips3D:radii").to_pylist() == [[-PATH_RADIUS_UI]]
    assert f"{RUN}/{TRAIL}:LineStrips3D:strips" not in static.column_names


def test_without_frame_times_a_fast_trail_falls_back_to_thirty_rows_a_second(tmp_path: Path) -> None:
    """No camera to follow: a 1 kHz track over one second gets a row at the last pose of each 1/30 s from its first pose."""
    times_ns, positions = _walk(1000, period_ns=1_000_000)
    trail: pa.Table = _trail(tmp_path, times_ns, positions, None)
    expected_ms: list[int] = [0, 33, 66, 99, 133, 166, 199, 233, 266, 299, 333, 366, 399, 433, 466, 499]
    expected_ms += [533, 566, 599, 633, 666, 699, 733, 766, 799, 833, 866, 899, 933, 966, 999]
    assert trail.column(0).cast(pa.int64()).to_pylist() == [ms * 1_000_000 for ms in expected_ms]


@pytest.mark.parametrize(
    "frame_times_ns",
    [pytest.param(None, id="fallback"), pytest.param(np.arange(300, dtype=np.int64) * 33_366_700 + 16_000_000, id="29.97 fps video, half a frame off")],
)
def test_a_trail_no_faster_than_the_camera_keeps_one_row_per_pose(tmp_path: Path, frame_times_ns: Int64[ndarray, " f"] | None) -> None:
    """A 30 Hz track with a jittery clock (+-3 ms) is already at the camera's rate: grouping it would only merge the odd
    pair of poses that jitter puts in one frame, so its rows stay the per-pose steps they always were."""
    times_ns, positions = _walk(300, period_ns=33_333_333)
    times_ns = times_ns + np.random.default_rng(0).integers(-3_000_000, 3_000_000, size=300)
    trail: pa.Table = _trail(tmp_path, times_ns, positions, frame_times_ns)
    assert trail.column(0).cast(pa.int64()).to_pylist() == times_ns.tolist()
    drawn: list[Float64[ndarray, "p 3"]] = [np.asarray(row) for (row,) in trail.column(1).to_pylist()]
    np.testing.assert_allclose(drawn[0], positions[[0, 0]])
    for k in range(1, 300):
        np.testing.assert_allclose(drawn[k], positions[k - 1 : k + 1])


def test_a_whole_path_no_faster_than_the_camera_keeps_every_pose() -> None:
    """A 20 Hz track under a 30 fps camera (LaMAria's controlled gt): the whole path is the whole track, however long."""
    times_ns, _ = _walk(30_000, period_ns=50_000_000)
    np.testing.assert_array_equal(path_indices(times_ns, np.arange(0, 1_500_000_000_000, 33_333_333, dtype=np.int64)), np.arange(30_000))


def test_a_fast_whole_path_keeps_one_pose_per_camera_frame_and_both_ends() -> None:
    """A 1 kHz track under a 25 fps camera: the first pose, then each frame's last pose; the poses after the last frame
    end at the last pose. Without frame times the same rule runs at 30 frames a second."""
    times_ns, _ = _walk(1000, period_ns=1_000_000)
    frame_times_ns: Int64[ndarray, " f"] = np.arange(25, dtype=np.int64) * 40_000_000
    assert path_indices(times_ns, frame_times_ns).tolist() == [*range(0, 961, 40), 999]
    assert len(path_indices(times_ns, None)) == 31


def test_a_whole_path_keeps_the_last_pose_before_a_gap_and_resumes_within_a_frame() -> None:
    """Two bursts of 1 kHz poses 2 s apart under 25 fps: the path still joins them, from the last pose before the gap
    to the first frame's pose after it, as the full track did."""
    times_ns, _ = _walk(1000, period_ns=1_000_000)
    times_ns[500:] += 2_000_000_000
    kept: list[int] = path_indices(times_ns, np.arange(0, 3_000_000_000, 40_000_000, dtype=np.int64)).tolist()
    assert 499 in kept, "the last pose before the gap"
    after: int = min(k for k in kept if k >= 500)
    assert times_ns[after] - times_ns[500] <= 40_000_000, "the path resumes within one frame of the gap's end"


def test_the_whole_path_and_the_trail_share_the_rule(tmp_path: Path) -> None:
    """``send_walk_path``'s whole path of a 1 kHz track draws the first pose and each row end of its trail, in order."""
    times_ns, positions = _walk(1000, period_ns=1_000_000)
    store: rrc.ChunkStore = _store(tmp_path, times_ns, positions, (1, 2, 3))
    whole: Float64[ndarray, "s 2 3"] = np.asarray(_rows(store, f"{RUN}/{TRAJECTORY}:LineStrips3D:strips").column(1).to_pylist()[0])
    kept: Float64[ndarray, "k 3"] = np.concatenate([whole[:1, 0], whole[:, 1]])
    np.testing.assert_allclose(whole[1:, 0], whole[:-1, 1], err_msg="the segments join end to end")
    np.testing.assert_allclose(kept, positions[path_indices(times_ns, None)])