"""The multi-view people app without a GPU: progress, Stop per page, hiding, saving, registering."""

import dataclasses
import fcntl
import os
import socket
import time
from collections.abc import Generator
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
import rerun as rr
from gradio_rerun import Rerun
from rerun.chunk import RrdReader
from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png

from posekit.multiview_people import app, gpu_queue, layer
from posekit.multiview_people.clip import ClipSource, PeopleClip
from posekit.multiview_people.second_look import Doubt


class QuickRun:
    """Stands for the segmentation: logs a point, then ends, holds until it is stopped, or fails."""

    def __init__(self, clip: PeopleClip, hold: bool = False, error: Exception | None = None) -> None:
        self.clip, self.hold, self.error = clip, hold, error
        self.seen: list[app.RunRequest] = []

    def __call__(self, request: app.RunRequest, _config: object, recording: rr.RecordingStream, say) -> PeopleClip:
        self.seen.append(request)
        recording.log("world", rr.Points3D([[0.0, 0.0, 0.0]]))
        say("Frame 1 of 2")
        time.sleep(0.05)
        if self.error is not None:
            raise self.error
        while self.hold:
            say("Frame 1 of 2")
            time.sleep(0.01)
        return self.clip


class _Camera:
    name = "rig_01/cam_00"


@pytest.fixture
def clip() -> PeopleClip:
    """Two frames of one camera with person_00 and person_01."""
    image = np.zeros((8, 8), np.uint8)
    image[:, :3], image[:, 5:] = 1, 2
    source: ClipSource = ClipSource.__new__(ClipSource)
    source.segment, source.cameras = "clip", [_Camera()]  # type: ignore[list-item]
    source.clocks = {"video_time": (type("Stream", (), {"times": np.arange(2) * np.timedelta64(33, "ms")})(),)}  # type: ignore[dict-item]
    people = {i: layer.PersonRecord(person=i, frames=2, cameras=("rig_01/cam_00",), confidence=0.9) for i in (0, 1)}
    return PeopleClip(source, range(2), [[encode_segmentation_png(image)] * 2], {}, people, np.tile(np.arange(256, dtype=np.uint8), (1, 2, 1)))


def page(name: str) -> gr.Request:
    """The request of one open page."""
    return gr.Request(session_hash=name)


def start(monkeypatch: pytest.MonkeyPatch, quick: QuickRun, name: str = "mine") -> Generator[app.RunYield, None, None]:
    monkeypatch.setattr(app, "segment_live", quick)
    monkeypatch.setattr(app, "PUMP_SECONDS", 0.02)
    return app.run_app("rerun+http://nowhere:1", "data", "clip", ["rig_01/cam_00"], None, app.Config(), page(name))


def slot_is_free() -> bool:
    free: bool = app.SLOT.lock.acquire(timeout=5.0)
    if free:
        app.SLOT.lock.release()
    return free


def test_a_run_shows_progress_and_offers_the_people(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip) -> None:
    quick = QuickRun(clip)
    clip.timing.total = 1.0
    *progress, done = list(start(monkeypatch, quick))
    assert quick.seen == [app.RunRequest("rerun+http://nowhere:1", "data", "clip", ("rig_01/cam_00",))]
    assert any(str(step[1]).startswith("Frame 1 of 2") for step in progress)
    assert any(step[0] for step in [*progress, done])
    assert str(done[1]).startswith("Done in") and done[3].clip is clip
    assert done[4]["value"] == [0, 1]
    assert slot_is_free()


def test_a_doubtful_person_is_marked_but_stays_ticked(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip) -> None:
    clip.people[1] = dataclasses.replace(clip.people[1], doubtful=True)
    done = list(start(monkeypatch, QuickRun(clip)))[-1]
    assert done[4]["value"] == [0, 1]  # losing a real person is worse than a mask too many
    assert [("maybe not a person" in line, i) for line, i in done[4]["choices"]] == [(False, 0), (True, 1)]


def test_a_run_without_a_segment_asks_for_one() -> None:
    (step,) = list(app.run_app("url", "data", None, [], None, app.Config(), page("mine")))
    assert "Choose" in str(step[1])


def test_a_failed_run_says_why_and_frees_the_slot(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip) -> None:
    steps = list(start(monkeypatch, QuickRun(clip, error=ValueError("the videos are not synchronized"))))
    assert steps[-1][1] == "Failed: the videos are not synchronized"
    assert slot_is_free()


def test_stop_ends_only_the_runs_of_its_page(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip) -> None:
    quick = QuickRun(clip, hold=True)
    running, waiting = start(monkeypatch, quick, "first"), start(monkeypatch, quick, "second")
    next(running)
    assert str(next(waiting)[1]).startswith("Waiting")
    app.request_stop(page("second"))
    assert list(waiting)[-1][1] == "Stopped."
    assert not str(next(running)[1]).startswith("Stop")
    app.request_stop(page("first"))
    assert str(list(running)[-1][1]).startswith("Stopped after")
    assert slot_is_free() and app.SLOT.stops == set()


def test_a_run_waits_for_the_gpu_and_frees_it_at_its_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: PeopleClip) -> None:
    lock: Path = tmp_path / "gpu.lock"
    other: int = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(other, fcntl.LOCK_EX)
    quick = QuickRun(clip)
    monkeypatch.setattr(app, "segment_live", quick)
    steps = app.run_app("rerun+http://nowhere:1", "data", "clip", ["rig_01/cam_00"], None, app.Config(gpu_lock=lock), page("mine"))
    waiting: list[str] = [str(next(steps)[1]) for _ in range(5)]
    assert "Waiting for the GPU: 1 job ahead" in waiting[-1] and not quick.seen
    os.close(other)
    assert str(list(steps)[-1][1]).startswith("Done")
    mine: int = os.open(lock, os.O_RDWR)
    fcntl.flock(mine, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.close(mine)


def test_the_page_counts_the_jobs_ahead_of_it(tmp_path: Path) -> None:
    file = os.stat(tmp_path)
    name = f"{os.major(file.st_dev):02x}:{os.minor(file.st_dev):02x}:{file.st_ino}"
    locks = f"""60: FLOCK  ADVISORY  WRITE 7 00:99:1 0 EOF
61: FLOCK  ADVISORY  WRITE 100 {name} 0 EOF
61: -> FLOCK  ADVISORY  WRITE 200 {name} 0 EOF
61:  -> FLOCK  ADVISORY  WRITE 300 {name} 0 EOF
"""
    assert gpu_queue.jobs_ahead(locks, file, 300) == 2
    assert gpu_queue.jobs_ahead(locks, file, 7) is None


def test_stop_leaves_the_queue_for_the_gpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: PeopleClip) -> None:
    lock: Path = tmp_path / "gpu.lock"
    other: int = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(other, fcntl.LOCK_EX)
    quick = QuickRun(clip)
    monkeypatch.setattr(app, "segment_live", quick)
    steps = app.run_app("rerun+http://nowhere:1", "data", "clip", ["rig_01/cam_00"], None, app.Config(gpu_lock=lock), page("mine"))
    next(steps)
    app.request_stop(page("mine"))
    assert str(list(steps)[-1][1]).startswith("Stopped after") and not quick.seen
    os.close(other)
    assert slot_is_free()


def test_unused_models_leave_the_gpu_but_not_during_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app.SLOT, "tracker", app.RigPeopleTracker.__new__(app.RigPeopleTracker))
    with app.SLOT.lock:
        app.unload_when_idle(0.0)
        time.sleep(0.1)
        assert app.SLOT.tracker is not None  # the timer fired while the run was still there, and waits
    deadline: float = time.monotonic() + 5.0
    while app.SLOT.tracker is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert app.SLOT.tracker is None


def test_hidden_people_are_not_saved_and_nothing_registers_before_save(tmp_path: Path, clip: PeopleClip) -> None:
    result = app.PageResult(clip, "rerun+http://nowhere:1", "data", "recording")
    assert app.register_saved(result) == "Save the layer first."
    ((sent, result, line),) = list(app.show_people([1], result))
    assert sent and "1 of 2" in line
    config = app.Config(output_dir=tmp_path)
    saved = app.save_layer([1], result, config)[0].saved
    assert saved.parent == tmp_path / "data" and saved.name.startswith("clip__")
    with rr.server.Server(datasets={"d": [str(saved)]}) as server:
        client = server.client()  # the reader needs it alive
        table = client.get_dataset("d").reader(index="video_time").to_arrow_table()
        cells = table.column(f"{layer.segmentation_entity('rig_01/cam_00')}:EncodedSegmentationImage:blob").to_pylist()
    assert [np.unique(decode_segmentation_png(bytes(cell[0]))).tolist() for cell in cells] == [[0, 2], [0, 2]]
    list(app.show_people([0, 1], result))
    assert app.register_saved(result) == "Save the layer first."  # the file no longer matches the page


def test_register_goes_to_a_catalog_only_through_the_button(tmp_path: Path, clip: PeopleClip) -> None:
    base: Path = tmp_path / "base.rrd"
    with rr.RecordingStream("base", recording_id="clip") as recording:
        recording.save(base)
        recording.set_time("video_time", duration=0.0)
        recording.log("world", rr.Points3D([[0.0, 0.0, 0.0]]))
    with rr.server.Server(datasets={"data": [str(base)]}) as server:
        result = app.PageResult(clip, server.url(), "data", "recording")
        result = app.save_layer([0, 1], result, app.Config(output_dir=tmp_path / "out"))[0]
        client = server.client()
        columns = client.get_dataset("data").schema().component_columns()
        assert not any("multiview_people" in c.entity_path for c in columns)
        assert app.register_saved(result).startswith("Registered")
        columns = client.get_dataset("data").schema().component_columns()
        assert any(c.entity_path == layer.segmentation_entity("rig_01/cam_00") for c in columns)


def test_a_run_with_fewer_cameras_does_not_replace_the_masks_of_the_others(tmp_path: Path, clip: PeopleClip) -> None:
    """The catalog has masks of two cameras. A quick run over one of them may be saved, but not registered over both."""
    base: Path = tmp_path / "base.rrd"
    with rr.RecordingStream("base", recording_id="clip") as recording:
        recording.save(base)
        for camera in ("rig_01/cam_00", "rig_02/cam_00"):
            layer.log_id_images(recording, camera, clip.images[0][:1], [rr.TimeColumn("video_time", duration=[0.0])])
    with rr.server.Server(datasets={"data": [str(base)]}) as server:
        result = app.save_layer([0, 1], app.PageResult(clip, server.url(), "data", "recording"), app.Config(output_dir=tmp_path / "out"))[0]
        line: str = app.register_saved(result)
        assert line.startswith("Not registered") and "rig_02/cam_00" in line
        client = server.client()
        assert "people_masks" not in str(client.get_dataset("data").segment_table().to_arrow_table().column("rerun_layer_names").to_pylist())


def test_the_pickers_say_loading_then_what_is_there(tmp_path: Path) -> None:
    """A dataset whose cameras have no video: the page says so as soon as the segment is chosen."""
    base: Path = tmp_path / "base.rrd"
    with rr.RecordingStream("base", recording_id="clip") as recording:
        recording.save(base)
        recording.log("world/rig_01/cam_00", rr.Transform3D(translation=[0.0, 0.0, 0.0]), static=True)
        recording.log("world/rig_01/cam_00/pinhole", rr.Pinhole(focal_length=100.0, width=64, height=48), static=True)
    with rr.server.Server(datasets={"data": [str(base)]}) as server:
        loading, done = list(app.list_datasets(server.url(), "data"))
        assert loading[3].startswith("Loading") and loading[0]["value"] is None and done[0]["value"] == "data"
        segments, _ = app.list_segments(server.url(), "data")
        assert segments["value"] == "clip"
        cameras, line = app.list_cameras(server.url(), "data", "clip")
        assert cameras["choices"] == [] and line == "This segment cannot be used: no video on any camera."
        _, line = app.list_cameras(server.url(), "data", "gone")
        assert isinstance(line, str) and "annot" in line


def test_a_wrong_address_is_a_line_on_the_page() -> None:
    assert "host:port" in list(app.list_datasets("nowhere", "data"))[-1][3]


def test_a_remote_catalog_needs_the_file_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: PeopleClip) -> None:
    result = app.PageResult(clip, "rerun+http://192.0.2.1:51235", "data", "recording")
    result, line, _ = app.save_layer([0, 1], result, app.Config(output_dir=tmp_path))
    assert app.REMOTE in line

    def refuse(*_args: object) -> None:
        raise RuntimeError("no such file\n- detail")

    monkeypatch.setattr(app, "CatalogClient", refuse)
    line = app.register_saved(result)
    assert line.startswith("Not registered: no such file.") and app.REMOTE in line


def test_the_page_offers_the_configured_catalogs_and_takes_others() -> None:
    demo = app.build(app.Config(catalog_url="rerun+http://a:1", catalogs=("rerun+http://b:2", "rerun+http://a:1")))
    box = next(block for block in demo.blocks.values() if isinstance(block, gr.Dropdown) and block.label == "Catalog")
    assert [value for _, value in box.choices] == ["rerun+http://a:1", "rerun+http://b:2"] and box.allow_custom_value


def test_the_page_has_one_streaming_viewer_and_stop_is_not_queued() -> None:
    demo = app.build(app.Config())
    (number,) = [block for block in demo.blocks.values() if isinstance(block, gr.Number)]
    assert number.value == 0 and number.preprocess(0) == 0  # the browser sends an empty box as 0, and Gradio must not refuse it
    viewers: list[Rerun] = [block for block in demo.blocks.values() if isinstance(block, Rerun)]
    assert len(viewers) == 1 and viewers[0].streaming
    events = {function.name: function for function in demo.fns.values()}
    assert not events["request_stop"].queue
    assert events["run"].concurrency_limit is None
    # Two datasets may have a segment of the same name, so the cameras load after every list of segments as well.
    (listed,) = [index for index, function in demo.fns.items() if function.name == "list_segments"]
    assert any(function.trigger_after == listed for function in demo.fns.values() if function.name == "camera_choice")


def test_the_saved_layer_may_be_downloaded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    served: dict[str, object] = {}
    monkeypatch.setattr(gr.Blocks, "launch", lambda _demo, **options: served.update(options))
    app.main(app.Config(output_dir=tmp_path / "layers"))
    assert served["allowed_paths"] == [str(tmp_path / "layers")]


def test_every_save_is_a_new_file(tmp_path: Path, clip: PeopleClip) -> None:
    """Two pages with the same segment: the second save must not change what the first page registers."""
    mine, theirs = (app.PageResult(clip, "rerun+http://nowhere:1", "data", name) for name in ("mine", "theirs"))
    config = app.Config(output_dir=tmp_path)
    first, second = app.save_layer([0, 1], mine, config)[0].saved, app.save_layer([1], theirs, config)[0].saved
    assert first != second and first.is_file() and mine.saved == first


def test_a_failed_cleanup_frees_the_slot(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip) -> None:
    def fail(_minutes: float) -> None:
        raise RuntimeError("no more threads")

    monkeypatch.setattr(app, "unload_when_idle", fail)
    monkeypatch.setattr("threading.excepthook", lambda _args: None)
    list(start(monkeypatch, QuickRun(clip)))
    assert slot_is_free()


def test_a_run_leaves_no_clip_in_the_tracker(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip) -> None:
    class Tracker:
        resets: int = 0

        def reset(self) -> None:
            self.resets += 1

    tracker = Tracker()
    monkeypatch.setattr(app.SLOT, "tracker", tracker)
    list(start(monkeypatch, QuickRun(clip, error=ValueError("broken video"))))
    assert tracker.resets == 1


@pytest.mark.parametrize(("typed", "known"), [(None, None), (0, None), (3, 3)])
def test_the_number_of_people_reaches_the_run(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip, typed: int | None, known: int | None) -> None:
    quick = QuickRun(clip)
    monkeypatch.setattr(app, "segment_live", quick)
    list(app.run_app("rerun+http://nowhere:1", "data", "clip", ["rig_01/cam_00"], typed, app.Config(), page("mine")))
    assert quick.seen[0].people == known


def test_a_negative_number_is_refused() -> None:
    (step,) = list(app.run_app("rerun+http://nowhere:1", "data", "clip", ["rig_01/cam_00"], -1, app.Config(), page("mine")))
    assert "1 or more" in str(step[1])


def test_the_next_run_forgets_the_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loaded models stay; the number belongs to one run."""

    monkeypatch.setattr(app.SLOT, "tracker", app.RigPeopleTracker.__new__(app.RigPeopleTracker))
    default = app.Config().tracker
    app.load_tracker(dataclasses.replace(default, identity=dataclasses.replace(default.identity, people=2)))
    assert app.load_tracker(default).config.identity.people is None


def test_the_viewer_gets_the_final_places_and_the_unsure_frames(tmp_path: Path, clip: PeopleClip) -> None:
    """The live view showed ids 0, 1 and 5; at the end 5 is nobody, and 0 and 1 overlap in the last frame."""
    clip.positions = {0: np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32), 1: np.full((2, 3), np.nan, dtype=np.float32)}
    clip.doubts = [Doubt(first=1, last=1, people=(0, 1))]
    clip.source.streams = clip.source.clocks[app.TIMELINE]  # type: ignore[misc]
    path: Path = tmp_path / "page.rrd"
    with rr.RecordingStream("page") as recording:
        recording.save(path)
        app.send_final(recording, clip, [0, 1, 5])
    rows: dict[str, list[object]] = {}
    for chunk in RrdReader(path).stream():
        batch = chunk.to_record_batch()
        for name in batch.schema.names:
            if name in ("Points3D:positions", "Scalars:scalars"):
                rows.setdefault(str(chunk.entity_path), []).extend(batch.column(name).to_pylist())
    assert rows[f"/{layer.person_entity(0).strip('/')}"] == [[[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]]
    assert rows[f"/{layer.person_entity(5).strip('/')}"] == [[], []]  # its live track is gone
    assert rows[f"/{layer.UNSURE.strip('/')}"] == [[0.0], [2.0]]


def test_a_catalog_that_stops_answering_frees_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server accepts connections and says nothing: pickers and Run give up with a line."""
    monkeypatch.setattr(app, "ANSWER_SECONDS", 0.3)
    monkeypatch.setattr(app, "READ_SECONDS", 0.3)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url: str = f"rerun+http://127.0.0.1:{silent.getsockname()[1]}"
        began: float = time.monotonic()
        for _, line in (app.list_segments(url, "data"), app.list_cameras(url, "data", "clip")):
            assert "did not answer" in str(line)
        with pytest.raises(ConnectionError, match="did not answer"):
            app.segment_live(app.RunRequest(url, "data", "clip", ("a",)), app.Config().tracker, rr.RecordingStream("page"), lambda _line: None)
        assert time.monotonic() - began < 5.0


@pytest.mark.parametrize("shown", [None, ("rerun+http://nowhere:1", "data", "other clip")])
def test_run_waits_for_the_cameras_of_the_chosen_segment(monkeypatch: pytest.MonkeyPatch, clip: PeopleClip, shown: tuple[str, str, str] | None) -> None:
    """The page still shows the cameras of another segment: Run says so and starts nothing."""
    quick = QuickRun(clip)
    monkeypatch.setattr(app, "segment_live", quick)
    run = {function.name: function.fn for function in app.build(app.Config()).fns.values()}["run"]
    choice: tuple[str, str, str] = ("rerun+http://nowhere:1", "data", "clip")
    (step,) = list(run(*choice, ["rig_01/cam_00"], None, shown, page("mine")))
    assert "Press Run again" in step[1] and not quick.seen
    list(run(*choice, ["rig_01/cam_00"], None, choice, page("mine")))
    assert len(quick.seen) == 1
