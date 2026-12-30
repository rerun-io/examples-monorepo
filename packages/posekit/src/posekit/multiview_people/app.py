"""The multi-view people app: choose a catalog segment, press Run, and every person gets one colour in all cameras.

A run is :func:`posekit.multiview_people.clip.segment_clip`, the CLI's code. This module adds the pickers, a worker thread
and the pump that moves the recording's bytes into the embedded Rerun viewer. The videos are relayed as they are stored.
Nothing is written to the catalog but by the Register button.
"""

import functools
import gc
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Collection, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeAlias

import gradio as gr
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch
from gradio_rerun import Rerun
from rerun.catalog import CatalogClient, DatasetEntry
from simplecv.app_theme import APP_CSS, DARK_HEAD, app_title, run_table
from simplecv.catalog_layers import register_layer
from simplecv.catalog_rig_layout import CatalogCamera, catalog_components
from simplecv.catalog_video_reader import CatalogVideoReader, relay_video
from simplecv.rerun_log_utils import log_pinhole
from simplecv.rerun_web_assets import rerun_web_assets_kwargs

from posekit.multiview_people import layer
from posekit.multiview_people.catalogs import ANSWER_SECONDS, catalog_address, dataset_names, is_on_this_machine, segment_problem, within
from posekit.multiview_people.clip import ClipSource, PeopleClip, default_cameras, segment_cameras, segment_clip
from posekit.multiview_people.rig_tracker import FramePeople, RigPeopleTracker, RigTrackerConfig

# Beartype runs only under pytest; its violations must not become a message in the page.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

APPLICATION: str = "multiview-people"
TIMELINE: str = "video_time"
MAX_DEFAULT_CAMERAS: int = 4
"""Cameras chosen at first when a segment has many; the page shows them all."""
MAX_RUNS: int = 8
"""Runs that are open at once: one works, the others wait where Stop reaches them."""
READ_SECONDS: float = 60.0
"""Time a catalog has to give the cameras and the frame index of a segment."""
PUMP_SECONDS: float = 0.2
"""How often new recording bytes go to the viewer."""
SEND_FRAMES: int = 15
"""Id images per camera sent to the viewer at once."""
DESCRIPTION: str = (
    app_title("Multi-view People") + "\n\n"
    "Finds every person in synchronized cameras by itself and gives each one the same colour in all cameras and all frames. "
    "**Choose a dataset and a segment, then press Run.** Afterwards untick what you do not want, and save the masks as a layer."
)

Update: TypeAlias = str | dict[str, object]
"""A component's new value or properties; ``gr.skip()`` for no change."""


@dataclass(frozen=True, slots=True)
class Config:
    """Serve the multi-view people app."""

    catalog_url: str = "rerun+http://127.0.0.1:51235"
    """Catalog chosen when the page opens."""
    catalogs: tuple[str, ...] = ()
    """More catalogs for the list on the page. Any other address can be typed there."""
    dataset: str = "dataforge.full.mamma-markerless-iphones"
    """Dataset chosen when the page opens, if the catalog has it."""
    output_dir: Path = Path("data/multiview-people")
    """Saved layers: ``<output_dir>/<dataset>/<segment>__<time>-<random>.rrd``, a new file for every save."""
    tracker: RigTrackerConfig = field(default_factory=RigTrackerConfig)
    """Detector, identity and mask options."""
    server_name: str = "127.0.0.1"
    """Interface on which Gradio listens."""
    server_port: int | None = None
    """HTTP port; by default the first free one from 7860."""
    gpu_lock: Path | None = None
    """On a shared GPU host: a lock file held (flock) around each run and never while the app is idle."""
    idle_minutes: float = 10.0
    """The models leave the GPU when no run has used them for this long; the next run loads them again."""


class RunStopped(Exception):
    """The user pressed Stop, or closed the page."""


class _RunSlot:
    """One run at a time. The worker frees the slot when it has really ended, which can be after its page has gone."""

    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.stops: set[tuple[str | None, threading.Event]] = set()
        """The page and the stop event of every open run, so that Stop ends only runs of the page that pressed it."""
        self.unload: threading.Timer | None = None
        """Frees the models when it fires; every run starts a new one at its end."""


SLOT: _RunSlot = _RunSlot()


@dataclass(slots=True)
class PageResult:
    """The finished run of one page."""

    clip: PeopleClip
    """Masks and people."""
    catalog_url: str
    """Catalog of the segment."""
    dataset: str
    """Dataset of the segment."""
    recording_id: str
    """The recording in the page's viewer."""
    saved: Path | None = None
    """The layer file, once saved with the people now shown."""


@functools.cache
def _tracker_slot() -> dict[str, RigPeopleTracker]:
    return {}


def load_tracker(config: RigTrackerConfig) -> RigPeopleTracker:
    """The models of this process, loaded by the first run; the identity options are this run's."""
    slot: dict[str, RigPeopleTracker] = _tracker_slot()
    if "tracker" not in slot:
        slot["tracker"] = RigPeopleTracker(1, config)
    slot["tracker"].config = config
    return slot["tracker"]


def unload_when_idle(minutes: float) -> None:
    """Free the models after ``minutes`` without a run. Call it with the slot held."""

    def unload() -> None:
        SLOT.lock.acquire()  # after a run that is under way; that one has started a newer timer
        try:
            if SLOT.unload is timer:
                _tracker_slot().clear()
                free_gpu()
        finally:
            SLOT.lock.release()

    if SLOT.unload is not None:
        SLOT.unload.cancel()
    timer: threading.Timer = threading.Timer(minutes * 60.0, unload)
    timer.daemon = True
    SLOT.unload = timer
    timer.start()


def free_gpu() -> None:
    """Give memory that nothing uses back to the other programs on the GPU."""
    gc.collect()
    torch.cuda.empty_cache()


def jobs_ahead(locks: str, file: os.stat_result, pid: int) -> int | None:
    """How many jobs hold a lock file or stand in its queue before process ``pid``; None when the kernel's list does not tell.

    ``locks`` is ``/proc/locks``: the holder's line, then its waiters in the order of the queue, marked ``->``.
    """
    name: str = f"{os.major(file.st_dev):02x}:{os.minor(file.st_dev):02x}:{file.st_ino}"
    queue: list[str] = [fields[-4] for line in locks.splitlines() if name in (fields := line.split())]
    return queue.index(str(pid)) if str(pid) in queue else None


def waiting_line(ahead: int | None) -> str:
    """What the page says while a run waits."""
    if not ahead:
        return "Waiting for the GPU"
    return f"Waiting for the GPU: {ahead} job{'s' if ahead > 1 else ''} ahead"


@contextmanager
def gpu_turn(lock: Path | None, say: Callable[[str], None]) -> Iterator[None]:
    """Hold the machine's GPU lock; while others have it, stand in its queue and say so.

    The ``flock`` program waits on our open file, so the lock is ours when it ends. Unlike polling, that keeps a place in the
    queue, and unlike a blocking call in this thread, ``say`` can end the wait by raising.
    """
    if lock is None:
        yield
        return
    file: int = os.open(lock, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        queue: subprocess.Popen[bytes] = subprocess.Popen(["flock", "--exclusive", str(file)], pass_fds=[file])
        try:
            while queue.poll() is None:
                say(waiting_line(jobs_ahead(Path("/proc/locks").read_text(), os.fstat(file), queue.pid)))
                time.sleep(PUMP_SECONDS)
        finally:
            queue.kill()
            queue.wait()
        if queue.returncode != 0:
            raise RuntimeError(f"cannot lock {lock}: flock ended with {queue.returncode}")
        yield
    finally:
        os.close(file)


# ── Pickers ────────────────────────────────────────────────────────────────


READ_ERRORS: tuple[type[Exception], ...] = (ConnectionError, RuntimeError, ValueError, LookupError, OSError)
"""What a catalog that went away, or a dataset that is gone, raises."""


def list_datasets(url: str | None, preferred: str) -> Generator[tuple[dict[str, object], dict[str, object], dict[str, object], str], None, None]:
    """The datasets of a catalog, for the first picker; first empties all pickers, which still show another catalog."""
    empty: dict[str, object] = gr.update(choices=[], value=None)
    yield empty, empty, gr.update(choices=[], value=[]), f"Loading {url}…"
    try:
        names: list[str] = dataset_names(catalog_address(url or ""))
    except (ConnectionError, ValueError) as error:
        yield empty, gr.skip(), gr.skip(), str(error)
        return
    chosen: str | None = preferred if preferred in names else (names[0] if names else None)
    yield gr.update(choices=names, value=chosen), gr.skip(), gr.skip(), f"{len(names)} datasets. Choose a segment, then press Run."


def list_segments(url: str | None, dataset: str | None) -> tuple[dict[str, object], dict[str, object] | str]:
    """The segments of a dataset, for the second picker, and what is wrong with the dataset."""
    if not url or not dataset:
        return gr.update(choices=[], value=None), gr.skip()
    try:
        address: str = catalog_address(url)
        segments: list[str] = within(ANSWER_SECONDS, address, lambda: sorted(CatalogClient(address).get_dataset(name=dataset).segment_ids()))
    except READ_ERRORS as error:
        return gr.update(choices=[], value=None), f"Cannot read this dataset: {str(error).splitlines()[0]}"
    return gr.update(choices=segments, value=segments[0] if segments else None), gr.skip() if segments else "This dataset has no segments."


def list_cameras(url: str | None, dataset: str | None, segment: str | None) -> tuple[dict[str, object], dict[str, object] | str]:
    """The calibrated cameras of a segment, and why it cannot be used if so.

    The fixed cameras are chosen, spread over the rig when there are many.
    """
    if not url or not dataset or not segment:
        return gr.update(choices=[], value=[]), gr.skip()
    try:
        address: str = catalog_address(url)

        def look() -> tuple[list[CatalogCamera], str | None]:
            entry: DatasetEntry = CatalogClient(address).get_dataset(name=dataset)
            return segment_cameras(entry, segment), segment_problem(catalog_components(entry.filter_segments(segment).schema()))

        cameras, problem = within(ANSWER_SECONDS, address, look)
    except READ_ERRORS as error:
        return gr.update(choices=[], value=[]), f"Cannot read this segment: {str(error).splitlines()[0]}"
    fixed: list[str] = [c.name for c in default_cameras(cameras)]
    spread: list[int] = np.linspace(0, len(fixed), MAX_DEFAULT_CAMERAS, endpoint=False).astype(int).tolist()
    chosen: list[str] = fixed if len(fixed) <= MAX_DEFAULT_CAMERAS else [fixed[i] for i in spread]
    line: str = f"Ready: {len(chosen)} of {len(cameras)} cameras chosen. Press Run."
    if problem is not None and cameras:
        line = f"This segment has {problem.removeprefix('only ')}: people get ids in that camera, but nothing checks them against a second one."
    elif problem is not None:
        line = f"This segment cannot be used: {problem}."
    return gr.update(choices=[c.name for c in cameras], value=chosen), line


# ── The live recording ─────────────────────────────────────────────────────


def blueprint(cameras: Sequence[str]) -> rrb.Blueprint:
    """A video per camera with the people's colours, and the people in 3D."""
    videos = rrb.Grid(*(rrb.Spatial2DView(name=name, origin=f"/world/{name}/pinhole") for name in cameras))
    space: list[str] = [f"+ {layer.WORLD_ROOT}/**", *(f"+ /world/{name}" for name in cameras), *(f"+ /world/{name}/pinhole" for name in cameras)]
    scene = rrb.Spatial3DView(name="People in 3D", origin="/world", contents=space)
    return rrb.Blueprint(rrb.Horizontal(videos, scene, column_shares=[3, 1]), rrb.TimePanel(timeline=TIMELINE, state="collapsed"), collapse_panels=True)


class LiveView:
    """Logs a running clip: videos, cameras, id images and positions, in small batches."""

    def __init__(self, recording: rr.RecordingStream, source: ClipSource, frames: range) -> None:
        self.recording: rr.RecordingStream = recording
        self.source: ClipSource = source
        self.frames: range = frames
        self.names: list[str] = [c.name for c in source.cameras]
        self.people: set[int] = set()
        self._images: list[list[bytes]] = [[] for _ in self.names]
        self._sent: int = 0

    def open(self) -> None:
        """Layout, cameras and the stored videos."""
        self.recording.send_blueprint(blueprint(self.names))
        up: rr.ViewCoordinates | None = None
        for camera, name, calibrated in zip(self.source.cameras, self.names, self.source.rig_at(self.frames.start), strict=True):
            if calibrated is not None:
                log_pinhole(calibrated, Path(f"/world/{name}"), image_plane_distance=0.4, static=not camera.rig_is_moving, recording=self.recording, include_distortion=False)
                if up is None and not camera.rig_is_moving:
                    # Cameras stand upright: their mean "up" picks the world axis that points up.
                    ups = [-np.asarray(c.extrinsics.world_R_cam)[:, 1] for c in self.source.rig_at(self.frames.start) if c is not None]
                    up = world_up(np.mean(ups, axis=0))
        if up is not None:
            self.recording.log("/world", up, static=True)
        layer.log_people(self.recording, self.names, [])
        reader = CatalogVideoReader(self.source.dataset, self.source.segment, self.source.streams, self.source.timeline)
        times = self.source.streams[0].t_ns
        relay_video(reader, [c.video_entity for c in self.source.cameras], int(times[self.frames.start]), int(times[self.frames.stop - 1]), recording=self.recording)

    def frame(self, result: FramePeople, blobs: list[bytes]) -> None:
        """One tracked frame."""
        present: set[int] = {i for views in result.views for i in views}
        if not present <= self.people:
            self.people |= present
            layer.log_people(self.recording, self.names, self.people)
        for images, blob in zip(self._images, blobs, strict=True):
            images.append(blob)
        self.recording.set_time(TIMELINE, duration=self.source.streams[0].times[self.frames.start + result.frame])
        for person in self.people:
            point = result.positions.get(person)
            self.recording.log(layer.person_entity(person), rr.Points3D([] if point is None else [point], class_ids=person + 1, radii=0.1))
        if len(self._images[0]) == SEND_FRAMES:
            self.flush()

    def flush(self) -> None:
        """Send the id images that wait."""
        count: int = len(self._images[0])
        rows = slice(self.frames.start + self._sent, self.frames.start + self._sent + count)
        for camera, name in enumerate(self.names):
            if count:
                layer.log_id_images(self.recording, name, self._images[camera], [rr.TimeColumn(TIMELINE, duration=self.source.streams[camera].times[rows])])
        self._images = [[] for _ in self.names]
        self._sent += count


def world_up(direction: np.ndarray) -> Any:
    """The view coordinates whose up axis is nearest to a direction."""
    axis: int = int(np.abs(direction).argmax())
    positive: bool = bool(direction[axis] > 0)
    names: tuple[tuple[Any, Any], ...] = (
        (rr.ViewCoordinates.RIGHT_HAND_X_DOWN, rr.ViewCoordinates.RIGHT_HAND_X_UP),
        (rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, rr.ViewCoordinates.RIGHT_HAND_Y_UP),
        (rr.ViewCoordinates.RIGHT_HAND_Z_DOWN, rr.ViewCoordinates.RIGHT_HAND_Z_UP),
    )
    return names[axis][positive]


# ── A run ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RunRequest:
    """What the page asks for."""

    catalog_url: str
    dataset: str
    segment: str
    cameras: tuple[str, ...]
    people: int | None = None


def segment_live(request: RunRequest, config: RigTrackerConfig, recording: rr.RecordingStream, say: Any) -> PeopleClip:
    """Segment a clip and log it into the page's recording; ``say(line)`` shows progress and raises when the run must stop."""
    say("Reading the segment")

    def read() -> ClipSource:
        dataset: DatasetEntry = CatalogClient(request.catalog_url).get_dataset(name=request.dataset)
        chosen: list[CatalogCamera] = [c for c in segment_cameras(dataset, request.segment) if c.name in request.cameras]
        return ClipSource.open(dataset, request.segment, chosen, TIMELINE)

    source: ClipSource = within(READ_SECONDS, request.catalog_url, read)  # a dead catalog must not hold the run slot
    live = LiveView(recording, source, range(source.n_frames))
    live.open()
    say("Loading the models")
    tracker: RigPeopleTracker = load_tracker(replace(config, identity=replace(config.identity, people=request.people or config.identity.people)))

    def on_frame(result: FramePeople, blobs: list[bytes]) -> None:
        live.frame(result, blobs)
        say(f"Frame {result.frame + 1} of {source.n_frames}, {len(live.people)} ids")

    clip: PeopleClip = segment_clip(source, tracker, on_frame=on_frame)
    live.flush()
    say("Sending the final ids")
    send_final(recording, clip, live.people)
    return clip


def send_final(recording: rr.RecordingStream, clip: PeopleClip, shown: Collection[int]) -> None:
    """Replace what changed at the end of the clip: images and places with other ids, and the list of people.

    Args:
        recording: The page's recording.
        clip: The finished clip.
        shown: The ids that the live view has shown; those that are nobody lose their places.
    """
    rows = slice(clip.frames.start, clip.frames.stop)
    clock: list[rr.TimeColumn] = [rr.TimeColumn(TIMELINE, duration=clip.source.streams[0].times[rows])]
    nowhere: np.ndarray = np.full((len(clip.frames), 3), np.nan, dtype=np.float32)
    for person in sorted({*shown, *clip.people}):
        layer.log_positions(recording, person, clip.positions.get(person, nowhere) if person in clip.people else nowhere, clock)
    layer.log_unsure(recording, clip.unsure, clock)
    layer.log_people(recording, [c.name for c in clip.source.cameras], clip.people)
    for camera, name in enumerate(c.name for c in clip.source.cameras):
        changed: list[tuple[int, bytes]] = [
            (row, new) for row, blob in enumerate(clip.images[camera]) if (new := layer.relabel(blob, clip.table_at(camera, row))) is not blob
        ]
        times = clip.source.streams[camera].times[clip.frames.start : clip.frames.stop]
        for start in range(0, len(changed), layer.LOG_BATCH):
            batch: list[tuple[int, bytes]] = changed[start : start + layer.LOG_BATCH]
            layer.log_id_images(recording, name, [blob for _, blob in batch], [rr.TimeColumn(TIMELINE, duration=times[[row for row, _ in batch]])])


RunYield: TypeAlias = tuple[Any, Update, Update, Any, Any]
"""One step of a run: Rerun bytes, the status, the summary, the page's result and the people to show."""


def run_app(
    url: str, dataset: str | None, segment: str | None, cameras: list[str], count: int | None, config: Config, request: gr.Request
) -> Generator[RunYield, None, None]:
    """Segment the chosen clip in a worker thread and pump the recording into the viewer until it ends."""
    skip: dict[str, object] = gr.skip()
    if not dataset or not segment or not cameras:
        yield None, "Choose a dataset, a segment and at least one camera first.", skip, skip, skip
        return
    if count is not None and count < 0:
        yield None, "The number of people must be 1 or more, or 0 when you do not know it.", skip, skip, skip
        return
    stop: threading.Event = threading.Event()
    SLOT.stops.add((request.session_hash, stop))
    try:
        yield from _run_in_turn(RunRequest(catalog_address(url), dataset, segment, tuple(cameras), count or None), config, stop)
    finally:
        stop.set()  # a closed page ends this generator: its worker stops at the next frame and frees the slot
        SLOT.stops.discard((request.session_hash, stop))


def _run_in_turn(wanted: RunRequest, config: Config, stop: threading.Event) -> Generator[RunYield, None, None]:
    """Wait for the slot, then do the run of :func:`run_app`."""
    skip: dict[str, object] = gr.skip()
    results: list[PeopleClip] = []
    errors: list[Exception] = []
    lines: list[str] = ["Starting"]
    recording_id: str = str(uuid.uuid4())
    recording: rr.RecordingStream = rr.RecordingStream(APPLICATION, recording_id=recording_id)
    viewer_bytes: rr.BinaryStream = recording.binary_stream()

    def say(line: str) -> None:
        if stop.is_set():
            raise RunStopped
        lines.append(line)

    def work() -> None:
        nonlocal started
        try:
            with gpu_turn(config.gpu_lock, say):
                started = time.perf_counter()
                try:
                    results.append(segment_live(wanted, config.tracker, recording, say))
                finally:
                    for tracker in _tracker_slot().values():
                        tracker.reset()  # the masks and memories of the clip
                    free_gpu()  # before the next job gets its turn
        except RunStopped:
            pass
        except Exception as error:
            traceback.print_exc()
            errors.append(error.with_traceback(None))  # the frames would keep video on the GPU
        finally:
            try:
                recording.flush()
                unload_when_idle(config.idle_minutes)
            finally:
                SLOT.lock.release()

    started: float = time.perf_counter()
    worker: threading.Thread = threading.Thread(target=work, name="multiview-people", daemon=True)
    while not SLOT.lock.acquire(timeout=PUMP_SECONDS):
        if stop.is_set():
            yield b"", "Stopped.", skip, skip, skip
            return
        yield b"", "Waiting for the previous run to end…", skip, skip, skip
    try:
        worker.start()
    except BaseException:
        SLOT.lock.release()  # only a worker that runs can do it
        raise
    while worker.is_alive():
        worker.join(PUMP_SECONDS)
        line: str = "Stopping…" if stop.is_set() else f"{lines[-1]} ({time.perf_counter() - started:.0f} s)"
        yield viewer_bytes.read(), line, skip, skip, skip
    seconds: float = time.perf_counter() - started
    rest: bytes | None = viewer_bytes.read()
    if errors:
        if BeartypeException and isinstance(errors[0], BeartypeException):
            raise errors[0]
        yield rest, f"Failed: {errors[0]}", f"Failed: {errors[0]}", skip, skip
        return
    if not results:
        yield rest, f"Stopped after {seconds:.0f} s.", "Stopped.", skip, skip
        return
    clip: PeopleClip = results[0]
    page = PageResult(clip, wanted.catalog_url, wanted.dataset, recording_id)
    people: list[tuple[str, int]] = [(person_line(record) + (" (maybe not a person)" if record.doubtful else ""), i) for i, record in clip.people.items()]
    checks: str = f" **{len(clip.warnings)} to check**, see the People tab." if clip.warnings else ""
    yield rest, f"Done in {seconds:.0f} s.{checks}", summary_table(clip, seconds), page, gr.update(choices=people, value=[i for _, i in people], visible=True)


def person_line(record: layer.PersonRecord) -> str:
    """A person in the list of the page."""
    return f"{record.name}: {record.frames} frames, {len(record.cameras)} cameras, confidence {record.confidence:.2f}"


def summary_table(clip: PeopleClip, seconds: float) -> str:
    """What the run did, and how fast."""
    count, cameras = len(clip.frames), len(clip.source.cameras)
    fps: float = count / max(clip.timing.total, 1e-9)
    rows: list[tuple[str, str]] = [
        ("Segment", clip.source.segment),
        ("People", str(len(clip.people)) + (f", {len(clip.doubtful)} of them maybe not a person" if clip.doubtful else "")),
        ("Frames", f"{count} in {cameras} cameras"),
        ("Speed", f"{fps:.0f} frames/s for all cameras together ({fps * cameras:.0f} images/s)"),
        ("Elapsed", f"{seconds:.0f} s with loading"),
        *(("Check", line) for line in clip.warnings),
    ]
    return run_table(rows)


def request_stop(request: gr.Request) -> None:
    """Ask this page's runs to stop, the waiting ones too."""
    for page, stop in list(SLOT.stops):
        if page == request.session_hash:
            stop.set()


def show_people(shown: list[int], page: PageResult | None) -> Generator[tuple[Any, Any, str], None, None]:
    """Make the other people transparent in the viewer. A saved file no longer matches then."""
    if page is None:
        return
    page.saved = None
    recording: rr.RecordingStream = rr.RecordingStream(APPLICATION, recording_id=page.recording_id)
    stream: rr.BinaryStream = recording.binary_stream()
    hidden: list[int] = [i for i in page.clip.people if i not in shown]
    layer.log_people(recording, [c.name for c in page.clip.source.cameras], page.clip.people, hidden)
    recording.flush()
    yield stream.read(), page, f"Showing {len(shown)} of {len(page.clip.people)} people. Save writes only these."


def layer_path(output_dir: Path, page: PageResult) -> Path:
    """A new file for every save: another page, or a layer that is already registered, may still use an older one."""
    if Path(page.dataset).name != page.dataset or Path(page.clip.source.segment).name != page.clip.source.segment:
        raise ValueError("dataset and segment names must not contain path separators")
    stamp: str = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    return output_dir.resolve() / page.dataset / f"{page.clip.source.segment}__{stamp}.rrd"


def save_layer(shown: list[int], page: PageResult | None, config: Config) -> tuple[Any, str, Any]:
    """Write the layer file with the shown people."""
    if page is None:
        return None, "Run a segment first.", gr.skip()
    hidden: Collection[int] = [i for i in page.clip.people if i not in shown]
    page.saved = page.clip.write(layer_path(config.output_dir, page), without=hidden)
    line: str = f"Saved {page.saved} ({page.saved.stat().st_size / 1e6:.1f} MB). It is not on the catalog yet."
    if not is_on_this_machine(page.catalog_url):
        line += f" {REMOTE}"
    return page, line, gr.update(value=str(page.saved), visible=True)


REMOTE: str = "This catalog runs on another machine: Register works only if that machine can read the file under the same path."


def register_saved(page: PageResult | None) -> str:
    """Register the saved file as the segment's ``people_masks`` layer: the only write to a catalog."""
    if page is None or page.saved is None:
        return "Save the layer first."
    try:
        register_layer(CatalogClient(page.catalog_url).get_dataset(name=page.dataset), [page.saved], layer.LAYER)
    except READ_ERRORS as error:
        why: str = "" if is_on_this_machine(page.catalog_url) else f" {REMOTE}"
        return f"Not registered: {str(error).splitlines()[0]}.{why}"
    return f"Registered as layer {layer.LAYER} of {page.clip.source.segment}."


def build(config: Config) -> gr.Blocks:
    """The page: pickers, Run, Stop and the people on the left; the streaming Rerun viewer on the right."""
    with gr.Blocks(title="Rerun × Multi-view People", fill_width=True, fill_height=True) as demo:
        gr.Markdown(DESCRIPTION, elem_id="app-description")
        with gr.Row(elem_id="main-row", equal_height=False, scale=1):
            with gr.Column(scale=1, min_width=360, elem_id="left-column"):
                with gr.Tabs(selected="input") as tabs:
                    with gr.Tab("Input", id="input"):
                        url: gr.Dropdown = gr.Dropdown(
                            label="Catalog",
                            info="Choose one, or type host:port and press Enter",
                            choices=list(dict.fromkeys([config.catalog_url, *config.catalogs])),
                            value=config.catalog_url,
                            allow_custom_value=True,
                        )
                        dataset: gr.Dropdown = gr.Dropdown(label="Dataset", choices=[], filterable=True)
                        segment: gr.Dropdown = gr.Dropdown(label="Segment", choices=[], filterable=True)
                        cameras: gr.CheckboxGroup = gr.CheckboxGroup(label="Cameras", choices=[])
                        count: gr.Number = gr.Number(
                            label="People in view, bystanders and camera crew included (0 = find out)", value=0, precision=0
                        )
                    with gr.Tab("People", id="outputs"):
                        summary: gr.Markdown = gr.Markdown("No run yet.", elem_id="run-summary")
                        people: gr.CheckboxGroup = gr.CheckboxGroup(label="Show and save", choices=[], visible=False)
                        with gr.Row():
                            save_button: gr.Button = gr.Button("Save layer")
                            register_button: gr.Button = gr.Button("Register on catalog")
                        file: gr.File = gr.File(label="Layer file", interactive=False, visible=False)
                with gr.Row(elem_id="run-row"):
                    run_button: gr.Button = gr.Button("Run", variant="primary")
                    stop_button: gr.Button = gr.Button("Stop", variant="stop")
                status: gr.Markdown = gr.Markdown("Loading the catalog…", elem_id="run-status")
            with gr.Column(scale=3):
                viewer: Rerun = Rerun(
                    streaming=True, panel_states={"time": "collapsed", "blueprint": "hidden", "selection": "hidden"}, height="100%", elem_id="viewer"
                )
        page: gr.State = gr.State(None)
        offered: gr.State = gr.State(None)  # the catalog, dataset and segment whose cameras the page shows

        def datasets(address: str | None) -> Generator[tuple[dict[str, object], dict[str, object], dict[str, object], str], None, None]:
            yield from list_datasets(address, config.dataset)

        def camera_choice(address: str | None, name: str | None, clip: str | None) -> tuple[Any, Any, Any]:
            return *list_cameras(address, name, clip), (address, name, clip)

        def run(
            address: str, name: str | None, clip: str | None, chosen: list[str], known: int | None, shown: Any, request: gr.Request
        ) -> Generator[RunYield, None, None]:
            if name and clip and (shown is None or tuple(shown) != (address, name, clip)):  # the cameras belong to another choice
                yield None, "The page still loads the cameras of this segment. Press Run again in a moment.", gr.skip(), gr.skip(), gr.skip()
                return
            yield from run_app(address, name, clip, chosen, known, config, request)

        def save(shown: list[int], result: PageResult | None) -> tuple[Any, str, Any]:
            return save_layer(shown, result, config)

        # `change` comes with a choice, with Enter and when the field is left. Only the last of several addresses counts.
        gr.on([demo.load, url.change], datasets, inputs=url, outputs=[dataset, segment, cameras, status], trigger_mode="always_last")
        shown_cameras: list[gr.components.Component] = [cameras, status, offered]
        dataset.change(list_segments, inputs=[url, dataset], outputs=[segment, status], trigger_mode="always_last").then(
            camera_choice, inputs=[url, dataset, segment], outputs=shown_cameras
        )  # a segment with the same name in the other dataset is no change of the picker
        segment.change(camera_choice, inputs=[url, dataset, segment], outputs=shown_cameras, trigger_mode="always_last")
        run_button.click(  # the result of the last run goes: this one can fail
            lambda: (gr.Tabs(selected="outputs"), "Running…", None, gr.update(choices=[], value=[], visible=False), gr.update(value=None, visible=False)),
            outputs=[tabs, summary, page, people, file],
            queue=False,
        ).then(run, inputs=[url, dataset, segment, cameras, count, offered], outputs=[viewer, status, summary, page, people], concurrency_limit=None)  # no waiting where Stop cannot reach
        stop_button.click(request_stop, queue=False)  # no `cancels`: the cancelled run would write its last status over ours
        people.input(show_people, inputs=[people, page], outputs=[viewer, page, status], show_progress="hidden")
        save_button.click(save, inputs=[people, page], outputs=[page, status, file])
        register_button.click(register_saved, inputs=page, outputs=status)
    return demo


def main(config: Config) -> None:
    """Serve the app, one run at a time."""
    demo: gr.Blocks = build(config)
    demo.queue(max_size=MAX_RUNS)
    demo.launch(
        server_name=config.server_name,
        server_port=config.server_port,
        ssr_mode=False,
        css=APP_CSS,
        head=DARK_HEAD,
        show_error=True,
        allowed_paths=[str(config.output_dir.resolve())],  # the saved layer is offered as a download
        app_kwargs=rerun_web_assets_kwargs(),
    )
