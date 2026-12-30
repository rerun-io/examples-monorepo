"""Segment the people of one catalog segment: read cameras and videos, track, and keep the result until ids are final.

Ids can still change while a clip runs: two ids prove to be one person, or an id turns out to be a thing. So id images
stay in memory as PNGs (a few kB each) and :meth:`PeopleClip.write` stores them under their final ids.
"""

import time
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rerun as rr
from jaxtyping import Float32, Float64, Int64, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry
from simplecv.catalog_calibration import CatalogCameraCalibration, RigPoses, read_camera_models, read_rig_poses
from simplecv.catalog_layers import atomic_recording
from simplecv.catalog_rig_layout import CatalogCamera, catalog_components, parse_rig_layout
from simplecv.catalog_video_decode import PrefetchedChunks
from simplecv.catalog_video_reader import CatalogVideoReader, StreamIndex, read_video_index
from simplecv.run_record import RunStart, write_run_record
from simplecv.segmentation_media import encode_segmentation_png
from torch import Tensor

from posekit.multiview_people import layer
from posekit.multiview_people.lens import RigCamera, camera_from_catalog
from posekit.multiview_people.rays import meeting_point
from posekit.multiview_people.rig_identity import Surplus
from posekit.multiview_people.rig_tracker import Evidence, FramePeople, Pass, PersonView, RigPeopleTracker
from posekit.multiview_people.second_look import MAX_PEOPLE, Doubt, LookSample, MaskView, SecondLook, look_again
from posekit.multiview_people.shared_body import FrameBoxes, Repairs, SharedBody, plan_repairs

DECODE_CHUNK: int = 15
"""Frames per camera and decoder call."""
ENCODE_THREADS: int = 6
"""PNG encoders; zlib releases the GIL."""
MIN_SUPPORT: float = 0.3
"""Mean detector confidence over the clip (a miss counts 0) that an id seen by two or more cameras needs to be a person."""
MIN_SUPPORT_ALONE: float = 0.6
"""The same for an id that one camera sees."""
MIN_SURPLUS: int = 3
"""Detection passes with somebody beyond the given number before the clip says so; one or two are a loose box."""
LOG_CLOCKS: frozenset[str] = frozenset({"log_time", "log_tick"})
"""Clocks of the logging process, not of the data."""

OnFrame = Callable[[FramePeople, list[bytes]], None]
"""Called after every frame with the result and its id PNGs, one per camera; raise in it to stop the clip."""


def segment_cameras(dataset: DatasetEntry, segment: str) -> list[CatalogCamera]:
    """The calibrated video cameras of a segment, fixed ones first (a worn camera sees its wearer's hands, not the wearer)."""
    cameras = parse_rig_layout(catalog_components(dataset.filter_segments(segment).schema())).cameras
    return sorted((c for c in cameras if c.has_calibration), key=lambda c: c.rig_is_moving)


def default_cameras(cameras: Sequence[CatalogCamera]) -> list[CatalogCamera]:
    """All fixed cameras; without one, all."""
    return [c for c in cameras if not c.rig_is_moving] or list(cameras)


@dataclass(slots=True)
class ClipSource:
    """The cameras and synchronized videos of one segment."""

    dataset: DatasetEntry
    """Dataset that holds the segment."""
    segment: str
    """Segment id, which is the recording id of its layers."""
    cameras: list[CatalogCamera]
    """The cameras to use."""
    timeline: str
    """Clock on which the frames are read."""
    streams: tuple[StreamIndex, ...]
    """Frame times per camera on ``timeline``."""
    clocks: dict[str, tuple[StreamIndex, ...]]
    """Frame times per camera on every clock of the videos."""
    calibrations: list[CatalogCameraCalibration]
    """Calibration per camera; its pose is ``cam_T_rig`` for a moving rig."""
    poses: list[RigPoses | None]
    """The rig's path per camera, for a moving rig."""

    @classmethod
    def open(cls, dataset: DatasetEntry, segment: str, cameras: Sequence[CatalogCamera], timeline: str = "video_time") -> "ClipSource":
        """Read the frame index and the calibration.

        Raises:
            ValueError: Without a camera, when the cameras are not synchronized, or when the clocks of a video disagree about its frames.
        """
        if not cameras:
            raise ValueError(f"segment {segment!r} has no calibrated camera with a video")
        entities: list[str] = [c.video_entity for c in cameras]
        names: list[str] = sorted((c.name for c in dataset.schema().index_columns() if c.name not in LOG_CLOCKS), key=lambda name: name != timeline)
        if timeline not in names:
            raise ValueError(f"segment {segment!r} has no clock {timeline!r}; it has {names}")
        clocks: dict[str, tuple[StreamIndex, ...]] = {}
        for name in names:
            try:
                clocks[name] = read_video_index(dataset, segment, entities, name)
            except ValueError:
                if name == timeline:
                    raise
                continue  # a clock of other data in the recording, not of the videos
            if [len(s.times) for s in clocks[name]] != [len(s.times) for s in clocks.get(timeline, clocks[name])]:
                raise ValueError(f"segment {segment!r}: the clock {name!r} does not name the same video frames as {timeline!r}")
        streams: tuple[StreamIndex, ...] = clocks[timeline]
        check_synchronized([c.name for c in cameras], [np.asarray(s.t_ns, dtype=np.int64) for s in streams])
        models: dict[str, CatalogCameraCalibration] = read_camera_models(dataset, segment, [c.transform_entity for c in cameras])
        view = dataset.filter_segments(segment)
        paths: dict[str, RigPoses] = {
            c.rig: read_rig_poses(view, f"/world/{c.rig}", timeline, where=segment) for c in cameras if c.rig_is_moving
        }
        return cls(dataset, segment, list(cameras), timeline, streams, clocks, [models[c.transform_entity] for c in cameras], [paths.get(c.rig) for c in cameras])

    @property
    def n_frames(self) -> int:
        """Frames that every camera has."""
        return min(len(stream.times) for stream in self.streams)

    def rig_at(self, frame: int) -> list[RigCamera | None]:
        """The calibrated cameras at one frame; None for a camera on a rig without a pose near that time."""
        return [self._camera_at(camera, frame) for camera in range(len(self.cameras))]

    def _camera_at(self, camera: int, frame: int) -> RigCamera | None:
        path: RigPoses | None = self.poses[camera]
        if path is None:
            return camera_from_catalog(self.calibrations[camera])
        times: Int64[ndarray, "n"] = np.asarray(self.streams[camera].t_ns, dtype=np.int64)
        stamps: Int64[ndarray, "p"] = np.asarray(path.t_ns, dtype=np.int64)
        if not len(stamps):
            return None
        near: int = int(np.abs(stamps - times[frame]).argmin())
        if abs(int(stamps[near]) - int(times[frame])) > int(np.median(np.diff(times))):
            return None
        rig_T_cam: Float64[ndarray, "4 4"] = np.asarray(self.calibrations[camera].pinhole.extrinsics.world_T_cam, dtype=np.float64)
        return camera_from_catalog(self.calibrations[camera], path.world_from_rig()[near] @ rig_T_cam)


def check_synchronized(names: Sequence[str], times_ns: Sequence[Int64[ndarray, "_n"]]) -> None:
    """Frame ``i`` must be the same moment in every camera.

    Raises:
        ValueError: When a camera's frame is half a frame period or more away from the first camera's.
    """
    count: int = min(len(t) for t in times_ns)
    if count < 2:
        return
    period: float = float(np.median(np.diff(times_ns[0][:count])))
    for name, times in zip(names, times_ns, strict=True):
        worst: int = int(np.abs(times[:count] - times_ns[0][:count]).max())
        if worst >= period / 2:
            raise ValueError(f"camera {name} is up to {worst / 1e6:.0f} ms away from {names[0]} (a frame is {period / 1e6:.0f} ms): the videos are not synchronized")


@dataclass(slots=True)
class ClipTiming:
    """Where the time of a clip went, seconds."""

    total: float = 0.0
    """First frame wanted to last id PNG ready."""
    decode_wait: float = 0.0
    """Waiting for video frames."""
    track: float = 0.0
    """Detection, identity and masks."""
    encode_wait: float = 0.0
    """Waiting for PNG encoders after the last frame."""


@dataclass(slots=True)
class PeopleClip:
    """The segmented people of one segment."""

    source: ClipSource
    """What was segmented."""
    frames: range
    """Frame indices."""
    images: list[list[bytes]]
    """Id PNGs ``[camera][frame]`` under the ids of the run (``table`` gives the final ones)."""
    positions: dict[int, Float32[ndarray, "n 3"]]
    """3D centre per person and frame; NaN where unknown."""
    people: dict[int, layer.PersonRecord]
    """The people that remain."""
    table: UInt8[ndarray, "256"]
    """Pixel value of the run -> final pixel value: joined ids are renamed, dropped ones become background."""
    timing: ClipTiming = field(default_factory=ClipTiming)
    """Cost."""
    moved: list[SharedBody] = field(default_factory=list)
    """Stretches in which one id slid onto the body of another: those pixels get the other's id."""
    surplus: dict[int, Surplus] = field(default_factory=dict)
    """Camera -> people beyond the number that was given; they have no mask."""
    given: int | None = None
    """The number of people that was given."""
    names: dict[tuple[int, int], dict[int, int]] = field(default_factory=dict)
    """``(camera, row)`` -> ids that a second look at the clip gave to somebody else there: ``{id: person}``."""
    doubts: list[Doubt] = field(default_factory=list)
    """Stretches in which it is not clear who is who, in rows of the run."""
    crowded: bool = False
    """Too many people at once to look at the ids a second time."""
    shared: list[SharedBody] = field(default_factory=list)
    """Where two ids lie on one body and nothing decides whose it is: whoever removes one of them has to look at the other."""

    @property
    def doubtful(self) -> list[int]:
        """The people whose record is doubtful."""
        return [i for i, record in self.people.items() if record.doubtful]

    def table_at(self, camera: int, row: int) -> UInt8[ndarray, "256"]:
        """Pixel value of the run -> final pixel value, for one image."""
        table: UInt8[ndarray, "256"] = self.table
        for s in self.moved:
            if s.camera == camera and s.first <= row <= s.last:
                table = np.where(table == s.extra + 1, s.person + 1, table).astype(np.uint8)
        renamed: dict[int, int] = self.names.get((camera, row), {})
        if renamed:
            to: UInt8[ndarray, "256"] = np.arange(256, dtype=np.uint8)
            for old, new in renamed.items():
                to[old + 1] = new + 1
            table = to[table]
        return table

    def final_id(self, camera: int, row: int, person: int) -> int | None:
        """The person to whom an id of the run belongs in one image; None when it is nobody."""
        value: int = int(self.table_at(camera, row)[person + 1])
        return value - 1 if value else None

    @property
    def unsure(self) -> Int64[ndarray, "n"]:
        """Per frame, how many people may have each other's id: everything that :attr:`warnings` asks to look at."""
        people: list[set[int]] = [set() for _ in self.frames]
        places: list[tuple[int, int, tuple[int, ...]]] = [(d.first, d.last, d.people) for d in self.doubts]
        places += [(s.first, s.last, (s.person, s.extra)) for s in self.shared]
        for first, last, who in places:
            for here in people[first : last + 1]:
                here.update(who)
        return np.array([len(here) for here in people], dtype=np.int64)

    @property
    def warnings(self) -> list[str]:
        """What somebody has to look at, a line each: people beyond the given number, and two ids on one body."""
        name: dict[int, str] = {i: record.name for i, record in self.people.items()}
        start: int = self.frames.start
        more: list[str] = [
            f"you said {self.given}, but {self.source.cameras[camera].name} sees what looks like another person from frame {start + s.first} on, without a mask"
            for camera, s in sorted(self.surplus.items())
            if s.passes >= MIN_SURPLUS
        ]
        if 2 * len(more) > len(self.source.cameras) > 1:
            more = [
                f"the number {self.given} is too low: {len(more)} of {len(self.source.cameras)} cameras see more people. Ids and masks are not reliable; "
                "count everybody in view again, or leave the number empty"
            ]
        if self.crowded:
            return [*more, f"more than {MAX_PEOPLE} people at once: ids were not checked, and people who meet can have each other's id"]
        return more + [
            f"people overlap in frames {start + d.first} to {start + d.last}, look at their ids there: {', '.join(name[i] for i in d.people if i in name)}"
            for d in self.doubts
        ] + [
            f"{name[s.extra]} covers the same body as {name[s.person]} in {self.source.cameras[s.camera].name}, frames {start + s.first} to {start + s.last}"
            for s in self.shared
        ]

    def indexes(self, camera: int, rows: slice = slice(None)) -> list[rr.TimeColumn]:
        """Time columns of a camera's frames on every clock of its video."""
        return [time_column(name, streams[camera].times[self.frames.start : self.frames.stop][rows]) for name, streams in self.source.clocks.items()]

    def write(self, path: Path, run: RunStart | None = None, *, without: Collection[int] = ()) -> Path:
        """Write the ``people_masks`` layer file (atomically), all people or all but some, and return its path."""
        names: list[str] = [c.name for c in self.source.cameras]
        people: dict[int, layer.PersonRecord] = {i: record for i, record in self.people.items() if i not in without}
        hidden: list[int] = [i + 1 for i in without]
        with (
            ThreadPoolExecutor(ENCODE_THREADS) as pool,
            atomic_recording(path, application_id="posekit", recording_id=self.source.segment, send_properties=False, optimize=True) as recording,
        ):
            layer.log_people(recording, names, people)
            for camera, name in enumerate(names):
                finals: list[UInt8[ndarray, "256"]] = [self.table_at(camera, row) for row in range(len(self.images[camera]))]
                tables: list[UInt8[ndarray, "256"]] = [np.where(np.isin(table, hidden), 0, table).astype(np.uint8) for table in finals]
                blobs: list[bytes] = layer.relabel_all(self.images[camera], tables, pool)
                for start in range(0, len(blobs), layer.LOG_BATCH):
                    rows = slice(start, start + layer.LOG_BATCH)
                    layer.log_id_images(recording, name, blobs[rows], self.indexes(camera, rows))
                after = slice(self.frames.stop, None)
                left: int = min(len(streams[camera].times[after]) for streams in self.source.clocks.values())
                if left:
                    layer.log_unsegmented(recording, name, left, [time_column(clock, streams[camera].times[after]) for clock, streams in self.source.clocks.items()])
            for person in people:
                if person in self.positions:
                    layer.log_positions(recording, person, self.positions[person], self.indexes(0))
            layer.log_unsure(recording, self.unsure, self.indexes(0))
            layer.log_records(recording, people)
            if run is not None:
                write_run_record(recording, run.finish(layer.LAYER, self.source.segment))
        return path


def time_column(name: str, times: ndarray) -> rr.TimeColumn:
    """A time column of the clock's own kind."""
    if np.issubdtype(times.dtype, np.timedelta64):
        return rr.TimeColumn(name, duration=times)
    if np.issubdtype(times.dtype, np.datetime64):
        return rr.TimeColumn(name, timestamp=times)
    return rr.TimeColumn(name, sequence=times)


def count_evidence(passes: Sequence[Pass], final_id: Callable[[int, int, int], int | None]) -> dict[int, Evidence]:
    """What the detector says for each person, under the ids that ``final_id(camera, row, id)`` gives."""
    best: dict[tuple[int, int, int], float | None] = {}
    for p in passes:
        person: int | None = final_id(p.camera, p.frame, p.person)
        if person is not None:
            key: tuple[int, int, int] = (p.frame, p.camera, person)
            old: float | None = best.get(key)
            best[key] = p.score if old is None else old if p.score is None else max(old, p.score)
    evidence: dict[int, Evidence] = {}
    for (_, camera, person), score in best.items():
        entry: Evidence = evidence.setdefault(person, Evidence())
        entry.chances += 1
        if score is not None:
            entry.hits += 1
            entry.score_sum += score
            entry.cameras.add(camera)
    return evidence


def person_records(evidence: dict[int, Evidence], seen_frames: dict[int, int], cameras: Sequence[str]) -> dict[int, layer.PersonRecord]:
    """A record per person from the detector's evidence."""
    records: dict[int, layer.PersonRecord] = {}
    for person, found in sorted(evidence.items()):
        support: float = found.score_sum / max(found.chances, 1)
        alone: bool = len(cameras) > 1 and len(found.cameras) < 2
        records[person] = layer.PersonRecord(
            person=person,
            frames=seen_frames.get(person, 0),
            cameras=tuple(cameras[c] for c in sorted(found.cameras)),
            confidence=round(support * (0.5 if alone else 1.0), 3),
            doubtful=not is_person(found),
        )
    return records


def segment_clip(source: ClipSource, tracker: RigPeopleTracker, *, frames: range | None = None, on_frame: OnFrame | None = None) -> PeopleClip:
    """Segment the people of a clip.

    Args:
        source: The cameras and videos.
        tracker: Loaded models; its state is reset for these cameras.
        frames: Consecutive frame indices; all by default.
        on_frame: Called after every frame, for a live view or to stop.

    Returns:
        Id images, 3D tracks and the people.
    """
    wanted: range = range(source.n_frames) if frames is None else range(frames.start, min(frames.stop, source.n_frames))
    names: list[str] = [c.name for c in source.cameras]
    tracker.reset(len(names))
    timing = ClipTiming()
    reader = CatalogVideoReader(source.dataset, source.segment, source.streams, source.timeline)
    chunks: list[list[int]] = [list(wanted[i : i + DECODE_CHUNK]) for i in range(0, len(wanted), DECODE_CHUNK)]
    decoded = PrefetchedChunks(reader, chunks, tracker.device)
    images: list[list[Future[bytes]]] = [[] for _ in names]
    seen_views: list[list[dict[int, PersonView]]] = []
    fixed: list[RigCamera | None] | None = source.rig_at(wanted.start) if all(path is None for path in source.poses) and len(wanted) else None
    start: float = time.perf_counter()
    with ThreadPoolExecutor(ENCODE_THREADS, thread_name_prefix="id-png") as pool:
        for chunk, batches in zip(chunks, decoded, strict=True):
            planar: list[UInt8[Tensor, "n 3 h w"]] = [batch.permute(0, 3, 1, 2) for batch in batches]
            for row, frame in enumerate(chunk):
                began: float = time.perf_counter()
                result: FramePeople = tracker.step([batch[row] for batch in planar], fixed if fixed is not None else source.rig_at(frame))
                host: list[UInt8[ndarray, "_h _w"]] = [image.cpu().numpy() for image in result.id_images]
                timing.track += time.perf_counter() - began
                encoded: list[Future[bytes]] = [pool.submit(encode_segmentation_png, image) for image in host]
                for camera_images, blob in zip(images, encoded, strict=True):
                    camera_images.append(blob)
                seen_views.append(result.views)
                if on_frame is not None:
                    on_frame(result, [blob.result() for blob in encoded])
        waited: float = time.perf_counter()
        blobs: list[list[bytes]] = [[blob.result() for blob in camera] for camera in images]
        timing.encode_wait = time.perf_counter() - waited
    timing.total, timing.decode_wait = time.perf_counter() - start, decoded.wait_s
    boxes: list[FrameBoxes] = [[{tracker.joined.get(i, i): view.box_xyxy for i, view in views.items()} for views in cameras] for cameras in seen_views]
    repairs: Repairs = plan_repairs(boxes)
    for later, first in repairs.joined.items():
        tracker.join(later, first)
    detected: dict[int, Evidence] = count_evidence(tracker.passes, lambda _camera, _row, person: tracker.joined.get(person, person))
    found: set[int] = {i for i, evidence in detected.items() if evidence.hits}
    table: UInt8[ndarray, "256"] = np.arange(256, dtype=np.uint8)
    for later, first in tracker.joined.items():
        table[later + 1] = first + 1
    table[[value for value in range(1, 256) if int(table[value]) - 1 not in found]] = 0
    clip = PeopleClip(source, wanted, blobs, {}, {}, table, timing, repairs.moved, given=tracker.config.identity.people)
    clip.surplus = {camera: Surplus(s.first, s.passes) for camera, s in tracker.identity.surplus.items()}
    masks: list[list[dict[int, MaskView]]] = _apply_names(clip, tracker.looks, detected, seen_views)
    clip.positions, seen_frames = _places(masks)
    # The records speak of the final ids; everybody with a mask has one.
    final: dict[int, Evidence] = count_evidence(tracker.passes, clip.final_id)
    clip.people = person_records({i: final.get(i, Evidence()) for i in seen_frames}, seen_frames, names)
    clip.shared = [s for s in repairs.open if s.person in clip.people and s.extra in clip.people]
    return clip


def _apply_names(
    clip: PeopleClip, looks: Sequence[LookSample], evidence: dict[int, Evidence], seen: Sequence[Sequence[dict[int, PersonView]]]
) -> list[list[dict[int, MaskView]]]:
    """Look at the ids a second time, store the changes in the clip, and return the masks under their final ids."""

    masks: list[list[dict[int, MaskView]]] = []
    for row, cameras in enumerate(seen):
        masks.append([])
        for camera, views in enumerate(cameras):
            here: dict[int, MaskView] = {}
            for i, view in sorted(views.items(), key=lambda item: _box_area(item[1].box_xyxy)):  # of two masks with one id, the larger
                person: int | None = clip.final_id(camera, row, i)
                if person is not None:
                    here[person] = MaskView(view.box_xyxy, view.fan)
            masks[-1].append(here)
    likely: set[int] = {i for i, found in evidence.items() if is_person(found)}
    named: list[LookSample] = [
        sample._replace(person=person) for sample in looks if (person := clip.final_id(sample.camera, sample.frame, sample.person)) is not None
    ]
    result: SecondLook = look_again(
        [[{i: view for i, view in views.items() if i in likely} for views in cameras] for cameras in masks], named, people=clip.given
    )
    clip.doubts, clip.crowded = result.doubts, result.crowded
    for (row, camera, mask), person in result.names.items():
        clip.names.setdefault((camera, row), {})[mask] = person
    for (camera, row), changes in clip.names.items():
        before: dict[int, MaskView] = masks[row][camera]
        after: dict[int, MaskView] = {i: view for i, view in before.items() if i not in changes}
        for mask, person in changes.items():
            if person not in after or _box_area(before[mask].box_xyxy) > _box_area(after[person].box_xyxy):
                after[person] = before[mask]
        masks[row][camera] = after
    return masks


def _box_area(box: Float32[ndarray, "4"]) -> float:
    return float((box[2] - box[0]) * (box[3] - box[1]))


def _places(masks: Sequence[Sequence[dict[int, MaskView]]]) -> tuple[dict[int, Float32[ndarray, "n 3"]], dict[int, int]]:
    """Per person the 3D centre on every frame (NaN where unknown), and the number of frames with a mask."""
    positions: dict[int, Float32[ndarray, "n 3"]] = {}
    frames: dict[int, int] = {}
    for row, cameras in enumerate(masks):
        for person in sorted({i for views in cameras for i in views}):
            frames[person] = frames.get(person, 0) + 1
            point: Float64[ndarray, "3"] | None = meeting_point([view.fan for views in cameras if (view := views.get(person)) is not None and view.fan is not None])
            if point is not None:
                positions.setdefault(person, np.full((len(masks), 3), np.nan, dtype=np.float32))[row] = point
    return positions, frames


def is_person(evidence: Evidence) -> bool:
    """Whether the detector clearly supports a person over the clip, rather than a mannequin or a loose limb.

    False is a doubt, not a verdict: a camera operator with a hidden face has the support of a mannequin.

    Nothing here looks at motion, so somebody who stands still stays. The detector must be surer of a person whom no second
    camera confirms.
    """
    support: float = evidence.score_sum / max(evidence.chances, 1)
    return support >= (MIN_SUPPORT if len(evidence.cameras) > 1 else MIN_SUPPORT_ALONE)
