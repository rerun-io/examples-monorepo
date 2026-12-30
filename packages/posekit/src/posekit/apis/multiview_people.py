"""Find and segment every person in a segment's synchronized cameras, with one id per person, as a ``people_masks`` layer."""

from dataclasses import dataclass, field
from pathlib import Path

from rerun.catalog import CatalogClient, DatasetEntry
from simplecv.catalog_layers import LocalSegment, register_layer, serve_local_segment
from simplecv.catalog_rig_layout import CatalogCamera
from simplecv.run_record import RunStart, start_run

from posekit.multiview_people.clip import ClipSource, PeopleClip, default_cameras, segment_cameras, segment_clip
from posekit.multiview_people.layer import LAYER
from posekit.multiview_people.rig_tracker import RigPeopleTracker, RigTrackerConfig


@dataclass
class MultiviewPeopleConfig:
    """Segment the people of one recording in all its cameras."""

    output_dir: Path
    """The layer file is ``<output_dir>/<segment>.rrd``."""
    dataset: str | None = None
    """Catalog dataset, read with ``segment`` from ``catalog_url``."""
    segment: str | None = None
    """Segment of ``dataset``."""
    catalog_url: str = "rerun+http://127.0.0.1:51235"
    """Catalog that holds ``dataset``."""
    rrd: Path | None = None
    """A recording file instead of ``dataset`` and ``segment``."""
    cameras: tuple[str, ...] = ()
    """Cameras to use, e.g. ``rig_01/cam_00``. Default: all fixed calibrated cameras; one alone works too."""
    start: int = 0
    """First frame."""
    end: int | None = None
    """Frame after the last."""
    timeline: str = "video_time"
    """Clock on which the frames are read; the layer gets every clock of the videos."""
    register: bool = False
    """Register the layer on the catalog when it is written."""
    drop_doubtful: bool = False
    """Leave out the ids that the detector supports only weakly. Mostly mannequins, machines and loose limbs, but a real
    person far away whom one camera sees can be among them, so by default they are written and marked."""
    tracker: RigTrackerConfig = field(default_factory=RigTrackerConfig)
    """Detector, identity and mask options."""


def pick_cameras(dataset: DatasetEntry, segment: str, names: tuple[str, ...]) -> list[CatalogCamera]:
    """The named cameras, or the default ones.

    Raises:
        ValueError: If a name is not a calibrated camera of the segment.
    """
    available: list[CatalogCamera] = segment_cameras(dataset, segment)
    if not names:
        return default_cameras(available)
    by_name: dict[str, CatalogCamera] = {c.name: c for c in available}
    unknown: list[str] = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"no calibrated camera {unknown} in {segment!r}; it has {list(by_name)}")
    return [by_name[name] for name in names]


def main(config: MultiviewPeopleConfig) -> None:
    """Write the layer and print the people and the speed.

    Raises:
        ValueError: Unless exactly one of ``rrd`` and ``dataset`` + ``segment`` names the source, or when a part of a clip is to be registered.
    """
    run: RunStart = start_run(config, source=Path(__file__))
    if (config.rrd is None) == (config.dataset is None or config.segment is None):
        raise ValueError("name the recording with --dataset and --segment, or with --rrd")
    if config.register and (config.start != 0 or config.end is not None):
        raise ValueError("--register replaces the segment's layer, so it takes the whole clip: leave out --start and --end")
    if config.rrd is None:
        assert config.dataset is not None and config.segment is not None
        dataset: DatasetEntry = CatalogClient(config.catalog_url).get_dataset(name=config.dataset)
        path: Path = write_layer(config, dataset, config.segment, run)
        if config.register:
            register_layer(dataset, [path], LAYER)
            print(f"registered as layer {LAYER} of {config.segment}")
        return
    if config.register:
        raise ValueError("--register needs --dataset and --segment")
    local: LocalSegment
    with serve_local_segment(config.rrd, {}, dataset="base") as local:
        write_layer(config, local.dataset, local.segment, run)


def write_layer(config: MultiviewPeopleConfig, dataset: DatasetEntry, segment: str, run: RunStart) -> Path:
    """Segment one segment and write its layer file."""
    if Path(segment).name != segment:
        raise ValueError(f"segment id {segment!r} must not contain path separators")
    source: ClipSource = ClipSource.open(dataset, segment, pick_cameras(dataset, segment, config.cameras), config.timeline)
    print(f"{segment}: {source.n_frames} frames of {len(source.cameras)} cameras")
    tracker = RigPeopleTracker(len(source.cameras), config.tracker)
    end: int = source.n_frames if config.end is None else config.end
    clip: PeopleClip = segment_clip(source, tracker, frames=range(config.start, end))
    path: Path = clip.write(config.output_dir.resolve() / f"{segment}.rrd", run, without=clip.doubtful if config.drop_doubtful else ())
    for record in clip.people.values():
        note: str = "" if not record.doubtful else ", doubtful" + (": left out" if config.drop_doubtful else "")
        print(f"  {record.name}: {record.frames} frames, {len(record.cameras)} cameras, confidence {record.confidence:.2f}{note}")
    for line in clip.warnings:
        print(f"  check: {line}")
    fps: float = len(clip.frames) / max(clip.timing.total, 1e-9)
    print(f"{fps:.1f} framesets/s ({fps * len(source.cameras):.0f} images/s): {clip.timing}")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path
