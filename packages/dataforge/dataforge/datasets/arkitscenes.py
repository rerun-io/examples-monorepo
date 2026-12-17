"""ARKitScenes (Apple, 2021): iPad Pro room captures -> base, video_wide, video_ultrawide, depth and gt layers per capture.

The raw release is per-capture folders on Apple's CDN (``arkitscenes_cdn``): ``<video_id>.mov`` holds both videos (wide
1920x1440 at 60 Hz, ultrawide 640x480) and every timed-metadata stream (clocks, calibration, poses, IMU); beside it
ship the 256x192 ARKit depth and confidence PNGs, per-frame intrinsics, the 10 Hz trajectory, the ARKit mesh and the
3DOD box annotations. Moved from ``packages/arkitscenes-download`` (its ingest), entity paths now exoego:v2:

* ``base``: the rig (``world_T_rig`` at the wide video's 60 Hz), the wide and ultrawide cameras (per-frame K, exoego §6.2,
  and per-frame Brown-Conrady fit of Apple's lens polynomial), the IMU and the capture properties.
* ``video_wide``, ``video_ultrawide``: each camera's AV1 video at its ``pinhole/video`` path. Video is most of the bytes
  and rarely changes, so rewrites of the base's metadata don't move it.
* ``depth``: the ARKit depth camera ``cam_02`` (exoego §4 ``kind = "depth"``): depth as a 10-bit ``DepthVideoStream``
  and confidence as an ``EncodedSegmentationImage`` (lossless indexed PNG).
* ``gt``: the ARKit mesh (``/world/gt/env_mesh``) and the 3DOD boxes (``/world/gt/boxes``, exoego §17).

Every image is turned upright by the quarter turns gravity measures, and so are its calibration and the poses. What was
measured and decided is in ``packages/dataforge/docs/arkitscenes.md``.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar

import rerun as rr
import rerun.blueprint as rrb
from arkitscenes_download.paths import DATASET

from dataforge import paths, transports, writing
from dataforge.datasets.arkitscenes_blueprint import ca1m_layout, capture_layout, card, gauss_surf_layout, promptda_layout
from dataforge.datasets.arkitscenes_cdn import (
    METADATA_FILE,
    MISSING_3DOD_VIDEO_IDS,
    STREAMS,
    PlannedDownload,
    VideoMetadata,
    asset_jobs,
    asset_to_filename,
    asset_url,
    fetch_assets,
    fetch_metadata,
    load_metadata,
    plan_video_downloads,
    unpack,
)
from dataforge.datasets.arkitscenes_layers import (
    ULTRAWIDE,
    VIDEO_LAYERS,
    WIDE,
    CaptureVideos,
    transcode_videos,
    write_base,
    write_depth,
    write_gt,
    write_video,
)
from dataforge.datasets.arkitscenes_source import Capture, read_capture
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.identity import SequenceIdentity
from dataforge.video_encoding import work_dir

FOLDS: tuple[str, ...] = ("Training", "Validation")
"""The release's split folders under the raw root."""
ASSETS: tuple[str, ...] = (
    "mov",
    "annotation",
    "mesh",
    "lowres_wide.traj",
    "confidence",
    "lowres_depth",
    "lowres_wide_intrinsics",
    "ultrawide_intrinsics",
)
"""The raw assets ``download`` fetches and ``convert`` reads (``docs/arkitscenes.md`` lists the rest)."""


BASE_ASSETS: tuple[str, ...] = ("mov", "lowres_wide.traj", "lowres_depth", "lowres_wide_intrinsics", "ultrawide_intrinsics")
"""What the base layer reads: the MOV, the trajectory, the depth file names (clock recovery) and both pincam folders.
The mesh, the 3DOD annotation and the confidence maps feed only the gt and depth layers."""

FOLDER_SUFFIXES: dict[str, str] = {"confidence": ".png", "lowres_depth": ".png", "lowres_wide_intrinsics": ".pincam", "ultrawide_intrinsics": ".pincam"}
"""The folders ``convert`` reads and the one file type it reads from each (``read_capture``)."""


def required_files(video_id: str) -> tuple[str, ...]:
    """The capture-relative files and folders ``convert`` reads."""
    return (f"{video_id}.mov", f"{video_id}_3dod_annotation.json", f"{video_id}_3dod_mesh.ply", "lowres_wide.traj", *FOLDER_SUFFIXES)


def base_required_files(video_id: str) -> tuple[str, ...]:
    """The capture-relative patterns a base-only rebuild reads: each base folder extracted or still zipped."""
    return (f"{video_id}.mov", "lowres_wide.traj", *(f"{folder}*" for folder in BASE_ASSETS if folder in FOLDER_SUFFIXES))


@dataclass
class ArkitscenesConfig(DataforgeDatasetConfig):
    """ARKitScenes raw captures: ``--sequences`` takes video ids."""

    command: ClassVar[str] = DATASET
    """Registry key and CLI subcommand: the recording-id prefix of the layer contract (``arkitscenes_download.paths``)."""
    _target: type = field(default_factory=lambda: ArkitscenesDataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "arkitscenes")
    """Raw root, laid out as Apple's ``raw/`` folder: ``metadata.csv`` and ``<fold>/<video_id>/``. ``dataforge-convert``
    deletes a converted capture's files unless ``--keep-raw``."""
    base_only: bool = False
    """Rebuild the base layer alone: fetch only ``BASE_ASSETS``, keep their zips packed (the base reads the depth names and
    the pincam values straight from them) and write no other layer."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Two of the 11 captures the port was validated on, 1.49 GB of download (``HEAD`` sizes, 2026-12-07)."""
        return (
            "47430408",  # the smallest (0.32 GB), portrait (sky_direction Left)
            "47332195",  # landscape (Down), the hard case: hidden pre-roll and a moving lens polynomial (1.17 GB)
        )


class ArkitscenesDataset(DataforgeDataset[ArkitscenesConfig, Path]):
    """Converts ARKitScenes captures into a base, two video, a depth and a gt layer each."""

    _asset_urls: dict[str, list[str]]
    """Each listed capture's asset URLs, set by ``remote_sequences``; ``row_size`` ``HEAD``s them."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, VIDEO_LAYERS[WIDE], VIDEO_LAYERS[ULTRAWIDE], paths.DEPTH_LAYER, paths.GT_LAYER)
    trail_rigs: ClassVar[tuple[int, ...]] = (0,)
    """The iPad: its head trail comes from ``dataforge-trail``."""
    trail_follow: ClassVar[bool] = True
    """The segment layouts' Now view rides the iPad's follow frame (``arkitscenes_blueprint.CHASE``)."""
    download_selects = True
    """``download()`` fetches the selected captures, every capture of ``metadata.csv`` when unset."""

    def __init__(self, config: ArkitscenesConfig) -> None:
        super().__init__(config)
        if config.base_only:
            self.layers = (paths.BASE_LAYER,)

    @property
    def assets(self) -> tuple[str, ...]:
        """The raw assets this run fetches and reads."""
        return BASE_ASSETS if self.config.base_only else ASSETS

    @cached_property
    def metadata(self) -> dict[str, VideoMetadata]:
        """``metadata.csv`` by video id."""
        csv_path: Path = self.config.root / METADATA_FILE
        if not csv_path.is_file():
            raise FileNotFoundError(f"no {METADATA_FILE} in {self.config.root}; run `dataforge-download arkitscenes` first")
        return load_metadata(csv_path)

    final_per_raw: ClassVar[float] = 0.287
    """Measured 2026-12-07 on the 11 captures the port was validated on (``~/data/arkitscenes/dataforge-final2/rrd/timing/convert.jsonl``,
    base + depth + gt, video still in base) against the ``HEAD`` sizes of their ``ASSETS``: 2.17 GB of layers from 7.58 GB."""

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every capture of ``metadata.csv`` (fetched when absent) that download fetches, without sizes: ``row_size`` ``HEAD``s
        one capture's ``ASSETS`` when a tier reaches it (the whole release is about 40,000 ``HEAD`` requests, 4 min).

        Grouped by ``visit_id``, the venue (one room, several captures): a tier spreads over rooms, not over captures of one room.
        """
        metadata: dict[str, VideoMetadata] = load_metadata(fetch_metadata(self.config.root))
        captures: list[VideoMetadata] = [row for row in metadata.values() if row.video_id not in MISSING_3DOD_VIDEO_IDS]
        names: list[list[str]] = [[name for asset in self.assets if (name := asset_to_filename(row.video_id, asset, row)) is not None] for row in captures]
        self._asset_urls = {row.video_id: [asset_url(row, name) for name in files] for row, files in zip(captures, names, strict=True)}
        return [
            RemoteSequence(
                key=row.video_id,
                size_bytes=None,
                files=tuple(f"{row.fold}/{row.video_id}/{name.removesuffix('.zip')}" for name in files),
                group=row.visit_id,
            )
            for row, files in zip(captures, names, strict=True)
        ]

    def row_size(self, row: RemoteSequence) -> int:
        """One capture's bytes: its assets ``HEAD``ed together."""
        return sum(meta.size_bytes or 0 for meta in transports.http_head_many(self._asset_urls[row.key]))

    def planned(self) -> dict[str, list[PlannedDownload]]:
        """``metadata.csv`` (fetched when absent), then each selected capture's pending ``ASSETS`` by video id (every capture
        when unset); the captures Apple never released a mesh, annotation and trajectory for are skipped."""
        metadata: dict[str, VideoMetadata] = load_metadata(fetch_metadata(self.config.root))
        selected: tuple[str, ...] = self.config.sequences if self.config.sequences is not None else tuple(metadata)
        unknown: list[str] = [video_id for video_id in selected if video_id not in metadata]
        if unknown:
            raise ValueError(f"arkitscenes: {unknown} are not in {METADATA_FILE}")
        for video_id in selected:
            if video_id in MISSING_3DOD_VIDEO_IDS:
                print(f"skip {video_id}: Apple never released its mesh, annotation and trajectory")
        return {
            video_id: plan_video_downloads(metadata[video_id], self.assets, self.config.root, packed=self.config.base_only)
            for video_id in selected
            if video_id not in MISSING_3DOD_VIDEO_IDS
        }

    def download(self) -> None:
        """Fetch ``metadata.csv`` and each selected capture's ``ASSETS``; rerunning skips what is already there.

        Raises:
            RuntimeError: Some transfers failed (named per capture), after every capture was tried; rerun to resume.
        """
        plans: list[PlannedDownload] = [plan for captures in self.planned().values() for plan in captures]
        failed: dict[str, list[str]] = fetch_assets(plans, extract=not self.config.base_only)
        print(f"arkitscenes: {len(plans)} asset(s) fetched, {sum(map(len, failed.values()))} failed")
        if failed:
            raise RuntimeError(f"arkitscenes: transfers failed for {len(failed)} capture(s), rerun to resume: {failed}")

    def remote_files(self) -> transports.RemoteFiles:
        """One row per capture: its pending ``ASSETS`` (sized by ``HEAD``), the zips extracted as the capture lands.

        Raises:
            RuntimeError: Some ``HEAD`` failed after its retries (named per capture); nothing was fetched.
        """
        planned: dict[str, list[PlannedDownload]] = self.planned()
        plans: dict[Path, PlannedDownload] = {plan.dst_path: plan for captures in planned.values() for plan in captures}
        jobs, failed = asset_jobs(list(plans.values()))
        if failed:
            raise RuntimeError(f"arkitscenes: HEAD failed for {dict(failed)}; rerun")
        rows: dict[str, list[transports.FetchJob]] = {video_id: [] for video_id in planned}
        for job in jobs:
            rows[plans[job.dest].video_id].append(job)
        if self.config.base_only:  # the base reads its zips packed
            return transports.RemoteFiles(rows, streams=STREAMS)
        return transports.RemoteFiles(rows, streams=STREAMS, unpack=lambda key: [unpack(plans[job.dest]) for job in rows[key]])

    def discover(self) -> list[tuple[SequenceIdentity, Path]]:
        """Every capture folder under the fold folders that holds every file ``convert`` reads."""
        found: list[tuple[SequenceIdentity, Path]] = []
        for fold in FOLDS:
            fold_dir: Path = self.config.root / fold
            if not fold_dir.is_dir():
                continue
            for source in sorted(path for path in fold_dir.iterdir() if path.is_dir()):
                required: tuple[str, ...] = base_required_files(source.name) if self.config.base_only else required_files(source.name)
                missing: list[str] = transports.local_verify(source, required=required)
                if missing:
                    print(f"skip {source.name}: missing {missing[0]}")
                    continue
                found.append((SequenceIdentity(self.config.name, (source.name,)), source))
        return found

    def raw_files(self, identity: SequenceIdentity, source: Path) -> tuple[Path, ...]:
        """The files ``convert`` reads, nothing else: optional assets (``highres_depth``, ``wide``), unrelated files and the
        shared ``metadata.csv`` stay."""
        names: tuple[str, ...] = base_required_files(source.name) if self.config.base_only else required_files(source.name)
        files: list[Path] = [source / name for name in names if name.rstrip("*") not in FOLDER_SUFFIXES]
        for folder, suffix in FOLDER_SUFFIXES.items():
            if self.config.base_only and folder not in BASE_ASSETS:
                continue
            packed: Path = source / f"{folder}.zip"
            files.extend([packed] if packed.is_file() and not (source / folder).is_dir() else sorted((source / folder).glob(f"*{suffix}")))
        return tuple(files)

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        """Read the capture's clocks and calibration once, then write each pending layer."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root, source])
        if not pending:
            return targets[paths.BASE_LAYER]
        with self.timer.stage("fetch"):
            capture: Capture = read_capture(source, self.metadata[source.name])
        self.timer.capture_s = float(capture.wide_frame_times_s[-1] - capture.wide_frame_times_s[0])
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda recording: write_base(recording, capture, identity, self.timer),
            paths.DEPTH_LAYER: lambda recording: write_depth(recording, capture),
            paths.GT_LAYER: lambda recording: write_gt(recording, capture),
        }
        with work_dir("arkitscenes-") as work:
            if set(VIDEO_LAYERS.values()) & set(pending):  # only the video layers need the transcode
                videos: CaptureVideos = transcode_videos(capture, work, self.timer)
                writers[VIDEO_LAYERS[WIDE]] = lambda recording: write_video(recording, capture, videos, WIDE)
                writers[VIDEO_LAYERS[ULTRAWIDE]] = lambda recording: write_video(recording, capture, videos, ULTRAWIDE)
            self.write_layers(identity, targets, pending, writers, base_blueprint=capture_layout(portrait=capture.portrait))
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        """The layout for either orientation (landscape shares, the depth pane bounded for both): Apple's ``sky_direction``
        makes 2,732 of the 5,071 captures landscape (``Up``/``Down``) and 2,335 portrait (``Left``/``Right``); measured
        gravity made 5 of the 11 validation captures landscape. Each base layer embeds the exact layout of its own orientation."""
        return capture_layout(portrait=None)

    def table_blueprint(self) -> rrb.Blueprint:
        """Card: the decimated mesh, the trail, the boxes and the wide camera's frustum beside the wide video (``card``)."""
        return card()

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        """The layouts of the layers other packages stack on, for either orientation."""
        return [
            ("with CA-1M", ca1m_layout(portrait=None)),
            ("with PromptDA", promptda_layout(portrait=None)),
            ("with gauss-surf", gauss_surf_layout(portrait=None)),
        ]

    def table_fields(self) -> writing.TableFields:
        cards: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:split", "split"),
            writing.TableField("property:capture:orientation", "orientation"),
            writing.TableField("property:capture:num_frames", "frames"),
        )
        return writing.TableFields(
            cards=cards,
            table=(
                writing.TableField("property:capture:video_id", "video"),
                *cards,
                writing.TableField("property:capture:visit_id", "visit"),
                writing.TableField("property:capture:pose_source", "pose source"),
                writing.TableField("property:faro:has_scans", "laser scans"),
            ),
            sort_by="property:capture:video_id",
        )
