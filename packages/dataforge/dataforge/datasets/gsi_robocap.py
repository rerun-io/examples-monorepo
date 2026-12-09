"""GSI RoboCap-10k: one public rrd per episode, repacked into the exoego:v2 layout.

RoboCap-10k (1,378,462 episodes, ~128 TB) is public: a manifest and one rrd per episode, plain GET, sha256 in the
manifest. An episode holds the partner release's ``hands.rrd`` and ``slam.rrd`` content in one file, which the GSI
reader and layer writers turn into layers (``dataforge.gsi.source``, ``dataforge.gsi.layers``); this module adds the download,
the timed captions as an ``actions`` layer, the typed extras as properties, and the SOMA-X ``hand_mesh`` layer in the blueprint.
GSI ships no hand vertices here: the ``dataforge-soma-x`` step poses GSI's MANO parameters and fits SOMA-X hands to them
(``gsi_robocap_hands``). Download keeps the raw files as shipped; convert never deletes them. See docs/gsi-robocap.md.
"""

import hashlib
import os
import re
import shutil
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Int64
from numpy import ndarray

from dataforge import actions, blueprints, paths, schema, soma_x, transports, writing
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.gsi_robocap_hands import SOURCE_ENCODING, SOURCE_MODEL
from dataforge.datasets.gsi_robocap_source import DownloadedEpisode, Extras, ManifestRow, manifest_rows, read_extras
from dataforge.gsi.layers import (
    POSE_LAYER,
    trail_overrides,
    write_base_layer,
    write_pose_layer,
    write_projections_layer,
)
from dataforge.gsi.source import RIG, SIDES, VIEWS, Episode, Streams, episode_streams, read_episode, shipped_store
from dataforge.identity import SequenceIdentity

PUBLIC_URL: str = "https://public.rrd.store"
"""The public bucket: ``RoboCap-10k/manifest.parquet`` and every episode's ``rrd_key``."""
MANIFEST_KEY: str = "RoboCap-10k/manifest.parquet"
"""Object key of the release manifest inside the public bucket."""
BUCKET_FETCH: transports.RangeFetchConfig = transports.RangeFetchConfig(
    stall_timeout_s=10.0, min_rate_bytes_per_s=2.0 * 1024 * 1024, min_rate_grace_s=2.0, hedge_delay_s=2.5, retry_backoff_s=(0.2, 0.5, 1.5)
)
"""The public bucket's transfer tuning: a range below 2 MB/s for 2 s of its body is cancelled and tried again (not a failure;
after two such aborts it runs without the floor, as when the shared uplink is slow for every stream), one still running after
2.5 s gets a racing request, and retries wait 0.2-1.5 s, so one slow stream never holds the run (docs/gsi-robocap.md)."""
MANIFEST_CACHE_ENV: str = "DATAFORGE_MANIFEST_CACHE_DIR"
"""Environment variable overriding the local manifest cache directory (empty string disables caching)."""
PANE_ORDER: tuple[int, ...] = (2, 3, 0, 1, 4, 5)
"""The panes in eye, front and side pairs, left before right."""
FOLLOW_EYE: rrb.EyeControls3D = blueprints.headset_eye_controls((0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
"""A chase eye in the rig frame (left_front's RDF frame: forward +z, up -y), aimed down at the hands."""
HAND_LABEL: str = f"SOMA-X hands ({soma_x.LOD.upper()})"
"""How the views name the hand meshes they show."""
ACTION_LEVELS: tuple[str, ...] = ("high_level", "low_level")
"""``/task/actions/<level>``: GSI's high-level task and low-level step of each caption unit."""


MANIFEST_VERSION_ATTEMPTS: int = 3
"""Fetches of the manifest that may each find a new version midway (``transports.RemoteChanged``) before giving up."""


def default_manifest_cache_dir() -> Path | None:
    """Default local cache directory for ``manifest.parquet``; ``DATAFORGE_MANIFEST_CACHE_DIR=''`` disables it."""
    override: str | None = os.environ.get(MANIFEST_CACHE_ENV)
    if override is not None:
        return Path(override) if override else None
    return Path.home() / ".cache/dataforge/gsi-robocap"


def _manifest_cache_prefix(manifest_url: str) -> str:
    """``manifest-<url tag>-``: every cached version of one manifest URL starts with it."""
    return f"manifest-{hashlib.sha256(manifest_url.encode()).hexdigest()[:12]}-"


def _manifest_cache_filename(manifest_url: str, *, key: str, size_bytes: int | None) -> str:
    safe_key: str = re.sub(r"[^0-9A-Za-z._-]+", "_", key).strip("_")[:80] or "manifest"
    size_part: str = f"-{size_bytes}" if size_bytes is not None else ""
    return f"{_manifest_cache_prefix(manifest_url)}{safe_key}{size_part}.parquet"


def fetch_manifest(
    url: str,
    dest: Path,
    *,
    cache_dir: Path | None = None,
    workers: int = 8,
    timeout_s: float = 60.0,
    range_config: transports.RangeFetchConfig = BUCKET_FETCH,
) -> Path:
    """A local copy of ``manifest.parquet``, fetched once in parallel ranges (``transports.http_fetch_parallel``), mode 644.

    * ``dest`` already on disk is used as it is, with no network call.
    * With ``cache_dir`` and a remote ``ETag``, the copy is the cache's (keyed by ETag and size), fetched into it on a miss;
      every range is bound to that ETag, so the cached bytes are that version's, and older versions of it are deleted.
    * Otherwise it is fetched into ``dest``.
    """
    if dest.is_file():
        return dest
    manifest_url: str = f"{url.rstrip('/')}/{MANIFEST_KEY}"
    for attempt in range(1, MANIFEST_VERSION_ATTEMPTS + 1):
        meta: transports.RemoteFileMeta = transports.http_head(manifest_url, timeout_s=min(timeout_s, 30.0))
        local: Path = dest
        if cache_dir is not None and meta.etag is not None:
            local = cache_dir / _manifest_cache_filename(manifest_url, key=meta.etag, size_bytes=meta.size_bytes)
            if local.is_file() and (meta.size_bytes is None or local.stat().st_size == meta.size_bytes):
                return local
        try:
            with writing.atomic_write(local) as temp:
                transports.http_fetch_parallel(manifest_url, dest=temp, workers=workers, timeout_s=timeout_s, meta=meta, config=range_config)
        except transports.RemoteChanged as changed:  # a new release mid-fetch: start again from its HEAD
            if attempt == MANIFEST_VERSION_ATTEMPTS:
                raise
            print(f"  warning: {changed}; fetching the manifest again")
            continue
        if local != dest:  # earlier versions of this manifest in the cache (~200 MB each) are not read again
            for stale in local.parent.glob(f"{_manifest_cache_prefix(manifest_url)}*.parquet"):
                if stale != local:
                    stale.unlink(missing_ok=True)
        return local
    raise AssertionError("unreachable: the last attempt returns or raises")


@dataclass
class GsiRobocapConfig(DataforgeDatasetConfig):
    """GSI's public RoboCap-10k; every verb works on the episodes named in ``sequences`` (episode ids) and ``episodes_file``.
    Download and ingest need them (the whole release is ~128 TB); convert takes every downloaded episode without."""

    command: ClassVar[str] = "gsi-robocap"
    """CLI name."""
    _target: type = field(default_factory=lambda: GsiRobocapDataset)
    """Dataset constructor."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "robocap-10k")
    """Raw root: ``manifest.parquet`` and ``episodes/<episode_id>.rrd`` as shipped; convert reads them and leaves them."""
    url: str = PUBLIC_URL
    """The public bucket."""
    download_jobs: int = 32
    """Concurrent HTTP streams across episodes and 32 MiB ranges (32 streams saturates the ~600 MB/s bucket plateau)."""
    manifest_cache_dir: Path | None = field(default_factory=default_manifest_cache_dir)
    """Local cache directory for ``manifest.parquet``, keyed by the remote ETag; None disables it."""
    episodes_file: Path | None = None
    """Text file of episode ids, one per line, added to ``sequences``. Read when the episodes are, so a run record holds the
    path, not the ids (a corpus-scale list would land in every layer's run record)."""

    def episodes(self) -> tuple[str, ...] | None:
        """``sequences`` and the ids of ``episodes_file``, each once, in order; None when neither names one."""
        listed: list[str] = [] if self.episodes_file is None else [line.strip() for line in self.episodes_file.read_text().splitlines() if line.strip()]
        if self.sequences is None and self.episodes_file is None:
            return None
        return tuple(dict.fromkeys((*(self.sequences or ()), *listed)))

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Three cheap episodes, 107 MB. 150 sampled converted episodes showed no format variant (one ``view_set``, GOP 33,
        ``frame_version`` 1, no SLAM gap; 2026-12-07), so the picks cover size and the golden test instead."""
        return (
            "ep_3f53fad503ec2d1fbe05c478",  # the smallest of the manifest (7.0 MB)
            "ep_733a70f77294db6733d79ae3",  # 34.7 MB, the golden MANO-against-GSI-joints episode (tests/test_gsi_robocap_real.py)
            "ep_b040be49e221a7dc51359fdb",  # the median size (65 MB)
        )


class GsiRobocapDataset(DataforgeDataset[GsiRobocapConfig, DownloadedEpisode]):
    """One catalog dataset in the exoego:v2 layout; one segment per episode."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, POSE_LAYER, paths.PROJECTIONS_LAYER, paths.ACTIONS_LAYER, paths.HAND_MESH_LAYER)
    optimized_layers: ClassVar[tuple[str, ...]] = (POSE_LAYER, paths.PROJECTIONS_LAYER, paths.ACTIONS_LAYER)
    gpu_layers: ClassVar[tuple[str, ...]] = (paths.HAND_MESH_LAYER,)
    """Layers the GPU ``dataforge-soma-x`` step writes; convert leaves them."""
    selects_in_discover = True
    """``discover()`` keeps the downloaded episodes whose id is selected."""
    download_selects = True
    """``download()`` fetches only the selected episodes, and refuses to run without a selection."""

    @property
    def manifest_path(self) -> Path:
        """The public manifest, fetched once into the raw root."""
        return self.config.root / "manifest.parquet"

    def episode_files(self) -> list[Path]:
        """Every downloaded episode rrd."""
        return sorted((self.config.root / "episodes").glob("*.rrd"))

    def load_manifest(self, episodes: Sequence[str] | None, *, keep: bool = True) -> dict[str, ManifestRow]:
        """The manifest rows of ``episodes`` (every row when None), by id; the manifest is fetched once (``fetch_manifest``).

        With ``keep`` the file stays at ``manifest_path``, where ``discover`` reads it. Without, the rows come from the manifest
        cache's copy, and a copy fetched into ``manifest_path`` (no cache) is deleted once they are read."""
        existed: bool = self.manifest_path.is_file()
        path: Path = fetch_manifest(
            self.config.url, self.manifest_path, cache_dir=self.config.manifest_cache_dir, workers=min(self.config.download_jobs, 16)
        )
        if keep and path != self.manifest_path:
            with writing.atomic_write(self.manifest_path) as temp:
                shutil.copyfile(path, temp)
        rows: dict[str, ManifestRow] = {row.episode_id: row for row in manifest_rows(path, episodes)}
        if not keep and not existed and path == self.manifest_path:
            path.unlink()
        return rows

    def iter_download(
        self,
        rows: Sequence[ManifestRow],
        dest_dir: Path,
        *,
        admit: Callable[[ManifestRow], bool] | None = None,
        on_failure: Callable[[ManifestRow, Exception], None] | None = None,
        report: transports.FetchReport | None = None,
    ) -> Generator[DownloadedEpisode, None, None]:
        """Download the episodes of ``rows`` into ``dest_dir`` as ``<episode_id>.rrd`` and yield each one as it lands.

        Episodes go largest first over ``download_jobs`` keep-alive HTTP streams, in parallel byte ranges with hedged retries;
        each is checked against its row's size and sha256 on the way in, then takes its name (mode 644). An episode already
        there with its row's bytes is yielded without a transfer.

        * ``admit(row)`` is asked (never blocking) before each episode starts; False holds it back for now while the started
          episodes go on (back-pressure for a staging byte budget).
        * Without ``on_failure`` the first episode that fails for good stops the download and raises; with it, that episode
          goes to ``on_failure(row, error)`` and the others go on.
        """
        row_by_dest: dict[Path, ManifestRow] = {dest_dir / f"{row.episode_id}.rrd": row for row in rows}
        jobs: list[transports.FetchJob] = [
            transports.FetchJob(f"{self.config.url}/{row.rrd_key}", dest, transports.FileIntegrity(row.rrd_bytes, "sha256", row.rrd_sha256))
            for dest, row in row_by_dest.items()
        ]
        for result in transports.iter_verified_many(
            jobs,
            workers=self.config.download_jobs,
            report=report,
            config=BUCKET_FETCH,
            admit=None if admit is None else lambda job: admit(row_by_dest[job.dest]),
            on_failure=None if on_failure is None else lambda failed: on_failure(row_by_dest[failed.job.dest], failed.error),
        ):
            yield DownloadedEpisode(result.job.dest, row_by_dest[result.job.dest])

    def download(self) -> None:
        """Fetch the manifest, then every selected episode not already on disk with the manifest's size and sha256."""
        named: tuple[str, ...] | None = self.config.episodes()
        if not named:
            raise ValueError(f"{self.config.command}: name the episodes with --sequences or --episodes-file; the whole release is ~128 TB")
        selected: list[str] = list(named)
        rows: dict[str, ManifestRow] = self.load_manifest(selected)
        unknown: list[str] = sorted(set(selected) - set(rows))
        if unknown:
            raise ValueError(f"{self.config.command}: the manifest has no episode(s) {unknown}")
        report: transports.FetchReport = transports.FetchReport()
        for _ in self.iter_download([rows[episode] for episode in selected], self.config.root / "episodes", report=report):
            pass
        print(f"{self.config.command}: {report.summary()}")

    final_per_raw: ClassVar[float] = 1.06
    """Measured 2026-12-07 on NAS ``dataforge-rrd/gsi-robocap`` (timing of 2026-11-30) against the manifest's ``rrd_bytes``:
    the CPU layers wrote 1,010.8 GB for 11,231 episodes of 1,000.6 GB (x1.010), and ``hand_mesh`` 9.4 GB for 2,010 episodes
    of 176.7 GB (x0.053)."""

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every episode of the manifest, fetched first when it is not on disk, grouped by the manifest's ``task``: free text
        with 714,554 distinct values (2026-12-07), so a tier draws episodes across tasks instead of from one activity."""
        return [
            RemoteSequence(row.episode_id, row.rrd_bytes, (f"episodes/{row.episode_id}.rrd",), group=row.task) for row in self.load_manifest(None).values()
        ]

    def identity(self, episode_id: str) -> SequenceIdentity:
        return SequenceIdentity(self.config.name, (episode_id,))

    def raw_files(self, identity: SequenceIdentity, source: DownloadedEpisode) -> tuple[Path, ...]:
        """The episode as shipped, and the shared manifest."""
        return (source.rrd, self.manifest_path)

    def discover(self) -> list[tuple[SequenceIdentity, DownloadedEpisode]]:
        """Every downloaded episode, or the selected ones, each with its manifest row (one manifest read for the whole run).

        Raises:
            ValueError: A downloaded episode has no manifest row.
        """
        named: tuple[str, ...] | None = self.config.episodes()
        selected: set[str] | None = None if named is None else set(named)
        files: list[Path] = [path for path in self.episode_files() if selected is None or path.stem in selected]
        if not files:
            return []
        rows: dict[str, ManifestRow] = {row.episode_id: row for row in manifest_rows(self.manifest_path, [path.stem for path in files])}
        unknown: list[str] = sorted(path.stem for path in files if path.stem not in rows)
        if unknown:
            raise ValueError(f"{self.config.command}: {self.manifest_path} has no row for the downloaded episode(s) {unknown}")
        return [(self.identity(path.stem), DownloadedEpisode(path, rows[path.stem])) for path in files]

    def convert(self, identity: SequenceIdentity, source: DownloadedEpisode, *, force: bool) -> Path:
        """Write each pending CPU layer (``convert_layers``); the raw episode stays. ``hand_mesh`` is left to the
        ``dataforge-soma-x`` step."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        self.convert_layers(identity, source, {layer: targets[layer] for layer in pending if layer not in self.gpu_layers})
        return targets[paths.BASE_LAYER]

    def convert_layers(self, identity: SequenceIdentity, source: DownloadedEpisode, targets: Mapping[str, Path]) -> None:
        """Write exactly the CPU layers ``targets`` names, each to its path, in its order: ``convert`` passes the pending ones,
        ``dataforge-ingest`` the staged paths of the layers its plan found missing on the output root.

        One footer-indexed open of the rrd serves every read: the small columns once into memory (``shipped_store``), then
        the videos streamed once into the base layer."""
        row: ManifestRow = source.row
        self.timer.capture_s = row.duration_s
        if not targets:
            return
        with self.timer.stage("read"):
            streams: Streams = episode_streams(source.rrd)
            shipped: rrc.ChunkStore = shipped_store(streams)
            track: Episode = read_episode(shipped, source.rrd)
            extras: Extras = read_extras(shipped, source.rrd, track, row)
        if paths.BASE_LAYER in targets:
            with self.timer.stage(f"write:{paths.BASE_LAYER}"):
                self.write_base(identity, streams, shipped, targets[paths.BASE_LAYER], track, row, extras)
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            POSE_LAYER: lambda recording: write_pose(recording, track),
            paths.PROJECTIONS_LAYER: lambda recording: write_projections_layer(recording, track),
            paths.ACTIONS_LAYER: lambda recording: write_actions_layer(recording, track, extras),
        }
        self.write_layers(identity, targets, [layer for layer in targets if layer != paths.BASE_LAYER], writers)

    def write_base(
        self, identity: SequenceIdentity, streams: Streams, shipped: rrc.ChunkStore, target: Path, track: Episode, row: ManifestRow, extras: Extras
    ) -> None:
        """The base layer (``write_base_layer``) with RoboCap-10k's capture properties and typed extras; outside ``write_layers`` so it keeps
        GSI's ``RecordingInfo`` start time, the capture's own."""
        with writing.atomic_recording(
            target, recording_id=identity.recording_id, default_blueprint=self.default_blueprint(), send_properties=False
        ) as recording:
            write_base_layer(
                recording,
                identity,
                streams,
                shipped,
                track,
                rig_name=self.config.command,
                capture={
                    "category": row.task,
                    "gsi_release": extras.provenance.manifest_record.release,
                    "rrd_sha256": row.rrd_sha256,
                    "gop": extras.gop,
                },
            )
            send_extras(recording, row, extras)

    def world_contents(self) -> list[str]:
        """The rig with its frustums and videos, the SLAM path, GSI's keypoints and the SOMA-X hands; no 2D projections."""
        return ["+ /world/**", *(f"- {schema.coco133_uv_projected_path(RIG, cam)}" for cam in range(len(VIEWS)))]

    def pane_contents(self, cam: int) -> list[str]:
        """A view's video, GSI's projected keypoints, and both SOMA-X hands (mesh, joints and links) drawn live through its pinhole.

        The 3D hands are projected, not logged in 2D: every 3D hand entity of the world view is listed here. The joints'
        links come from the annotation context on ``soma_x.soma_x_path(side)``, which the projected joints still resolve.
        """
        hands: list[str] = [path for side in SIDES for path in (schema.hand_mesh_path(side), soma_x.joints_path(side))]
        return [schema.video_path(RIG, cam), schema.coco133_uv_projected_path(RIG, cam), *hands]

    def default_blueprint(self) -> rrb.Blueprint:
        """The SOMA-X hands and the path in 3D, riding the rig, over the caption lanes, beside the six views in pairs."""
        return rrb.Blueprint(
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.Spatial3DView(
                        name=f"GSI RoboCap-10k: {HAND_LABEL}",
                        origin=schema.rig_path(RIG),
                        contents=self.world_contents(),
                        eye_controls=FOLLOW_EYE,
                        line_grid=False,
                        overrides=trail_overrides(),
                    ),
                    rrb.StateTimelineView(name="Captions", origin="/task", contents=[schema.actions_path(level) for level in ACTION_LEVELS]),
                    row_shares=[5, 1],
                ),
                rrb.Grid(
                    *(blueprints.camera_view(f"{VIEWS[cam]}: {HAND_LABEL}", RIG, cam, contents=self.pane_contents(cam)) for cam in PANE_ORDER),
                    grid_columns=2,
                    name=f"Cameras: eye, front, side; {HAND_LABEL}",
                ),
                column_shares=[2, 3],
            ),
            blueprints.time_panel(),
            collapse_panels=True,
        )

    def table_blueprint(self) -> rrb.Blueprint:
        """The SOMA-X hand joints in 3D without any video, beside left_front with the joints projected: the one stream a card decodes.

        One skeleton per hand and no mesh on a card: per-frame meshes, GSI's 133-point keypoints and the hands' model
        parameters (values no view draws) are most of what a card would load; the full view keeps them.
        """
        undrawn: list[str] = [path for side in SIDES for path in (schema.hand_mano_path(side), soma_x.params_path(side), soma_x.source_path(side))]
        hidden: list[str] = [
            *(schema.hand_mesh_path(side) for side in SIDES),
            schema.coco133_xyz_path(),
            schema.coco133_uv_projected_path(RIG, 0),
            *undrawn,
        ]
        return blueprints.exoego_table_blueprint(
            rrb.Spatial3DView(
                name=HAND_LABEL,
                origin=schema.rig_path(RIG),
                contents=[
                    *self.world_contents(),
                    *(f"- {path}" for path in hidden),
                    *blueprints.video_exclusions((RIG, cam) for cam in range(len(VIEWS))),
                ],
                eye_controls=FOLLOW_EYE,
                line_grid=False,
                overrides=trail_overrides(),
            ),
            blueprints.camera_view(f"{VIEWS[0]}: {HAND_LABEL}", RIG, 0, contents=[path for path in self.pane_contents(0) if path not in hidden]),
        )

    def table_fields(self) -> writing.TableFields:
        shown: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:category", "task"),
            writing.TableField("property:episode:caption", "caption"),
            writing.TableField("property:episode:duration_s", "seconds"),
        )
        return writing.TableFields(cards=shown, table=shown)


def send_extras(recording: rr.RecordingStream, row: ManifestRow, extras: Extras) -> None:
    """RoboCap-10k's extras as typed properties of the base layer: dense captions, provenance and the SLAM coverage."""
    captions = extras.captions
    recording.send_property(
        "dense_captions",
        rr.AnyValues(
            schema=captions.schema,
            caption_mode=captions.caption_mode,
            caption=captions.caption,
            scene=captions.scene,
            task_ids=pa.array([[task.task_id for task in captions.tasks]], type=pa.list_(pa.string())),
            high_level_tasks=pa.array([[task.high_level_task for task in captions.tasks]], type=pa.list_(pa.string())),
            n_units=len(captions.units),
        ),
    )
    files = extras.provenance.files
    recording.send_property(
        "gsi_provenance",
        rr.AnyValues(
            release=extras.provenance.manifest_record.release,
            hf_shard=row.hf_shard,
            hf_episode_index=row.hf_episode_index,
            converter_script=extras.provenance.converter.script,
            converter_script_sha256=extras.provenance.converter.script_sha256,
            source_files=pa.array([list(files)], type=pa.list_(pa.string())),
            source_sha256=pa.array([[file.sha256 for file in files.values()]], type=pa.list_(pa.string())),
            source_bytes=pa.array([[file.size_bytes for file in files.values()]], type=pa.list_(pa.int64())),
        ),
    )
    coverage = extras.slam.coverage
    recording.send_property(
        "gsi_slam",
        rr.AnyValues(
            schema=extras.slam.schema,
            policy=extras.slam.policy,
            cover_frac=coverage.cover_frac,
            matched_frac=coverage.matched_frac,
            frames_with_pose=coverage.frames_with_pose,
            frames_without_pose=coverage.frames_without_pose,
            n_gaps=coverage.n_gaps,
            gap_max_s=coverage.gap_max_s,
        ),
    )


def write_pose(recording: rr.RecordingStream, track: Episode) -> None:
    """The ``pose`` layer (``write_pose_layer``), plus how GSI's MANO record is encoded in this release (in the layer's own ``pose`` group)."""
    write_pose_layer(recording, track)
    encoding: dict[str, str] = {f"mano_{name}_encoding": text for name, text in SOURCE_ENCODING.items()}
    recording.send_property("pose", rr.AnyValues(mano_model=SOURCE_MODEL, **encoding))  # pyrefly: ignore[bad-argument-type]  # an unpacked str dict could, to pyrefly, fill drop_untyped_nones


def write_actions_layer(recording: rr.RecordingStream, track: Episode, extras: Extras) -> None:
    """The ``actions`` layer: each caption unit's high-level task and low-level step as ``StateChange`` lanes, placed by their
    frames (half-open) at the units' own capture times; the unit fields as properties."""
    units = extras.captions.units
    start_ns: int = extras.captions.episode_start_ns
    clock: dict[int, int] = {0: int(track.times_ns[0])}
    clock.update({frame: ns - start_ns for unit in units for frame, ns in ((unit.start_frame, unit.start_ns), (unit.end_frame, unit.end_ns))})
    for level in ACTION_LEVELS:
        spans: list[actions.Segment] = [
            actions.Segment(unit.start_frame, unit.end_frame, unit.high_level_task if level == "high_level" else unit.low_level_task)
            for unit in units
        ]
        if level == "high_level":  # one lane per task across its units
            merged: list[actions.Segment] = []
            for span in spans:
                if merged and merged[-1].text == span.text and merged[-1].end == span.start:
                    merged[-1] = actions.Segment(merged[-1].start, span.end, span.text)
                else:
                    merged.append(span)
            spans = merged
        boundaries, states = actions.active_states(spans)
        times: Int64[ndarray, "k"] = np.array([clock[int(frame)] for frame in boundaries], dtype=np.int64)
        actions.log_action_states(recording, level, times_ns=times, frame_indices=boundaries, states=states)
    recording.send_property(
        paths.ACTIONS_LAYER,
        rr.AnyValues(
            unit_task_ids=pa.array([[unit.task_id for unit in units]], type=pa.list_(pa.string())),
            unit_start_frames=pa.array([[unit.start_frame for unit in units]], type=pa.list_(pa.int64())),
            unit_end_frames=pa.array([[unit.end_frame for unit in units]], type=pa.list_(pa.int64())),
            unit_low_level_tasks=pa.array([[unit.low_level_task for unit in units]], type=pa.list_(pa.string())),
            unit_high_level_tasks=pa.array([[unit.high_level_task for unit in units]], type=pa.list_(pa.string())),
        ),
    )
