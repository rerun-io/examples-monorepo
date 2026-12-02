"""GSI RoboCap-10k: one public rrd per episode, repacked into the exoego:v2 layout the GSI six-view converter writes.

RoboCap-10k (1,378,462 episodes, ~128 TB) is public: a manifest and one rrd per episode, plain GET, sha256 in the
manifest. An episode holds the partner release's ``hands.rrd`` and ``slam.rrd`` content in one file, so the six-view
reader and layer writers do the work (``dataforge.gsi.source``, ``dataforge.gsi.layers``); this module adds the download,
the timed captions as an ``actions`` layer, the typed extras as properties, and the SOMA-X ``hand_mesh`` layer in the blueprint.
GSI ships no hand vertices here: the ``dataforge-soma-x`` step poses GSI's MANO parameters and fits SOMA-X hands to them
(``gsi_robocap_hands``). Download keeps the raw files as shipped; convert never deletes them. See docs/gsi-robocap.md.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Int64
from numpy import ndarray

from dataforge import actions, blueprints, paths, schema, soma_x, transports, writing
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.gsi_robocap_hands import SOURCE_ENCODING, SOURCE_MODEL
from dataforge.datasets.gsi_robocap_source import Extras, ManifestRow, manifest_rows, read_extras
from dataforge.gsi.layers import (
    POSE_LAYER,
    trail_overrides,
    write_base_layer,
    write_pose_layer,
    write_projections_layer,
)
from dataforge.gsi.source import RIG, SIDES, VIEWS, Episode, read_episode
from dataforge.identity import SequenceIdentity

PUBLIC_URL: str = "https://public.rrd.store"
"""The public bucket: ``RoboCap-10k/manifest.parquet`` and every episode's ``rrd_key``."""
PANE_ORDER: tuple[int, ...] = (2, 3, 0, 1, 4, 5)
"""The panes in eye, front and side pairs, left before right."""
FOLLOW_EYE: rrb.EyeControls3D = blueprints.headset_eye_controls((0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
"""A chase eye in the rig frame (left_front's RDF frame: forward +z, up -y), aimed down at the hands."""
HAND_LABEL: str = f"SOMA-X hands ({soma_x.LOD.upper()})"
"""How the views name the hand meshes they show."""
ACTION_LEVELS: tuple[str, ...] = ("high_level", "low_level")
"""``/task/actions/<level>``: GSI's high-level task and low-level step of each caption unit."""


@dataclass
class GsiRobocapConfig(DataforgeDatasetConfig):
    """GSI's public RoboCap-10k; every verb works on the episodes named in ``sequences`` (episode ids). Download needs them
    (the whole release is ~128 TB); convert takes every downloaded episode without."""

    command: ClassVar[str] = "gsi-robocap"
    """CLI name."""
    _target: type = field(default_factory=lambda: GsiRobocapDataset)
    """Dataset constructor."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "robocap-10k")
    """Raw root: ``manifest.parquet`` and ``episodes/<episode_id>.rrd`` as shipped; convert reads them and leaves them."""
    url: str = PUBLIC_URL
    """The public bucket."""
    download_jobs: int = 16
    """Episodes fetched at once: one stream from the public bucket moved ~100 MB/s, 32 streams ~470 MB/s (docs/gsi-robocap.md)."""

    @property
    def smoke_sequences(self) -> tuple[str, ...]:
        """Smallest (7.0 MB) and median (65 MB) of the manifest's 1,378,462 episodes by ``--list-remote`` ``size_bytes`` (2026-11-30)."""
        return ("ep_3f53fad503ec2d1fbe05c478", "ep_b040be49e221a7dc51359fdb")


class GsiRobocapDataset(DataforgeDataset[GsiRobocapConfig, Path]):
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

    @cached_property
    def manifest(self) -> dict[str, ManifestRow]:
        """The manifest rows of the selected (or, without a selection, the downloaded) episodes, by id."""
        wanted: list[str] = list(self.config.sequences) if self.config.sequences is not None else [path.stem for path in self.episode_files()]
        return {row.episode_id: row for row in manifest_rows(self.manifest_path, wanted)}

    def episode_files(self) -> list[Path]:
        """Every downloaded episode rrd."""
        return sorted((self.config.root / "episodes").glob("*.rrd"))

    def fetch_manifest(self) -> None:
        """Fetch the manifest unless it is on disk; mode 644 before it takes its name."""
        if self.manifest_path.is_file():
            return
        staged: Path = self.manifest_path.with_name(self.manifest_path.name + ".part")
        transports.http_fetch(f"{self.config.url}/RoboCap-10k/manifest.parquet", dest=staged)
        staged.chmod(0o644)
        os.replace(staged, self.manifest_path)

    def download(self) -> None:
        """Fetch the manifest, then every selected episode not already on disk with the manifest's size and sha256."""
        if self.config.sequences is None:
            raise ValueError(f"{self.config.command}: name the episodes with --sequences; the whole release is ~128 TB")
        self.fetch_manifest()
        selected: list[str] = list(dict.fromkeys(self.config.sequences))
        unknown: list[str] = sorted(set(selected) - set(self.manifest))
        if unknown:
            raise ValueError(f"{self.config.command}: the manifest has no episode(s) {unknown}")
        report: transports.FetchReport = transports.FetchReport()
        jobs: list[transports.FetchJob] = [
            transports.FetchJob(
                f"{self.config.url}/{row.rrd_key}",
                self.config.root / "episodes" / f"{row.episode_id}.rrd",
                transports.FileIntegrity(row.rrd_bytes, "sha256", row.rrd_sha256),
            )
            for row in (self.manifest[episode] for episode in selected)
        ]
        transports.fetch_verified_many(jobs, workers=self.config.download_jobs, report=report)
        print(f"{self.config.command}: {report.summary()}")

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every episode of the manifest, fetched first when it is not on disk."""
        self.fetch_manifest()
        return [RemoteSequence(row.episode_id, row.rrd_bytes, (f"episodes/{row.episode_id}.rrd",)) for row in manifest_rows(self.manifest_path, None)]

    def identity(self, episode_id: str) -> SequenceIdentity:
        return SequenceIdentity(self.config.name, (episode_id,))

    def raw_files(self, identity: SequenceIdentity, source: Path) -> tuple[Path, ...]:
        """The episode as shipped, and the shared manifest."""
        return (source, self.manifest_path)

    def discover(self) -> list[tuple[SequenceIdentity, Path]]:
        """Every downloaded episode, or the selected ones."""
        selected: set[str] | None = None if self.config.sequences is None else set(self.config.sequences)
        return [(self.identity(path.stem), path) for path in self.episode_files() if selected is None or path.stem in selected]

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        """Write each pending CPU layer; the raw episode stays. ``hand_mesh`` is left to the ``dataforge-soma-x`` step."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        pending = [layer for layer in pending if layer not in self.gpu_layers]
        row: ManifestRow = self.manifest[identity.parts[0]]
        self.timer.capture_s = row.duration_s
        if not pending:
            return targets[paths.BASE_LAYER]
        with self.timer.stage("read"):
            track: Episode = read_episode(source, source, with_vertices=False)
            extras: Extras = read_extras(source, track, row)
        if paths.BASE_LAYER in pending:
            with self.timer.stage(f"write:{paths.BASE_LAYER}"):
                self.write_base(identity, source, targets[paths.BASE_LAYER], track, row, extras)
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            POSE_LAYER: lambda recording: write_pose(recording, track),
            paths.PROJECTIONS_LAYER: lambda recording: write_projections_layer(recording, track),
            paths.ACTIONS_LAYER: lambda recording: write_actions_layer(recording, track, extras),
        }
        self.write_layers(identity, targets, [layer for layer in pending if layer != paths.BASE_LAYER], writers)
        return targets[paths.BASE_LAYER]

    def write_base(self, identity: SequenceIdentity, source: Path, target: Path, track: Episode, row: ManifestRow, extras: Extras) -> None:
        """The six-view base layer with RoboCap-10k's capture properties and typed extras; outside ``write_layers`` so it keeps
        GSI's ``RecordingInfo`` start time, the capture's own."""
        with writing.atomic_recording(
            target, recording_id=identity.recording_id, default_blueprint=self.default_blueprint(), send_properties=False
        ) as recording:
            write_base_layer(
                recording,
                identity,
                source,
                source,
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
    """The six-view ``pose`` layer, plus how GSI's MANO record is encoded in this release (in the layer's own ``pose`` group)."""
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
