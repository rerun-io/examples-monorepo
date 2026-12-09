"""Harmony4D (Khirodkar, Song et al., NeurIPS 2024): close two-person interactions, ~20 static GoPros, optional Aria glasses.

The release is 22 zips on the Hugging Face Hub (``Jyun-Ting/Harmony4D``, MIT), one per scene and split, each holding several
sequences in the EgoHumans capture layout (``harmony4d_source``). Conversion reads the members straight from the zip; nothing is
extracted. Layers: base (cameras, AV1 video, glasses poses), body_pose (SMPL parameters, SMPL-45 joints, COCO-133 keypoints),
body_mesh (shipped SMPL vertices at 10 Hz) and projections (keypoints through every lens, shipped boxes). See ``docs/harmony4d.md``.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import ClassVar

import rerun.blueprint as rrb

from dataforge import blueprints, paths, schema, writing
from dataforge.datasets.base import DataforgeDataset, FrameLimitedConfig, RemoteSequence
from dataforge.datasets.harmony4d_layers import EGO_RIG_OFFSET, LAYERS, Clock, write_base, write_body_mesh, write_body_pose, write_projections
from dataforge.datasets.harmony4d_source import ARIA_MODES, FPS, ZipSequenceFiles, read_sequence, sequences_in
from dataforge.identity import SequenceIdentity
from dataforge.smpl import fetch_smpl_neutral, smpl_faces
from dataforge.transports import FetchFailure, FetchJob, FetchReport, HfFileInfo, hf_fetch_verified_many, hf_iter_verified_many, hf_list_files

SOURCE_REPO: str = "Jyun-Ting/Harmony4D"
SOURCE_REVISION: str = "3fedb23fd9d1a92541d98ccbce025c695bd752e4"
"""The release as of 2024-11-09: 22 zips, 351.6 GB."""
EGO_PANES: tuple[int, ...] = (EGO_RIG_OFFSET + 1, EGO_RIG_OFFSET + 2)
"""Rigs of aria01 and aria02 (``harmony4d_layers.ego_rig``); takes without glasses leave the panes empty."""
EXO_PANES: tuple[int, ...] = (1, 4, 6, 9, 12, 15, 17, 20)
"""Eight GoPros evenly spaced over cam01-cam20, which every take ships (only two 01_hugging takes add cam21/cam22); MAMMA's eight-pane rule."""
EXO_SLOTS: int = 30
"""Most GoPros a take can have; the 3D view's rules cover them all (rules on absent entities do nothing)."""


def scene_view(*, card: bool = False) -> rrb.Spatial3DView:
    """The scene, z up, for takes of up to ``EXO_SLOTS`` GoPros and the glasses on ``EGO_PANES`` (rules on absent entities do nothing).

    Lens-projected keypoints and boxes stay in the panes; a card drops every video, a layout hides them (a hidden video is
    not decoded). A card also drops both people's SMPL meshes and shows their skeletons: Pablo, 2026-12-01, meshes later
    (they made the preview layer 28.9 MB). The default grid is off: the world origin is aria01's first head pose, ~1.5 m above the floor.
    """
    slots: list[tuple[int, int]] = [(rig, 0) for rig in range(1, EXO_SLOTS + 1)] + [(rig, cam) for rig in EGO_PANES for cam in range(len(ARIA_MODES))]
    return rrb.Spatial3DView(
        name="Scene",
        origin="/world",
        contents=[
            "+ /world/**",
            *(f"- {schema.coco133_uv_projected_path(rig, cam)}/**" for rig, cam in slots),
            *(f"- {schema.pinhole_path(rig, cam)}/boxes/**" for rig, cam in slots),
            *(blueprints.video_exclusions(slots) if card else []),
            *((f"- {schema.person_body_path(person, 'mesh')}/**" for person in range(len(EGO_PANES))) if card else ()),
        ],
        overrides=None if card else {schema.video_path(rig, cam): rrb.EntityBehavior(visible=False) for rig, cam in slots},
        eye_controls=rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital),  # no pose: the viewer fits the eye to each take's camera ring
        line_grid=rrb.LineGrid3D(visible=False),
    )


@dataclass(frozen=True, slots=True)
class Harmony4dSequence:
    """Where one sequence lives: its zip and the member prefix of its directory."""

    archive: Path
    """Local release zip, ``<root>/<split>/<scene>.zip``."""
    prefix: str
    """``<scene>/<sequence>`` inside the zip."""


@dataclass
class Harmony4dConfig(FrameLimitedConfig):
    """The release as ``dataforge-download harmony4d`` lays it out: ``<root>/<split>/<scene>.zip``."""

    command: ClassVar[str] = "harmony4d"
    """CLI name."""
    _target: type = field(default_factory=lambda: Harmony4dDataset)
    """Dataset constructor."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "harmony4d")
    """Raw root: the release zips under ``train/`` and ``test/``."""
    sequences: tuple[str, ...] | None = None
    """Archive keys (``test/01_hugging``) or sequence keys (``test/01_hugging/002_hugging``); None selects all."""
    smpl_model_root: Path | None = None
    """Official neutral SMPL root holding ``smpl/SMPL_NEUTRAL.pkl`` (for the mesh triangles); defaults to ``root/body_models``."""

    @property
    def smpl_root(self) -> Path:
        return self.smpl_model_root or self.root / "body_models"

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """One sequence each of the two smallest zips, plus a take whose zip has no ``ego/`` directory."""
        return (
            "test/01_hugging/002_hugging",  # the smallest zip (1.7 GB), the hugging activity
            "test/15_mma4/016_mma4",  # second smallest zip (2.3 GB), the mma activity
            "test/05_sword2/009_sword2",  # no ego/ in the zip (every 05_sword2 take): Aria panes stay empty (8.8 GB zip)
        )

    def selects(self, key: str) -> bool:
        """Whether ``sequences`` names this archive or sequence key, or one that contains it."""
        return self.sequences is None or any(key == wanted or key.startswith(wanted + "/") or wanted.startswith(key + "/") for wanted in self.sequences)


def archive_key(path: str) -> str:
    """``test/01_hugging.zip`` -> ``test/01_hugging``."""
    return str(PurePosixPath(path).with_suffix(""))


class Harmony4dDataset(DataforgeDataset[Harmony4dConfig, Harmony4dSequence]):
    """Download the release zips, then convert each sequence from its zip in place."""

    trail_rigs: ClassVar[tuple[int, ...]] = EGO_PANES
    """Both Aria wearers: the moving rig(s) whose head trail ``dataforge-trail`` derives."""

    selects_in_discover = True
    """``discover()`` applies ``Harmony4dConfig.selects`` (archive or sequence keys) without opening an unselected zip."""
    download_selects = True
    """``download()`` fetches only the zips the selection names."""

    layers = LAYERS
    final_per_raw = 0.12
    """The full run of 2026-10-13 (22 zips, 208 sequences, 351.6 GB -> 40.7 GB of base, body_mesh, body_pose and projections in
    ``dataforge-harmony4d-rrd``); 0.13 on the 2026-12-01 smoke run (2 zips, ``dataforge-rrd/smoke/harmony4d/timing``)."""
    _open: tuple[Path, dict[str, ZipSequenceFiles]] | None = None
    """The zip the last sequence came from, kept open with every sequence of it listed: discover sorts a zip's sequences
    together, and parsing a 40 GB zip's central directory takes seconds."""

    def archives(self) -> list[HfFileInfo]:
        """The release zips at the pinned revision (one listing call)."""
        return [file for file in hf_list_files(SOURCE_REPO, SOURCE_REVISION) if file.path.endswith(".zip")]

    def remote_sequences(self) -> list[RemoteSequence]:
        """One entry per zip: the release packs a scene's sequences into one archive, so a zip is the unit to fetch and prune."""
        # Grouped by activity (``hugging``, ``sword``, ``mma`` ... from ``test/05_sword2.zip``): a zip is one scene of one split.
        return [
            RemoteSequence(archive_key(file.path), file.size_bytes, (file.path,), group=re.sub(r"\d*(_part\d+)?$", "", archive_key(file.path).split("_", 1)[1]))
            for file in self.archives()
        ]

    def _selected_archives(self) -> list[HfFileInfo]:
        """Selected release zips, in ``config.sequences`` order when explicitly named."""
        archives: list[HfFileInfo] = self.archives()
        by_key: dict[str, HfFileInfo] = {archive_key(file.path): file for file in archives}
        if self.config.sequences is None:
            return archives
        unknown: list[str] = [key for key in self.config.sequences if "/".join(key.split("/")[:2]) not in by_key]
        if unknown:
            raise ValueError(f"harmony4d: no archive for {unknown} at {SOURCE_REPO}@{SOURCE_REVISION[:8]}; see `dataforge-download harmony4d --list-remote`")
        ordered_keys: list[str] = list(dict.fromkeys("/".join(key.split("/")[:2]) for key in self.config.sequences))
        return [by_key[key] for key in ordered_keys]

    def download(self) -> None:
        """Fetch the selected zips (size and LFS sha256 checked) and the SMPL model unless in place; never deletes a raw file."""
        selected: list[HfFileInfo] = self._selected_archives()
        report: FetchReport = FetchReport()
        hf_fetch_verified_many(SOURCE_REPO, selected, local_dir=self.config.root, revision=SOURCE_REVISION, report=report)
        fetch_smpl_neutral(self.config.root, self.config.smpl_model_root)
        print(f"harmony4d download: {report.summary()}")

    def download_stream(
        self,
        *,
        admit: Callable[[str], bool] | None = None,
        on_failure: Callable[[str, Exception], None] | None = None,
    ) -> Generator[tuple[str, float], None, None]:
        """Stream all selected zips through one shared CDN pool in ``config.sequences`` order, yielding ``(archive_key, elapsed_s)`` as each lands."""
        selected: list[HfFileInfo] = self._selected_archives()
        fetch_smpl_neutral(self.config.root, self.config.smpl_model_root)
        key_by_dest: dict[Path, str] = {self.config.root / file.path: archive_key(file.path) for file in selected}
        report: FetchReport = FetchReport()
        admit_job: Callable[[FetchJob], bool] | None = (lambda job: admit(key_by_dest[job.dest])) if admit is not None else None
        fail_job: Callable[[FetchFailure], None] | None = (
            (lambda failure: on_failure(key_by_dest[failure.job.dest], failure.error)) if on_failure is not None else None
        )
        for result in hf_iter_verified_many(
            SOURCE_REPO,
            selected,
            local_dir=self.config.root,
            revision=SOURCE_REVISION,
            report=report,
            largest_first=False,
            admit=admit_job,
            on_failure=fail_job,
        ):
            yield key_by_dest[result.job.dest], result.elapsed_s
        print(f"harmony4d download: {report.summary()}")

    def discover(self) -> list[tuple[SequenceIdentity, Harmony4dSequence]]:
        """Every sequence directory (one with an ``exo/`` tree) inside the local zips; zips not yet downloaded are skipped."""
        found: list[tuple[SequenceIdentity, Harmony4dSequence]] = []
        for archive in sorted(self.config.root.glob("*/*.zip")):
            split: str = archive.parent.name
            if not self.config.selects(f"{split}/{archive.stem}"):
                continue
            with zipfile.ZipFile(archive) as opened:
                prefixes: list[str] = list(sequences_in(opened))
            for prefix in prefixes:
                identity: SequenceIdentity = SequenceIdentity(self.config.name, (split, *prefix.split("/")))
                if self.config.selects(identity.sequence_key):
                    found.append((identity, Harmony4dSequence(archive, prefix)))
        if self.config.sequences is not None:
            keys: set[str] = {identity.sequence_key for identity, _ in found}
            missing: list[str] = [key for key in self.config.sequences if not any(k == key or k.startswith(key + "/") for k in keys)]
            if missing:
                raise ValueError(f"harmony4d: {missing} not under {self.config.root}; download the archive first")
        return found

    def raw_files(self, identity: SequenceIdentity, source: Harmony4dSequence) -> tuple[Path, ...]:
        """The scene's zip, shared by its sequences; the SMPL model stays (a model, not a sequence's data)."""
        return (source.archive,)

    def sequence_files(self, source: Harmony4dSequence) -> ZipSequenceFiles:
        """``source``'s files, from the zip already open when the last sequence came from the same one."""
        if self._open is None or self._open[0] != source.archive:
            if self._open is not None:
                next(iter(self._open[1].values())).archive.close()
            self._open = (source.archive, sequences_in(zipfile.ZipFile(source.archive)))
        return self._open[1][source.prefix]

    def convert(self, identity: SequenceIdentity, source: Harmony4dSequence, *, force: bool) -> Path:
        """Base, body_pose, body_mesh and projections of one sequence, read from its zip in place."""
        targets, pending = self.pending_layers(identity, force=force, roots=[*paths.NAS_RAW_ROOTS, self.config.root])
        if not pending:
            return targets[paths.BASE_LAYER]
        split, scene, sequence_name = identity.parts
        with self.timer.stage("read"):
            files: ZipSequenceFiles = self.sequence_files(source)
            sequence = read_sequence(files)
        clock: Clock = Clock.of(sequence, self.config.frame_limit)
        episode: dict[str, str] = dict(split=split, scene=scene, sequence=sequence_name, activity=re.sub(r"_part\d+$", "", scene.split("_", 1)[-1]))
        self.write_layers(
            identity,
            targets,
            pending,
            {
                paths.BASE_LAYER: lambda recording: write_base(
                    recording, identity, files, sequence, clock, self.timer, source_revision=f"{SOURCE_REPO}@{SOURCE_REVISION}", episode=episode
                ),
                paths.BODY_POSE_LAYER: lambda recording: write_body_pose(recording, sequence, clock),
                paths.BODY_MESH_LAYER: lambda recording: write_body_mesh(recording, sequence, clock, smpl_faces(self.config.smpl_root)),
                paths.PROJECTIONS_LAYER: lambda recording: write_projections(recording, sequence, clock),
            },
        )
        self.timer.capture_s = len(clock.frames) / FPS
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        """Scene on top with both glasses' rgb cameras beside it; eight GoPros along the bottom (lens-projected keypoints, boxes)."""
        return blueprints.exoego_blueprint(
            scene_view(),
            ego_panes=[blueprints.camera_view(f"aria{rig - EGO_RIG_OFFSET:02d} rgb", rig, 0) for rig in EGO_PANES],
            exo_panes=[blueprints.camera_view(f"cam{rig:02d}", rig, 0) for rig in EXO_PANES],
        )

    def table_blueprint(self) -> rrb.Blueprint:
        """Card: the scene without video beside cam01."""
        return blueprints.exoego_table_blueprint(scene_view(card=True), blueprints.camera_view("cam01", 1, 0))

    def table_fields(self) -> writing.TableFields:
        return writing.episode_table_fields("split", "scene", "num_people")
