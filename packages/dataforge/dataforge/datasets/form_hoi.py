"""FORM-HOI (nvidia/form-hoi): download, discovery, layered conversion and blueprints; see ``docs/form-hoi.md``."""

import fcntl
import hashlib
import re
import shutil
import tarfile
import tempfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as rrb
from huggingface_hub import hf_hub_download
from serde import serde
from serde.json import to_json

from dataforge import blueprints, objects, paths, schema, writing
from dataforge.datasets import form_hoi_layers as fl
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.form_hoi_body import MHR_LAYER, SOMA_LAYER, SOMA_LOD, BodyModel, MhrParams, read_mhr_params, write_mhr_layer
from dataforge.datasets.form_hoi_layers import DEPTH_CAM
from dataforge.datasets.form_hoi_source import (
    DEPTH_SCALE,
    FRAME_RATE,
    SOURCE_REPO,
    SOURCE_REVISION,
    VIEWS,
    FormHoiEpisode,
    episode_files,
    read_episode,
)
from dataforge.identity import SequenceIdentity
from dataforge.records import decode, decode_values

DATASET: str = "form-hoi"
EXTRACTED_MANIFEST: str = ".form_hoi_files.json"
COLOUR_WH: tuple[int, int] = (1536, 1152)
BODY_MODELS: tuple[BodyModel, ...] = ("soma", "mhr")
DRAWN_MODELS: tuple[BodyModel, ...] = ("soma",)
SCENE_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((0.0, -2.2, -0.3), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))
CLOUD_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((2.5, -0.4, 2.0), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))  # inside room below ceiling
NO_GRID: rrb.archetypes.LineGrid3D = rrb.archetypes.LineGrid3D(visible=False)


@serde
@dataclass(frozen=True, slots=True)
class ArchiveRow:
    sequence_id: str
    archive_path: str
    archive_size: int

    def __post_init__(self) -> None:
        if not self.sequence_id or "/" in self.sequence_id or "\\" in self.sequence_id or self.sequence_id in (".", "..") or self.sequence_id.startswith("."):
            raise ValueError(f"invalid FORM-HOI sequence_id {self.sequence_id!r}")
        if self.archive_size <= 0:
            raise ValueError(f"{self.sequence_id}: archive_size must be positive, got {self.archive_size}")
        if self.archive_path != f"data/{self.sequence_id}.tar":
            raise ValueError(f"{self.sequence_id}: archive_path {self.archive_path!r} does not match sequence_id")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class EpisodeManifest:
    files: tuple[str, ...]

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for rel in self.files:
            p: Path = Path(rel)
            if not rel or "\\" in rel or p.is_absolute() or any(part in ("", ".", "..", EXTRACTED_MANIFEST) for part in p.parts):
                raise ValueError(f"invalid FORM-HOI manifest path {rel!r}")
            if rel in seen:
                raise ValueError(f"duplicate FORM-HOI manifest path {rel!r}")
            seen.add(rel)


def _check_confined(source: Path, target: Path) -> None:
    if source.is_symlink():
        raise ValueError(f"refusing symlink episode directory {source}")
    cur: Path = target
    while cur != source:
        if cur.is_symlink():
            raise ValueError(f"refusing symlink inside episode {cur}")
        cur = cur.parent
    if not target.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"episode file {target} escapes {source}")


def _read_manifest(source: Path) -> EpisodeManifest | None:
    manifest: Path = source / EXTRACTED_MANIFEST
    if manifest.is_symlink():
        raise ValueError(f"refusing symlink manifest {manifest}")
    if not manifest.is_file():
        return None
    return decode(EpisodeManifest, manifest.read_text(), source=str(manifest))


def _owned_episode_files(source: Path) -> tuple[Path, ...]:
    if source.is_symlink():
        raise ValueError(f"refusing symlink episode directory {source}")
    manifest: Path = source / EXTRACTED_MANIFEST
    parsed: EpisodeManifest | None = _read_manifest(source)
    if parsed is not None:
        files: list[Path] = []
        for rel in parsed.files:
            candidate: Path = source / rel
            if candidate.exists() or candidate.is_symlink():
                _check_confined(source, candidate)
                if candidate.is_file():
                    files.append(candidate)
        meta: Path = source / "hoi_metadata.yaml"
        ordered: list[Path] = [*(p for p in files if p == meta), *sorted(p for p in files if p != meta), manifest]
        return tuple(ordered)
    legacy: list[Path] = []
    for candidate in episode_files(source):
        if candidate.exists() or candidate.is_symlink():
            _check_confined(source, candidate)
            if candidate.is_file():
                legacy.append(candidate)
    meta = source / "hoi_metadata.yaml"
    return tuple([*(p for p in legacy if p == meta), *sorted(p for p in legacy if p != meta)])


def _episode_complete(episode_dir: Path) -> bool:
    if not episode_dir.is_dir() or episode_dir.is_symlink():
        return False
    parsed: EpisodeManifest | None = _read_manifest(episode_dir)
    if parsed is not None:
        if not parsed.files:
            return False
        for rel in parsed.files:
            candidate: Path = episode_dir / rel
            if not candidate.exists() or candidate.is_symlink():
                return False
            _check_confined(episode_dir, candidate)
            if not candidate.is_file():
                return False
    try:
        required: list[Path] = episode_files(episode_dir, require_depth_mkv=True)
    except FileNotFoundError:
        return False
    for candidate in required:
        if not candidate.exists() or candidate.is_symlink():
            return False
        _check_confined(episode_dir, candidate)
        if not candidate.is_file():
            return False
    return True


def sequence_group(sequence_id: str) -> str:
    return re.sub(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_|_\d+$", "", sequence_id)


@dataclass
class FormHoiConfig(DataforgeDatasetConfig):
    command: ClassVar[str] = DATASET
    _target: type = field(default_factory=lambda: FormHoiDataset)
    root: Path = field(default_factory=lambda: paths.raw_root() / DATASET)

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        return ("2026-04-07_13-27-49_big_fish_hook_rotate_01", "2026-02-20_17-04-41_blue_trash_can_drag_003")


class FormHoiDataset(DataforgeDataset[FormHoiConfig, Path]):
    final_per_raw = 0.12  # measured on registered small tier (2026-12-12 xlo layout)
    download_selects = True
    layers: tuple[str, ...] = (paths.BASE_LAYER, paths.OBJECT_POSE_LAYER, paths.OBJECT_MESH_LAYER, fl.DEPTH_LAYER, fl.MASKS_LAYER, SOMA_LAYER, MHR_LAYER, fl.FLOOR_LAYER)
    gpu_layers: ClassVar[tuple[str, ...]] = (SOMA_LAYER,)
    gpu_layer_properties: ClassVar[dict[str, dict[str, str]]] = {SOMA_LAYER: {"soma:lod": SOMA_LOD}}
    gpu_layer_components: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        SOMA_LAYER: {
            f"{schema.body_path(SOMA_LAYER)}/mesh": ("Mesh3D:vertex_positions",),
            f"{schema.body_path(SOMA_LAYER)}/joints": ("Points3D:positions",),
            f"{schema.body_path(SOMA_LAYER)}/params": ("poses", "transl"),
        }
    }
    gpu_layer_static: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        SOMA_LAYER: {f"{schema.body_path(SOMA_LAYER)}/mesh": ("Mesh3D:triangle_indices",)}
    }
    gpu_reads_raw: ClassVar[bool] = True
    gpu_step: ClassVar[str] = "dataforge-form-hoi-body"

    def raw_lock(self, key: str) -> AbstractContextManager[None]:
        @contextmanager
        def _locked() -> Iterator[None]:
            root_id: str = hashlib.sha256(str(self.config.root.resolve()).encode()).hexdigest()[:16]
            lock_dir: Path = Path(tempfile.gettempdir()) / "dataforge-form-hoi-locks" / root_id
            lock_dir.mkdir(parents=True, exist_ok=True)
            with (lock_dir / f"{key}.lock").open("w") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                yield

        return _locked()

    def gpu_command(self, sequences: tuple[str, ...] | None) -> list[str]:
        return ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", self.gpu_step, "--root", str(self.config.root.absolute()), *(("--sequences", *sequences) if sequences else ())]

    def remote_sequences(self) -> list[RemoteSequence]:
        path: Path = Path(hf_hub_download(SOURCE_REPO, "manifest/archives.parquet", repo_type="dataset", revision=SOURCE_REVISION, local_dir=self.config.root))
        raw_rows = pq.read_table(path, columns=["sequence_id", "archive_path", "archive_size"]).to_pylist()
        rows: list[ArchiveRow] = [decode_values(ArchiveRow, r, source=path) for r in raw_rows]
        if len({r.sequence_id for r in rows}) != len(rows):
            raise ValueError(f"{path}: duplicate sequence_id in manifest")
        return [RemoteSequence(r.sequence_id, r.archive_size, (r.sequence_id,), sequence_group(r.sequence_id)) for r in rows]

    def raw_present(self, row: RemoteSequence) -> bool:
        return _episode_complete(self.raw_root / row.key)

    def download(self) -> None:
        listed: dict[str, RemoteSequence] = {row.key: row for row in self.remote_sequences()}
        keys: list[str] = list(self.config.sequences) if self.config.sequences is not None else list(listed)
        if unknown := [k for k in keys if k not in listed]:
            raise ValueError(f"{DATASET}: unknown sequence(s) {unknown}; see `dataforge-download --list-remote {DATASET}`")
        root: Path = self.config.root
        root.mkdir(parents=True, exist_ok=True)
        for key in keys:
            with self.raw_lock(key):
                for stale in root.glob(f".{key}.partial*"):
                    shutil.rmtree(stale, ignore_errors=True)
                target: Path = root / key
                if _episode_complete(target):
                    continue
                if target.is_symlink():
                    raise ValueError(f"refusing symlink episode directory {target}")
                partial: Path = Path(tempfile.mkdtemp(prefix=f".{key}.partial.", dir=root))
                tar: Path | None = None
                try:
                    tar = Path(hf_hub_download(SOURCE_REPO, f"data/{key}.tar", repo_type="dataset", revision=SOURCE_REVISION, local_dir=partial))
                    with tarfile.open(tar) as archive:
                        members: list[str] = archive.getnames()
                        if any(not (n == key or n.startswith(f"{key}/")) or Path(n).name == EXTRACTED_MANIFEST for n in members):
                            raise ValueError(f"{tar}: members outside {key}/")
                        archive.extractall(partial, filter="data")
                    extracted: Path = partial / key
                    rels: tuple[str, ...] = tuple(sorted(p.relative_to(extracted).as_posix() for p in extracted.rglob("*") if p.is_file()))
                    manifest_json: str = to_json(EpisodeManifest(files=rels))
                    if not target.exists():
                        (extracted / EXTRACTED_MANIFEST).write_text(manifest_json)
                        extracted.rename(target)
                    else:  # incomplete dir or preserved user files: restore owned files without clobbering extras
                        for rel in rels:
                            dest: Path = target / rel
                            _check_confined(target, dest)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            (extracted / rel).replace(dest)
                        (target / EXTRACTED_MANIFEST).write_text(manifest_json)
                finally:
                    if tar is not None:
                        tar.unlink(missing_ok=True)
                    shutil.rmtree(partial, ignore_errors=True)
            print(f"{DATASET}: extracted {key} ({self.row_size(listed[key]) / 1e9:.2f} GB)")

    def discover(self) -> list[tuple[SequenceIdentity, Path]]:
        episodes: list[Path] = sorted(p.parent for p in self.config.root.glob("*/hoi_metadata.yaml")) if self.config.root.is_dir() else []
        return [(SequenceIdentity(DATASET, (ep.name,)), ep) for ep in episodes]

    def raw_files(self, identity: SequenceIdentity, source: Path) -> tuple[Path, ...]:
        return _owned_episode_files(source)

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        pending = [layer for layer in pending if layer not in self.gpu_layers]
        if not pending:
            return targets[paths.BASE_LAYER]
        with self.timer.stage("fetch"):
            episode: FormHoiEpisode = read_episode(source)
        self.timer.capture_s = episode.count / FRAME_RATE
        conf: np.ndarray = episode.pose_valid.astype(np.float32)
        obj_transforms: np.ndarray = np.where(episode.pose_valid[:, None, None], episode.object_poses, np.nan)
        obj_id: str = episode.metadata.object.id
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda rec: fl.write_base(rec, episode, identity),
            paths.OBJECT_POSE_LAYER: lambda rec: objects.log_object_pose(
                rec, obj_id, times_ns=episode.times_ns, frame_indices=episode.frame_indices, transforms=obj_transforms, confidence=conf
            ),
            paths.OBJECT_MESH_LAYER: lambda rec: objects.log_object_mesh(
                rec, obj_id, times_ns=episode.times_ns, frame_indices=episode.frame_indices,
                asset=rr.Asset3D(contents=episode.object_mesh_path.read_bytes(), media_type="model/gltf-binary"),
                confidence=conf, posed=episode.pose_valid, trust_threshold=0.0,
            ),
            fl.MASKS_LAYER: lambda rec: require_frames(fl.write_masks_layer(rec, episode), 2 * len(episode.cameras) * episode.count, "mask"),
            fl.DEPTH_LAYER: lambda rec: require_frames(fl.write_depth_layer(rec, episode), len(episode.cameras) * episode.count, "depth"),
            MHR_LAYER: lambda rec: write_mhr_layer(rec, mhr_layer_params(episode), times_ns=episode.times_ns, frame_indices=episode.frame_indices),
        }
        non_floor: list[str] = [layer for layer in pending if layer != fl.FLOOR_LAYER]
        self.write_layers(identity, targets, non_floor, writers)
        if fl.FLOOR_LAYER in pending:
            floor_target: Path = targets[fl.FLOOR_LAYER]
            try:
                with self.timer.stage(f"write:{fl.FLOOR_LAYER}"), self.layer_recording(identity, fl.FLOOR_LAYER, floor_target, exclusive=True) as rec:
                    fl.write_floor(rec, targets[paths.BASE_LAYER])
            except FileExistsError:
                if (problem := fl.floor_layer_problem(floor_target, recording_id=identity.recording_id)) is not None:
                    raise RuntimeError(f"{floor_target}: concurrent write left invalid floor ({problem})") from None
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        return segment_layout(DRAWN_MODELS, cloud_rigs=(0,))

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        return [
            ("soma only", segment_layout(DRAWN_MODELS)),
            ("depth cloud", segment_layout(DRAWN_MODELS, cloud_rigs=tuple(range(len(VIEWS))), eye=CLOUD_EYE)),
        ]

    def table_blueprint(self) -> rrb.Blueprint:
        world = rrb.Spatial3DView(
            name="World", origin="/world",
            contents=[*world_contents(DRAWN_MODELS), *blueprints.video_exclusions((r, 0) for r in range(len(VIEWS)))],
            eye_controls=SCENE_EYE, line_grid=NO_GRID,
        )
        # Card preview scales video/pinhole to 360x270; exclude full-res masks (preview does not rescale PNGs).
        cam_contents: list[str] = [*pane_contents(0, DRAWN_MODELS), f"- {schema.segmentation_path(0, 0)}/**"]
        return blueprints.exoego_table_blueprint(world, blueprints.camera_view(VIEWS[0], 0, 0, contents=cam_contents))

    def table_fields(self) -> writing.TableFields:
        specs: tuple[tuple[str, str], ...] = (
            ("property:episode:object_id", "object"), ("property:episode:person_id", "person"),
            ("property:capture:num_frames", "frames"), ("property:episode:failure_frames", "flagged frames"),
        )
        fields = tuple(writing.TableField(k, n) for k, n in specs)
        return writing.TableFields(cards=fields, table=fields)


def mhr_layer_params(episode: FormHoiEpisode) -> MhrParams:
    params: MhrParams = read_mhr_params(episode.mhr_params_path)
    if len(params.model_params) != episode.count:
        raise ValueError(f"{episode.mhr_params_path}: {len(params.model_params)} frames, the episode has {episode.count}")
    return params


def require_frames(written: int, expected: int, kind: str) -> None:
    if written != expected:
        raise ValueError(f"wrote {written} {kind} frames, expected {expected}")


def segment_layout(models: tuple[BodyModel, ...], *, cloud_rigs: tuple[int, ...] = (), eye: rrb.EyeControls3D = SCENE_EYE) -> rrb.Blueprint:
    world = rrb.Spatial3DView(name="World (front camera frame)", origin="/world", contents=world_contents(models, cloud_rigs=cloud_rigs), eye_controls=eye, line_grid=NO_GRID)
    rgb_b = rrb.VisualBounds2D(x_range=[0.0, COLOUR_WH[0]], y_range=[0.0, COLOUR_WH[1]])
    depth_b = rrb.VisualBounds2D(x_range=[0.0, COLOUR_WH[0] / DEPTH_SCALE], y_range=[0.0, COLOUR_WH[1] / DEPTH_SCALE])

    def colour(shown: tuple[BodyModel, ...], masks: bool = False) -> list[rrb.Spatial2DView]:
        return [
            blueprints.camera_view(v, r, 0, contents=[*pane_contents(r, shown), *([] if masks else [f"- {schema.segmentation_path(r, 0)}/**"])], visual_bounds=rgb_b)
            for r, v in enumerate(VIEWS)
        ]

    depth = [blueprints.camera_view(f"{v} depth", r, DEPTH_CAM, contents=[f"+ {schema.depth_path(r, DEPTH_CAM)}"], visual_bounds=depth_b) for r, v in enumerate(VIEWS)]
    tabs = [
        *(rrb.Horizontal(*colour((m,)), name=f"Colour + {m.upper()}") for m in models),
        rrb.Horizontal(*colour((), True), name="Colour + masks"),
        rrb.Horizontal(*depth, name="Depth"),
    ]
    return rrb.Blueprint(rrb.Vertical(world, rrb.Tabs(*tabs, active_tab=0), row_shares=[1.0, 1.0]), blueprints.time_panel(), collapse_panels=True)


def world_contents(models: tuple[BodyModel, ...], *, cloud_rigs: tuple[int, ...] = ()) -> list[str]:
    # GROUND_PATH is excluded because older base files still hold a LineStrips3D grid there.
    return [
        "+ /world/**",
        f"- {fl.GROUND_PATH}",
        *(f"- {schema.depth_path(r, DEPTH_CAM)}" for r in range(len(VIEWS)) if r not in cloud_rigs),
        *(f"- {schema.segmentation_path(r, 0)}/**" for r in range(len(VIEWS))),
        *(f"- {schema.body_path(m)}/**" for m in BODY_MODELS if m not in models),
    ]


def pane_contents(rig: int, models: tuple[BodyModel, ...]) -> list[str]:
    return [
        "+ /world/**",
        *(f"- {schema.cam_path(o, c)}/**" for o in range(len(VIEWS)) for c in (0, DEPTH_CAM) if (o, c) != (rig, 0)),
        f"- {fl.GROUND_PATH}",
        f"- {fl.FLOOR_PATH}",
        *(f"- {schema.body_path(m)}/**" for m in BODY_MODELS if m not in models),
    ]
