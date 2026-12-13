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
from dataforge.datasets import form_hoi_body as fb
from dataforge.datasets import form_hoi_layers as fl
from dataforge.datasets import form_hoi_source as fs
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.form_hoi_body import read_mhr_params
from dataforge.datasets.form_hoi_layers import DEPTH_CAM
from dataforge.identity import SequenceIdentity
from dataforge.records import decode, decode_values

DATASET, EXTRACTED_MANIFEST, COLOUR_WH = "form-hoi", ".form_hoi_files.json", (1536, 1152)
BODY_MODELS: tuple[fb.BodyModel, ...] = ("soma", "mhr")
DRAWN_MODELS: tuple[fb.BodyModel, ...] = ("soma",)
SCENE_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((0.0, -2.2, -0.3), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))
CLOUD_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((2.5, -0.4, 2.0), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))
NO_GRID: rrb.archetypes.LineGrid3D = rrb.archetypes.LineGrid3D(visible=False)


@serde
@dataclass(frozen=True, slots=True)
class ArchiveRow:
    sequence_id: str
    archive_path: str
    archive_size: int

    def __post_init__(self) -> None:
        sid = self.sequence_id
        if not sid or "/" in sid or "\\" in sid or sid.startswith(".") or self.archive_size <= 0 or self.archive_path != f"data/{sid}.tar":
            raise ValueError(f"invalid FORM-HOI ArchiveRow: {self}")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class EpisodeManifest:
    files: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.files)) != len(self.files) or any(not r or "\\" in r or Path(r).is_absolute() or any(p in ("", ".", "..", EXTRACTED_MANIFEST) for p in Path(r).parts) for r in self.files):
            raise ValueError(f"invalid FORM-HOI manifest path in {self.files!r}")


def _read_manifest(source: Path) -> EpisodeManifest | None:
    m: Path = source / EXTRACTED_MANIFEST
    if m.is_symlink():
        raise ValueError(f"refusing symlink manifest {m}")
    return decode(EpisodeManifest, m.read_text(), source=str(m)) if m.is_file() else None


def _owned_episode_files(source: Path) -> tuple[Path, ...]:
    if source.is_symlink():
        raise ValueError(f"refusing symlink episode directory {source}")
    parsed = _read_manifest(source)
    files: list[Path] = []
    for cand in ([source / r for r in parsed.files] if parsed else fs.episode_files(source)):
        if cand.exists() or cand.is_symlink():
            paths.check_confined(cand, root=source)
            if cand.is_file():
                files.append(cand)
    meta = source / "hoi_metadata.yaml"
    return tuple([*(p for p in files if p == meta), *sorted(p for p in files if p != meta), *([source / EXTRACTED_MANIFEST] if parsed else [])])


def _episode_complete(episode_dir: Path) -> bool:
    if not episode_dir.is_dir() or episode_dir.is_symlink() or ((parsed := _read_manifest(episode_dir)) is not None and not parsed.files):
        return False
    try:
        checks = [*(episode_dir / r for r in (parsed.files if parsed else ())), *fs.episode_files(episode_dir, require_depth_mkv=True)]
    except FileNotFoundError:
        return False
    for cand in checks:
        if not cand.exists() or cand.is_symlink():
            return False
        paths.check_confined(cand, root=episode_dir)
        if not cand.is_file():
            return False
    return True


def sequence_group(sequence_id: str) -> str: return re.sub(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_|_\d+$", "", sequence_id)


@dataclass
class FormHoiConfig(DataforgeDatasetConfig):
    command: ClassVar[str] = DATASET
    _target: type = field(default_factory=lambda: FormHoiDataset)
    root: Path = field(default_factory=lambda: paths.raw_root() / DATASET)

    @property
    def smoke_segments(self) -> tuple[str, ...]: return ("2026-04-07_13-27-49_big_fish_hook_rotate_01", "2026-02-20_17-04-41_blue_trash_can_drag_003")


class FormHoiDataset(DataforgeDataset[FormHoiConfig, Path]):
    final_per_raw, download_selects, gpu_reads_raw, gpu_step = 0.12, True, True, "dataforge-form-hoi-body"
    layers: tuple[str, ...] = (paths.BASE_LAYER, paths.OBJECT_POSE_LAYER, paths.OBJECT_MESH_LAYER, fl.DEPTH_LAYER, paths.MASKS_LAYER, fb.SOMA_LAYER, fb.MHR_LAYER, fl.FLOOR_LAYER)
    gpu_layers: ClassVar[tuple[str, ...]] = (fb.SOMA_LAYER,)
    gpu_layer_properties: ClassVar[dict[str, dict[str, str]]] = {fb.SOMA_LAYER: {"soma:lod": fb.SOMA_LOD}}
    gpu_layer_components: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {fb.SOMA_LAYER: {f"{schema.body_path(fb.SOMA_LAYER)}/mesh": ("Mesh3D:vertex_positions",), f"{schema.body_path(fb.SOMA_LAYER)}/joints": ("Points3D:positions",), f"{schema.body_path(fb.SOMA_LAYER)}/params": ("poses", "transl")}}
    gpu_layer_static: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {fb.SOMA_LAYER: {f"{schema.body_path(fb.SOMA_LAYER)}/mesh": ("Mesh3D:triangle_indices",)}}

    def raw_lock(self, key: str) -> AbstractContextManager[None]:
        @contextmanager
        def _locked() -> Iterator[None]:
            lock_dir = Path(tempfile.gettempdir()) / "dataforge-form-hoi-locks" / hashlib.sha256(str(self.config.root.resolve()).encode()).hexdigest()[:16]
            lock_dir.mkdir(parents=True, exist_ok=True)
            with (lock_dir / f"{key}.lock").open("w") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                yield
        return _locked()

    def gpu_command(self, sequences: tuple[str, ...] | None) -> list[str]:
        return ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", self.gpu_step, "--root", str(self.config.root.absolute()), *(("--sequences", *sequences) if sequences else ())]

    def remote_sequences(self) -> list[RemoteSequence]:
        path = Path(hf_hub_download(fs.SOURCE_REPO, "manifest/archives.parquet", repo_type="dataset", revision=fs.SOURCE_REVISION, local_dir=self.config.root))
        rows = [decode_values(ArchiveRow, r, source=path) for r in pq.read_table(path, columns=["sequence_id", "archive_path", "archive_size"]).to_pylist()]
        if len({r.sequence_id for r in rows}) != len(rows):
            raise ValueError(f"{path}: duplicate sequence_id in manifest")
        return [RemoteSequence(r.sequence_id, r.archive_size, (r.sequence_id,), sequence_group(r.sequence_id)) for r in rows]

    def raw_present(self, row: RemoteSequence) -> bool: return _episode_complete(self.raw_root / row.key)
    def discover(self) -> list[tuple[SequenceIdentity, Path]]: return [(SequenceIdentity(DATASET, (p.parent.name,)), p.parent) for p in sorted(self.config.root.glob("*/hoi_metadata.yaml"))] if self.config.root.is_dir() else []
    def raw_files(self, identity: SequenceIdentity, source: Path) -> tuple[Path, ...]: return _owned_episode_files(source)

    def download(self) -> None:
        listed = {r.key: r for r in self.remote_sequences()}
        keys = list(self.config.sequences) if self.config.sequences is not None else list(listed)
        if unknown := [k for k in keys if k not in listed]:
            raise ValueError(f"{DATASET}: unknown sequence(s) {unknown}")
        root = self.config.root
        root.mkdir(parents=True, exist_ok=True)
        for key in keys:
            with self.raw_lock(key):
                for stale in root.glob(f".{key}.partial*"):
                    shutil.rmtree(stale, ignore_errors=True)
                target = root / key
                if _episode_complete(target):
                    continue
                if target.is_symlink():
                    raise ValueError(f"refusing symlink episode directory {target}")
                partial, tar = Path(tempfile.mkdtemp(prefix=f".{key}.partial.", dir=root)), None
                try:
                    tar = Path(hf_hub_download(fs.SOURCE_REPO, f"data/{key}.tar", repo_type="dataset", revision=fs.SOURCE_REVISION, local_dir=partial))
                    with tarfile.open(tar) as archive:
                        if any(not (n == key or n.startswith(f"{key}/")) or Path(n).name == EXTRACTED_MANIFEST for n in archive.getnames()):
                            raise ValueError(f"{tar}: members outside {key}/")
                        archive.extractall(partial, filter="data")
                    extracted = partial / key
                    rels = tuple(sorted(p.relative_to(extracted).as_posix() for p in extracted.rglob("*") if p.is_file()))
                    manifest_json = to_json(EpisodeManifest(files=rels))
                    if not target.exists():
                        (extracted / EXTRACTED_MANIFEST).write_text(manifest_json)
                        extracted.rename(target)
                    else:
                        for rel in rels:
                            dest = target / rel
                            paths.check_confined(dest, root=target)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            (extracted / rel).replace(dest)
                        (target / EXTRACTED_MANIFEST).write_text(manifest_json)
                finally:
                    if tar is not None:
                        tar.unlink(missing_ok=True)
                    shutil.rmtree(partial, ignore_errors=True)
            print(f"{DATASET}: extracted {key} ({self.row_size(listed[key]) / 1e9:.2f} GB)")

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        if not (pending := [layer for layer in pending if layer not in self.gpu_layers]):
            return targets[paths.BASE_LAYER]
        with self.timer.stage("fetch"):
            episode = fs.read_episode(source)
        self.timer.capture_s = episode.count / fs.FRAME_RATE
        conf, obj_id, obj_tf = episode.pose_valid.astype(np.float32), episode.metadata.object.id, np.where(episode.pose_valid[:, None, None], episode.object_poses, np.nan)
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda rec: fl.write_base(rec, episode, identity),
            paths.OBJECT_POSE_LAYER: lambda rec: objects.log_object_pose(rec, obj_id, times_ns=episode.times_ns, frame_indices=episode.frame_indices, transforms=obj_tf, confidence=conf),
            paths.OBJECT_MESH_LAYER: lambda rec: objects.log_object_mesh(rec, obj_id, times_ns=episode.times_ns, frame_indices=episode.frame_indices, asset=rr.Asset3D(contents=episode.object_mesh_path.read_bytes(), media_type="model/gltf-binary"), confidence=conf, posed=episode.pose_valid, trust_threshold=0.0),
            paths.MASKS_LAYER: lambda rec: require_frames(fl.write_masks_layer(rec, episode), len(episode.cameras) * episode.count, "mask"),
            fl.DEPTH_LAYER: lambda rec: require_frames(fl.write_depth_layer(rec, episode), len(episode.cameras) * episode.count, "depth"),
            fb.MHR_LAYER: lambda rec: fb.write_mhr_layer(rec, mhr_layer_params(episode), times_ns=episode.times_ns, frame_indices=episode.frame_indices),
        }
        self.write_layers(identity, targets, [layer for layer in pending if layer != fl.FLOOR_LAYER], writers)
        if fl.FLOOR_LAYER in pending:
            with self.timer.stage(f"write:{fl.FLOOR_LAYER}"), self.layer_recording(identity, fl.FLOOR_LAYER, targets[fl.FLOOR_LAYER]) as rec:
                fl.write_floor(rec, targets[paths.BASE_LAYER])
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint: return segment_layout(DRAWN_MODELS, cloud_rigs=(0,))
    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]: return [("soma only", segment_layout(DRAWN_MODELS)), ("depth cloud", segment_layout(DRAWN_MODELS, cloud_rigs=tuple(range(len(fs.VIEWS))), eye=CLOUD_EYE))]
    def table_blueprint(self) -> rrb.Blueprint:
        return blueprints.exoego_table_blueprint(rrb.Spatial3DView(name="World", origin="/world", contents=[*world_contents(DRAWN_MODELS), *blueprints.video_exclusions((r, 0) for r in range(len(fs.VIEWS)))], eye_controls=SCENE_EYE, line_grid=NO_GRID), blueprints.camera_view(fs.VIEWS[0], 0, 0, contents=[*pane_contents(0, DRAWN_MODELS), f"- {schema.segmentation_path(0, 0)}/**"]))
    def table_fields(self) -> writing.TableFields:
        fields = tuple(writing.TableField(k, n) for k, n in (("property:episode:object_id", "object"), ("property:episode:person_id", "person"), ("property:capture:num_frames", "frames"), ("property:episode:failure_frames", "flagged frames")))
        return writing.TableFields(cards=fields, table=fields)


def mhr_layer_params(episode: fs.FormHoiEpisode) -> fb.MhrParams:
    if len((params := read_mhr_params(episode.mhr_params_path)).model_params) != episode.count:
        raise ValueError(f"{episode.mhr_params_path}: {len(params.model_params)} frames, the episode has {episode.count}")
    return params


def require_frames(written: int, expected: int, kind: str) -> None:
    if written != expected:
        raise ValueError(f"wrote {written} {kind} frames, expected {expected}")


def segment_layout(models: tuple[fb.BodyModel, ...], *, cloud_rigs: tuple[int, ...] = (), eye: rrb.EyeControls3D = SCENE_EYE) -> rrb.Blueprint:
    world = rrb.Spatial3DView(name="World (front camera frame)", origin="/world", contents=world_contents(models, cloud_rigs=cloud_rigs), eye_controls=eye, line_grid=NO_GRID)
    rgb_b, depth_b = rrb.VisualBounds2D(x_range=[0.0, COLOUR_WH[0]], y_range=[0.0, COLOUR_WH[1]]), rrb.VisualBounds2D(x_range=[0.0, COLOUR_WH[0] / fs.DEPTH_SCALE], y_range=[0.0, COLOUR_WH[1] / fs.DEPTH_SCALE])
    colour = lambda shown, masks=False: [blueprints.camera_view(v, r, 0, contents=[*pane_contents(r, shown), "- /world/gt/objects/**" if masks else f"- {schema.segmentation_path(r, 0)}/**"], visual_bounds=rgb_b) for r, v in enumerate(fs.VIEWS)]  # noqa: E731
    depth = [blueprints.camera_view(f"{v} depth", r, DEPTH_CAM, contents=[f"+ {schema.depth_path(r, DEPTH_CAM)}"], visual_bounds=depth_b) for r, v in enumerate(fs.VIEWS)]
    return rrb.Blueprint(rrb.Vertical(world, rrb.Tabs(*(rrb.Horizontal(*colour((m,)), name=f"Colour + {m.upper()}") for m in models), rrb.Horizontal(*colour((), True), name="Colour + masks"), rrb.Horizontal(*depth, name="Depth"), active_tab=0), row_shares=[1.0, 1.0]), blueprints.time_panel(), collapse_panels=True)


def world_contents(models: tuple[fb.BodyModel, ...], *, cloud_rigs: tuple[int, ...] = ()) -> list[str]:
    return ["+ /world/**", f"- {fl.GROUND_PATH}", *(f"- {schema.depth_path(r, DEPTH_CAM)}" for r in range(len(fs.VIEWS)) if r not in cloud_rigs), *(f"- {schema.segmentation_path(r, 0)}/**" for r in range(len(fs.VIEWS))), *(f"- {schema.body_path(m)}/**" for m in BODY_MODELS if m not in models)]


def pane_contents(rig: int, models: tuple[fb.BodyModel, ...]) -> list[str]:
    return ["+ /world/**", *(f"- {schema.cam_path(o, c)}/**" for o in range(len(fs.VIEWS)) for c in (0, DEPTH_CAM) if (o, c) != (rig, 0)), f"- {fl.GROUND_PATH}", f"- {fl.FLOOR_PATH}", *(f"- {schema.body_path(m)}/**" for m in BODY_MODELS if m not in models)]
