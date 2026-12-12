"""FORM-HOI (nvidia/form-hoi): download, discovery, layered conversion and blueprints; see ``docs/form-hoi.md``."""

import re
import shutil
import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as rrb
from huggingface_hub import hf_hub_download

from dataforge import blueprints, objects, paths, schema, writing
from dataforge.datasets import form_hoi_layers as fl
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.form_hoi_body import MHR_LAYER, SOMA_LAYER, SOMA_LOD, BodyModel, MhrParams, read_mhr_params, write_mhr_layer
from dataforge.datasets.form_hoi_layers import DEPTH_CAM
from dataforge.datasets.form_hoi_source import DEPTH_SCALE, FRAME_RATE, SOURCE_REPO, SOURCE_REVISION, VIEWS, FormHoiEpisode, read_episode
from dataforge.identity import SequenceIdentity

DATASET: str = "form-hoi"
COLOUR_WH: tuple[int, int] = (1536, 1152)
BODY_MODELS: tuple[BodyModel, ...] = ("soma", "mhr")
DRAWN_MODELS: tuple[BodyModel, ...] = ("soma",)
SCENE_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((0.0, -2.2, -0.3), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))
CLOUD_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((2.5, -0.4, 2.0), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))  # inside room below ceiling
NO_GRID: rrb.archetypes.LineGrid3D = rrb.archetypes.LineGrid3D(visible=False)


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
    gpu_reads_raw: ClassVar[bool] = True
    gpu_step: ClassVar[str] = "dataforge-form-hoi-body"

    def gpu_command(self, sequences: tuple[str, ...] | None) -> list[str]:
        return ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", self.gpu_step, "--root", str(self.config.root.absolute()), *(("--sequences", *sequences) if sequences else ())]

    def remote_sequences(self) -> list[RemoteSequence]:
        path: Path = Path(hf_hub_download(SOURCE_REPO, "manifest/archives.parquet", repo_type="dataset", revision=SOURCE_REVISION, local_dir=self.config.root))
        rows = pq.read_table(path, columns=["sequence_id", "archive_path", "archive_size"]).to_pylist()
        return [RemoteSequence(r["sequence_id"], int(r["archive_size"]), (r["sequence_id"],), sequence_group(r["sequence_id"])) for r in rows]

    def download(self) -> None:
        listed: dict[str, RemoteSequence] = {row.key: row for row in self.remote_sequences()}
        keys: list[str] = list(self.config.sequences) if self.config.sequences is not None else list(listed)
        if unknown := [k for k in keys if k not in listed]:
            raise ValueError(f"{DATASET}: unknown sequence(s) {unknown}; see `dataforge-download {DATASET} --list-remote`")
        root: Path = self.config.root
        for key in keys:
            if (root / key / "hoi_metadata.yaml").is_file():
                continue
            tar: Path = Path(hf_hub_download(SOURCE_REPO, f"data/{key}.tar", repo_type="dataset", revision=SOURCE_REVISION, local_dir=root))
            partial: Path = root / f".{key}.partial"  # atomic extract so interrupted runs never look complete
            shutil.rmtree(partial, ignore_errors=True)
            with tarfile.open(tar) as archive:
                if any(not (n == key or n.startswith(f"{key}/")) for n in archive.getnames()):
                    raise ValueError(f"{tar}: members outside {key}/")
                archive.extractall(partial, filter="data")
            (partial / key).rename(root / key)
            partial.rmdir()
            tar.unlink()
            print(f"{DATASET}: extracted {key} ({self.row_size(listed[key]) / 1e9:.2f} GB)")

    def discover(self) -> list[tuple[SequenceIdentity, Path]]:
        episodes: list[Path] = sorted(p.parent for p in self.config.root.glob("*/hoi_metadata.yaml")) if self.config.root.is_dir() else []
        return [(SequenceIdentity(DATASET, (ep.name,)), ep) for ep in episodes]

    def raw_files(self, identity: SequenceIdentity, source: Path) -> tuple[Path, ...]:
        return tuple(sorted(p for p in source.rglob("*") if p.is_file()))

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        pending = [layer for layer in pending if layer not in self.gpu_layers]
        if not pending:
            return targets[paths.BASE_LAYER]
        with self.timer.stage("fetch"):
            episode: FormHoiEpisode = read_episode(source)
        self.timer.capture_s = episode.count / FRAME_RATE
        conf = episode.pose_valid.astype(np.float32)
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda rec: fl.write_base(rec, episode, identity),
            paths.OBJECT_POSE_LAYER: lambda rec: objects.log_object_pose(rec, episode.metadata.object.id, times_ns=episode.times_ns, frame_indices=episode.frame_indices, transforms=np.where(episode.pose_valid[:, None, None], episode.object_poses, np.nan), confidence=conf),
            paths.OBJECT_MESH_LAYER: lambda rec: objects.log_object_mesh(rec, episode.metadata.object.id, times_ns=episode.times_ns, frame_indices=episode.frame_indices, asset=rr.Asset3D(contents=episode.object_mesh_path.read_bytes(), media_type="model/gltf-binary"), confidence=conf, posed=episode.pose_valid, trust_threshold=0.0),
            fl.FLOOR_LAYER: lambda rec: fl.write_floor(rec, targets[paths.BASE_LAYER]),
            fl.MASKS_LAYER: lambda rec: require_frames(fl.write_masks_layer(rec, episode), 2 * len(episode.cameras) * episode.count, "mask"),
            fl.DEPTH_LAYER: lambda rec: require_frames(fl.write_depth_layer(rec, episode), len(episode.cameras) * episode.count, "depth"),
            MHR_LAYER: lambda rec: write_mhr_layer(rec, mhr_layer_params(episode), times_ns=episode.times_ns, frame_indices=episode.frame_indices),
        }
        self.write_layers(identity, targets, pending, writers)
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        return segment_layout(DRAWN_MODELS, cloud_rigs=(0,))

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        return [("soma only", segment_layout(DRAWN_MODELS)), ("depth cloud", segment_layout(DRAWN_MODELS, cloud_rigs=tuple(range(len(VIEWS))), eye=CLOUD_EYE))]

    def table_blueprint(self) -> rrb.Blueprint:
        world = rrb.Spatial3DView(name="World", origin="/world", contents=[*world_contents(DRAWN_MODELS), *blueprints.video_exclusions((r, 0) for r in range(len(VIEWS)))], eye_controls=SCENE_EYE, line_grid=NO_GRID)
        return blueprints.exoego_table_blueprint(world, blueprints.camera_view(VIEWS[0], 0, 0, contents=pane_contents(0, DRAWN_MODELS)))

    def table_fields(self) -> writing.TableFields:
        fields = tuple(writing.TableField(k, n) for k, n in (("property:episode:object_id", "object"), ("property:episode:person_id", "person"), ("property:capture:num_frames", "frames"), ("property:episode:failure_frames", "flagged frames")))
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
    world: rrb.Spatial3DView = rrb.Spatial3DView(name="World (front camera frame)", origin="/world", contents=world_contents(models, cloud_rigs=cloud_rigs), eye_controls=eye, line_grid=NO_GRID)
    rgb_b: rrb.VisualBounds2D = rrb.VisualBounds2D(x_range=[0.0, COLOUR_WH[0]], y_range=[0.0, COLOUR_WH[1]])
    depth_b: rrb.VisualBounds2D = rrb.VisualBounds2D(x_range=[0.0, COLOUR_WH[0] / DEPTH_SCALE], y_range=[0.0, COLOUR_WH[1] / DEPTH_SCALE])

    def colour(shown: tuple[BodyModel, ...], masks: bool = False) -> list[rrb.Spatial2DView]:
        return [blueprints.camera_view(v, r, 0, contents=[*pane_contents(r, shown), *([] if masks else [f"- {schema.segmentation_path(r, 0)}/**"])], visual_bounds=rgb_b) for r, v in enumerate(VIEWS)]

    depth: list[rrb.Spatial2DView] = [blueprints.camera_view(f"{v} depth", r, DEPTH_CAM, contents=[f"+ {schema.depth_path(r, DEPTH_CAM)}"], visual_bounds=depth_b) for r, v in enumerate(VIEWS)]
    tabs: list[rrb.Horizontal] = [*(rrb.Horizontal(*colour((m,)), name=f"Colour + {m.upper()}") for m in models), rrb.Horizontal(*colour((), True), name="Colour + masks"), rrb.Horizontal(*depth, name="Depth")]
    return rrb.Blueprint(rrb.Vertical(world, rrb.Tabs(*tabs, active_tab=0), row_shares=[1.0, 1.0]), blueprints.time_panel(), collapse_panels=True)


def world_contents(models: tuple[BodyModel, ...], *, cloud_rigs: tuple[int, ...] = ()) -> list[str]:
    # GROUND_PATH is excluded because older base files still hold a LineStrips3D grid there.
    return ["+ /world/**", f"- {fl.GROUND_PATH}", *(f"- {schema.depth_path(r, DEPTH_CAM)}" for r in range(len(VIEWS)) if r not in cloud_rigs), *(f"- {schema.segmentation_path(r, 0)}/**" for r in range(len(VIEWS))), *(f"- {schema.body_path(m)}/**" for m in BODY_MODELS if m not in models)]


def pane_contents(rig: int, models: tuple[BodyModel, ...]) -> list[str]:
    return ["+ /world/**", *(f"- {schema.cam_path(o, c)}/**" for o in range(len(VIEWS)) for c in (0, DEPTH_CAM) if (o, c) != (rig, 0)), f"- {fl.GROUND_PATH}", f"- {fl.FLOOR_PATH}", *(f"- {schema.body_path(m)}/**" for m in BODY_MODELS if m not in models)]
