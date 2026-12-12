"""FORM-HOI (nvidia/form-hoi): download, discovery and layered conversion; see ``docs/form-hoi.md``."""

import re
import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as rrb
from huggingface_hub import hf_hub_download

from dataforge import blueprints, paths, schema, writing
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.form_hoi_body import MHR_LAYER, SOMA_LAYER, BodyModel
from dataforge.datasets.form_hoi_depth import DEPTH_CAM, DEPTH_LAYER, write_depth_layer
from dataforge.datasets.form_hoi_layers import GROUND_PATH, write_base, write_object_mesh, write_object_pose
from dataforge.datasets.form_hoi_masks import MASKS_LAYER, write_masks_layer
from dataforge.datasets.form_hoi_source import DEPTH_SCALE, FRAME_RATE, SOURCE_REPO, SOURCE_REVISION, VIEWS, FormHoiEpisode, read_episode
from dataforge.identity import SequenceIdentity

DATASET: str = "form-hoi"
MANIFEST: str = "manifest/archives.parquet"
"""One row per sequence: ``sequence_id``, ``archive_path`` (``data/<sequence_id>.tar``), ``archive_size``, ``archive_sha256``."""
COLOUR_WH: tuple[int, int] = (1536, 1152)
"""Colour grid of every view (the release crops the rectified 1920x1200 images to it); depth is half of it."""
BODY_MODELS: tuple[BodyModel, ...] = ("soma", "mhr")
"""The two body layers, each at ``schema.body_path(model)``."""
TAKE_SUFFIX: re.Pattern[str] = re.compile(r"_\d+$")
"""The take number ending a sequence id (``..._rotate_01``)."""
STAMP_PREFIX: re.Pattern[str] = re.compile(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_")
"""The capture time starting a sequence id."""


def sequence_group(sequence_id: str) -> str:
    """Object and task of a sequence (``big_fish_hook_rotate``): its id without capture time and take number.

    The object id alone is only in the tar's ``hoi_metadata.yaml`` (object ids contain underscores), so the listing
    stratifies over object + task, which nests inside the object.
    """
    return TAKE_SUFFIX.sub("", STAMP_PREFIX.sub("", sequence_id))


@dataclass
class FormHoiConfig(DataforgeDatasetConfig):
    """FORM-HOI from its per-sequence tars, extracted under ``root``."""

    command: ClassVar[str] = DATASET
    """CLI name."""
    _target: type = field(default_factory=lambda: FormHoiDataset)
    """Dataset constructor."""
    root: Path = field(default_factory=lambda: paths.raw_root() / DATASET)
    """Extracted episodes, one ``<sequence_id>/`` directory each."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Two cheap sequences with different objects, persons and calibration sessions."""
        return (
            "2026-04-07_13-27-49_big_fish_hook_rotate_01",  # the smallest archive (234 MB, 163 frames), no failure segments
            "2026-02-20_17-04-41_blue_trash_can_drag_003",  # 1,071 frames with 4 failure segments; a February session without record_datetime
        )


class FormHoiDataset(DataforgeDataset[FormHoiConfig, Path]):
    """Four static RGB-D views around one person and one object, with object poses and SOMA / MHR bodies."""

    final_per_raw = 0.32
    """Smoke tier, December 2026: 1.716 GB of tars -> 0.555 GB over base, object_pose, object_mesh, depth, masks, soma and mhr
    (mhr 0.277 GB, half of it: 224 KB a frame of posed vertices)."""

    download_selects = True
    """``download()`` fetches only the selected sequences' tars."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, paths.OBJECT_POSE_LAYER, paths.OBJECT_MESH_LAYER, DEPTH_LAYER, MASKS_LAYER, SOMA_LAYER, MHR_LAYER)
    body_layers: ClassVar[tuple[str, ...]] = (SOMA_LAYER, MHR_LAYER)
    """Written by ``dataforge-form-hoi-body`` (its own GPU environment), not by ``convert``; listed so register finds them."""

    def manifest(self) -> list[RemoteSequence]:
        """The release manifest at the pinned revision (272 KB, fetched once into ``root/manifest``)."""
        path: Path = Path(hf_hub_download(SOURCE_REPO, MANIFEST, repo_type="dataset", revision=SOURCE_REVISION, local_dir=self.config.root))
        table = pq.read_table(path, columns=["sequence_id", "archive_path", "archive_size"]).to_pylist()
        return [
            RemoteSequence(row["sequence_id"], int(row["archive_size"]), (row["sequence_id"],), sequence_group(row["sequence_id"])) for row in table
        ]

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every sequence of the release, one tar each, grouped by object + task (``sequence_group``)."""
        return self.manifest()

    def download(self) -> None:
        """Fetch each selected sequence's tar, extract it beside the others and delete the tar."""
        listed: dict[str, RemoteSequence] = {row.key: row for row in self.manifest()}
        keys: list[str] = list(self.config.sequences) if self.config.sequences is not None else list(listed)
        unknown: list[str] = [key for key in keys if key not in listed]
        if unknown:
            raise ValueError(f"{DATASET}: unknown sequence(s) {unknown}; see `dataforge-download {DATASET} --list-remote`")
        root: Path = self.config.root
        for key in keys:
            if (root / key / "hoi_metadata.yaml").is_file():
                continue
            tar: Path = Path(hf_hub_download(SOURCE_REPO, f"data/{key}.tar", repo_type="dataset", revision=SOURCE_REVISION, local_dir=root))
            with tarfile.open(tar) as archive:
                names: list[str] = archive.getnames()
                if any(not (name == key or name.startswith(f"{key}/")) for name in names):
                    raise ValueError(f"{tar}: members outside {key}/")
                archive.extractall(root, filter="data")
            tar.unlink()
            print(f"{DATASET}: extracted {key} ({self.row_size(listed[key]) / 1e9:.2f} GB)")

    def discover(self) -> list[tuple[SequenceIdentity, Path]]:
        root: Path = self.config.root
        episodes: list[Path] = sorted(path.parent for path in root.glob("*/hoi_metadata.yaml")) if root.is_dir() else []
        return [(SequenceIdentity(DATASET, (episode.name,)), episode) for episode in episodes]

    def raw_files(self, identity: SequenceIdentity, source: Path) -> tuple[Path, ...]:
        """Every extracted file of the episode."""
        return tuple(sorted(path for path in source.rglob("*") if path.is_file()))

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        if not [layer for layer in pending if layer not in self.body_layers]:
            return targets[paths.BASE_LAYER]
        with self.timer.stage("fetch"):
            episode: FormHoiEpisode = read_episode(source)
        self.timer.capture_s = episode.count / FRAME_RATE
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda recording: write_base(recording, episode, identity),
            paths.OBJECT_POSE_LAYER: lambda recording: write_object_pose(recording, episode),
            paths.OBJECT_MESH_LAYER: lambda recording: write_object_mesh(recording, episode),
            MASKS_LAYER: lambda recording: print(f"{identity.recording_id}: {write_masks_layer(recording, episode)} mask frames"),
            DEPTH_LAYER: lambda recording: print(f"{identity.recording_id}: {write_depth_layer(recording, episode)} depth frames"),
        }
        self.write_layers(identity, targets, [layer for layer in pending if layer not in self.body_layers], writers)
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        """Both body models (SOMA and MHR) over the four colour views and in the world, for comparing them in one view."""
        return segment_layout(BODY_MODELS)

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        """One body model at a time, so each can be judged against the video alone."""
        return [(f"{model} only", segment_layout((model,))) for model in BODY_MODELS]

    def table_blueprint(self) -> rrb.Blueprint:
        """The world without the videos beside the front view; the per-frame body meshes stay in the full view."""
        no_meshes: list[str] = [f"- {schema.body_path(model)}/mesh" for model in BODY_MODELS]
        return blueprints.exoego_table_blueprint(
            rrb.Spatial3DView(
                name="World",
                origin="/world",
                contents=[*world_contents(BODY_MODELS), *no_meshes, *blueprints.video_exclusions((rig, 0) for rig in range(len(VIEWS)))],
            ),
            blueprints.camera_view(VIEWS[0], 0, 0, contents=[*pane_contents(0, BODY_MODELS), *no_meshes], visual_bounds=image_bounds(1)),
        )

    def table_fields(self) -> writing.TableFields:
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:episode:object_id", "object"),
            writing.TableField("property:episode:person_id", "person"),
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:episode:failure_frames", "flagged frames"),
        )
        return writing.TableFields(cards=fields, table=fields)


def segment_layout(models: tuple[BodyModel, ...]) -> rrb.Blueprint:
    """The world (frusta, floor, object, ``models``) above a tab row: colour views with the object and ``models`` over
    them, the same with the human / object masks, and the depth views. The row gets half the height: four 4:3 views side
    by side need it."""
    world: rrb.Spatial3DView = rrb.Spatial3DView(name="World (front camera frame)", origin="/world", contents=world_contents(models))

    def colour(masks: bool) -> list[rrb.Spatial2DView]:
        return [
            blueprints.camera_view(
                view,
                rig,
                0,
                contents=[*pane_contents(rig, models), *([] if masks else [f"- {schema.segmentation_path(rig, 0)}/**"])],
                visual_bounds=image_bounds(1),
            )
            for rig, view in enumerate(VIEWS)
        ]

    depth: list[rrb.Spatial2DView] = [
        blueprints.camera_view(
            f"{view} depth", rig, DEPTH_CAM, contents=[f"+ {schema.depth_path(rig, DEPTH_CAM)}"], visual_bounds=image_bounds(DEPTH_SCALE)
        )
        for rig, view in enumerate(VIEWS)
    ]
    strip: rrb.Tabs = rrb.Tabs(
        rrb.Horizontal(*colour(masks=False), name="Colour + bodies"),
        rrb.Horizontal(*colour(masks=True), name="Colour + masks"),
        rrb.Horizontal(*depth, name="Depth"),
        active_tab=0,
    )
    return rrb.Blueprint(rrb.Vertical(world, strip, row_shares=[1.0, 1.0]), collapse_panels=True)


def body_exclusions(models: tuple[BodyModel, ...]) -> list[str]:
    """Rules that drop the body models not in ``models``."""
    return [f"- {schema.body_path(model)}/**" for model in BODY_MODELS if model not in models]


def world_contents(models: tuple[BodyModel, ...]) -> list[str]:
    """Everything under the world except the depth images (a 3D view would draw them as clouds over the scene), the masks
    and the body models not in ``models``."""
    return [
        "+ /world/**",
        *(f"- {schema.depth_path(rig, DEPTH_CAM)}" for rig in range(len(VIEWS))),
        *(f"- {schema.segmentation_path(rig, 0)}/**" for rig in range(len(VIEWS))),
        *body_exclusions(models),
    ]


def pane_contents(rig: int, models: tuple[BodyModel, ...]) -> list[str]:
    """One camera's pane: its video, masks and the world's geometry projected into it, without the other cameras, the
    floor grid or the body models not in ``models``."""
    return [
        "+ /world/**",
        *(f"- {schema.cam_path(other, cam)}/**" for other in range(len(VIEWS)) for cam in (0, DEPTH_CAM) if (other, cam) != (rig, 0)),
        f"- {GROUND_PATH}",
        *body_exclusions(models),
    ]


def image_bounds(scale: int) -> rrb.VisualBounds2D:
    """The image rectangle of a view at 1/``scale`` of the colour grid, so a pane shows the frame and not what projects off it."""
    width, height = COLOUR_WH
    return rrb.VisualBounds2D(x_range=[0.0, width / scale], y_range=[0.0, height / scale])
