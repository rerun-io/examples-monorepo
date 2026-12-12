"""FORM-HOI (nvidia/form-hoi): download, discovery and layered conversion; see ``docs/form-hoi.md``."""

import re
import shutil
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
from dataforge.datasets.form_hoi_body import (
    BODY_GEOMETRY,
    MHR_LAYER,
    SOMA_LAYER,
    BodyModel,
    BodyTrack,
    MhrParams,
    mhr_track,
    read_mhr_mesh,
    read_mhr_params,
    write_body_layer,
)
from dataforge.datasets.form_hoi_depth import DEPTH_CAM, DEPTH_LAYER, write_depth_layer
from dataforge.datasets.form_hoi_layers import FLOOR_LAYER, FLOOR_PATH, GROUND_PATH, write_base, write_floor, write_object_mesh, write_object_pose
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
DRAWN_MODELS: tuple[BodyModel, ...] = ("soma",)
"""The body models the layouts draw: SOMA (xlo mesh and keypoints); the ``mhr`` layer holds parameters only."""
MODEL_NAMES: dict[BodyModel, str] = {"soma": "SOMA", "mhr": "MHR"}
"""Tab names of the body models."""
SCENE_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((0.0, -2.2, -0.3), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))
"""Above and behind the front camera, looking down into the capture volume (the four cameras stand about 3 m around
(0, 0, 3); the world's y axis points down), so the person fills a good part of the view."""
CLOUD_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((2.5, -0.4, 2.0), (0.0, 0.6, 3.2), (0.0, -1.0, 0.0))
"""The depth-cloud layout's eye: inside the room below the ceiling, beside the left camera, looking at the capture volume.
``SCENE_EYE`` sits above the room's ceiling points, so with the clouds on it saw only the ceiling."""
FRONT_CLOUD: tuple[int, ...] = (0,)
"""The default 3D view's depth cloud: the front camera's only (Pablo, 2026-12-12). One cloud costs about nothing per frame,
four about 2x and hide the person from the default eye (W8, M5); the four stay in the ``depth cloud`` layout."""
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

    final_per_raw = 0.12
    """Small tier with the body layout of 2026-12-12 (SOMA xlo mesh, MHR parameters only), from the registered files: 312.4 GB
    of tars -> 36.4 GB over base 23.70, depth 5.22, object_mesh 3.05, masks 2.05, soma 2.06, mhr 0.31, object_pose 0.02
    (smoke: 0.14). The earlier layout (SOMA low + MHR lod1 meshes) measured 0.32."""

    download_selects = True
    """``download()`` fetches only the selected sequences' tars."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, paths.OBJECT_POSE_LAYER, paths.OBJECT_MESH_LAYER, DEPTH_LAYER, MASKS_LAYER, SOMA_LAYER, MHR_LAYER, FLOOR_LAYER)
    gpu_layers: ClassVar[tuple[str, ...]] = (SOMA_LAYER,)
    """Written by ``dataforge-form-hoi-body`` (the SOMA forward, CUDA environment ``dataforge-soma-x``)."""

    gpu_reads_raw: ClassVar[bool] = True
    """The SOMA forward reads ``soma_params.npz`` from the raw episode."""

    gpu_step: ClassVar[str] = "dataforge-form-hoi-body"

    def gpu_command(self, sequences: tuple[str, ...] | None) -> list[str]:
        """``dataforge-form-hoi-body`` over the selected episodes, under this dataset's raw root (an explicit ``--root`` of the tier
        reaches the step, which otherwise reads ``DATAFORGE_RAW_ROOT``'s)."""
        selection: tuple[str, ...] = ("--sequences", *sequences) if sequences else ()
        return ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", self.gpu_step, "--root", str(self.config.root.absolute()), *selection]

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every sequence of the release manifest at the pinned revision (272 KB, fetched once into ``root/manifest``), one
        tar each, grouped by object + task (``sequence_group``)."""
        path: Path = Path(hf_hub_download(SOURCE_REPO, MANIFEST, repo_type="dataset", revision=SOURCE_REVISION, local_dir=self.config.root))
        table = pq.read_table(path, columns=["sequence_id", "archive_path", "archive_size"]).to_pylist()
        return [
            RemoteSequence(row["sequence_id"], int(row["archive_size"]), (row["sequence_id"],), sequence_group(row["sequence_id"])) for row in table
        ]

    def download(self) -> None:
        """Fetch each selected sequence's tar, extract it beside the others and delete the tar.

        Each tar extracts into ``.<key>.partial/`` and moves to ``<key>/`` only when complete, so an interrupted
        extraction is redone on the next run instead of being skipped as a half episode."""
        listed: dict[str, RemoteSequence] = {row.key: row for row in self.remote_sequences()}
        keys: list[str] = list(self.config.sequences) if self.config.sequences is not None else list(listed)
        unknown: list[str] = [key for key in keys if key not in listed]
        if unknown:
            raise ValueError(f"{DATASET}: unknown sequence(s) {unknown}; see `dataforge-download {DATASET} --list-remote`")
        root: Path = self.config.root
        for key in keys:
            if (root / key / "hoi_metadata.yaml").is_file():
                continue
            tar: Path = Path(hf_hub_download(SOURCE_REPO, f"data/{key}.tar", repo_type="dataset", revision=SOURCE_REVISION, local_dir=root))
            partial: Path = root / f".{key}.partial"
            shutil.rmtree(partial, ignore_errors=True)
            with tarfile.open(tar) as archive:
                names: list[str] = archive.getnames()
                if any(not (name == key or name.startswith(f"{key}/")) for name in names):
                    raise ValueError(f"{tar}: members outside {key}/")
                archive.extractall(partial, filter="data")
            (partial / key).rename(root / key)
            partial.rmdir()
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
        pending = [layer for layer in pending if layer not in self.gpu_layers]
        if not pending:
            return targets[paths.BASE_LAYER]
        with self.timer.stage("fetch"):
            episode: FormHoiEpisode = read_episode(source)
        self.timer.capture_s = episode.count / FRAME_RATE
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda recording: write_base(recording, episode, identity),
            paths.OBJECT_POSE_LAYER: lambda recording: write_object_pose(recording, episode),
            paths.OBJECT_MESH_LAYER: lambda recording: write_object_mesh(recording, episode),
            FLOOR_LAYER: lambda recording: write_floor(recording, written_base(identity)),
            MASKS_LAYER: lambda recording: require_frames(write_masks_layer(recording, episode), 2 * len(episode.cameras) * episode.count, "mask"),
            DEPTH_LAYER: lambda recording: require_frames(write_depth_layer(recording, episode), len(episode.cameras) * episode.count, "depth"),
            MHR_LAYER: lambda recording: write_body_layer(
                recording, mhr_layer_track(episode), times_ns=episode.times_ns, frame_indices=episode.frame_indices
            ),
        }
        self.write_layers(identity, targets, pending, writers)
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        """SOMA, the floor and the front camera's depth cloud in the world, SOMA over the colour views (tabs: colour + SOMA,
        colour + masks, depth); MHR is logged as parameters only, so no view draws it."""
        return segment_layout(DRAWN_MODELS, cloud_rigs=FRONT_CLOUD)

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        """``soma only``: body, object and floor with no depth cloud, the cheap view that decodes no depth (the default
        draws the front camera's cloud); kept on Pablo's instruction of 2026-12-12. ``depth cloud``: the four depth clouds
        in 3D, seen from inside the room (four cost 2.3x the frame time)."""
        return [
            ("soma only", segment_layout(DRAWN_MODELS)),
            ("depth cloud", segment_layout(DRAWN_MODELS, cloud_rigs=tuple(range(len(VIEWS))), eye=CLOUD_EYE)),
        ]

    def table_blueprint(self) -> rrb.Blueprint:
        """The capture volume with the SOMA body beside the front view. The pane has no visual bounds: the preview plays a
        360x270 copy of the video, which the colour grid's bounds would shrink to a corner."""
        return blueprints.exoego_table_blueprint(
            rrb.Spatial3DView(
                name="World",
                origin="/world",
                contents=[*world_contents(DRAWN_MODELS), *blueprints.video_exclusions((rig, 0) for rig in range(len(VIEWS)))],
                eye_controls=SCENE_EYE,
                line_grid=NO_GRID,
            ),
            blueprints.camera_view(VIEWS[0], 0, 0, contents=pane_contents(0, DRAWN_MODELS)),
        )

    def table_fields(self) -> writing.TableFields:
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:episode:object_id", "object"),
            writing.TableField("property:episode:person_id", "person"),
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:episode:failure_frames", "flagged frames"),
        )
        return writing.TableFields(cards=fields, table=fields)


def mhr_layer_track(episode: FormHoiEpisode) -> BodyTrack:
    """The ``mhr`` layer's track: the parameters, checked against the episode's frame count; the shipped mesh is read only
    when the layer draws it (``BODY_GEOMETRY``), as reading it costs 240 MB a 1,071-frame episode.

    Raises:
        ValueError: ``mhr_params_mv.pt`` has another number of frames than the episode.
    """
    params: MhrParams = read_mhr_params(episode.mhr_params_path)
    if len(params.model_params) != episode.count:
        raise ValueError(f"{episode.mhr_params_path}: {len(params.model_params)} frames, the episode has {episode.count}")
    return mhr_track(params, read_mhr_mesh(episode.mhr_mesh_path) if BODY_GEOMETRY["mhr"] else None)


def written_base(identity: SequenceIdentity) -> Path:
    """The segment's newest base layer under ``paths.output_root()`` (the one this run wrote, or the registered one), the
    input of the derived ``floor`` layer."""
    bases: dict[str, Path] = {path.stem: path for path in paths.layer_files(paths.output_root() / paths.BASE_LAYER, DATASET)}
    if identity.recording_id not in bases:
        raise FileNotFoundError(f"no base layer of {identity.recording_id} under {paths.output_root()}: the floor derives from it")
    return bases[identity.recording_id]


def require_frames(written: int, expected: int, kind: str) -> None:
    """Refuse a layer that wrote another number of frames than the episode has (every view, every frame).

    Raises:
        ValueError: ``written`` is not ``expected``.
    """
    if written != expected:
        raise ValueError(f"wrote {written} {kind} frames, expected {expected}")


NO_GRID: rrb.archetypes.LineGrid3D = rrb.archetypes.LineGrid3D(visible=False)
"""The 3D views draw the ``floor`` layer's solid quad, so neither the viewer's own grid nor the base layer's is shown."""


def segment_layout(models: tuple[BodyModel, ...], *, cloud_rigs: tuple[int, ...] = (), eye: rrb.EyeControls3D = SCENE_EYE) -> rrb.Blueprint:
    """The world (frusta, floor, object, ``models`` and the depth clouds of ``cloud_rigs``, seen from ``eye``) above a tab row: the colour
    views with each model, with all of ``models``, with the masks (no bodies), and the depth views. The row gets half the
    height: four 4:3 views side by side need it."""
    world: rrb.Spatial3DView = rrb.Spatial3DView(
        name="World (front camera frame)",
        origin="/world",
        contents=world_contents(models, cloud_rigs=cloud_rigs),
        eye_controls=eye,
        line_grid=NO_GRID,
    )

    def colour(shown: tuple[BodyModel, ...], *, masks: bool = False) -> list[rrb.Spatial2DView]:
        return [
            blueprints.camera_view(
                view,
                rig,
                0,
                contents=[*pane_contents(rig, shown), *([] if masks else [f"- {schema.segmentation_path(rig, 0)}/**"])],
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
    tabs: list[rrb.Horizontal] = [rrb.Horizontal(*colour((model,)), name=f"Colour + {MODEL_NAMES[model]}") for model in models]
    if len(models) > 1:
        tabs.append(rrb.Horizontal(*colour(models), name="Colour + both"))
    tabs += [rrb.Horizontal(*colour((), masks=True), name="Colour + masks"), rrb.Horizontal(*depth, name="Depth")]
    strip: rrb.Tabs = rrb.Tabs(*tabs, active_tab=0)
    return rrb.Blueprint(rrb.Vertical(world, strip, row_shares=[1.0, 1.0]), blueprints.time_panel(), collapse_panels=True)


def body_exclusions(models: tuple[BodyModel, ...]) -> list[str]:
    """Rules that drop the body models not in ``models``."""
    return [f"- {schema.body_path(model)}/**" for model in BODY_MODELS if model not in models]


def world_contents(models: tuple[BodyModel, ...], *, cloud_rigs: tuple[int, ...] = ()) -> list[str]:
    """Everything under the world except the masks, the body models not in ``models``, the old base layer's floor grid (the
    ``floor`` layer's solid quad is the one floor) and the depth images of the rigs not in ``cloud_rigs`` (a 3D view draws a depth
    image as a cloud)."""
    return [
        "+ /world/**",
        f"- {GROUND_PATH}",  # base files written before the one-floor change still hold a LineStrips3D grid there
        *(f"- {schema.depth_path(rig, DEPTH_CAM)}" for rig in range(len(VIEWS)) if rig not in cloud_rigs),
        *(f"- {schema.segmentation_path(rig, 0)}/**" for rig in range(len(VIEWS))),
        *body_exclusions(models),
    ]


def pane_contents(rig: int, models: tuple[BodyModel, ...]) -> list[str]:
    """One camera's pane: its video, masks and the world's geometry projected into it, without the other cameras, the
    floor (grid and quad) or the body models not in ``models``."""
    return [
        "+ /world/**",
        *(f"- {schema.cam_path(other, cam)}/**" for other in range(len(VIEWS)) for cam in (0, DEPTH_CAM) if (other, cam) != (rig, 0)),
        f"- {GROUND_PATH}",
        f"- {FLOOR_PATH}",
        *body_exclusions(models),
    ]


def image_bounds(scale: int) -> rrb.VisualBounds2D:
    """The image rectangle of a view at 1/``scale`` of the colour grid, so a pane shows the frame and not what projects off it."""
    width, height = COLOUR_WH
    return rrb.VisualBounds2D(x_range=[0.0, width / scale], y_range=[0.0, height / scale])
