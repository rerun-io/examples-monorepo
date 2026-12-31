"""AssemblyHands-X (ut-vision/AssemblyHands-X): SMPL-X body and hand labels for 20 Assembly101 sequences, a sub-dataset of
``assembly101``.

The videos, the shipped hands and the actions are Assembly101's own files (``SubDatasetConfig``), and the segments keep its
recording ids; only the label layers are written here.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import rerun as rr
import rerun.blueprint as rrb

from dataforge import blueprints, paths, schema, transports, writing
from dataforge.datasets import assemblyhands_x_layers as ahx
from dataforge.datasets.assemblyhands_x_body import PosedBody, pose_body
from dataforge.datasets.assemblyhands_x_source import FRAME_RATE, LABEL_DIR, LABEL_REPO, LABEL_REVISION, SmplxLabels, read_labels
from dataforge.datasets.base import DataforgeDataset, RemoteSequence, SubDatasetConfig, select_sequences
from dataforge.identity import SequenceIdentity
from dataforge.layer_validation import LayerSpec
from dataforge.smplx_body import V1_1_NEUTRAL, fetch_model_files
from dataforge.transports import FetchReport, HfFileInfo

PARENT_LAYERS: tuple[str, ...] = (paths.BASE_LAYER, paths.HAND_POSE_LAYER, paths.ACTIONS_LAYER)
EGO_RIG: int = 8
"""The parent's headset rig, 4 cameras."""
SCENE_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((1.17, 1.57, -0.62), (0.29, 0.6, 0.13), (0.0, 1.0, 0.0))
"""The parent's oblique eye: the exo cameras and the table (+Y up)."""
CARD_RIG: int = 2
"""The card's exo camera, C10118: it faces the person."""
PARENT_HANDS: rr.Points3D = rr.Points3D.from_fields(colors=(255, 140, 0), class_ids=1)
"""The parent's own 3D hand keypoints: orange dots without the skeleton lines of the label's (the root AnnotationContext has
no class 1, so nothing connects them)."""
SMPLX_MESH: str = schema.person_body_path(ahx.PERSON, "mesh")
SOMA_PATH: str = schema.person_body_path(ahx.PERSON, ahx.SOMA_LAYER, pred=ahx.SOMA_PRED)


@dataclass
class AssemblyhandsXConfig(SubDatasetConfig):
    """Labels under ``root``; ``parent_root`` overrides where Assembly101's converted layers are read."""

    command: ClassVar[str] = "assemblyhands-x"
    parent: ClassVar[str] = "assembly101"
    _target: type = field(default_factory=lambda: AssemblyhandsXDataset)
    root: Path = field(default_factory=lambda: paths.raw_root() / "assemblyhands-x")
    """The label repo's layout: ``annotations/smplx/<sequence>.npz``."""
    model_root: Path = field(default_factory=lambda: paths.raw_root() / "mamma-body-models")
    """Holds ``smplx_v1_1/SMPLX_NEUTRAL.npz``; the folder MAMMA keeps the same file in."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """The two labelled sequences the parent's smoke tree has; the second starts on an odd frame id."""
        return ("nusar-2021_action_both_9021-c10a_9021_user_id_2021-02-23_100458", "nusar-2021_action_both_9062-a21_9062_user_id_2021-02-09_151231")

    def with_sequences(self, sequences: tuple[str, ...]) -> "AssemblyhandsXConfig":
        """A tier takes the listed sequences its Assembly101 has: the others are named in one line and left out.

        Raises:
            FileNotFoundError: The parent has none of them.
        """
        present: tuple[str, ...] = tuple(sequence for sequence in sequences if has_base(self, sequence.removeprefix(f"{self.parent}__")))
        if not present:
            raise FileNotFoundError(f"none of {len(sequences)} labelled sequences has an assembly101 base in {self.parent_tree}")
        report_without_base(len(sequences) - len(present), self.parent_tree)
        return super().with_sequences(present)


def has_base(config: AssemblyhandsXConfig, sequence: str) -> bool:
    """Whether the parent's tree holds the sequence's base layer."""
    base: Path = paths.current_version(paths.rrd_path(config.parent_tree, layer=paths.BASE_LAYER, identity=SequenceIdentity(config.parent, (sequence,))))
    return base.suffix == ".rrd" and base.is_file()


def report_without_base(count: int, parent_tree: Path) -> None:
    if count:
        print(f"{count} labelled sequence{'s have' if count > 1 else ' has'} no assembly101 base in {parent_tree}")


@dataclass(frozen=True, slots=True)
class AssemblyhandsXSource:
    """What discovery found for one labelled sequence."""

    sequence: str
    """Assembly101 sequence name."""
    labels: Path
    """Its label file."""


class AssemblyhandsXDataset(DataforgeDataset[AssemblyhandsXConfig, AssemblyhandsXSource]):
    """The label layers beside the parent's own; ``soma`` comes from a GPU step that reads the labels."""

    layers: tuple[str, ...] = (*PARENT_LAYERS, paths.BODY_POSE_LAYER, paths.BODY_MESH_LAYER, paths.PROJECTIONS_LAYER, ahx.SOMA_LAYER)
    parent_layers: ClassVar[tuple[str, ...]] = PARENT_LAYERS

    selects_in_discover = True
    """``discover()`` tells a sequence without labels from one the parent lacks."""
    download_selects = True

    final_per_raw = 105.0
    """9012-c07c (2026-12-31): 439 MB of label layers from its 4.9 MB file, 90 of these, plus an estimated 15 for the SOMA-X
    mesh at 30 Hz (9.3 KB a row, not measured yet)."""

    gpu_reads_raw: ClassVar[bool] = True
    gpu_step: ClassVar[str] = "dataforge-assemblyhands-x-soma"
    gpu_layers: ClassVar[tuple[str, ...]] = (ahx.SOMA_LAYER,)
    gpu_layer_specs: ClassVar[dict[str, LayerSpec]] = {
        ahx.SOMA_LAYER: LayerSpec(
            properties={"soma:lod": ahx.SOMA_LOD},
            temporal_components={
                f"{SOMA_PATH}/mesh": ("Mesh3D:vertex_positions",),
                f"{SOMA_PATH}/joints": ("Points3D:positions",),
                f"{SOMA_PATH}/params": ("rotations", "root_translation", "fit_error_mm"),
            },
            static_components={f"{SOMA_PATH}/mesh": ("Mesh3D:triangle_indices",)},
            label_fps=FRAME_RATE,
        )
    }

    def gpu_command(self, sequences: tuple[str, ...] | None) -> list[str]:
        parent: tuple[str, ...] = () if self.config.parent_root is None else ("--parent-root", str(self.config.parent_root.absolute()))
        roots: tuple[str, ...] = ("--root", str(self.config.root.absolute()), "--model-root", str(self.config.model_root.absolute()), *parent)
        return ["pixi", "run", "--frozen", "-e", "dataforge-soma-x", self.gpu_step, *roots, *(("--sequences", *sequences) if sequences else ())]

    def remote_sequences(self) -> list[RemoteSequence]:
        """The 20 label files, grouped by toy like the parent."""
        return [
            RemoteSequence(key, file.size_bytes, (file.path,), group=toy[1] if (toy := re.search(r"\d-([a-z0-9]+)_", key)) else "")
            for key, file in label_files().items()
        ]

    def download(self) -> None:
        """Fetch the selected label files and SMPL-X v1.1 neutral at their pinned revisions."""
        listed: dict[str, HfFileInfo] = label_files()
        keys: tuple[str, ...] = tuple(listed) if self.config.sequences is None else self.config.sequences
        unknown: list[str] = [key for key in keys if key not in listed]
        if unknown:
            raise ValueError(f"{self.config.command}: unknown sequence(s) {unknown}; see `dataforge-download {self.config.command} --list-remote`")
        report: FetchReport = FetchReport()
        self.config.root.mkdir(parents=True, exist_ok=True)
        transports.hf_fetch_verified_many(LABEL_REPO, [listed[key] for key in keys], local_dir=self.config.root, revision=LABEL_REVISION, report=report)
        models: int = fetch_model_files(self.config.model_root, [V1_1_NEUTRAL])
        print(f"{self.config.command}: {len(keys)} sequence(s); {report.summary()}; {models} SMPL-X file(s) fetched")

    def discover(self) -> list[tuple[SequenceIdentity, AssemblyhandsXSource]]:
        """The labelled sequences whose Assembly101 base is in the parent's tree; the others are named in one line.

        Raises:
            FileNotFoundError: ``--sequences`` names one the parent has no base for.
            ValueError: ``--sequences`` names one without a label file.
        """
        labelled: list[tuple[SequenceIdentity, AssemblyhandsXSource]] = [
            (SequenceIdentity(self.config.parent, (path.stem,)), AssemblyhandsXSource(path.stem, path)) for path in sorted((self.config.root / LABEL_DIR).glob("*.npz"))
        ]
        chosen: list[tuple[SequenceIdentity, AssemblyhandsXSource]] = select_sequences(labelled, self.config.sequences)
        found: list[tuple[SequenceIdentity, AssemblyhandsXSource]] = [pair for pair in chosen if has_base(self.config, pair[1].sequence)]
        if self.config.sequences is None:
            report_without_base(len(chosen) - len(found), self.config.parent_tree)
        elif missing := sorted({source.sequence for _, source in chosen} - {source.sequence for _, source in found}):
            raise FileNotFoundError(f"no assembly101 base in {self.config.parent_tree} for {missing}: convert them with dataforge-convert assembly101 first")
        return found

    # raw_files stays empty: the labels are 0.14 GB, the GPU step reads them, and every tier shares them.

    def convert(self, identity: SequenceIdentity, source: AssemblyhandsXSource, *, force: bool) -> Path:
        """Write the pending label layers; returns the parent's base."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root, *paths.NAS_RAW_ROOTS])
        base: Path = targets[paths.BASE_LAYER]
        pending = [layer for layer in pending if layer not in self.gpu_layers]
        if not pending:
            return base
        with self.timer.stage("fetch"):
            labels: SmplxLabels = read_labels(source.labels)
        self.timer.capture_s = float(labels.frames[-1] - labels.frames[0]) / FRAME_RATE
        with self.timer.stage("pose"):
            posed: PosedBody = pose_body(labels, self.config.model_root)
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BODY_POSE_LAYER: lambda recording: ahx.write_body_pose(recording, labels, posed),
            paths.BODY_MESH_LAYER: lambda recording: ahx.write_body_mesh(recording, labels, posed),
            paths.PROJECTIONS_LAYER: lambda recording: ahx.write_projections(recording, labels, posed, base),
        }
        self.write_layers(identity, targets, pending, writers)
        return base

    def default_blueprint(self) -> rrb.Blueprint:
        """The SMPL-X mesh and skeleton in the scene, the projected skeleton in the exo panes, the current fine action."""
        return segment_layout(scene_view("AssemblyHands-X", without=(SOMA_PATH,)))

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        """``SOMA-X``: the default layout with our conversion's body in place of the SMPL-X mesh."""
        return [("SOMA-X", segment_layout(scene_view("SOMA-X", without=(SMPLX_MESH,))))]

    def table_blueprint(self) -> rrb.Blueprint:
        """The skeleton (no mesh: a card draws every visible row) beside the camera that faces the person."""
        return blueprints.exoego_table_blueprint(scene_view("Scene", without=(SOMA_PATH, SMPLX_MESH), videos=False), exo_pane(CARD_RIG))

    def table_fields(self) -> writing.TableFields:
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:body_pose:num_rows", "label rows"),
            writing.TableField("property:body_pose:first_frame", "first label frame"),
            writing.TableField("property:body_pose:last_frame", "last label frame"),
        )
        return writing.TableFields(cards=fields, table=fields)


def label_files() -> dict[str, HfFileInfo]:
    """The pinned release's label file of each sequence."""
    return {Path(file.path).stem: file for file in transports.hf_list_files(LABEL_REPO, LABEL_REVISION, LABEL_DIR)}


def camera_slots() -> list[tuple[int, int]]:
    """``(rig, cam)`` of the parent's 8 exo and 4 ego cameras."""
    return [(rig, 0) for rig in range(len(ahx.EXO_SERIALS))] + [(EGO_RIG, cam) for cam in range(4)]


def scene_view(name: str, *, without: tuple[str, ...], videos: bool = True) -> rrb.Spatial3DView:
    """The scene without 2D keypoints (they belong to their panes) and without the subtrees ``without``: the SMPL-X mesh and
    the SOMA-X body would lie on each other. The parent's own hands keep their place, as ``PARENT_HANDS``."""
    flat: list[str] = [
        rule for rig, cam in camera_slots() for rule in (f"- {schema.coco133_uv_path(rig, cam)}", f"- {schema.coco133_uv_projected_path(rig, cam)}/**")
    ]
    return rrb.Spatial3DView(
        name=name,
        origin="/world",
        contents=["+ /world/**", *flat, *(f"- {path}/**" for path in without), *([] if videos else blueprints.video_exclusions(camera_slots()))],
        overrides={schema.coco133_xyz_path(): PARENT_HANDS},
        eye_controls=SCENE_EYE,
    )


def exo_pane(rig: int) -> rrb.Spatial2DView:
    """One exo camera with the label's skeleton; the parent's own 2D hands start hidden (they run on the ego clock), one click away."""
    return blueprints.camera_view(ahx.EXO_SERIALS[rig], rig, 0, overrides={schema.coco133_uv_path(rig, 0): rrb.EntityBehavior(visible=False)})


def segment_layout(scene: rrb.Spatial3DView) -> rrb.Blueprint:
    """The parent's arrangement around ``scene``; the ego panes show the parent's own hands, on their own clock."""
    return blueprints.exoego_blueprint(
        scene,
        ego_panes=[blueprints.camera_view(f"Ego {cam}", EGO_RIG, cam) for cam in range(4)],
        exo_panes=[exo_pane(rig) for rig in range(len(ahx.EXO_SERIALS))],
        instruction=rrb.TextDocumentView(name="Fine actions", origin=schema.actions_path("fine")),
    )
