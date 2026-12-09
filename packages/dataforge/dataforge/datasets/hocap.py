"""HO-Cap original archive discovery and layered conversion."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar
from zipfile import ZipFile

import rerun as rr
import rerun.blueprint as rrb
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

from dataforge import blueprints, paths, schema, writing
from dataforge.archives import ParallelZipReader
from dataforge.datasets.base import DataforgeDataset, FrameLimitedConfig, RemoteSequence
from dataforge.datasets.hocap_layers import (
    write_base,
    write_depth,
    write_hand_meshes,
    write_hands,
    write_masks,
    write_object_meshes,
    write_object_poses,
)
from dataforge.datasets.hocap_source import (
    EGO_RIG,
    EXO_RIGS,
    FRAME_RATE,
    SOURCE_REPO,
    SOURCE_REVISION,
    SequenceData,
    object_names,
    read_sequence,
    segmentation_classes,
)
from dataforge.identity import SequenceIdentity
from dataforge.transports import FetchReport, HfFileInfo, RemoteFiles, hf_fetch_verified, hf_fetch_verified_many, hf_jobs, hf_lfs_files

SHARED_ARCHIVES: tuple[str, ...] = ("calibration.zip", "models.zip", "poses.zip", "labels.zip")
"""Archives every sequence reads (1.65 GB); each ``subject_<n>.zip`` holds only that subject's images."""
LAYER_ARCHIVES: dict[str, tuple[str, ...]] = {
    paths.HAND_POSE_LAYER: ("labels",),
    paths.OBJECT_MESH_LAYER: ("models",),
    paths.MASKS_LAYER: ("labels", "models"),
}
"""The shared archives a layer reads beyond the subject, calibration and poses archives every layer needs."""
REALSENSE_WH: tuple[int, int] = (640, 480)
"""Image size of every RealSense stream (colour, depth, masks): the 2D bounds of the segmentation panes."""
SCENE_EYE: rrb.EyeControls3D = blueprints.eye_controls_from_pose((-0.03, -0.91, 1.07), (-0.03, 0.04, 0.52), (0.0, 0.0, 1.0))
"""Tightest oblique eye with all eight cameras and the table in a 2:1 card; default and table layouts.

Solved from the shipped calibration, which puts the cameras at the same tag-1 positions in every session."""


@dataclass
class HocapConfig(FrameLimitedConfig):
    """Read the original release directly from its zip archives."""

    command: ClassVar[str] = "hocap"
    """CLI name."""
    _target: type = field(default_factory=lambda: HocapDataset)
    """Dataset constructor."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "hocap")
    """Read-only directory of original zip archives."""
    sequences: tuple[str, ...] | None = None
    """``subject_<n>/<sequence>`` keys or whole ``subject_<n>`` archives to download and convert; None = every sequence."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Two sequences from two different subject archives (``subject_5`` and ``subject_1``)."""
        return (
            "subject_5/20231027_112303",  # the smallest subject archive (3.43 GB), converted by the 2026-12-01 smoke run
            "subject_1/20231025_170650",  # a second subject archive, verified in docs/hocap.md
        )


@dataclass(frozen=True, slots=True)
class Archive:
    """Read-only handle and member index, held for the dataset run."""

    handle: ZipFile
    """Open archive."""
    members: frozenset[str]
    """Cached central-directory names."""
    reader: ParallelZipReader
    """Member reads from many threads at once (``handle.read`` lets one thread read at a time)."""


class HocapDataset(DataforgeDataset[HocapConfig, str]):
    """Seven layers sharing one source frame clock and recording identity."""

    final_per_raw = 0.10
    """The full local run of December 2026 (all 9 subject archives, 64 sequences, 107.6 GB of zips -> 11.1 GB over the seven
    layers, ``/home/pablo/data/hocap/rrd/timing/convert.jsonl``; 0.099-0.110 per subject)."""
    segments_per_row = 64 / 9
    """64 sequences across 9 subject zips."""

    trail_rigs: ClassVar[tuple[int, ...]] = (EGO_RIG,)
    """The HoloLens: the moving rig(s) whose head trail ``dataforge-trail`` derives."""

    selects_in_discover = True
    """``discover()`` takes ``subject_<n>/<sequence>`` keys or whole ``subject_<n>`` archives (``sequence_keys``)."""
    download_selects = True
    """``download()`` fetches only the subject archives the selection needs."""

    layers: tuple[str, ...] = (
        paths.BASE_LAYER,
        paths.HAND_POSE_LAYER,
        paths.HAND_MESH_LAYER,
        paths.OBJECT_POSE_LAYER,
        paths.OBJECT_MESH_LAYER,
        paths.DEPTH_LAYER,
        paths.MASKS_LAYER,
    )

    def __init__(self, config: HocapConfig) -> None:
        super().__init__(config)
        self.archives: dict[str, Archive] = {}

    def archive(self, name: str) -> Archive:
        """Open each read-only archive and member set once; handles live for the run."""
        if name not in self.archives:
            handle: ZipFile = ZipFile(self.config.root / f"{name}.zip")
            self.archives[name] = Archive(handle, frozenset(handle.namelist()), ParallelZipReader(handle))
        return self.archives[name]

    def download(self) -> None:
        """Fetch the shared archives, then only the subject archives the selected sequences need.

        poses.zip comes first so an unknown selection fails before anything big is fetched. A file whose
        size and sha256 already match is skipped; see ``hf_fetch_verified``. Nothing is extracted or deleted.
        """
        report: FetchReport = FetchReport()
        root: Path = self.config.root
        poses: HfFileInfo = hf_lfs_files(SOURCE_REPO, ["poses.zip"], revision=SOURCE_REVISION)[0]
        report.count(hf_fetch_verified(SOURCE_REPO, poses, local_dir=root, revision=SOURCE_REVISION), poses.size_bytes)
        keys: list[str] = self.sequence_keys()
        subjects: list[str] = sorted({f"{key.split('/')[0]}.zip" for key in keys})
        rest: list[str] = [name for name in SHARED_ARCHIVES if name != "poses.zip"] + subjects
        for remote in hf_lfs_files(SOURCE_REPO, rest, revision=SOURCE_REVISION):
            fetched: bool = hf_fetch_verified(SOURCE_REPO, remote, local_dir=root, revision=SOURCE_REVISION)
            if fetched:
                print(f"hocap: fetched {remote.path} ({remote.size_bytes / 1e9:.2f} GB)")
            report.count(fetched, remote.size_bytes)
        print(f"hocap: {len(keys)} sequence(s); {report.summary()} under {root}")

    def remote_files(self) -> RemoteFiles:
        """One row per subject archive; the shared archives (poses, calibration, models, labels: 1.65 GB) come first."""
        report: FetchReport = FetchReport()
        hf_fetch_verified_many(SOURCE_REPO, hf_lfs_files(SOURCE_REPO, list(SHARED_ARCHIVES), revision=SOURCE_REVISION), local_dir=self.config.root, revision=SOURCE_REVISION, report=report)
        subjects: list[str] = sorted({f"{key.split('/')[0]}.zip" for key in self.sequence_keys()})
        files: list[HfFileInfo] = hf_lfs_files(SOURCE_REPO, subjects, revision=SOURCE_REVISION)
        return RemoteFiles({file.path.removesuffix(".zip"): hf_jobs(SOURCE_REPO, [file], local_dir=self.config.root, revision=SOURCE_REVISION) for file in files})

    def remote_sequences(self) -> list[RemoteSequence]:
        """One entry per ``subject_<n>.zip`` in the pinned tree; nothing is fetched.

        Each subject archive (3.4-22 GB) holds all of that subject's sequences, so the key is the whole subject:
        ``--sequences subject_<n>`` downloads and converts it, and deleting ``files`` frees its archive.
        """
        tree = HfApi().list_repo_tree(SOURCE_REPO, repo_type="dataset", revision=SOURCE_REVISION)
        subjects: list[RepoFile] = [info for info in tree if isinstance(info, RepoFile) and info.path.startswith("subject_") and info.path.endswith(".zip")]
        # One group: every row is already a whole subject (the natural stratum), so smoke takes the three smallest subjects.
        return [RemoteSequence(info.path.removesuffix(".zip"), info.size, (info.path,)) for info in sorted(subjects, key=lambda info: int(info.path[8:-4]))]

    def sequence_keys(self) -> list[str]:
        """Sorted ``subject/sequence`` keys of poses.zip, narrowed to ``config.sequences`` (keys or subjects) when set."""
        keys: list[str] = sorted({name.rsplit("/", 1)[0] for name in self.archive("poses").members if name.endswith("/poses_m.npy")})
        selected: tuple[str, ...] | None = self.config.sequences
        if selected is None:
            return keys
        missing: list[str] = [sel for sel in selected if not any(key == sel or key.startswith(f"{sel}/") for key in keys)]
        if missing:
            raise ValueError(f"{self.config.command}: unknown sequence(s) {sorted(missing)}; see `dataforge-download {self.config.command} --list-remote`")
        return [key for key in keys if key in selected or key.split("/")[0] in selected]

    def discover(self) -> list[tuple[SequenceIdentity, str]]:
        pairs: list[tuple[SequenceIdentity, str]] = []
        for key in self.sequence_keys():
            subject: str = key.split("/")[0]
            path: Path = self.config.root / f"{subject}.zip"
            if not path.is_file():
                if self.config.sequences is not None:
                    raise FileNotFoundError(f"{key}: missing image archive {path}")
                print(f"skip {key}: missing image archive {path}")
                continue
            pairs.append((SequenceIdentity("hocap", tuple(key.split("/"))), key))
        return pairs

    def raw_files(self, identity: SequenceIdentity, source: str) -> tuple[Path, ...]:
        """The subject's archive, shared by its sequences, and the four shared archives."""
        return tuple(self.config.root / name for name in (f"{source.split('/')[0]}.zip", *SHARED_ARCHIVES))

    def convert(self, identity: SequenceIdentity, source: str, *, force: bool) -> Path:
        """Open each archive at most once and publish each requested layer atomically."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        if not pending:
            return targets[paths.BASE_LAYER]
        subject: str = source.split("/")[0]
        with self.timer.stage("fetch"):
            images: Archive = self.archive(subject)
            scene: SequenceData = read_sequence(
                images.handle,
                self.archive("calibration").handle,
                self.archive("poses").handle,
                source,
                self.config.frame_limit,
                members=images.members,
            )
            # The archives the pending layers read open here, so the fetch stage counts them; models.zip also names the
            # dataset's objects, whose sorted order gives the masks' class ids.
            for name in sorted({name for layer in pending for name in LAYER_ARCHIVES.get(layer, ())}):
                self.archive(name)
        self.timer.capture_s = scene.count / FRAME_RATE
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda recording: write_base(recording, scene, images.reader, source, identity, self.timer),
            paths.HAND_POSE_LAYER: lambda recording: write_hands(
                recording, scene, self.archive("labels").handle, source, members=self.archive("labels").members
            ),
            paths.HAND_MESH_LAYER: lambda recording: write_hand_meshes(recording, scene),
            paths.OBJECT_POSE_LAYER: lambda recording: write_object_poses(recording, scene),
            paths.OBJECT_MESH_LAYER: lambda recording: write_object_meshes(recording, scene, self.archive("models").handle),
            paths.DEPTH_LAYER: lambda recording: write_depth(recording, scene, images.reader, source),
            paths.MASKS_LAYER: lambda recording: write_masks(
                recording,
                scene,
                self.archive("labels").reader,
                source,
                members=self.archive("labels").members,
                classes=segmentation_classes(object_names(self.archive("models").members)),
            ),
        }
        self.write_layers(identity, targets, pending, writers)
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        """``exoego_blueprint`` with two world tabs (the labelled scene; the depth clouds without the videos) and the
        RealSense row in three tabs: colour, depth and segmentation, one row of the eight cameras each."""
        bounds: rrb.VisualBounds2D = rrb.VisualBounds2D(x_range=[0.0, float(REALSENSE_WH[0])], y_range=[0.0, float(REALSENSE_WH[1])])
        world: rrb.Tabs = rrb.Tabs(
            rrb.Spatial3DView(name="Tag 1 world", origin="/world", contents=[*world_contents(), *image_layer_exclusions()], eye_controls=SCENE_EYE),
            rrb.Spatial3DView(
                name="World + depth clouds",
                origin="/world",
                contents=[
                    *world_contents(),
                    *image_layer_exclusions(depth=False),
                    *blueprints.video_exclusions((rig, 0) for rig in (*EXO_RIGS, EGO_RIG)),
                ],
                eye_controls=SCENE_EYE,
            ),
            active_tab=0,
        )
        return blueprints.exoego_blueprint(
            world,
            ego_panes=[blueprints.camera_view("HoloLens", EGO_RIG, 0, contents=pane_contents(EGO_RIG))],
            exo_panes=[
                blueprints.camera_view(f"RealSense {rig:02}", rig, 0, contents=[*pane_contents(rig), *image_layer_exclusions()]) for rig in EXO_RIGS
            ],
            exo_name="Colour + 2D labels",
            more_strips=[
                (
                    "Depth",
                    [
                        blueprints.camera_view(f"Depth {rig:02}", rig, 0, contents=[f"+ {schema.depth_path(rig, 0)}"])
                        for rig in EXO_RIGS
                    ],
                ),
                (
                    "Segmentation",
                    [
                        blueprints.camera_view(
                            f"Segmentation {rig:02}",
                            rig,
                            0,
                            contents=[f"+ {schema.video_path(rig, 0)}", f"+ {schema.segmentation_path(rig, 0)}"],
                            visual_bounds=bounds,
                        )
                        for rig in EXO_RIGS
                    ],
                ),
            ],
        )

    def table_blueprint(self) -> rrb.Blueprint:
        """The scene and the HoloLens pane with hand skeletons only: per-frame hand meshes and textured object models are
        most of what a card would load, so they stay in the full view."""
        no_meshes: list[str] = [*(f"- {schema.hand_mesh_path(side)}" for side in ("left", "right")), "- /world/gt/objects/**"]
        return blueprints.exoego_table_blueprint(
            rrb.Spatial3DView(
                name="Scene",
                origin="/world",
                contents=[
                    *world_contents(),
                    *no_meshes,
                    *blueprints.video_exclusions((rig, 0) for rig in (*EXO_RIGS, EGO_RIG)),
                    *image_layer_exclusions(),
                ],
                eye_controls=SCENE_EYE,
            ),
            blueprints.camera_view("HoloLens", EGO_RIG, 0, contents=[*pane_contents(EGO_RIG), *no_meshes]),
        )

    def table_fields(self) -> writing.TableFields:
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:episode:subject_id", "subject"),
            writing.TableField("property:episode:object_ids", "objects"),
            writing.TableField("property:capture:num_frames", "frames"),
        )
        return writing.TableFields(cards=fields, table=fields)


def world_contents() -> list[str]:
    """Pixel measurements only belong in their source camera panes."""
    return ["+ /world/**", *(f"- {schema.coco133_uv_path(rig, 0)}" for rig in EXO_RIGS)]


def image_layer_exclusions(*, depth: bool = True) -> list[str]:
    """Rules that drop the RealSense masks and, unless ``depth`` is False, the depth (a view that is not their own pane)."""
    return [
        *(f"- {schema.depth_path(rig, 0)}" for rig in EXO_RIGS if depth),
        *(f"- {schema.segmentation_path(rig, 0)}" for rig in EXO_RIGS),
    ]


def pane_contents(rig: int) -> list[str]:
    """Show shipped pixels on exo cameras; HoloLens uses world geometry only."""
    return [
        "+ /world/**",
        *(f"- {schema.pinhole_path(other, 0)}/**" for other in (*EXO_RIGS, EGO_RIG) if other != rig),
        *([f"- {schema.coco133_xyz_path()}"] if rig in EXO_RIGS else []),
    ]
