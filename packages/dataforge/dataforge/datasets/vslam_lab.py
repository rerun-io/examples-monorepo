"""VSLAM-LAB benchmarks (TUM RGB-D, EuRoC MAV, ...): one converter over VSLAM-LAB's common layout.

VSLAM-LAB fetches each benchmark and rewrites it into one per-sequence layout (``vslam_lab_source``), so this
module reads that layout and nothing benchmark-specific: ``--benchmark`` picks the VSLAM-LAB directory and the
catalog dataset (``dataforge-vslam-lab-<benchmark>``), and ``BENCHMARKS`` declares each one's sensor layout (every
calibration.yaml is checked against it), its ground truth, and the two claims the files do not make, the world's up
axis and where the rig looks. VSLAM-LAB's own ``download-sequence`` task fetches the tree (``set-benchmark-path
<dir>`` puts it at ``<dir>/VSLAM-LAB-Benchmark``, this config's default ``--root`` under ``DATAFORGE_RAW_ROOT=<dir>``);
``download`` verifies it and extracts EuRoC's own ground truth from the kept sequence zip.

Each sequence becomes, under one recording id (README#the-layer-rule):

* **base**: one AV1 video per ``rgb_<i>`` at its pinhole (rig_T_cam = calibration.yaml's ``T_BS``), the
  registered depth stream as a 10-bit AV1 ``DepthVideoStream`` on the same pinhole, the IMU, the capture properties.
* **gt**: the benchmark's ground truth as world_T_body on the rig node, its path and trail, the root ``ViewCoordinates``.
* **sensor_metadata**: the IMU noise model as simplecv's ``ImuCalibration``, where calibration.yaml has one.

The derived layers read the sequence's own ground-truth csv and calibration.yaml in place, so they rebuild without
the frames; no sidecar copy is kept. Every stream keeps the benchmark's own nanosecond stamps, unshifted, on
``video_time``: a gt row lands on the frame it was measured at, and a trajectory read back from the catalog
compares 1:1 with the upstream file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal, TypeAlias

import depth_png
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float64, Int64, UInt16
from numpy import ndarray
from rerun.catalog import DatasetEntry
from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Intrinsics, PinholeParameters
from simplecv.depth_video import DEPTH_CHUNK_FRAMES, DEPTH_ENCODE_FRAMES, DEPTH_GOP, DEPTH_QP, codes_from_units, encode_depth_av1, log_depth_video
from simplecv.imu_calibration import ImuCalibration, ImuTimeShift

from dataforge import blueprints, paths, schema, transports, writing
from dataforge.archives import ZipMemberReader
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.vslam_lab_source import (
    EUROC_GT_FILE,
    EUROC_GT_MEMBER,
    Calibration,
    CameraEntry,
    FrameIndex,
    ImuStream,
    StreamName,
    read_calibration,
    read_euroc_gt,
    read_frame_index,
    read_imu,
    read_poses,
)
from dataforge.euroc import nominal_fps
from dataforge.euroc_archives import EUROC_FINAL_PER_RAW, EUROC_SEQUENCES, EUROC_SMOKE_SEGMENTS, ROOMS, room_url
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    GtTrajectory,
    fastest_frame_times,
    log_camera_node,
    log_gt_path,
    log_imu,
    log_rig_node,
    log_video_stream,
)
from dataforge.video_encoding import FrameSource, encode_frames_to_mp4, require_av1_nvenc, resolve_ffmpeg, work_dir
from dataforge.world_up import WORLD_UP_VIEW_COORDINATES, WorldUpAxis

BenchmarkChoice: TypeAlias = Literal["rgbdtum", "euroc", "7scenes", "kitti"]
"""``--benchmark``: which VSLAM-LAB dataset, and which catalog dataset."""
RIG: int = 0
"""A VSLAM-LAB sequence is one rig."""
REQUIRED_FILES: tuple[str, ...] = ("calibration.yaml", "rgb.csv")
"""What makes a sequence directory discoverable; the ground truth is checked by ``convert``, the frames read only while
base is pending."""
IMAGE_PLANE_DISTANCE: float = 0.1
"""Frustum length in metres."""
DEPTH_MM_PER_CODE: float = 6.0
"""Millimetres per depth-video code: codes reach 6.138 m, ARKitScenes' step for the same room-scale range."""
DEPTH_RANGE_CODES: tuple[float, float] = (0.0, 4000.0 / DEPTH_MM_PER_CODE)
"""Colormap range in codes: 0-4 m, the indoor scale ARKitScenes uses (TUM's desk reaches p99 3.4 m); without it the view
spans all 1,023 codes (6.1 m)."""
INVALID_DEPTH: int = 65535
"""A sensor's "no depth" besides 0: 7-Scenes ships its Kinect holes as 65535 and VSLAM-LAB copies the PNGs unchanged."""
DEPTH_DECODE_THREADS: int = 8
"""Depth-PNG decoding threads."""
GT_PATH_COLOR: tuple[int, int, int] = (61, 220, 151)
"""Ground truth's trajectory and trail colour in both layouts: green, the reference every prediction reads against."""
PREDICTION_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 127, 14),
    (148, 103, 189),
    (23, 190, 207),
    (227, 119, 194),
    (31, 119, 180),
    (214, 39, 40),
    (188, 189, 34),
    (140, 86, 75),
)
"""Prediction layers' path colours, taken in sorted source order (cycling): Tableau 10 without its green, which is
ground truth's, and its grey."""
DEPTH_ARCHETYPES: frozenset[str] = frozenset({"rerun.archetypes.DepthImage", "rerun.archetypes.EncodedDepthImage"})
"""A prediction's entities that get a depth pane, and that the overview and the card exclude: a 3D view back-projects them."""
IMAGE_ARCHETYPES: frozenset[str] = frozenset({"rerun.archetypes.Image", "rerun.archetypes.EncodedImage"})
"""A prediction's other image entities (normals, say), each shown in a pane of its own."""


@dataclass(frozen=True, slots=True)
class Prediction:
    """One prediction layer on the segments: a run source under ``/world/runs`` other than ground truth."""

    source: str
    """The run source, ``/world/runs/<source>``."""
    depth: tuple[str, ...] = ()
    """Its depth image entities."""
    images: tuple[str, ...] = ()
    """Its other image entities."""


def find_predictions(columns: Iterable[tuple[str, str | None]]) -> tuple[Prediction, ...]:
    """Every prediction layer a dataset schema holds, sorted by source, from its (entity path, archetype) columns.

    Found by entity alone: a run source is a prediction whatever pipeline wrote it, and its panes come from the image
    archetypes it logs, so a new pipeline's layer shows up in the default layout with no change here.
    """
    prefix: str = schema.run_path("")
    depth: dict[str, set[str]] = {}
    images: dict[str, set[str]] = {}
    for entity, archetype in columns:
        if not entity.startswith(prefix):
            continue
        source: str = entity.removeprefix(prefix).split("/", 1)[0]
        if source == schema.GT_RUN_SOURCE:
            continue
        depth.setdefault(source, set())
        images.setdefault(source, set())
        if archetype in DEPTH_ARCHETYPES:
            depth[source].add(entity)
        elif archetype in IMAGE_ARCHETYPES:
            images[source].add(entity)
    return tuple(Prediction(source, tuple(sorted(depth[source])), tuple(sorted(images[source]))) for source in sorted(depth))


def prediction_colors(predictions: Sequence[Prediction]) -> dict[str, tuple[int, int, int]]:
    """Ground truth green, then ``PREDICTION_PALETTE`` in the predictions' order."""
    palette: int = len(PREDICTION_PALETTE)
    return {schema.GT_RUN_SOURCE: GT_PATH_COLOR} | {prediction.source: PREDICTION_PALETTE[index % palette] for index, prediction in enumerate(predictions)}


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """Where a benchmark's world_T_body comes from: one named file and the adapter for its format."""

    file: str
    """The csv in the sequence directory the gt layer reads."""
    read: Callable[[Path], GtTrajectory]
    """Its reader, which returns world_T_body with the quaternion scalar last."""
    source: str
    """What produced it; the gt layer's ``source`` property."""
    zip_member: str | None = None
    """Where ``download`` extracts ``file`` from, verbatim, in VSLAM-LAB's kept ``<room>/<seq>/<seq>.zip``; ``None``
    when VSLAM-LAB writes ``file`` itself."""


RGBDTUM_URL: str = "https://cvg.cit.tum.de/rgbd/dataset"
"""TUM's server: one ``<camera>/rgbd_dataset_<sequence>.tgz`` per sequence (VSLAM-LAB's ``url_download_root``)."""
RGBDTUM_SEQUENCES: tuple[str, ...] = (
    "freiburg1_xyz", "freiburg1_rpy", "freiburg2_xyz", "freiburg2_rpy",
    "freiburg1_360", "freiburg1_floor", "freiburg1_desk", "freiburg1_desk2",
    "freiburg1_room", "freiburg2_360_hemisphere", "freiburg2_360_kidnap", "freiburg2_desk",
    "freiburg2_large_no_loop", "freiburg2_large_with_loop", "freiburg3_long_office_household", "freiburg2_pioneer_360",
    "freiburg2_pioneer_slam", "freiburg2_pioneer_slam2", "freiburg2_pioneer_slam3", "freiburg3_nostructure_notexture_far",
    "freiburg3_nostructure_notexture_near_withloop", "freiburg3_nostructure_texture_far", "freiburg3_nostructure_texture_near_withloop", "freiburg3_structure_notexture_far",
    "freiburg3_structure_notexture_near", "freiburg3_structure_texture_far", "freiburg3_structure_texture_near", "freiburg2_desk_with_person",
    "freiburg3_sitting_static", "freiburg3_sitting_xyz", "freiburg3_sitting_halfsphere", "freiburg3_sitting_rpy",
    "freiburg3_walking_static", "freiburg3_walking_xyz", "freiburg3_walking_halfsphere", "freiburg3_walking_rpy",
    "freiburg1_plant", "freiburg1_teddy", "freiburg2_coke", "freiburg2_dishes",
    "freiburg2_flowerbouquet", "freiburg2_flowerbouquet_brownbackground", "freiburg2_metallic_sphere", "freiburg2_metallic_sphere2",
    "freiburg3_cabinet", "freiburg3_large_cabinet", "freiburg3_teddy",
)
"""The 47 RGB-D TUM sequences VSLAM-LAB's ``dataset_rgbdtum.yaml`` lists without ``_validation`` (those ship no ground
truth), after the ``rgbd_dataset_`` prefix."""
SEVEN_SCENES_URL: str = "https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8"
"""Microsoft's server: one ``<scene>.zip`` per scene, holding a zip per sequence (VSLAM-LAB's ``url_download_root``)."""
SEVEN_SCENES_SEQUENCES: dict[str, tuple[int, ...]] = {
    "chess": (1, 2, 3, 4, 5, 6),
    "fire": (1, 2, 3, 4),
    "heads": (1, 2),
    "office": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    "pumpkin": (1, 2, 3, 6, 7, 8),
    "redkitchen": (1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14),
    "stairs": (1, 2, 3, 4, 5, 6),
}
"""The sequences VSLAM-LAB's ``dataset_7scenes.yaml`` lists, per scene."""
KITTI_URL: str = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_gray.zip"
"""KITTI odometry's one grayscale archive, holding all 22 sequences."""
KITTI_SEQUENCES: tuple[str, ...] = tuple(f"{index:02d}" for index in range(11))
"""The sequences with published poses, 00..10; 11..21 ship none, so they make no gt layer."""


def benchmark_archives(benchmark: BenchmarkChoice) -> dict[str, list[tuple[str, str]]]:
    """Each archive URL VSLAM-LAB fetches for ``benchmark`` → the ``(sequence directory, group)`` pairs it holds.

    The group is the scene, the one thing a 3-segment sample should vary: the camera (freiburg1/2/3) on RGB-D TUM, the room on
    EuRoC, the scene on 7-Scenes; KITTI's drives are each their own.
    """
    match benchmark:
        case "rgbdtum":
            return {f"{RGBDTUM_URL}/{name.split('_')[0]}/rgbd_dataset_{name}.tgz": [(f"rgbd_dataset_{name}", name.split("_")[0])] for name in RGBDTUM_SEQUENCES}
        case "euroc":
            rooms: dict[str, list[tuple[str, str]]] = {}
            for name, room in EUROC_SEQUENCES.items():
                rooms.setdefault(room_url(room), []).append((name, room))
            return rooms
        case "7scenes":
            return {f"{SEVEN_SCENES_URL}/{scene}.zip": [(f"{scene}_seq-{index:02d}", scene) for index in indexes] for scene, indexes in SEVEN_SCENES_SEQUENCES.items()}
        case "kitti":
            return {KITTI_URL: [(name, name) for name in KITTI_SEQUENCES]}


@dataclass(frozen=True, slots=True)
class Benchmark:
    """What one VSLAM-LAB benchmark looks like, and the two claims its files do not make."""

    directory: str
    """VSLAM-LAB's directory for it under the benchmark root."""
    label: str
    """The rig node's device name."""
    num_cameras: int
    """``rgb_<i>`` streams every sequence carries."""
    depth_cameras: tuple[int, ...]
    """Cameras with a registered ``depth_<i>`` stream."""
    has_imu: bool
    """Whether sequences ship ``imu_0.csv``."""
    world_up: WorldUpAxis
    """The gt world's up axis; the root ``ViewCoordinates`` of every gt layer."""
    gt: GroundTruth
    """The ground truth the gt layer reads."""
    final_per_raw: float
    """Final layer bytes per raw archive byte, measured; ``VslamLabDataset.final_per_raw`` for this benchmark."""


BENCHMARKS: dict[BenchmarkChoice, Benchmark] = {
    "rgbdtum": Benchmark(
        directory="RGBDTUM",
        label="kinect",
        num_cameras=1,
        depth_cameras=(0,),
        has_imu=False,
        # Measured over all nine freiburg1 sequences: the camera's image-up averages +z in the mocap world
        # (0.65..0.93 of unit length) while it looks down at the desk or floor (forward z -0.26..-0.68).
        world_up="+z",
        # The body is the RGB camera itself (T_BS identity): it looks along +z, image-up is -y.
        gt=GroundTruth(file="groundtruth.csv", read=read_poses, source="motion capture (camera optical centre)"),
        # 2026-12-07: 1.07 GB of layers from the 5.06 GB of tgz of the nine freiburg1 sequences (~/exoego-data/slam-bench, 2026-10-14).
        final_per_raw=0.212,
    ),
    "euroc": Benchmark(
        directory="EUROC",
        label="vi-sensor",
        num_cameras=2,
        depth_cameras=(),
        has_imu=True,
        # Measured on MH_01_easy: gravity read through the gt rotation points +z at 0.99 of |g|.
        world_up="+z",
        # The body is imu0: cam0 looks along body +z (0.004, 0.026, 1.0) with image-up along body +x.
        # VSLAM-LAB's groundtruth.csv is cam0 positions from TUM's supp_v2 with a placeholder rotation, not world_T_body.
        gt=GroundTruth(
            file=EUROC_GT_FILE,
            read=read_euroc_gt,
            source="state_groundtruth_estimate0 (Vicon / Leica MS50, world_T_imu0)",
            zip_member=EUROC_GT_MEMBER,
        ),
        final_per_raw=EUROC_FINAL_PER_RAW,
    ),
    "7scenes": Benchmark(
        directory="7SCENES",
        label="kinect",
        num_cameras=1,
        depth_cameras=(0,),
        has_imu=False,
        # Measured over all eighteen sequences by the rgbdtum rule: the camera's image-up averages -y in the
        # KinectFusion world (0.81..0.99 along -y per sequence, mean (-0.007, -0.914, 0.042)).
        world_up="-y",
        # The body is the RGB camera itself (T_BS identity): it looks along +z, image-up is -y.
        gt=GroundTruth(file="groundtruth.csv", read=read_poses, source="KinectFusion camera poses (7-Scenes pose.txt)"),
        # 2026-12-07: 1.58 GB of layers from 8.56 GB, the 18 sequences' shares of their scene zips (~/exoego-data/slam-bench-metrictrail, 2026-11-06).
        final_per_raw=0.185,
    ),
    "kitti": Benchmark(
        directory="KITTI",
        label="stereo",
        num_cameras=2,
        depth_cameras=(),
        has_imu=False,
        # Measured over sequences 00..10: image-up of cam0 averages -y (0.996..1.0 of unit length).
        world_up="-y",
        # The body is cam0 (T_BS identity): it looks along +z, image-up is -y.
        gt=GroundTruth(file="groundtruth.csv", read=read_poses, source="KITTI odometry poses/NN.txt (cam0)"),
        # 2026-12-07: 0.63 GB of layers from the 23.2 GB zip, sequences 00..10 (~/exoego-data/slam-bench-metrictrail, 2026-11-06).
        final_per_raw=0.0272,
    ),
}
"""Every benchmark this converter knows; a new one is one entry once its world up is measured."""


@dataclass
class VslamLabConfig(DataforgeDatasetConfig):
    """VSLAM-LAB benchmark sequences: video, depth, IMU and ground truth in VSLAM-LAB's layout."""

    command: ClassVar[str] = "vslam-lab"
    """Registry key and CLI subcommand; ``--benchmark`` picks the catalog dataset."""

    _target: type = field(default_factory=lambda: VslamLabDataset)
    """Dataset class instantiated by ``setup()``."""
    benchmark: BenchmarkChoice = "rgbdtum"
    """VSLAM-LAB benchmark to convert; also the catalog dataset (``dataforge-vslam-lab-<benchmark>``)."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "VSLAM-LAB-Benchmark")
    """The VSLAM-LAB benchmark tree, ``<root>/<BENCHMARK>/<sequence>/``."""

    @property
    def name(self) -> str:
        """Identity ``dataset`` part, and the catalog dataset after the ``dataforge-`` prefix: one per benchmark."""
        return f"{self.command}-{self.benchmark}"

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Two sequences per benchmark, from two archives where the benchmark ships multiple (archive sizes, 2026-12-07)."""
        match self.benchmark:
            case "rgbdtum":
                return (
                    "rgbd_dataset_freiburg3_nostructure_notexture_far",  # the smallest (0.19 GB), freiburg3: a textureless scene
                    "rgbd_dataset_freiburg1_desk",  # freiburg1's smallest (0.34 GB): fast hand-held motion
                )
            case "euroc":
                return EUROC_SMOKE_SEGMENTS
            case "7scenes":
                return (
                    "stairs_seq-01",  # stairs: a small scene zip (1.49 GB) and repetitive texture
                    "heads_seq-01",  # heads: the smallest scene zip (0.96 GB), a second archive
                )
            case "kitti":
                return (
                    "04",  # the shortest drive; KITTI ships every sequence in one 23 GB zip, so the picks cost the same
                    "00",  # urban, with loop closures
                )


def camera_parameters(camera: CameraEntry) -> PinholeParameters:
    """One calibration.yaml camera as simplecv parameters; ``T_BS`` is the pose in the rig (body) frame."""
    body_T_cam: Float64[ndarray, "4 4"] = camera.body_T_sensor
    coefficients: tuple[float, ...] = (*camera.distortion_coefficients, 0.0) if camera.distortion_type == "radtan4" else camera.distortion_coefficients
    return PinholeParameters(
        name=camera.cam_name,
        extrinsics=Extrinsics(world_R_cam=body_T_cam[:3, :3], world_t_cam=body_T_cam[:3, 3]),
        intrinsics=Intrinsics.from_focal_principal_point(
            camera_conventions="RDF",
            fl_x=camera.focal_length[0],
            fl_y=camera.focal_length[1],
            cx=camera.principal_point[0],
            cy=camera.principal_point[1],
            width=camera.image_dimension[0],
            height=camera.image_dimension[1],
        ),
        distortion=None if camera.distortion_type is None else BrownConradyDistortion(*coefficients),
    )


def rig_reference(calibration: Calibration) -> str | None:
    """The sensor the body frame is, i.e. whose ``T_BS`` is the identity (``cam_00`` on TUM, ``imu_00`` on EuRoC)."""
    for kind, entries in (("cam", calibration.cameras), ("imu", calibration.imus)):
        for index, entry in enumerate(entries):
            if np.allclose(entry.body_T_sensor, np.eye(4)):
                return f"{kind}_{index:02d}"
    return None


def log_depth(recording: rr.RecordingStream, directory: Path, frames: FrameIndex, camera: int, *, meter: float) -> None:
    """Send one depth stream as a 10-bit AV1 ``DepthVideoStream`` on its camera's pinhole, coloured by its video.

    The sensor's 16-bit PNGs hold ``meter`` native units per metre (the benchmark's ``depth_factor``, 5000 on TUM);
    they become codes of ``DEPTH_MM_PER_CODE`` mm, 0 and ``INVALID_DEPTH`` becoming "no depth" and depth past the last
    code saturating. The pinhole is the RGB camera's because VSLAM-LAB depth is registered to it (``cam_type:
    rgb+depth``), so a pixel of one is the same ray as the pixel of the other. Encoded ``DEPTH_ENCODE_FRAMES`` at a time
    (the next batch decodes while the last encodes) and sent on the two capture clocks, so no wall clock enters the recording.

    Raises:
        ValueError: A frame is not a 16-bit grayscale PNG, the one encoding ``meter`` describes.
    """

    def codes(path: str) -> UInt16[ndarray, "h w"]:
        try:
            native: ndarray = depth_png.decode((directory / path).read_bytes())
        except ValueError as error:
            raise ValueError(f"{directory / path} is not a 16-bit grayscale PNG") from error
        if native.dtype != np.uint16 or native.ndim != 2:
            raise ValueError(f"{directory / path} is not a 16-bit grayscale PNG")
        codes: UInt16[ndarray, "h w"] = codes_from_units(native, units_per_meter=meter, meter=1000.0 / DEPTH_MM_PER_CODE)
        codes[native == INVALID_DEPTH] = 0
        return codes

    frame_indices: Int64[ndarray, "n"] = np.arange(frames.times_ns.size, dtype=np.int64)

    def send(rows: slice, encoded: Future[list[bytes]]) -> None:
        log_depth_video(
            recording, schema.depth_path(RIG, camera), encoded.result(), times_ns=frames.times_ns[rows], frame_indices=frame_indices[rows],
            meter=1000.0 / DEPTH_MM_PER_CODE, color_reference=schema.video_path(RIG, camera),
            chunk_frames=DEPTH_CHUNK_FRAMES, with_static=rows.start == 0, depth_range=DEPTH_RANGE_CODES,
        )  # fmt: skip

    pending: tuple[slice, Future[list[bytes]]] | None = None
    with ThreadPoolExecutor(max_workers=DEPTH_DECODE_THREADS) as pool, ThreadPoolExecutor(max_workers=1) as encoder:
        for start in range(0, frames.times_ns.size, DEPTH_ENCODE_FRAMES):  # a batch decodes while the last one encodes
            rows: slice = slice(start, start + DEPTH_ENCODE_FRAMES)
            codes_batch: list[UInt16[ndarray, "h w"]] = list(pool.map(codes, frames.paths[rows]))
            if pending is not None:
                send(*pending)
            pending = (rows, encoder.submit(encode_depth_av1, codes_batch, qp=DEPTH_QP, gop=DEPTH_GOP, scratch=paths.work_root()))
        if pending is not None:
            send(*pending)


class VslamLabDataset(DataforgeDataset[VslamLabConfig, Path]):
    """Converts one VSLAM-LAB benchmark's sequences into base, gt and sensor_metadata layers."""

    def __init__(self, config: VslamLabConfig) -> None:
        super().__init__(config)
        self.benchmark: Benchmark = BENCHMARKS[config.benchmark]
        self.layers: tuple[str, ...] = (
            (paths.BASE_LAYER, paths.GT_LAYER, paths.SENSOR_METADATA_LAYER) if self.benchmark.has_imu else (paths.BASE_LAYER, paths.GT_LAYER)
        )

    @property
    def final_per_raw(self) -> float:  # pyrefly: ignore[bad-override]  # the base ClassVar, measured per benchmark
        """The benchmark's ``Benchmark.final_per_raw``."""
        return self.benchmark.final_per_raw

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every sequence of the benchmark with the archive VSLAM-LAB fetches it from, sized by ``HEAD``.

        An archive that holds several sequences (EuRoC's rooms, 7-Scenes' scenes, KITTI's one zip) counts an equal share for
        each and lists no files of its own; RGB-D TUM's per-sequence ``.tgz`` lists the tgz and the directory it unpacks to.
        Keys are the sequence directory names, which convert selects; VSLAM-LAB's ``download-sequence`` fetches them.
        """
        archives: dict[str, list[tuple[str, str]]] = benchmark_archives(self.config.benchmark)
        listed: dict[str, int] = {room_url(room): integrity.size_bytes for room, (_, integrity) in ROOMS.items()}  # ETH's HEAD has no size
        unlisted: list[str] = [url for url in archives if url not in listed]
        heads: dict[str, int | None] = {url: meta.size_bytes for url, meta in zip(unlisted, transports.http_head_many(unlisted, workers=8), strict=True)}
        sizes: list[int | None] = [listed[url] if url in listed else heads[url] for url in archives]
        rows: list[RemoteSequence] = []
        for (url, members), size in zip(archives.items(), sizes, strict=True):
            if size is None:
                raise ValueError(f"{url} announces no Content-Length")
            single: bool = len(members) == 1
            for key, group in members:
                files: tuple[str, ...] = (f"{self.benchmark.directory}/{key}.tgz", f"{self.benchmark.directory}/{key}") if single else ()
                rows.append(RemoteSequence(key=key, size_bytes=size // len(members), files=files, group=group))
        return rows

    @property
    def benchmark_dir(self) -> Path:
        """``<root>/<BENCHMARK>``."""
        return self.config.root / self.benchmark.directory

    def discover(self) -> list[tuple[SequenceIdentity, Path]]:
        """Every sequence directory of the benchmark holding the three files a conversion needs, sorted."""
        if not self.benchmark_dir.is_dir():
            return []
        return [
            (SequenceIdentity(self.config.name, (sequence.name,)), sequence)
            for sequence in sorted(self.benchmark_dir.iterdir())
            if not transports.local_verify(sequence, required=REQUIRED_FILES)
        ]

    def download(self) -> None:
        """Verify the local VSLAM-LAB tree, and put a ground truth VSLAM-LAB does not write beside each sequence.

        VSLAM-LAB's ``download-sequence`` fetches the tree. Directories without the sequence files are not sequences
        (VSLAM-LAB keeps EuRoC's ``supp_v2/`` and room archives beside them), so only an empty benchmark directory is
        an error. Where the benchmark's ground truth is a member of the sequence zip (EuRoC), that member is copied
        out verbatim once, so the gt layer reads a small file in the sequence directory and the zip may go.

        Raises:
            FileNotFoundError: No sequence, or a sequence whose ground truth is neither extracted nor in its zip.
        """
        sequences: list[tuple[SequenceIdentity, Path]] = self.discover()
        if not sequences:
            raise FileNotFoundError(f"{self.benchmark_dir} holds no sequence with {', '.join(REQUIRED_FILES)}; fetch one with VSLAM-LAB's download-sequence")
        member: str | None = self.benchmark.gt.zip_member
        for _, source in sequences:
            target: Path = source / self.benchmark.gt.file
            if member is None or target.is_file():
                continue
            pattern: str = f"*/{source.name}/{source.name}.zip"
            kept: list[Path] = sorted(self.benchmark_dir.glob(pattern))
            if not kept:
                raise FileNotFoundError(f"{target} is missing and no {self.benchmark_dir / pattern} holds {member}; VSLAM-LAB keeps it unless its retention is MINIMAL")
            with ZipMemberReader(kept[0]) as reader, writing.atomic_write(target) as staged:
                staged.write_bytes(reader.read_member(member))
            print(f"{source.name}: {member} of {kept[0]} -> {target}")
        print(f"{self.config.name}: {len(sequences)} sequence(s) in {self.benchmark_dir}")

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        """Write whichever layers are missing, each from this sequence's own VSLAM-LAB files.

        Everything but the frames, calibration.yaml and (when gt is pending) the ground truth, is read and checked
        before the first layer is written, so a refused sequence leaves every published layer as it was, even under
        ``--force``. The derived layers read those files in place rather than from a sidecar copy: the converter never
        deletes the VSLAM-LAB tree, so there is one copy and no layer can come from a stale one.
        """
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        calibration: Calibration = self.checked_calibration(source)
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda recording: self.write_base(recording, identity, source, calibration),
        }
        if paths.GT_LAYER in pending:
            poses: GtTrajectory = self.read_gt(source)
            streams: dict[StreamName, FrameIndex] = read_frame_index(source / "rgb.csv")
            frame_times_ns: Int64[ndarray, "n_frames"] = fastest_frame_times([streams[camera.cam_name].times_ns for camera in calibration.cameras])
            writers[paths.GT_LAYER] = lambda recording: self.write_gt(recording, poses, frame_times_ns)
        if any(imu.sigma_g_c is not None for imu in calibration.imus):
            writers[paths.SENSOR_METADATA_LAYER] = lambda recording: write_sensor_metadata(recording, calibration)
        self.write_layers(identity, targets, pending, writers)
        return targets[paths.BASE_LAYER]

    def write_base(self, recording: rr.RecordingStream, identity: SequenceIdentity, source: Path, calibration: Calibration) -> None:
        """The sensor layer: every camera's video, its depth where registered, the IMU, the capture properties."""
        require_av1_nvenc(resolve_ffmpeg())
        streams: dict[StreamName, FrameIndex] = read_frame_index(source / "rgb.csv")
        rr.log("/", WORLD_UP_VIEW_COORDINATES[self.benchmark.world_up], static=True, recording=recording)
        log_rig_node(recording, RIG, reference=rig_reference(calibration), num_cameras=len(calibration.cameras), name=self.benchmark.label, kind="ego")
        with work_dir(f"{identity.recording_id}-") as work:
            for index, camera in enumerate(calibration.cameras):
                frames: FrameIndex = streams[camera.cam_name]
                clip: Path = work / f"cam_{index:02d}.mp4"
                with self.timer.stage("encode"):
                    encode_frames_to_mp4(((source / path).read_bytes() for path in frames.paths), clip, source=FrameSource("png"), fps=nominal_fps(frames.times_ns))
                log_camera_node(
                    recording,
                    RIG,
                    index,
                    camera_parameters(camera),
                    name=camera.cam_name,
                    kind="grayscale" if camera.cam_type == "gray" else "rgb",
                    image_plane_distance=IMAGE_PLANE_DISTANCE,
                    camera_model=f"pinhole-{camera.distortion_type}" if camera.distortion_type else "pinhole",
                )
                frame_indices: Int64[ndarray, "n_frames"] = np.arange(frames.times_ns.size, dtype=np.int64)
                log_video_stream(recording, clip, schema.video_path(RIG, index), times_ns=frames.times_ns, frame_indices=frame_indices)
                if camera.depth_name is not None and camera.depth_factor is not None:
                    log_depth(recording, source, streams[camera.depth_name], index, meter=camera.depth_factor)
        first_ns: int = int(streams["rgb_0"].times_ns[0])
        last_ns: int = max(int(frames.times_ns[-1]) for frames in streams.values())
        if self.benchmark.has_imu:
            imu: ImuStream = read_imu(source / "imu_0.csv")
            body_T_imu: Float64[ndarray, "4 4"] = calibration.imus[0].body_T_sensor
            log_imu(
                recording,
                RIG,
                0,
                gyro=imu.gyro,
                accel=imu.accel,
                name=calibration.imus[0].imu_name,
                rig_T_imu=rr.Transform3D(translation=body_T_imu[:3, 3], mat3x3=body_T_imu[:3, :3]),
            )
        self.timer.capture_s = (last_ns - first_ns) / 1e9
        writing.send_capture_properties(
            recording,
            identity,
            num_cameras=len(calibration.cameras),
            num_frames=max(frames.times_ns.size for frames in streams.values()),
            start_time_ns=first_ns,
            duration_s=self.timer.capture_s,
            clock_source="the benchmark's own rgb.csv / imu_0.csv / groundtruth.csv nanosecond stamps, unshifted; frame_index: row of rgb.csv",
            benchmark=self.benchmark.directory,
            sequence=source.name,
            has_depth=bool(self.benchmark.depth_cameras),
            has_imu=self.benchmark.has_imu,
        )

    def checked_calibration(self, source: Path) -> Calibration:
        """calibration.yaml, refused unless it states the sensor layout ``BENCHMARKS`` declares, the one source the
        layers, the properties and the blueprints then use.

        Raises:
            ValueError: Its camera count, depth cameras or IMU presence differ from the benchmark's.
        """
        path: Path = source / "calibration.yaml"
        calibration: Calibration = read_calibration(path)
        depth_cameras: tuple[int, ...] = tuple(index for index, camera in enumerate(calibration.cameras) if camera.depth_name is not None)
        found: tuple[int, tuple[int, ...], bool] = (len(calibration.cameras), depth_cameras, bool(calibration.imus))
        declared: tuple[int, tuple[int, ...], bool] = (self.benchmark.num_cameras, self.benchmark.depth_cameras, self.benchmark.has_imu)
        if found != declared:
            raise ValueError(f"{path}: (cameras, depth cameras, IMU) are {found}, but {self.benchmark.directory} declares {declared}")
        return calibration

    def read_gt(self, source: Path) -> GtTrajectory:
        """The benchmark's world_T_body, read from the file its ``GroundTruth`` names by that file's own reader.

        The reader has already turned a dropout row (a non-unit quaternion) into identity rotation with its
        translation kept, the rule ``dataforge.euroc.sanitized`` holds for every EuRoC-style file.

        Raises:
            FileNotFoundError: The file is not there; for EuRoC, ``download`` extracts it from the kept zip.
            ValueError: The file holds no pose.
        """
        path: Path = source / self.benchmark.gt.file
        if not path.is_file():
            writer: str = f"dataforge-download {self.config.command} --benchmark {self.config.benchmark}" if self.benchmark.gt.zip_member else "VSLAM-LAB"
            raise FileNotFoundError(f"{path} is missing; {writer} writes it")
        poses: GtTrajectory = self.benchmark.gt.read(path)
        if not poses.times_ns.size:
            raise ValueError(f"{path} holds no pose")
        return poses

    def write_gt(self, recording: rr.RecordingStream, poses: GtTrajectory, frame_times_ns: Int64[ndarray, "n_frames"]) -> None:
        """The ground-truth layer: world_T_rig on the rig node, the whole path and its trail (a row per frame of the fastest
        camera)."""
        log_gt_path(recording, RIG, poses, frame_times_ns=frame_times_ns)
        recording.send_property(
            "gt",
            rr.AnyValues(
                num_poses=int(poses.times_ns.size),
                duration_s=poses.duration_s,
                trajectory_len_m=poses.length_m,
                num_sanitized=poses.num_sanitized,
                world_up=self.benchmark.world_up,
                source=self.benchmark.gt.source,
            ),
        )

    def default_blueprint(self) -> rrb.Blueprint:
        """The layout embedded at convert: base and gt only, since no prediction layer exists yet."""
        return self.segment_blueprint(())

    def table_blueprint(self) -> rrb.Blueprint:
        """The preview card embedded at convert: base and gt only."""
        return self.card_blueprint(())

    def catalog_blueprints(self, entry: DatasetEntry) -> tuple[rrb.Blueprint, rrb.Blueprint]:
        """Both layouts with every prediction layer the catalog holds (``find_predictions`` over its schema).

        The hook for a consumer that owns its layout: subclass and override this (``segment_blueprint`` and
        ``card_blueprint`` take a legend of its own), then publish with ``registration.republish_blueprints``.
        ``dataforge-register`` and ``dataforge-publish-blueprints`` publish this generic one.
        """
        found: tuple[Prediction, ...] = find_predictions((column.entity_path, column.archetype) for column in entry.schema().component_columns())
        return self.segment_blueprint(found), self.card_blueprint(found)

    def segment_blueprint(self, predictions: Sequence[Prediction], path_colors: Mapping[str, tuple[int, int, int]] | None = None) -> rrb.Blueprint:
        """The rig in 3D beside every camera (and its depth) and every prediction's images, over the IMU plots.

        Args:
            predictions: Prediction layers whose paths are coloured and whose images get panes.
            path_colors: Run source -> path colour; ``prediction_colors(predictions)`` when ``None``.

        Returns:
            The segment layout.
        """
        panes: list[rrb.Spatial2DView] = []
        for index in range(self.benchmark.num_cameras):
            panes.append(blueprints.camera_view(f"rgb_{index}", RIG, index, contents=[schema.video_path(RIG, index)]))
            if index in self.benchmark.depth_cameras:
                panes.append(blueprints.camera_view(f"depth_{index}", RIG, index, contents=[schema.depth_path(RIG, index)]))
        for prediction in predictions:
            for entity in (*prediction.depth, *prediction.images):
                parent, name = entity.rsplit("/", 1)
                panes.append(rrb.Spatial2DView(name=f"{prediction.source}: {name}", origin=parent, contents=[entity]))
        plots: list[rrb.TimeSeriesView] = blueprints.imu_plots(RIG, 0) if self.benchmark.has_imu else []
        # A 3D view back-projects every depth image into a point cloud: both 3D views drop them.
        depth_entities: list[str] = [
            *(schema.depth_path(RIG, index) for index in self.benchmark.depth_cameras),
            *(entity for prediction in predictions for entity in prediction.depth),
        ]
        return blueprints.rig_blueprint(
            panes,
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            chase=blueprints.ChaseEye(self.benchmark.world_up, 3.0),
            plots=plots,
            extra_run_sources=tuple(prediction.source for prediction in predictions),
            overview_exclude=depth_entities,
            now_exclude=depth_entities,
            path_colors=prediction_colors(predictions) if path_colors is None else path_colors,
        )

    def card_blueprint(self, predictions: Sequence[Prediction], path_colors: Mapping[str, tuple[int, int, int]] | None = None) -> rrb.Blueprint:
        """Preview card: the rig with no video, depth or prediction image beside ``rgb_0``.

        Args:
            predictions: Prediction layers whose paths are coloured and whose images are excluded.
            path_colors: Run source -> path colour; ``prediction_colors(predictions)`` when ``None``.

        Returns:
            The segment-table layout.
        """
        return blueprints.table_blueprint(
            self.benchmark.num_cameras,
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            chase=blueprints.ChaseEye(self.benchmark.world_up, 3.0),
            front_pane=blueprints.camera_view("rgb_0", RIG, 0, contents=[schema.video_path(RIG, 0)]),
            depth_cameras=self.benchmark.depth_cameras,
            exclude=[entity for prediction in predictions for entity in (*prediction.depth, *prediction.images)],
            path_colors=prediction_colors(predictions) if path_colors is None else path_colors,
        )

    def table_fields(self) -> writing.TableFields:
        """Sequence, length and ground-truth size on every card and table row."""
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:sequence", "sequence"),
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:capture:duration_s", "duration_s"),
            writing.TableField("property:gt:trajectory_len_m", "gt path m"),
        )
        return writing.TableFields(cards=fields, table=fields)


def write_sensor_metadata(recording: rr.RecordingStream, calibration: Calibration) -> None:
    """The IMU noise model calibration.yaml hands VIO baselines, as ``ImuCalibration`` on each IMU node, and its zero time shift.

    VSLAM-LAB writes OKVIS-style values, deliberately looser than a datasheet (EuRoC's sigma_g_c is 2e-3 where
    the sensor sheet says 1.7e-4); ``source`` says so, so a consumer does not mistake them for measured densities.
    """
    for index, imu in enumerate(calibration.imus):
        recording.log(
            schema.imu_path(RIG, index),
            ImuCalibration(
                gyro_noise_density=imu.sigma_g_c,
                accel_noise_density=imu.sigma_a_c,
                gyro_bias_random_walk=imu.sigma_gw_c,
                accel_bias_random_walk=imu.sigma_aw_c,
                rate_hz=imu.fps,
                source=f"VSLAM-LAB calibration.yaml imus[{index}] (OKVIS-style sigma_*_c, not datasheet densities)",
            ),
            ImuTimeShift(applied_ns=0, source="none applied: the benchmark's camera and IMU stamps are kept as written"),
            static=True,
        )
