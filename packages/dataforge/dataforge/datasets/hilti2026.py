"""Hilti × Trimble SLAM Challenge 2026 (Hilti-Trimble-Oxford Dataset) → base, gt, sensor_metadata, and cube layers.

30 handheld construction-site sequences (81.5 min total) recorded with an Insta360 ONE RS 1-Inch 360 Edition
(dual ~200° rolling-shutter fisheye lenses at 1472×1440 @ 30 Hz + 1 kHz MEMS IMU) and dense 30 Hz 6-DoF
LiDAR-SLAM reference trajectories, distributed under **CC BY-NC-SA 3.0** (internal research/benchmarking only).

**Orientation & rolling shutter.** The camera sensors are mounted inverted (upside down) in the raw ROS 2 ``.db3``
bags, with top-to-bottom rolling shutter (``31.051222 ms``). We encode both lenses rotated **180°** clockwise
(``rotate_cw_quarter_turns=2``, GPU ``transpose_cuda=dir=reversal``) so every 2D view and derived cubemap face is
upright, rotate the KB4 calibration and static lens masks by the same 180°, record ``image_rotation_cw_deg=180``,
and negate ``rolling_shutter_readout_s`` (``-0.03105122184753418`` s), which ``slam-rs`` supports natively.

**Clocks.** Cameras and IMU share the Insta360 clock (shifted by +10,000 s upstream). ``video_time`` stays on the
raw camera clock (matching GT timestamps 1:1); raw IMU stamps subtract the mean Kalibr ``timeshift_cam_imu``
(``-6,568,905 ns``, so ``+6,568,905 ns`` is added to raw IMU stamps), recorded in ``ImuTimeShift`` and per-camera
``CameraImuTimeOffset``.

**Layers (no sidecars).** ``base`` (AV1 ``VideoStream`` for both lenses, KB4 pinholes + rig extrinsics, static
lens masks, time-shifted 1 kHz IMU, capture properties), ``gt`` (``world_T_rig = world_T_cam0 @ cam0_T_imu`` on
``/world/rig_00``, path, trail, ``+z`` world up), ``sensor_metadata`` (Allan-variance ``ImuCalibration``,
``ImuTimeShift``, ``CameraImuTimeOffset``), and ``cube`` (6-face upright pinhole cubemap ``cam_02..cam_07`` via
``insta360_cube`` for ``colsfm``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
import torch
from jaxtyping import Int64, UInt8
from numpy import ndarray
from simplecv.imu_calibration import CameraImuTimeOffset, ImuCalibration, ImuTimeShift

from dataforge import blueprints, paths, schema, transports, writing
from dataforge.basalt import CalibratedCamera, camera_parameters
from dataforge.datasets import insta360
from dataforge.datasets import insta360_cube as cube
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.datasets.hilti2026_source import (
    BagFrames,
    HiltiCamchain,
    RollingShutterConfig,
    SequenceConditions,
    iter_bag_jpegs,
    pair_bag_frames,
    read_bag_imu,
    read_camchain,
    read_imu_chain,
    read_rolling_shutter,
    read_sequence_conditions,
    read_static_mask,
    read_tum_gt,
)
from dataforge.datasets.insta360_blueprint import FACE_CAMS, FIRST_FACE_CAM
from dataforge.datasets.insta360_lens_video import BaseLensVideos, lens_pictures, read_base_lens_videos
from dataforge.euroc import nominal_fps
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    GtTrajectory,
    ImuChannel,
    gt_span_bounds,
    log_camera_node,
    log_camera_source,
    log_gt_path,
    log_imu,
    log_rig_node,
    log_video_stream,
    read_frame_times,
)
from dataforge.video_encoding import AV1_CQ, AV1_GOP, FrameSource, encode_frames_to_mp4, require_av1_nvenc, resolve_ffmpeg, work_dir
from dataforge.world_up import WORLD_UP_VIEW_COORDINATES, MeasuredUp, WorldUpAxis, measured_world_up

HF_REPO_ID: str = "Hilti-Research/hilti-trimble-slam-challenge-2026"
"""Official Hugging Face dataset repository."""
HF_REVISION: str = "8c6404da6cec3d1e2a32bf3ab1bb2f7f9f483aa3"
"""Pinned Hugging Face commit SHA (2026-08-06 release with all 30 bags and all 30 GT trajectories)."""
GITHUB_REVISION: str = "655df637120786621be8ffb14c4ee367abfee85a"
"""Pinned GitHub commit SHA supplying ``rs_config.yaml`` and static lens masks ``mask_cam{0,1}.png``."""
GITHUB_RAW_URL: str = f"https://raw.githubusercontent.com/Hilti-Research/hilti-trimble-slam-challenge-2026/{GITHUB_REVISION}"
"""Raw GitHub base URL at ``GITHUB_REVISION``."""
LICENSE: str = "CC BY-NC-SA 3.0"
"""Upstream licence: internal research and benchmarking only; never commercial training."""

RIG: int = 0
"""Single handheld Insta360 ONE RS 1-Inch rig."""
IMU: int = 0
"""Integrated 1 kHz IMU; its frame is the rig reference."""
RIG_REFERENCE: str = "imu_00"
"""Kalibr ``T_cam_imu`` poses both cameras relative to the IMU frame."""
NUM_LENSES: int = 2
"""Front (``cam0``) and rear (``cam1``) ~200° fisheye lenses."""
CUBE_LAYER: str = insta360.CUBE_LAYER
"""Six-face upright cubemap layer (``cam_02..cam_07``), matching ``dataforge-insta360``."""
ROTATE_CW_QUARTER_TURNS: int = 2
"""Quarter turns clockwise to stand the inverted raw sensor images upright (180°)."""
IMAGE_ROTATION_CW_DEG: int = 180
"""Degrees clockwise applied to lens images, KB4 calibration, and static lens masks."""
IMAGE_PLANE_DISTANCE: float = 0.08
"""3D frustum length in metres for the 40 mm dual-fisheye baseline."""
WORLD_UP: WorldUpAxis = "+z"
"""GT LiDAR-SLAM map frame is Z-up (verified by gravity on ``floor_2_2025-10-28_run_2``: +z at 1.014 g)."""
WORLD_UP_MIN_FRACTION_OF_G: float = 0.8
"""Below this fraction of |g|, the averaging window was in motion and ``convert`` warns."""
CHASE_DISTANCE_M: float = 4.0
"""Chase eye distance behind the GT trail in metres."""
EVAL_START_NS: int = 10_005_000_000_000
"""Challenge evaluation ignores poses before 10,005 s (5 s after camera start at 10,000 s)."""
STATIC_MASK_NAME: str = "static_mask"
"""Child entity name under ``<cam>/pinhole`` for the static fisheye vignette/body mask."""

IMUCAM_REL_PATH: str = "camera_calibration/kalibr_imucam_chain.yaml"
"""Shared Kalibr camera-IMU calibration YAML under raw root."""
IMU_REL_PATH: str = "camera_calibration/kalibr_imu_chain.yaml"
"""Shared Kalibr IMU noise YAML under raw root."""
RS_REL_PATH: str = "camera_calibration/rs_config.yaml"
"""Rolling-shutter readout config fetched from the pinned GitHub commit."""
MASK_REL_PATHS: tuple[str, str] = ("camera_calibration/mask_cam0.png", "camera_calibration/mask_cam1.png")
"""Static fisheye lens masks fetched from the pinned GitHub commit."""
SEQUENCES_MD_REL_PATH: str = "SEQUENCES.md"
"""Difficulty-condition table under raw root."""

GITHUB_ASSETS: tuple[tuple[str, str, transports.FileIntegrity], ...] = (
    (
        "config/hilti_openvins/rs_config.yaml",
        RS_REL_PATH,
        transports.FileIntegrity(77, "sha256", "9bc913f9f6335b88354223346ff0cbc4a7498241f7d0f77d327fa740f0b25c7e"),
    ),
    (
        "config/hilti_openvins/mask_cam0.png",
        MASK_REL_PATHS[0],
        transports.FileIntegrity(10_254, "sha256", "b4edcac61543eaba609216edc812c1f6c95767d62894c998eae6b63e23746a65"),
    ),
    (
        "config/hilti_openvins/mask_cam1.png",
        MASK_REL_PATHS[1],
        transports.FileIntegrity(10_254, "sha256", "b4edcac61543eaba609216edc812c1f6c95767d62894c998eae6b63e23746a65"),
    ),
)
"""Small calibration assets present only in the official GitHub repo, pinned by commit and SHA-256."""

EARLY_RELEASE_SEQUENCES: frozenset[str] = frozenset(
    {
        "floor_1_2025-05-05_run_1",
        "floor_2_2025-05-05_run_1",
        "floor_2_2025-10-28_run_1",
        "floor_2_2025-10-28_run_2",
        "floor_UG1_2025-10-16_run_1",
    }
)
"""The 5 Early Release sequences excluded from the 25-sequence official SLAM leaderboard."""


@dataclass(frozen=True, slots=True)
class BagSpec:
    """One pinned sequence `.db3` bag in ``HF_REPO_ID`` at ``HF_REVISION``."""

    bag_rel_path: str
    """Repo-relative path to ``rosbag.db3``."""
    size_bytes: int
    """Exact bag size in bytes."""
    sha256: str
    """Git-LFS SHA-256 hex digest."""

    @property
    def floor(self) -> str:
        """Floor folder name, e.g. ``floor_6`` or ``floor_UG1``."""
        return self.bag_rel_path.split("/")[1]

    @property
    def capture_date(self) -> str:
        """ISO capture date folder, e.g. ``2025-06-18``."""
        return self.bag_rel_path.split("/")[2]

    @property
    def run(self) -> str:
        """Run folder, e.g. ``run_1``."""
        return self.bag_rel_path.split("/")[3]


SEQUENCES: dict[str, BagSpec] = {
    "floor_1_2025-05-05_run_1": BagSpec("data/floor_1/2025-05-05/run_1/rosbag/rosbag.db3", 3_985_178_624, "4c2bd0c213ced007b7232e590878373e94dee7fa89b187fe95bb0f8a0d34d161"),
    "floor_1_2025-07-07_run_1": BagSpec("data/floor_1/2025-07-07/run_1/rosbag/rosbag.db3", 4_009_676_800, "086d82941b6d54581c70a146bd1358851f69add5f5be7d52513cc3032d90cf43"),
    "floor_1_2025-12-02_run_1": BagSpec("data/floor_1/2025-12-02/run_1/rosbag/rosbag.db3", 6_999_293_952, "96c9048455b2711bb1d6118c27001ad70379e148ddb4078e2d37996cdd2283d7"),
    "floor_2_2025-05-05_run_1": BagSpec("data/floor_2/2025-05-05/run_1/rosbag/rosbag.db3", 5_531_398_144, "9f66c891ae2ab22302f2119e8891f429013d939dd65403238ac6c2d485e6361a"),
    "floor_2_2025-10-28_run_1": BagSpec("data/floor_2/2025-10-28/run_1/rosbag/rosbag.db3", 3_068_993_536, "9405f32bfbc828cf510b96a6235c69a9d514c5a722f5711d1bf6992388c2ff99"),
    "floor_2_2025-10-28_run_2": BagSpec("data/floor_2/2025-10-28/run_2/rosbag/rosbag.db3", 2_612_477_952, "a53fc21b209ee1823614cccbd0874016f3d9cea117e5c452673cadb60bcc5299"),
    "floor_2_2025-12-02_run_1": BagSpec("data/floor_2/2025-12-02/run_1/rosbag/rosbag.db3", 3_560_341_504, "e65e70bef6d563e7bd4754b5f93a5af6edbefcbea30c9f59b22203a2dcf71b7e"),
    "floor_2_2025-12-03_run_1": BagSpec("data/floor_2/2025-12-03/run_1/rosbag/rosbag.db3", 4_119_691_264, "d050ed81c0cd0216ec5d66bc5300cf549d2af75a6ef49b587f1ee6bc2372386c"),
    "floor_3_2025-05-19_run_1": BagSpec("data/floor_3/2025-05-19/run_1/rosbag/rosbag.db3", 4_174_323_712, "5232881a1e571cdd58234fae3c6baa86e62731101f454da2fb7cba06f9b8789c"),
    "floor_3_2025-12-02_run_1": BagSpec("data/floor_3/2025-12-02/run_1/rosbag/rosbag.db3", 3_296_927_744, "7d4b974eb2ac7f1d805de2575d940524865ad3667c058bd6f25a873fbef01aaf"),
    "floor_4_2025-05-19_run_1": BagSpec("data/floor_4/2025-05-19/run_1/rosbag/rosbag.db3", 3_263_307_776, "b1775976ceec860de919357890b53e449d24759833b7e58aa7c3d2e2a3b11f94"),
    "floor_4_2025-12-02_run_1": BagSpec("data/floor_4/2025-12-02/run_1/rosbag/rosbag.db3", 5_149_523_968, "fd568b19ca15001d1697a6ea74ff8922eb364489d519d8e21de064bdb9df7d2d"),
    "floor_5_2025-12-02_run_1": BagSpec("data/floor_5/2025-12-02/run_1/rosbag/rosbag.db3", 4_237_619_200, "b94ee21b9c4f2342d70faa8abd86f1dedb2d6592019004384573f79f8b4b6545"),
    "floor_6_2025-06-18_run_1": BagSpec("data/floor_6/2025-06-18/run_1/rosbag/rosbag.db3", 2_924_335_104, "bc53a00191934a22790ead15e9edffa0d4486017074243a52246537fe486ee20"),
    "floor_6_2025-07-07_run_1": BagSpec("data/floor_6/2025-07-07/run_1/rosbag/rosbag.db3", 2_785_267_712, "de341ed02574e74b6f11575b6747d06fc5e7838cd2c0d240cc991167bf80285b"),
    "floor_6_2025-12-02_run_1": BagSpec("data/floor_6/2025-12-02/run_1/rosbag/rosbag.db3", 4_497_391_616, "5cc66e5067e6adb34ebc55295c3eb7e9617405a322313f331104e6656583eee5"),
    "floor_6_2025-12-02_run_2": BagSpec("data/floor_6/2025-12-02/run_2/rosbag/rosbag.db3", 3_333_427_200, "d5c34633a8a42976fc7f6e0ce118b8dcf6fd2b71d5dbf116ecdcf54efcad9858"),
    "floor_7_2025-12-02_run_1": BagSpec("data/floor_7/2025-12-02/run_1/rosbag/rosbag.db3", 3_354_808_320, "08b87fab290ca8838356747ed928bd6dfa600b252f76b4ed86770fe498af8322"),
    "floor_7_2025-12-02_run_2": BagSpec("data/floor_7/2025-12-02/run_2/rosbag/rosbag.db3", 4_229_259_264, "6fb4a573bd1fca6de5394b3ccfc826cf234155af70189c95c295cf32c13ce613"),
    "floor_7_2025-12-03_run_1": BagSpec("data/floor_7/2025-12-03/run_1/rosbag/rosbag.db3", 5_609_529_344, "3453f9cfb4e2d0f0893001961f35fa2fa1c6eb6afb1641097c9ba10ab8c8ad88"),
    "floor_EG_2025-10-16_run_1": BagSpec("data/floor_EG/2025-10-16/run_1/rosbag/rosbag.db3", 6_891_782_144, "5c72def893a338b8dea472d02d8837f22209365d82f1beebbe48307ba388fb72"),
    "floor_EG_2025-12-02_run_1": BagSpec("data/floor_EG/2025-12-02/run_1/rosbag/rosbag.db3", 3_368_960_000, "d2700faec4a33a68e0a080eae5f2d18ef2946a0422193637383c7c57613ac8eb"),
    "floor_EG_2025-12-02_run_2": BagSpec("data/floor_EG/2025-12-02/run_2/rosbag/rosbag.db3", 4_201_840_640, "40f4ac431816b925bd7e8ee7f59266bdb5833b6166032ca1f8db9d64fcaef8a2"),
    "floor_UG1_2025-05-19_run_1": BagSpec("data/floor_UG1/2025-05-19/run_1/rosbag/rosbag.db3", 5_997_969_408, "a5af3287fe0df2fc6223276930d3a1b27279228ee03428da4ff6cabefcc62961"),
    "floor_UG1_2025-06-18_run_1": BagSpec("data/floor_UG1/2025-06-18/run_1/rosbag/rosbag.db3", 4_719_480_832, "3f43365369d1be2348d05dafd806a3c424f328405810b1310dc7a267bda7b8f7"),
    "floor_UG1_2025-10-16_run_1": BagSpec("data/floor_UG1/2025-10-16/run_1/rosbag/rosbag.db3", 5_849_698_304, "790587d3b61643d44b4dbeef8cc0acf4b8d4fa85d27d85b0d238a6e4cf364e8f"),
    "floor_UG1_2025-12-02_run_1": BagSpec("data/floor_UG1/2025-12-02/run_1/rosbag/rosbag.db3", 6_114_402_304, "18d122d261e50a9577262d1b4211f01f09a0567813ac16b91bf172b3cf8b6e79"),
    "floor_UG1_2025-12-02_run_2": BagSpec("data/floor_UG1/2025-12-02/run_2/rosbag/rosbag.db3", 5_227_814_912, "b8185f422f0fdcfceac445e5b086ddec0ec22aa025ec715d98a228012f8aa058"),
    "floor_UG1_2025-12-03_run_1": BagSpec("data/floor_UG1/2025-12-03/run_1/rosbag/rosbag.db3", 3_395_715_072, "b6c326b72b4d636a7e23354241381991cde734bf1c31f6bf9b6043e44fdbdd00"),
    "floor_UG2_2025-12-02_run_1": BagSpec("data/floor_UG2/2025-12-02/run_1/rosbag/rosbag.db3", 5_569_863_680, "1d5072b2205eac40f3e213f148cbc1e8d6bf790ec66cda0efdd2d4f5dc7017e8"),
}
"""All 30 challenge sequences pinned from ``HF_REPO_ID`` at ``HF_REVISION``."""


@dataclass(frozen=True, slots=True)
class Hilti2026Source:
    """Resolved local paths of one Hilti 2026 sequence."""

    sequence: str
    """Sequence name, e.g. ``floor_6_2025-06-18_run_1``."""
    spec: BagSpec
    """Pinned upstream bag metadata."""
    bag_path: Path
    """Local path to ``rosbag.db3`` (deleted after convert unless ``--keep-raw``)."""
    gt_path: Path
    """Local path to ``groundtruth/<sequence>.txt``."""


@dataclass
class Hilti2026Config(DataforgeDatasetConfig):
    """Hilti × Trimble SLAM Challenge 2026: dual-fisheye Insta360 + 1 kHz IMU + dense 6-DoF GT + cubemap."""

    command: ClassVar[str] = "hilti2026"
    """Registry key and CLI subcommand."""
    _target: type = field(default_factory=lambda: Hilti2026Dataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "hilti2026")
    """Local raw tree holding shared calibration, GT, and transient ``.db3`` bags."""
    revision: str = HF_REVISION
    """Pinned full 40-char commit SHA of ``Hilti-Research/hilti-trimble-slam-challenge-2026``."""
    cube_stride: int = insta360.CUBE_STRIDE
    """Sample every Nth frameset for the derived ``cube`` layer (default 1: every base frame at the true 30 Hz camera rate)."""
    cube_face_size: int | None = None
    """Cube face side ``N`` (multiple of 32); None = ``default_face_size(1472)`` = 608."""
    cube_cq: int = 14
    """AV1 constant quality for cube faces (matching ``insta360`` SfM input quality)."""
    cube_gop: int = insta360.CUBE_GOP
    """Cube face keyframe interval in framesets (default 30: 1 second at 30 Hz)."""
    cube_device: Literal["cuda", "cpu"] | None = None
    """Device for cube remap and encode; None = ``cuda``."""
    decode_threads: int = 4
    """PyAV decode threads when ``cube_device="cpu"``."""

    def __post_init__(self) -> None:
        super().__post_init__()
        transports.require_commit_sha(self.revision)

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Two shortest bags covering distinct floors and stress regimes (5.53 GB raw total)."""
        return (
            "floor_6_2025-06-18_run_1",  # 2.92 GB, 74.6 s, dynamic init
            "floor_2_2025-10-28_run_2",  # 2.61 GB, 91.2 s, low-light + clutter + aggressive motion
        )


def _selected_names(sequences: tuple[str, ...] | None) -> list[str]:
    """Validate and resolve requested sequence keys (all 30 when None)."""
    names: list[str] = list(SEQUENCES) if sequences is None else list(sequences)
    unknown: list[str] = [name for name in names if name not in SEQUENCES]
    if unknown:
        raise ValueError(f"hilti2026 ships no sequence {', '.join(unknown)}; known: {len(SEQUENCES)} sequences")
    return names


def _static_mask_annotation() -> rr.AnnotationContext:
    """Keep valid pixels transparent and tint masked vignette/rig regions subtly red."""
    return rr.AnnotationContext(
        [
            rr.AnnotationInfo(id=0, label="valid", color=(0, 0, 0, 0)),
            rr.AnnotationInfo(id=1, label="masked", color=(255, 64, 64, 96)),
        ]
    )


def _read_accel(base_rrd: Path) -> ImuChannel:
    """Read logged ``imu_00/accel`` samples back out of ``base_rrd`` for gravity world-up verification."""
    entity_path: str = schema.accel_path(RIG, IMU)
    store: rrc.ChunkStore = rrc.RrdReader(base_rrd).store().stream().filter(content=entity_path).collect()
    samples: pa.Table = store.reader(index=schema.TIMELINE).to_arrow_table().sort_by(schema.TIMELINE)
    return ImuChannel(
        times_ns=np.asarray(samples.column(schema.TIMELINE).combine_chunks().cast(pa.int64()), dtype=np.int64),
        values_xyz=np.asarray(samples.column(f"{entity_path}:Scalars:scalars").combine_chunks().flatten(), dtype=np.float64).reshape(-1, 3),
    )


class Hilti2026Dataset(DataforgeDataset[Hilti2026Config, Hilti2026Source]):
    """Hilti × Trimble SLAM Challenge 2026 dataset converter."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, paths.GT_LAYER, paths.SENSOR_METADATA_LAYER, CUBE_LAYER)
    download_selects = True
    final_per_raw: ClassVar[float] = 0.21
    """Measured ratio across all 30 bags (27.41 GB base+gt+sensor_metadata+30Hz cube+preview for 132.08 GB raw = 0.2075 << 100 GB small tier)."""

    def _shared_files(self) -> tuple[Path, ...]:
        return (
            self.config.root / IMUCAM_REL_PATH,
            self.config.root / IMU_REL_PATH,
            self.config.root / RS_REL_PATH,
            self.config.root / MASK_REL_PATHS[0],
            self.config.root / MASK_REL_PATHS[1],
            self.config.root / SEQUENCES_MD_REL_PATH,
        )

    def _fetch_shared(self, names: list[str]) -> None:
        """Fetch calibration YAMLs, ``SEQUENCES.md``, GT ``.txt`` files, and pinned GitHub mask/RS assets."""
        hf_patterns: list[str] = [
            IMUCAM_REL_PATH,
            IMU_REL_PATH,
            SEQUENCES_MD_REL_PATH,
            *(f"groundtruth/{name}.txt" for name in names),
        ]
        missing_hf: list[str] = [rel for rel in hf_patterns if not (self.config.root / rel).is_file()]
        if missing_hf:
            transports.hf_fetch(HF_REPO_ID, allow_patterns=missing_hf, local_dir=self.config.root, revision=self.config.revision)
        gh_jobs: list[transports.FetchJob] = [
            transports.FetchJob(f"{GITHUB_RAW_URL}/{gh_rel}", self.config.root / local_rel, integrity)
            for gh_rel, local_rel, integrity in GITHUB_ASSETS
        ]
        list(transports.iter_verified_many(gh_jobs, workers=len(gh_jobs)))

    def remote_sequences(self) -> list[RemoteSequence]:
        """All 30 sequences grouped by floor so budget tiers stratify across floors."""
        return [
            RemoteSequence(key=name, size_bytes=spec.size_bytes, files=(spec.bag_rel_path,), group=spec.floor)
            for name, spec in SEQUENCES.items()
        ]

    def remote_files(self) -> transports.RemoteFiles:
        """Stream one verified ``rosbag.db3`` per selected sequence after ensuring shared metadata/GT are local."""
        names: list[str] = _selected_names(self.config.sequences)
        self._fetch_shared(names)
        rows: dict[str, list[transports.FetchJob]] = {}
        for name in names:
            spec: BagSpec = SEQUENCES[name]
            info: transports.HfFileInfo = transports.HfFileInfo(
                path=spec.bag_rel_path,
                size_bytes=spec.size_bytes,
                lfs_sha256=spec.sha256,
                blob_id="",
            )
            rows[name] = transports.hf_jobs(HF_REPO_ID, [info], local_dir=self.config.root, revision=self.config.revision)
        return transports.RemoteFiles(rows)

    def download(self) -> None:
        """Fetch shared calibration/GT/masks and the selected sequences' ``.db3`` bags (all 30 when unset)."""
        names: list[str] = _selected_names(self.config.sequences)
        self._fetch_shared(names)
        missing_bags: list[str] = [
            SEQUENCES[name].bag_rel_path
            for name in names
            if not (
                (bag := self.config.root / SEQUENCES[name].bag_rel_path).is_file()
                and bag.stat().st_size == SEQUENCES[name].size_bytes
            )
        ]
        if missing_bags:
            transports.hf_fetch(HF_REPO_ID, allow_patterns=missing_bags, local_dir=self.config.root, revision=self.config.revision)
        total_gb: float = sum(SEQUENCES[name].size_bytes for name in names) / 1e9
        print(f"hilti2026: {len(names)} sequence(s) ready in {self.config.root} ({total_gb:.2f} GB raw)")

    def raw_files(self, identity: SequenceIdentity, source: Hilti2026Source) -> tuple[Path, ...]:
        """Delete only the multi-GB ``rosbag.db3`` after convert; small GT/calib files stay in raw root."""
        del identity
        return (source.bag_path,)

    def discover(self) -> list[tuple[SequenceIdentity, Hilti2026Source]]:
        """Every sequence under ``root`` whose shared calibration and GT file are on disk (sorted)."""
        if not self.config.root.is_dir() or not all(path.is_file() for path in self._shared_files()):
            return []
        found: list[tuple[SequenceIdentity, Hilti2026Source]] = []
        for name, spec in sorted(SEQUENCES.items()):
            gt_path: Path = self.config.root / "groundtruth" / f"{name}.txt"
            if not gt_path.is_file():
                continue
            source: Hilti2026Source = Hilti2026Source(
                sequence=name,
                spec=spec,
                bag_path=self.config.root / spec.bag_rel_path,
                gt_path=gt_path,
            )
            found.append((SequenceIdentity(self.config.name, (name,)), source))
        return found

    def convert(self, identity: SequenceIdentity, source: Hilti2026Source, *, force: bool) -> Path:
        """Write pending layers (``base``, ``gt``, ``sensor_metadata``, ``cube``) with zero sidecars."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        if not pending:
            return targets[paths.BASE_LAYER]
        camchain: HiltiCamchain = read_camchain(self.config.root / IMUCAM_REL_PATH)
        imu_cal: ImuCalibration = read_imu_chain(self.config.root / IMU_REL_PATH)
        rs: RollingShutterConfig = read_rolling_shutter(self.config.root / RS_REL_PATH)
        conditions: dict[str, SequenceConditions] = read_sequence_conditions(self.config.root / SEQUENCES_MD_REL_PATH)
        seq_cond: SequenceConditions = conditions[source.sequence]
        masks: tuple[UInt8[ndarray, "h w"], UInt8[ndarray, "h w"]] = (
            read_static_mask(self.config.root / MASK_REL_PATHS[0], expected_wh=camchain.cam0.resolution, rotate_cw_quarter_turns=ROTATE_CW_QUARTER_TURNS),
            read_static_mask(self.config.root / MASK_REL_PATHS[1], expected_wh=camchain.cam1.resolution, rotate_cw_quarter_turns=ROTATE_CW_QUARTER_TURNS),
        )
        if paths.BASE_LAYER in pending and not source.bag_path.is_file():
            raise FileNotFoundError(
                f"{source.bag_path} is missing: run `dataforge-download hilti2026 --sequences {source.sequence}` first"
            )
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda rec: self.write_base(rec, identity, source, camchain, rs, seq_cond, masks),
            paths.SENSOR_METADATA_LAYER: lambda rec: self.write_sensor_metadata(rec, camchain, imu_cal),
            CUBE_LAYER: lambda rec: self.write_cube(rec, targets[paths.BASE_LAYER], masks),
        }
        if paths.GT_LAYER in pending:
            poses: GtTrajectory = read_tum_gt(source.gt_path, cam0_T_imu=camchain.cam0.cam_T_imu)
            writers[paths.GT_LAYER] = lambda rec: self.write_gt(rec, targets[paths.BASE_LAYER], poses)
        self.write_layers(identity, targets, pending, writers)
        return targets[paths.BASE_LAYER]

    def write_base(
        self,
        recording: rr.RecordingStream,
        identity: SequenceIdentity,
        source: Hilti2026Source,
        camchain: HiltiCamchain,
        rs: RollingShutterConfig,
        cond: SequenceConditions,
        masks: tuple[UInt8[ndarray, "h w"], UInt8[ndarray, "h w"]],
    ) -> None:
        """Write upright AV1 lens videos, rotated KB4 calibration, static masks, shifted IMU, and capture properties."""
        require_av1_nvenc(resolve_ffmpeg())
        frames: BagFrames = pair_bag_frames(source.bag_path)
        cameras: tuple[CalibratedCamera, CalibratedCamera] = camchain.calibrated_cameras(rotate_cw_quarter_turns=ROTATE_CW_QUARTER_TURNS)
        readout_s: float = rs.readout_s_for_rotation(ROTATE_CW_QUARTER_TURNS)
        fps: int = nominal_fps(frames.times_ns)
        frame_indices: Int64[ndarray, "n_pairs"] = np.arange(frames.times_ns.size, dtype=np.int64)

        rr.log("/", WORLD_UP_VIEW_COORDINATES[WORLD_UP], static=True, recording=recording)
        log_rig_node(recording, RIG, reference=RIG_REFERENCE, num_cameras=NUM_LENSES, name="insta360-one-rs-1inch", kind="ego")
        mask_annotation: rr.AnnotationContext = _static_mask_annotation()
        source_resolutions: list[str] = []

        with work_dir(f"{identity.recording_id}-") as work:
            for cam in cameras:
                idx: int = cam.index
                clip: Path = work / f"cam_{idx:02d}.mp4"
                with self.timer.stage("encode"):
                    encode_frames_to_mp4(
                        iter_bag_jpegs(source.bag_path, frames.row_ids[idx]),
                        clip,
                        source=FrameSource("jpeg"),
                        fps=fps,
                        gop=AV1_GOP,
                        cq=AV1_CQ,
                        rotate_cw_quarter_turns=ROTATE_CW_QUARTER_TURNS,
                    )
                log_camera_node(
                    recording,
                    RIG,
                    idx,
                    camera_parameters(cam, name=f"cam{idx}"),
                    name=f"cam{idx}",
                    kind="rgb",
                    image_plane_distance=IMAGE_PLANE_DISTANCE,
                    camera_model=cam.camera_model,
                    image_rotation_cw_deg=IMAGE_ROTATION_CW_DEG,
                )
                rr.log(schema.cam_path(RIG, idx), rr.AnyValues(rolling_shutter_readout_s=readout_s), static=True, recording=recording)
                source_resolutions.append(
                    log_camera_source(
                        recording,
                        RIG,
                        idx,
                        name=f"cam{idx}",
                        source_width=cam.resolution[0],
                        source_height=cam.resolution[1],
                        video_codec="av1",
                        cq=AV1_CQ,
                        gop=AV1_GOP,
                    )
                )
                log_video_stream(recording, clip, schema.video_path(RIG, idx), times_ns=frames.times_ns, frame_indices=frame_indices)
                mask_entity: str = f"{schema.pinhole_path(RIG, idx)}/{STATIC_MASK_NAME}"
                rr.log(mask_entity, mask_annotation, static=True, recording=recording)
                rr.log(mask_entity, rr.SegmentationImage(masks[idx]), static=True, recording=recording)

        gyro, accel = read_bag_imu(source.bag_path, offset_ns=camchain.mean_timeshift_ns)
        log_imu(recording, RIG, IMU, gyro=gyro, accel=accel, name="imu0")

        first_ns: int = int(frames.times_ns[0])
        self.timer.capture_s = (int(frames.times_ns[-1]) - first_ns) / 1e9
        writing.send_capture_properties(
            recording,
            identity,
            num_cameras=NUM_LENSES,
            num_frames=frames.times_ns.size,
            start_time_ns=first_ns,
            duration_s=self.timer.capture_s,
            clock_source="raw Insta360 camera clock (+10,000 s upstream offset), unshifted; IMU shifted by -mean(timeshift_cam_imu); frame_index: stereo pair",
            sequence=source.sequence,
            floor=source.spec.floor,
            capture_date=source.spec.capture_date,
            run=source.spec.run,
            early_release=source.sequence in EARLY_RELEASE_SEQUENCES,
            dynamic_init=cond.dynamic_init,
            low_light=cond.low_light,
            clutter=cond.clutter,
            aggressive_motion=cond.aggressive_motion,
            poor_texture=cond.poor_texture,
            unpaired_cam0=frames.unpaired[0],
            unpaired_cam1=frames.unpaired[1],
            source_resolution=source_resolutions,
            license=LICENSE,
            hf_revision=self.config.revision,
            github_revision=GITHUB_REVISION,
            eucm_cam0=list(camchain.eucm_cam0),
            eucm_cam1=list(camchain.eucm_cam1),
        )

    def write_gt(self, recording: rr.RecordingStream, base_rrd: Path, poses: GtTrajectory) -> None:
        """Log ``world_T_rig`` on ``rig_00``, path, per-frame trail, spans, and gravity world-up check."""
        frame_times_ns: Int64[ndarray, "n_pairs"] = read_frame_times(base_rrd, RIG, NUM_LENSES)
        accel: ImuChannel = _read_accel(base_rrd)
        measured: MeasuredUp = measured_world_up(poses.times_ns, poses.quaternions_xyzw, accel)
        if measured.axis != WORLD_UP or measured.fraction < WORLD_UP_MIN_FRACTION_OF_G:
            print(f"  warning: measured world_up {measured.axis} ({measured.fraction:.3f} g), expected {WORLD_UP} (>= {WORLD_UP_MIN_FRACTION_OF_G} g)")
        spans: list[tuple[int, int]] = gt_span_bounds(poses.times_ns)
        log_gt_path(recording, RIG, poses, frame_times_ns=frame_times_ns)
        recording.send_property(
            "gt",
            rr.AnyValues(
                num_poses=poses.times_ns.size,
                duration_s=poses.duration_s,
                num_sanitized=poses.num_sanitized,
                world_up=WORLD_UP,
                measured_world_up_axis=measured.axis,
                measured_world_up_fraction=measured.fraction,
                source="Hilti 2026 LiDAR-SLAM groundtruth/<seq>.txt (cam0->map rebased to imu_00 via cam0_T_imu)",
                eval_start_ns=EVAL_START_NS,
                num_spans=len(spans),
                span_start_ns=[int(poses.times_ns[start]) for start, _ in spans],
                span_stop_ns=[int(poses.times_ns[stop - 1]) for _, stop in spans],
                span_num_poses=[stop - start for start, stop in spans],
            ),
        )

    def write_sensor_metadata(self, recording: rr.RecordingStream, camchain: HiltiCamchain, imu_cal: ImuCalibration) -> None:
        """Log Allan-variance ``ImuCalibration``, applied ``ImuTimeShift``, and per-camera ``CameraImuTimeOffset``."""
        imu_entity: str = schema.imu_path(RIG, IMU)
        recording.log(
            imu_entity,
            imu_cal,
            ImuTimeShift(
                applied_ns=-camchain.mean_timeshift_ns,
                spread_ns=camchain.timeshift_spread_ns,
                source=f"{IMUCAM_REL_PATH}: mean timeshift_cam_imu of cam0, cam1 subtracted from raw IMU stamps",
            ),
            static=True,
        )
        for idx, offset_ns in enumerate(camchain.timeshifts_ns):
            recording.log(
                schema.cam_path(RIG, idx),
                CameraImuTimeOffset(offset_ns=offset_ns, reference=imu_entity, source=f"{IMUCAM_REL_PATH}#cam{idx}"),
                static=True,
            )

    def write_cube(
        self,
        recording: rr.RecordingStream,
        base_rrd: Path,
        masks: tuple[UInt8[ndarray, "h w"], UInt8[ndarray, "h w"]],
    ) -> None:
        """Build the 6-face upright cubemap (``cam_02..cam_07``) from ``base_rrd``'s KB4 lenses and videos."""
        lenses: insta360.LensCameras = insta360.cameras_from_recording(base_rrd)
        size: int = self.config.cube_face_size or cube.default_face_size(lenses.size[0])
        faces: list[cube.CubeFace] = cube.cube_faces(size)
        tables: list[cube.FaceTable] = [cube.face_table(face, lenses.cameras, lenses.lens1_from_lens0, lenses.size) for face in faces]
        source: BaseLensVideos = read_base_lens_videos(base_rrd)
        rig: insta360.FaceRig = insta360.FaceRig(source=source, lenses=lenses, size=size, faces=faces, tables=tables)
        indices: Int64[ndarray, " k"] = insta360.cube_indices(source.num_frames, self.config.cube_stride, None)
        recording.send_property(
            CUBE_LAYER,
            rr.AnyValues(
                face_size=rig.size,
                stride=self.config.cube_stride,
                framesets=indices.size,
                first_cam=FIRST_FACE_CAM,
                faces=[face.name for face in rig.faces],
                cq=self.config.cube_cq,
                gop=self.config.cube_gop,
            ),
        )
        insta360.log_face_cameras(recording, rig)
        device: torch.device = insta360.layer_device(self.config.cube_device)
        mask_annotation: rr.AnnotationContext = _static_mask_annotation()
        face_masks: UInt8[ndarray, "f n n"] = cube.MaskJoin(rig.tables, lenses.size, device).faces(masks[0], masks[1])
        for cam, face_mask in zip(FACE_CAMS, face_masks, strict=True):
            mask_entity: str = f"{schema.pinhole_path(RIG, cam)}/{STATIC_MASK_NAME}"
            rr.log(mask_entity, mask_annotation, static=True, recording=recording)
            rr.log(mask_entity, rr.SegmentationImage(face_mask), static=True, recording=recording)
        join = cube.CubeJoin(rig.tables, lenses.size, device)
        batch: int = max(1, insta360.LENS_BATCH_PIXELS // (lenses.size[0] * lenses.size[1]))
        pictures = lens_pictures(source, indices, device, batch=batch, threads=self.config.decode_threads)
        with self.timer.stage("cube:faces"):
            insta360.encode_and_log(
                recording,
                (join.faces(lens0, lens1) for lens0, lens1 in pictures),
                [schema.video_path(RIG, cam) for cam in FACE_CAMS],
                source.times_ns[indices],
                width=rig.size,
                height=rig.size,
                gop=self.config.cube_gop,
                cq=self.config.cube_cq,
                device=device,
            )

    def default_blueprint(self) -> rrb.Blueprint:
        """3D GT overview and chase view beside both upright fisheye lenses (with static masks) over IMU plots."""
        cube_cams: list[str] = [schema.cam_path(RIG, cam) for cam in FACE_CAMS]
        return blueprints.rig_blueprint(
            [blueprints.camera_view(f"cam{idx}", RIG, idx) for idx in range(NUM_LENSES)],
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            chase=blueprints.ChaseEye(WORLD_UP, CHASE_DISTANCE_M),
            plots=blueprints.imu_plots(RIG, IMU),
            overview_exclude=cube_cams,
            now_exclude=cube_cams,
        )

    def extra_blueprints(self) -> list[tuple[str, rrb.Blueprint]]:
        """Named ``cube`` layout showing the GT 3D scene beside all six upright cubemap faces."""
        lens_cams: list[str] = [schema.cam_path(RIG, cam) for cam in range(NUM_LENSES)]
        face_panes: list[rrb.Spatial2DView] = [
            blueprints.camera_view(name.removeprefix("cube6_"), RIG, cam, contents=[schema.video_path(RIG, cam)])
            for cam, (name, _) in zip(FACE_CAMS, cube.FACES, strict=True)
        ]
        return [
            (
                CUBE_LAYER,
                blueprints.rig_blueprint(
                    face_panes,
                    rig=RIG,
                    run_source=schema.GT_RUN_SOURCE,
                    chase=blueprints.ChaseEye(WORLD_UP, CHASE_DISTANCE_M),
                    plots=blueprints.imu_plots(RIG, IMU),
                    overview_exclude=lens_cams,
                    now_exclude=lens_cams,
                ),
            )
        ]

    def table_blueprint(self) -> rrb.Blueprint:
        """Preview card: 3D GT trail beside upright ``cam0`` video only (no mask tint, no other videos decoded)."""
        return blueprints.table_blueprint(
            NUM_LENSES + len(cube.FACES),
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            chase=blueprints.ChaseEye(WORLD_UP, CHASE_DISTANCE_M),
            front_pane=blueprints.camera_view("cam0", RIG, 0, contents=[schema.video_path(RIG, 0)]),
        )

    def table_fields(self) -> writing.TableFields:
        """Sequence, floor, length, stress flags, and GT span count on cards and table rows."""
        cards: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:sequence", "sequence"),
            writing.TableField("property:capture:floor", "floor"),
            writing.TableField("property:capture:duration_s", "duration_s"),
            writing.TableField("property:capture:dynamic_init", "dyn init"),
            writing.TableField("property:capture:low_light", "low light"),
        )
        table: tuple[writing.TableField, ...] = (
            *cards,
            writing.TableField("property:capture:aggressive_motion", "aggressive"),
            writing.TableField("property:capture:clutter", "clutter"),
            writing.TableField("property:capture:poor_texture", "poor tex"),
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:gt:num_poses", "gt poses"),
        )
        return writing.TableFields(cards=cards, table=table)
