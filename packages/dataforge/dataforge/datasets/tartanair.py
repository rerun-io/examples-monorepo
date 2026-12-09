"""TartanAir V2: one trajectory, three camera sets on the same motion, with exact ground truth and a noise-free IMU.

``download`` fetches the chosen trajectories' members out of the environment-wide zips on Hugging Face (one zip per
camera and one for the IMU, ``<Env>/Data_<easy|hard>/<archive>.zip``, each holding every trajectory) as parallel byte
ranges (``dataforge.hub_zip``), for the IMU and the cameras of ``--camera-set`` only; ``convert`` writes,
per trajectory, one recording for the ``--camera-set`` it is given, so the same motion runs with each camera model:

* ``pinhole``: ``lcam_front`` + ``rcam_front``, 640x640, f = 320 px, 0.25 m baseline (``brown_conrady``, all zero).
* ``fisheye``: ``lcam_fish`` + ``rcam_fish``, 1000x1000 equidistant over 195 deg: ``kannala_brandt`` with
  k1..k4 = 0 and fx = fy = W / FOV px per radian (TartanAir's ``LinearSphere``, r = theta * W / FOV).
* ``equirect``: ``lcam_equirect``, 2048x1024 full sphere, as ``equirectangular``: longitude = (u - cx) / fx,
  latitude = (v - cy) / fy, bearing (cos lat sin lon, sin lat, cos lat cos lon) in the camera's RDF frame, with
  fx = W / 2pi, fy = H / pi and one coefficient, lon_max = pi. The pixels are stored as the dataset ships them; the
  dataset's panorama centre looks LEFT and its front is at u = 3W/4, so the camera's ``rig_T_cam`` turns the camera
  -90 deg about rig +y (its optical axis is rig -x).

Pixel centres follow OpenCV: pixel index i covers [i - 0.5, i + 0.5], so the image centre is (W/2 - 0.5, H/2 - 0.5)
(the half-pixel offset was checked on pixels by matching patches between lcam_front, lcam_fish and lcam_equirect).

Axes. TartanAir states poses and the IMU in NED: world x north, y east, z down; body x forward, y right, z down, the
body being ``lcam_front``. Here:

* The **rig frame** is lcam_front's RDF optical frame (x right, y down, z forward), p_ned = R_NED_RDF p_rdf. The IMU is
  the rig's reference (``imu_00``, identity); every camera's ``rig_T_cam`` is a fixed rotation and the stereo offset.
* The **world** is TartanAir's NED world turned Z-up (x north, y west, z up): p_world = ZUP_R_NED p_ned.
* So world_T_rig = ZUP_R_NED . world_T_body_ned . R_NED_RDF, and gyro / accel_rig = R_NED_RDF^T gyro / accel_ned.
  The accelerometer is specific force (g = 9.8 m/s^2): at rest it reads 9.8 m/s^2 along rig up.

Clock: frame k is at k * 0.1 s and IMU sample j at j * 0.01 s on ``video_time``, from 0 (``capture:start_time_ns`` = 0).
The IMU is synthesised from a pose spline whose ends swing (|accel| up to 94 m/s^2), so ``IMU_TRIM`` samples are dropped
at each end and only frames with a remaining IMU sample at or before them and one strictly after them are kept. Ground truth is the pose file at the kept frames.
"""

from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar, Literal, Self, TypeAlias

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from huggingface_hub import HfFileSystem
from jaxtyping import Float64, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.imu_calibration import Gravity, ImuCalibration, ImuTimeShift
from simplecv.rerun_custom_types import CameraDistortion, PinholeWithDistortion

from dataforge import blueprints, paths, schema, writing
from dataforge.datasets.base import DataforgeDataset, FrameLimitedConfig, RemoteSequence
from dataforge.hub_zip import extract_hub_members
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import GtTrajectory, ImuChannel, log_camera_source, log_gt_path, log_imu, log_rig_node, log_video_stream
from dataforge.transports import FetchReport, hf_list_files, hf_zip
from dataforge.video_encoding import FrameSource, encode_frames_to_mp4, work_dir
from dataforge.world_up import WORLD_UP_VIEW_COORDINATES

HF_REPO: str = "theairlabcmu/tartanair2"
"""The Hub dataset; no login needed."""
HF_REVISION: str = "0d2d145e973832742a2aaa04b7d2ebffc8d82817"
"""The ``theairlabcmu/tartanair2`` revision COLMAP's TartanAir V2 benchmark pins."""
CameraSet: TypeAlias = Literal["pinhole", "fisheye", "equirect"]
"""``--camera-set``: which cameras one recording carries; also the catalog dataset (``dataforge-tartanair-<set>``)."""
RIG: int = 0
"""One rig per trajectory."""
FRAME_PERIOD_NS: int = 100_000_000
"""Images are 10 Hz."""
IMU_PERIOD_NS: int = 10_000_000
"""The IMU is 100 Hz."""
IMU_TRIM: int = 10
"""IMU samples dropped at each end: the spline's end transient."""
GRAVITY_MS2: float = 9.8
"""The gravity TartanAir synthesises its accelerometer with."""
VIDEO_CQ: int = 24
"""AV1 NVENC quality, the same for every set: higher quality than the port-wide 36, since the frames feed a tracker."""
VIDEO_GOP: int = 10
"""Keyframe interval in frames: one second at 10 Hz."""
R_NED_RDF: Float64[ndarray, "3 3"] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
"""p_ned = R_NED_RDF p_rdf: RDF right = NED y, down = NED z, forward = NED x."""
ZUP_R_NED: Float64[ndarray, "3 3"] = np.diag([1.0, -1.0, -1.0])
"""p_world = ZUP_R_NED p_ned: north stays x, east becomes -y, down becomes -z."""
DEFAULT_TRAJECTORIES: tuple[str, ...] = (
    "ArchVizTinyHouseDay/easy/P006",
    "ArchVizTinyHouseDay/hard/P003",
    "ArchVizTinyHouseDay/easy/P003",
    "OldTownSummer/easy/P000",
    "OldTownFall/hard/P001",
)
"""The subset: two ArchViz smoke trajectories, a 15 s ArchViz one for VIO start-up, two long outdoor ones."""


CHASE: blueprints.ChaseEye = blueprints.ChaseEye("+z", 8.0)
"""The chase eye of both blueprints: 8 m behind a drone's trail."""


@dataclass(frozen=True, slots=True)
class TartanCamera:
    """One TartanAir camera as it is logged: intrinsics, model string, pose in the rig."""

    name: str
    """TartanAir's camera name, also the node ``name``."""
    width: int
    """Image width, pixels."""
    height: int
    """Image height, pixels."""
    fx: float
    """Horizontal scale: pixels per unit of normalised x (pinhole), per radian (fisheye, equirect)."""
    fy: float
    """Vertical scale, as ``fx``."""
    cx: float
    """Principal point x, OpenCV pixel-centre convention."""
    cy: float
    """Principal point y."""
    model: str
    """``simplecv.components.DistortionModel`` string."""
    coefficients: tuple[float, ...]
    """``DistortionCoefficients`` in that model's order."""
    camera_model: str
    """The node's ``camera_model`` tag."""
    file_suffix: str
    """What follows ``<frame>_<name>`` in TartanAir's PNG names."""
    rig_R_cam: Float64[ndarray, "3 3"] = field(default_factory=lambda: np.eye(3))
    """Rotation of the camera in the rig frame."""
    rig_t_cam: Float64[ndarray, "3"] = field(default_factory=lambda: np.zeros(3))
    """Optical centre in the rig frame, metres."""


def stereo(left: TartanCamera) -> tuple[TartanCamera, TartanCamera]:
    """The left camera and its right twin, 0.25 m along rig +x (NED +y)."""
    return left, replace(left, name=left.name.replace("lcam", "rcam"), rig_t_cam=np.array([0.25, 0.0, 0.0]))


FISHEYE_SCALE: float = 1000 / math.radians(195.0)
"""LinearSphere: r = theta * W / FOV, about 293.8 px per radian."""
CAMERA_SETS: dict[CameraSet, tuple[TartanCamera, ...]] = {
    "pinhole": stereo(TartanCamera("lcam_front", 640, 640, 320.0, 320.0, 319.5, 319.5, "brown_conrady", (0.0,) * 14, "pinhole", "")),
    "fisheye": stereo(TartanCamera("lcam_fish", 1000, 1000, FISHEYE_SCALE, FISHEYE_SCALE, 499.5, 499.5, "kannala_brandt", (0.0,) * 8, "kb4", "_image")),
    "equirect": (
        TartanCamera(
            "lcam_equirect", 2048, 1024, 1024 / math.pi, 1024 / math.pi, 1023.5, 511.5, "equirectangular", (math.pi,), "equirectangular", "_image",
            rig_R_cam=np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        ),
    ),
}  # fmt: skip
"""Every camera set; the first camera of each is the left one, whose frame the rig shares in position."""


def rig_poses(poses_ned: Float64[ndarray, "n 7"]) -> tuple[Float64[ndarray, "n 3"], Float64[ndarray, "n 4"]]:
    """world_T_rig in the Z-up world from TartanAir rows ``x y z qx qy qz qw`` (world_T_body, NED).

    Returns:
        Translations and quaternions (scalar last).
    """
    world_R_body: Float64[ndarray, "n 3 3"] = Rotation.from_quat(poses_ned[:, 3:]).as_matrix()
    world_R_rig: Float64[ndarray, "n 3 3"] = ZUP_R_NED @ world_R_body @ R_NED_RDF
    return poses_ned[:, :3] @ ZUP_R_NED.T, Rotation.from_matrix(world_R_rig).as_quat()


def imu_in_rig(values_ned: Float64[ndarray, "n 3"]) -> Float64[ndarray, "n 3"]:
    """Body-frame NED vectors (gyro, specific force) in the RDF rig frame."""
    return values_ned @ R_NED_RDF


def aligned_window(num_frames: int, num_imu: int, frame_limit: int | None = None) -> tuple[Int64[ndarray, "k"], slice]:
    """Frames and IMU samples to keep: the IMU without its spline ends, and the frames that IMU covers.

    A frame is covered when a kept sample lies at or before it and another strictly after it: the estimator and the
    bootstrap integrate up to a frame only once a later sample has arrived.

    Args:
        num_frames: Frames of the trajectory, frame k at k * 0.1 s.
        num_imu: IMU samples, sample j at j * 0.01 s.
        frame_limit: Keep only this many frames, and the IMU up to the first sample after the last of them.

    Returns:
        Kept frame indices, and the slice of kept IMU samples.

    Raises:
        ValueError: If ``frame_limit`` is below 1, or the trimmed IMU covers no frame (an empty or too short
            ``pose_lcam_front.txt`` or ``imu_time.txt``).
    """
    if frame_limit is not None and frame_limit < 1:
        raise ValueError(f"--frame-limit {frame_limit} keeps no frame: give 1 or more")
    imu: slice = slice(IMU_TRIM, num_imu - IMU_TRIM)
    frames_ns: Int64[ndarray, "n"] = np.arange(num_frames, dtype=np.int64) * FRAME_PERIOD_NS
    frames: Int64[ndarray, "k"] = np.flatnonzero((frames_ns >= imu.start * IMU_PERIOD_NS) & (frames_ns < (imu.stop - 1) * IMU_PERIOD_NS))
    if not frames.size:
        raise ValueError(
            f"no frame of pose_lcam_front.txt ({num_frames} rows) lies inside the IMU span of imu_time.txt ({num_imu} rows, "
            f"{IMU_TRIM} trimmed at each end, one sample needed after the frame)"
        )
    if frame_limit is not None:
        frames = frames[:frame_limit]
        imu = slice(imu.start, int(frames[-1]) * FRAME_PERIOD_NS // IMU_PERIOD_NS + 2)
    return frames, imu


def read_imu(imu_dir: Path) -> tuple[Float64[ndarray, "m 3"], Float64[ndarray, "m 3"]]:
    """Gyro and specific force of one trajectory (body NED), one row per sample of ``imu_time.txt`` on the 0.01 s clock.

    Args:
        imu_dir: The trajectory's ``imu/`` directory: ``imu_time.txt``, ``gyro.txt`` and ``acc.txt``.

    Returns:
        ``gyro.txt`` and ``acc.txt`` rows.

    Raises:
        ValueError: If ``imu_time.txt`` is not j * 0.01 s, or ``gyro.txt`` or ``acc.txt`` does not hold one
            three-column row per sample of it.
    """
    imu_time_s: Float64[ndarray, "m"] = np.loadtxt(imu_dir / "imu_time.txt", ndmin=1)
    if not np.allclose(imu_time_s, np.arange(imu_time_s.size) * IMU_PERIOD_NS / 1e9, atol=1e-6):
        raise ValueError(f"{imu_dir / 'imu_time.txt'} is not j * 0.01 s")
    rows: list[Float64[ndarray, "m 3"]] = []
    for name in ("gyro.txt", "acc.txt"):
        values: Float64[ndarray, "r c"] = np.loadtxt(imu_dir / name, ndmin=2)
        if values.shape != (imu_time_s.size, 3):
            raise ValueError(f"{imu_dir / name} holds an array of shape {values.shape}, not one row of 3 per sample of imu_time.txt ({imu_time_s.size})")
        rows.append(values)
    return rows[0], rows[1]


@dataclass(frozen=True, slots=True)
class TrajectorySource:
    """One downloaded trajectory directory, ``<root>/<Env>/Data_<difficulty>/P0NN``."""

    directory: Path
    """Holds ``pose_lcam_front.txt``, ``imu/`` and one ``image_<camera>/`` per camera."""


@dataclass
class TartanAirConfig(FrameLimitedConfig):
    """TartanAir V2 trajectories (Hugging Face ``theairlabcmu/tartanair2``) as pinhole, fisheye or equirect rigs."""

    command: ClassVar[str] = "tartanair"
    """Registry key and CLI subcommand; ``--camera-set`` picks the catalog dataset."""

    _target: type = field(default_factory=lambda: TartanAirDataset)
    """Dataset class instantiated by ``setup()``."""
    camera_set: CameraSet = "fisheye"
    """Cameras the recordings carry; also the catalog dataset (``dataforge-tartanair-<set>``)."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "tartanair-v2")
    """Raw tree, ``<root>/<Env>/Data_<difficulty>/P0NN/``, as the zips name their members."""
    trajectories: tuple[str, ...] = DEFAULT_TRAJECTORIES
    """``<Env>/<easy|hard>/P0NN`` to download and convert."""

    @property
    def name(self) -> str:
        """Identity ``dataset`` part, and the catalog dataset after the ``dataforge-`` prefix: one per camera set, since one dataset holds one layout."""
        return f"{self.command}-{self.camera_set}"

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """The same three trajectories for every camera set: two of the smallest indoor ones and a long outdoor one."""
        return (
            "ArchVizTinyHouseDay_hard_P000",  # the default environment's smallest (0.42 GB of the six archives), the old smoke trajectory
            "ArchVizTinyHouseNight_hard_P001",  # the smallest of the release (0.33 GB): night lighting
            "OldTownFall_hard_P001",  # outdoor, long (4.0 GB), converted 2026-11-17
        )

    def with_sequences(self, sequences: tuple[str, ...]) -> Self:
        """Narrowed to ``sequences`` (``<Env>_<difficulty>_P0NN`` sequence keys), and ``trajectories`` to the same ones, so
        ``download`` fetches them and ``discover`` finds them."""
        return replace(self, sequences=sequences, trajectories=tuple("/".join(key.rsplit("_", 2)) for key in sequences))


def log_imu_metadata(recording: rr.RecordingStream) -> None:
    """The synthetic IMU's placeholder noise model, its zero time shift, and the gravity it was generated with."""
    recording.log(
        schema.imu_path(RIG, 0),
        ImuCalibration(
            gyro_noise_density=1.0e-4,
            accel_noise_density=1.0e-3,
            gyro_bias_random_walk=1.0e-5,
            accel_bias_random_walk=1.0e-4,
            rate_hz=1e9 / IMU_PERIOD_NS,
            source="synthetic placeholder: TartanAir's IMU is noise-free (spline of the GT poses); small values keep an estimator from over-trusting it",
        ),
        ImuTimeShift(applied_ns=0, source="none applied: frames and IMU are on one synthetic clock"),
        static=True,
    )
    recording.log(schema.WORLD, Gravity(magnitude_ms2=GRAVITY_MS2, source="TartanAir synthesised its IMU with this g"), static=True)


class TartanAirDataset(DataforgeDataset[TartanAirConfig, TrajectorySource]):
    """Range-extracts TartanAir V2 trajectories and converts them into base, gt and sensor_metadata layers for one camera set."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, paths.GT_LAYER, paths.SENSOR_METADATA_LAYER)

    final_per_raw = 0.05
    """One camera set's layers per byte of the archives ``download`` reads for that set (``imu`` and its cameras): fisheye
    0.051 (93 MB from 1.84 GB, the three smoke trajectories, 2026-12-07); the earlier 0.018 fisheye / 0.009 pinhole per byte of
    all six archives scale to about 0.046 / 0.05 with each set's share of them."""

    def __init__(self, config: TartanAirConfig) -> None:
        super().__init__(config)
        self.cameras: tuple[TartanCamera, ...] = CAMERA_SETS[config.camera_set]

    def trajectory_dir(self, trajectory: str) -> Path:
        """``<root>/<Env>/Data_<difficulty>/P0NN`` of ``<Env>/<difficulty>/P0NN``."""
        environment, difficulty, number = trajectory.split("/")
        return self.config.root / environment / f"Data_{difficulty}" / number

    def download(self) -> None:
        """Fetch this camera set's images, the IMU and the pose file of each trajectory; complete members are skipped.

        ``pose_lcam_front.txt`` ships in every left camera's zip, so every set's first zip carries it.
        """
        report: FetchReport = FetchReport()
        prefixes: defaultdict[str, list[str]] = defaultdict(list)  # "<Env>/Data_<difficulty>" -> its trajectories' member prefixes
        for trajectory in self.config.trajectories:
            prefix: str = f"{self.trajectory_dir(trajectory).relative_to(self.config.root).as_posix()}/"
            prefixes[prefix.rsplit("/", 2)[0]].append(prefix)
        for folder, chosen in prefixes.items():  # one read of each zip for every trajectory it holds
            extract_hub_members(HF_REPO, HF_REVISION, [f"{folder}/{archive}.zip" for archive in self.archives()], chosen, self.config.root, report)
        print(f"tartanair: {report.summary()}")

    def archives(self) -> tuple[str, ...]:
        """The zips ``download`` reads: ``imu`` and this set's ``image_<camera>``."""
        return ("imu", *(f"image_{camera.name}" for camera in self.cameras))

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every trajectory of the release (``<Env>_<difficulty>_P0NN``, grouped by environment), from one Hub listing and the
        central directory of each environment-difficulty's ``imu.zip``; nothing is extracted.

        ``size_bytes`` is an estimate: a trajectory's share of the archives ``download`` reads (``imu`` and this camera set's
        images) is its share of the uncompressed IMU bytes, which grow with its frame count. ``files`` is empty: the
        trajectory's members are extracted from archives every trajectory of the environment shares.
        """
        archives: set[str] = set(self.archives())
        zips: dict[str, int] = defaultdict(int)  # "<Env>/Data_<difficulty>" -> bytes of the archives download reads
        for file in hf_list_files(HF_REPO, HF_REVISION):
            folder, _, name = file.path.rpartition("/")
            if name.removesuffix(".zip") in archives:
                zips[folder] += file.size_bytes
        filesystem: HfFileSystem = HfFileSystem()

        def imu_bytes(folder: str) -> dict[str, int]:
            """Uncompressed IMU bytes per trajectory (``<Env>/Data_<difficulty>/P0NN``) in ``<folder>/imu.zip``."""
            shares: dict[str, int] = defaultdict(int)
            with hf_zip(filesystem, HF_REPO, HF_REVISION, f"{folder}/imu.zip") as zip_file:
                for info in zip_file.infolist():
                    shares["/".join(info.filename.split("/")[:3])] += info.file_size
            return shares

        with ThreadPoolExecutor(16) as pool:
            shares: list[dict[str, int]] = list(pool.map(imu_bytes, sorted(zips)))
        rows: list[RemoteSequence] = []
        for folder, trajectories in zip(sorted(zips), shares, strict=True):
            total: int = sum(trajectories.values())
            for trajectory, size in sorted(trajectories.items()):
                environment, difficulty, number = trajectory.split("/")
                key: str = f"{environment}_{difficulty.removeprefix('Data_')}_{number}"
                rows.append(RemoteSequence(key, round(zips[folder] * size / total), (), group=environment))
        return rows

    def raw_files(self, identity: SequenceIdentity, source: TrajectorySource) -> tuple[Path, ...]:
        """Every file under the trajectory's folder: the Hub serves it again, and download skips the members on disk. Without
        it a tier kept all its raw (the small tier of tartanair-fisheye is ~2 TB of zips for 100 GB of layers)."""
        return tuple(path for path in source.directory.rglob("*") if path.is_file())

    def discover(self) -> list[tuple[SequenceIdentity, TrajectorySource]]:
        """Every configured trajectory whose poses, IMU and this set's cameras are on disk."""
        found: list[tuple[SequenceIdentity, TrajectorySource]] = []
        for trajectory in self.config.trajectories:
            directory: Path = self.trajectory_dir(trajectory)
            needed: list[Path] = [directory / "pose_lcam_front.txt", directory / "imu" / "gyro.txt", *(directory / f"image_{c.name}" for c in self.cameras)]
            if all(path.exists() for path in needed):
                found.append((SequenceIdentity(self.config.name, (trajectory.replace("/", "_"),)), TrajectorySource(directory)))
        return found

    def convert(self, identity: SequenceIdentity, source: TrajectorySource, *, force: bool) -> Path:
        """Write the pending base, gt and sensor_metadata layers of one trajectory, after reading and checking its clocks."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        poses: Float64[ndarray, "n 7"] = np.loadtxt(source.directory / "pose_lcam_front.txt", ndmin=2)
        gyro_ned, accel_ned = read_imu(source.directory / "imu")
        frames, imu = aligned_window(poses.shape[0], len(gyro_ned), self.config.frame_limit)
        frames_ns: Int64[ndarray, "k"] = frames * FRAME_PERIOD_NS
        translations, quaternions = rig_poses(poses[frames])
        gt: GtTrajectory = GtTrajectory(frames_ns, translations, quaternions)
        self.write_layers(
            identity,
            targets,
            pending,
            {
                paths.BASE_LAYER: lambda recording: self.write_base(recording, identity, source, frames, imu, gyro_ned, accel_ned),
                paths.GT_LAYER: lambda recording: self.write_gt(recording, gt, frames_ns),
                paths.SENSOR_METADATA_LAYER: log_imu_metadata,
            },
        )
        return targets[paths.BASE_LAYER]

    def write_base(
        self,
        recording: rr.RecordingStream,
        identity: SequenceIdentity,
        source: TrajectorySource,
        frames: Int64[ndarray, "k"],
        imu: slice,
        gyro_ned: Float64[ndarray, "n_imu 3"],
        accel_ned: Float64[ndarray, "n_imu 3"],
    ) -> None:
        """Videos and calibration of this set's cameras, the IMU samples in the rig frame, the properties."""
        rr.log("/", WORLD_UP_VIEW_COORDINATES["+z"], static=True, recording=recording)
        log_rig_node(recording, RIG, reference="imu_00", num_cameras=len(self.cameras), name="tartanair", kind="ego")
        frames_ns: Int64[ndarray, "k"] = frames * FRAME_PERIOD_NS
        with work_dir(f"{identity.recording_id}-") as work:
            for index, camera in enumerate(self.cameras):
                images: list[Path] = [source.directory / f"image_{camera.name}" / f"{k:06d}_{camera.name}{camera.file_suffix}.png" for k in frames]
                clip: Path = work / f"cam_{index:02d}.mp4"
                with self.timer.stage("encode"):
                    encode_frames_to_mp4((path.read_bytes() for path in images), clip, source=FrameSource("png"), fps=10, gop=VIDEO_GOP, cq=VIDEO_CQ)
                node: str = schema.cam_path(RIG, index)
                rr.log(node, rr.AnyValues(name=camera.name, kind="rgb", camera_model=camera.camera_model), static=True, recording=recording)
                cam_R_rig: Float64[ndarray, "3 3"] = camera.rig_R_cam.T
                rr.log(
                    node,
                    rr.Transform3D(translation=-cam_R_rig @ camera.rig_t_cam, mat3x3=cam_R_rig, relation=rr.TransformRelation.ChildFromParent),
                    static=True,
                    recording=recording,
                )
                pinhole: rr.Pinhole = rr.Pinhole(
                    image_from_camera=[[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]],
                    width=camera.width,
                    height=camera.height,
                    camera_xyz=rr.ViewCoordinates.RDF,
                    image_plane_distance=0.1,
                )
                distortion: CameraDistortion = CameraDistortion(camera.model, np.array(camera.coefficients))
                rr.log(schema.pinhole_path(RIG, index), PinholeWithDistortion(pinhole, distortion), static=True, recording=recording)
                log_camera_source(
                    recording, RIG, index, name=camera.name, source_width=camera.width, source_height=camera.height, video_codec="av1", cq=VIDEO_CQ, gop=VIDEO_GOP
                )
                log_video_stream(recording, clip, schema.video_path(RIG, index), times_ns=frames_ns, frame_indices=frames)
        imu_ns: Int64[ndarray, "m"] = np.arange(imu.start, imu.stop, dtype=np.int64) * IMU_PERIOD_NS
        gyro: Float64[ndarray, "m 3"] = imu_in_rig(gyro_ned[imu])
        accel: Float64[ndarray, "m 3"] = imu_in_rig(accel_ned[imu])
        log_imu(recording, RIG, 0, gyro=ImuChannel(imu_ns, gyro), accel=ImuChannel(imu_ns, accel), name="imu")
        self.timer.capture_s = float(frames_ns[-1] - frames_ns[0]) / 1e9
        environment, difficulty, number = source.directory.parts[-3:]
        writing.send_capture_properties(
            recording,
            identity,
            num_cameras=len(self.cameras),
            num_frames=int(frames.size),
            start_time_ns=0,
            duration_s=self.timer.capture_s,
            clock_source="synthetic: frame k at k * 0.1 s, IMU sample j at j * 0.01 s; frame_index: TartanAir frame number",
            environment=environment,
            difficulty=difficulty.removeprefix("Data_"),
            trajectory=number,
            camera_set=self.config.camera_set,
            hf_revision=HF_REVISION,
        )

    def write_gt(self, recording: rr.RecordingStream, gt: GtTrajectory, frames_ns: Int64[ndarray, "k"]) -> None:
        """world_T_rig at every kept frame (exact, from ``pose_lcam_front.txt``), the path and its trail."""
        log_gt_path(recording, RIG, gt, frame_times_ns=frames_ns)
        recording.send_property(
            "gt",
            rr.AnyValues(
                num_poses=int(gt.times_ns.size),
                duration_s=gt.duration_s,
                trajectory_len_m=gt.length_m,
                world_up="+z",
                source="TartanAir pose_lcam_front.txt (rendered camera poses), NED world turned Z-up",
            ),
        )

    def default_blueprint(self) -> rrb.Blueprint:
        """Every camera beside the rig in 3D, over the IMU plots."""
        return blueprints.rig_blueprint(
            [blueprints.camera_view(camera.name, RIG, index, contents=[schema.video_path(RIG, index)]) for index, camera in enumerate(self.cameras)],
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            chase=CHASE,
            plots=blueprints.imu_plots(RIG, 0),
        )

    def table_blueprint(self) -> rrb.Blueprint:
        """Preview card: the rig beside the left camera."""
        return blueprints.table_blueprint(
            len(self.cameras),
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            chase=CHASE,
            front_pane=blueprints.camera_view(self.cameras[0].name, RIG, 0, contents=[schema.video_path(RIG, 0)]),
        )

    def table_fields(self) -> writing.TableFields:
        """Which trajectory, how long and how far, on every card and table row, ordered by environment."""
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:environment", "environment"),
            writing.TableField("property:capture:difficulty", "difficulty"),
            writing.TableField("property:capture:trajectory", "trajectory"),
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:capture:duration_s", "duration_s"),
            writing.TableField("property:gt:trajectory_len_m", "gt path m"),
        )
        return writing.TableFields(cards=fields, table=fields, sort_by="property:capture:environment")
