"""RoboCap: 6-camera + 3-IMU capture rig → one exoego:v2 base-layer rrd per session.

Raw layout on disk (already local; ``download`` only verifies it):

    <root>/0factory-calibration-<device>/imus_cam_*_extrinsic/*-camchain-imucam.yaml
    <root>/<device>_session_<S>/video_dev<D>_session<S>_segment<G>_<camname>.mp4
    <root>/<device>_session_<S>/IMUWriter_dev<0|1|2>_session<S>_segment<G>.db

Sessions vs segments. The recorder rolls every stream to new files every
~10 minutes; a *segment* is that storage artifact, not a semantic unit (the
gap at a roll boundary is ~30 ms). The sequence unit is therefore the
**session**, and ``convert`` merges all of its segments into one recording —
a pure remux per segment, no re-encoding, joined on the shared device clock.
Each segment's video starts with its own IDR frame, so the viewer's decoder
resets cleanly at every boundary. Converted rrds span 16 MB to 22.7 GB. Both
``should_skip`` and mid-write failure are all-or-nothing at session granularity;
that tradeoff is accepted for v1 and should be revisited if resumability matters.

Clocks. Both sensors use boot-relative device timestamps, not Unix time.
Legacy ingestion applies a fixed temporal alignment approximation inherited
from Basalt, whose RoboCap loader (``src/io/dataset_io_robocap.cpp``) *adds*
``kCameraToImuOffsetNs`` to camera timestamps to land on the IMU clock. We pick
the **raw camera clock** for ``video_time`` — video times are
``comment_us * 1000 + pts_ns`` (the MP4 format-level ``comment`` tag is the
capture start on that device clock, in microseconds), and IMU sample times are
therefore ``t_imu_ns - offset``, where ``offset`` is the cap's own factory camera-to-IMU time shift: the mean Kalibr
``timeshift_cam_imu`` of the cameras slam-rs feeds (``TIME_SHIFT_CAMERAS``), from the cap's factory calibration folder
(``CAPS``). Every cap has its own: Cap A's mean is 15.2 ms, close to the legacy Basalt constant
(``CAMERA_TO_IMU_OFFSET_NS``, 14.9 ms); Cap B's is 1.2 ms, and the legacy constant gave Cap B's slam-rs runs a large yaw
drift (session 28, 2026-11-26). A serial missing from ``CAPS``, a missing calibration folder or a SLAM camera without a
time shift stops the conversion. One shift serves all four cameras because slam-rs matches them into framesets within
1 ms and gives a frameset one time; Cap A's per-camera factory shifts spread 6.7 ms, so the recording states the spread
(``ImuTimeShift.spread_ns``) and each camera's own shift. Nothing is resampled: raw
samples land at their native rate. ``video_time`` is deliberately a *duration*
timeline — retagging it as ``timestamp`` would render the boot clock as
1970-01-01T00:00:25. Segments recorded within one boot share the axis, which
is exactly what makes the merged session line up without any retiming.

Calibration is the factory Kalibr camchain (``dataforge.robocap_kalibr``).
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

import av
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float64, Int64
from numpy import ndarray
from serde import SerdeError, serde
from serde.yaml import from_yaml
from simplecv.camera_parameters import Fisheye62Parameters
from simplecv.imu_calibration import CameraImuTimeOffset, ImuCalibration, ImuTimeShift
from yaml import YAMLError

from dataforge import blueprints, paths, schema, transports, writing
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import ImuChannel, log_camera_node, log_imu, log_rig_node, log_video_stream
from dataforge.robocap_kalibr import (
    CAM_TO_CALIB_INFO,
    CAMERA_DISPLAY_ORDER,
    VIDEO_SUFFIX_TO_CAM_NAME,
    KalibrCamWithExtrinsic,
    kalibr_cam_to_fisheye62,
    load_kalibr_camchain_imucam,
)

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

GYRO_SCALE: float = 0.000266316
"""Raw gyro LSB → rad/s; measured in the basalt fork (``dataset_io_robocap.cpp``)."""
ACCEL_SCALE: float = 0.001197101
"""Raw accel LSB → m/s^2; measured in the basalt fork (``dataset_io_robocap.cpp``)."""
CAMERA_TO_IMU_OFFSET_NS: int = 14_902_432
"""Legacy Basalt correction (the median of Cap A's four SLAM-camera factory shifts) that every recording converted
before 2026-11-27 carries, whatever its cap; only the calibration backfill states it. Conversions use the cap's own
factory shift (``FactoryCalibration.mean_time_shift_ns``)."""
LEGACY_TIME_SHIFT_SOURCE: str = "DataForge legacy RoboCap ingestion; Basalt kCameraToImuOffsetNs; Cap A four-camera factory median, applied to every cap"
"""``ImuTimeShift.source`` of a recording whose IMU samples carry ``CAMERA_TO_IMU_OFFSET_NS``."""
TIME_SHIFT_CAMERAS: tuple[str, ...] = ("left_front", "right_front", "left", "right")
"""The cameras whose factory ``timeshift_cam_imu`` the IMU shift averages: the ones slam-rs's RoboCap rig feeds."""
FACTORY_TIME_SHIFT_SOURCE: str = f"DataForge RoboCap ingestion; mean factory Kalibr timeshift_cam_imu of {', '.join(TIME_SHIFT_CAMERAS)}"
"""``ImuTimeShift.source`` of a recording whose IMU samples carry the cap's ``FactoryCalibration.mean_time_shift_ns``."""
IMAGE_PLANE_DISTANCE: float = 0.025
"""Frustum length in metres."""
RIG: int = 0
"""RoboCap is one rig; the whole device is ``rig_00``."""
RIG_REFERENCE: str = "imu_00"
"""The rig frame *is* dev0's IMU frame: every camera's Kalibr extrinsic is a ``T_imu_cam``,
so the rig's reference sensor is the IMU node, not a camera."""
IMU_DEVICE: int = 0
"""v1 logs the middle IMU (``dev0``) only. TODO(dataforge): also emit dev1/dev2."""
MAG_DEVICE: int = 0
"""The cap's one magnetometer (``MAGWriter_dev3``), ``mag_00``. The live recorder logs its field; the converter does not read
the ``MAGWriter`` db yet."""
MAG_NAME: str = "dev3"
"""The vendor's name for that magnetometer (``MAGWriter_dev3``), logged as the node's name."""
RUN_SOURCE: str = schema.SLAM_RS_SOURCE
"""Pose run the chase eye tracks: the slam-rs catalog result layer's final, loop-closed poses."""
EXTRA_RUN_SOURCES: tuple[str, ...] = (schema.SLAM_RS_VIO_SOURCE,)
"""Further pose runs RoboCap sessions carry: the slam-rs catalog result layer writes its final
run and its raw causal VIO run, and both get the same dim path and trail window."""
SESSION_DIR_RE: re.Pattern[str] = re.compile(r"^(?P<device>[0-9a-f]+)_session_(?P<session>\d+)$")
"""Session directory names; the ``-old`` duplicates deliberately do not match."""
MESH_RELATIVE_PATH: str = "robocap-mesh/3DModel.glb"
"""Cap scan location under the corpus root; the mesh is optional (skipped when unreadable)."""
MESH_TRANSLATION: list[float] = [0.0, -0.15, 0.025]
"""Hand-tuned alignment of the Y-up photogrammetry scan into the dev0 IMU (rig) frame,
eyeballed, not a CAD extrinsic."""
MESH_MAT3X3: list[list[float]] = [
    [0.17364818, 0.0, 0.98480775],
    [-0.98480775, 0.0, 0.17364818],
    [0.0, -1.0, 0.0],
]
"""Rz(-80deg) @ Rx(-90deg), the rotation half of the same hand-tuned alignment."""


CHASE: blueprints.ChaseEye = blueprints.ChaseEye("+z", 3.0)
"""The chase eye of both blueprints: z up, 3 m behind the slam-rs trail."""


@dataclass(frozen=True, slots=True)
class Cap:
    """One RoboCap unit and its factory calibration."""

    name: str
    """What people call the cap ("Cap A")."""
    calibration_dir: str
    """Folder under the corpus root that holds the cap's factory Kalibr calibration."""
    calibration_date: str
    """Date on the factory Kalibr files (ISO)."""


CAPS: dict[str, Cap] = {
    "f408193e6447b3b0": Cap(name="Cap A", calibration_dir="0factory-calibration-f408193e6447b3b0", calibration_date="2026-03-02"),
    "fe6fede545c972fa": Cap(name="Cap B", calibration_dir="0factory-calibration-fe6fede545c972fa", calibration_date="2026-08-28"),
}
"""Every RoboCap the converter accepts, by serial (the ``<serial>_session_<S>`` folder prefix). More caps exist; each
joins once its factory calibration is on the corpus root."""


def cap(serial: str) -> Cap:
    """The registered cap with this serial.

    Raises:
        ValueError: If ``CAPS`` does not list the serial.
    """
    if serial not in CAPS:
        raise ValueError(f"unknown RoboCap serial {serial}: add it to CAPS in dataforge/datasets/robocap.py with its name and factory calibration folder")
    return CAPS[serial]


VIDEO_NAME_RE: re.Pattern[str] = re.compile(r"^video_dev(?P<device>\d+)_session(?P<session>\d+)_segment(?P<segment>\d+)_(?P<camname>[a-z-]+)$")
"""Per-camera MP4 stem, e.g. ``video_dev0_session1_segment1_right-eye``."""


@serde
@dataclass(frozen=True, slots=True)
class _KalibrImu:
    """Optional fields from the vendor's Kalibr IMU YAML."""

    gyroscope_noise_density: float | None = None
    """Continuous-time gyro noise density."""
    accelerometer_noise_density: float | None = None
    """Continuous-time accelerometer noise density."""
    gyroscope_random_walk: float | None = None
    """Gyro bias random walk."""
    accelerometer_random_walk: float | None = None
    """Accelerometer bias random walk."""
    update_rate: float | None = None
    """Nominal measurement frequency in Hz."""


@dataclass(frozen=True, slots=True)
class _FactoryCamera:
    """One camera's entry in its factory Kalibr camchain file."""

    path: Path
    index: int
    entry: KalibrCamWithExtrinsic


@dataclass(frozen=True, slots=True)
class FactoryCalibration:
    """One read of a cap's factory calibration folder, with its SLAM cameras' time shifts checked."""

    serial: str
    cap: Cap
    directory: Path
    cameras: dict[str, _FactoryCamera]
    """Every canonical camera with an entry in the folder's camchain files."""
    time_shifts_ns: dict[str, int]
    """Each ``TIME_SHIFT_CAMERAS`` camera's ``timeshift_cam_imu`` in nanoseconds (Kalibr: ``t_imu = t_cam + shift``)."""

    @property
    def mean_time_shift_ns(self) -> int:
        """The camera-to-IMU time shift a conversion subtracts from the IMU stamps."""
        return round(sum(self.time_shifts_ns.values()) / len(self.time_shifts_ns))

    @property
    def time_shift_spread_ns(self) -> int:
        """How far apart the SLAM cameras' factory shifts lie; the mean hides this much."""
        return max(self.time_shifts_ns.values()) - min(self.time_shifts_ns.values())

    def fisheye62(self) -> dict[str, Fisheye62Parameters]:
        """Camera geometry, keyed by canonical camera name."""
        return {name: kalibr_cam_to_fisheye62(camera.entry, name=name) for name, camera in self.cameras.items()}


@dataclass(frozen=True, slots=True)
class RobocapSource:
    """One session as discovery found it; ``convert`` needs nothing else from the tree."""

    session_dir: Path
    """``<root>/<device>_session_<S>`` directory holding the videos and IMU dbs."""
    device: str
    """Cap serial, the key into ``CAPS``."""
    session: int
    """Session number ``S`` (part of every filename in the directory)."""
    segments: tuple[int, ...]
    """Segment numbers present on disk, ascending; ``convert`` merges them all."""


@dataclass
class RobocapConfig(DataforgeDatasetConfig):
    """RoboCap capture-rig recordings (6 fisheye cameras, 3 IMUs, no labels)."""

    command: ClassVar[str] = "robocap"
    """Registry key and identity ``dataset`` part."""

    _target: type = field(default_factory=lambda: RobocapDataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = Path("/mnt/nas/ssd-8tb/datasets/dataforge-raw/robocap")
    """Corpus root holding ``<device>_session_<N>/`` and the factory calibration."""
    mesh_path: Path | None = None
    """Cap mesh glb; defaults to ``<root>/robocap-mesh/3DModel.glb`` when None."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Both caps (each has its own calibration and time shift), at their shortest sessions."""
        return (
            "f408193e6447b3b0/s00000065",  # Cap A, its smallest session
            "fe6fede545c972fa/s00000027",  # Cap B, its smallest session
        )


def read_imu_channel(database: sqlite3.Connection, table: str, scale: float, offset_ns: int) -> ImuChannel:
    """Read one raw IMU table and map it onto the camera clock.

    Args:
        database: Read-only connection to an ``IMUWriter_dev*.db``.
        table: ``gyro_data`` or ``acc_data``; columns are ``(id, imuid_, x, y, z, timestamp)``.
        scale: LSB scale factor (``GYRO_SCALE`` or ``ACCEL_SCALE``).
        offset_ns: Camera-to-IMU time shift subtracted from the IMU stamps (``FactoryCalibration.mean_time_shift_ns``).

    Returns:
        The channel's samples, sorted by time, on the ``video_time`` clock.
    """
    rows: list[tuple[int, int, int, int]] = database.execute(f"SELECT x, y, z, timestamp FROM {table} ORDER BY timestamp").fetchall()
    if not rows:
        return ImuChannel(times_ns=np.zeros(0, dtype=np.int64), values_xyz=np.zeros((0, 3), dtype=np.float64))
    raw: Int64[ndarray, "n_samples 4"] = np.asarray(rows, dtype=np.int64)
    times_ns: Int64[ndarray, "n_samples"] = raw[:, 3] - offset_ns
    values_xyz: Float64[ndarray, "n_samples 3"] = raw[:, :3].astype(np.float64) * scale
    return ImuChannel(times_ns=times_ns, values_xyz=values_xyz)


def read_imu_database(db_path: Path, offset_ns: int) -> tuple[ImuChannel, ImuChannel] | None:
    """Read ``(gyro, accel)`` from one IMU db, or ``None`` when the file is unusable.

    Some segments ship a malformed db (session_1's ``dev2``), which must not
    abort a conversion — the stream is simply absent from the recording.

    Args:
        db_path: Path to an ``IMUWriter_dev<N>_session<S>_segment<G>.db``.
        offset_ns: Camera-to-IMU time shift subtracted from the IMU stamps.

    Returns:
        The gyro and accel channels, or ``None`` if SQLite refused the file.
    """
    try:
        # contextlib.closing because sqlite3's own context manager only ends the
        # transaction; it leaves the connection (and its fd) open until GC.
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as database:
            gyro: ImuChannel = read_imu_channel(database, "gyro_data", GYRO_SCALE, offset_ns)
            accel: ImuChannel = read_imu_channel(database, "acc_data", ACCEL_SCALE, offset_ns)
    except BeartypeException:
        raise
    except sqlite3.DatabaseError as error:
        print(f"  warning: skipping IMU {db_path.name}: {error}")
        return None
    return gyro, accel


def video_epoch_ns(video_path: Path) -> int:
    """Start time of an MP4 on the device clock, from its format-level ``comment`` tag.

    RoboCap writes the capture start (boot-relative device clock, microseconds)
    into the container ``comment`` metadata; sample PTS are offsets from it.

    Args:
        video_path: Path to a RoboCap MP4.

    Returns:
        The capture start in nanoseconds on the camera clock.
    """
    with av.open(str(video_path)) as container:
        comment: str | None = container.metadata.get("comment")
        if comment is None:
            comment = next((stream.metadata.get("comment") for stream in container.streams.video if stream.metadata.get("comment")), None)
    if comment is None:
        raise ValueError(f"Missing absolute timestamp comment metadata in {video_path}")
    return int(comment) * 1_000


def build_blueprint(camera_names: list[str]) -> rrb.Blueprint:
    """Default layout: 3D rig + a grid of camera panes over gyro/accel/magnetometer plots.

    Mirrors basalt's ``basalt_vio_blueprint.py`` layout, on exoego:v2 paths.

    Args:
        camera_names: Full canonical camera labels in ``cam_00..cam_NN`` order;
            callers pass ``list(CAMERA_DISPLAY_ORDER)`` so panes stay stable.

    Returns:
        The blueprint embedded in every RoboCap base-layer rrd.
    """
    # TODO(dataforge): once dev1/dev2 are emitted, fan the plots out to one pane pair per IMU.
    return blueprints.rig_blueprint(
        [blueprints.camera_view(name, RIG, index) for index, name in enumerate(camera_names)],
        rig=RIG,
        run_source=RUN_SOURCE,
        extra_run_sources=EXTRA_RUN_SOURCES,
        chase=CHASE,
        plots=sensor_plots(),
    )


def sensor_plots() -> list[rrb.TimeSeriesView]:
    """The three sensor panes both layouts share: gyroscope and accelerometer of ``imu_00``, the field of ``mag_00``."""
    return [
        *(
            blueprints.sensor_plot(name, schema.imu_path(RIG, IMU_DEVICE), contents)
            for name, contents in (
                ("Gyroscope", schema.gyro_path(RIG, IMU_DEVICE)),
                ("Accelerometer", schema.accel_path(RIG, IMU_DEVICE)),
            )
        ),
        blueprints.sensor_plot("Magnetometer", schema.mag_path(RIG, MAG_DEVICE), schema.field_path(RIG, MAG_DEVICE)),
    ]


LIVE_APPLICATION_ID: str = "robocap"
"""The live recorder's application id: a blueprint applies only to recordings of the same application."""


class RobocapLayout(StrEnum):
    """Screen shapes the RoboCap layouts are made for. The live stream's default is ``DESKTOP`` (``build_blueprint``);
    a client that knows its screen (the live app, ``scripts/ios/LayoutVariant.swift``) opens the matching variant."""

    DESKTOP = "desktop"
    TABLET_LANDSCAPE = "tablet-landscape"
    TABLET_PORTRAIT = "tablet-portrait"
    PHONE_PORTRAIT = "phone-portrait"
    PHONE_LANDSCAPE = "phone-landscape"


def _now_without_videos(num_cameras: int) -> rrb.Spatial3DView:
    """The chase 3D view with the frustum videos left out: a small screen decodes only the camera panes it shows
    (measured on WebKit: ~180 -> ~70 decodes/s)."""
    return blueprints.now_view(
        CHASE,
        RUN_SOURCE,
        (RUN_SOURCE, *EXTRA_RUN_SOURCES),
        window_s=blueprints.NOW_TRAIL_S,
        colors={},
        exclude=[f"- {schema.video_path(RIG, index)}" for index in range(num_cameras)],
    )


def build_layout(camera_names: list[str], layout: RobocapLayout) -> rrb.Blueprint:
    """One RoboCap layout per screen shape, from the same entities and view builders as ``build_blueprint``.

    - desktop, tablet landscape: ``build_blueprint`` (3D column beside the camera grid, plots below).
    - tablet portrait: the chase 3D view over the camera grid, plots below.
    - phone portrait: the chase 3D view over the first camera; the other cameras and the plots are tabs below, one
      visible at a time.
    - phone landscape: the chase 3D view beside the first camera over those tabs.

    Args:
        camera_names: Full canonical camera labels in ``cam_00..cam_NN`` order (``list(CAMERA_DISPLAY_ORDER)``).
        layout: The screen shape.

    Returns:
        The blueprint for that screen; recordings and the live stream keep ``build_blueprint``.
    """
    if layout in (RobocapLayout.DESKTOP, RobocapLayout.TABLET_LANDSCAPE):
        return build_blueprint(camera_names)
    panes: list[rrb.Spatial2DView] = [blueprints.camera_view(name, RIG, index) for index, name in enumerate(camera_names)]
    now: rrb.Spatial3DView = _now_without_videos(len(camera_names))
    root: rrb.Container
    if layout is RobocapLayout.TABLET_PORTRAIT:
        root = rrb.Vertical(
            now,
            rrb.Grid(*panes, grid_columns=blueprints.CAMERA_GRID_COLUMNS, name="Synchronized cameras"),
            rrb.Horizontal(*sensor_plots()),
            row_shares=[3, 4, 1],
        )
    else:
        tabs: rrb.Tabs = rrb.Tabs(*panes[1:], *sensor_plots(), active_tab=0)
        if layout is RobocapLayout.PHONE_PORTRAIT:
            root = rrb.Vertical(now, panes[0], tabs, row_shares=[3, 3, 3])
        else:
            root = rrb.Horizontal(now, rrb.Vertical(panes[0], tabs), column_shares=[1, 1])
    return rrb.Blueprint(root, blueprints.time_panel(), collapse_panels=True)


def write_layouts(directory: Path) -> list[Path]:
    """Write every ``RobocapLayout`` as ``robocap-<layout>.rbl`` under the live recorder's application id.

    Args:
        directory: Destination directory (created); existing files are overwritten.

    Returns:
        The written files, in ``RobocapLayout`` order.
    """
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for layout in RobocapLayout:
        path: Path = directory / f"robocap-{layout}.rbl"
        build_layout(list(CAMERA_DISPLAY_ORDER), layout).save(LIVE_APPLICATION_ID, str(path))
        written.append(path)
    return written


def build_table_blueprint(camera_names: list[str]) -> rrb.Blueprint:
    """Segment-table preview card: follow-framed 3D (full trajectory, all frusta,
    NO video textures) beside the single front-stereo video pane.

    Every visible table row renders through this at once (ARKitScenes profiled
    ~15 cards saturating 12 cores when they decoded all).

    Args:
        camera_names: Full canonical camera labels in ``cam_00..cam_NN`` order.
    """
    return blueprints.table_blueprint(
        len(camera_names),
        rig=RIG,
        run_source=RUN_SOURCE,
        chase=CHASE,
        extra_run_sources=EXTRA_RUN_SOURCES,
        front_pane=blueprints.camera_view(CAMERA_DISPLAY_ORDER[0], RIG, 0),
    )


class RobocapDataset(DataforgeDataset[RobocapConfig, RobocapSource]):
    """Converts RoboCap sessions into exoego:v2 base-layer recordings."""

    final_per_raw: ClassVar[float] = 1.0
    """Measured 0.996 (2026-12-07): 7 sessions with their raw folders still on the corpus root (Cap A 63/64/65/67, Cap B
    27/28/29), 120.7 GB of raw session files against 120.2 GB of base + sensor_metadata in their ``timing/convert.jsonl``
    (``<root>/rrd-*`` runs of 2026-11-27..29 and ``dataforge-rrd/smoke/robocap``). Convert remuxes the videos and adds the IMU."""

    def default_blueprint(self) -> rrb.Blueprint:
        """Corpus-wide layout: every RoboCap rig has the same six cameras."""
        return build_blueprint(list(CAMERA_DISPLAY_ORDER))

    def table_blueprint(self) -> rrb.Blueprint:
        """Cheap preview card for the dataset's segment table."""
        return build_table_blueprint(list(CAMERA_DISPLAY_ORDER))

    # ── raw-tree discovery ────────────────────────────────────────────────
    def session_dirs(self) -> list[Path]:
        """Every ``<device>_session_<N>`` directory, ``-old`` duplicates excluded."""
        return sorted(path for path in self.config.root.glob("*_session_*") if path.is_dir() and SESSION_DIR_RE.match(path.name))

    def download(self) -> None:
        """Verify the local corpus; RoboCap has no upstream fetch."""
        missing: list[str] = transports.local_verify(self.config.root, required=["*_session_*", "0factory-calibration-*"])
        if missing:
            raise FileNotFoundError(f"RoboCap corpus at {self.config.root} is missing: {', '.join(missing)}")
        session_dirs: list[Path] = self.session_dirs()
        discovered: list[tuple[SequenceIdentity, RobocapSource]] = self.discover()
        num_segments: int = sum(len(source.segments) for _, source in discovered)
        print(
            f"robocap: {self.config.root} — {len(session_dirs)} session dirs, {len(discovered)} with videos "
            f"({num_segments} segments), calibration present"
        )
        discovered_dirs: set[Path] = {source.session_dir for _, source in discovered}
        video_less_session_dirs: list[Path] = sorted(set(session_dirs) - discovered_dirs)
        if video_less_session_dirs:
            print(f"  warning: session directories contain no videos: {', '.join(path.name for path in video_less_session_dirs)}")

    def remote_sequences(self) -> list[RemoteSequence]:
        """Every discovered session with the bytes of its folder; the corpus is local and nothing is deleted after convert."""
        return [
            # Group by cap: each cap has its own calibration and time shift, so a smoke run covers both.
            RemoteSequence(
                key=identity.sequence_key,
                size_bytes=sum(path.stat().st_size for path in source.session_dir.iterdir() if path.is_file()),
                files=(),
                group=source.device,
            )
            for identity, source in self.discover()
        ]

    def discover(self) -> list[tuple[SequenceIdentity, RobocapSource]]:
        """Pair every ``(device, session)`` on disk with its directory and the segments inside."""
        found: dict[tuple[str, int], tuple[Path, set[int]]] = {}
        for session_dir in self.session_dirs():
            match: re.Match[str] | None = SESSION_DIR_RE.match(session_dir.name)
            if match is None:
                continue
            device: str = match["device"]
            session: int = int(match["session"])
            for video_path in session_dir.glob(f"video_dev*_session{session}_segment*_*.mp4"):
                video_match: re.Match[str] | None = VIDEO_NAME_RE.match(video_path.stem)
                if video_match is not None:
                    found.setdefault((device, session), (session_dir, set()))[1].add(int(video_match["segment"]))
        return [
            (
                # Zero-padded so lexicographic ordering (catalog tables, file
                # listings) matches capture order for any conceivable corpus size.
                SequenceIdentity(dataset=self.config.name, parts=(device, f"s{session:08d}")),
                RobocapSource(session_dir=session_dir, device=device, session=session, segments=tuple(sorted(segments))),
            )
            for (device, session), (session_dir, segments) in sorted(found.items())
        ]

    def _videos(self, session_dir: Path, session: int, segment: int) -> dict[str, Path]:
        """Map canonical camera name → MP4 path, ordered by ``CAMERA_DISPLAY_ORDER``."""
        by_name: dict[str, Path] = {}
        for video_path in session_dir.glob(f"video_dev*_session{session}_segment{segment}_*.mp4"):
            match: re.Match[str] | None = VIDEO_NAME_RE.match(video_path.stem)
            if match is None:
                continue
            cam_name: str | None = VIDEO_SUFFIX_TO_CAM_NAME.get(match["camname"])
            if cam_name is not None:
                by_name[cam_name] = video_path
        return {name: by_name[name] for name in CAMERA_DISPLAY_ORDER if name in by_name}

    def factory_calibration(self, device: str) -> FactoryCalibration:
        """Read the cap's factory Kalibr calibration.

        Raises:
            ValueError: If ``CAPS`` does not list the serial, a camchain file is malformed, a camera's time shift is not
                finite, or a ``TIME_SHIFT_CAMERAS`` camera has none.
            FileNotFoundError: If the cap's calibration folder is not under the corpus root.
        """
        entry: Cap = cap(device)
        calib_dir: Path = self.config.root / entry.calibration_dir
        if not calib_dir.is_dir():
            raise FileNotFoundError(f"{entry.name} ({device}): factory calibration folder not found: {calib_dir}")
        camchains: dict[Path, dict[str, KalibrCamWithExtrinsic]] = {}
        cameras: dict[str, _FactoryCamera] = {}
        for cam_name, (calib_folder, cam_index) in CAM_TO_CALIB_INFO.items():
            imucam_files: list[Path] = sorted((calib_dir / calib_folder).glob("*-camchain-imucam.yaml"))
            if not imucam_files:
                continue
            path: Path = imucam_files[0]
            if path not in camchains:
                try:
                    camchains[path] = load_kalibr_camchain_imucam(path)
                except (SerdeError, YAMLError) as error:
                    raise ValueError(f"{path}: {error}") from error
            camchain_entry: KalibrCamWithExtrinsic | None = camchains[path].get(f"cam{cam_index}")
            if camchain_entry is None:
                continue
            if camchain_entry.timeshift_cam_imu is not None and not math.isfinite(camchain_entry.timeshift_cam_imu):
                raise ValueError(f"{path}#cam{cam_index}: timeshift_cam_imu must be finite")
            cameras[cam_name] = _FactoryCamera(path, cam_index, camchain_entry)
        time_shifts_ns: dict[str, int] = {}
        for name in TIME_SHIFT_CAMERAS:
            shift: float | None = cameras[name].entry.timeshift_cam_imu if name in cameras else None
            if shift is None:
                raise ValueError(f"{entry.name} ({device}): no factory timeshift_cam_imu for {name} in {calib_dir}")
            time_shifts_ns[name] = round(shift * 1e9)
        return FactoryCalibration(serial=device, cap=entry, directory=calib_dir, cameras=cameras, time_shifts_ns=time_shifts_ns)

    # ── conversion ────────────────────────────────────────────────────────
    def convert(self, identity: SequenceIdentity, source: RobocapSource, *, force: bool) -> Path:
        """Write one session's sensor_metadata layer and its base-layer rrd: every segment merged on the shared device clock.

        A stream that cannot be placed on the clock (a missing ``comment`` epoch
        tag, a defect in the corpus) degrades to a warning and a gap in that
        camera's stream — one bad file must not lose the rest of a session.
        """
        targets: dict[str, Path] = self.targets(identity, force=force)
        target: Path = targets[paths.BASE_LAYER]
        metadata_target: Path = targets[paths.SENSOR_METADATA_LAYER]
        if writing.should_skip(target, force=force):
            if not metadata_target.exists():
                # Which shift the base's IMU stamps carry is not known here: a legacy base carries CAMERA_TO_IMU_OFFSET_NS.
                print(
                    f"  warning: {target} has no sensor_metadata layer; reconvert it with --force, or run "
                    "dataforge-robocap-calibration for a legacy session"
                )
            print(f"skip {identity.sequence_key} → {target}")
            return target

        factory: FactoryCalibration = self.factory_calibration(source.device)
        cameras: dict[str, Fisheye62Parameters] = factory.fisheye62()
        # Every MP4's container comment is parsed before the recording opens: each
        # stream is retimed by its own epoch, and the earliest doubles as start_time_ns.
        segment_videos: dict[int, dict[str, Path]] = {}
        segment_epochs: dict[int, dict[str, int]] = {}
        for segment in source.segments:
            videos: dict[str, Path] = self._videos(source.session_dir, source.session, segment)
            epochs: dict[str, int] = {}
            for cam_name, video_path in videos.items():
                try:
                    epochs[cam_name] = video_epoch_ns(video_path)
                except ValueError as error:
                    print(f"  warning: segment {segment} {cam_name}: {error}; stream gap")
            segment_videos[segment] = videos
            segment_epochs[segment] = epochs
        camera_names: list[str] = [
            name for name in CAMERA_DISPLAY_ORDER if name in cameras and any(name in epochs for epochs in segment_epochs.values())
        ]
        if not camera_names:
            raise ValueError(
                f"no camera stream in {source.session_dir} carries a comment epoch tag "
                f"({len(cameras)} calibrated cameras, {len(source.segments)} segments scanned)"
            )
        segment_starts_ns: dict[int, int] = {segment: min(epochs.values()) for segment, epochs in segment_epochs.items() if epochs}
        ordered_segment_starts_ns: list[int] = [segment_starts_ns[segment] for segment in sorted(segment_starts_ns)]

        with writing.atomic_recording(
            target,
            recording_id=identity.recording_id,
            default_blueprint=self.default_blueprint(),
        ) as recording:
            # Deliberately NO ViewCoordinates at "/": the pose layer owns the root
            # ViewCoordinates (its world is gravity-aligned Z-up).
            self.log_scene(recording, {name: cameras[name] for name in camera_names})

            frames_per_camera: dict[str, int] = dict.fromkeys(camera_names, 0)
            for cam_name in camera_names:
                index: int = CAMERA_DISPLAY_ORDER.index(cam_name)
                for segment in source.segments:
                    if cam_name not in segment_epochs[segment]:
                        continue
                    frames_per_camera[cam_name] += log_video_stream(
                        recording,
                        segment_videos[segment][cam_name],
                        schema.video_path(RIG, index),
                        shift_ns=segment_epochs[segment][cam_name],
                    )

            self._log_imu(recording, source, factory.mean_time_shift_ns)

            # start_time_ns makes the device-clock origin queryable without scanning chunks
            # (e.g. for a consumer that wants a zero-based axis or cross-segment alignment).
            writing.send_capture_properties(
                recording,
                identity,
                num_cameras=len(camera_names),
                num_frames=max(frames_per_camera.values()),
                start_time_ns=min(segment_starts_ns.values()),
                num_segments=len(source.segments),
                num_timed_segments=len(segment_starts_ns),
                segment_starts_ns=ordered_segment_starts_ns,
            )
            # Last, inside the base's block: the metadata describes this base, so it is published only once the base is written.
            camera_entities: dict[str, str] = {name: schema.cam_path(RIG, CAMERA_DISPLAY_ORDER.index(name)) for name in camera_names}
            with self.layer_recording(identity, paths.SENSOR_METADATA_LAYER, metadata_target) as metadata:
                self.log_sensor_metadata(metadata, factory, camera_entities, applied_shift_ns=factory.mean_time_shift_ns, time_shift_source=FACTORY_TIME_SHIFT_SOURCE)

        print(f"done {identity.sequence_key} → {target} ({len(camera_names)} cameras, {len(source.segments)} segments, {max(frames_per_camera.values())} frames)")
        return target

    def log_scene(self, recording: rr.RecordingStream, cameras: dict[str, Fisheye62Parameters]) -> None:
        """Log the same calibrated rig, frusta and cap mesh for imported and live recordings."""
        log_rig_node(recording, RIG, reference=RIG_REFERENCE, num_cameras=len(cameras), name="robocap", kind="ego")
        self._log_mesh(recording)
        for name, camera in cameras.items():
            log_camera_node(recording, RIG, CAMERA_DISPLAY_ORDER.index(name), camera, name=name, kind="grayscale", image_plane_distance=IMAGE_PLANE_DISTANCE)

    def log_sensor_metadata(
        self, recording: rr.RecordingStream, factory: FactoryCalibration, camera_entities: dict[str, str], *, applied_shift_ns: int, time_shift_source: str
    ) -> None:
        """Log the cap, its factory calibration, and the camera-to-IMU time shift the recording's IMU samples carry.

        Camera paths come from ingestion or the existing catalog so backfills
        preserve the recording's camera numbering. No video or IMU samples are read.

        Args:
            recording: Destination recording stream.
            factory: The cap's factory calibration.
            camera_entities: Canonical camera name -> its camera node in this recording.
            applied_shift_ns: What the conversion subtracted from the IMU stamps: ``factory.mean_time_shift_ns``, or
                ``CAMERA_TO_IMU_OFFSET_NS`` for a recording converted before 2026-11-27.
            time_shift_source: ``FACTORY_TIME_SHIFT_SOURCE`` or ``LEGACY_TIME_SHIFT_SOURCE``, matching ``applied_shift_ns``.
        """
        recording.log(
            schema.rig_path(RIG),
            rr.AnyValues(
                cap_name=factory.cap.name,
                cap_serial=factory.serial,
                calibration_source=factory.cap.calibration_dir,
                calibration_date=factory.cap.calibration_date,
            ),
            static=True,
        )
        imu_entity: str = schema.imu_path(RIG, IMU_DEVICE)
        noise_path: Path = factory.directory / "imus_intrinsic/imu_mid_0.yaml"
        if noise_path.is_file():
            try:
                noise: _KalibrImu = from_yaml(_KalibrImu, noise_path.read_text())
            except (SerdeError, YAMLError) as error:
                raise ValueError(f"{noise_path}: {error}") from error
            recording.log(imu_entity, ImuCalibration(
                gyro_noise_density=noise.gyroscope_noise_density,
                accel_noise_density=noise.accelerometer_noise_density,
                gyro_bias_random_walk=noise.gyroscope_random_walk,
                accel_bias_random_walk=noise.accelerometer_random_walk,
                rate_hz=noise.update_rate,
                source=str(noise_path.relative_to(self.config.root)),
            ), static=True)
        recording.log(
            imu_entity, ImuTimeShift(applied_ns=-applied_shift_ns, source=time_shift_source, spread_ns=factory.time_shift_spread_ns), static=True
        )
        for name, entity in camera_entities.items():
            camera: _FactoryCamera | None = factory.cameras.get(name)
            if camera is None or camera.entry.timeshift_cam_imu is None:
                continue
            recording.log(entity, CameraImuTimeOffset(
                offset_ns=round(camera.entry.timeshift_cam_imu * 1e9),
                reference=imu_entity,
                source=f"{camera.path.relative_to(self.config.root)}#cam{camera.index}",
            ), static=True)

    def _log_mesh(self, recording: rr.RecordingStream) -> None:
        """Log the textured cap scan as a static child of the rig, if the asset is readable.

        The mesh makes the rig legible as a physical object (the pinholes attach to
        its brim) and rides any temporal ``world_T_rig`` a pose layer adds later.
        """
        mesh_path: Path = self.config.mesh_path if self.config.mesh_path is not None else self.config.root / MESH_RELATIVE_PATH
        if not os.access(mesh_path, os.R_OK):
            print(f"  warning: cap mesh not readable, skipping: {mesh_path}")
            return
        mesh_entity: str = f"{schema.rig_path(RIG)}/mesh"
        rr.log(mesh_entity, rr.Transform3D(translation=MESH_TRANSLATION, mat3x3=MESH_MAT3X3), static=True, recording=recording)
        rr.log(mesh_entity, rr.Asset3D(path=mesh_path), static=True, recording=recording)

    def _log_imu(self, recording: rr.RecordingStream, source: RobocapSource, offset_ns: int) -> None:
        """Log the dev0 IMU's raw gyro/accel samples columnar on ``video_time``.

        Segments' dbs concatenate directly: their timestamps are already on the
        shared device clock, so the merged channels stay sorted.
        """
        gyro_parts: list[ImuChannel] = []
        accel_parts: list[ImuChannel] = []
        for segment in source.segments:
            db_path: Path = source.session_dir / f"IMUWriter_dev{IMU_DEVICE}_session{source.session}_segment{segment}.db"
            if not db_path.is_file():
                print(f"  warning: no IMU database at {db_path}")
                continue
            channels: tuple[ImuChannel, ImuChannel] | None = read_imu_database(db_path, offset_ns)
            if channels is not None:
                gyro_parts.append(channels[0])
                accel_parts.append(channels[1])
        if not gyro_parts:
            return
        gyro: ImuChannel = ImuChannel(
            times_ns=np.concatenate([part.times_ns for part in gyro_parts]),
            values_xyz=np.concatenate([part.values_xyz for part in gyro_parts]),
        )
        accel: ImuChannel = ImuChannel(
            times_ns=np.concatenate([part.times_ns for part in accel_parts]),
            values_xyz=np.concatenate([part.values_xyz for part in accel_parts]),
        )
        log_imu(recording, RIG, IMU_DEVICE, gyro=gyro, accel=accel, name=f"dev{IMU_DEVICE}")
