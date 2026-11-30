"""The ASL (EuRoC) dataset format: one stereo pair, one IMU and a pose csv, converted into base, gt and sensor_metadata.

EuRoC MAV and TUM-VI ship each sequence as the same ``mav0/`` tree, written by ETH's ASL tools::

    mav0/cam0/data.csv, mav0/cam0/data/<ns>.png    the left camera's index and frames
    mav0/cam1/...                                  the right camera, hardware-synchronized with cam0 (same stamps)
    mav0/imu0/data.csv                             200 Hz gyro (rad/s) + accel (m/s^2)
    mav0/<gt>/data.csv                             world_T_imu0, quaternion w first

``dataforge.euroc`` decodes the csvs. What differs between the datasets is an ``AslLayout``: where the calibration is
and how it reads (TUM-VI's Kalibr ``dso/camchain.yaml``; EuRoC's ``cam<N>/sensor.yaml``), which csv is the ground truth,
the IMU noise model, the world's up axis and the follow view. One ``AslDataset`` converts every layout. Under the
recording id ``<dataset>__<sequence>`` (README#the-layer-rule) a sequence becomes:

* **base**: the stereo pair as one AV1 video per camera, ``rig_T_cam`` in the IMU frame; the 200 Hz IMU; the capture
  properties. Only frames both cameras took at the same stamp are kept: a frame only one camera has is dropped and
  counted in the properties (``unpaired_cam0``/``unpaired_cam1``), never matched to a neighbour.
* **gt**: the layout's pose csv, world_T_imu0, every sample, on ``rig_00``, plus its path and the root
  ``ViewCoordinates``; the layer's properties list the spans between gaps over 1 s.
* **sensor_metadata**: the layout's IMU noise model as simplecv's ``ImuCalibration`` on the IMU node, with
  ``applied_time_shift_ns`` 0: the camera and IMU stamps are on one clock, and nothing is shifted here.

Every stream keeps the dataset's own nanosecond stamps, unshifted, on ``video_time``. The derived layers read the
sequence's own small files in place, so they rebuild without the frames; no sidecar copy is kept: the converter never
deletes the raw tree.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Int64
from numpy import ndarray
from simplecv.imu_calibration import ImuCalibration

from dataforge import blueprints, paths, schema, transports, writing
from dataforge.basalt import CalibratedCamera, FollowFrame, camera_parameters
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig
from dataforge.euroc import (
    GT_VALUE_COLUMNS,
    IMU_VALUE_COLUMNS,
    CameraRow,
    TimestampedSamples,
    gt_trajectory,
    nominal_fps,
    read_camera_index,
    read_numeric_csv,
)
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import GtTrajectory, ImuChannel, log_camera_node, log_gt_path, log_imu, log_rig_node, log_video_stream
from dataforge.video_encoding import FrameSource, encode_frames_to_mp4, require_av1_nvenc, resolve_ffmpeg, work_dir
from dataforge.world_up import WORLD_UP_VIEW_COORDINATES, WorldUpAxis

RIG: int = 0
"""A sequence is one rig."""
IMU: int = 0
"""One IMU, ``imu0`` → ``imu_00``; the rig frame is its frame."""
RIG_REFERENCE: str = "imu_00"
"""Every extrinsic is stated against the IMU, so the rig frame is the IMU frame."""
NUM_CAMERAS: int = 2
"""One stereo pair, ``cam0`` (left) and ``cam1``."""
GT_GAP_NS: int = 1_000_000_000
"""A pause in the ground truth longer than this starts a new span. On TUM-VI it splits the exits from the motion-capture
room and also the in-room occlusions, which stay under 3.5 s: a span is a stretch without a gap over 1 s, not a visit
to the room. EuRoC's ground truth has one span (its largest gap is 5 ms)."""


@dataclass(frozen=True, slots=True)
class AslLayout:
    """What one ASL-format dataset states beyond the shared ``mav0/`` tree."""

    label: str
    """The rig's name on its node (``log_rig_node``)."""
    sequence_glob: str
    """Sequence directories under the config's root."""
    sequence_name: Callable[[Path], str]
    """A sequence directory → the identity's sequence part (the segment id's suffix)."""
    required_files: tuple[str, ...]
    """What makes a sequence directory convertible, relative to it."""
    read_cameras: Callable[[Path], tuple[CalibratedCamera, ...]]
    """A sequence directory → its two cameras, ``cam0`` first, posed in the IMU frame. Refuses (``ValueError``) a
    calibration it cannot read."""
    read_imu_calibration: Callable[[Path], ImuCalibration]
    """A sequence directory → the IMU noise model the sensor_metadata layer carries, its ``source`` naming the file."""
    gt_csv: str
    """The ground-truth csv, relative to the sequence: world_T_imu0, EuRoC's columns (position, quaternion w first)."""
    gt_source: str
    """The gt layer's ``source`` property."""
    world_up: WorldUpAxis
    """The ground truth world's up axis, measured: gravity read through the gt rotation."""
    follow: FollowFrame
    """Where the rig looks and which way is up, in the IMU frame (``basalt.follow_frame`` of the cameras)."""
    image_plane_distance: float
    """Frustum length in metres."""


@dataclass
class AslConfig(DataforgeDatasetConfig):
    """An ASL-format dataset: its layout and the local raw tree that holds its sequences."""

    layout: ClassVar[AslLayout]
    """What the dataset states beyond the shared tree."""
    _target: type = field(default_factory=lambda: AslDataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = field(default_factory=paths.raw_root)
    """The raw tree holding the sequence directories; only read."""


class AslDataset(DataforgeDataset[AslConfig, Path]):
    """Converts an ASL-format dataset's sequences into base, gt and sensor_metadata layers."""

    @property
    def layout(self) -> AslLayout:
        """The config's layout."""
        return self.config.layout

    def discover(self) -> list[tuple[SequenceIdentity, Path]]:
        """Every complete sequence directory under ``root``, sorted by name."""
        if not self.config.root.is_dir():
            return []
        return [
            (SequenceIdentity(self.config.name, (self.layout.sequence_name(sequence),)), sequence)
            for sequence in sorted(self.config.root.glob(self.layout.sequence_glob))
            if sequence.is_dir() and not transports.local_verify(sequence, required=self.layout.required_files)
        ]

    def download(self) -> None:
        """Verify the local tree: the sequences are fetched by hand and extracted under ``root``.

        Raises:
            FileNotFoundError: No complete sequence under ``root``.
        """
        sequences: list[tuple[SequenceIdentity, Path]] = self.discover()
        if not sequences:
            raise FileNotFoundError(f"{self.config.root} holds no {self.layout.sequence_glob} directory with {', '.join(self.layout.required_files)}")
        print(f"{self.config.name}: {len(sequences)} sequence(s) in {self.config.root}")

    def convert(self, identity: SequenceIdentity, source: Path, *, force: bool) -> Path:
        """Write whichever layers are missing, each from this sequence's own files.

        The calibration, the noise model, the stereo pairs and (when gt is pending) the ground truth are read and checked
        before the first layer is written, so a refused sequence leaves every published layer as it was, even under
        ``--force``. The pairs come from the camera indexes alone, so gt rebuilds without the frames.
        """
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        cameras: tuple[CalibratedCamera, ...] = self.layout.read_cameras(source)
        imu: ImuCalibration = self.layout.read_imu_calibration(source)
        mav0: Path = source / "mav0"
        stereo: StereoFrames = pair_stereo(
            read_camera_index((mav0 / "cam0/data.csv").read_bytes()), read_camera_index((mav0 / "cam1/data.csv").read_bytes())
        )
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BASE_LAYER: lambda recording: self.write_base(recording, identity, source, cameras, stereo),
            paths.SENSOR_METADATA_LAYER: lambda recording: write_sensor_metadata(recording, imu),
        }
        if paths.GT_LAYER in pending:
            poses: GtTrajectory = gt_trajectory(read_numeric_csv((source / self.layout.gt_csv).read_bytes(), num_values=GT_VALUE_COLUMNS))
            writers[paths.GT_LAYER] = lambda recording: self.write_gt(recording, poses, stereo.times_ns)
        self.write_layers(identity, targets, pending, writers)
        return targets[paths.BASE_LAYER]

    def write_base(
        self, recording: rr.RecordingStream, identity: SequenceIdentity, source: Path, cameras: tuple[CalibratedCamera, ...], stereo: StereoFrames
    ) -> None:
        """The sensor layer: both cameras' videos over their stereo pairs, the IMU, the capture properties."""
        require_av1_nvenc(resolve_ffmpeg())
        mav0: Path = source / "mav0"
        log_rig_node(recording, RIG, reference=RIG_REFERENCE, num_cameras=len(cameras), name=self.layout.label, kind="ego")
        frame_indices: Int64[ndarray, "n_pairs"] = np.arange(stereo.times_ns.size, dtype=np.int64)
        with work_dir(f"{identity.recording_id}-") as work:
            for camera in cameras:
                index: int = camera.index
                clip: Path = work / f"cam_{index:02d}.mp4"
                frames: Path = mav0 / f"cam{index}/data"
                with self.timer.stage("encode"):
                    encode_frames_to_mp4(
                        ((frames / name).read_bytes() for name in stereo.filenames[index]),
                        clip,
                        source=FrameSource("png"),
                        fps=nominal_fps(stereo.times_ns),
                    )
                log_camera_node(
                    recording,
                    RIG,
                    index,
                    camera_parameters(camera, name=f"cam{index}"),
                    name=f"cam{index}",
                    kind="grayscale",
                    image_plane_distance=self.layout.image_plane_distance,
                    camera_model=camera.camera_model,
                )
                log_video_stream(recording, clip, schema.video_path(RIG, index), times_ns=stereo.times_ns, frame_indices=frame_indices)
        inertial: TimestampedSamples = read_numeric_csv((mav0 / "imu0/data.csv").read_bytes(), num_values=IMU_VALUE_COLUMNS)
        if inertial.times_ns.size == 0:
            raise ValueError(f"{mav0 / 'imu0/data.csv'} has no data rows")
        log_imu(
            recording,
            RIG,
            IMU,
            gyro=ImuChannel(times_ns=inertial.times_ns, values_xyz=inertial.values[:, :3]),
            accel=ImuChannel(times_ns=inertial.times_ns, values_xyz=inertial.values[:, 3:6]),
            name="imu0",
        )
        first_ns: int = int(stereo.times_ns[0])
        self.timer.capture_s = (int(stereo.times_ns[-1]) - first_ns) / 1e9
        writing.send_capture_properties(
            recording,
            identity,
            num_cameras=len(cameras),
            num_frames=int(stereo.times_ns.size),
            start_time_ns=first_ns,
            duration_s=self.timer.capture_s,
            clock_source=f"the dataset's own cam<N>/imu0/{Path(self.layout.gt_csv).parent.name} nanosecond stamps, unshifted; "
            "frame_index: stereo pair number",
            sequence=source.name,
            unpaired_cam0=stereo.unpaired[0],
            unpaired_cam1=stereo.unpaired[1],
        )

    def write_gt(self, recording: rr.RecordingStream, poses: GtTrajectory, frame_times_ns: Int64[ndarray, "n_pairs"]) -> None:
        """The ground-truth layer: world_T_imu0 on the rig node, the path (its trail a row per stereo pair), the world axes,
        and the spans it covers."""
        spans: tuple[GtSpan, ...] = gt_spans(poses.times_ns)
        rr.log("/", WORLD_UP_VIEW_COORDINATES[self.layout.world_up], static=True, recording=recording)
        log_gt_path(recording, RIG, poses, frame_times_ns=frame_times_ns)
        recording.send_property(
            "gt",
            rr.AnyValues(
                num_poses=int(poses.times_ns.size),
                duration_s=poses.duration_s,
                num_sanitized=poses.num_sanitized,
                world_up=self.layout.world_up,
                source=self.layout.gt_source,
                num_spans=len(spans),
                span_start_ns=[span.start_ns for span in spans],
                span_stop_ns=[span.stop_ns for span in spans],
                span_num_poses=[span.num_poses for span in spans],
            ),
        )

    def default_blueprint(self) -> rrb.Blueprint:
        """The rig in 3D beside both cameras, over the IMU plots."""
        return blueprints.rig_blueprint(
            [blueprints.camera_view(f"cam{index}", RIG, index) for index in range(NUM_CAMERAS)],
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            eye_controls=blueprints.follow_eye_controls(self.layout.follow.forward, self.layout.follow.up),
            plots=blueprints.imu_plots(RIG, IMU),
        )

    def table_blueprint(self) -> rrb.Blueprint:
        """Preview card: the rig with no video beside ``cam0``."""
        return blueprints.table_blueprint(
            NUM_CAMERAS,
            rig=RIG,
            run_source=schema.GT_RUN_SOURCE,
            eye_controls=blueprints.follow_eye_controls(self.layout.follow.forward, self.layout.follow.up),
            front_pane=blueprints.camera_view("cam0", RIG, 0),
        )

    def table_fields(self) -> writing.TableFields:
        """Sequence, length and ground-truth coverage on every card and table row."""
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:sequence", "sequence"),
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:capture:duration_s", "duration_s"),
            writing.TableField("property:gt:num_spans", "gt spans"),
        )
        return writing.TableFields(cards=fields, table=fields)


def write_sensor_metadata(recording: rr.RecordingStream, imu: ImuCalibration) -> None:
    """The noise model on the IMU node, with the time shift the feed reads (0: one clock, nothing shifted)."""
    recording.log(
        schema.imu_path(RIG, IMU),
        imu,
        rr.AnyValues(applied_time_shift_ns=0, time_shift_source="camera and IMU stamps share one clock; no shift applied at conversion"),
        static=True,
    )


@dataclass(frozen=True, slots=True)
class StereoFrames:
    """The stereo pairs of one sequence: the frames both cameras took at the same stamp, and what was left over."""

    times_ns: Int64[ndarray, "n_pairs"]
    """Pair stamps on the dataset's own clock, ascending."""
    filenames: tuple[tuple[str, ...], tuple[str, ...]]
    """Each camera's PNG names under ``mav0/cam<N>/data/``, one per pair, in ``times_ns`` order."""
    unpaired: tuple[int, int]
    """Frames of cam0, cam1 whose stamp the other camera does not have; they are dropped."""


def pair_stereo(cam0: list[CameraRow], cam1: list[CameraRow]) -> StereoFrames:
    """Join the two cameras' indexes on the stamp.

    The cameras are hardware-synchronized and write identical stamps, so a frame is paired by exact stamp equality; a
    frame only one camera has (TUM-VI magistrale4's last cam0 frame; EuRoC V2_03_difficult's 415 extra cam1 frames) is
    dropped and counted, never matched to a neighbour.

    Raises:
        ValueError: A camera index is not strictly increasing, or no stamp is shared.
    """
    by_camera: list[dict[int, str]] = []
    for index, rows in enumerate((cam0, cam1)):
        stamps: Int64[ndarray, "n_rows"] = np.array([row.timestamp_ns for row in rows], dtype=np.int64)
        if stamps.size > 1 and not bool(np.all(np.diff(stamps) > 0)):
            raise ValueError(f"cam{index}/data.csv stamps are not strictly increasing")
        by_camera.append({row.timestamp_ns: row.filename for row in rows})
    shared: list[int] = sorted(by_camera[0].keys() & by_camera[1].keys())
    if not shared:
        raise ValueError("cam0 and cam1 share no stamp, so the sequence has no stereo pair")
    return StereoFrames(
        times_ns=np.array(shared, dtype=np.int64),
        filenames=(tuple(by_camera[0][stamp] for stamp in shared), tuple(by_camera[1][stamp] for stamp in shared)),
        unpaired=(len(by_camera[0]) - len(shared), len(by_camera[1]) - len(shared)),
    )


@dataclass(frozen=True, slots=True)
class GtSpan:
    """One stretch of the ground truth without a pause longer than ``GT_GAP_NS``."""

    start_ns: int
    """First sample's stamp."""
    stop_ns: int
    """Last sample's stamp."""
    num_poses: int
    """Samples in the span."""


def gt_spans(times_ns: Int64[ndarray, "n_poses"]) -> tuple[GtSpan, ...]:
    """Split the ground truth's stamps at every pause over ``GT_GAP_NS``."""
    if times_ns.size == 0:
        return ()
    breaks: Bool[ndarray, "n_gaps"] = np.diff(times_ns) > GT_GAP_NS
    starts: Int64[ndarray, "n_spans"] = np.concatenate([[0], np.flatnonzero(breaks) + 1]).astype(np.int64)
    stops: Int64[ndarray, "n_spans"] = np.concatenate([starts[1:], [times_ns.size]]).astype(np.int64)
    return tuple(
        GtSpan(start_ns=int(times_ns[start]), stop_ns=int(times_ns[stop - 1]), num_poses=int(stop - start))
        for start, stop in zip(starts, stops, strict=True)
    )
