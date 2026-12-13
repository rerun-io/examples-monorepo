"""A small synthetic ``exoego:v2`` segment that only the segment's own data can be read from.

Two 16x16 H.264 cameras whose frames sit 1 ms apart (so framesets are matched, not identical), the second with its
intrinsics per frame (schema section 6.2, so they are a median), an IMU whose gyro and accel are on different stamps (so
acceleration is interpolated), the typed IMU records, an IMU node with no transform (the rig's reference), and a capture
start time that ``video_time`` counts from. Nothing names a dataset.

Run as a script to serve it for the Rust catalog test::

    python tests/synthetic_segment.py <dir>   # prints the catalog URL, serves until interrupted
"""

import sys
import time
from pathlib import Path

import numpy as np
import rerun as rr
from simplecv.imu_calibration import ImuCalibration, ImuTimeShift
from simplecv.rerun_custom_types import CameraDistortion, DistortionCoefficientsBatch, DistortionModelBatch

SEGMENT_ID: str = "synthetic__two_cameras"
DATASET: str = "synthetic"
FRAMES: int = 30
FRAME_PERIOD_NS: int = 33_333_333
CAMERA_OFFSET_NS: int = 1_000_000
"""cam_01 lags cam_00 by this much: well inside half a frame period."""
IMU_PERIOD_NS: int = 5_000_000
ACCEL_OFFSET_NS: int = 2_500_000
CAPTURE_START_NS: int = 1_700_000_000_000_000_000
"""``video_time`` starts near zero, so it counts from this capture start."""
PER_FRAME_FX: tuple[float, ...] = (20.0, 21.0, 22.0)
"""cam_01's focal cycles through these frame by frame; its median is 21."""
PER_FRAME_K1: float = 0.01
"""cam_01's first distortion coefficient, the same on every frame."""
NOISE: tuple[float, float, float, float] = (1e-3, 2e-3, 3e-5, 4e-5)
BLACK_16: Path = Path(__file__).resolve().parents[2] / "kornia-staging/crates/kornia-staging-io/tests/data/black-16.h264"
"""One self-contained 16x16 IDR picture whose luma decodes to 16; every frame reuses it."""


def write_segment(path: Path) -> Path:
    """Write the segment's single layer to ``path`` and return it."""
    rec = rr.RecordingStream("slam-rs-synthetic", recording_id=SEGMENT_ID)
    rec.save(path)
    rec.send_property("capture", rr.AnyValues(start_time_ns=CAPTURE_START_NS))
    rig = "/world/rig_00"
    rec.log(rig, rr.AnyValues(schema_version="exoego:v2", reference="imu_00", num_cameras=2), static=True)
    sample: bytes = BLACK_16.read_bytes()
    for index, (name, x_m) in enumerate((("left", -0.05), ("right", 0.05))):
        camera = f"{rig}/cam_{index:02d}"
        rec.log(
            camera,
            rr.Transform3D(mat3x3=np.eye(3), translation=[x_m, 0.0, 0.0], relation=rr.TransformRelation.ChildFromParent),
            rr.AnyValues(name=name, kind="grayscale"),
            static=True,
        )
        times = np.arange(FRAMES, dtype=np.int64) * FRAME_PERIOD_NS + index * CAMERA_OFFSET_NS
        pinhole = f"{camera}/pinhole"
        if index == 0:
            rec.log(
                pinhole,
                rr.Pinhole(image_from_camera=[[20.0, 0.0, 7.5], [0.0, 20.0, 7.5], [0.0, 0.0, 1.0]], resolution=[16, 16]),
                CameraDistortion("brown_conrady", np.zeros(14)),
                static=True,
            )
        else:
            model = DistortionModelBatch("brown_conrady")
            rec.log(pinhole, [model.described(model.component_descriptor())], static=True)
            coefficients = np.zeros(14, dtype=np.float32)
            coefficients[0] = PER_FRAME_K1
            for frame, t_ns in enumerate(times):
                fx: float = PER_FRAME_FX[frame % len(PER_FRAME_FX)]
                batch = DistortionCoefficientsBatch(coefficients)
                rec.set_time("video_time", duration=int(t_ns) * 1e-9)
                rec.log(
                    pinhole,
                    rr.Pinhole(image_from_camera=[[fx, 0.0, 7.5], [0.0, fx, 7.5], [0.0, 0.0, 1.0]], resolution=[16, 16]),
                    [batch.described(batch.component_descriptor())],
                )
            rec.reset_time()
        video = f"{pinhole}/video"
        rec.log(video, rr.VideoStream(codec=rr.VideoCodec.H264), static=True)
        rec.send_columns(
            video,
            indexes=[rr.TimeColumn("video_time", duration=times * 1e-9)],
            columns=rr.VideoStream.columns(sample=[sample] * FRAMES, is_keyframe=[True] * FRAMES),
        )
    imu = f"{rig}/imu_00"
    rec.log(imu, ImuCalibration(*NOISE, rate_hz=200.0, source="synthetic"), ImuTimeShift(applied_ns=0, source="none applied"), static=True)
    span_ns: int = FRAMES * FRAME_PERIOD_NS + 50_000_000
    for channel, offset_ns, value in (("gyro", 0, 0.01), ("accel", ACCEL_OFFSET_NS, 9.81)):
        times = np.arange(-50_000_000 + offset_ns, span_ns, IMU_PERIOD_NS, dtype=np.int64)
        values = np.tile([0.0, 0.0, value], (len(times), 1)) + np.arange(len(times))[:, None] * 1e-4
        rec.send_columns(
            f"{imu}/{channel}",
            indexes=[rr.TimeColumn("video_time", duration=times * 1e-9)],
            columns=rr.Scalars.columns(scalars=values),
        )
    rec.flush()
    return path


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    write_segment(directory / "base.rrd")
    with rr.server.Server(datasets={DATASET: [str(directory / "base.rrd")]}) as server:
        print(server.url(), flush=True)
        while True:
            time.sleep(1)
