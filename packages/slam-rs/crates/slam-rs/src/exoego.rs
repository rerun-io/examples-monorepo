//! Canonical `exoego:v2` entity paths, timelines, and (behind `rerun-log`) columnar sensor logging
//! shared across `slam-rs-ios`, `robocap-live`, and `robocap-recorder`.
//!
//! Visual colours live exclusively in [`crate::viz_colors`]. Mirrors `dataforge.schema` and
//! `slam_rs.blueprint` so Rust producers stay in lockstep with Python blueprints.

/// Primary elapsed-seconds timeline across all `exoego:v2` recordings (`dataforge.schema.TIMELINE`).
pub const TIMELINE: &str = "video_time";
/// Sequence timeline carrying frame indices (`dataforge.schema.FRAME_INDEX`).
pub const FRAME_INDEX: &str = "frame_index";

/// World root (`dataforge.schema.WORLD`).
pub const WORLD: &str = "/world";
/// Primary ego rig root (`/world/rig_00`).
pub const RIG: &str = "/world/rig_00";

/// Primary IMU node under [`RIG`].
pub const IMU: &str = "/world/rig_00/imu_00";
/// Primary IMU gyroscope scalars (`rad/s`).
pub const GYRO: &str = "/world/rig_00/imu_00/gyro";
/// Primary IMU accelerometer scalars (`m/s^2`).
pub const ACCEL: &str = "/world/rig_00/imu_00/accel";
/// Primary magnetometer node under [`RIG`].
pub const MAG: &str = "/world/rig_00/mag_00";
/// Primary magnetometer field scalars (`gauss`).
pub const MAG_FIELD: &str = "/world/rig_00/mag_00/field";

/// Canonical `slam-rs` run root under `/world/runs`.
pub const SLAM_RUN: &str = "/world/runs/slam_rs";
/// Per-step sliding trail logged by `slam-rs`.
pub const SLAM_TRAIL: &str = "/world/runs/slam_rs/trail";
/// Full accumulated trajectory logged by `slam-rs`.
pub const SLAM_TRAJECTORY: &str = "/world/runs/slam_rs/trajectory";
/// 3D map landmarks logged by `slam-rs`.
pub const SLAM_LANDMARKS: &str = "/world/runs/slam_rs/landmarks";
/// Device-pose comparison trail (e.g. ARKit).
pub const RIG_TRAIL: &str = "/world/runs/rig_00/trail";

/// `/world/rig_00/cam_NN`.
pub fn cam_path(camera: usize) -> String {
    format!("{RIG}/cam_{camera:02}")
}

/// `/world/rig_00/cam_NN/pinhole`.
pub fn pinhole_path(camera: usize) -> String {
    format!("{}/pinhole", cam_path(camera))
}

/// `/world/rig_00/cam_NN/pinhole/video`.
pub fn video_path(camera: usize) -> String {
    format!("{}/video", pinhole_path(camera))
}

/// `/world/rig_00/cam_NN/pinhole/image`.
pub fn image_path(camera: usize) -> String {
    format!("{}/image", pinhole_path(camera))
}

/// `/world/rig_00/cam_NN/pinhole/tracks`.
pub fn tracks_path(camera: usize) -> String {
    format!("{}/tracks", pinhole_path(camera))
}

/// Log a batch of 3-axis scalar samples (gyro, accel, magnetometer) on [`TIMELINE`] as one
/// columnar `Scalars` chunk (`values` must have length `times_ns.len() * 3`).
#[cfg(feature = "rerun-log")]
pub fn send_xyz_columns(
    rec: &rerun::RecordingStream,
    path: &str,
    times_ns: Vec<i64>,
    values: Vec<f64>,
) -> Result<(), String> {
    let n = times_ns.len();
    if n == 0 {
        return Ok(());
    }
    debug_assert_eq!(values.len(), n * 3);
    let columns = rerun::Scalars::new(values)
        .columns(std::iter::repeat_n(3, n))
        .map_err(|e| format!("rerun scalars columns: {e}"))?;
    rec.send_columns(
        path,
        [rerun::TimeColumn::new_duration_nanos(TIMELINE, times_ns)],
        columns,
    )
    .map_err(|e| format!("rerun send_columns {path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_camera_paths_follow_exoego_v2() {
        assert_eq!(cam_path(0), "/world/rig_00/cam_00");
        assert_eq!(pinhole_path(0), "/world/rig_00/cam_00/pinhole");
        assert_eq!(video_path(0), "/world/rig_00/cam_00/pinhole/video");
        assert_eq!(image_path(0), "/world/rig_00/cam_00/pinhole/image");
        assert_eq!(tracks_path(0), "/world/rig_00/cam_00/pinhole/tracks");
        assert_eq!(cam_path(5), "/world/rig_00/cam_05");
        assert_eq!(video_path(5), "/world/rig_00/cam_05/pinhole/video");
    }
}
