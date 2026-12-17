//! Canonical `exoego:v2` entity paths, timelines, and SLAM colour palette shared across
//! `slam-rs-ios`, `robocap-live`, and `robocap-recorder`.
//!
//! Mirrors `dataforge.schema` and `slam_rs.blueprint` so Rust producers stay in lockstep with
//! Python blueprints without per-crate string or RGB duplication.

/// Primary elapsed-seconds timeline across all `exoego:v2` recordings (`dataforge.schema.TIMELINE`).
pub const TIMELINE: &str = "video_time";
/// Sequence timeline carrying frame indices (`dataforge.schema.FRAME_INDEX`).
pub const FRAME_INDEX: &str = "frame_index";

/// World root (`dataforge.schema.WORLD`).
pub const WORLD: &str = "/world";
/// Primary ego rig root (`/world/rig_00`).
pub const RIG: &str = "/world/rig_00";
/// Primary camera node under [`RIG`].
pub const CAMERA_0: &str = "/world/rig_00/cam_00";
/// Primary camera pinhole node under [`CAMERA_0`].
pub const PINHOLE_0: &str = "/world/rig_00/cam_00/pinhole";
/// Primary camera `VideoStream` under [`PINHOLE_0`].
pub const VIDEO_0: &str = "/world/rig_00/cam_00/pinhole/video";
/// Primary camera image node under [`PINHOLE_0`].
pub const IMAGE_0: &str = "/world/rig_00/cam_00/pinhole/image";
/// Primary camera 2D tracked keypoints under [`PINHOLE_0`].
pub const TRACKS_0: &str = "/world/rig_00/cam_00/pinhole/tracks";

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

/// Cyan-blue used for `slam-rs` trajectory and trail in `SlamViewer`.
pub const SLAM_COLOR: [u8; 3] = [80, 200, 255];
/// Amber-gold used for RoboCap live trajectory/trail (`robocap-live`, `robocap-recorder`).
pub const ROBOCAP_TRAJECTORY_COLOR: [u8; 3] = [255, 180, 40];
/// Orange used for side-by-side ARKit rig trail.
pub const ARKIT_COLOR: [u8; 3] = [255, 150, 40];
/// Yellow used for 2D tracked keypoints on camera panes.
pub const TRACKS_COLOR: [u8; 3] = [255, 210, 40];
/// Orange used for 3D landmarks when ARKit is off.
pub const LANDMARKS_COLOR: [u8; 3] = [255, 130, 50];
/// Yellow used for 3D landmarks when ARKit's orange trail is shown.
pub const LANDMARKS_WITH_ARKIT_COLOR: [u8; 3] = [255, 210, 70];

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_camera_zero_paths_match_constants() {
        assert_eq!(cam_path(0), CAMERA_0);
        assert_eq!(pinhole_path(0), PINHOLE_0);
        assert_eq!(video_path(0), VIDEO_0);
        assert_eq!(image_path(0), IMAGE_0);
        assert_eq!(cam_path(5), "/world/rig_00/cam_05");
        assert_eq!(video_path(5), "/world/rig_00/cam_05/pinhole/video");
    }
}
