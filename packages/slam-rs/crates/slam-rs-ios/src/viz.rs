//! The replay as a Rerun recording served over gRPC inside the app, so the native viewer in the same process shows
//! the camera image with its tracks, the trajectory and the window's landmarks while the SLAM runs.

use crate::replay::FrameEvent;
use rerun::{RecordingStream, RecordingStreamBuilder};

/// Images are 300 KB each and the app holds them twice (in-app server and viewer): every sixth frame (10 Hz of 60 Hz
/// video) keeps a live run's growth near 3 MB/s until the viewer's memory limit recycles the oldest.
const IMAGE_EVERY: usize = 6;
/// The trajectory strip and the landmarks are re-sent whole, so only every tenth frame.
const MAP_EVERY: usize = 10;

/// Entity paths of the dataforge schema (`packages/dataforge/dataforge/schema.py`): rig 0, camera 0, IMU 0, one run per
/// pose source, so a live run lays out like an ARKitScenes segment (`arkitscenes_blueprint.py`).
pub mod paths {
    pub const TIMELINE: &str = "video_time";
    pub const WORLD: &str = "/world";
    pub const RIG: &str = "/world/rig_00";
    pub const CAMERA: &str = "/world/rig_00/cam_00";
    pub const PINHOLE: &str = "/world/rig_00/cam_00/pinhole";
    pub const IMAGE: &str = "/world/rig_00/cam_00/pinhole/image";
    pub const TRACKS: &str = "/world/rig_00/cam_00/pinhole/tracks";
    pub const GYRO: &str = "/world/rig_00/imu_00/gyro";
    pub const ACCEL: &str = "/world/rig_00/imu_00/accel";
    pub const SLAM_TRAJECTORY: &str = "/world/runs/slam_rs/trajectory";
    pub const SLAM_TRAIL: &str = "/world/runs/slam_rs/trail";
    pub const LANDMARKS: &str = "/world/runs/slam_rs/landmarks";
    pub const ARKIT_TRAJECTORY: &str = "/world/runs/arkit/trajectory";
    pub const ARKIT_TRAIL: &str = "/world/runs/arkit/trail";
    pub const READOUT: &str = "/stats/readout";
    pub const SUMMARY: &str = "/stats/summary";
    /// One scalar series under `/stats`.
    pub fn stat(name: &str) -> String {
        format!("/stats/{name}")
    }
}

const SLAM_COLOR: [u8; 3] = [80, 200, 255];
const ARKIT_COLOR: [u8; 3] = [255, 150, 40];

pub struct Viz {
    rec: RecordingStream,
    t0_ns: Option<i64>,
    trajectory: Vec<[f32; 3]>,
    /// The newest ARKit point drawn, where its next trail segment starts.
    arkit_last: Option<[f32; 3]>,
}

/// Camera 0 of a Basalt calibration: `(fx, fy, cx, cy)`, resolution, and imu_from_camera as `(t, q_xyzw)`.
pub struct CameraModel {
    pub focal: [f32; 2],
    pub center: [f32; 2],
    pub resolution: [f32; 2],
    pub imu_from_camera: ([f32; 3], [f32; 4]),
}

impl CameraModel {
    pub fn from_calib_json(text: &str) -> Result<Self, String> {
        let doc: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("calib: {e}"))?;
        let v = &doc["value0"];
        let k = &v["intrinsics"][0]["intrinsics"];
        let t = &v["T_imu_cam"][0];
        let r = &v["resolution"][0];
        let f = |x: &serde_json::Value| -> Result<f32, String> {
            x.as_f64()
                .map(|v| v as f32)
                .ok_or_else(|| "calib: camera 0 lacks a field the viewer needs".to_owned())
        };
        Ok(Self {
            focal: [f(&k["fx"])?, f(&k["fy"])?],
            center: [f(&k["cx"])?, f(&k["cy"])?],
            resolution: [f(&r[0])?, f(&r[1])?],
            imu_from_camera: (
                [f(&t["px"])?, f(&t["py"])?, f(&t["pz"])?],
                [f(&t["qx"])?, f(&t["qy"])?, f(&t["qz"])?, f(&t["qw"])?],
            ),
        })
    }
}

fn transform(t: [f32; 3], q_xyzw: [f32; 4]) -> rerun::Transform3D {
    rerun::Transform3D::from_translation_rotation(t, rerun::Quaternion::from_xyzw(q_xyzw))
}

impl Viz {
    /// Serve on `127.0.0.1:port` at once, so the viewer can connect while the clip still loads; the viewer opens
    /// `rerun+http://127.0.0.1:<port>/proxy`.
    pub fn serve(port: u16, name: &str) -> Result<Self, String> {
        let options = rerun::ServerOptions {
            // The server only buffers for a viewer that connects late; the viewer in the app connects at start.
            memory_limit: rerun::MemoryLimit::from_bytes(128_000_000),
            ..Default::default()
        };
        let rec = RecordingStreamBuilder::new("slam_rs_ipad")
            .recording_name(name)
            .serve_grpc_opts("127.0.0.1", port, options)
            .map_err(|e| format!("rerun serve: {e}"))?;
        Ok(Self {
            rec,
            t0_ns: None,
            trajectory: Vec::new(),
            arkit_last: None,
        })
    }

    /// One run as its own recording: streamed to the in-app server at `proxy_url` (so the viewer shows it) and saved
    /// to `rrd` for the desktop.
    pub fn for_run(proxy_url: &str, name: &str, rrd: &std::path::Path) -> Result<Self, String> {
        let uri = proxy_url.parse().map_err(|e| format!("rerun url {proxy_url}: {e}"))?;
        let file = rerun::sink::FileSink::new(rrd).map_err(|e| format!("rerun file {}: {e}", rrd.display()))?;
        let rec = RecordingStreamBuilder::new("slam_rs_ipad")
            .recording_id(name.to_owned())
            .recording_name(name)
            .set_sinks((rerun::sink::GrpcSink::new(uri), file))
            .map_err(|e| format!("rerun sinks: {e}"))?;
        Ok(Self {
            rec,
            t0_ns: None,
            trajectory: Vec::new(),
            arkit_last: None,
        })
    }

    /// The run's clock: seconds since the first sample, on the dataforge timeline.
    pub fn set_time(&mut self, t_ns: i64) {
        let t0 = *self.t0_ns.get_or_insert(t_ns);
        self.rec.set_duration_secs(paths::TIMELINE, (t_ns - t0) as f64 * 1e-9);
    }

    pub fn scalar(&self, path: &str, value: f64) {
        let _ = self.rec.log(path, &rerun::Scalars::single(value));
    }

    pub fn imu(&self, gyro: [f64; 3], accel: [f64; 3]) {
        let _ = self.rec.log(paths::GYRO, &rerun::Scalars::new(gyro));
        let _ = self.rec.log(paths::ACCEL, &rerun::Scalars::new(accel));
    }

    /// A markdown panel with the run's numbers.
    pub fn readout(&self, markdown: &str) {
        let _ = self
            .rec
            .log(paths::READOUT, &rerun::TextDocument::from_markdown(markdown.to_owned()));
    }

    /// ARKit's camera path, already mapped into the slam-rs world: the whole path, and the trail segment since the last
    /// call at the current time.
    pub fn arkit_trajectory(&mut self, points: &[[f32; 3]]) {
        let Some(&newest) = points.last() else { return };
        if points.len() >= 2 {
            let _ = self.rec.log(
                paths::ARKIT_TRAJECTORY,
                &rerun::LineStrips3D::new([points.to_vec()]).with_colors([ARKIT_COLOR]).with_labels(["ARKit"]),
            );
        }
        if let Some(previous) = self.arkit_last {
            let _ = self.rec.log(paths::ARKIT_TRAIL, &rerun::LineStrips3D::new([[previous, newest]]).with_colors([ARKIT_COLOR]));
        }
        self.arkit_last = Some(newest);
    }

    /// An estimator reset starts a new slam-rs world: the old paths no longer live in it.
    pub fn clear_trajectory(&mut self) {
        self.trajectory.clear();
        self.arkit_last = None;
        for path in [paths::SLAM_TRAJECTORY, paths::SLAM_TRAIL, paths::ARKIT_TRAJECTORY, paths::ARKIT_TRAIL] {
            let _ = self.rec.log(path, &rerun::Clear::flat());
        }
    }

    pub fn camera(&self, camera: &CameraModel) -> Result<(), String> {
        let fail = |e: rerun::RecordingStreamError| format!("rerun log: {e}");
        // slam-rs' world is gravity-aligned with +z up.
        self.rec
            .log_static(paths::WORLD, &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())
            .map_err(fail)?;
        let (t, q) = camera.imu_from_camera;
        self.rec
            .log_static(paths::CAMERA, &transform(t, q))
            .map_err(fail)?;
        self.rec
            .log_static(
                paths::PINHOLE,
                &rerun::Pinhole::new([
                    [camera.focal[0], 0.0, 0.0],
                    [0.0, camera.focal[1], 0.0],
                    [camera.center[0], camera.center[1], 1.0],
                ])
                .with_resolution(camera.resolution)
                .with_image_plane_distance(0.3),
            )
            .map_err(fail)
    }

    pub fn frame(&mut self, event: &FrameEvent<'_>) -> Result<(), String> {
        let fail = |e: rerun::RecordingStreamError| format!("rerun log: {e}");
        let t0 = *self.t0_ns.get_or_insert(event.t_ns);
        if let Some((t_pose, pose)) = event.world_from_rig {
            self.rec
                .set_duration_secs(paths::TIMELINE, (t_pose - t0) as f64 * 1e-9);
            let p = [pose[0] as f32, pose[1] as f32, pose[2] as f32];
            self.rec
                .log(
                    paths::RIG,
                    &transform(
                        p,
                        [
                            pose[3] as f32,
                            pose[4] as f32,
                            pose[5] as f32,
                            pose[6] as f32,
                        ],
                    ),
                )
                .map_err(fail)?;
            if let Some(&previous) = self.trajectory.last() {
                self.rec
                    .log(paths::SLAM_TRAIL, &rerun::LineStrips3D::new([[previous, p]]).with_colors([SLAM_COLOR]))
                    .map_err(fail)?;
            }
            self.trajectory.push(p);
        }
        self.rec
            .set_duration_secs(paths::TIMELINE, (event.t_ns - t0) as f64 * 1e-9);
        self.rec
            .log(paths::stat("track_ms"), &rerun::Scalars::single(event.track_ms))
            .map_err(fail)?;
        if event.index.is_multiple_of(IMAGE_EVERY) {
            let (w, h) = event.resolution;
            self.rec
                .log(
                    paths::IMAGE,
                    &rerun::Image::from_l8(event.gray.to_vec(), [w as u32, h as u32]),
                )
                .map_err(fail)?;
            let tracks = event
                .vio
                .frontend()
                .frame()
                .cameras
                .first()
                .map(|keypoints| {
                    (0..keypoints.ids.len())
                        .map(|slot| {
                            let warp: [f32; 6] = keypoints.transforms.coefficients(slot);
                            [warp[4], warp[5]]
                        })
                        .collect::<Vec<_>>()
                });
            if let Some(points) = tracks {
                self.rec
                    .log(
                        paths::TRACKS,
                        &rerun::Points2D::new(points)
                            .with_radii([2.5])
                            .with_colors([rerun::Color::from_rgb(255, 200, 0)]),
                    )
                    .map_err(fail)?;
            }
        }
        if event.index.is_multiple_of(MAP_EVERY) {
            if self.trajectory.len() >= 2 {
                self.rec
                    .log(
                        paths::SLAM_TRAJECTORY,
                        &rerun::LineStrips3D::new([self.trajectory.clone()])
                            .with_colors([SLAM_COLOR])
                            .with_labels(["slam-rs"]),
                    )
                    .map_err(fail)?;
            }
            let snapshot = event.vio.estimator().snapshot();
            let landmarks: Vec<[f32; 3]> = snapshot
                .landmarks
                .iter()
                .map(|l| [l.position_w.x, l.position_w.y, l.position_w.z])
                .collect();
            self.rec
                .log(
                    paths::LANDMARKS,
                    &rerun::Points3D::new(landmarks)
                        .with_radii([0.015])
                        .with_colors([rerun::Color::from_rgb(255, 120, 60)]),
                )
                .map_err(fail)?;
        }
        Ok(())
    }

    pub fn summary(&self, line: &str) {
        let _ = self
            .rec
            .log(paths::SUMMARY, &rerun::TextLog::new(line.to_owned()));
        let _ = self.rec.flush_blocking();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_camera_comes_from_camera_zero_of_the_calibration() {
        let text = r#"{"value0":{"T_imu_cam":[{"px":0.1,"py":0,"pz":0,"qx":0,"qy":0,"qz":0,"qw":1}],
            "intrinsics":[{"camera_type":"pinhole","intrinsics":{"fx":500,"fy":501,"cx":320,"cy":240}}],"resolution":[[640,480]]}}"#;
        let camera = CameraModel::from_calib_json(text).unwrap();
        assert_eq!(camera.focal, [500.0, 501.0]);
        assert_eq!(camera.center, [320.0, 240.0]);
        assert_eq!(camera.resolution, [640.0, 480.0]);
        assert_eq!(camera.imu_from_camera.0, [0.1, 0.0, 0.0]);
        assert!(CameraModel::from_calib_json(r#"{"value0":{}}"#).is_err());
    }
}
