//! Live Rerun visualization for Catalog Streaming and local Replay runs, matching the `ipad-live` blueprint
//! entity layout so the exact same portrait/landscape blueprints work across Live and Catalog modes.

use crate::layers::{self, SLAM_COLOR, open_stream_with_sinks};
use nalgebra::Vector3;
use rerun::{RecordingStream, RecordingStreamBuilder, TimeColumn};
use slam_rs::Vio;
use slam_rs::calib::Calibration;
use slam_rs::replay::{ReplayVideoCodec, ReplayVideoTrack};
use slam_rs::viz_colors::{
    ColorImage, DIM_TRAJECTORY_RGB, IMAGE_PLANE_DISTANCE_M, KEYPOINT_RADIUS_UI_POINTS,
    LANDMARK_RADIUS_M, ObservationColors,
};
use std::path::Path;

/// Without a source `VideoStream`, every 2nd frame logs the raw luma `Image`, which keeps the 3D frustum
/// image responsive while staying well within iOS viewer memory.
const IMAGE_EVERY: usize = 2;
/// Trajectory strip and accumulated 3D map landmarks refresh every 10 frames.
const MAP_EVERY: usize = 10;
/// Cap accumulated map landmarks so long runs stay bounded in memory.
const MAX_MAP_LANDMARKS: usize = 8_000;

pub mod paths {
    pub use crate::layers::{
        ACCEL, CAMERA, GYRO, PINHOLE, RIG, SLAM_LANDMARKS as LANDMARKS, SLAM_TRAIL,
        SLAM_TRAJECTORY, TIMELINE, TRACKS, VIDEO, WORLD,
    };
    pub use slam_rs::exoego::IMAGE_0 as IMAGE;
    pub const READOUT: &str = "/stats/readout";
    pub const SUMMARY: &str = "/stats/summary";
    pub const TRACK_MS: &str = "/stats/track_ms";
}

fn to_rerun_codec(codec: ReplayVideoCodec) -> rerun::components::VideoCodec {
    match codec {
        ReplayVideoCodec::H264 => rerun::components::VideoCodec::H264,
        ReplayVideoCodec::H265 => rerun::components::VideoCodec::H265,
        ReplayVideoCodec::Av1 => rerun::components::VideoCodec::AV1,
    }
}

fn transform(t: [f32; 3], q_xyzw: [f32; 4]) -> rerun::Transform3D {
    rerun::Transform3D::from_translation_rotation(t, rerun::Quaternion::from_xyzw(q_xyzw))
}

pub struct CameraModel {
    pub focal: [f32; 2],
    pub center: [f32; 2],
    pub resolution: [f32; 2],
    pub imu_from_camera: ([f32; 3], [f32; 4]),
}

impl CameraModel {
    pub fn from_calibration(calib: &Calibration<f64>) -> Result<Self, String> {
        let cam = calib
            .intrinsics
            .first()
            .ok_or("calib: camera 0 lacks intrinsics")?;
        let params = cam.params();
        if params.len() < 4 {
            return Err("calib: camera 0 lacks [fx, fy, cx, cy]".into());
        }
        let &[w, h] = calib
            .resolution
            .first()
            .ok_or("calib: camera 0 lacks resolution")?;
        let t_i_c = calib
            .t_i_c
            .first()
            .ok_or("calib: camera 0 lacks T_imu_cam")?;
        let t = Vector3::from(t_i_c.translation);
        let q = t_i_c.rotation.quaternion();
        Ok(Self {
            focal: [params[0] as f32, params[1] as f32],
            center: [params[2] as f32, params[3] as f32],
            resolution: [w as f32, h as f32],
            imu_from_camera: (
                [t.x as f32, t.y as f32, t.z as f32],
                [q.i as f32, q.j as f32, q.k as f32, q.w as f32],
            ),
        })
    }
    /// Build the viewer camera model at native video resolution when forwarding a compressed
    /// [`ReplayVideoTrack`] (inverting the SLAM `downscale` applied in `CameraParts::from_catalog_statics`).
    pub fn from_calibration_for_video(
        calib: &Calibration<f64>,
        video: Option<&ReplayVideoTrack>,
    ) -> Result<Self, String> {
        let mut model = Self::from_calibration(calib)?;
        if let Some(track) = video {
            let d = track.downscale.max(1) as f32;
            if d > 1.0 {
                model.focal = [model.focal[0] * d, model.focal[1] * d];
                model.center = [
                    (model.center[0] + 0.5) * d - 0.5,
                    (model.center[1] + 0.5) * d - 0.5,
                ];
            }
            model.resolution = [
                track.resolution_wh[0] as f32,
                track.resolution_wh[1] as f32,
            ];
        }
        Ok(model)
    }
}

pub struct FrameEvent<'a> {
    pub index: usize,
    pub t_ns: i64,
    pub resolution: (usize, usize),
    pub gray: &'a [u8],
    pub track_ms: f64,
    pub world_from_rig: Option<(i64, [f64; 7])>,
    pub vio: &'a Vio<f32>,
}

pub struct Viz {
    rec: RecordingStream,
    t0_ns: Option<i64>,
    trajectory: Vec<[f32; 3]>,
    landmarks: std::collections::HashMap<u64, [f32; 3]>,
    obs_colors: ObservationColors,
    /// Whether the source `VideoStream` is forwarded on [`paths::VIDEO`] (else raw luma goes to [`paths::IMAGE`]).
    video: bool,
    /// Scale from SLAM luma coordinates to the pinhole/video pixel coordinates (the track's downscale).
    track_scale: f32,
}

impl Viz {
    /// Start the in-app gRPC proxy server on `127.0.0.1:<port>` with bounded history for iOS memory headroom.
    pub fn serve(port: u16, name: &str) -> Result<RecordingStream, String> {
        let server_options = rerun::ServerOptions {
            playback_behavior: rerun::PlaybackBehavior::OldestFirst,
            memory_limit: rerun::MemoryLimit::from_bytes(128 * 1024 * 1024),
            ..rerun::ServerOptions::default()
        };
        let rec = RecordingStreamBuilder::new(layers::DATASET)
            .recording_name(name)
            .serve_grpc_opts("127.0.0.1", port, server_options)
            .map_err(|e| format!("rerun serve :{port}: {e}"))?;
        eprintln!("SLAMIOS rerun gRPC server listening on 127.0.0.1:{port}");
        Ok(rec)
    }

    /// Open a recording stream for one catalog/replay run: in-app gRPC + optional external Rerun viewer + local `.rrd`.
    pub fn for_run(
        proxy_url: &str,
        external_url: Option<&str>,
        name: &str,
        rrd: &Path,
    ) -> Result<Self, String> {
        let rec = open_stream_with_sinks(
            layers::DATASET,
            name,
            name,
            Some(proxy_url),
            external_url,
            rrd,
            true,
        )?;
        Ok(Self {
            rec,
            t0_ns: None,
            trajectory: Vec::new(),
            landmarks: std::collections::HashMap::new(),
            obs_colors: ObservationColors::default(),
            video: false,
            track_scale: 1.0,
        })
    }

    /// Fix `t0_ns` up front so video, pose, and IMU streams share one non-negative timeline origin.
    pub fn set_t0(&mut self, t0_ns: i64) {
        self.t0_ns = Some(t0_ns);
    }

    /// Log the static camera and, when `video` is given, the `VideoStream` codec; later frames then put
    /// tracks in video pixel coordinates and skip the raw luma `Image`.
    pub fn camera(
        &mut self,
        camera: &CameraModel,
        video: Option<&ReplayVideoTrack>,
    ) -> Result<(), String> {
        self.video = video.is_some();
        self.track_scale = video.map_or(1.0, |v| v.downscale.max(1) as f32);
        let fail = |e: rerun::RecordingStreamError| format!("rerun log: {e}");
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
                .with_camera_xyz(rerun::components::ViewCoordinates::RDF)
                .with_image_plane_distance(IMAGE_PLANE_DISTANCE_M),
            )
            .map_err(fail)?;
        if let Some(track) = video {
            self.rec
                .log_static(paths::VIDEO, &rerun::VideoStream::new(to_rerun_codec(track.codec)))
                .map_err(fail)?;
        }
        self.rec
            .log_static(
                paths::GYRO,
                &rerun::SeriesLines::new().with_names(["gx", "gy", "gz"]),
            )
            .map_err(fail)?;
        self.rec
            .log_static(
                paths::ACCEL,
                &rerun::SeriesLines::new().with_names(["ax", "ay", "az"]),
            )
            .map_err(fail)
    }

    /// Forward one original compressed `VideoStream` sample at full frame rate on `paths::VIDEO`.
    pub fn video_sample(&mut self, t_ns: i64, sample: &[u8]) -> Result<(), String> {
        if sample.is_empty() {
            return Ok(());
        }
        let fail = |e: rerun::RecordingStreamError| format!("rerun log: {e}");
        let t0 = *self.t0_ns.get_or_insert(t_ns);
        self.rec.reset_time();
        self.rec
            .set_duration_secs(paths::TIMELINE, (t_ns - t0).max(0) as f64 * 1e-9);
        self.rec
            .log(
                paths::VIDEO,
                &rerun::VideoStream::update_fields().with_sample(sample.to_vec()),
            )
            .map_err(fail)
    }

    /// Log a slice of `(t_ns, gyro, accel)` IMU rows as two columnar chunks (preserving 100% of samples).
    pub fn imu_batch(&mut self, rows: &[(i64, [f64; 3], [f64; 3])]) {
        let Some(&(first_t, _, _)) = rows.first() else {
            return;
        };
        let t0 = *self.t0_ns.get_or_insert(first_t);
        let n = rows.len();
        let times: Vec<i64> = rows.iter().map(|&(t, _, _)| (t - t0).max(0)).collect();
        let mut gyros = Vec::with_capacity(n * 3);
        let mut accels = Vec::with_capacity(n * 3);
        for &(_, g, a) in rows {
            gyros.extend_from_slice(&g);
            accels.extend_from_slice(&a);
        }
        if let Ok(cols) = rerun::Scalars::new(gyros).columns(std::iter::repeat_n(3, n)) {
            let _ = self.rec.send_columns(
                paths::GYRO,
                [TimeColumn::new_duration_nanos(paths::TIMELINE, times.clone())],
                cols,
            );
        }
        if let Ok(cols) = rerun::Scalars::new(accels).columns(std::iter::repeat_n(3, n)) {
            let _ = self.rec.send_columns(
                paths::ACCEL,
                [TimeColumn::new_duration_nanos(paths::TIMELINE, times)],
                cols,
            );
        }
    }

    pub fn frame(&mut self, event: &FrameEvent<'_>) -> Result<(), String> {
        let fail = |e: rerun::RecordingStreamError| format!("rerun log: {e}");
        let t0 = *self.t0_ns.get_or_insert(event.t_ns);
        if let Some((t_pose, pose)) = event.world_from_rig {
            self.rec.reset_time();
            self.rec
                .set_duration_secs(paths::TIMELINE, (t_pose - t0).max(0) as f64 * 1e-9);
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
                    .log(
                        paths::SLAM_TRAIL,
                        &rerun::LineStrips3D::new([[previous, p]]).with_colors([SLAM_COLOR]),
                    )
                    .map_err(fail)?;
            }
            self.trajectory.push(p);
        }
        self.rec.reset_time();
        self.rec
            .set_duration_secs(paths::TIMELINE, (event.t_ns - t0).max(0) as f64 * 1e-9);
        self.rec
            .log(paths::TRACK_MS, &rerun::Scalars::single(event.track_ms))
            .map_err(fail)?;
        let (w, h) = event.resolution;
        let color_img = ColorImage::Gray8 {
            data: event.gray,
            stride: w,
            width: w,
            height: h,
        };
        let track_colors = event
            .vio
            .frontend()
            .frame()
            .cameras
            .first()
            .map(|kpts| self.obs_colors.observe_flow_camera(kpts, &color_img, [1.0, 1.0]));
        if !self.video && event.index.is_multiple_of(IMAGE_EVERY) {
            self.rec
                .log(
                    paths::IMAGE,
                    &rerun::Image::from_l8(event.gray.to_vec(), [w as u32, h as u32]),
                )
                .map_err(fail)?;
        }
        let scale = self.track_scale;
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
                        [(warp[4] + 0.5) * scale - 0.5, (warp[5] + 0.5) * scale - 0.5]
                    })
                    .collect::<Vec<_>>()
            });
        if let (Some(points), Some(colors)) = (tracks, track_colors) {
            self.rec
                .log(
                    paths::TRACKS,
                    &rerun::Points2D::new(points)
                        .with_radii([rerun::Radius::new_ui_points(KEYPOINT_RADIUS_UI_POINTS)])
                        .with_colors(colors),
                )
                .map_err(fail)?;
        }
        if event.index.is_multiple_of(MAP_EVERY) {
            if self.trajectory.len() >= 2 {
                self.rec
                    .log_static(
                        paths::SLAM_TRAJECTORY,
                        &rerun::LineStrips3D::new([self.trajectory.clone()])
                            .with_colors([DIM_TRAJECTORY_RGB]),
                    )
                    .map_err(fail)?;
            }
            let snapshot = event.vio.estimator().snapshot();
            for l in &snapshot.landmarks {
                if self.landmarks.len() < MAX_MAP_LANDMARKS || self.landmarks.contains_key(&l.id.0)
                {
                    self.landmarks
                        .insert(l.id.0, [l.position_w.x, l.position_w.y, l.position_w.z]);
                }
            }
            let mut landmarks = Vec::with_capacity(self.landmarks.len());
            let mut landmark_colors = Vec::with_capacity(self.landmarks.len());
            for (&id, &pos) in &self.landmarks {
                landmarks.push(pos);
                landmark_colors.push(self.obs_colors.color_of(id));
            }
            self.rec
                .log_static(
                    paths::LANDMARKS,
                    &rerun::Points3D::new(landmarks)
                        .with_radii([LANDMARK_RADIUS_M])
                        .with_colors(landmark_colors),
                )
                .map_err(fail)?;
        }
        Ok(())
    }

    pub fn final_trajectory(&self, rows: &[(i64, [f64; 7])]) {
        if rows.len() < 2 {
            return;
        }
        let points: Vec<[f32; 3]> = rows
            .iter()
            .map(|&(_, p)| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let _ = self.rec.log_static(
            paths::SLAM_TRAJECTORY,
            &rerun::LineStrips3D::new([points]).with_colors([DIM_TRAJECTORY_RGB]),
        );
    }

    pub fn readout(&self, markdown: &str) {
        let _ = self.rec.log(
            paths::READOUT,
            &rerun::TextDocument::from_markdown(markdown.to_owned()),
        );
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
    fn camera_model_reads_camera_zero() {
        let text = r#"{"value0":{"T_imu_cam":[{"px":0.1,"py":0,"pz":0,"qx":0,"qy":0,"qz":0,"qw":1}],
            "intrinsics":[{"camera_type":"pinhole","intrinsics":{"fx":500,"fy":501,"cx":320,"cy":240}}],
            "resolution":[[640,480]],"vignette":[],"calib_accel_bias":[0,0,0,0,0,0,0,0,0],
            "calib_gyro_bias":[0,0,0,0,0,0,0,0,0,0,0,0],"imu_update_rate":100.0,
            "gyro_noise_std":[0.01,0.01,0.01],"accel_noise_std":[0.01,0.01,0.01],
            "gyro_bias_std":[0.001,0.001,0.001],"accel_bias_std":[0.001,0.001,0.001],
            "cam_time_offset_ns":0}}"#;
        let calib = Calibration::from_json_str(text).unwrap();
        let camera = CameraModel::from_calibration(&calib).unwrap();
        assert_eq!(camera.focal, [500.0, 501.0]);
        assert_eq!(camera.center, [320.0, 240.0]);
        assert_eq!(camera.resolution, [640.0, 480.0]);
        assert_eq!(camera.imu_from_camera.0, [0.1, 0.0, 0.0]);
    }

    #[test]
    fn camera_model_rescales_for_downscaled_video_track() {
        // 1920x1440 downscaled 3x -> 640x480 with cx_slam = (959.5 + 0.5)/3 - 0.5 = 319.5.
        let text = r#"{"value0":{"T_imu_cam":[{"px":0,"py":0,"pz":0,"qx":0,"qy":0,"qz":0,"qw":1}],
            "intrinsics":[{"camera_type":"pinhole","intrinsics":{"fx":500,"fy":501,"cx":319.5,"cy":239.5}}],
            "resolution":[[640,480]],"vignette":[],"calib_accel_bias":[0,0,0,0,0,0,0,0,0],
            "calib_gyro_bias":[0,0,0,0,0,0,0,0,0,0,0,0],"imu_update_rate":100.0,
            "gyro_noise_std":[0.01,0.01,0.01],"accel_noise_std":[0.01,0.01,0.01],
            "gyro_bias_std":[0.001,0.001,0.001],"accel_bias_std":[0.001,0.001,0.001],
            "cam_time_offset_ns":0}}"#;
        let calib = Calibration::from_json_str(text).unwrap();
        let track = ReplayVideoTrack {
            codec: ReplayVideoCodec::H264,
            resolution_wh: [1920, 1440],
            downscale: 3,
            packets: Vec::new(),
        };
        let camera = CameraModel::from_calibration_for_video(&calib, Some(&track)).unwrap();
        assert_eq!(camera.focal, [1500.0, 1503.0]);
        assert_eq!(camera.center, [959.5, 719.5]);
        assert_eq!(camera.resolution, [1920.0, 1440.0]);
    }

    #[test]
    fn viz_writes_video_stream_without_raw_image_when_video_present() {
        let dir = std::env::temp_dir().join(format!("slam-ios-viz-video-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rrd_path = dir.join("run.rrd");
        let rec = open_stream_with_sinks(layers::DATASET, "unit", "unit", None, None, &rrd_path)
            .unwrap();
        let mut viz = Viz {
            rec,
            t0_ns: Some(1_000),
            trajectory: Vec::new(),
            landmarks: std::collections::HashMap::new(),
            obs_colors: ObservationColors::default(),
            video: false,
            track_scale: 1.0,
        };
        let text = r#"{"value0":{"T_imu_cam":[{"px":0,"py":0,"pz":0,"qx":0,"qy":0,"qz":0,"qw":1}],
            "intrinsics":[{"camera_type":"pinhole","intrinsics":{"fx":500,"fy":500,"cx":320,"cy":240}}],
            "resolution":[[640,480]],"vignette":[],"calib_accel_bias":[0,0,0,0,0,0,0,0,0],
            "calib_gyro_bias":[0,0,0,0,0,0,0,0,0,0,0,0],"imu_update_rate":100.0,
            "gyro_noise_std":[0.01,0.01,0.01],"accel_noise_std":[0.01,0.01,0.01],
            "gyro_bias_std":[0.001,0.001,0.001],"accel_bias_std":[0.001,0.001,0.001],
            "cam_time_offset_ns":0}}"#;
        let calib = Calibration::from_json_str(text).unwrap();
        let camera = CameraModel::from_calibration(&calib).unwrap();
        let track = ReplayVideoTrack {
            codec: ReplayVideoCodec::H264,
            resolution_wh: [640, 480],
            downscale: 1,
            packets: Vec::new(),
        };
        viz.camera(&camera, Some(&track)).unwrap();
        viz.video_sample(1_000, &[0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x65, 0x88])
            .unwrap();
        viz.video_sample(34_333_333, &[0, 0, 0, 1, 0x41, 0x9A])
            .unwrap();
        viz.summary("done");
        let decoder = re_log_encoding::Decoder::decode_eager(std::io::BufReader::new(
            std::fs::File::open(&rrd_path).unwrap(),
        ))
        .unwrap();
        let mut video_chunks = 0usize;
        let mut image_chunks = 0usize;
        for msg in decoder {
            if let re_log_msg::LogMsg::ArrowMsg(_, arrow_msg) = msg.unwrap() {
                let chunk = re_chunk::Chunk::from_arrow_msg(&arrow_msg).unwrap();
                let entity = chunk.entity_path().to_string();
                if entity == paths::VIDEO {
                    video_chunks += 1;
                } else if entity.ends_with("/image") {
                    image_chunks += 1;
                }
            }
        }
        assert!(video_chunks >= 2, "expected static codec + sample chunks on {}", paths::VIDEO);
        assert_eq!(image_chunks, 0, "must not log raw Image chunks when VideoStream is active");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
