//! A live run saved as a dataforge `ipad-live` segment (5 layers: `base`, `video_wide`, `sensor_metadata`,
//! `trail`, `slam_rs`), streamed simultaneously to the in-app viewer, an optional external Rerun viewer, and disk.

use crate::orientation;
use nalgebra::{Isometry3, Matrix3, Rotation3, Translation3, UnitQuaternion, Vector3};
use rerun::external::arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use rerun::sink::LogSink;
use rerun::{RecordingStream, RecordingStreamBuilder, TimeColumn};
pub use slam_rs::exoego::{
    ACCEL, CAMERA_0 as CAMERA, FRAME_INDEX, GYRO, IMU, PINHOLE_0 as PINHOLE, RIG, RIG_TRAIL,
    SLAM_LANDMARKS, SLAM_RUN as RUN, SLAM_TRAIL, SLAM_TRAJECTORY, TIMELINE, TRACKS_0 as TRACKS,
    VIDEO_0 as VIDEO, WORLD,
};
use slam_rs::viz_colors::{
    ARKIT_TRAIL_RGB, DIM_TRAJECTORY_RGB, IMAGE_PLANE_DISTANCE_M, KEYPOINT_RADIUS_UI_POINTS,
    LANDMARK_RADIUS_M, SLAM_TRAIL_RGB,
};
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const DATASET: &str = "ipad-live";
pub const CONVERT_VERSION: &str = "1";
pub const SLAM_COLOR: [u8; 3] = SLAM_TRAIL_RGB;
const ARKIT_COLOR: [u8; 3] = ARKIT_TRAIL_RGB;
/// Batch 100 Hz IMU samples into 250 ms columnar chunks (25x fewer Rerun chunks than per-sample logging).
const IMU_BATCH_SIZE: usize = 25;

pub(crate) fn vec3_f32(v: Vector3<f64>) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

pub fn recording_id(sequence: &str) -> String {
    format!("{DATASET}__{sequence}")
}

/// ARKit's world is y-up; dataforge worlds are z-up (+90 deg about x).
pub fn zup_from_arkit_world() -> Rotation3<f64> {
    Rotation3::from_axis_angle(&Vector3::x_axis(), std::f64::consts::FRAC_PI_2)
}

/// `world_T_cam` (z-up world, OpenCV camera axes) from ARKit's column-major `world_from_camera` (x right, y up, z back).
pub fn arkit_world_t_rig(m: &[f32; 16]) -> (Vector3<f64>, UnitQuaternion<f64>) {
    let r_arkit = Matrix3::new(
        f64::from(m[0]),
        f64::from(m[4]),
        f64::from(m[8]),
        f64::from(m[1]),
        f64::from(m[5]),
        f64::from(m[9]),
        f64::from(m[2]),
        f64::from(m[6]),
        f64::from(m[10]),
    );
    let t_arkit = Vector3::new(f64::from(m[12]), f64::from(m[13]), f64::from(m[14]));
    let flip = Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0));
    let zup = zup_from_arkit_world();
    let r = zup.matrix() * r_arkit * flip;
    let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
    (zup * t_arkit, rotation)
}

fn strings(values: &[&str]) -> ArrayRef {
    Arc::new(StringArray::from(values.to_vec()))
}

fn floats(values: &[f64]) -> ArrayRef {
    Arc::new(Float64Array::from(values.to_vec()))
}

fn ints(values: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn transform(t: [f64; 3], q: &UnitQuaternion<f64>) -> rerun::Transform3D {
    rerun::Transform3D::from_translation_rotation(
        [t[0] as f32, t[1] as f32, t[2] as f32],
        rerun::Quaternion::from_xyzw([q.i as f32, q.j as f32, q.k as f32, q.w as f32]),
    )
}

#[cfg(target_vendor = "apple")]
fn device_model() -> String {
    let mut size: libc::size_t = 0;
    // SAFETY: querying sysctl buffer length with null output pointer writes only to `size`.
    if unsafe {
        libc::sysctlbyname(
            c"hw.machine".as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    } == 0
        && size > 1
    {
        let mut buf = vec![0u8; size];
        // SAFETY: `buf` has length `size` as returned by the prior `sysctlbyname` probe.
        if unsafe {
            libc::sysctlbyname(
                c"hw.machine".as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        } == 0
        {
            if let Some(nul) = buf.iter().position(|&b| b == 0) {
                buf.truncate(nul);
            }
            if let Ok(model) = String::from_utf8(buf)
                && !model.is_empty()
            {
                return model;
            }
        }
    }
    "Apple iOS device".to_owned()
}

#[cfg(not(target_vendor = "apple"))]
fn device_model() -> String {
    "host".to_owned()
}

pub fn open_stream_with_sinks(
    app_id: &'static str,
    rec_id: &str,
    rec_name: &str,
    proxy_url: Option<&str>,
    external_url: Option<&str>,
    file_path: &Path,
    send_properties: bool,
) -> Result<RecordingStream, String> {
    let file = rerun::sink::FileSink::new(file_path)
        .map_err(|e| format!("{}: {e}", file_path.display()))?;
    let mut sinks: Vec<Box<dyn LogSink>> = Vec::with_capacity(3);
    for url in [proxy_url, external_url.filter(|s| !s.trim().is_empty())]
        .into_iter()
        .flatten()
    {
        let uri = url.parse().map_err(|e| format!("rerun url {url}: {e}"))?;
        sinks.push(Box::new(rerun::sink::GrpcSink::new(uri)));
    }
    sinks.push(Box::new(file));
    RecordingStreamBuilder::new(app_id)
        .recording_id(rec_id.to_owned())
        .recording_name(rec_name)
        .send_properties(send_properties)
        .set_sinks(sinks)
        .map_err(|e| format!("rerun sinks: {e}"))
}

#[derive(Default)]
struct ImuBatch {
    times_ns: Vec<i64>,
    values: Vec<f64>,
}

impl ImuBatch {
    fn push(&mut self, rel_ns: i64, sample: [f64; 3]) -> Option<(Vec<i64>, Vec<f64>)> {
        self.times_ns.push(rel_ns);
        self.values.extend_from_slice(&sample);
        (self.times_ns.len() >= IMU_BATCH_SIZE).then(|| self.take())
    }

    fn take(&mut self) -> (Vec<i64>, Vec<f64>) {
        (
            std::mem::take(&mut self.times_ns),
            std::mem::take(&mut self.values),
        )
    }
}

pub struct ImuNoise {
    pub rate_hz: f64,
    pub gyro: f64,
    pub accel: f64,
    pub gyro_bias: f64,
    pub accel_bias: f64,
}

pub struct Layers {
    pub base: RecordingStream,
    pub video: RecordingStream,
    pub metadata: RecordingStream,
    pub trail: RecordingStream,
    pub slam: RecordingStream,
    pub start_ns: i64,
    video_frames: AtomicI64,
    base_frames: AtomicI64,
    log_errors: AtomicU64,
    gyro_batch: Mutex<ImuBatch>,
    accel_batch: Mutex<ImuBatch>,
    pub quarter_turns: u8,
}

impl Layers {
    pub fn open(
        proxy_url: Option<&str>,
        external_url: Option<&str>,
        dir: &Path,
        sequence: &str,
        start_ns: i64,
        quarter_turns: u8,
    ) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let id = recording_id(sequence);
        let open = |layer: &str, send_properties: bool| {
            open_stream_with_sinks(
                DATASET,
                &id,
                sequence,
                proxy_url,
                external_url,
                &dir.join(format!("{layer}.rrd")),
                send_properties,
            )
        };
        Ok(Self {
            // Only `base` emits `/__properties` so multi-layer catalog registration never collides.
            base: open("base", true)?,
            video: open("video_wide", false)?,
            metadata: open("sensor_metadata", false)?,
            trail: open("trail", false)?,
            slam: open("slam_rs", false)?,
            start_ns,
            video_frames: AtomicI64::new(0),
            base_frames: AtomicI64::new(0),
            log_errors: AtomicU64::new(0),
            gyro_batch: Mutex::default(),
            accel_batch: Mutex::default(),
            quarter_turns,
        })
    }

    pub fn log_errors(&self) -> u64 {
        self.log_errors.load(Ordering::Relaxed)
    }

    fn log_or_count<E: std::fmt::Display>(&self, res: Result<(), E>) {
        if let Err(err) = res
            && self.log_errors.fetch_add(1, Ordering::Relaxed) == 0
        {
            log::warn!("slam-rs live rerun log error (counting subsequent): {err}");
        }
    }

    /// Clear thread-local cursor before every write so shared GCD threads never leak `frame_index` onto IMU rows.
    fn set_time(&self, rec: &RecordingStream, t_ns: i64, frame: Option<i64>) {
        rec.reset_time();
        rec.set_time(
            TIMELINE,
            std::time::Duration::from_nanos((t_ns - self.start_ns).max(0) as u64),
        );
        if let Some(frame) = frame {
            rec.set_time_sequence(FRAME_INDEX, frame);
        }
    }

    pub fn statics(&self, noise: &ImuNoise, mode: &str, with_arkit: bool) -> Result<(), String> {
        let q = self.quarter_turns;
        let fail = |e: rerun::RecordingStreamError| format!("rerun log: {e}");
        let b = &self.base;
        b.log_static("/", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())
            .map_err(fail)?;
        b.log_static(WORLD, &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())
            .map_err(fail)?;
        b.log_static(
            RIG,
            &rerun::AnyValues::default()
                .with_component_from_data("schema_version", strings(&["exoego:v2"]))
                .with_component_from_data("reference", strings(&["cam_00"]))
                .with_component_from_data("num_cameras", ints(&[1]))
                .with_component_from_data("name", strings(&["ipad"]))
                .with_component_from_data("kind", strings(&["ego"])),
        )
        .map_err(fail)?;
        b.log_static(CAMERA, &transform([0.0; 3], &UnitQuaternion::identity()))
            .map_err(fail)?;
        b.log_static(
            CAMERA,
            &rerun::AnyValues::default()
                .with_component_from_data("name", strings(&["wide"]))
                .with_component_from_data("kind", strings(&["rgb"]))
                .with_component_from_data(
                    "image_rotation_cw_deg",
                    floats(&[orientation::image_rotation_cw_deg(q)]),
                ),
        )
        .map_err(fail)?;
        b.log_static(
            PINHOLE,
            &rerun::Pinhole::update_fields()
                .with_camera_xyz(rerun::components::ViewCoordinates::RDF)
                .with_image_plane_distance(IMAGE_PLANE_DISTANCE_M),
        )
        .map_err(fail)?;
        b.log_static(
            PINHOLE,
            &rerun::AnyValues::default()
                .with_component_from_data(
                    "simplecv.components.DistortionModel",
                    strings(&["brown_conrady"]),
                )
                .with_component_from_data(
                    "simplecv.components.DistortionCoefficients",
                    floats(&[0.0; 8]),
                ),
        )
        .map_err(fail)?;
        b.log_static(IMU, &transform([0.0; 3], &orientation::rig_from_imu(q)))
            .map_err(fail)?;
        b.log_static(
            IMU,
            &rerun::AnyValues::default()
                .with_component_from_data("name", strings(&["imu"]))
                .with_component_from_data(
                    "values_frame",
                    strings(&["CoreMotion device; entity transform maps values into the rig (wide camera) frame"]),
                )
                .with_component_from_data(
                    "accel_convention",
                    strings(&["specific force: CoreMotion acceleration negated, +9.81 m/s^2 up at rest"]),
                ),
        )
        .map_err(fail)?;
        let model = device_model();
        b.send_property(
            "capture",
            &rerun::AnyValues::default()
                .with_component_from_data("start_time_ns", ints(&[self.start_ns]))
                .with_component_from_data("mode", strings(&[mode]))
                .with_component_from_data("orientation_quarter_turns_ccw", ints(&[i64::from(q)]))
                .with_component_from_data("orientation", strings(&[orientation::describe(q)]))
                .with_component_from_data("device", strings(&[model.as_str()]))
                .with_component_from_data(
                    "clock_source",
                    strings(&["system uptime: AVFoundation/ARKit frame times and CoreMotion samples share it"]),
                ),
        )
        .map_err(fail)?;
        b.send_property(
            "convert",
            &rerun::AnyValues::default()
                .with_component_from_data("version", strings(&[CONVERT_VERSION])),
        )
        .map_err(fail)?;
        self.video
            .log_static(
                VIDEO,
                &rerun::VideoStream::new(rerun::components::VideoCodec::H264),
            )
            .map_err(fail)?;
        self.metadata
            .log_static(
                IMU,
                &rerun::DynamicArchetype::new("simplecv.ImuCalibration")
                    .with_component_from_data("rate_hz", floats(&[noise.rate_hz]))
                    .with_component_from_data("gyro_noise_density", floats(&[noise.gyro]))
                    .with_component_from_data("accel_noise_density", floats(&[noise.accel]))
                    .with_component_from_data("gyro_bias_random_walk", floats(&[noise.gyro_bias]))
                    .with_component_from_data("accel_bias_random_walk", floats(&[noise.accel_bias]))
                    .with_component_from_data(
                        "source",
                        strings(&["mono-init-r2 phone values x0.5 (ARKitScenes noise model)"]),
                    ),
            )
            .map_err(fail)?;
        self.metadata
            .log_static(
                IMU,
                &rerun::DynamicArchetype::new("simplecv.ImuTimeShift")
                    .with_component_from_data("applied_ns", ints(&[0]))
                    .with_component_from_data(
                        "source",
                        strings(&["none applied: camera and IMU stamps share system uptime"]),
                    ),
            )
            .map_err(fail)?;
        b.log_static(
            GYRO,
            &rerun::SeriesLines::new().with_names(["gx", "gy", "gz"]),
        )
        .map_err(fail)?;
        b.log_static(
            ACCEL,
            &rerun::SeriesLines::new().with_names(["ax", "ay", "az"]),
        )
        .map_err(fail)?;
        if !with_arkit {
            // Upright initial pose (camera +Z horizontal along +Y in Z-up world) so the 3D frustum
            // shows live video immediately before SLAM initializes; temporal `slam_pose` supersedes it.
            let upright = UnitQuaternion::from_axis_angle(
                &Vector3::x_axis(),
                std::f64::consts::FRAC_PI_2,
            );
            self.set_time(&self.slam, self.start_ns, None);
            self.slam
                .log(RIG, &transform([0.0; 3], &upright))
                .map_err(fail)?;
        }
        Ok(())
    }

    fn flush_imu_batch(&self, path: &str, times_ns: Vec<i64>, values: Vec<f64>) {
        if times_ns.is_empty() {
            return;
        }
        let n = times_ns.len();
        let time_col = TimeColumn::new_duration_nanos(TIMELINE, times_ns);
        let result = rerun::Scalars::new(values)
            .columns(std::iter::repeat_n(3, n))
            .map_err(|e| e.to_string())
            .and_then(|cols| {
                self.base
                    .send_columns(path, [time_col], cols)
                    .map_err(|e| e.to_string())
            });
        self.log_or_count(result);
    }

    pub fn imu(&self, accel: bool, t_ns: i64, values: [f64; 3]) {
        if t_ns < self.start_ns {
            return;
        }
        let rel_ns = (t_ns - self.start_ns).max(0);
        let (batch_mutex, path) = if accel {
            (&self.accel_batch, ACCEL)
        } else {
            (&self.gyro_batch, GYRO)
        };
        let ready = batch_mutex
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(rel_ns, values);
        if let Some((times_ns, flat)) = ready {
            self.flush_imu_batch(path, times_ns, flat);
        }
    }

    pub fn frame(
        &self,
        t_ns: i64,
        k: [f64; 4],
        resolution: [usize; 2],
        arkit: Option<&[f32; 16]>,
    ) -> Option<(Vector3<f64>, UnitQuaternion<f64>)> {
        if t_ns < self.start_ns {
            return None;
        }
        let index = self.base_frames.fetch_add(1, Ordering::Relaxed);
        self.set_time(&self.base, t_ns, Some(index));
        let (k, resolution) = orientation::upright_intrinsics(k, resolution, self.quarter_turns);
        let [fx, fy, cx, cy] = k.map(|v| v as f32);
        self.log_or_count(
            self.base.log(
                PINHOLE,
                &rerun::Pinhole::new([[fx, 0.0, 0.0], [0.0, fy, 0.0], [cx, cy, 1.0]])
                    .with_resolution([resolution[0] as f32, resolution[1] as f32]),
            ),
        );
        let pose = arkit.map(arkit_world_t_rig);
        if let Some((t, rotation)) = &pose {
            let rig = orientation::world_from_rig(
                &Isometry3::from_parts(Translation3::from(*t), *rotation),
                self.quarter_turns,
            );
            self.log_or_count(
                self.base
                    .log(RIG, &transform([t.x, t.y, t.z], &rig.rotation)),
            );
        }
        pose
    }

    pub fn video_sample(&self, t_ns: i64, sample: &[u8], is_keyframe: bool) {
        if t_ns < self.start_ns || sample.is_empty() {
            return;
        }
        let index = self.video_frames.fetch_add(1, Ordering::Relaxed);
        self.set_time(&self.video, t_ns, Some(index));
        self.log_or_count(
            self.video.log(
                VIDEO,
                &rerun::VideoStream::update_fields()
                    .with_sample(sample.to_vec())
                    .with_is_keyframe(is_keyframe),
            ),
        );
    }

    pub fn rig_trail(&self, t_ns: i64, from: Vector3<f64>, to: Vector3<f64>) {
        self.set_time(&self.trail, t_ns, None);
        self.log_or_count(self.trail.log(
            RIG_TRAIL,
            &rerun::LineStrips3D::new([[vec3_f32(from), vec3_f32(to)]]).with_colors([ARKIT_COLOR]),
        ));
    }

    pub fn slam_pose(
        &self,
        t_ns: i64,
        world_from_camera: &Isometry3<f64>,
        previous: Option<Vector3<f64>>,
        animate_rig: bool,
    ) {
        self.set_time(&self.slam, t_ns, None);
        let rig = orientation::world_from_rig(world_from_camera, self.quarter_turns);
        let t = rig.translation.vector;
        let pose = transform([t.x, t.y, t.z], &rig.rotation);
        self.log_or_count(self.slam.log(format!("{RUN}/rig"), &pose));
        if animate_rig {
            self.log_or_count(self.slam.log(RIG, &pose));
        }
        if let Some(from) = previous {
            self.log_or_count(
                self.slam.log(
                    SLAM_TRAIL,
                    &rerun::LineStrips3D::new([[vec3_f32(from), vec3_f32(t)]])
                        .with_colors([SLAM_COLOR]),
                ),
            );
        }
    }

    /// Overlay 2D tracked keypoints in upright video coordinates on top of the live camera pane,
    /// coloured from the camera image at each observation via `slam_rs::viz_colors::ObservationColors`.
    pub fn slam_tracks(&self, t_ns: i64, points: Vec<[f32; 2]>, colors: Vec<[u8; 3]>) {
        if t_ns < self.start_ns {
            return;
        }
        self.set_time(&self.slam, t_ns, None);
        self.log_or_count(
            self.slam.log(
                TRACKS,
                &rerun::Points2D::new(points)
                    .with_radii([rerun::Radius::new_ui_points(KEYPOINT_RADIUS_UI_POINTS)])
                    .with_colors(colors),
            ),
        );
    }

    pub fn slam_path(
        &self,
        positions: &[Vector3<f64>],
        landmarks: &[[f32; 3]],
        landmark_colors: &[[u8; 3]],
    ) {
        let points: Vec<[f32; 3]> = positions.iter().copied().map(vec3_f32).collect();
        if points.len() >= 2 {
            self.log_or_count(
                self.slam.log_static(
                    SLAM_TRAJECTORY,
                    &rerun::LineStrips3D::new([points]).with_colors([DIM_TRAJECTORY_RGB]),
                ),
            );
        }
        if !landmarks.is_empty() {
            self.log_or_count(
                self.slam.log_static(
                    SLAM_LANDMARKS,
                    &rerun::Points3D::new(landmarks.to_vec())
                        .with_radii([LANDMARK_RADIUS_M])
                        .with_colors(landmark_colors.iter().copied()),
                ),
            );
        }
    }

    pub fn slam_summary(&self, run_node: &rerun::AnyValues, numbers: &rerun::AnyValues) {
        self.log_or_count(self.slam.log_static(RUN, run_node));
        self.log_or_count(self.slam.send_property("slam_rs", numbers));
    }

    pub fn flush(&self) {
        let (gyro_t, gyro_v) = self
            .gyro_batch
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        self.flush_imu_batch(GYRO, gyro_t, gyro_v);
        let (accel_t, accel_v) = self
            .accel_batch
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        self.flush_imu_batch(ACCEL, accel_t, accel_v);
        for rec in [
            &self.base,
            &self.video,
            &self.metadata,
            &self.trail,
            &self.slam,
        ] {
            let _ = rec.flush_blocking();
        }
    }
}

pub fn number(value: f64) -> ArrayRef {
    floats(&[value])
}

pub fn integer(value: i64) -> ArrayRef {
    ints(&[value])
}

pub fn text(value: &str) -> ArrayRef {
    strings(&[value])
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn imu_batch_flushes_at_threshold_and_drains_remainder() {
        let mut batch = ImuBatch::default();
        for i in 0..(IMU_BATCH_SIZE - 1) {
            assert!(batch.push(i as i64 * 10, [i as f64, 0.0, 1.0]).is_none());
        }
        let (times, values) = batch
            .push((IMU_BATCH_SIZE - 1) as i64 * 10, [99.0, 0.0, 1.0])
            .expect("batch triggers at IMU_BATCH_SIZE");
        assert_eq!(times.len(), IMU_BATCH_SIZE);
        assert_eq!(values.len(), IMU_BATCH_SIZE * 3);
        assert!(batch.push(999, [1.0, 2.0, 3.0]).is_none());
        let (rem_t, rem_v) = batch.take();
        assert_eq!(rem_t, vec![999]);
        assert_eq!(rem_v, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn layers_write_batched_imu_and_video_keyframe_without_errors() {
        let dir = std::env::temp_dir().join(format!("slam-ios-layers-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let layers = Layers::open(None, None, &dir, "unit", 1_000, 0).unwrap();
        for i in 0..(IMU_BATCH_SIZE + 3) {
            let t = 1_000 + i as i64 * 10_000_000;
            layers.imu(false, t, [0.1, 0.2, 0.3]);
            layers.imu(true, t, [0.0, 0.0, 9.81]);
        }
        layers.video_sample(1_000, &[0, 0, 0, 1, 0x65], true);
        layers.video_sample(34_333_333, &[0, 0, 0, 1, 0x41], false);
        layers.flush();
        assert_eq!(layers.log_errors(), 0);
        assert!(dir.join("base.rrd").metadata().unwrap().len() > 0);
        assert!(dir.join("video_wide.rrd").metadata().unwrap().len() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
