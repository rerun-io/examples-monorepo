//! A live run saved as a dataforge segment, split into layers the way the ARKitScenes dataset is
//! (`packages/dataforge/dataforge/datasets/arkitscenes.py`): one recording id shared by every layer, one `.rrd` per layer,
//! every layer also streamed to the in-app viewer. The exoego:v2 entities are those `slam_rs::catalog`'s reader reads, so a
//! run registers on a catalog and replays through `slam-rs replay --catalog` like any capture.
//!
//! - `base`: `/` axes, the rig (`world_T_rig` from ARKit when ARKit runs), `cam_00` (`rig_T_cam` identity, per-frame K),
//!   `imu_00` (gyro, specific force, `rig_T_imu`), capture properties.
//! - `video_wide`: `cam_00/pinhole/video`, the hardware encoder's H.264 (the catalog reader decodes H.264 and AV1).
//! - `sensor_metadata`: the IMU noise model and its time shift (none: one clock).
//! - `trail`: the rig's trail (dataforge-trail's `/world/runs/rig_00/trail`), drawn from ARKit's poses.
//! - `slam_rs`: slam-rs's result layer, the entities `slam_rs.catalog_layer.log_layer` writes, and the run's numbers as
//!   recording properties.

use crate::orientation;
use nalgebra::{Isometry3, Matrix3, Rotation3, Translation3, UnitQuaternion, Vector3};
use rerun::external::arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use rerun::{RecordingStream, RecordingStreamBuilder};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

pub const DATASET: &str = "ipad-live";
pub const LAYERS: [&str; 5] = ["base", "video_wide", "sensor_metadata", "trail", "slam_rs"];
pub const TIMELINE: &str = "video_time";
pub const FRAME_INDEX: &str = "frame_index";
pub const RIG: &str = "/world/rig_00";
pub const CAMERA: &str = "/world/rig_00/cam_00";
pub const PINHOLE: &str = "/world/rig_00/cam_00/pinhole";
pub const VIDEO: &str = "/world/rig_00/cam_00/pinhole/video";
pub const IMU: &str = "/world/rig_00/imu_00";
pub const RIG_TRAIL: &str = "/world/runs/rig_00/trail";
pub const RUN: &str = "/world/runs/slam_rs";
/// What the base states its convert version as; bumped when the layout changes.
pub const CONVERT_VERSION: &str = "1";
const SLAM_COLOR: [u8; 3] = [80, 200, 255];
const ARKIT_COLOR: [u8; 3] = [255, 150, 40];

/// The recording id of a run: dataforge's `<dataset>__<sequence>`.
pub fn recording_id(sequence: &str) -> String {
    format!("{DATASET}__{sequence}")
}

/// ARKit's world is y-up (gravity alignment); dataforge worlds are z-up: a rotation of +90 deg about x.
pub fn zup_from_arkit_world() -> Rotation3<f64> {
    Rotation3::from_axis_angle(&Vector3::x_axis(), std::f64::consts::FRAC_PI_2)
}

/// `world_T_cam` (z-up world, OpenCV axes of the sensor camera) of ARKit's column-major `world_from_camera` (ARKit camera
/// axes: x right, y up, z back). The rig is that camera turned upright (`orientation::world_from_rig`).
pub fn arkit_world_t_rig(m: &[f32; 16]) -> (Vector3<f64>, UnitQuaternion<f64>) {
    let r_arkit = Matrix3::new(
        f64::from(m[0]), f64::from(m[4]), f64::from(m[8]),
        f64::from(m[1]), f64::from(m[5]), f64::from(m[9]),
        f64::from(m[2]), f64::from(m[6]), f64::from(m[10]),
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

/// One stream per layer, each to the viewer (gRPC) and to its layer file.
pub struct Layers {
    pub base: RecordingStream,
    pub video: RecordingStream,
    pub metadata: RecordingStream,
    pub trail: RecordingStream,
    pub slam: RecordingStream,
    /// The capture clock at `video_time` 0 (uptime ns; property `capture:start_time_ns`).
    pub start_ns: i64,
    video_frames: AtomicI64,
    base_frames: AtomicI64,
    /// Quarter turns counter-clockwise the run is recorded with (`orientation`): video, K and poses alike.
    pub quarter_turns: u8,
}

/// The IMU noise model the live calibration uses (phone values x0.5, per step), in the catalog's names.
pub struct ImuNoise {
    pub rate_hz: f64,
    pub gyro: f64,
    pub accel: f64,
    pub gyro_bias: f64,
    pub accel_bias: f64,
}

impl Layers {
    /// Open the five layer streams in `dir` (`<layer>.rrd`), all with recording id `recording_id(sequence)`.
    pub fn open(proxy_url: Option<&str>, dir: &Path, sequence: &str, start_ns: i64, quarter_turns: u8) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let id = recording_id(sequence);
        let open = |layer: &str| -> Result<RecordingStream, String> {
            let file = rerun::sink::FileSink::new(dir.join(format!("{layer}.rrd")))
                .map_err(|e| format!("{layer}.rrd: {e}"))?;
            let builder = RecordingStreamBuilder::new(DATASET).recording_id(id.clone()).recording_name(sequence);
            let rec = match proxy_url {
                Some(url) => {
                    let uri = url.parse().map_err(|e| format!("rerun url {url}: {e}"))?;
                    builder.set_sinks((rerun::sink::GrpcSink::new(uri), file))
                }
                None => builder.set_sinks((file,)),
            };
            rec.map_err(|e| format!("{layer}: {e}"))
        };
        Ok(Self::from_streams(
            [open("base")?, open("video_wide")?, open("sensor_metadata")?, open("trail")?, open("slam_rs")?],
            start_ns,
            quarter_turns,
        ))
    }

    /// The layers over given streams, in `LAYERS` order.
    pub fn from_streams(streams: [RecordingStream; 5], start_ns: i64, quarter_turns: u8) -> Self {
        let [base, video, metadata, trail, slam] = streams;
        Self {
            base,
            video,
            metadata,
            trail,
            slam,
            start_ns,
            video_frames: AtomicI64::new(0),
            base_frames: AtomicI64::new(0),
            quarter_turns,
        }
    }

    /// A stream's time cursor belongs to the calling thread, and iOS runs the camera and CoreMotion queues on shared
    /// threads: a row would inherit the last frame's `frame_index` unless every write starts from a cleared cursor.
    fn set_time(&self, rec: &RecordingStream, t_ns: i64, frame: Option<i64>) {
        rec.reset_time();
        rec.set_time(TIMELINE, std::time::Duration::from_nanos((t_ns - self.start_ns).max(0) as u64));
        if let Some(frame) = frame {
            rec.set_time_sequence(FRAME_INDEX, frame);
        }
    }

    /// The statics of `base`, `video_wide` and `sensor_metadata`: rig, camera, IMU, codec, noise model, properties.
    pub fn statics(&self, noise: &ImuNoise, mode: &str) -> Result<(), String> {
        let q = self.quarter_turns;
        let fail = |e: rerun::RecordingStreamError| format!("rerun log: {e}");
        let b = &self.base;
        b.log_static("/", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP()).map_err(fail)?;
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
        b.log_static(CAMERA, &transform([0.0; 3], &UnitQuaternion::identity())).map_err(fail)?;
        b.log_static(
            CAMERA,
            &rerun::AnyValues::default()
                .with_component_from_data("name", strings(&["wide"]))
                .with_component_from_data("kind", strings(&["rgb"]))
                .with_component_from_data("image_rotation_cw_deg", floats(&[orientation::image_rotation_cw_deg(q)])),
        )
        .map_err(fail)?;
        b.log_static(PINHOLE, &rerun::Pinhole::update_fields().with_image_plane_distance(0.1)).map_err(fail)?;
        b.log_static(
            PINHOLE,
            &rerun::AnyValues::default()
                // No distortion is known for the live camera; the catalog names that Brown-Conrady with zero terms.
                .with_component_from_data("simplecv.components.DistortionModel", strings(&["brown_conrady"]))
                .with_component_from_data("simplecv.components.DistortionCoefficients", floats(&[0.0; 8])),
        )
        .map_err(fail)?;
        // rig_T_imu by ARKitScenes' rule for the run's quarter turns (the rig is the upright camera).
        b.log_static(IMU, &transform([0.0; 3], &orientation::rig_from_imu(q))).map_err(fail)?;
        b.log_static(
            IMU,
            &rerun::AnyValues::default()
                .with_component_from_data("name", strings(&["imu"]))
                .with_component_from_data("values_frame", strings(&["CoreMotion device; entity transform maps values into the rig (wide camera) frame"]))
                .with_component_from_data("accel_convention", strings(&["specific force: CoreMotion acceleration negated, +9.81 m/s^2 up at rest"])),
        )
        .map_err(fail)?;
        b.send_property(
            "capture",
            &rerun::AnyValues::default()
                .with_component_from_data("start_time_ns", ints(&[self.start_ns]))
                .with_component_from_data("mode", strings(&[mode]))
                .with_component_from_data("orientation_quarter_turns_ccw", ints(&[i64::from(q)]))
                .with_component_from_data("orientation", strings(&[orientation::describe(q)]))
                .with_component_from_data("device", strings(&["iPad mini (A20 Pro)"]))
                .with_component_from_data("clock_source", strings(&["system uptime: AVFoundation/ARKit frame times and CoreMotion samples share it; video_time 0 = run start"])),
        )
        .map_err(fail)?;
        b.send_property("convert", &rerun::AnyValues::default().with_component_from_data("version", strings(&[CONVERT_VERSION])))
            .map_err(fail)?;
        self.video.log_static(VIDEO, &rerun::VideoStream::new(rerun::components::VideoCodec::H264)).map_err(fail)?;
        self.metadata
            .log_static(
                IMU,
                &rerun::DynamicArchetype::new("simplecv.ImuCalibration")
                    .with_component_from_data("rate_hz", floats(&[noise.rate_hz]))
                    .with_component_from_data("gyro_noise_density", floats(&[noise.gyro]))
                    .with_component_from_data("accel_noise_density", floats(&[noise.accel]))
                    .with_component_from_data("gyro_bias_random_walk", floats(&[noise.gyro_bias]))
                    .with_component_from_data("accel_bias_random_walk", floats(&[noise.accel_bias]))
                    .with_component_from_data("source", strings(&["mono-init-r2 phone values x0.5 (the ARKitScenes clips' noise)"])),
            )
            .map_err(fail)?;
        self.metadata
            .log_static(
                IMU,
                &rerun::DynamicArchetype::new("simplecv.ImuTimeShift")
                    .with_component_from_data("applied_ns", ints(&[0]))
                    .with_component_from_data("source", strings(&["none applied: camera and IMU stamps share one clock"])),
            )
            .map_err(fail)?;
        Ok(())
    }

    /// One gyro or accelerometer sample (rad/s, or specific force in m/s^2) on its own CoreMotion stamp.
    pub fn imu(&self, accel: bool, t_ns: i64, values: [f64; 3]) {
        if t_ns < self.start_ns {
            return;
        }
        self.set_time(&self.base, t_ns, None);
        let path = if accel { format!("{IMU}/accel") } else { format!("{IMU}/gyro") };
        let _ = self.base.log(path, &rerun::Scalars::new(values));
    }

    /// One camera frame's K at the video's resolution and, with ARKit, `world_T_rig`.
    pub fn frame(&self, t_ns: i64, k: [f64; 4], resolution: [usize; 2], arkit: Option<&[f32; 16]>) -> Option<(Vector3<f64>, UnitQuaternion<f64>)> {
        if t_ns < self.start_ns {
            return None;
        }
        let index = self.base_frames.fetch_add(1, Ordering::Relaxed);
        self.set_time(&self.base, t_ns, Some(index));
        let (k, resolution) = orientation::upright_intrinsics(k, resolution, self.quarter_turns);
        let [fx, fy, cx, cy] = k.map(|v| v as f32);
        let _ = self.base.log(
            PINHOLE,
            &rerun::Pinhole::new([[fx, 0.0, 0.0], [0.0, fy, 0.0], [cx, cy, 1.0]]).with_resolution([resolution[0] as f32, resolution[1] as f32]),
        );
        let pose = arkit.map(arkit_world_t_rig);
        if let Some((t, rotation)) = &pose {
            let rig = orientation::world_from_rig(&Isometry3::from_parts(Translation3::from(*t), *rotation), self.quarter_turns);
            let _ = self.base.log(RIG, &transform([t.x, t.y, t.z], &rig.rotation));
        }
        pose
    }

    /// One encoded access unit (Annex B, parameter sets on keyframes), in frame order.
    pub fn video_sample(&self, t_ns: i64, sample: &[u8]) {
        // An encoder that skipped a frame hands over nothing: no sample, or the reader counts a frame it cannot decode.
        if t_ns < self.start_ns || sample.is_empty() {
            return;
        }
        let index = self.video_frames.fetch_add(1, Ordering::Relaxed);
        self.set_time(&self.video, t_ns, Some(index));
        let _ = self.video.log(VIDEO, &rerun::VideoStream::update_fields().with_sample(sample.to_vec()));
    }

    /// ARKit's trail segment ending at this pose.
    pub fn rig_trail(&self, t_ns: i64, from: Vector3<f64>, to: Vector3<f64>) {
        self.set_time(&self.trail, t_ns, None);
        let p = |v: Vector3<f64>| [v.x as f32, v.y as f32, v.z as f32];
        let _ = self.trail.log(RIG_TRAIL, &rerun::LineStrips3D::new([[p(from), p(to)]]).with_colors([ARKIT_COLOR]));
    }

    /// slam-rs's rig and trail segment at one camera pose (`world_T_cam` of the sensor camera, in the world the caller
    /// chose). With `animate_rig` (no ARKit: nothing else moves the rig) the pose also moves `/world/rig_00` and so the
    /// camera's frustum, as `slam_rs.catalog_layer.log_layer`'s `animate_base_rig` does for a dataset without ground truth.
    pub fn slam_pose(&self, t_ns: i64, world_from_camera: &Isometry3<f64>, previous: Option<Vector3<f64>>, animate_rig: bool) {
        self.set_time(&self.slam, t_ns, None);
        let rig = orientation::world_from_rig(world_from_camera, self.quarter_turns);
        let t = rig.translation.vector;
        let pose = transform([t.x, t.y, t.z], &rig.rotation);
        let _ = self.slam.log(format!("{RUN}/rig"), &pose);
        if animate_rig {
            let _ = self.slam.log(RIG, &pose);
        }
        if let Some(from) = previous {
            let p = |v: Vector3<f64>| [v.x as f32, v.y as f32, v.z as f32];
            let _ = self.slam.log(format!("{RUN}/trail"), &rerun::LineStrips3D::new([[p(from), p(t)]]).with_colors([SLAM_COLOR]));
        }
    }

    /// slam-rs's whole path and landmarks (static: the layouts draw the path at any cursor).
    pub fn slam_path(&self, positions: &[Vector3<f64>], landmarks: &[[f32; 3]]) {
        let points: Vec<[f32; 3]> = positions.iter().map(|v| [v.x as f32, v.y as f32, v.z as f32]).collect();
        if points.len() >= 2 {
            let _ = self.slam.log_static(
                format!("{RUN}/trajectory"),
                &rerun::LineStrips3D::new([points]).with_colors([SLAM_COLOR]).with_labels(["slam-rs"]),
            );
        }
        if !landmarks.is_empty() {
            let _ = self.slam.log_static(
                format!("{RUN}/landmarks"),
                &rerun::Points3D::new(landmarks.to_vec()).with_radii([0.015]).with_colors([rerun::Color::from_rgb(255, 120, 60)]),
            );
        }
    }

    /// The run's metadata on the run node, and its numbers as the recording property `slam_rs`.
    pub fn slam_summary(&self, run_node: &rerun::AnyValues, numbers: &rerun::AnyValues) {
        let _ = self.slam.log_static(RUN, run_node);
        let _ = self.slam.send_property("slam_rs", numbers);
    }

    pub fn flush(&self) {
        for rec in [&self.base, &self.video, &self.metadata, &self.trail, &self.slam] {
            let _ = rec.flush_blocking();
        }
    }
}

/// Numbers as one-row arrays for `AnyValues`.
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
    fn an_arkit_camera_looking_level_maps_to_an_opencv_camera_in_a_zup_world() {
        // ARKit camera at the session origin, looking along ARKit's -z (forward), y up.
        let mut m = [0.0f32; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m[13] = 2.0; // 2 m up in ARKit's y-up world
        let (t, q) = arkit_world_t_rig(&m);
        assert!((t - Vector3::new(0.0, 0.0, 2.0)).norm() < 1e-9, "up is z: {t}");
        // OpenCV camera: z forward, y down. Forward was ARKit -z = world... ARKit -z maps to z-up world +y.
        let forward = q * Vector3::z();
        let down = q * Vector3::y();
        assert!((forward - Vector3::new(0.0, 1.0, 0.0)).norm() < 1e-9, "forward {forward}");
        assert!((down - Vector3::new(0.0, 0.0, -1.0)).norm() < 1e-9, "down {down}");
    }

    /// The entity paths each layer received, from in-memory streams.
    fn logged_entities(storages: &[rerun::sink::MemorySinkStorage]) -> Vec<Vec<String>> {
        storages
            .iter()
            .map(|storage| {
                storage
                    .take()
                    .iter()
                    .filter_map(|msg| match msg {
                        rerun::log::LogMsg::ArrowMsg(_, arrow) => re_chunk::Chunk::from_arrow_msg(arrow)
                            .ok()
                            .map(|chunk| chunk.entity_path().to_string()),
                        _ => None,
                    })
                    .collect()
            })
            .collect()
    }

    fn memory_layers(q: u8) -> (Layers, Vec<rerun::sink::MemorySinkStorage>) {
        let mut storages = Vec::new();
        let streams = LAYERS.map(|_| {
            let (rec, storage) = RecordingStreamBuilder::new(DATASET).recording_id("t").memory().unwrap();
            storages.push(storage);
            rec
        });
        (Layers::from_streams(streams, 0, q), storages)
    }

    #[test]
    fn a_slam_only_pose_moves_the_rig_and_so_the_frustum() {
        let (layers, storages) = memory_layers(0);
        let pose = Isometry3::from_parts(Translation3::new(1.0, 2.0, 3.0), UnitQuaternion::identity());
        layers.slam_pose(10, &pose, None, true);
        layers.flush();
        let slam = &logged_entities(&storages)[4];
        assert!(slam.iter().any(|e| e == RIG), "the rig (and its frustum) must move: {slam:?}");
        assert!(slam.iter().any(|e| e == &format!("{RUN}/rig")));
    }

    #[test]
    fn an_imu_row_after_a_frame_on_the_same_thread_has_no_frame_index() {
        let (layers, storages) = memory_layers(0);
        layers.frame(10, [500.0, 500.0, 320.0, 240.0], [640, 480], None);
        layers.imu(false, 20, [0.0; 3]);
        layers.flush();
        let gyro_timelines: Vec<Vec<String>> = storages[0]
            .take()
            .iter()
            .filter_map(|msg| match msg {
                rerun::log::LogMsg::ArrowMsg(_, arrow) => re_chunk::Chunk::from_arrow_msg(arrow).ok(),
                _ => None,
            })
            .filter(|chunk| chunk.entity_path().to_string() == format!("{IMU}/gyro"))
            .map(|chunk| chunk.timelines().keys().map(|t| t.to_string()).collect())
            .collect();
        assert!(!gyro_timelines.is_empty());
        assert!(gyro_timelines.iter().all(|t| !t.iter().any(|name| name == FRAME_INDEX)), "{gyro_timelines:?}");
    }

    #[test]
    fn with_arkit_the_slam_pose_leaves_the_rig_to_arkit() {
        let (layers, storages) = memory_layers(0);
        layers.slam_pose(10, &Isometry3::identity(), None, false);
        layers.flush();
        assert!(!logged_entities(&storages)[4].iter().any(|e| e == RIG));
    }

    #[test]
    fn the_recording_id_follows_dataforge() {
        assert_eq!(recording_id("live-slam-1797195527"), "ipad-live__live-slam-1797195527");
    }

    #[test]
    fn layers_write_one_file_each_and_drop_samples_before_the_start() {
        let dir = std::env::temp_dir().join(format!("slam-ios-layers-{}", std::process::id()));
        let layers = Layers::open(None, &dir, "test", 1_000, 0).unwrap();
        let noise = ImuNoise { rate_hz: 100.0, gyro: 0.0036, accel: 0.0072, gyro_bias: 2.55e-6, accel_bias: 1.05e-5 };
        layers.statics(&noise, "test").unwrap();
        layers.imu(false, 500, [0.0; 3]);
        layers.imu(true, 2_000, [0.0, 0.0, 9.81]);
        assert!(layers.frame(2_000, [500.0, 500.0, 320.0, 240.0], [640, 480], None).is_none());
        layers.video_sample(2_000, &[0, 0, 0, 1, 0x65]);
        layers.flush();
        drop(layers);
        for layer in LAYERS {
            assert!(dir.join(format!("{layer}.rrd")).exists(), "{layer}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
