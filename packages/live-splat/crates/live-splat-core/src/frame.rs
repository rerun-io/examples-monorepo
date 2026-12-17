//! Depth-source-agnostic and pose-source-agnostic frame contract and the benchmark manifest loader.

use crate::camera::{FrameCamera, LegacyModelTag};
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use kornia_staging_algebra::lie::RigidTransform;
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FrameSplit {
    Train,
    Holdout,
}

/// Optional per-frame metric depth observation (stereo, LiDAR, ToF, or external metric provider).
#[derive(Debug, Clone)]
pub struct DepthObservation {
    /// Metres along the depth camera's z axis; `0.0` marks an invalid pixel.
    pub depth_m: Vec<f32>,
    pub camera: FrameCamera,
    pub rgb_t_depth: Mat4,
    pub confidence: Option<Vec<u8>>,
    pub min_confidence: u8,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
}

/// RGB-aligned, away-from-camera RDF normals. Zero marks missing evidence.
#[derive(Debug, Clone)]
pub struct NormalObservation {
    pub width: u32,
    pub height: u32,
    pub normal_f32: Vec<[f32; 3]>,
}

/// Canonical posed frame consumed by `IncrementalTrainer` and `live::run_live`.
#[derive(Debug, Clone)]
pub struct PosedFrame {
    pub frame_id: u32,
    pub seq_index: usize,
    pub timestamp_ns: i64,
    pub split: FrameSplit,
    pub rgb: Vec<u8>,
    pub camera: FrameCamera,
    /// Unscaled source camera when `camera` was downscaled for training; `None` when unscaled.
    pub source_camera: Option<FrameCamera>,
    pub position: Vec3,
    pub rotation: Quat,
    pub depth: Option<DepthObservation>,
    pub normal: Option<NormalObservation>,
    pub sparse_points: Option<Vec<Vec3>>,
    pub pose_source: String,
}

impl PosedFrame {
    #[inline]
    pub fn width(&self) -> u32 {
        self.camera.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.camera.height
    }

    /// Source-resolution camera for Rerun `Pinhole` logging (matches the recording's `VideoStream`).
    #[inline]
    pub fn log_camera(&self) -> FrameCamera {
        self.source_camera.unwrap_or(self.camera)
    }
}

/// Training frames in capture order. `frames` is drained on the capture thread, so decoding
/// stays off the trainer's clock.
pub struct FrameSource {
    pub camera: FrameCamera,
    pub depth_camera: Option<(FrameCamera, Mat4)>,
    pub timestamps_ns: Vec<i64>,
    pub frames: Box<dyn Iterator<Item = Result<PosedFrame>> + Send>,
}

impl FrameSource {
    /// Frames already in memory, in capture order.
    pub fn from_frames(frames: Vec<PosedFrame>) -> Result<Self> {
        let first = frames.first().context("no training frames")?;
        Ok(Self {
            camera: first.camera,
            depth_camera: frames
                .iter()
                .find_map(|f| f.depth.as_ref().map(|d| (d.camera, d.rgb_t_depth))),
            timestamps_ns: frames.iter().map(|f| f.timestamp_ns).collect(),
            frames: Box::new(frames.into_iter().map(Ok)),
        })
    }
}

pub struct RgbFrameRef<'a> {
    pub frame_id: u32,
    pub timestamp_ns: i64,
    pub rgb: &'a [u8],
    pub camera: &'a FrameCamera,
}

/// Pluggable metric depth provider (e.g. sensor depth, live stereo depth, or an external estimator).
pub trait DepthProvider: Send {
    /// Optional one-time warm-up executed before the live capture clock starts.
    fn warmup(&mut self, _first_frame: &RgbFrameRef<'_>) -> Result<()> {
        Ok(())
    }

    fn depth_for(&mut self, frame: &RgbFrameRef<'_>) -> Result<Option<DepthObservation>>;
}

/// Convert a `kornia-staging-algebra` SE(3) rigid transform into Brush `(position, rotation)`.
pub fn pose_from_rigid_transform(t: RigidTransform<f64>) -> (Vec3, Quat) {
    let q = t.rotation.quaternion_xyzw();
    let rot = Quat::from_xyzw(q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32).normalize();
    let pos = Vec3::new(
        t.translation[0] as f32,
        t.translation[1] as f32,
        t.translation[2] as f32,
    );
    (pos, rot)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthCameraSpec {
    pub camera_model: LegacyModelTag,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    #[serde(default)]
    pub dist: Vec<f64>,
    #[serde(rename = "cam_T_depth_cam")]
    pub cam_t_depth_cam: [f64; 16],
}

impl DepthCameraSpec {
    pub fn to_frame_camera(&self) -> Result<FrameCamera> {
        FrameCamera::from_legacy(
            self.camera_model,
            self.width,
            self.height,
            self.fx,
            self.fy,
            self.cx,
            self.cy,
            &self.dist,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerFrameIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub dist: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameRecord {
    pub frame_id: u32,
    pub seq_index: usize,
    pub timestamp_ns: i64,
    pub split: FrameSplit,
    pub image_path: String,
    #[serde(default)]
    pub depth_path: Option<String>,
    #[serde(default)]
    pub confidence_path: Option<String>,
    #[serde(default)]
    pub camera: Option<PerFrameIntrinsics>,
    #[serde(default)]
    pub depth_camera: Option<PerFrameIntrinsics>,
    #[serde(rename = "world_T_cam")]
    pub world_t_cam: [f64; 16],
    pub pose_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub dataset: String,
    pub camera_model: LegacyModelTag,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    #[serde(default)]
    pub dist: Vec<f64>,
    #[serde(default)]
    pub depth_camera: Option<DepthCameraSpec>,
    #[serde(default)]
    pub min_confidence: u8,
    #[serde(default = "default_min_depth_m")]
    pub min_depth_m: f32,
    #[serde(default = "default_max_depth_m")]
    pub max_depth_m: f32,
    pub pose_source: String,
    pub num_train: usize,
    pub num_holdout: usize,
    pub frames: Vec<FrameRecord>,
}

const fn default_min_depth_m() -> f32 {
    0.1
}

const fn default_max_depth_m() -> f32 {
    20.0
}

impl DatasetManifest {
    /// Older captures omit timestamps: the whole sequence then falls back to a fixed cadence.
    pub fn load(root: &Path) -> Result<Self> {
        let path = if root.join("dataset.json").is_file() {
            root.join("dataset.json")
        } else {
            root.join("manifest.json")
        };
        let mut doc: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| path.display().to_string())?,
        )?;
        let frames = doc["frames"].as_array_mut().context("missing frames")?;
        if frames.iter().any(|f| f["timestamp_ns"].is_null()) {
            for f in frames {
                f.as_object_mut()
                    .context("invalid frame")?
                    .insert("timestamp_ns".into(), 0.into());
            }
        }
        serde_json::from_value(doc).with_context(|| format!("failed to parse {}", path.display()))
    }

    /// Training frames in capture order, decoded lazily from `root`.
    pub fn train_source(&self, root: &Path, load_depth: bool) -> Result<FrameSource> {
        let records: Vec<FrameRecord> = self.train_records().into_iter().cloned().collect();
        ensure!(!records.is_empty(), "no training records");
        let depth_camera = self
            .depth_camera
            .as_ref()
            .map(|d| {
                Ok::<_, anyhow::Error>((
                    d.to_frame_camera()?,
                    mat4_from_row_major(&d.cam_t_depth_cam),
                ))
            })
            .transpose()?;
        let (manifest, root) = (self.clone(), root.to_owned());
        Ok(FrameSource {
            camera: self.base_camera()?,
            depth_camera,
            timestamps_ns: records.iter().map(|f| f.timestamp_ns).collect(),
            frames: Box::new(
                records
                    .into_iter()
                    .map(move |r| load_frame(&manifest, &root, &r, load_depth)),
            ),
        })
    }

    /// Holdout frames, checked to share no image or frame id with the training stream.
    pub fn load_holdout(&self, root: &Path) -> Result<Vec<PosedFrame>> {
        let train = self.train_records();
        let paths: HashSet<_> = train.iter().map(|f| &f.image_path).collect();
        let ids: HashSet<_> = train.iter().map(|f| f.frame_id).collect();
        let holdout = self.holdout_records();
        ensure!(
            !holdout.is_empty() && holdout.len() == self.num_holdout,
            "invalid holdout count"
        );
        holdout
            .into_iter()
            .map(|f| {
                ensure!(
                    !paths.contains(&f.image_path) && !ids.contains(&f.frame_id),
                    "training frame {} in holdout",
                    f.frame_id
                );
                load_frame(self, root, f, false)
            })
            .collect()
    }

    pub fn base_camera(&self) -> Result<FrameCamera> {
        FrameCamera::from_legacy(
            self.camera_model,
            self.width,
            self.height,
            self.fx,
            self.fy,
            self.cx,
            self.cy,
            &self.dist,
        )
    }

    pub fn frame_camera(&self, rec: &FrameRecord) -> Result<FrameCamera> {
        if let Some(k) = &rec.camera {
            FrameCamera::from_legacy(
                self.camera_model,
                k.width.unwrap_or(self.width),
                k.height.unwrap_or(self.height),
                k.fx,
                k.fy,
                k.cx,
                k.cy,
                k.dist.as_deref().unwrap_or(&self.dist),
            )
        } else {
            self.base_camera()
        }
    }

    pub fn frame_depth_camera(&self, rec: &FrameRecord) -> Result<(FrameCamera, Mat4)> {
        if let Some(d) = &self.depth_camera {
            let cam = if let Some(k) = &rec.depth_camera {
                FrameCamera::from_legacy(
                    d.camera_model,
                    k.width.unwrap_or(d.width),
                    k.height.unwrap_or(d.height),
                    k.fx,
                    k.fy,
                    k.cx,
                    k.cy,
                    k.dist.as_deref().unwrap_or(&d.dist),
                )?
            } else {
                d.to_frame_camera()?
            };
            Ok((cam, mat4_from_row_major(&d.cam_t_depth_cam)))
        } else {
            Ok((self.frame_camera(rec)?, Mat4::IDENTITY))
        }
    }

    pub fn train_records(&self) -> Vec<&FrameRecord> {
        self.frames
            .iter()
            .filter(|f| f.split == FrameSplit::Train)
            .collect()
    }

    pub fn holdout_records(&self) -> Vec<&FrameRecord> {
        self.frames
            .iter()
            .filter(|f| f.split == FrameSplit::Holdout)
            .collect()
    }
}

pub fn mat4_from_row_major(m: &[f64; 16]) -> Mat4 {
    Mat4::from_cols_array(&[
        m[0] as f32,
        m[4] as f32,
        m[8] as f32,
        m[12] as f32,
        m[1] as f32,
        m[5] as f32,
        m[9] as f32,
        m[13] as f32,
        m[2] as f32,
        m[6] as f32,
        m[10] as f32,
        m[14] as f32,
        m[3] as f32,
        m[7] as f32,
        m[11] as f32,
        m[15] as f32,
    ])
}

/// Manifest depth is a 16-bit PNG in millimetres.
const MM_TO_M: f32 = 1.0 / 1000.0;

/// Load a frame from a manifest directory; depth is omitted for holdouts or when `load_depth` is false.
pub fn load_frame(
    manifest: &DatasetManifest,
    dataset_dir: &Path,
    record: &FrameRecord,
    load_depth: bool,
) -> Result<PosedFrame> {
    let img_path = dataset_dir.join(&record.image_path);
    let img = image::open(&img_path)
        .with_context(|| format!("failed to open {}", img_path.display()))?
        .to_rgb8();
    let (width, height) = img.dimensions();
    let rgb = img.into_raw();
    let camera = manifest.frame_camera(record)?;
    ensure!(
        (width, height) == (camera.width, camera.height),
        "RGB image {}x{} does not match camera {}x{}",
        width,
        height,
        camera.width,
        camera.height
    );

    let depth = if load_depth && record.split == FrameSplit::Train {
        if let Some(depth_rel) = record.depth_path.as_deref().filter(|s| !s.is_empty()) {
            let depth_path = dataset_dir.join(depth_rel);
            let depth_img = image::open(&depth_path)
                .with_context(|| format!("failed to open {}", depth_path.display()))?
                .to_luma16();
            let (dw, dh) = depth_img.dimensions();
            let (depth_cam, rgb_t_depth) = manifest.frame_depth_camera(record)?;
            ensure!(
                (dw, dh) == (depth_cam.width, depth_cam.height),
                "depth image {}x{} does not match depth camera {}x{}",
                dw,
                dh,
                depth_cam.width,
                depth_cam.height
            );
            let confidence = match record.confidence_path.as_deref().filter(|s| !s.is_empty()) {
                Some(rel) => {
                    let cpath = dataset_dir.join(rel);
                    let cimg = image::open(&cpath)
                        .with_context(|| format!("failed to open {}", cpath.display()))?
                        .to_luma8();
                    ensure!(
                        cimg.dimensions() == (dw, dh),
                        "confidence map {:?} does not match depth {}x{}",
                        cimg.dimensions(),
                        dw,
                        dh
                    );
                    Some(cimg.into_raw())
                }
                None => None,
            };
            Some(DepthObservation {
                depth_m: depth_img
                    .iter()
                    .map(|&mm| {
                        let z = f32::from(mm) * MM_TO_M;
                        if z >= manifest.min_depth_m && z <= manifest.max_depth_m {
                            z
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                camera: depth_cam,
                rgb_t_depth,
                confidence,
                min_confidence: manifest.min_confidence,
                min_depth_m: manifest.min_depth_m,
                max_depth_m: manifest.max_depth_m,
            })
        } else {
            None
        }
    } else {
        None
    };

    let mat = mat4_from_row_major(&record.world_t_cam);
    let (_, rotation, position) = mat.to_scale_rotation_translation();
    if !position.is_finite() || !rotation.is_finite() {
        bail!("non-finite pose on frame {}", record.frame_id);
    }

    Ok(PosedFrame {
        frame_id: record.frame_id,
        seq_index: record.seq_index,
        timestamp_ns: record.timestamp_ns,
        split: record.split,
        rgb,
        camera,
        source_camera: None,
        position,
        rotation: rotation.normalize(),
        depth,
        normal: None,
        sparse_points: None,
        pose_source: record.pose_source.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_accepts_optional_depth() {
        let json = serde_json::json!({
            "dataset": "arkit_smoke",
            "camera_model": "pinhole",
            "width": 640,
            "height": 480,
            "fx": 500.0,
            "fy": 500.0,
            "cx": 320.0,
            "cy": 240.0,
            "pose_source": "arkit",
            "num_train": 1,
            "num_holdout": 0,
            "frames": [{
                "frame_id": 0,
                "seq_index": 0,
                "timestamp_ns": 0,
                "split": "train",
                "image_path": "rgb/0.png",
                "world_T_cam": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                "pose_source": "arkit"
            }]
        });
        let m: DatasetManifest = serde_json::from_value(json).unwrap();
        assert!(m.frames[0].depth_path.is_none());
    }
}
