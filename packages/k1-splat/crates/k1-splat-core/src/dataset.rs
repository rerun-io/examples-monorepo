//! Dataset manifest, RGB/depth loading, and strict train/holdout split enforcement.

use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FrameSplit {
    Train,
    Holdout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CameraModelKind {
    Pinhole,
    Kb4,
    Rt8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthCameraSpec {
    pub camera_model: CameraModelKind,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// Row-major 4x4 transform mapping points in depth-camera frame into RGB camera frame.
    #[serde(rename = "cam_T_depth_cam")]
    pub cam_t_depth_cam: [f64; 16],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameRecord {
    pub frame_id: u32,
    pub seq_index: usize,
    pub timestamp_ns: i64,
    pub split: FrameSplit,
    pub image_path: String,
    pub depth_path: String,
    #[serde(default)]
    pub htp_depth_path: Option<String>,
    /// Row-major 4x4 world_T_cam matrix (camera -> world, RDF convention).
    #[serde(rename = "world_T_cam")]
    pub world_t_cam: [f64; 16],
    pub pose_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub dataset: String,
    pub camera_model: CameraModelKind,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    #[serde(default)]
    pub dist: Vec<f64>,
    #[serde(default)]
    pub hfov_deg: Option<f64>,
    pub baseline_m: f64,
    #[serde(default)]
    pub depth_camera: Option<DepthCameraSpec>,
    pub depth_source: String,
    pub pose_source: String,
    pub num_train: usize,
    pub num_holdout: usize,
    pub frames: Vec<FrameRecord>,
}

#[derive(Debug, Clone)]
pub struct LoadedFrame {
    pub record: FrameRecord,
    pub width: u32,
    pub height: u32,
    /// RGB8 pixels, length = width * height * 3.
    pub rgb: Vec<u8>,
    /// Metric depth in meters (0.0 = invalid), length = depth_width * depth_height.
    pub depth_m: Vec<f32>,
    pub depth_width: u32,
    pub depth_height: u32,
    /// Camera pose in world coordinates (world_T_cam).
    pub position: Vec3,
    pub rotation: Quat,
}

impl DatasetManifest {
    pub fn load(dataset_dir: &Path) -> Result<Self> {
        let path = dataset_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let manifest: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        ensure!(!manifest.frames.is_empty(), "dataset manifest has no frames");
        Ok(manifest)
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
        m[0] as f32, m[4] as f32, m[8] as f32, m[12] as f32,
        m[1] as f32, m[5] as f32, m[9] as f32, m[13] as f32,
        m[2] as f32, m[6] as f32, m[10] as f32, m[14] as f32,
        m[3] as f32, m[7] as f32, m[11] as f32, m[15] as f32,
    ])
}

pub fn load_frame(dataset_dir: &Path, record: &FrameRecord, use_htp_depth: bool) -> Result<LoadedFrame> {
    let img_path = dataset_dir.join(&record.image_path);
    let img = image::open(&img_path)
        .with_context(|| format!("failed to open {}", img_path.display()))?
        .to_rgb8();
    let (width, height) = img.dimensions();
    let rgb = img.into_raw();

    let depth_rel = if use_htp_depth {
        record
            .htp_depth_path
            .as_deref()
            .unwrap_or(&record.depth_path)
    } else {
        &record.depth_path
    };
    let depth_path = dataset_dir.join(depth_rel);
    let depth_img = image::open(&depth_path)
        .with_context(|| format!("failed to open {}", depth_path.display()))?
        .to_luma16();
    let (depth_width, depth_height) = depth_img.dimensions();
    let depth_m: Vec<f32> = depth_img
        .into_raw()
        .into_iter()
        .map(|mm| (mm as f32) * 0.001)
        .collect();

    let mat = mat4_from_row_major(&record.world_t_cam);
    let (_, rotation, position) = mat.to_scale_rotation_translation();
    if !position.is_finite() || !rotation.is_finite() {
        bail!("non-finite pose on frame {}", record.frame_id);
    }

    Ok(LoadedFrame {
        record: record.clone(),
        width,
        height,
        rgb,
        depth_m,
        depth_width,
        depth_height,
        position,
        rotation: rotation.normalize(),
    })
}

pub fn load_dataset_frames(
    dataset_dir: &Path,
    use_htp_depth: bool,
) -> Result<(DatasetManifest, Vec<LoadedFrame>, Vec<LoadedFrame>)> {
    let manifest = DatasetManifest::load(dataset_dir)?;
    let mut train = Vec::new();
    let mut holdout = Vec::new();
    for rec in &manifest.frames {
        let loaded = load_frame(dataset_dir, rec, use_htp_depth)?;
        match rec.split {
            FrameSplit::Train => train.push(loaded),
            FrameSplit::Holdout => holdout.push(loaded),
        }
    }
    Ok((manifest, train, holdout))
}

#[derive(Debug, Clone)]
pub struct DatasetPaths {
    pub root: PathBuf,
}
