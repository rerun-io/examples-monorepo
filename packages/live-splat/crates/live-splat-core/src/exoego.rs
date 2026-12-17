//! Native `exoego:v2` `.rrd` ingestion into `PosedFrame` streams via `exoego-reader`.

use crate::{
    camera::FrameCamera,
    frame::{DepthObservation, FrameSource, FrameSplit, PosedFrame},
};
use anyhow::{Result, ensure};
pub use exoego_reader::ExoEgoReadOptions;
use exoego_reader::{CameraTrack, Isometry3, read_rrd_segment_async};
use glam::{Mat4, Quat, Vec3};
use kornia_staging_3d::camera::{BrownConrady, CameraModelKind, KannalaBrandt4, Pinhole};
use std::path::PathBuf;

fn iso_to_f32_parts(iso: &Isometry3<f64>) -> (Vec3, Quat) {
    let t = iso.translation.vector;
    let q = iso.rotation.coords;
    (
        Vec3::new(t.x as f32, t.y as f32, t.z as f32),
        Quat::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32).normalize(),
    )
}

fn iso_to_mat4_f32(iso: &Isometry3<f64>) -> Mat4 {
    let (t, q) = iso_to_f32_parts(iso);
    Mat4::from_rotation_translation(q, t)
}

/// What to read from an `exoego:v2` recording (one `.rrd` or stacked layers) and how to split it.
#[derive(Debug, Clone)]
pub struct ExoEgoLoadConfig {
    pub rrd_paths: Vec<PathBuf>,
    pub read: ExoEgoReadOptions,
    pub holdout_every: usize,
    pub max_holdout: usize,
    pub min_confidence: u8,
    pub downscale: u32,
}

pub struct ExoEgoDataset {
    pub train: FrameSource,
    pub holdout: Vec<PosedFrame>,
}

fn scale_camera(track: CameraTrack, factor: u32) -> Result<FrameCamera> {
    if factor <= 1 {
        return Ok(FrameCamera {
            width: track.width,
            height: track.height,
            model: track.model,
            valid_radius_px: None,
        });
    }
    let w = (track.width / factor).max(16);
    let h = (track.height / factor).max(16);
    let sx = f64::from(w) / f64::from(track.width);
    let sy = f64::from(h) / f64::from(track.height);
    let model = match track.model {
        CameraModelKind::Pinhole(c) => {
            let [fx, fy, cx, cy] = c.params();
            CameraModelKind::Pinhole(Pinhole::new([fx * sx, fy * sy, cx * sx, cy * sy])?)
        }
        CameraModelKind::Kb4(c) => {
            let mut p = c.params();
            p[0] *= sx;
            p[1] *= sy;
            p[2] *= sx;
            p[3] *= sy;
            CameraModelKind::Kb4(KannalaBrandt4::new(p)?)
        }
        CameraModelKind::BrownConrady(c) => {
            let mut p = c.params();
            p[0] *= sx;
            p[1] *= sy;
            p[2] *= sx;
            p[3] *= sy;
            CameraModelKind::BrownConrady(BrownConrady::new(p, None)?)
        }
        other => anyhow::bail!("downscaling unsupported camera model {other:?}"),
    };
    Ok(FrameCamera {
        width: w,
        height: h,
        model,
        valid_radius_px: None,
    })
}

fn downscale_rgb(rgb: Vec<u8>, w: u32, h: u32, factor: u32) -> Result<Vec<u8>> {
    if factor <= 1 {
        return Ok(rgb);
    }
    let nw = (w / factor).max(16);
    let nh = (h / factor).max(16);
    let img = image::RgbImage::from_raw(w, h, rgb)
        .ok_or_else(|| anyhow::anyhow!("invalid RGB buffer {w}x{h}"))?;
    let resized = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
    Ok(resized.into_raw())
}

/// Load an `exoego:v2` recording from stacked `.rrd` files directly into strictly disjoint
/// `Train` and `Holdout` `PosedFrame` vectors using `re_tf` latest-at transforms.
pub async fn load_exoego_dataset(cfg: &ExoEgoLoadConfig) -> Result<ExoEgoDataset> {
    let seg = read_rrd_segment_async(&cfg.rrd_paths, &cfg.read).await?;
    ensure!(!seg.frames.is_empty(), "exoego segment yielded zero frames");

    let n = seg.frames.len();
    let holdout_step = cfg.holdout_every.max(2);
    let max_h = cfg.max_holdout.max(1);
    let mut is_holdout = vec![false; n];
    let mut h_count = 0usize;
    // Choose evenly spaced interior frames as strict holdout views (never index 0).
    let raw_candidates: Vec<usize> = (holdout_step..n).step_by(holdout_step).collect();
    if raw_candidates.len() <= max_h {
        for idx in raw_candidates {
            is_holdout[idx] = true;
            h_count += 1;
        }
    } else {
        for k in 0..max_h {
            let pick = raw_candidates[k * raw_candidates.len() / max_h];
            is_holdout[pick] = true;
            h_count += 1;
        }
    }
    if h_count == 0 && n >= 2 {
        is_holdout[n - 1] = true;
    }

    let mut train = Vec::new();
    let mut holdout = Vec::new();
    for (seq_index, f) in seg.frames.into_iter().enumerate() {
        let split = if is_holdout[seq_index] {
            FrameSplit::Holdout
        } else {
            FrameSplit::Train
        };
        let (position, rotation) = iso_to_f32_parts(&f.world_t_cam);
        let src_w = f.camera.width;
        let src_h = f.camera.height;
        let source_cam = FrameCamera {
            width: f.camera.width,
            height: f.camera.height,
            model: f.camera.model,
            valid_radius_px: None,
        };
        let camera = scale_camera(f.camera, cfg.downscale)?;
        let source_camera = (cfg.downscale > 1).then_some(source_cam);
        let rgb = downscale_rgb(f.rgb, src_w, src_h, cfg.downscale)?;
        let depth = if split == FrameSplit::Train {
            f.depth.map(|d| DepthObservation {
                depth_m: d.depth_m,
                camera: FrameCamera {
                    width: d.camera.width,
                    height: d.camera.height,
                    model: d.camera.model,
                    valid_radius_px: None,
                },
                rgb_t_depth: iso_to_mat4_f32(&d.rgb_t_depth),
                confidence: d.confidence,
                min_confidence: cfg.min_confidence,
                min_depth_m: d.min_depth_m,
                max_depth_m: d.max_depth_m,
            })
        } else {
            None
        };
        let pf = PosedFrame {
            frame_id: f.frame_id,
            seq_index,
            timestamp_ns: f.timestamp_ns,
            split,
            rgb,
            camera,
            source_camera,
            position,
            rotation,
            depth,
            normal: None,
            sparse_points: None,
            pose_source: "exoego_rrd".into(),
        };
        if split == FrameSplit::Holdout {
            holdout.push(pf);
        } else {
            train.push(pf);
        }
    }
    ensure!(!holdout.is_empty(), "exoego dataset has no holdout frames");
    Ok(ExoEgoDataset {
        train: FrameSource::from_frames(train)?,
        holdout,
    })
}
