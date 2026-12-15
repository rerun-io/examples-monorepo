//! Holdout-only comparison of raw PLY renders in native and rectified cameras.

use crate::{
    camera::{build_brush_camera, camera_model, unproject_pixel},
    dataset::{CameraModelKind, DatasetManifest, DepthCameraSpec, FrameSplit, load_frame},
    metrics,
};
use anyhow::{Result, ensure};
use brush_render::{TextureMode, gaussian_splats::Splats, render_splats};
use burn::tensor::s;
use glam::{DMat4, DVec3, Vec3, uvec2};
use serde::Serialize;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Region {
    Inner,
    Outer,
    Excluded,
}

#[derive(Default)]
struct Samples {
    pixels: usize,
    squared_error: f64,
    channels: usize,
    similarity: f64,
}

impl Samples {
    fn psnr(&self) -> f64 {
        -10. * (self.squared_error / (3 * self.pixels) as f64).log10()
    }
    fn ssim(&self) -> f64 {
        self.similarity / self.channels as f64
    }
}

// Same RGB, sigma 1.5, population moments and dynamic range as metrics::evaluate.
// Reject a window if any of its 121 pixels lies outside the center region.
fn quality(mask: &[Region], width: usize, pred: &[f32], gt: &[f32]) -> [Samples; 2] {
    let mut scores = [Samples::default(), Samples::default()];
    let mut kernel: [f64; 11] =
        std::array::from_fn(|i| (-0.5 * ((i as f64 - 5.) / 1.5).powi(2)).exp());
    let norm = kernel.iter().sum::<f64>();
    kernel.iter_mut().for_each(|x| *x /= norm);
    let mut rows = vec![[[0.; 5]; 3]; 11 * width];
    let mut regions = vec![Region::Excluded; 11 * width];
    for (i, &region) in mask.iter().enumerate() {
        let slot = i % rows.len();
        regions[slot] = Region::Excluded;
        if region == Region::Excluded {
            continue;
        }
        let score = &mut scores[region as usize];
        score.pixels += 1;
        for c in 0..3 {
            score.squared_error += (pred[3 * i + c] as f64 - gt[3 * i + c] as f64).powi(2);
        }
        if i % width < 10 || !mask[i - 10..=i].iter().all(|&r| r == region) {
            continue;
        }
        regions[slot] = region;
        rows[slot] = [[0.; 5]; 3];
        for (k, weight) in kernel.iter().enumerate() {
            for c in 0..3 {
                let j = 3 * (i - k) + c;
                let (x, y) = (pred[j] as f64, gt[j] as f64);
                for (sum, value) in rows[slot][c].iter_mut().zip([x, y, x * x, y * y, x * y]) {
                    *sum += weight * value;
                }
            }
        }
        if i < 10 * width {
            continue;
        }
        let slots: [usize; 11] = std::array::from_fn(|k| (i - k * width) % rows.len());
        if !slots.iter().all(|&s| regions[s] == region) {
            continue;
        }
        for c in 0..3 {
            let mut moments = [0.; 5];
            for (s, weight) in slots.into_iter().zip(kernel) {
                for (sum, value) in moments.iter_mut().zip(rows[s][c]) {
                    *sum += weight * value;
                }
            }
            let [x, y, xx, yy, xy] = moments;
            score.similarity += (2. * x * y + 0.0001) * (2. * (xy - x * y) + 0.0009)
                / ((x * x + y * y + 0.0001) * (xx - x * x + yy - y * y + 0.0009));
            score.channels += 1;
        }
    }
    scores
}

fn validate_split(m: &DatasetManifest) -> Result<()> {
    let held = m.holdout_records();
    ensure!(
        !held.is_empty() && held.len() == m.num_holdout,
        "invalid holdout count"
    );
    for h in held {
        ensure!(
            m.frames
                .iter()
                .filter(|r| r.frame_id == h.frame_id
                    || r.timestamp_ns == h.timestamp_ns
                    || r.image_path == h.image_path)
                .count()
                == 1,
            "ambiguous holdout frame {}",
            h.frame_id
        );
    }
    Ok(())
}

fn validate_pair(source: &DatasetManifest, target: &DatasetManifest) -> Result<f64> {
    validate_split(source)?;
    validate_split(target)?;
    ensure!(
        target.camera_model == CameraModelKind::Pinhole && target.num_holdout == source.num_holdout,
        "expected matching pinhole holdouts"
    );
    let mut alignment = DMat4::IDENTITY;
    if let Some(d) = &source.depth_camera {
        ensure!(
            (d.width, d.height) == (target.width, target.height)
                && [
                    d.fx - target.fx,
                    d.fy - target.fy,
                    d.cx - target.cx,
                    d.cy - target.cy
                ]
                .iter()
                .all(|v| v.abs() < 1e-6),
            "target differs from depth calibration"
        );
        alignment = DMat4::from_cols_array(&d.cam_t_depth_cam).transpose();
    }
    let mut residual = 0_f64;
    for t in target.holdout_records() {
        let s = source
            .frames
            .iter()
            .find(|r| {
                r.frame_id == t.frame_id
                    && r.timestamp_ns == t.timestamp_ns
                    && r.split == FrameSplit::Holdout
            })
            .ok_or_else(|| anyhow::anyhow!("unmatched holdout {}", t.frame_id))?;
        let expected = DMat4::from_cols_array(&s.world_t_cam).transpose() * alignment;
        let actual = DMat4::from_cols_array(&t.world_t_cam).transpose();
        ensure!(
            expected.is_finite() && expected.abs_diff_eq(actual, 1e-5),
            "inconsistent rectified pose {}",
            t.frame_id
        );
        for v in (expected - actual).to_cols_array() {
            residual = residual.max(v.abs());
        }
    }
    Ok(residual)
}

// Integer pixel centers, as in seeding::seed. Only coincident cameras have
// a depth-independent correspondence for every RGB ray.
fn depth_index(d: &DepthCameraSpec, ray: DVec3) -> Option<usize> {
    // Reading row-major cam_T_depth_cam as columns gives its inverse rotation.
    let p = DMat4::from_cols_array(&d.cam_t_depth_cam).transform_vector3(ray);
    if p.z <= 0. {
        return None;
    }
    let u = (d.fx * p.x / p.z + d.cx).round();
    let v = (d.fy * p.y / p.z + d.cy).round();
    if !(0.0..d.width as f64).contains(&u) || !(0.0..d.height as f64).contains(&v) {
        return None;
    }
    Some(v as usize * d.width as usize + u as usize)
}

#[derive(Serialize, Default)]
pub struct Ring {
    pixels_per_frame: usize,
    pixel_fraction: f64,
    depth_valid_fraction: f64,
    mean_psnr_db: f64,
    mean_ssim: f64,
}

#[derive(Serialize)]
pub struct Rings {
    inner_mask: Ring,
    outer_ring_mask: Option<Ring>,
    excluded_pixels_per_frame: usize,
}

/// Project native pixel centers into the full rectangular stereo footprint.
/// For KB4, clip the peripheral ring at half the stated horizontal opening
/// angle. The corners of a square sensor extend beyond that cone.
pub async fn rings(
    m: &DatasetManifest,
    root: &Path,
    splats: &Splats,
    valid_mask: Option<&Path>,
) -> Result<Rings> {
    validate_split(m)?;
    let d = m
        .depth_camera
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("ring analysis needs a rectified depth camera"))?;
    let transform = DMat4::from_cols_array(&d.cam_t_depth_cam).transpose();
    ensure!(
        d.camera_model == CameraModelKind::Pinhole
            && transform.w_axis.abs_diff_eq(glam::DVec4::W, 1e-8)
            && (transform.transpose() * transform).abs_diff_eq(DMat4::IDENTITY, 1e-6),
        "expected co-located rectified depth camera"
    );
    let valid = valid_mask
        .map(image::open)
        .transpose()?
        .map(|img| img.to_luma8());
    let (w, h) = (m.width, m.height);
    ensure!(
        valid.as_ref().is_none_or(|img| img.dimensions() == (w, h)),
        "invalid mask dimensions"
    );
    let model = camera_model(m);
    let cutoff = m.hfov_deg.map(|deg| (0.5 * deg.to_radians()).cos());
    let n = w as usize * h as usize;
    let mut mask = vec![Region::Excluded; n];
    let mut indices = Vec::new();
    for (i, r) in mask.iter_mut().enumerate() {
        if valid.as_ref().is_some_and(|img| img.as_raw()[i] == 0) {
            continue;
        }
        let Some(ray) = unproject_pixel(
            model,
            m.fx,
            m.fy,
            m.cx,
            m.cy,
            (i % w as usize) as f64,
            (i / w as usize) as f64,
        ) else {
            continue;
        };
        if let Some(j) = depth_index(d, ray) {
            *r = Region::Inner;
            indices.push(j);
        } else if m.camera_model != CameraModelKind::Kb4 || cutoff.is_none_or(|z| ray.z >= z) {
            *r = Region::Outer;
        }
    }
    let mut totals = [Ring::default(), Ring::default()];
    for record in m.holdout_records() {
        let frame = load_frame(root, record, false)?;
        ensure!(
            frame.record.split == FrameSplit::Holdout
                && (frame.width, frame.height) == (w, h)
                && (frame.depth_width, frame.depth_height) == (d.width, d.height),
            "invalid holdout"
        );
        let camera = build_brush_camera(m, frame.position, frame.rotation);
        let (image, _) = render_splats(
            splats.clone(),
            &camera,
            uvec2(w, h),
            Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        let pred = image
            .slice(s![.., .., 0..3])
            .clamp(0., 1.)
            .into_data_async()
            .await?
            .try_into_vec::<f32>()?;
        let gt: Vec<_> = frame.rgb.iter().map(|&v| v as f32 / 255.).collect();
        let depth_count = indices.iter().filter(|&&i| frame.depth_m[i] > 0.).count();
        totals[0].depth_valid_fraction += depth_count as f64;
        for (total, score) in totals
            .iter_mut()
            .zip(quality(&mask, w as usize, &pred, &gt))
        {
            if score.pixels == 0 {
                continue;
            }
            ensure!(
                score.channels > 0 && score.psnr().is_finite() && score.ssim().is_finite(),
                "no usable SSIM windows or invalid ring metrics"
            );
            total.pixels_per_frame = score.pixels;
            total.pixel_fraction = score.pixels as f64 / n as f64;
            total.mean_psnr_db += score.psnr();
            total.mean_ssim += score.ssim();
        }
    }
    for r in &mut totals {
        if r.pixels_per_frame == 0 {
            continue;
        }
        r.depth_valid_fraction /= r.pixels_per_frame as f64 * m.num_holdout as f64;
        r.mean_psnr_db /= m.num_holdout as f64;
        r.mean_ssim /= m.num_holdout as f64;
    }
    let [inner, outer] = totals;
    ensure!(inner.pixels_per_frame > 0, "no overlap");
    Ok(Rings {
        excluded_pixels_per_frame: n - inner.pixels_per_frame - outer.pixels_per_frame,
        inner_mask: inner,
        outer_ring_mask: (outer.pixels_per_frame > 0).then_some(outer),
    })
}

#[derive(Serialize)]
struct Mean {
    psnr_db: f64,
    ssim: f64,
}

#[derive(Serialize)]
pub struct Matched {
    target: String,
    width: u32,
    height: u32,
    holdouts: usize,
    max_pose_abs_error: f64,
    source_map: Mean,
    rectified_map: Option<Mean>,
}

/// Both PLYs use the target camera, poses and pixels without resampling.
/// A PLY does not store the trainer's learned photometric parameters.
pub async fn matched(
    source: &DatasetManifest,
    root: &Path,
    map: &Splats,
    reference: Option<&Splats>,
) -> Result<Matched> {
    let target = DatasetManifest::load(root)?;
    let max_pose_abs_error = validate_pair(source, &target)?;
    let score = async |splats: &Splats| -> Result<Mean> {
        let result = metrics::evaluate(&target, root, splats, None, None, None).await?;
        Ok(Mean {
            psnr_db: result.mean_psnr_db,
            ssim: result.mean_ssim,
        })
    };
    Ok(Matched {
        target: target.dataset.clone(),
        width: target.width,
        height: target.height,
        holdouts: target.num_holdout,
        max_pose_abs_error,
        source_map: score(map).await?,
        rectified_map: match reference {
            Some(s) => Some(score(s).await?),
            None => None,
        },
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_do_not_leak_between_rings() {
        let mask: Vec<_> = (0..22 * 11)
            .map(|i| {
                if i % 22 < 11 {
                    Region::Inner
                } else {
                    Region::Outer
                }
            })
            .collect();
        let reference = vec![0.; mask.len() * 3];
        let pred: Vec<_> = mask
            .iter()
            .flat_map(|r| [if *r == Region::Inner { 0.1 } else { 1. }; 3])
            .collect();
        let [inside, outside] = quality(&mask, 22, &pred, &reference);
        assert!((inside.psnr() - 20.).abs() < 1e-5);
        assert_eq!(outside.psnr(), 0.);
        assert!((outside.ssim() - 0.0001 / 1.0001).abs() < 1e-10);
        assert_eq!(inside.channels, 3);
    }
    #[test]
    fn rejects_target_holdout_present_in_source_training() {
        let mut camera: DatasetManifest = serde_json::from_str(
            r#"{
            "dataset":"tiny","camera_model":"pinhole","width":16,"height":16,
            "fx":10,"fy":10,"cx":8,"cy":8,"baseline_m":0.1,
            "depth_source":"test","pose_source":"test","num_train":0,"num_holdout":1,
            "frames":[{"frame_id":1,"seq_index":0,"timestamp_ns":3,"split":"holdout",
            "image_path":"1","depth_path":"d","pose_source":"test",
            "world_T_cam":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}]}"#,
        )
        .unwrap();
        let target = camera.clone();
        assert_eq!(validate_pair(&camera, &target).unwrap(), 0.);
        let mut train = camera.frames[0].clone();
        train.split = FrameSplit::Train;
        train.frame_id = 2;
        camera.frames.push(train);
        camera.num_train = 1;
        assert!(validate_pair(&camera, &target).is_err());
    }
    #[test]
    fn depth_support_uses_inverse_rotation_and_clips_behind_camera() {
        let depth = DepthCameraSpec {
            camera_model: CameraModelKind::Pinhole,
            width: 3,
            height: 3,
            fx: 5.,
            fy: 5.,
            cx: 1.,
            cy: 1.,
            cam_t_depth_cam: [
                0., 0., 1., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 1.,
            ],
        };
        assert_eq!(depth_index(&depth, DVec3::X), Some(4));
        assert_eq!(depth_index(&depth, -DVec3::X), None);
        assert_eq!(depth_index(&depth, DVec3::X + DVec3::Y), None);
    }
}
