//! Strict held-out evaluation (PSNR, SSIM, optional VGG-LPIPS) supporting per-frame cameras.

use crate::{
    frame::{FrameSplit, PosedFrame},
    ppisp::PpispModel,
};
use anyhow::{Result, ensure};
use brush_render::{TextureMode, gaussian_splats::Splats, render_splats};
use burn::tensor::{Tensor, TensorData, s};
use glam::{Vec3, uvec2};
use serde::Serialize;
use std::path::Path;

pub fn require_holdout(split: FrameSplit) {
    assert_eq!(
        split,
        FrameSplit::Holdout,
        "evaluation refuses training frames"
    );
}

pub fn psnr_ssim(a: &[f32], b: &[f32], w: usize, h: usize) -> (f64, f64) {
    assert_eq!(a.len(), w * h * 3);
    assert_eq!(b.len(), a.len());
    assert!(w >= 11 && h >= 11);
    let mse = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = f64::from(*x) - f64::from(*y);
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    let mut kernel = [0.; 11];
    for (i, weight) in kernel.iter_mut().enumerate() {
        let x = i as f64 - 5.;
        *weight = (-x * x / 4.5).exp();
    }
    let norm = kernel.iter().sum::<f64>();
    kernel.iter_mut().for_each(|v| *v /= norm);
    let mut horizontal = Vec::with_capacity(h * (w - 10) * 3);
    for row in 0..h {
        for col in 0..(w - 10) * 3 {
            let mut sum = [0.; 5];
            for (k, weight) in kernel.iter().enumerate() {
                let i = row * w * 3 + col + 3 * k;
                let (x, y) = (f64::from(a[i]), f64::from(b[i]));
                for (s, v) in sum.iter_mut().zip([x, y, x * x, y * y, x * y]) {
                    *s += weight * v;
                }
            }
            horizontal.push(sum);
        }
    }
    let stride = (w - 10) * 3;
    let n = stride * (h - 10);
    let mut ssim = 0.;
    for i in 0..n {
        let mut sum = [0.; 5];
        for (k, weight) in kernel.iter().enumerate() {
            for (s, v) in sum.iter_mut().zip(horizontal[i + k * stride]) {
                *s += weight * v;
            }
        }
        let [x, y, xx, yy, xy] = sum;
        ssim += (2. * x * y + 0.0001) * (2. * (xy - x * y) + 0.0009)
            / ((x * x + y * y + 0.0001) * (xx - x * x + yy - y * y + 0.0009));
    }
    (-10. * mse.log10(), ssim / n as f64)
}

#[derive(Serialize)]
pub struct Score {
    pub frame_id: u32,
    pub psnr_db: f64,
    pub ssim: f64,
    pub lpips: Option<f32>,
}

#[derive(Serialize)]
pub struct Evaluation {
    pub mean_psnr_db: f64,
    pub mean_ssim: f64,
    pub mean_lpips: Option<f32>,
    pub frames: Vec<Score>,
}

pub async fn evaluate_frames(
    holdout: &[PosedFrame],
    splats: &Splats,
    ppisp: Option<&PpispModel>,
    save: Option<&Path>,
    log: Option<&rerun::RecordingStream>,
    with_lpips: bool,
) -> Result<Evaluation> {
    let device = splats.device();
    let model = with_lpips.then(|| lpips::load_vgg_lpips(&device));
    let mut frames = Vec::new();
    if let Some(dir) = save {
        std::fs::create_dir_all(dir)?;
    }
    for frame in holdout {
        require_holdout(frame.split);
        let (w, h) = (frame.width(), frame.height());
        ensure!(w >= 16 && h >= 16, "invalid holdout dimensions");
        let camera = frame
            .camera
            .to_brush_camera(frame.position, frame.rotation)?;
        let (image, _) = render_splats(
            splats.clone(),
            &camera,
            uvec2(w, h),
            Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        let rgb = image.slice(s![.., .., 0..3]);
        let pred = match ppisp {
            Some(s) => s.eval_render_at(rgb, camera.center(uvec2(w, h))),
            None => rgb.clamp(0., 1.),
        };
        let gt: Vec<f32> = frame.rgb.iter().map(|&v| f32::from(v) / 255.).collect();
        let lpips_val = if let Some(ref vgg) = model {
            let reference = Tensor::<4>::from_data(
                TensorData::new(gt.clone(), [1, h as usize, w as usize, 3]),
                &device,
            );
            let value = vgg
                .lpips(pred.clone().unsqueeze_dim::<4>(0), reference)
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?[0];
            ensure!(value.is_finite(), "invalid LPIPS");
            Some(value)
        } else {
            None
        };
        let pred_vec = pred.into_data_async().await?.try_into_vec::<f32>()?;
        let (psnr_db, ssim) = psnr_ssim(&pred_vec, &gt, w as usize, h as usize);
        let bytes: Vec<u8> = pred_vec
            .iter()
            .map(|&v| (v.clamp(0., 1.) * 255.).round() as u8)
            .collect();
        if let Some(dir) = save {
            image::RgbImage::from_raw(w, h, bytes.clone())
                .expect("rgb buffer size")
                .save(dir.join(format!("holdout_{:06}.png", frame.frame_id)))?;
        }
        if let Some(rec) = log {
            rec.set_time_sequence("holdout", frame.frame_id as i64);
            rec.log(
                "eval/gt",
                &rerun::Image::from_rgb24(frame.rgb.clone(), [w, h]),
            )?;
            rec.log("eval/render", &rerun::Image::from_rgb24(bytes, [w, h]))?;
        }
        frames.push(Score {
            frame_id: frame.frame_id,
            psnr_db,
            ssim,
            lpips: lpips_val,
        });
    }
    ensure!(!frames.is_empty(), "no holdout frames provided");
    let count = frames.len() as f64;
    let mean_psnr_db = frames.iter().map(|s| s.psnr_db).sum::<f64>() / count;
    let mean_ssim = frames.iter().map(|s| s.ssim).sum::<f64>() / count;
    let mean_lpips = with_lpips
        .then(|| frames.iter().filter_map(|s| s.lpips).sum::<f32>() / frames.len() as f32);
    Ok(Evaluation {
        mean_psnr_db,
        mean_ssim,
        mean_lpips,
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_holdout_images() {
        let a = vec![0.5f32; 16 * 16 * 3];
        let b = vec![0.4f32; 16 * 16 * 3];
        let (psnr, ssim) = psnr_ssim(&a, &b, 16, 16);
        assert!((psnr - 20.0).abs() < 1e-6);
        assert!(ssim > 0.9 && ssim < 1.0);
    }

    #[test]
    #[should_panic(expected = "evaluation refuses training frames")]
    fn rejects_training_frames() {
        require_holdout(FrameSplit::Train);
    }
}
