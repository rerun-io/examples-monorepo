//! Full-resolution, held-out RGB scores.
use crate::{
    camera::build_brush_camera,
    dataset::{DatasetManifest, load_frame},
};
use crate::{dataset::FrameSplit, photometric::PhotometricModel, ppisp::PpispModel};
use anyhow::{Result, ensure};
use brush_render::{TextureMode, gaussian_splats::Splats, render_splats};
use burn::tensor::{Tensor, TensorData, s};
use glam::{Vec3, uvec2};
use serde::Serialize;
use std::path::Path;

fn require_holdout(split: FrameSplit) {
    assert_eq!(
        split,
        FrameSplit::Holdout,
        "quality metrics require holdout frames"
    );
}

// RGB SSIM with a normalized 11x11 Gaussian (sigma 1.5), valid windows,
// population covariance and unit dynamic range. Use f64 for flat patches.
fn quality(split: FrameSplit, a: &[f32], b: &[f32], w: usize, h: usize) -> (f64, f64) {
    require_holdout(split);
    assert_eq!(a.len(), 3 * w * h);
    assert_eq!(a.len(), b.len());
    let mse = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    let mut kernel: [f64; 11] =
        std::array::from_fn(|i| (-0.5 * ((i as f64 - 5.) / 1.5).powi(2)).exp());
    let norm = kernel.iter().sum::<f64>();
    kernel.iter_mut().for_each(|v| *v /= norm);
    let mut horizontal = Vec::with_capacity(h * (w - 10) * 3);
    for row in 0..h {
        for col in 0..(w - 10) * 3 {
            let mut sum = [0.; 5];
            for (k, weight) in kernel.iter().enumerate() {
                let i = row * w * 3 + col + 3 * k;
                let (x, y) = (a[i] as f64, b[i] as f64);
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

pub async fn evaluate(
    m: &DatasetManifest,
    root: &Path,
    splats: &Splats,
    photometric: Option<&PhotometricModel>,
    save: Option<&Path>,
    log: Option<&rerun::RecordingStream>,
) -> Result<Evaluation> {
    evaluate_with_lpips(m, root, splats, photometric, save, log, true).await
}

pub enum EvalSensor<'a> {
    Legacy(&'a PhotometricModel),
    Ppisp(&'a PpispModel),
}

pub async fn evaluate_with_lpips(
    m: &DatasetManifest,
    root: &Path,
    splats: &Splats,
    photometric: Option<&PhotometricModel>,
    save: Option<&Path>,
    log: Option<&rerun::RecordingStream>,
    with_lpips: bool,
) -> Result<Evaluation> {
    evaluate_with_sensor(
        m,
        root,
        splats,
        photometric.map(EvalSensor::Legacy),
        save,
        log,
        with_lpips,
    )
    .await
}

pub async fn evaluate_with_sensor(
    m: &DatasetManifest,
    root: &Path,
    splats: &Splats,
    sensor: Option<EvalSensor<'_>>,
    save: Option<&Path>,
    log: Option<&rerun::RecordingStream>,
    with_lpips: bool,
) -> Result<Evaluation> {
    let device = splats.device();
    let model = with_lpips.then(|| lpips::load_vgg_lpips(&device));
    let mut frames = vec![];
    if let Some(dir) = save {
        std::fs::create_dir_all(dir)?;
    }
    for record in m.holdout_records() {
        let frame = load_frame(root, record, false)?;
        require_holdout(frame.record.split);
        let (w, h) = (frame.width, frame.height);
        ensure!(
            (w, h) == (m.width, m.height) && w >= 16 && h >= 16,
            "invalid holdout dimensions"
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
        let rgb = image.slice(s![.., .., 0..3]);
        let pred = match sensor {
            Some(EvalSensor::Legacy(s)) => s.eval_render_aligned(rgb),
            Some(EvalSensor::Ppisp(s)) => s.eval_render_aligned(rgb),
            None => rgb.clamp(0., 1.),
        };
        let gt: Vec<_> = frame.rgb.iter().map(|&v| v as f32 / 255.).collect();
        let lpips_val = if let Some(ref vgg) = model {
            let reference = Tensor::<4>::from_data(
                TensorData::new(gt.clone(), [1, h as usize, w as usize, 3]),
                &device,
            );
            let distance = vgg
                .lpips(pred.clone().unsqueeze_dim(0), reference)
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?[0];
            ensure!(distance.is_finite(), "invalid LPIPS");
            Some(distance)
        } else {
            None
        };
        let pixels = pred.into_data_async().await?.try_into_vec::<f32>()?;
        let (psnr_db, ssim) = quality(frame.record.split, &pixels, &gt, w as usize, h as usize);
        ensure!(
            !psnr_db.is_nan() && ssim.is_finite(),
            "invalid image metrics"
        );
        let frame_id = record.frame_id;
        if let Some(dir) = save {
            let mut pair = Vec::with_capacity(2 * gt.len());
            let stride = w as usize * 3;
            for (row, rgb) in frame
                .rgb
                .chunks_exact(stride)
                .zip(pixels.chunks_exact(stride))
            {
                pair.extend_from_slice(row);
                pair.extend(rgb.iter().map(|x| (x * 255.).round() as u8));
            }
            image::save_buffer(
                dir.join(format!("{frame_id:06}.png")),
                &pair,
                w * 2,
                h,
                image::ColorType::Rgb8,
            )?;
        }
        if let Some(rec) = log {
            // Scores are computed after training and indexed by the original capture.
            rec.set_time_sequence("frame", record.seq_index as i64);
            rec.log("quality/psnr_db", &rerun::Scalars::single(psnr_db))?;
        }
        frames.push(Score {
            frame_id,
            psnr_db,
            ssim,
            lpips: lpips_val,
        });
    }
    ensure!(!frames.is_empty(), "no holdout frames");
    let n = frames.len() as f64;
    Ok(Evaluation {
        mean_psnr_db: frames.iter().map(|s| s.psnr_db).sum::<f64>() / n,
        mean_ssim: frames.iter().map(|s| s.ssim).sum::<f64>() / n,
        mean_lpips: frames
            .iter()
            .map(|s| s.lpips)
            .sum::<Option<f32>>()
            .map(|sum| sum / n as f32),
        frames,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[should_panic(expected = "holdout")]
    fn rejects_training_frames() {
        require_holdout(FrameSplit::Train);
    }
    #[test]
    fn constant_holdout_images() {
        let black = vec![0.; 11 * 11 * 3];
        let gray = vec![0.5; 11 * 11 * 3];
        let (psnr, ssim) = quality(FrameSplit::Holdout, &black, &gray, 11, 11);
        assert!((psnr - 6.0206).abs() < 0.0001);
        assert!((ssim - 0.0001 / 0.2501).abs() < 1e-6);
        let (psnr, ssim) = quality(FrameSplit::Holdout, &gray, &gray, 11, 11);
        assert!(psnr.is_infinite());
        assert_eq!(ssim, 1.);
    }
}
