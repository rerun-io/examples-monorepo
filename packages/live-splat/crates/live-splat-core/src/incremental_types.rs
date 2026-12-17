//! Configuration, view packing, progress tracking, and stage profiling for incremental training.

use crate::{
    fast_schedule::FastSchedule,
    fast_train::FastTrainPreset,
    frame::PosedFrame,
    ppisp::{PpispConfig, PpispModel},
    seeding::{SeedRayCache, build_inv_depth_target},
};
use anyhow::{Result, ensure};
use brush_render::{camera::Camera, gaussian_splats::Splats};
use burn::tensor::{Device, Int, Tensor, TensorData};
use glam::{Quat, UVec2, Vec3, uvec2};
use serde::Serialize;
use std::time::{Duration, Instant};

/// External step-pacing hook (e.g. device thermal governor supplied by an edge crate).
pub trait StepPacer: Send {
    fn ready(&mut self) -> Result<bool>;
    fn record_step(&mut self, elapsed: Duration);
    fn pauses(&self) -> usize {
        0
    }
    fn sleep_ms(&self) -> f64 {
        0.0
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SplatLrConfig {
    pub mean_init: f32,
    pub mean_final: f32,
    pub rot: f32,
    pub scale: f32,
    pub sh: f32,
    pub sh_rest_scale: f32,
    pub opacity: f32,
}

impl SplatLrConfig {
    pub(crate) fn at(&self, progress: f32) -> ([f32; 10], f32, f32, f32) {
        let t = progress.clamp(0., 1.);
        let mean = if self.mean_init > 0. && self.mean_final > 0. {
            self.mean_init * (self.mean_final / self.mean_init).powf(t)
        } else {
            self.mean_init * (1. - t) + self.mean_final * t
        };
        let cool = 0.25 + 0.75 * 0.5 * (1. + (std::f32::consts::PI * t).cos());
        let rot = self.rot * cool;
        let scale = self.scale * cool;
        let sh = self.sh * cool;
        let sh_rest = sh * self.sh_rest_scale;
        let opacity = self.opacity * (0.4 + 0.6 * cool);
        (
            [mean, mean, mean, rot, rot, rot, rot, scale, scale, scale],
            sh,
            sh_rest,
            opacity,
        )
    }
}

#[derive(Clone, Serialize)]
pub struct IncrementalConfig {
    pub schedule: crate::fast_schedule::FastSchedule,
    pub lr_override: Option<SplatLrConfig>,
    pub prune: bool,
    pub max_steps: Option<usize>,
    pub eval_every_steps: usize,
    pub target_psnr: Vec<f64>,
    pub preset: Option<FastTrainPreset>,
    pub pixel_density: f32,
    pub ssim_weight: f32,
    pub ssim_every: usize,
    pub use_morton: bool,
    pub morton_every_batches: usize,
    pub use_pyramid: bool,
    pub ppisp: PpispConfig,
    pub force_rim_falloff: bool,
    pub mask_path: Option<std::path::PathBuf>,
    pub pose_opt: bool,
    pub lr_pose_opt: f32,
    pub depth_loss_weight: f32,
    pub depth_loss_every: usize,
    pub surface_loss: Option<crate::surface::SurfaceLossConfig>,
    pub surface_loss_every: usize,
    pub random_background: bool,
    /// Steps per 4x and 2x stage. None keeps the existing live schedule.
    pub downscale_every: Option<usize>,
    pub anti_needle_weight: f32,
    pub max_cov_scale: f32,
    pub max_cov_scale_weight: f32,
    pub seed_stride: usize,
    pub max_gaussians: usize,
    pub sh_degree: u32,
    pub voxel_size: f32,
    pub max_seed_per_anchor: usize,
    pub seed: u64,
    pub batch_size: usize,
    pub anchors_per_batch: usize,
    pub prep_steps: usize,
    pub post_seed_steps: usize,
    pub post_prune_steps: usize,
    pub profile_stages: bool,
}

impl Default for IncrementalConfig {
    fn default() -> Self {
        Self {
            schedule: Default::default(),
            lr_override: None,
            prune: true,
            max_steps: None,
            eval_every_steps: 0,
            target_psnr: vec![],
            preset: None,
            pixel_density: 1.,
            ssim_weight: 0.2,
            ssim_every: 1,
            use_morton: false,
            morton_every_batches: 1,
            use_pyramid: false,
            ppisp: PpispConfig::default(),
            force_rim_falloff: false,
            mask_path: None,
            pose_opt: false,
            lr_pose_opt: 1e-4,
            depth_loss_weight: 0.0,
            depth_loss_every: 4,
            surface_loss: None,
            surface_loss_every: 1,
            random_background: false,
            downscale_every: None,
            anti_needle_weight: 0.0,
            max_cov_scale: 0.0,
            max_cov_scale_weight: 0.0,
            seed_stride: 1,
            max_gaussians: 50000,
            sh_degree: 1,
            voxel_size: 0.05,
            max_seed_per_anchor: 3000,
            seed: 42,
            batch_size: 8,
            anchors_per_batch: 4,
            prep_steps: 6,
            post_seed_steps: 12,
            post_prune_steps: 24,
            profile_stages: false,
        }
    }
}

impl IncrementalConfig {
    pub fn downscale_factor(&self, step: usize) -> u32 {
        self.downscale_every
            .map_or(1, |interval| 4 >> (step / interval).min(2))
    }
    pub fn for_preset(preset: Option<FastTrainPreset>) -> Self {
        let mut config = Self::default();
        if let Some(p) = preset {
            config.preset = preset;
            config.sh_degree = p.sh_degree();
            config.pixel_density = 1. / p.density().stride() as f32;
            config.use_pyramid = p.half_resolution(0, 1);
            config.use_morton = p != FastTrainPreset::Quality;
        }
        config
    }

    /// Canonical live-mode defaults shared by desktop and edge CLIs.
    pub fn for_live(
        preset: Option<FastTrainPreset>,
        max_gaussians: usize,
        fast_converge: bool,
    ) -> Self {
        let mut cfg = Self::for_preset(preset);
        cfg.schedule = FastSchedule {
            fast_converge,
            ..Default::default()
        };
        cfg.max_gaussians = max_gaussians;
        cfg.prep_steps = 0;
        cfg.post_seed_steps = if fast_converge { 0 } else { 2 };
        cfg.post_prune_steps = 0;
        cfg.anchors_per_batch = 1;
        cfg.morton_every_batches = if fast_converge { 16 } else { 4 };
        cfg
    }
}

#[derive(Default, Serialize)]
pub struct TrainingStats {
    pub preset: String,
    pub pixel_density: f32,
    pub ssim_weight: f32,
    pub morton_enabled: bool,
    pub ppisp_enabled: bool,
    pub pacer_pauses: usize,
    pub pacer_sleep_ms: f64,
    pub train_frames: usize,
    pub train_steps: usize,
    pub train_ms_per_step: f64,
    pub wall_seconds: f64,
    pub map_fps: f64,
    pub peak_gaussians: usize,
    pub final_gaussians: usize,
}

#[derive(Serialize)]
pub struct Checkpoint {
    step: usize,
    train_elapsed_s: f64,
    gaussians: usize,
    holdout_psnr: f64,
    holdout_ssim: f64,
}

#[derive(Serialize)]
pub struct Target {
    target_psnr: f64,
    reached: bool,
    pub(crate) step: Option<usize>,
    train_elapsed_s: Option<f64>,
}

pub(crate) fn targets(values: &[f64]) -> Vec<Target> {
    values
        .iter()
        .map(|&target_psnr| Target {
            target_psnr,
            reached: false,
            step: None,
            train_elapsed_s: None,
        })
        .collect()
}

#[derive(Default, Serialize)]
pub struct Progress {
    pub checkpoints: Vec<Checkpoint>,
    pub time_to_target_psnr: Vec<Target>,
}

impl Progress {
    pub fn record(
        &mut self,
        step: usize,
        train_elapsed_s: f64,
        gaussians: usize,
        eval: &crate::metrics::Evaluation,
    ) {
        self.checkpoints.push(Checkpoint {
            step,
            train_elapsed_s,
            gaussians,
            holdout_psnr: eval.mean_psnr_db,
            holdout_ssim: eval.mean_ssim,
        });
        for target in &mut self.time_to_target_psnr {
            if !target.reached && eval.mean_psnr_db >= target.target_psnr {
                target.reached = true;
                target.step = Some(step);
                target.train_elapsed_s = Some(train_elapsed_s);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct StageProfile {
    pub steps: usize,
    pub render_fwd_ms: f64,
    pub ppisp_fwd_ms: f64,
    pub loss_fwd_ms: f64,
    pub reg_fwd_ms: f64,
    pub backward_ms: f64,
    pub ppisp_opt_ms: f64,
    pub splat_opt_ms: f64,
    pub total_ms: f64,
}

#[derive(Default)]
pub(crate) struct StageAccum {
    pub(crate) steps: usize,
    pub(crate) render_fwd_s: f64,
    pub(crate) ppisp_fwd_s: f64,
    pub(crate) loss_fwd_s: f64,
    pub(crate) reg_fwd_s: f64,
    pub(crate) backward_s: f64,
    pub(crate) ppisp_opt_s: f64,
    pub(crate) splat_opt_s: f64,
    pub(crate) total_s: f64,
}

pub(crate) struct StageTimer {
    enabled: bool,
    last: Instant,
}

impl StageTimer {
    pub(crate) fn start(enabled: bool, device: &Device) -> Result<Self> {
        if enabled {
            device.sync()?;
        }
        Ok(Self {
            enabled,
            last: Instant::now(),
        })
    }

    pub(crate) fn lap(&mut self, device: &Device, acc: &mut f64) -> Result<()> {
        if self.enabled {
            device.sync()?;
            let now = Instant::now();
            *acc += (now - self.last).as_secs_f64();
            self.last = now;
        }
        Ok(())
    }
}

impl StageAccum {
    pub(crate) fn mean(&self) -> Option<StageProfile> {
        if self.steps == 0 {
            return None;
        }
        let s = 1000.0 / self.steps as f64;
        Some(StageProfile {
            steps: self.steps,
            render_fwd_ms: self.render_fwd_s * s,
            ppisp_fwd_ms: self.ppisp_fwd_s * s,
            loss_fwd_ms: self.loss_fwd_s * s,
            reg_fwd_ms: self.reg_fwd_s * s,
            backward_ms: self.backward_s * s,
            ppisp_opt_ms: self.ppisp_opt_s * s,
            splat_opt_ms: self.splat_opt_s * s,
            total_ms: self.total_s * s,
        })
    }
}

pub struct TrainingResult {
    pub splats: Splats,
    pub ppisp: Option<PpispModel>,
    pub stats: TrainingStats,
    pub progress: Progress,
    pub stage_profile: Option<StageProfile>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct PoseRevisionStats {
    pub frames_revised: usize,
    pub gaussians_reanchored: usize,
    pub apply_ms: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Admission {
    pub start: Duration,
    pub uploaded: Duration,
    pub prepared: Duration,
    pub seeded: Duration,
    pub trained: Duration,
    pub pruned: Duration,
    pub visible: Duration,
}

pub(crate) struct Run<'a> {
    pub holdout: &'a [PosedFrame],
    pub start: Instant,
    pub eval: Duration,
    pub progress: Progress,
    pub stream: Option<crate::live::Stream>,
}

impl Run<'_> {
    pub(crate) fn elapsed(&self) -> Duration {
        self.start.elapsed().saturating_sub(self.eval)
    }
}

pub(crate) fn pack_pixels(rgb: &[u8], w: u32, h: u32, mask: Option<&[u8]>) -> TensorData {
    let packed: Vec<i32> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .map(|(i, p)| i32::from_le_bytes([p[0], p[1], p[2], mask.map_or(255, |m| m[i])]))
        .collect();
    TensorData::new(packed, [h as usize, w as usize])
}

fn downscale_rgb_box(rgb: &[u8], w: u32, h: u32, factor: u32) -> Vec<u8> {
    let nw = w / factor;
    let nh = h / factor;
    if factor > 1 && w.is_multiple_of(factor) && h.is_multiple_of(factor) {
        let f = factor as usize;
        let area = (f * f) as u32;
        let half = area / 2;
        let sw = w as usize;
        let mut out = vec![0u8; (nw * nh * 3) as usize];
        for y in 0..nh as usize {
            let sy0 = y * f;
            for x in 0..nw as usize {
                let sx0 = x * f;
                let (mut r, mut g, mut b) = (half, half, half);
                for dy in 0..f {
                    let row = (sy0 + dy) * sw + sx0;
                    for dx in 0..f {
                        let base = (row + dx) * 3;
                        r += u32::from(rgb[base]);
                        g += u32::from(rgb[base + 1]);
                        b += u32::from(rgb[base + 2]);
                    }
                }
                let dst = (y * nw as usize + x) * 3;
                out[dst] = (r / area) as u8;
                out[dst + 1] = (g / area) as u8;
                out[dst + 2] = (b / area) as u8;
            }
        }
        return out;
    }
    let img = image::RgbImage::from_raw(w, h, rgb.to_vec()).expect("valid RGB buffer");
    image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle).into_raw()
}

fn downscale_depth_valid(values: &[f32], src: UVec2, dst: UVec2) -> Vec<f32> {
    if src == dst {
        return values.to_vec();
    }
    let (sw, sh) = (src.x as usize, src.y as usize);
    let (dw, dh) = (dst.x as usize, dst.y as usize);
    let mut out = vec![0.0_f32; dw * dh];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut sum = 0.0_f32;
            let mut count = 0u32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    let z = values[row + sx];
                    if z > 0.0 {
                        sum += z;
                        count += 1;
                    }
                }
            }
            if count > 0 {
                out[y * dw + x] = sum / count as f32;
            }
        }
    }
    out
}

fn downscale_normals_valid(normals: &[[f32; 3]], src: UVec2, dst: UVec2) -> Vec<f32> {
    if src == dst {
        return normals.as_flattened().to_vec();
    }
    let (sw, sh) = (src.x as usize, src.y as usize);
    let (dw, dh) = (dst.x as usize, dst.y as usize);
    let mut out = vec![0.0_f32; dw * dh * 3];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let (mut nx, mut ny, mut nz) = (0.0_f32, 0.0_f32, 0.0_f32);
            let mut count = 0u32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    let n = normals[row + sx];
                    let sq = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                    if sq > 0.25 {
                        nx += n[0];
                        ny += n[1];
                        nz += n[2];
                        count += 1;
                    }
                }
            }
            if count > 0 {
                let norm = (nx * nx + ny * ny + nz * nz).sqrt();
                if norm > 1e-6 {
                    let base = (y * dw + x) * 3;
                    out[base] = nx / norm;
                    out[base + 1] = ny / norm;
                    out[base + 2] = nz / norm;
                }
            }
        }
    }
    out
}

pub(crate) struct DepthTarget {
    pub(crate) camera: Camera,
    pub(crate) size: UVec2,
    pub(crate) inv_depth: Tensor<2>,
    pub(crate) weight: Tensor<2>,
}

#[derive(Default)]
pub(crate) struct SurfaceTargets {
    depth: Option<Tensor<3>>,
    prior: Option<Tensor<3>>,
}

pub(crate) struct PreparedViewData {
    pub(crate) gt: TensorData,
    pub(crate) half: Option<TensorData>,
    pub(crate) quarter: Option<TensorData>,
    pub(crate) surface_depth: Option<TensorData>,
    pub(crate) surface_prior: Option<TensorData>,
}

impl SurfaceTargets {
    fn prepare(
        frame: &PosedFrame,
        max_dim: Option<u32>,
        ray_cache: &mut SeedRayCache,
    ) -> Result<(Option<TensorData>, Option<TensorData>)> {
        ensure!(
            frame.camera.is_pinhole(),
            "surface supervision requires a rectified pinhole view"
        );
        let depth = if let Some(obs) = &frame.depth {
            let n = (obs.camera.width * obs.camera.height) as usize;
            ensure!(
                obs.depth_m.len() == n && obs.confidence.as_ref().is_none_or(|c| c.len() == n),
                "invalid depth buffer"
            );
            let aligned_pinhole = obs.rgb_t_depth == glam::Mat4::IDENTITY
                && obs.camera.is_pinhole()
                && frame.camera.is_pinhole()
                && {
                    let (fx0, fy0, cx0, cy0) = frame.camera.intrinsics_xy();
                    let (fx1, fy1, cx1, cy1) = obs.camera.intrinsics_xy();
                    let sx = obs.camera.width as f64 / frame.camera.width as f64;
                    let sy = obs.camera.height as f64 / frame.camera.height as f64;
                    (fx1 - fx0 * sx).abs() < 1e-2
                        && (fy1 - fy0 * sy).abs() < 1e-2
                        && (cx1 - cx0 * sx).abs() < 1e-2
                        && (cy1 - cy0 * sy).abs() < 1e-2
                };
            let (src_size, values): (UVec2, Vec<f32>) = if aligned_pinhole {
                let values = obs
                    .depth_m
                    .iter()
                    .enumerate()
                    .map(|(i, &z)| {
                        if z.is_finite()
                            && z >= obs.min_depth_m
                            && z <= obs.max_depth_m
                            && obs
                                .confidence
                                .as_ref()
                                .is_none_or(|c| c[i] >= obs.min_confidence)
                        {
                            z
                        } else {
                            0.
                        }
                    })
                    .collect();
                (obs.camera.size(), values)
            } else {
                let rays = ray_cache.get_or_build(frame.camera, obs.camera, obs.rgb_t_depth, 1);
                let (cam, inv, _) = build_inv_depth_target(rays, frame, obs, None);
                (
                    cam.size(),
                    inv.into_iter()
                        .map(|d| if d > 0. { 1. / d } else { 0. })
                        .collect(),
                )
            };
            let dst_size = crate::surface::capped_size(src_size, max_dim);
            let values = downscale_depth_valid(&values, src_size, dst_size);
            Some(TensorData::new(
                values,
                [dst_size.y as usize, dst_size.x as usize, 1],
            ))
        } else {
            None
        };
        let prior = if let Some(obs) = &frame.normal {
            ensure!(
                obs.width > 0
                    && obs.height > 0
                    && obs.normal_f32.len() == (obs.width * obs.height) as usize,
                "invalid normal buffer"
            );
            let src_size = uvec2(obs.width, obs.height);
            let dst_size = crate::surface::capped_size(src_size, max_dim);
            let values = downscale_normals_valid(&obs.normal_f32, src_size, dst_size);
            Some(TensorData::new(
                values,
                [dst_size.y as usize, dst_size.x as usize, 3],
            ))
        } else {
            None
        };
        Ok((depth, prior))
    }

    fn from_prepared(
        depth: Option<TensorData>,
        prior: Option<TensorData>,
        device: &Device,
    ) -> Self {
        Self {
            depth: depth.map(|data| Tensor::from_data(data, device)),
            prior: prior.map(|data| Tensor::from_data(data, device)),
        }
    }

    pub(crate) fn at_size(
        &self,
        size: UVec2,
        want_prior: bool,
    ) -> (Option<Tensor<3>>, Option<Tensor<3>>) {
        use burn::tensor::module::{
            CoordinateTransformMode, InterpolateMode, InterpolateOptions, interpolate,
        };
        let resize = |t: Tensor<3>, mode| {
            let [h, w, _] = t.dims();
            let hw = [size.y as usize, size.x as usize];
            if [h, w] == hw {
                return t;
            }
            let input = t.permute([2, 0, 1]).unsqueeze_dim::<4>(0);
            interpolate(input, InterpolateOptions::new(mode).with_output_size(hw))
                .squeeze_dim::<3>(0)
                .permute([1, 2, 0])
        };
        let bilinear = InterpolateMode::Bilinear {
            coordinate_transform: CoordinateTransformMode::HalfPixel,
        };
        let depth = self
            .depth
            .as_ref()
            .map(|z| resize(z.clone(), bilinear).autodiff());
        let prior = self.prior.as_ref().filter(|_| want_prior).map(|n| {
            let valid = n.clone().square().sum_dim(2).greater_elem(0.25);
            let valid = resize(valid.float(), InterpolateMode::Nearest).greater_elem(0.5);
            let n = resize(n.clone(), bilinear);
            crate::surface::normalized(n, 1e-6)
                .mask_fill(valid.bool_not(), 0.)
                .autodiff()
        });
        (depth, prior)
    }
}
pub(crate) struct View {
    pub(crate) frame_id: u32,
    pub(crate) position: Vec3,
    pub(crate) rotation: Quat,
    pub(crate) frame_camera: crate::camera::FrameCamera,
    pub(crate) camera: Camera,
    pub(crate) size: UVec2,
    pub(crate) gt: Tensor<2, Int>,
    pub(crate) half: Option<Tensor<2, Int>>,
    pub(crate) quarter: Option<Tensor<2, Int>>,
    pub(crate) surface: SurfaceTargets,
    pub(crate) depth_target: Option<DepthTarget>,
}

impl View {
    pub(crate) fn prepare_cpu(
        frame: &PosedFrame,
        packed: Option<TensorData>,
        config: &IncrementalConfig,
        lens_mask: Option<&[u8]>,
        ray_cache: &mut SeedRayCache,
    ) -> Result<PreparedViewData> {
        let (w, h) = (frame.width(), frame.height());
        ensure!(
            frame.rgb.len() == (w * h * 3) as usize,
            "invalid RGB buffer"
        );
        let gt = packed.unwrap_or_else(|| pack_pixels(&frame.rgb, w, h, lens_mask));
        let level = |factor: u32| -> Option<TensorData> {
            let size = frame.camera.size() / factor;
            if size.min_element() == 0 {
                return None;
            }
            let resized = downscale_rgb_box(&frame.rgb, w, h, factor);
            let mask = lens_mask.map(|lm| {
                let img = image::GrayImage::from_raw(w, h, lm.to_vec()).expect("valid lens mask");
                image::imageops::resize(&img, size.x, size.y, image::imageops::FilterType::Nearest)
                    .into_raw()
            });
            Some(pack_pixels(&resized, size.x, size.y, mask.as_deref()))
        };
        let progressive =
            config.downscale_every.is_some() || config.schedule.progressive_resolution;
        let half = (progressive || config.use_pyramid)
            .then(|| level(2))
            .flatten();
        let quarter = progressive.then(|| level(4)).flatten();
        let (surface_depth, surface_prior) = if let Some(scfg) = config.surface_loss {
            SurfaceTargets::prepare(frame, scfg.max_dim, ray_cache)?
        } else {
            (None, None)
        };
        Ok(PreparedViewData {
            gt,
            half,
            quarter,
            surface_depth,
            surface_prior,
        })
    }

    pub(crate) fn from_prepared(
        frame: &PosedFrame,
        prepared: PreparedViewData,
        config: &IncrementalConfig,
        lens_mask: Option<&[u8]>,
        ray_cache: &mut SeedRayCache,
        device: &Device,
    ) -> Result<Self> {
        let (w, h) = (frame.width(), frame.height());
        let gt = Tensor::from_data(prepared.gt, device);
        let half = prepared.half.map(|d| Tensor::from_data(d, device));
        let quarter = prepared.quarter.map(|d| Tensor::from_data(d, device));
        let surface =
            SurfaceTargets::from_prepared(prepared.surface_depth, prepared.surface_prior, device);
        let depth_target = if config.depth_loss_weight > 0.
            && let Some(obs) = &frame.depth
        {
            let rays = ray_cache.get_or_build(frame.camera, obs.camera, obs.rgb_t_depth, 1);
            let (dcam, inv, weights) = build_inv_depth_target(rays, frame, obs, lens_mask);
            let brush_dcam = dcam.to_brush_camera(frame.position, frame.rotation)?;
            let dsize = dcam.size();
            Some(DepthTarget {
                camera: brush_dcam,
                size: dsize,
                inv_depth: Tensor::<2>::from_data(
                    TensorData::new(inv, [dsize.y as usize, dsize.x as usize]),
                    device,
                ),
                weight: Tensor::<2>::from_data(
                    TensorData::new(weights, [dsize.y as usize, dsize.x as usize]),
                    device,
                ),
            })
        } else {
            None
        };
        Ok(Self {
            frame_id: frame.frame_id,
            position: frame.position,
            rotation: frame.rotation,
            frame_camera: frame.camera,
            camera: frame
                .camera
                .to_brush_camera(frame.position, frame.rotation)?,
            size: uvec2(w, h),
            gt,
            half,
            quarter,
            surface,
            depth_target,
        })
    }

    pub(crate) fn new(
        frame: &PosedFrame,
        packed: Option<TensorData>,
        config: &IncrementalConfig,
        lens_mask: Option<&[u8]>,
        ray_cache: &mut SeedRayCache,
        device: &Device,
    ) -> Result<Self> {
        let prepared = Self::prepare_cpu(frame, packed, config, lens_mask, ray_cache)?;
        Self::from_prepared(frame, prepared, config, lens_mask, ray_cache, device)
    }
}

pub(crate) fn anchors(p: &[Vec3], count: usize) -> Vec<usize> {
    let mut selected = vec![0];
    while selected.len() < count.min(p.len()) {
        let distance = |i: usize| {
            selected
                .iter()
                .map(|&j| p[i].distance_squared(p[j]))
                .fold(f32::INFINITY, f32::min)
        };
        let next = (0..p.len())
            .filter(|i| !selected.contains(i))
            .max_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .unwrap();
        selected.push(next);
    }
    selected
}

pub(crate) fn live_replay_index(step: usize, views: usize) -> usize {
    let phase = (step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((phase as u128 * views as u128) >> 64) as usize
}

pub(crate) fn lens_for_size(
    mask: Option<&image::GrayImage>,
    size: UVec2,
) -> Option<std::borrow::Cow<'_, [u8]>> {
    use std::borrow::Cow;
    mask.map(|image| {
        if image.dimensions() == (size.x, size.y) {
            Cow::Borrowed(image.as_raw().as_slice())
        } else {
            Cow::Owned(
                image::imageops::resize(
                    image,
                    size.x,
                    size.y,
                    image::imageops::FilterType::Nearest,
                )
                .into_raw(),
            )
        }
    })
}
