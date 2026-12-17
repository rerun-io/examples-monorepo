//! Configuration, view packing, progress tracking, and stage profiling for incremental training.

use crate::{
    fast_schedule::FastSchedule,
    fast_train::FastTrainPreset,
    frame::PosedFrame,
    ppisp::{PpispConfig, PpispModel},
    seeding::{SeedRayCache, build_inv_depth_target},
};
use anyhow::{Context, Result, ensure};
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

#[derive(Clone, Serialize)]
pub struct IncrementalConfig {
    pub schedule: crate::fast_schedule::FastSchedule,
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
        cfg.schedule = FastSchedule { fast_converge };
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

impl SurfaceTargets {
    fn new(frame: &PosedFrame, ray_cache: &mut SeedRayCache, device: &Device) -> Result<Self> {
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
            let (size, values): (UVec2, Vec<f32>) =
                if obs.camera == frame.camera && obs.rgb_t_depth == glam::Mat4::IDENTITY {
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
                    (frame.camera.size(), values)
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
            Some(Tensor::from_data(
                TensorData::new(values, [size.y as usize, size.x as usize, 1]),
                device,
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
            Some(Tensor::from_data(
                TensorData::new(
                    obs.normal_f32.as_flattened().to_vec(),
                    [obs.height as usize, obs.width as usize, 3],
                ),
                device,
            ))
        } else {
            None
        };
        Ok(Self { depth, prior })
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
    pub(crate) fn new(
        frame: &PosedFrame,
        packed: Option<TensorData>,
        config: &IncrementalConfig,
        lens_mask: Option<&[u8]>,
        ray_cache: &mut SeedRayCache,
        device: &Device,
    ) -> Result<Self> {
        let (w, h) = (frame.width(), frame.height());
        ensure!(
            frame.rgb.len() == (w * h * 3) as usize,
            "invalid RGB buffer"
        );
        let gt = Tensor::from_data(
            packed.unwrap_or_else(|| pack_pixels(&frame.rgb, w, h, lens_mask)),
            device,
        );
        let level = |factor: u32| -> Result<Tensor<2, Int>> {
            let size = frame.camera.size() / factor;
            ensure!(
                size.min_element() > 0,
                "pyramid level exceeds image dimensions"
            );
            let rgb =
                image::RgbImage::from_raw(w, h, frame.rgb.clone()).context("invalid RGB buffer")?;
            let resized = image::imageops::resize(
                &rgb,
                size.x,
                size.y,
                image::imageops::FilterType::Triangle,
            );
            let mask = lens_mask.map(|lm| {
                let img = image::GrayImage::from_raw(w, h, lm.to_vec()).expect("valid lens mask");
                image::imageops::resize(&img, size.x, size.y, image::imageops::FilterType::Nearest)
                    .into_raw()
            });
            Ok(Tensor::from_data(
                pack_pixels(resized.as_raw(), size.x, size.y, mask.as_deref()),
                device,
            ))
        };
        let progressive = config.downscale_every.is_some();
        let half = (progressive || config.use_pyramid)
            .then(|| level(2))
            .transpose()?;
        let quarter = progressive.then(|| level(4)).transpose()?;
        let surface = if config.surface_loss.is_some() {
            SurfaceTargets::new(frame, ray_cache, device)?
        } else {
            SurfaceTargets::default()
        };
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
