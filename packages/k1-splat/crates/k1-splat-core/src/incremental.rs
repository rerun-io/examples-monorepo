//! Batched incremental mapping. Only train records enter the waiting pool.
pub use crate::bench::{StepBenchmark, bench_step_with_ppisp};
use crate::{
    camera::build_brush_camera,
    dataset::{DatasetManifest, LoadedFrame, load_frame},
    fast_train::{Density, FastTrainPreset, StbnMask},
    map::Map,
    photometric::{PhotometricMode, PhotometricModel},
    pose_opt::PoseRefiner,
    ppisp::{PpispConfig, PpispModel},
    seeding::{Occupancy, Seed, SeedRays, seed_with_stride_and_mask, warp_depth_to_raw_inv_depth},
    thermal::{ThermalBand, ThermalBudgetConfig, ThermalGovernor, read_gpu_temp_c},
};
use anyhow::{Context, Result, ensure};
use brush_render::{
    TextureMode,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, Splats},
    render_splats,
    shaders::SH_C0,
};
use burn::{
    module::{Module, Param, ParamId},
    tensor::{Device, Int, Tensor, TensorData, s},
};
use glam::{Mat4, Quat, UVec2, Vec3, uvec2};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;
use std::collections::HashMap;
use std::{
    path::Path,
    time::{Duration, Instant},
};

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
    pub photometric: bool,
    pub photometric_mode: PhotometricMode,
    pub photometric_lr: f32,
    pub eval_vignette: bool,
    pub ppisp: PpispConfig,
    pub mask_path: Option<std::path::PathBuf>,
    pub pose_opt: bool,
    pub lr_pose_opt: f32,
    pub depth_loss_weight: f32,
    pub depth_loss_every: usize,
    pub anti_needle_weight: f32,
    pub max_cov_scale: f32,
    pub max_cov_scale_weight: f32,
    pub seed_stride: usize,
    pub protect_fresh_batches: bool,
    pub lr_schedule: bool,
    pub thermal_duty: Option<f32>,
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
    pub lambda_aniso: f32,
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
            photometric: false,
            photometric_mode: PhotometricMode::Off,
            photometric_lr: 0.001,
            eval_vignette: true,
            ppisp: PpispConfig::default(),
            mask_path: None,
            pose_opt: false,
            lr_pose_opt: 1e-4,
            depth_loss_weight: 0.0,
            depth_loss_every: 4,
            anti_needle_weight: 0.0,
            max_cov_scale: 0.0,
            max_cov_scale_weight: 0.0,
            seed_stride: 1,
            protect_fresh_batches: false,
            lr_schedule: false,
            thermal_duty: None,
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
            lambda_aniso: 0.001,
            profile_stages: false,
        }
    }
}
impl IncrementalConfig {
    /// Resolve the preset once, before applying explicit overrides.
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
}
#[derive(Default, Serialize)]
pub struct TrainingStats {
    pub preset: String,
    pub pixel_density: f32,
    pub ssim_weight: f32,
    pub morton_enabled: bool,
    pub photometric_enabled: bool,
    pub thermal_pauses: usize,
    pub thermal_sleep_ms: f64,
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
    step: Option<usize>,
    train_elapsed_s: Option<f64>,
}

fn targets(values: &[f64]) -> Vec<Target> {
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

fn record_targets(targets: &mut [Target], step: usize, elapsed: f64, psnr: f64) {
    for target in targets {
        if !target.reached && psnr >= target.target_psnr {
            target.reached = true;
            target.step = Some(step);
            target.train_elapsed_s = Some(elapsed);
        }
    }
}

#[derive(Serialize, Default)]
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
        score: &crate::metrics::Evaluation,
    ) {
        if self.checkpoints.last().is_some_and(|c| c.step == step) {
            return;
        }
        record_targets(
            &mut self.time_to_target_psnr,
            step,
            train_elapsed_s,
            score.mean_psnr_db,
        );
        self.checkpoints.push(Checkpoint {
            step,
            train_elapsed_s,
            gaussians,
            holdout_psnr: score.mean_psnr_db,
            holdout_ssim: score.mean_ssim,
        });
    }
}

#[derive(Serialize)]
pub struct PoseRevisionStats {
    pub frames_revised: usize,
    pub gaussians_reanchored: usize,
    pub apply_ms: f64,
}

pub struct Run<'a> {
    pub manifest: &'a DatasetManifest,
    pub root: &'a Path,
    pub start: Instant,
    pub eval: Duration,
    pub progress: Progress,
    pub(crate) stream: Option<crate::live::Stream>,
}

impl<'a> Run<'a> {
    pub fn new(manifest: &'a DatasetManifest, root: &'a Path) -> Self {
        Self {
            manifest,
            root,
            start: Instant::now(),
            eval: Duration::ZERO,
            progress: Progress::default(),
            stream: None,
        }
    }
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed() - self.eval
    }
}

pub(crate) fn pack_pixels(rgb: &[u8], w: u32, h: u32, mask: Option<&[u8]>) -> TensorData {
    let pixels = rgb
        .chunks_exact(3)
        .enumerate()
        .map(|(i, p)| i32::from_le_bytes([p[0], p[1], p[2], mask.map_or(255, |m| m[i])]))
        .collect::<Vec<_>>();
    TensorData::new(pixels, [h as usize, w as usize])
}

pub(crate) struct View {
    pub(crate) frame_id: u32,
    pub(crate) position: Vec3,
    pub(crate) rotation: Quat,
    pub(crate) camera: Camera,
    pub(crate) size: UVec2,
    pub(crate) gt: Tensor<2, Int>,
    pub(crate) half: Option<Tensor<2, Int>>,
    pub(crate) inv_depth: Option<Tensor<2>>,
}

impl View {
    pub(crate) fn new(
        m: &DatasetManifest,
        frame: &LoadedFrame,
        packed: Option<TensorData>,
        pyramid: bool,
        lens_mask: Option<&[u8]>,
        depth_rays: Option<&SeedRays>,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            (frame.width, frame.height) == (m.width, m.height),
            "RGB dimensions inconsistent with manifest"
        );
        let depth_size = m
            .depth_camera
            .as_ref()
            .map_or((m.width, m.height), |d| (d.width, d.height));
        ensure!(
            (frame.depth_width, frame.depth_height) == depth_size,
            "depth dimensions inconsistent with calibration"
        );
        let gt = Tensor::from_data(
            packed.unwrap_or_else(|| pack_pixels(&frame.rgb, m.width, m.height, lens_mask)),
            device,
        );
        let half = if pyramid {
            let rgb = image::RgbImage::from_raw(m.width, m.height, frame.rgb.clone())
                .context("invalid RGB buffer")?;
            let resized = image::imageops::resize(
                &rgb,
                m.width / 2,
                m.height / 2,
                image::imageops::FilterType::Triangle,
            );
            let half_mask = lens_mask.map(|lm| {
                let mask_img =
                    image::GrayImage::from_raw(m.width, m.height, lm.to_vec()).expect("valid mask");
                image::imageops::resize(
                    &mask_img,
                    m.width / 2,
                    m.height / 2,
                    image::imageops::FilterType::Nearest,
                )
                .into_raw()
            });
            Some(Tensor::from_data(
                pack_pixels(
                    resized.as_raw(),
                    m.width / 2,
                    m.height / 2,
                    half_mask.as_deref(),
                ),
                device,
            ))
        } else {
            None
        };
        let inv_depth = if let Some(rays) = depth_rays {
            let inv = warp_depth_to_raw_inv_depth(rays, frame, lens_mask);
            Some(Tensor::<2>::from_data(
                TensorData::new(inv, [m.height as usize, m.width as usize]),
                device,
            ))
        } else {
            None
        };
        Ok(Self {
            frame_id: frame.record.frame_id,
            position: frame.position,
            rotation: frame.rotation,
            camera: build_brush_camera(m, frame.position, frame.rotation),
            size: uvec2(m.width, m.height),
            gt,
            half,
            inv_depth,
        })
    }
}

struct ThermalSchedule {
    governor: ThermalGovernor,
    accounted_until: Instant,
    last_step_ms: f64,
    pauses: usize,
    slept: Duration,
}

impl ThermalSchedule {
    fn pause(&mut self, duration: Duration) {
        if duration.is_zero() {
            return;
        }
        let start = Instant::now();
        std::thread::sleep(duration);
        let idle = start.elapsed();
        self.governor.record_idle(idle);
        self.accounted_until = Instant::now();
        self.pauses += 1;
        self.slept += idle;
    }

    fn ready(&mut self) -> Result<bool> {
        // Age the rolling window across loading, seeding and evaluation gaps.
        self.governor.advance(self.accounted_until.elapsed());
        self.accounted_until = Instant::now();
        let band = self
            .governor
            .update(read_gpu_temp_c(&[]).context("thermal guard requires a readable GPU zone")?);
        if band == ThermalBand::Deferred {
            self.pause(Duration::from_millis(100));
        } else if self.governor.allowed_steps_in_burst(self.last_step_ms) > 0 {
            return Ok(true);
        } else {
            let cooldown = self.governor.cooldown_duration();
            if cooldown.is_zero() {
                // A colder previous burst may still occupy the rolling window.
                // Do not spin indefinitely if one step exceeds even a fresh window.
                ensure!(
                    self.governor.added_gpu_duty() > 0.
                        || self.last_step_ms <= self.governor.allowed_duty_at_temp() * 1000.,
                    "measured step exceeds GPU duty budget"
                );
                self.pause(Duration::from_millis(10));
            } else {
                self.pause(cooldown.min(Duration::from_millis(100)));
            }
        }
        Ok(false)
    }
}

fn anchors(p: &[Vec3], count: usize) -> Vec<usize> {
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

/// Host stage boundaries on the stream clock, excluding evaluation.
#[derive(Default, Clone, Copy)]
pub(crate) struct Admission {
    pub start: Duration,
    pub uploaded: Duration,
    pub prepared: Duration,
    pub seeded: Duration,
    pub trained: Duration,
    pub pruned: Duration,
    pub visible: Duration,
}

fn live_replay_index(step: usize, views: usize) -> usize {
    // A golden-ratio sequence spreads even a short burst across the current
    // trajectory. New admissions change its length without resetting the phase.
    let phase = (step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((phase as u128 * views as u128) >> 64) as usize
}

#[derive(Clone, Default, Serialize)]
pub struct StageProfile {
    pub steps_profiled: usize,
    pub render_fwd_ms: f64,
    pub ppisp_fwd_ms: f64,
    pub loss_fwd_ms: f64,
    pub reg_fwd_ms: f64,
    pub backward_ms: f64,
    pub ppisp_opt_ms: f64,
    pub splat_opt_ms: f64,
    pub total_step_ms: f64,
}

#[derive(Default)]
struct StageAccum {
    steps: usize,
    render_fwd_s: f64,
    ppisp_fwd_s: f64,
    loss_fwd_s: f64,
    reg_fwd_s: f64,
    backward_s: f64,
    ppisp_opt_s: f64,
    splat_opt_s: f64,
    total_s: f64,
}

impl StageAccum {
    fn summarize(&self) -> Option<StageProfile> {
        if self.steps == 0 {
            return None;
        }
        let inv = 1000.0 / self.steps as f64;
        Some(StageProfile {
            steps_profiled: self.steps,
            render_fwd_ms: self.render_fwd_s * inv,
            ppisp_fwd_ms: self.ppisp_fwd_s * inv,
            loss_fwd_ms: self.loss_fwd_s * inv,
            reg_fwd_ms: self.reg_fwd_s * inv,
            backward_ms: self.backward_s * inv,
            ppisp_opt_ms: self.ppisp_opt_s * inv,
            splat_opt_ms: self.splat_opt_s * inv,
            total_step_ms: self.total_s * inv,
        })
    }
}

struct StageTimer(Option<Instant>);

impl StageTimer {
    fn start(enabled: bool, device: &Device) -> Result<Self> {
        if !enabled {
            return Ok(Self(None));
        }
        device.sync()?;
        Ok(Self(Some(Instant::now())))
    }

    fn lap(&mut self, device: &Device, slot: &mut f64) -> Result<()> {
        let Some(mark) = &mut self.0 else {
            return Ok(());
        };
        device.sync()?;
        *slot += mark.elapsed().as_secs_f64();
        *mark = Instant::now();
        Ok(())
    }
}

pub struct IncrementalTrainer {
    train_count: usize,
    batches: usize,
    live_replays: usize,
    last_seed_step: usize,
    config: IncrementalConfig,
    pub(crate) device: Device,
    mean_columns: Tensor<2>,
    fast_rot_scale: Tensor<2>,
    lr: Tensor<2>,
    pub(crate) map: Option<Map>,
    pub(crate) views: Vec<View>,
    masks: [Option<StbnMask>; 2],
    pub(crate) lens_mask: Option<Vec<u8>>,
    rays: Option<SeedRays>,
    depth_rays: Option<SeedRays>,
    occupancy: Option<(usize, Occupancy)>,
    photometric: Option<PhotometricModel>,
    pub(crate) ppisp: Option<PpispModel>,
    pose_refiner: Option<PoseRefiner>,
    thermal: Option<ThermalSchedule>,
    pub(crate) rng: StdRng,
    pub(crate) steps: usize,
    peak: usize,
    render_budgets: crate::render_budget::RenderBudgetCache,
    stage_accum: StageAccum,
}
impl IncrementalTrainer {
    pub fn new(config: IncrementalConfig, device: Device) -> Result<Self> {
        ensure!(
            config.max_gaussians > 0
                && config.max_gaussians <= i32::MAX as usize
                && config.sh_degree <= 3
                && config.max_steps != Some(0)
                && config.target_psnr.iter().all(|x| x.is_finite())
                && matches!(config.pixel_density, 0.25 | 0.5 | 1.)
                && config.ssim_every > 0
                && (0.0..=1.0).contains(&config.ssim_weight)
                && config
                    .thermal_duty
                    .is_none_or(|d| (d as f64 * 1e6).floor() >= 1. && d <= 1.)
                && config.batch_size > 0
                && config.morton_every_batches > 0
                && config.anchors_per_batch > 0
                && config.voxel_size > 0.
                && config.voxel_size.is_finite()
                && config.max_seed_per_anchor > 0,
            "invalid incremental config"
        );
        let (mean, rot, scale) = if config.lr_schedule {
            (0., 0.0015, 0.005)
        } else {
            (0.001, 0.003, 0.015)
        };
        let lr = Tensor::from_floats(
            [[mean, mean, mean, rot, rot, rot, rot, scale, scale, scale]],
            &device,
        );
        let mean_columns = Tensor::from_floats([[1., 1., 1., 0., 0., 0., 0., 0., 0., 0.]], &device);
        let fast_rot_scale = Tensor::from_floats(
            [[0., 0., 0., 0.003, 0.003, 0.003, 0.003, 0.015, 0.015, 0.015]],
            &device,
        );
        let thermal = config.thermal_duty.map(|duty| ThermalSchedule {
            governor: ThermalGovernor::new(ThermalBudgetConfig {
                max_duty_cycle: duty.into(),
                max_gaussians: config.max_gaussians,
                ..Default::default()
            }),
            pauses: 0,
            slept: Duration::ZERO,
            accounted_until: Instant::now(),
            last_step_ms: 1.,
        });
        let seed = config.seed;
        Ok(Self {
            batches: 0,
            train_count: 1,
            live_replays: 0,
            last_seed_step: 0,
            thermal,
            masks: [None, None],
            lens_mask: None,
            rays: None,
            depth_rays: None,
            occupancy: None,
            photometric: None,
            ppisp: None,
            pose_refiner: None,
            config,
            device,
            mean_columns,
            fast_rot_scale,
            lr,
            map: None,
            views: vec![],
            rng: StdRng::seed_from_u64(seed),
            steps: 0,
            peak: 0,
            render_budgets: crate::render_budget::RenderBudgetCache::new(),
            stage_accum: StageAccum::default(),
        })
    }
    pub(crate) fn init_masks(&mut self, size: UVec2) {
        let density = match self.config.pixel_density {
            0.25 => Density::Quarter,
            0.5 => Density::Half,
            _ => Density::Full,
        };
        self.masks[0] = Some(StbnMask::new_with_lens_mask(
            size,
            density,
            self.lens_mask.as_deref(),
            &self.device,
        ));
        if self.config.use_pyramid {
            let half_mask = self.lens_mask.as_ref().map(|lm| {
                let img = image::GrayImage::from_raw(size.x, size.y, lm.clone())
                    .expect("valid lens mask");
                image::imageops::resize(
                    &img,
                    size.x / 2,
                    size.y / 2,
                    image::imageops::FilterType::Nearest,
                )
                .into_raw()
            });
            self.masks[1] = Some(StbnMask::new_with_lens_mask(
                size / 2,
                density,
                half_mask.as_deref(),
                &self.device,
            ));
        }
    }

    async fn burst(
        &mut self,
        run: &mut Run<'_>,
        indices: &[usize],
        steps: usize,
        half: bool,
        idle: bool,
    ) -> Result<()> {
        if self.map.is_none() || steps == 0 {
            return Ok(());
        }
        for &index in indices.iter().cycle().take(steps) {
            if self.config.max_steps == Some(self.steps) {
                break;
            }
            loop {
                if let Some(stream) = &run.stream
                    && (stream.finished() || (idle && stream.capture_ready()))
                {
                    return Ok(());
                }
                if let Some(t) = &mut self.thermal
                    && !t.ready()?
                {
                    continue;
                }
                break;
            }
            let elapsed = self.step(index, half, run.stream.as_mut()).await?;
            if let Some(stream) = &mut run.stream {
                if self.steps.is_multiple_of(32) && !stream.inserting {
                    stream.publish(self)?;
                }
            }
            if let Some(t) = &mut self.thermal {
                t.governor.record_step(elapsed);
                t.accounted_until = Instant::now();
                t.last_step_ms = elapsed.as_secs_f64() * 1000.;
            }
            let interval = self.config.eval_every_steps;
            if interval > 0
                && self.steps.is_multiple_of(interval)
                && self.config.max_steps != Some(self.steps)
            {
                let elapsed = run.elapsed().as_secs_f64();
                let before = Instant::now();
                let score = self.evaluate(run.manifest, run.root).await?;
                run.eval += before.elapsed();
                run.progress.record(
                    self.steps,
                    elapsed,
                    self.splats()?.num_splats() as usize,
                    &score,
                );
            }
        }
        Ok(())
    }

    fn progress(&self) -> f32 {
        self.config.max_steps.map_or_else(
            || self.views.len() as f32 / self.train_count as f32,
            |n| self.steps as f32 / n as f32,
        )
    }

    pub(crate) async fn step(
        &mut self,
        index: usize,
        half: bool,
        stream: Option<&mut crate::live::Stream>,
    ) -> Result<Duration> {
        if self.masks[half as usize].is_none() {
            self.init_masks(self.views[index].size);
        }
        let progress = self.progress();
        let mut timer = StageTimer::start(self.config.profile_stages, &self.device)?;
        let start = Instant::now();
        let map = self.map.as_mut().context("missing training map")?;
        let view = &self.views[index];
        // Brush scales focal length and principal point from normalized camera parameters.
        let (size, gt) = if half {
            (
                view.size / 2,
                view.half.as_ref().context("missing pyramid level")?,
            )
        } else {
            (view.size, &view.gt)
        };
        let mask = self.masks[half as usize]
            .as_ref()
            .context("missing pixel sampler")?;
        let mut diff = map.splats.clone().train();
        let mut render_splat = diff.clone();
        if let Some(refiner) = &self.pose_refiner {
            let corrected = refiner.apply(diff.transforms.val(), index, view.position);
            render_splat.transforms = Param::initialized(ParamId::new(), corrected);
        }
        // Keep the L1 coefficient fixed. Only the intermittent SSIM term
        // needs inverse-frequency weighting.
        let every = self.config.schedule.ssim_interval(
            self.config.ssim_every,
            u64::from(size.x) * u64::from(size.y),
            progress,
        );
        let ssim = if self.steps.is_multiple_of(every) {
            self.config.ssim_weight * every as f32
        } else {
            0.0
        };
        let tile_bounds = brush_render::render::calc_tile_bounds(size);
        let num_tiles = tile_bounds.x * tile_bounds.y;
        let total_splats = render_splat.num_splats();
        let budget = self.render_budgets.prepare(num_tiles, total_splats);
        // SSIM needs dense halo samples and controller distillation consumes the full image.
        let mut pass = if ssim == 0.
            && mask.prefer_sparse_raster(size)
            && !self
                .ppisp
                .as_ref()
                .is_some_and(|model| model.config().controller)
        {
            mask.l1_pass(gt.clone(), self.steps)
        } else {
            brush_render::gaussian_splats::RasterPass::backward_image()
        };
        if let Some(handle) = &budget {
            pass = pass.with_budget(handle.clone());
        }
        let out = brush_render::bwd::render_splats_with_pass(
            render_splat,
            &view.camera,
            size,
            Vec3::ZERO,
            pass,
        )
        .await;
        if let Some(handle) = &budget {
            self.render_budgets.finish(num_tiles, handle);
        }
        if let Some(stream) = stream {
            stream.complete_pending();
        }
        timer.lap(&self.device, &mut self.stage_accum.render_fwd_s)?;
        let mut ppisp_active = false;
        let mut gain = None;
        let mut update_spatial = false;
        let pred = if let Some(model) = &mut self.ppisp {
            let every = model.config().spatial_update_every.max(1);
            let start_step = if self.config.schedule.early_sensor {
                16
            } else {
                40
            };
            update_spatial =
                self.steps >= start_step && (self.steps < 160 || self.steps.is_multiple_of(every));
            let cfg = model.config();
            ppisp_active =
                self.steps >= start_step && (update_spatial || cfg.exposure || cfg.ccm || cfg.crf);
            if !update_spatial
                && (cfg.vignette || cfg.rim_falloff)
                && !(cfg.exposure || cfg.ccm || cfg.crf)
            {
                gain = Some(model.cached_gain(size.y as usize, size.x as usize, &self.device));
                out.img.clone()
            } else {
                let rgb = model.apply_to_render_cached(
                    out.img.clone().slice(s![.., .., 0..3]),
                    index,
                    update_spatial,
                );
                Tensor::cat(vec![rgb, out.img.clone().slice(s![.., .., 3..4])], 2)
            }
        } else if let Some(model) = &mut self.photometric {
            let update_vig = model.mode() == PhotometricMode::Full
                || (self.steps >= 40 && (self.steps < 160 || self.steps.is_multiple_of(8)));
            let rgb = model.apply_to_render_cached(
                out.img.clone().slice(s![.., .., 0..3]),
                index,
                update_vig,
            );
            Tensor::cat(vec![rgb, out.img.clone().slice(s![.., .., 3..4])], 2)
        } else {
            out.img.clone()
        };
        timer.lap(&self.device, &mut self.stage_accum.ppisp_fwd_s)?;
        let mut loss = mask.loss(
            pred,
            gt.clone(),
            gain,
            self.steps,
            1.0 - self.config.ssim_weight,
            ssim,
        );
        timer.lap(&self.device, &mut self.stage_accum.loss_fwd_s)?;
        if let Some(model) = &self.ppisp
            && ppisp_active
            && let Some(reg) = model.regularization_for_step(self.views.len(), update_spatial)
        {
            loss = loss + reg * 1e-2;
        } else if let Some(model) = &self.photometric
            && model.mode() == PhotometricMode::Full
        {
            loss = loss + model.regularization_loss_active(self.views.len(), true);
        }
        if let Some(refiner) = &self.pose_refiner {
            loss = loss + refiner.prior_loss(self.views.len(), 1e-3);
        }
        // Zero-kernel detached-alpha inverse-depth L1 loss (Stipple Eq. 3, moves means only).
        if !half
            && self.config.depth_loss_weight > 0.0
            && self.config.depth_loss_every > 0
            && self.steps.is_multiple_of(self.config.depth_loss_every)
            && let Some(gt_inv_d) = &view.inv_depth
        {
            let ad = diff.transforms.val().device();
            let means = diff.transforms.val().slice(s![.., 0..3]);
            let cam_pos = Tensor::<1>::from_floats(view.position.to_array(), &ad).reshape([1, 3]);
            let fwd_v = view.rotation * Vec3::Z;
            let cam_fwd = Tensor::<1>::from_floats(fwd_v.to_array(), &ad).reshape([1, 3]);
            let z = ((means - cam_pos) * cam_fwd).sum_dim(1).clamp_min(0.1); // [N, 1]
            // Scale 0.1 / z into (0, 1] so Brush's SH0 clamp never saturates for z >= 0.1 m.
            let scaled_inv_z = z.recip().mul_scalar(0.1);
            let dc = ((scaled_inv_z - 0.5) / SH_C0)
                .unsqueeze_dim::<3>(2)
                .repeat_dim(2, 3);
            let mut depth_splats = diff.clone();
            depth_splats.transforms =
                Param::initialized(ParamId::new(), diff.transforms.val().detach());
            depth_splats.raw_opacities =
                Param::initialized(ParamId::new(), diff.raw_opacities.val().detach());
            depth_splats.sh_coeffs = Param::initialized(ParamId::new(), dc);
            let d_out =
                brush_render::bwd::render_splats(depth_splats, &view.camera, size, Vec3::ZERO)
                    .await;
            let alpha_det = d_out
                .img
                .clone()
                .slice(s![.., .., 3..4])
                .detach()
                .clamp_min(0.05);
            let pred_inv_d = (d_out.img.slice(s![.., .., 0..1]) / alpha_det)
                .mul_scalar(10.0)
                .reshape([size.y as usize, size.x as usize]);
            let gt_d = gt_inv_d.clone().autodiff();
            let valid = gt_inv_d.clone().greater_elem(0.0).float().autodiff();
            let valid_sum = valid.clone().sum().clamp_min(1.0);
            let depth_l1 = ((pred_inv_d - gt_d).abs() * valid).sum() / valid_sum;
            loss = loss + depth_l1 * self.config.depth_loss_weight;
        }
        const NEEDLE_INTERVAL: usize = 8;
        if self.config.anti_needle_weight > 0.0 && self.steps.is_multiple_of(NEEDLE_INTERVAL) {
            // Stipple anti-needle regularizer: max/median - 1 leaves flat planar surfs unpenalized.
            let logs = diff.log_scales();
            let log_max = logs.clone().max_dim(1);
            let log_min = logs.clone().min_dim(1);
            let log_med = logs.sum_dim(1) - log_max.clone() - log_min;
            let ratio = (log_max - log_med).exp();
            loss = loss
                + (ratio - 1.).clamp_min(0.0).mean()
                    * (self.config.anti_needle_weight * NEEDLE_INTERVAL as f32);
        } else if self.config.anti_needle_weight <= 0. && self.config.lambda_aniso > 0. {
            let logs = diff.log_scales();
            let ratio = (logs.clone().max_dim(1) - logs.min_dim(1)).exp();
            loss = loss + (ratio - 1.).mean() * self.config.lambda_aniso;
        }
        if self.config.max_cov_scale > 0.0 && self.config.max_cov_scale_weight > 0.0 {
            let max_s = diff.log_scales().max_dim(1).exp();
            loss = loss
                + (max_s - self.config.max_cov_scale).clamp_min(0.0).mean()
                    * self.config.max_cov_scale_weight;
        }
        timer.lap(&self.device, &mut self.stage_accum.reg_fwd_s)?;
        let mut grads = diff.bwd_validate(loss).await;
        timer.lap(&self.device, &mut self.stage_accum.backward_s)?;
        if let Some(model) = &mut self.ppisp {
            if ppisp_active {
                model.step_optimizer(&mut grads, 1.0);
            }
            if model.config().controller
                && self.steps >= 160
                && self.views.len() >= 4
                && self.steps.is_multiple_of(4)
            {
                let rgb_det = out.img.clone().slice(s![.., .., 0..3]).without_autodiff();
                model.distill_controller(&rgb_det, index);
            }
        } else if let Some(model) = &mut self.photometric {
            let warmup = if self.config.photometric_mode == PhotometricMode::Vignette {
                40
            } else {
                80
            };
            if self.steps >= warmup {
                model.step_optimizer(&mut grads, self.config.photometric_lr);
            }
        }
        if let Some(refiner) = &mut self.pose_refiner
            && self.steps >= 40
        {
            refiner.step_optimizer(&mut grads, self.config.lr_pose_opt);
        }
        timer.lap(&self.device, &mut self.stage_accum.ppisp_opt_s)?;
        let (transform_lr, sh_lr, opacity_lr) = if self.config.schedule.fast_lr {
            let (mean_lr, gain, sh, opacity) = self.config.schedule.rates(progress);
            (
                self.mean_columns.clone() * mean_lr + self.fast_rot_scale.clone() * gain,
                sh,
                opacity,
            )
        } else if self.config.lr_schedule {
            let frac = (self.steps as f32 / 15_000.0).min(1.0);
            let mean_lr = 0.0006 * 0.12_f32.powf(frac);
            (
                self.lr.clone() + self.mean_columns.clone() * mean_lr,
                0.003_f32,
                0.025_f32,
            )
        } else {
            (self.lr.clone(), 0.008_f32, 0.05_f32)
        };
        let (time, transforms) = map.transforms.take(&diff.transforms, &mut grads);
        let (sh_time, sh) = map.sh.take(&diff.sh_coeffs, &mut grads);
        let (opacity_time, opacity) = map.opacity.take(&diff.raw_opacities, &mut grads);
        assert_eq!((sh_time, opacity_time), (time, time));
        let (transforms, sh, opacity) = crate::splat_adam::step_all(
            transforms,
            sh,
            opacity,
            transform_lr,
            sh_lr,
            opacity_lr,
            time as i32,
        );
        map.transforms.put(&mut diff.transforms, time, transforms);
        map.sh.put(&mut diff.sh_coeffs, time, sh);
        map.opacity.put(&mut diff.raw_opacities, time, opacity);
        map.splats = diff.valid();
        timer.lap(&self.device, &mut self.stage_accum.splat_opt_s)?;
        let elapsed = start.elapsed();
        if self.config.profile_stages {
            self.stage_accum.total_s += elapsed.as_secs_f64();
            self.stage_accum.steps += 1;
        }
        self.steps += 1;
        Ok(elapsed)
    }

    pub(crate) fn init(&mut self, m: &DatasetManifest) -> Result<()> {
        let count = m.train_records().len();
        self.train_count = count.max(1);
        ensure!(count > 0, "no training records");
        crate::live::validate_holdout(m)?;
        if let Some(t) = &mut self.thermal {
            while !t.ready()? {}
        }
        if let Some(path) = &self.config.mask_path {
            let mask_img = image::open(path)
                .with_context(|| format!("failed to open mask {}", path.display()))?
                .to_luma8();
            ensure!(
                (mask_img.width(), mask_img.height()) == (m.width, m.height),
                "mask dimensions {}x{} do not match camera {}x{}",
                mask_img.width(),
                mask_img.height(),
                m.width,
                m.height
            );
            self.lens_mask = Some(mask_img.into_raw());
        }
        self.init_masks(uvec2(m.width, m.height));
        self.rays = Some(SeedRays::new(m, self.config.seed_stride));
        if self.config.depth_loss_weight > 0. && self.config.seed_stride > 1 {
            self.depth_rays = Some(SeedRays::new(m, 1));
        }
        let pmode = if self.config.photometric_mode != PhotometricMode::Off {
            self.config.photometric_mode
        } else if self.config.photometric {
            PhotometricMode::Full
        } else {
            PhotometricMode::Off
        };
        self.config.photometric_mode = pmode;
        self.config.photometric = pmode != PhotometricMode::Off;
        if self.config.ppisp.any_enabled() {
            self.ppisp = Some(PpispModel::new(
                count,
                self.config.ppisp,
                Some((m.height as usize, m.width as usize)),
                Some((m.cx as f32, m.cy as f32)),
                &self.device,
            ));
        } else if pmode != PhotometricMode::Off {
            self.photometric = Some(PhotometricModel::with_mode(
                count,
                pmode,
                Some((m.height as usize, m.width as usize)),
                &self.device,
            ));
        }
        if self.config.pose_opt {
            self.pose_refiner = Some(PoseRefiner::new(count, &self.device));
        }
        self.device.sync()?;
        Ok(())
    }

    /// Compile the forward/backward pipelines with an isolated synthetic scene.
    /// No captured pixels, frame poses, optimizer moments or steps carry over.
    pub(crate) async fn warmup(&mut self, m: &DatasetManifest) -> Result<f64> {
        if self.thermal.is_some() {
            return Ok(0.);
        }
        self.device.sync()?;
        let start = Instant::now();
        let size = uvec2(m.width, m.height);
        let black =
            |size: UVec2| Tensor::full([size.y as usize, size.x as usize], -16777216, &self.device);
        self.views.push(View {
            frame_id: 0,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            camera: build_brush_camera(m, Vec3::ZERO, glam::Quat::IDENTITY),
            size,
            gt: black(size),
            half: self.config.use_pyramid.then(|| black(size / 2)),
            inv_depth: (self.config.depth_loss_weight > 0.0)
                .then(|| Tensor::<2>::full([size.y as usize, size.x as usize], 0.5, &self.device)),
        });
        let warmup_n = self.config.max_gaussians.max(256);
        // Step through the paced growth buckets (30%, 50% when >65k, 100%) so CubeCL
        // autotuning never triggers mid-stream as a paced live map crosses size buckets.
        let first_n = crate::fast_schedule::paced_capacity(warmup_n, 0.0)
            .min(warmup_n)
            .max(128);
        let side = (warmup_n as f32).sqrt().ceil() as usize;
        let make_seed = |i: usize| {
            // Irrational-like offset 0.37 keeps every seed off the (0,0) KB4
            // optical axis for both even and odd grid widths.
            let u = ((i % side) as f32 + 0.37) / side.max(1) as f32 - 0.5;
            let v = ((i / side) as f32 + 0.37) / side.max(1) as f32 - 0.5;
            let z = 1.5 + (i % 32) as f32 * 0.15;
            Seed {
                mean: Vec3::new(u * 2.5 * z, v * 2.5 * z, z),
                log_scale: -5.5,
                dc: Vec3::splat(0.1),
                anchor_id: 0,
            }
        };
        let mut seeded = first_n;
        Map::append(
            &mut self.map,
            (0..seeded).map(make_seed).collect(),
            0,
            self.config.sh_degree,
            &self.device,
        );
        self.step(0, false, None).await?;
        if warmup_n > 65_536 {
            let mid_n = (warmup_n / 2).max(seeded);
            if mid_n > seeded {
                Map::append(
                    &mut self.map,
                    (seeded..mid_n).map(make_seed).collect(),
                    1,
                    self.config.sh_degree,
                    &self.device,
                );
                seeded = mid_n;
                self.step(0, false, None).await?;
            }
        }
        if warmup_n > seeded {
            Map::append(
                &mut self.map,
                (seeded..warmup_n).map(make_seed).collect(),
                2,
                self.config.sh_degree,
                &self.device,
            );
        }
        self.steps = 1;
        self.step(0, false, None).await?;
        self.step(0, false, None).await?;
        if self.config.use_pyramid {
            self.step(0, true, None).await?;
        }
        if self.ppisp.is_some() {
            let spatial_every = self.config.ppisp.spatial_update_every.max(1);
            let ssim_every = self
                .config
                .schedule
                .ssim_interval(
                    self.config.ssim_every,
                    u64::from(size.x) * u64::from(size.y),
                    0.0,
                )
                .max(1);
            let active_step = 40usize.div_ceil(ssim_every) * ssim_every;
            self.steps = active_step;
            self.step(0, false, None).await?;
            if ssim_every > 1 {
                self.steps = active_step + 1;
                self.step(0, false, None).await?;
            }
            let post_spatial = 160usize.div_ceil(spatial_every) * spatial_every;
            self.steps = post_spatial;
            self.step(0, false, None).await?;
            self.steps = post_spatial + 1;
            self.step(0, false, None).await?;
            if ssim_every > 1 && spatial_every > ssim_every {
                self.steps = post_spatial + ssim_every;
                self.step(0, false, None).await?;
            }
        } else {
            self.step(0, false, None).await?;
        }
        if (self.config.prune || self.config.use_morton)
            && let Some(map) = &mut self.map
        {
            let keep_budget = map.ids.len().saturating_sub(1).max(1);
            map.prune(keep_budget, self.config.use_morton, self.config.prune, None)
                .await?;
        }
        let (error_map, _) = render_splats(
            self.splats()?.clone(),
            &self.views[0].camera,
            (size / 4).max(UVec2::ONE),
            Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        error_map.into_data_async().await?;
        self.views.clear();
        self.map = None;
        self.steps = 0;
        self.stage_accum = StageAccum::default();
        if self.config.ppisp.any_enabled() {
            self.ppisp = Some(PpispModel::new(
                m.train_records().len(),
                self.config.ppisp,
                Some((m.height as usize, m.width as usize)),
                Some((m.cx as f32, m.cy as f32)),
                &self.device,
            ));
        } else if self.config.photometric_mode != PhotometricMode::Off {
            self.photometric = Some(PhotometricModel::with_mode(
                m.train_records().len(),
                self.config.photometric_mode,
                Some((m.height as usize, m.width as usize)),
                &self.device,
            ));
        }
        if self.config.pose_opt {
            self.pose_refiner = Some(PoseRefiner::new(m.train_records().len(), &self.device));
        }
        self.device.sync()?;
        Ok(start.elapsed().as_secs_f64())
    }

    pub(crate) fn splats(&self) -> Result<&Splats> {
        Ok(&self
            .map
            .as_ref()
            .context("no training depth seeded a map")?
            .splats)
    }

    pub(crate) fn photometric(&self) -> Option<&PhotometricModel> {
        self.photometric.as_ref()
    }

    pub(crate) fn ppisp(&self) -> Option<&PpispModel> {
        self.ppisp.as_ref()
    }

    pub(crate) fn stage_profile(&self) -> Option<StageProfile> {
        self.stage_accum.summarize()
    }

    pub(crate) async fn evaluate(
        &self,
        m: &DatasetManifest,
        root: &Path,
    ) -> Result<crate::metrics::Evaluation> {
        self.device.sync()?;
        let sensor = if let Some(p) = self.ppisp.as_ref() {
            Some(crate::metrics::EvalSensor::Ppisp(p))
        } else {
            self.photometric
                .as_ref()
                .map(crate::metrics::EvalSensor::Legacy)
        };
        let score = crate::metrics::evaluate_with_sensor(
            m,
            root,
            self.splats()?,
            sensor,
            None,
            None,
            false,
        )
        .await?;
        self.device.sync()?;
        Ok(score)
    }

    /// Revise admitted cameras and, optionally, their anchored rows. Duplicate IDs
    /// resolve to the last pose. No row permutation or Adam reset is needed.
    pub async fn apply_pose_revisions(
        &mut self,
        m: &DatasetManifest,
        revisions: &[(u32, Vec3, Quat)],
        reanchor_gaussians: bool,
        repair_steps: usize,
        run: &mut Run<'_>,
    ) -> Result<PoseRevisionStats> {
        self.device.sync()?;
        let start = Instant::now();
        let eval = run.eval;
        let poses: HashMap<_, _> = revisions.iter().map(|&(id, p, q)| (id, (p, q))).collect();
        let mut deltas = HashMap::new();
        let mut revised = Vec::new();
        for (index, v) in self.views.iter_mut().enumerate() {
            let Some(&(p, q)) = poses.get(&v.frame_id) else {
                continue;
            };
            let old = Mat4::from_rotation_translation(v.rotation, v.position);
            let new = Mat4::from_rotation_translation(q, p);
            let delta = new * old.inverse();
            deltas.insert(v.frame_id, (delta, Quat::from_mat4(&delta)));
            revised.push(index);
            v.position = p;
            v.rotation = q;
            v.camera = build_brush_camera(m, p, q);
        }
        let mut gaussians_reanchored = 0;
        if reanchor_gaussians
            && !deltas.is_empty()
            && let Some(map) = self.map.as_mut()
        {
            self.occupancy = None;
            let param = &mut map.splats.transforms;
            let mut data = param.val().into_data_async().await?.try_into_vec::<f32>()?;
            // Brush stores [xyz, wxyz, log_scale_xyz]. Leave the last three columns intact.
            for (row, id) in data.chunks_exact_mut(10).zip(&map.ids) {
                let Some(&(delta, r)) = deltas.get(id) else {
                    continue;
                };
                let mean = delta.transform_point3(Vec3::from_slice(row));
                let q = (r * Quat::from_xyzw(row[4], row[5], row[6], row[3])).normalize();
                row[..3].copy_from_slice(&mean.to_array());
                row[3..7].copy_from_slice(&[q.w, q.x, q.y, q.z]);
                gaussians_reanchored += 1;
            }
            let data = TensorData::new(data, [map.ids.len(), 10]);
            // The map is on the plain device. Brush enables autodiff on train().
            *param = param
                .clone()
                .map(|_| Tensor::from_data(data, &self.device))
                .set_require_grad(true);
        }
        if let Some(refiner) = &mut self.pose_refiner {
            refiner.reset_views(&revised);
        }
        if !revised.is_empty() && repair_steps > 0 {
            self.burst(run, &revised, repair_steps, false, false)
                .await?;
        }
        self.device.sync()?;
        Ok(PoseRevisionStats {
            frames_revised: revised.len(),
            gaussians_reanchored,
            apply_ms: (start.elapsed() - (run.eval - eval)).as_secs_f64() * 1000.,
        })
    }

    pub(crate) async fn refine(&mut self, run: &mut Run<'_>, steps: usize) -> Result<()> {
        if run.stream.is_some() {
            let indices: Vec<_> = (0..steps)
                .map(|i| live_replay_index(self.live_replays + i, self.views.len()))
                .collect();
            let before = self.steps;
            self.burst(run, &indices, steps, false, true).await?;
            self.live_replays += self.steps - before;
            return Ok(());
        }
        if steps == 1 {
            return self
                .burst(run, &[self.steps % self.views.len()], 1, false, false)
                .await;
        }
        let indices: Vec<_> = (0..self.views.len())
            .map(|i| (i + self.steps) % self.views.len())
            .collect();
        self.burst(run, &indices, steps, false, false).await
    }

    pub(crate) async fn admit(
        &mut self,
        run: &mut Run<'_>,
        pool: &[LoadedFrame],
        mut packed: impl Iterator<Item = TensorData>,
    ) -> Result<Admission> {
        let mut timing = Admission {
            start: run.elapsed(),
            ..Default::default()
        };
        self.batches += 1;
        let schedule = self.config.schedule;
        let max_gaussians = self.config.max_gaussians;
        let prune_enabled = self.config.prune;
        let use_pyramid = self.config.use_pyramid;
        let use_morton = self.config.use_morton;
        let morton_every_batches = self.config.morton_every_batches;
        let protect_fresh_batches = self.config.protect_fresh_batches;
        let depth_loss_weight = self.config.depth_loss_weight;
        let anchors_per_batch = self.config.anchors_per_batch;
        let prep_steps = self.config.prep_steps;
        let max_steps = self.config.max_steps;
        let voxel_size = self.config.voxel_size;
        let max_seed_per_anchor = self.config.max_seed_per_anchor;
        let sh_degree = self.config.sh_degree;
        let post_seed_steps = self.config.post_seed_steps;
        let post_prune_steps = self.config.post_prune_steps;
        let m = run.manifest;
        // Limit growth before rendering candidates. Once full, allow the normal
        // temporary 5% overflow so pruning can replace low-opacity splats.
        let live_progress = run
            .stream
            .as_ref()
            .map(|_| (self.views.len() + pool.len()) as f32 / self.train_count as f32);
        let cap = match live_progress {
            Some(t) if schedule.paced_seed => {
                crate::fast_schedule::paced_capacity(max_gaussians, t)
            }
            _ => max_gaussians,
        };
        let budget = if cap < max_gaussians {
            cap
        } else {
            schedule.seed_budget(cap, live_progress, prune_enabled)
        };
        let base = self.views.len();
        for frame in pool {
            ensure!(
                frame.record.split == crate::dataset::FrameSplit::Train,
                "holdout in training pool"
            );
            self.views.push(View::new(
                m,
                frame,
                packed.next(),
                use_pyramid,
                self.lens_mask.as_deref(),
                if depth_loss_weight > 0. {
                    self.depth_rays.as_ref().or(self.rays.as_ref())
                } else {
                    None
                },
                &self.device,
            )?);
        }
        timing.uploaded = run.elapsed();
        let positions: Vec<_> = pool.iter().map(|f| f.position).collect();
        let selected: Vec<_> = anchors(&positions, anchors_per_batch)
            .into_iter()
            .map(|i| i + base)
            .collect();
        self.burst(run, &selected, prep_steps, use_pyramid, false)
            .await?;
        if max_steps == Some(self.steps) {
            return Ok(timing);
        }
        timing.prepared = run.elapsed();
        for view in &mut self.views[base..] {
            view.half = None;
        }
        let count = self.map.as_ref().map_or(0, |map| map.ids.len());
        let live = run.stream.is_some();
        // A long replay window can afford fresh candidates even at capacity.
        // Accumulate small increases in capacity between error-map readbacks.
        let seed_due = !live
            || count == 0
            || (count < cap && (cap == max_gaussians || cap - count >= max_seed_per_anchor))
            || self.batches.is_multiple_of(6)
            || self.steps - self.last_seed_step >= 48;
        if seed_due && count < budget {
            self.last_seed_step = self.steps;
            // Reuse cells for short stretches. Bound drift and stale pruned cells
            // with periodic rebuilds, and invalidate immediately on reanchor.
            if !live
                || self
                    .occupancy
                    .as_ref()
                    .is_none_or(|(born, _)| self.batches - born >= 16)
            {
                let mut grid = Occupancy::new(voxel_size);
                if let Some(map) = &self.map {
                    let means = map
                        .splats
                        .means()
                        .into_data_async()
                        .await?
                        .try_into_vec::<f32>()?;
                    for p in means.chunks_exact(3) {
                        grid.insert(Vec3::from_slice(p));
                    }
                }
                self.occupancy = Some((self.batches, grid));
            }
            let (_, grid) = self.occupancy.as_mut().unwrap();
            for (j, &i) in selected.iter().enumerate() {
                let view = &self.views[i];
                let mut limit = max_seed_per_anchor;
                let size = if live {
                    (view.size / 4).max(UVec2::ONE)
                } else {
                    view.size
                };
                if schedule.dense_seed {
                    limit = crate::fast_schedule::seed_limit(
                        limit,
                        self.map.as_ref().map_or(0, |m| m.ids.len()),
                        max_gaussians,
                    );
                }
                let rgba = if let Some(map) = &self.map {
                    limit = limit.min((budget - map.ids.len()).div_ceil(selected.len() - j));
                    if limit == 0 {
                        break;
                    }
                    let (img, _) = render_splats(
                        map.splats.clone(),
                        &view.camera,
                        size,
                        Vec3::ZERO,
                        None,
                        TextureMode::Float,
                    )
                    .await;
                    Some(img.into_data_async().await?.try_into_vec::<f32>()?)
                } else {
                    limit = limit.min(budget);
                    None
                };
                let added = seed_with_stride_and_mask(
                    self.rays.as_ref().context("missing seed calibration")?,
                    &pool[i - base],
                    rgba.as_deref().map(|pixels| (pixels, size.x, size.y)),
                    self.lens_mask.as_deref(),
                    grid,
                    limit,
                    &mut self.rng,
                );
                Map::append(&mut self.map, added, self.batches, sh_degree, &self.device);
            }
        }
        timing.seeded = run.elapsed();
        // Candidates stay private until the requested steps and budget pass finish.
        if let Some(stream) = &mut run.stream {
            stream.inserting = true;
        }
        self.burst(run, &selected, post_seed_steps, false, false)
            .await?;
        timing.trained = run.elapsed();
        let Some(map) = self.map.as_mut() else {
            ensure!(run.stream.is_none(), "batch did not seed a visible map");
            return Ok(timing);
        };
        self.peak = self.peak.max(map.ids.len());
        let morton = use_morton && self.batches.is_multiple_of(morton_every_batches);
        let prune = prune_enabled && map.ids.len() > max_gaussians;
        let protect_since = protect_fresh_batches.then(|| self.batches.saturating_sub(3));
        if morton || prune {
            map.prune(max_gaussians, morton, prune, protect_since)
                .await?;
            timing.pruned = run.elapsed();
        } else {
            timing.pruned = timing.trained;
        }
        if let Some(stream) = &mut run.stream {
            stream.inserting = false;
            stream.admitted = self.views.len();
            stream.publish(self)?;
            timing.visible = run.elapsed();
        }
        if post_prune_steps == 0 {
            return Ok(timing);
        }
        // Every new view supervises the map, then replay older keyframes.
        let mut replay: Vec<_> = (0..base).collect();
        replay.shuffle(&mut self.rng);
        let active: Vec<_> = (base..self.views.len()).chain(replay).collect();
        self.burst(run, &active, post_prune_steps, false, false)
            .await?;

        Ok(timing)
    }

    pub async fn train(
        mut self,
        m: &DatasetManifest,
        root: &Path,
        htp: bool,
        max_frames: Option<usize>,
        log: Option<&rerun::RecordingStream>,
    ) -> Result<TrainingResult> {
        self.init(m)?;
        let cfg = self.config.clone();
        let mut records = m.train_records();
        records.truncate(max_frames.unwrap_or(usize::MAX));
        self.train_count = records.len().max(1);
        let mut run = Run {
            progress: Progress {
                time_to_target_psnr: targets(&cfg.target_psnr),
                ..Default::default()
            },
            ..Run::new(m, root)
        };
        for batch in records.chunks(cfg.batch_size) {
            let pool = batch
                .iter()
                .map(|f| load_frame(root, f, htp))
                .collect::<Result<Vec<_>>>()?;
            self.admit(&mut run, &pool, std::iter::empty()).await?;
            if self.map.is_none() {
                continue;
            }
            if let Some(rec) = log {
                crate::rerun_log::snapshot(
                    rec,
                    m,
                    pool.last().unwrap(),
                    &self.map.as_ref().unwrap().splats,
                    run.elapsed().as_secs_f64() * 1000. / self.steps.max(1) as f64,
                )
                .await?;
            }

            if cfg.max_steps == Some(self.steps) {
                break;
            }
        }
        if let Some(limit) = cfg.max_steps
            && self.map.is_some()
        {
            let remaining = limit - self.steps;
            self.refine(&mut run, remaining).await?;
        }
        self.device.sync()?;
        let map = self.map.context("no training depth seeded a map")?;
        let wall_seconds = run.elapsed().as_secs_f64();
        let train_frames = self.views.len();
        use clap::ValueEnum;
        let stats = TrainingStats {
            preset: cfg.preset.map_or_else(
                || "default".into(),
                |p| p.to_possible_value().unwrap().get_name().to_owned(),
            ),
            pixel_density: cfg.pixel_density,
            ssim_weight: cfg.ssim_weight,
            morton_enabled: cfg.use_morton,
            photometric_enabled: cfg.photometric,
            thermal_pauses: self.thermal.as_ref().map_or(0, |t| t.pauses),
            thermal_sleep_ms: self
                .thermal
                .as_ref()
                .map_or(0., |t| t.slept.as_secs_f64() * 1000.),
            train_frames,
            train_steps: self.steps,
            train_ms_per_step: wall_seconds * 1000. / self.steps.max(1) as f64,
            wall_seconds,
            map_fps: train_frames as f64 / wall_seconds,
            peak_gaussians: self.peak,
            final_gaussians: map.ids.len(),
        };
        Ok(TrainingResult {
            progress: run.progress,
            photometric: self.photometric,
            ppisp: self.ppisp,
            splats: map.splats,
            anchor_ids: map.ids,
            stats,
        })
    }
}

pub struct TrainingResult {
    pub progress: Progress,
    pub photometric: Option<PhotometricModel>,
    pub ppisp: Option<PpispModel>,
    pub splats: Splats,
    pub anchor_ids: Vec<u32>,
    pub stats: TrainingStats,
}

pub async fn save_map(path: &Path, splats: Splats) -> Result<()> {
    std::fs::write(path, brush_serde::splat_to_ply(splats, None).await?)?;
    Ok(())
}
pub async fn load_map(path: &Path, device: &Device) -> Result<Splats> {
    let msg =
        brush_serde::import::load_splat_from_ply(tokio::fs::File::open(path).await?, None).await?;
    ensure!(msg.data.num_splats() > 0, "empty map");
    Ok(msg.data.into_splats(device, SplatRenderMode::Default))
}

#[cfg(test)]
#[path = "incremental_tests.rs"]
mod tests;
