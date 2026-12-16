//! Batched incremental mapping. Only train records enter the waiting pool.
use crate::{
    camera::build_brush_camera,
    dataset::{DatasetManifest, LoadedFrame, load_frame},
    fast_train::{
        Density, FastTrainPreset, StbnMask, masked_image_loss_with_alpha, morton_sort_permutation,
    },
    photometric::{PhotometricMode, PhotometricModel},
    pose_opt::PoseRefiner,
    ppisp::{PpispConfig, PpispModel},
    seeding::{Occupancy, Seed, seed, seed_with_stride_and_mask, warp_depth_to_raw_inv_depth},
    thermal::{ThermalBand, ThermalBudgetConfig, ThermalGovernor, read_gpu_temp_c},
};
use anyhow::{Context, Result, ensure};
use brush_render::{
    AlphaMode, TextureMode,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, Splats},
    render_splats,
    shaders::SH_C0,
};
use burn::{
    module::{Module, Param, ParamId},
    optim::{Adam, AdamConfig, AdamState, Optimizer},
    tensor::{Device, Gradients, Int, Tensor, TensorData, s},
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
    pub prune: bool,
    pub max_steps: Option<usize>,
    pub eval_every_steps: usize,
    pub target_psnr: Vec<f64>,
    pub preset: Option<FastTrainPreset>,
    pub pixel_density: f32,
    pub ssim_weight: f32,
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
}
impl Default for IncrementalConfig {
    fn default() -> Self {
        Self {
            prune: true,
            max_steps: None,
            eval_every_steps: 0,
            target_psnr: vec![],
            preset: None,
            pixel_density: 1.,
            ssim_weight: 0.2,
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

struct View {
    frame_id: u32,
    position: Vec3,
    rotation: Quat,
    camera: Camera,
    size: UVec2,
    gt: Tensor<2, Int>,
    half: Option<Tensor<2, Int>>,
    inv_depth: Option<Tensor<2>>,
}

impl View {
    fn new(
        m: &DatasetManifest,
        frame: &LoadedFrame,
        pyramid: bool,
        lens_mask: Option<&[u8]>,
        want_depth: bool,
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
        let pack_rgb_or_rgba = |rgb_buf: &[u8], w: u32, h: u32, mask: Option<&[u8]>| -> Result<Tensor<2, Int>> {
            let dyn_img: image::DynamicImage = if let Some(mask) = mask {
                let mut rgba = Vec::with_capacity((w * h * 4) as usize);
                for (px, &a) in rgb_buf.chunks_exact(3).zip(mask.iter()) {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], a]);
                }
                image::RgbaImage::from_raw(w, h, rgba)
                    .context("invalid RGBA buffer")?
                    .into()
            } else {
                image::RgbImage::from_raw(w, h, rgb_buf.to_vec())
                    .context("invalid RGB buffer")?
                    .into()
            };
            let (packed, _) =
                brush_dataset::scene::view_to_packed_data(dyn_img, AlphaMode::Masked);
            Ok(Tensor::from_data(packed, device))
        };
        let gt = pack_rgb_or_rgba(&frame.rgb, m.width, m.height, lens_mask)?;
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
                let mask_img = image::GrayImage::from_raw(m.width, m.height, lm.to_vec())
                    .expect("valid mask");
                image::imageops::resize(
                    &mask_img,
                    m.width / 2,
                    m.height / 2,
                    image::imageops::FilterType::Nearest,
                )
                .into_raw()
            });
            Some(pack_rgb_or_rgba(
                resized.as_raw(),
                m.width / 2,
                m.height / 2,
                half_mask.as_deref(),
            )?)
        } else {
            None
        };
        let inv_depth = if want_depth {
            let inv = warp_depth_to_raw_inv_depth(m, frame, lens_mask);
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

#[test]
fn anchors_span_batch() {
    let positions = [Vec3::ZERO, Vec3::X, Vec3::X * 5., Vec3::X * 9.];
    assert_eq!(anchors(&positions, 3), [0, 3, 2]);
    assert_eq!(anchors(&positions[..1], 4), [0]);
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

// Parameters, optimizer rows and anchor IDs always share the same ordering.
enum Rows<const D: usize> {
    Append(Tensor<D>),
    Keep(Tensor<1, Int>),
}

#[derive(Default)]
struct Slots<const D: usize>(Option<AdamState<D>>);
impl<const D: usize> Slots<D> {
    fn resize(&mut self, param: &mut Param<Tensor<D>>, rows: Rows<D>) {
        let change = |x: Tensor<D>, moment: bool| match &rows {
            Rows::Append(new) => Tensor::cat(
                vec![
                    x,
                    if moment {
                        new.zeros_like()
                    } else {
                        new.clone()
                    },
                ],
                0,
            ),
            Rows::Keep(keep) => x.select(0, keep.clone()),
        };
        *param = param.clone().map(|x| change(x, false));
        if let Some(state) = self.0.as_mut() {
            let m = &mut state.momentum;
            m.moment_1 = change(m.moment_1.clone(), true);
            m.moment_2 = change(m.moment_2.clone(), true);
        }
    }
    fn step(
        &mut self,
        param: &mut Param<Tensor<D>>,
        adam: &Adam,
        grads: &mut Gradients,
        lr: f64,
        scale: Option<Tensor<D>>,
    ) {
        *param = param.clone().map(|t| {
            let grad = t.grad_remove(grads).expect("missing splat gradient");
            let value = t.inner();
            // Adam on zeros yields the signed update for per-column scaling.
            let (update, state) = adam.step(lr, value.zeros_like(), grad, self.0.take());
            self.0 = state;
            let delta = if let Some(scale) = scale {
                update * scale
            } else {
                update
            };
            Tensor::from_inner(value + delta).require_grad()
        });
    }
}

struct Map {
    splats: Splats,
    ids: Vec<u32>,
    born_batch: Vec<usize>,
    transforms: Slots<2>,
    sh: Slots<3>,
    opacity: Slots<1>,
}
impl Map {
    fn append(
        map: &mut Option<Self>,
        seeds: Vec<Seed>,
        batch: usize,
        degree: u32,
        device: &Device,
    ) {
        let n = seeds.len();
        if n == 0 {
            return;
        }
        let new = Splats::from_raw(
            seeds.iter().flat_map(|s| s.mean.to_array()).collect(),
            [1., 0., 0., 0.].repeat(n),
            seeds.iter().flat_map(|s| [s.log_scale; 3]).collect(),
            seeds.iter().flat_map(|s| s.dc.to_array()).collect(),
            vec![0.; n],
            SplatRenderMode::Default,
            device,
        )
        .with_sh_degree(degree);
        let ids = seeds.into_iter().map(|s| s.anchor_id);
        let born = std::iter::repeat_n(batch, n);
        if let Some(m) = map {
            m.transforms
                .resize(&mut m.splats.transforms, Rows::Append(new.transforms.val()));
            m.sh.resize(&mut m.splats.sh_coeffs, Rows::Append(new.sh_coeffs.val()));
            m.opacity.resize(
                &mut m.splats.raw_opacities,
                Rows::Append(new.raw_opacities.val()),
            );
            m.ids.extend(ids);
            m.born_batch.extend(born);
        } else {
            *map = Some(Self {
                splats: new,
                ids: ids.collect(),
                born_batch: born.collect(),
                transforms: Slots::default(),
                sh: Slots::default(),
                opacity: Slots::default(),
            });
        }
    }
    async fn prune(
        &mut self,
        budget: usize,
        morton: bool,
        prune: bool,
        protect_since_batch: Option<usize>,
    ) -> Result<()> {
        if !prune && !morton {
            return Ok(());
        }
        let mut indices: Vec<_> = (0..self.ids.len()).collect();
        if prune {
            let alpha = self
                .splats
                .opacities()
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?;
            indices.retain(|&i| {
                alpha[i] >= 0.01
                    || protect_since_batch.is_some_and(|b| self.born_batch[i] >= b)
            });
            ensure!(!indices.is_empty(), "all splats transparent");
            if indices.len() > budget {
                if let Some(b_min) = protect_since_batch {
                    let (mut fresh, mut old): (Vec<_>, Vec<_>) =
                        indices.into_iter().partition(|&i| self.born_batch[i] >= b_min);
                    if fresh.len() >= budget {
                        fresh.select_nth_unstable_by(budget, |&a, &b| alpha[b].total_cmp(&alpha[a]));
                        fresh.truncate(budget);
                        indices = fresh;
                    } else {
                        let rem = budget - fresh.len();
                        if old.len() > rem {
                            old.select_nth_unstable_by(rem, |&a, &b| alpha[b].total_cmp(&alpha[a]));
                            old.truncate(rem);
                        }
                        fresh.extend(old);
                        indices = fresh;
                    }
                } else {
                    indices.select_nth_unstable_by(budget, |&a, &b| alpha[b].total_cmp(&alpha[a]));
                    indices.truncate(budget);
                }
            }
        }
        if morton {
            // Compose pruning and Morton ordering before gathering any GPU rows.
            let means = self
                .splats
                .means()
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?;
            let points = means.as_chunks::<3>().0;
            let survivors: Vec<_> = indices.iter().map(|&i| points[i]).collect();
            ensure!(
                survivors.iter().flatten().all(|x| x.is_finite()),
                "nonfinite splat position"
            );
            indices = morton_sort_permutation(&survivors)
                .into_iter()
                .map(|i| indices[i as usize])
                .collect();
        } else if indices.len() == self.ids.len() {
            return Ok(());
        }
        self.ids = indices.iter().map(|&i| self.ids[i]).collect();
        self.born_batch = indices.iter().map(|&i| self.born_batch[i]).collect();
        let data = TensorData::new(
            indices.into_iter().map(|i| i as i32).collect(),
            [self.ids.len()],
        );
        let keep: Tensor<1, Int> = Tensor::from_data(data, &self.splats.device());
        self.transforms
            .resize(&mut self.splats.transforms, Rows::Keep(keep.clone()));
        self.sh
            .resize(&mut self.splats.sh_coeffs, Rows::Keep(keep.clone()));
        self.opacity
            .resize(&mut self.splats.raw_opacities, Rows::Keep(keep.clone()));
        Ok(())
    }
}

/// Stage boundaries on the synchronized stream clock, excluding evaluation.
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

#[test]
fn short_live_replay_spans_the_trajectory() {
    // At 15 Hz there may be only a handful of idle steps between arrivals.
    for start in [0, 37, 110, 1500] {
        let mut quarters = [false; 4];
        for step in start..start + 8 {
            let index = live_replay_index(step, 120);
            quarters[index / 30] = true;
        }
        assert_eq!(quarters, [true; 4]);
    }
}

fn live_replay_index(step: usize, views: usize) -> usize {
    // A golden-ratio sequence spreads even a short burst across the current
    // trajectory. New admissions change its length without resetting the phase.
    let phase = (step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((phase as u128 * views as u128) >> 64) as usize
}

pub struct IncrementalTrainer {
    batches: usize,
    live_replays: usize,
    config: IncrementalConfig,
    device: Device,
    adam: Adam,
    lr: Tensor<2>,
    map: Option<Map>,
    views: Vec<View>,
    masks: [Option<StbnMask>; 2],
    dense_lens_mask: Option<Tensor<3>>,
    lens_mask: Option<Vec<u8>>,
    photometric: Option<PhotometricModel>,
    ppisp: Option<PpispModel>,
    pose_refiner: Option<PoseRefiner>,
    thermal: Option<ThermalSchedule>,
    rng: StdRng,
    pub(crate) steps: usize,
    pub(crate) step_seconds: f64,
    peak: usize,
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
        let lr = Tensor::from_floats(
            [[
                0.001, 0.001, 0.001, 0.003, 0.003, 0.003, 0.003, 0.015, 0.015, 0.015,
            ]],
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
            live_replays: 0,
            thermal,
            masks: [None, None],
            dense_lens_mask: None,
            lens_mask: None,
            photometric: None,
            ppisp: None,
            pose_refiner: None,
            config,
            device,
            adam: AdamConfig::new().with_epsilon(1e-10).build(),
            lr,
            map: None,
            views: vec![],
            rng: StdRng::seed_from_u64(seed),
            steps: 0,
            step_seconds: 0.,
            peak: 0,
        })
    }
    fn init_masks(&mut self, size: UVec2) {
        let density = match self.config.pixel_density {
            0.25 => Density::Quarter,
            0.5 => Density::Half,
            _ => {
                if let Some(lm) = &self.lens_mask {
                    let (w, h) = (size.x as usize, size.y as usize);
                    let valid = lm.iter().filter(|&&v| v > 0).count().max(1);
                    let scale = (w * h) as f32 / valid as f32;
                    let weights: Vec<f32> = lm
                        .iter()
                        .map(|&v| if v > 0 { scale } else { 0.0 })
                        .collect();
                    self.dense_lens_mask = Some(Tensor::from_data(
                        TensorData::new(weights, [h, w, 1]),
                        &self.device,
                    ));
                }
                return;
            }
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
    ) -> Result<()> {
        if self.map.is_none() || steps == 0 {
            return Ok(());
        }
        self.device.sync()?;
        for &index in indices.iter().cycle().take(steps) {
            if self.config.max_steps == Some(self.steps) {
                break;
            }
            loop {
                if run.stream.is_some() {
                    crate::live::checkpoint_if_due(run).await?;
                    if run.stream.as_ref().unwrap().finished() {
                        return Ok(());
                    }
                }
                if let Some(t) = &mut self.thermal
                    && !t.ready()?
                {
                    continue;
                }
                break;
            }
            let elapsed = self.step(index, half).await?;
            if let Some(stream) = &mut run.stream {
                stream.publish(self)?;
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

    async fn step(&mut self, index: usize, half: bool) -> Result<Duration> {
        self.device.sync()?;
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
            .map(|m| m.at(self.steps))
            .or_else(|| (!half).then(|| self.dense_lens_mask.clone()).flatten());
        let mut diff = map.splats.clone().train();
        let mut render_splat = diff.clone();
        if let Some(refiner) = &self.pose_refiner {
            let corrected = refiner.apply(diff.transforms.val(), index, view.position);
            render_splat.transforms = Param::initialized(ParamId::new(), corrected);
        }
        let out = brush_render::bwd::render_splats(render_splat, &view.camera, size, Vec3::ZERO)
            .await;
        let pred = if let Some(model) = &mut self.ppisp {
            let every = model.config().spatial_update_every.max(1);
            let update_spatial =
                self.steps >= 40 && (self.steps < 160 || self.steps.is_multiple_of(every));
            let rgb = model.apply_to_render_cached(
                out.img.clone().slice(s![.., .., 0..3]),
                index,
                update_spatial,
            );
            Tensor::cat(vec![rgb, out.img.clone().slice(s![.., .., 3..4])], 2)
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
        let mut loss = masked_image_loss_with_alpha(
            pred,
            gt.clone(),
            mask,
            self.config.ssim_weight,
            self.lens_mask.is_some(),
        );
        if let Some(model) = &self.ppisp
            && let Some(reg) = model.regularization_loss_active(self.views.len())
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
            depth_splats.transforms = Param::initialized(
                ParamId::new(),
                diff.transforms.val().detach(),
            );
            depth_splats.raw_opacities = Param::initialized(
                ParamId::new(),
                diff.raw_opacities.val().detach(),
            );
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
        if self.config.anti_needle_weight > 0.0 {
            // Stipple anti-needle regularizer: max/median - 1 leaves flat planar surfs unpenalized.
            let logs = diff.log_scales();
            let log_max = logs.clone().max_dim(1);
            let log_min = logs.clone().min_dim(1);
            let log_med = logs.sum_dim(1) - log_max.clone() - log_min;
            let ratio = (log_max - log_med).exp();
            loss = loss + (ratio - 1.).clamp_min(0.0).mean() * self.config.anti_needle_weight;
        } else if self.config.lambda_aniso > 0. {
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
        let mut grads = diff.bwd_validate(loss).await;
        if let Some(model) = &mut self.ppisp {
            if self.steps >= 40 {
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
        let (transform_lr, sh_lr, opacity_lr) = if self.config.lr_schedule {
            let frac = (self.steps as f32 / 15_000.0).min(1.0);
            let mean_lr = 0.0006 * 0.12_f32.powf(frac);
            (
                Tensor::from_floats(
                    [[
                        mean_lr, mean_lr, mean_lr, 0.0015, 0.0015, 0.0015, 0.0015, 0.005, 0.005,
                        0.005,
                    ]],
                    &self.device,
                ),
                0.003,
                0.025,
            )
        } else {
            (self.lr.clone(), 0.008, 0.05)
        };
        map.transforms.step(
            &mut diff.transforms,
            &self.adam,
            &mut grads,
            1.,
            Some(transform_lr),
        );
        map.sh
            .step(&mut diff.sh_coeffs, &self.adam, &mut grads, sh_lr, None);
        map.opacity.step(
            &mut diff.raw_opacities,
            &self.adam,
            &mut grads,
            opacity_lr,
            None,
        );
        map.splats = diff.valid();
        self.device.sync()?;
        let elapsed = start.elapsed();
        self.steps += 1;
        self.step_seconds += elapsed.as_secs_f64();
        Ok(elapsed)
    }

    pub(crate) fn init(&mut self, m: &DatasetManifest) -> Result<()> {
        let count = m.train_records().len();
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
            inv_depth: (self.config.depth_loss_weight > 0.0).then(|| {
                Tensor::<2>::full([size.y as usize, size.x as usize], 0.5, &self.device)
            }),
        });
        // Warm multi-block radix-sort and tile-prefix-sum shaders before frame 0 arrives.
        let warmup_n = self.config.max_gaussians.min(4096).max(256);
        let side = (warmup_n as f32).sqrt().ceil() as usize;
        let seeds = (0..warmup_n)
            .map(|i| Seed {
                mean: Vec3::new(
                    (i % side) as f32 / side as f32 - 0.5,
                    (i / side) as f32 / side as f32 - 0.5,
                    2.,
                ),
                log_scale: -4.,
                dc: Vec3::ZERO,
                anchor_id: 0,
            })
            .collect();
        Map::append(&mut self.map, seeds, 0, self.config.sh_degree, &self.device);
        self.step(0, false).await?;
        if self.config.use_pyramid {
            self.step(0, true).await?;
        }
        self.views.clear();
        self.map = None;
        self.steps = 0;
        self.step_seconds = 0.;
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
            self.burst(run, &revised, repair_steps, false).await?;
        }
        self.device.sync()?;
        Ok(PoseRevisionStats {
            frames_revised: revised.len(),
            gaussians_reanchored,
            apply_ms: (start.elapsed() - (run.eval - eval)).as_secs_f64() * 1000.,
        })
    }

    pub(crate) async fn refine(&mut self, run: &mut Run<'_>, steps: usize) -> Result<()> {
        if steps == 1 {
            let index = if run.stream.is_some() {
                let index = live_replay_index(self.live_replays, self.views.len());
                self.live_replays += 1;
                index
            } else {
                self.steps % self.views.len()
            };
            return self.burst(run, &[index], 1, false).await;
        }
        let indices: Vec<_> = (0..self.views.len())
            .map(|i| (i + self.steps) % self.views.len())
            .collect();
        self.burst(run, &indices, steps, false).await
    }

    pub(crate) async fn admit(
        &mut self,
        run: &mut Run<'_>,
        pool: &[LoadedFrame],
    ) -> Result<Admission> {
        let boundary = |run: &Run<'_>, device: &Device| -> Result<Duration> {
            if run.stream.is_some() {
                device.sync()?;
            }
            Ok(run.elapsed())
        };
        let mut timing = Admission {
            start: boundary(run, &self.device)?,
            ..Default::default()
        };
        self.batches += 1;
        let cfg = self.config.clone();
        let m = run.manifest;
        let budget = if cfg.prune {
            cfg.max_gaussians + cfg.max_gaussians / 20
        } else {
            cfg.max_gaussians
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
                cfg.use_pyramid,
                self.lens_mask.as_deref(),
                cfg.depth_loss_weight > 0.0,
                &self.device,
            )?);
        }
        timing.uploaded = boundary(run, &self.device)?;
        let positions: Vec<_> = pool.iter().map(|f| f.position).collect();
        let selected: Vec<_> = anchors(&positions, cfg.anchors_per_batch)
            .into_iter()
            .map(|i| i + base)
            .collect();
        self.burst(run, &selected, cfg.prep_steps, cfg.use_pyramid)
            .await?;
        if cfg.max_steps == Some(self.steps) {
            return Ok(timing);
        }
        timing.prepared = boundary(run, &self.device)?;
        for view in &mut self.views[base..] {
            view.half = None;
        }
        if self.map.as_ref().is_none_or(|map| map.ids.len() < budget) {
            // Rebuild after optimization so pruned and displaced rows leave no stale cells.
            let mut grid = Occupancy::new(cfg.voxel_size);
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
            for (j, &i) in selected.iter().enumerate() {
                let view = &self.views[i];
                let mut limit = cfg.max_seed_per_anchor;
                let rgba = if let Some(map) = &self.map {
                    limit = limit.min((budget - map.ids.len()).div_ceil(selected.len() - j));
                    if limit == 0 {
                        break;
                    }
                    let (img, _) = render_splats(
                        map.splats.clone(),
                        &view.camera,
                        view.size,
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
                    m,
                    &pool[i - base],
                    rgba.as_deref(),
                    self.lens_mask.as_deref(),
                    &mut grid,
                    limit,
                    cfg.seed_stride,
                    &mut self.rng,
                );
                Map::append(
                    &mut self.map,
                    added,
                    self.batches,
                    cfg.sh_degree,
                    &self.device,
                );
            }
        }
        timing.seeded = boundary(run, &self.device)?;
        // Candidates stay private until the requested steps and budget pass finish.
        if let Some(stream) = &mut run.stream {
            stream.inserting = true;
        }
        self.burst(run, &selected, cfg.post_seed_steps, false)
            .await?;
        timing.trained = boundary(run, &self.device)?;
        let Some(map) = self.map.as_mut() else {
            ensure!(run.stream.is_none(), "batch did not seed a visible map");
            return Ok(timing);
        };
        self.peak = self.peak.max(map.ids.len());
        let morton = cfg.use_morton && self.batches.is_multiple_of(cfg.morton_every_batches);
        let prune = cfg.prune && map.ids.len() > cfg.max_gaussians;
        let protect_since = cfg
            .protect_fresh_batches
            .then(|| self.batches.saturating_sub(3));
        if morton || prune {
            map.prune(cfg.max_gaussians, morton, prune, protect_since)
                .await?;
            timing.pruned = boundary(run, &self.device)?;
        } else {
            timing.pruned = timing.trained;
        }
        if let Some(stream) = &mut run.stream {
            stream.inserting = false;
            stream.admitted = self.views.len();
            stream.publish(self)?;
            timing.visible = run.elapsed();
        }
        if cfg.post_prune_steps == 0 {
            return Ok(timing);
        }
        // Every new view supervises the map, then replay older keyframes.
        let mut replay: Vec<_> = (0..base).collect();
        replay.shuffle(&mut self.rng);
        let active: Vec<_> = (base..self.views.len()).chain(replay).collect();
        self.burst(run, &active, cfg.post_prune_steps, false)
            .await?;

        self.device.sync()?;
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
            self.admit(&mut run, &pool).await?;
            if self.map.is_none() {
                continue;
            }
            if let Some(rec) = log {
                crate::rerun_log::snapshot(
                    rec,
                    m,
                    pool.last().unwrap(),
                    &self.map.as_ref().unwrap().splats,
                    self.step_seconds * 1000. / self.steps.max(1) as f64,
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
            train_ms_per_step: self.step_seconds * 1000. / self.steps.max(1) as f64,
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

#[derive(Serialize)]
pub struct StepBenchmark {
    pub gaussians: usize,
    pub preset: FastTrainPreset,
    pub steps: usize,
    pub warmup: usize,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub num_intersections: f64,
}

/// Fixed topology, full resolution. Each count starts from a fresh map and Adam state.
pub async fn bench_step(
    m: &DatasetManifest,
    root: &Path,
    device: Device,
    counts: &[usize],
    steps: usize,
    warmup: usize,
    preset: FastTrainPreset,
) -> Result<Vec<StepBenchmark>> {
    bench_step_with_ppisp(m, root, device, counts, steps, warmup, preset, PpispConfig::default())
        .await
}

pub async fn bench_step_with_ppisp(
    m: &DatasetManifest,
    root: &Path,
    device: Device,
    counts: &[usize],
    steps: usize,
    warmup: usize,
    preset: FastTrainPreset,
    ppisp: PpispConfig,
) -> Result<Vec<StepBenchmark>> {
    ensure!(
        steps > 0 && !counts.is_empty() && !counts.contains(&0),
        "positive step and Gaussian counts required"
    );
    let mut cfg = IncrementalConfig::for_preset(Some(preset));
    cfg.max_gaussians = *counts.iter().max().unwrap();
    cfg.use_pyramid = false; // No preparatory burst in a fixed-size benchmark.
    cfg.ppisp = ppisp;
    let mut trainer = IncrementalTrainer::new(cfg.clone(), device)?;
    trainer.init_masks(uvec2(m.width, m.height));
    if ppisp.any_enabled() {
        trainer.ppisp = Some(PpispModel::new(
            m.train_records().len().max(1),
            ppisp,
            Some((m.height as usize, m.width as usize)),
            Some((m.cx as f32, m.cy as f32)),
            &trainer.device,
        ));
    }
    let mut grid = Occupancy::new(cfg.voxel_size);
    let mut seeds = Vec::new();
    for record in m.train_records() {
        let frame = load_frame(root, record, false)?;
        trainer
            .views
            .push(View::new(m, &frame, false, None, false, &trainer.device)?);
        seeds.extend(seed(
            m,
            &frame,
            None,
            &mut grid,
            cfg.max_gaussians,
            &mut trainer.rng,
        ));
    }
    ensure!(!seeds.is_empty(), "no training depth for benchmark");
    seeds.shuffle(&mut trainer.rng);
    let mut results = Vec::new();
    for &n in counts {
        trainer.map = None;
        trainer.steps = 0;
        trainer.step_seconds = 0.;
        let exact = seeds.iter().copied().cycle().take(n).collect();
        Map::append(&mut trainer.map, exact, 0, cfg.sh_degree, &trainer.device);
        let map = trainer.map.as_mut().unwrap();
        if cfg.use_morton {
            map.prune(n, true, true, None).await?;
        }
        ensure!(
            map.splats.num_splats() as usize == n,
            "incorrect benchmark size"
        );
        trainer.device.sync()?;
        let mut views = (0..trainer.views.len()).cycle();
        for index in views.by_ref().take(warmup) {
            trainer.step(index, false).await?;
        }
        let mut times = Vec::with_capacity(steps);
        for index in views.take(steps) {
            times.push(trainer.step(index, false).await?.as_secs_f64() * 1000.);
        }
        let splats = &trainer.map.as_ref().unwrap().splats;
        let mut intersections = 0u64;
        for i in 0..5 {
            let view = &trainer.views[i * trainer.views.len() / 5];
            let (_, aux) = render_splats(
                splats.clone(),
                &view.camera,
                view.size,
                Vec3::ZERO,
                None,
                TextureMode::Float,
            )
            .await;
            intersections += u64::from(aux.num_intersections);
        }
        trainer.device.sync()?;
        times.sort_unstable_by(f64::total_cmp);
        results.push(StepBenchmark {
            gaussians: n,
            preset,
            steps,
            warmup,
            median_ms: (times[(steps - 1) / 2] + times[steps / 2]) / 2.,
            mean_ms: times.iter().sum::<f64>() / steps as f64,
            p95_ms: times[(steps * 95).div_ceil(100) - 1],
            num_intersections: intersections as f64 / 5.,
        });
    }
    Ok(results)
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

#[test]
fn preset_defaults() {
    use crate::fast_train::FastTrainPreset::*;
    for (preset, degree, density, pyramid, morton) in [
        (Quality, 3, 1., false, false),
        (Balanced, 1, 0.5, true, true),
        (Ultrafast, 0, 0.25, true, true),
        (K1Mobile, 0, 0.25, true, true),
    ] {
        let cfg = IncrementalConfig::for_preset(Some(preset));
        assert_eq!(cfg.preset, Some(preset));
        assert_eq!(
            (cfg.sh_degree, cfg.pixel_density, cfg.ssim_weight),
            (degree, density, 0.2)
        );
        assert_eq!((cfg.use_pyramid, cfg.use_morton), (pyramid, morton));
    }
}

#[tokio::test]
async fn morton_keeps_splats_moments_and_anchors_aligned() {
    fn slots<const D: usize>(value: Tensor<D>) -> Slots<D> {
        let adam = AdamConfig::new().build();
        Slots(adam.step(0., value.clone(), value, None).1)
    }
    fn rows<const D: usize>(value: Tensor<D>, slots: &Slots<D>) -> [Vec<f32>; 3] {
        let m = &slots.0.as_ref().unwrap().momentum;
        [value, m.moment_1.clone(), m.moment_2.clone()]
            .map(|t| t.into_data().try_into_vec::<f32>().unwrap())
    }
    let device = burn::backend::wgpu::WgpuDevice::default().into();
    let seeds = [3, 1, 2].map(|id| Seed {
        mean: Vec3::X * id as f32,
        dc: Vec3::splat(id as f32 * 0.1),
        log_scale: -(id as f32),
        anchor_id: id,
    });
    let mut map = None;
    Map::append(&mut map, seeds.into(), 0, 1, &device);
    let mut map = map.unwrap();
    map.splats.raw_opacities = map
        .splats
        .raw_opacities
        .map(|_| Tensor::from_floats([0.3, 0.1, 0.2], &device));
    map.transforms = slots(map.splats.transforms.val());
    map.sh = slots(map.splats.sh_coeffs.val());
    map.opacity = slots(map.splats.raw_opacities.val());
    let snapshot = |m: &Map| {
        [
            rows(m.splats.transforms.val(), &m.transforms),
            rows(m.splats.sh_coeffs.val(), &m.sh),
            rows(m.splats.raw_opacities.val(), &m.opacity),
        ]
    };
    let before = snapshot(&map);
    map.prune(3, true, true, None).await.unwrap();
    assert_eq!(map.ids, [1, 2, 3]);
    for (mut expected, actual) in before
        .into_iter()
        .flatten()
        .zip(snapshot(&map).into_iter().flatten())
    {
        let width = expected.len() / 3;
        expected.rotate_left(width);
        assert_eq!(expected, actual);
    }
}

#[test]
fn targets_record_only_the_first_crossing() {
    let mut targets = targets(&[30., 32.]);
    for (step, psnr) in [(100, 29.), (200, 30.), (300, 31.)] {
        record_targets(&mut targets, step, step as f64 / 100., psnr);
    }
    assert_eq!(targets[0].step, Some(200));
    assert_eq!(targets[0].train_elapsed_s, Some(2.));
    assert!(targets[0].reached);
    assert!(!targets[1].reached);
    assert_eq!(targets[1].step, None);
}

#[cfg(test)]
mod revision_tests {
    use super::*;

    fn scene() -> (DatasetManifest, IncrementalTrainer) {
        let m: DatasetManifest = serde_json::from_value(serde_json::json!({
            "dataset":"synthetic","camera_model":"pinhole","width":64,"height":64,
            "fx":52,"fy":52,"cx":32,"cy":32,"baseline_m":0.1,
            "depth_source":"","pose_source":"","num_train":0,"num_holdout":0,"frames":[]
        }))
        .unwrap();
        let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
        let mut t = IncrementalTrainer::new(IncrementalConfig::default(), device.clone()).unwrap();
        t.views.push(View {
            frame_id: 7,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            camera: build_brush_camera(&m, Vec3::ZERO, Quat::IDENTITY),
            size: uvec2(64, 64),
            gt: Tensor::full([64, 64], -16777216, &device),
            half: None,
            inv_depth: None,
        });
        let splats = Splats::from_raw(
            vec![0.12, -0.1, 2.],
            vec![0.8, 0., 0., 0.6],
            vec![-1.8, -3., -2.3],
            vec![0.4, -0.2, 0.1],
            vec![1.],
            SplatRenderMode::Default,
            &device,
        );
        t.map = Some(Map {
            splats,
            ids: vec![7],
            born_batch: vec![0],
            transforms: Slots::default(),
            sh: Slots::default(),
            opacity: Slots::default(),
        });
        (m, t)
    }

    async fn revise(m: &DatasetManifest, t: &mut IncrementalTrainer) {
        let mut run = Run::new(m, Path::new("."));
        let q = Quat::from_rotation_y(0.41) * Quat::from_rotation_x(-0.32);
        let stats = t
            .apply_pose_revisions(
                m,
                &[
                    (7, Vec3::new(0.4, 0.1, -0.2), q),
                    (42, Vec3::ZERO, Quat::IDENTITY),
                ],
                true,
                0,
                &mut run,
            )
            .await
            .unwrap();
        assert_eq!((stats.frames_revised, stats.gaussians_reanchored), (1, 1));
    }

    #[tokio::test]
    async fn rigid_revision_preserves_render() {
        async fn pixels(t: &IncrementalTrainer) -> Vec<f32> {
            let v = &t.views[0];
            let (img, _) = render_splats(
                t.splats().unwrap().clone(),
                &v.camera,
                v.size,
                Vec3::ZERO,
                None,
                TextureMode::Float,
            )
            .await;
            img.into_data_async().await.unwrap().try_into_vec().unwrap()
        }
        let (m, mut t) = scene();
        let a = pixels(&t).await;
        assert!(a.iter().any(|&v| v > 0.2));
        revise(&m, &mut t).await;
        let b = pixels(&t).await;
        assert_eq!(a.len(), b.len());
        let mut max_diff = 0f32;
        for (x, y) in a.into_iter().zip(b) {
            assert!(x.is_finite() && y.is_finite());
            max_diff = max_diff.max((x - y).abs());
        }
        println!("max_abs_pixel_diff={max_diff}");
        assert!(max_diff < 1e-4, "{max_diff}");
    }

    #[tokio::test]
    async fn revision_keeps_adam_moments() {
        fn moments<const D: usize>(slots: &Slots<D>, param: &Param<Tensor<D>>) -> [Vec<f32>; 2] {
            let m = &slots.0.as_ref().unwrap().momentum;
            [m.moment_1.clone(), m.moment_2.clone()].map(|x| {
                assert_eq!(x.dims(), param.val().dims());
                let data = x.into_data().try_into_vec::<f32>().unwrap();
                assert!(data.iter().all(|v| v.is_finite()));
                data
            })
        }
        let (m, mut t) = scene();
        t.step(0, false).await.unwrap();
        let snapshot = |map: &Map| {
            [
                moments(&map.transforms, &map.splats.transforms),
                moments(&map.sh, &map.splats.sh_coeffs),
                moments(&map.opacity, &map.splats.raw_opacities),
            ]
        };
        let before = snapshot(t.map.as_ref().unwrap());
        revise(&m, &mut t).await;
        assert_eq!(before, snapshot(t.map.as_ref().unwrap()));
        t.step(0, false).await.unwrap();
    }
}
