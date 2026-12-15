//! Batched incremental mapping. Only train records enter the waiting pool.
use crate::{
    camera::build_brush_camera,
    dataset::{DatasetManifest, LoadedFrame, load_frame},
    fast_train::{Density, FastTrainPreset, StbnMask, masked_image_loss, morton_sort_permutation},
    photometric::PhotometricModel,
    seeding::{Occupancy, Seed, seed},
    thermal::{ThermalBand, ThermalBudgetConfig, ThermalGovernor, read_gpu_temp_c},
};
use anyhow::{Context, Result, ensure};
use brush_render::{
    AlphaMode, TextureMode,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, Splats},
    render_splats,
};
use burn::{
    module::{Module, Param},
    optim::{Adam, AdamConfig, AdamState, Optimizer},
    tensor::{Device, Gradients, Int, Tensor, TensorData, s},
};
use glam::{UVec2, Vec3, uvec2};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[derive(Clone, Serialize)]
pub struct IncrementalConfig {
    pub preset: Option<FastTrainPreset>,
    pub pixel_density: f32,
    pub ssim_weight: f32,
    pub use_morton: bool,
    pub use_pyramid: bool,
    pub photometric: bool,
    pub thermal_duty: Option<f32>,
    pub max_gaussians: usize,
    pub sh_degree: u32,
    pub voxel_size: f32,
    pub max_seed_per_anchor: usize,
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
            preset: None,
            pixel_density: 1.,
            ssim_weight: 0.2,
            use_morton: false,
            use_pyramid: false,
            photometric: false,
            thermal_duty: None,
            max_gaussians: 50000,
            sh_degree: 1,
            voxel_size: 0.05,
            max_seed_per_anchor: 3000,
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
struct View {
    camera: Camera,
    size: UVec2,
    gt: Tensor<2, Int>,
    half: Option<Tensor<2, Int>>,
}

impl View {
    fn new(
        m: &DatasetManifest,
        frame: &LoadedFrame,
        pyramid: bool,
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
        let rgb = image::RgbImage::from_raw(m.width, m.height, frame.rgb.clone())
            .context("invalid RGB buffer")?;
        let pack = |img: image::RgbImage| {
            let (packed, _) =
                brush_dataset::scene::view_to_packed_data(img.into(), AlphaMode::Masked);
            Tensor::from_data(packed, device)
        };
        let half = pyramid.then(|| {
            pack(image::imageops::resize(
                &rgb,
                m.width / 2,
                m.height / 2,
                image::imageops::FilterType::Triangle,
            ))
        });
        Ok(Self {
            camera: build_brush_camera(m, frame.position, frame.rotation),
            size: uvec2(m.width, m.height),
            gt: pack(rgb),
            half,
        })
    }
}

struct ThermalSchedule {
    governor: ThermalGovernor,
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
        self.pauses += 1;
        self.slept += idle;
    }

    fn before_step(&mut self) {
        loop {
            let band = self.governor.update(read_gpu_temp_c(&[]).unwrap_or(84.));
            if band == ThermalBand::Deferred {
                self.pause(Duration::from_millis(250));
            } else if self.governor.allowed_steps_in_burst(self.last_step_ms) == 0 {
                let cooldown = self.governor.cooldown_duration();
                // Even a single step can exceed a fresh window. Pay its debt afterwards.
                if cooldown.is_zero() {
                    self.governor.record_idle(Duration::ZERO);
                    break;
                }
                self.pause(cooldown);
            } else {
                break;
            }
        }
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
    transforms: Slots<2>,
    sh: Slots<3>,
    opacity: Slots<1>,
}
impl Map {
    fn append(map: &mut Option<Self>, seeds: Vec<Seed>, degree: u32, device: &Device) {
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
        if let Some(m) = map {
            m.transforms
                .resize(&mut m.splats.transforms, Rows::Append(new.transforms.val()));
            m.sh.resize(&mut m.splats.sh_coeffs, Rows::Append(new.sh_coeffs.val()));
            m.opacity.resize(
                &mut m.splats.raw_opacities,
                Rows::Append(new.raw_opacities.val()),
            );
            m.ids.extend(ids);
        } else {
            *map = Some(Self {
                splats: new,
                ids: ids.collect(),
                transforms: Slots::default(),
                sh: Slots::default(),
                opacity: Slots::default(),
            });
        }
    }
    async fn prune(&mut self, budget: usize, morton: bool) -> Result<()> {
        let alpha = self
            .splats
            .opacities()
            .into_data_async()
            .await?
            .try_into_vec::<f32>()?;
        let mut indices: Vec<_> = (0..alpha.len()).filter(|&i| alpha[i] >= 0.01).collect();
        ensure!(!indices.is_empty(), "all splats transparent");
        if indices.len() > budget {
            indices.select_nth_unstable_by(budget, |&a, &b| alpha[b].total_cmp(&alpha[a]));
            indices.truncate(budget);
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

pub struct IncrementalTrainer {
    config: IncrementalConfig,
    device: Device,
    adam: Adam,
    lr: Tensor<2>,
    map: Option<Map>,
    views: Vec<View>,
    masks: [Option<StbnMask>; 2],
    photometric: Option<PhotometricModel>,
    thermal: Option<ThermalSchedule>,
    rng: StdRng,
    steps: usize,
    step_seconds: f64,
}
impl IncrementalTrainer {
    pub fn new(config: IncrementalConfig, device: Device) -> Result<Self> {
        ensure!(
            config.max_gaussians > 0
                && config.max_gaussians <= i32::MAX as usize
                && config.sh_degree <= 4
                && matches!(config.pixel_density, 0.25 | 0.5 | 1.)
                && (0.0..=1.0).contains(&config.ssim_weight)
                && config
                    .thermal_duty
                    .is_none_or(|d| (d as f64 * 1e6).floor() >= 1. && d <= 1.)
                && config.batch_size > 0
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
            last_step_ms: 1.,
        });
        Ok(Self {
            thermal,
            masks: [None, None],
            photometric: None,
            config,
            device,
            adam: AdamConfig::new().with_epsilon(1e-10).build(),
            lr,
            map: None,
            views: vec![],
            rng: StdRng::seed_from_u64(42),
            steps: 0,
            step_seconds: 0.,
        })
    }
    fn init_masks(&mut self, size: UVec2) {
        let density = match self.config.pixel_density {
            0.25 => Density::Quarter,
            0.5 => Density::Half,
            _ => return,
        };
        self.masks[0] = Some(StbnMask::new(size, density, &self.device));
        if self.config.use_pyramid {
            self.masks[1] = Some(StbnMask::new(size / 2, density, &self.device));
        }
    }

    async fn burst(&mut self, indices: &[usize], steps: usize, half: bool) -> Result<()> {
        if self.map.is_none() || steps == 0 {
            return Ok(());
        }
        self.device.sync()?;
        for &index in indices.iter().cycle().take(steps) {
            if let Some(t) = &mut self.thermal {
                t.before_step();
            }
            let elapsed = self.step(index, half).await?;
            if let Some(t) = &mut self.thermal {
                t.governor.record_step(elapsed);
                t.last_step_ms = elapsed.as_secs_f64() * 1000.;
            }
        }
        Ok(())
    }

    async fn step(&mut self, index: usize, half: bool) -> Result<Duration> {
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
        let mask = self.masks[half as usize].as_ref().map(|m| m.at(self.steps));
        let mut diff = map.splats.clone().train();
        let out =
            brush_render::bwd::render_splats(diff.clone(), &view.camera, size, Vec3::ZERO).await;
        let pred = if let Some(model) = &self.photometric {
            let rgb = model.apply_to_render(out.img.clone().slice(s![.., .., 0..3]), index);
            Tensor::cat(vec![rgb, out.img.slice(s![.., .., 3..4])], 2)
        } else {
            out.img
        };
        let mut loss = masked_image_loss(pred, gt.clone(), mask, self.config.ssim_weight);
        if let Some(model) = &self.photometric {
            loss = loss + model.regularization_loss();
        }
        if self.config.lambda_aniso > 0. {
            let logs = diff.log_scales();
            let ratio = (logs.clone().max_dim(1) - logs.min_dim(1)).exp();
            loss = loss + (ratio - 1.).mean() * self.config.lambda_aniso;
        }
        let mut grads = diff.bwd_validate(loss).await;
        if let Some(model) = &mut self.photometric {
            model.step_optimizer(&mut grads, 0.003);
        }
        map.transforms.step(
            &mut diff.transforms,
            &self.adam,
            &mut grads,
            1.,
            Some(self.lr.clone()),
        );
        map.sh
            .step(&mut diff.sh_coeffs, &self.adam, &mut grads, 0.008, None);
        map.opacity
            .step(&mut diff.raw_opacities, &self.adam, &mut grads, 0.05, None);
        map.splats = diff.valid();
        self.device.sync()?;
        let elapsed = start.elapsed();
        self.steps += 1;
        self.step_seconds += elapsed.as_secs_f64();
        Ok(elapsed)
    }

    pub async fn train(
        mut self,
        m: &DatasetManifest,
        root: &Path,
        htp: bool,
        max_frames: Option<usize>,
        log: Option<&rerun::RecordingStream>,
    ) -> Result<TrainingResult> {
        let start = Instant::now();
        let cfg = self.config.clone();
        let mut records = m.train_records();
        ensure!(!records.is_empty(), "no training records");
        self.init_masks(uvec2(m.width, m.height));
        if cfg.photometric {
            self.photometric = Some(PhotometricModel::new(records.len(), &self.device));
        }
        records.truncate(max_frames.unwrap_or(usize::MAX));
        let mut peak = 0;
        let budget = cfg.max_gaussians + cfg.max_gaussians / 20;
        for batch in records.chunks(cfg.batch_size) {
            let base = self.views.len();
            let mut pool = Vec::new();
            for record in batch {
                let frame = load_frame(root, record, htp)?;
                self.views
                    .push(View::new(m, &frame, cfg.use_pyramid, &self.device)?);
                pool.push(frame);
            }
            let positions: Vec<_> = pool.iter().map(|f| f.position).collect();
            let selected: Vec<_> = anchors(&positions, cfg.anchors_per_batch)
                .into_iter()
                .map(|i| i + base)
                .collect();
            self.burst(&selected, cfg.prep_steps, cfg.use_pyramid)
                .await?;
            for view in &mut self.views[base..] {
                view.half = None;
            }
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
                let added = seed(
                    m,
                    &pool[i - base],
                    rgba.as_deref(),
                    &mut grid,
                    limit,
                    &mut self.rng,
                );
                Map::append(&mut self.map, added, cfg.sh_degree, &self.device);
            }
            self.burst(&selected, cfg.post_seed_steps, false).await?;
            let Some(map) = self.map.as_mut() else {
                continue;
            };
            peak = peak.max(map.ids.len());
            map.prune(cfg.max_gaussians, cfg.use_morton).await?;
            // Every new view supervises the map, then replay older keyframes.
            let mut replay: Vec<_> = (0..base).collect();
            replay.shuffle(&mut self.rng);
            let active: Vec<_> = (base..self.views.len()).chain(replay).collect();
            self.burst(&active, cfg.post_prune_steps, false).await?;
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
        }
        self.device.sync()?;
        if let Some(t) = &mut self.thermal {
            t.pause(t.governor.cooldown_duration());
        }
        let map = self.map.context("no training depth seeded a map")?;
        let wall_seconds = start.elapsed().as_secs_f64();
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
            peak_gaussians: peak,
            final_gaussians: map.ids.len(),
        };
        Ok(TrainingResult {
            photometric: self.photometric,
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
    ensure!(
        steps > 0 && !counts.is_empty() && !counts.contains(&0),
        "positive step and Gaussian counts required"
    );
    let mut cfg = IncrementalConfig::for_preset(Some(preset));
    cfg.max_gaussians = *counts.iter().max().unwrap();
    cfg.use_pyramid = false; // No preparatory burst in a fixed-size benchmark.
    let mut trainer = IncrementalTrainer::new(cfg.clone(), device)?;
    trainer.init_masks(uvec2(m.width, m.height));
    let mut grid = Occupancy::new(cfg.voxel_size);
    let mut seeds = Vec::new();
    for record in m.train_records() {
        let frame = load_frame(root, record, false)?;
        trainer
            .views
            .push(View::new(m, &frame, false, &trainer.device)?);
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
        Map::append(&mut trainer.map, exact, cfg.sh_degree, &trainer.device);
        let map = trainer.map.as_mut().unwrap();
        if cfg.use_morton {
            map.prune(n, true).await?;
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
    pub photometric: Option<PhotometricModel>,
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
    Map::append(&mut map, seeds.into(), 1, &device);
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
    map.prune(3, true).await.unwrap();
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
