//! Batched incremental mapping. Only train records enter the waiting pool.
use crate::{
    camera::build_brush_camera,
    dataset::{DatasetManifest, load_frame},
    seeding::{Occupancy, Seed, seed},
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
    tensor::{Device, Gradients, Int, Tensor, TensorData},
};
use glam::{UVec2, Vec3, uvec2};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;
use std::{path::Path, time::Instant};

#[derive(Clone, Serialize)]
pub struct IncrementalConfig {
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
#[derive(Default, Serialize)]
pub struct TrainingStats {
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
    async fn prune(&mut self, budget: usize) -> Result<()> {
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
        if indices.len() == self.ids.len() {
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
        Ok(Self {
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
    async fn burst(&mut self, indices: &[usize], steps: usize) -> Result<()> {
        let Some(map) = &mut self.map else {
            return Ok(());
        };
        for index in indices.iter().cycle().take(steps) {
            let view = &self.views[*index];
            let start = Instant::now();
            let mut diff = map.splats.clone().train();
            let out =
                brush_render::bwd::render_splats(diff.clone(), &view.camera, view.size, Vec3::ZERO)
                    .await;
            let cfg = brush_loss::ImageLossConfig {
                l1_weight: 1.,
                ssim_weight: 0.,
                mask: false,
                alpha_weight: 0.,
                composite_bg: None,
            };
            let mut loss = brush_loss::image_loss(out.img, view.gt.clone(), cfg);
            if self.config.lambda_aniso > 0. {
                let logs = diff.log_scales();
                let ratio = (logs.clone().max_dim(1) - logs.min_dim(1)).exp();
                loss = loss + (ratio - 1.).mean() * self.config.lambda_aniso;
            }
            let mut grads = diff.bwd_validate(loss).await;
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
            self.steps += 1;
            self.step_seconds += start.elapsed().as_secs_f64();
        }
        Ok(())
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
        records.truncate(max_frames.unwrap_or(usize::MAX));
        let mut peak = 0;
        let budget = cfg.max_gaussians + cfg.max_gaussians / 20;
        for batch in records.chunks(cfg.batch_size) {
            let base = self.views.len();
            let mut pool = Vec::new();
            for record in batch {
                let frame = load_frame(root, record, htp)?;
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
                let camera = build_brush_camera(m, frame.position, frame.rotation);
                let rgb = image::RgbImage::from_raw(m.width, m.height, frame.rgb.clone()).unwrap();
                let (packed, _) =
                    brush_dataset::scene::view_to_packed_data(rgb.into(), AlphaMode::Masked);
                self.views.push(View {
                    camera,
                    size: uvec2(m.width, m.height),
                    gt: Tensor::from_data(packed, &self.device),
                });
                pool.push(frame);
            }
            let positions: Vec<_> = pool.iter().map(|f| f.position).collect();
            let selected: Vec<_> = anchors(&positions, cfg.anchors_per_batch)
                .into_iter()
                .map(|i| i + base)
                .collect();
            self.burst(&selected, cfg.prep_steps).await?;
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
            self.burst(&selected, cfg.post_seed_steps).await?;
            let Some(map) = self.map.as_mut() else {
                continue;
            };
            peak = peak.max(map.ids.len());
            map.prune(cfg.max_gaussians).await?;
            // Every new view supervises the map, then replay older keyframes.
            let mut replay: Vec<_> = (0..base).collect();
            replay.shuffle(&mut self.rng);
            let active: Vec<_> = (base..self.views.len()).chain(replay).collect();
            self.burst(&active, cfg.post_prune_steps).await?;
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
        let map = self.map.context("no training depth seeded a map")?;
        let wall_seconds = start.elapsed().as_secs_f64();
        let train_frames = self.views.len();
        let stats = TrainingStats {
            train_frames,
            train_steps: self.steps,
            train_ms_per_step: self.step_seconds * 1000. / self.steps.max(1) as f64,
            wall_seconds,
            map_fps: train_frames as f64 / wall_seconds,
            peak_gaussians: peak,
            final_gaussians: map.ids.len(),
        };
        Ok(TrainingResult {
            splats: map.splats,
            anchor_ids: map.ids,
            stats,
        })
    }
}

pub struct TrainingResult {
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
