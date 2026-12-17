//! Batched incremental Gaussian splat trainer (depth-source- and camera-agnostic).

pub use crate::bench::{StepBenchmark, bench_step_with_ppisp};
pub use crate::incremental_ops::{load_map, save_map};
pub(crate) use crate::incremental_types::{
    Admission, Run, StageAccum, StageTimer, View, anchors, live_replay_index, pack_pixels, targets,
};
pub use crate::incremental_types::{
    Checkpoint, IncrementalConfig, PoseRevisionStats, Progress, SplatLrConfig, StageProfile,
    StepPacer, Target, TrainingResult, TrainingStats,
};
use crate::{
    camera::FrameCamera,
    fast_train::{Density, StbnMask},
    frame::{FrameSource, FrameSplit, PosedFrame},
    map::Map,
    pose_opt::PoseRefiner,
    ppisp::PpispModel,
    seeding::{Occupancy, SeedRayCache, seed_depth_free, seed_from_depth},
};
use anyhow::{Context, Result, ensure};
use brush_render::{TextureMode, gaussian_splats::Splats, render_splats, shaders::SH_C0};
use burn::{
    module::{Module, Param, ParamId},
    tensor::{Device, Tensor, TensorData, s},
};
use glam::{Mat4, UVec2, Vec3, uvec2};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::time::{Duration, Instant};

pub struct IncrementalTrainer {
    pub(crate) config: IncrementalConfig,
    pub(crate) device: Device,
    batches: usize,
    pub(crate) train_count: usize,
    live_replays: usize,
    last_seed_step: usize,
    mean_columns: Tensor<2>,
    fast_rot_scale: Tensor<2>,
    lr: Tensor<2>,
    pub(crate) map: Option<Map>,
    pub(crate) views: Vec<View>,
    masks: std::collections::HashMap<UVec2, StbnMask>,
    pub(crate) lens_mask: Option<image::GrayImage>,
    ray_cache: SeedRayCache,
    pub(crate) occupancy: Option<(usize, Occupancy)>,
    pub(crate) ppisp: Option<PpispModel>,
    pub(crate) pose_refiner: Option<PoseRefiner>,
    pub(crate) pacer: Option<Box<dyn StepPacer>>,
    pub(crate) rng: StdRng,
    pub(crate) steps: usize,
    peak: usize,
    render_budgets: crate::render_budget::RenderBudgetCache,
    pub(crate) stage_accum: StageAccum,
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
                && config.downscale_every != Some(0)
                && config.surface_loss_every > 0
                && config.surface_loss.is_none_or(|s| {
                    s.ramp_steps > 0
                        && s.consistency_boost_ramp > 0
                        && s.max_ratio > 0.
                        && s.max_dim != Some(0)
                })
                && (0.0..=1.0).contains(&config.ssim_weight)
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
        let mean_columns = Tensor::from_floats([[1., 1., 1., 0., 0., 0., 0., 0., 0., 0.]], &device);
        let fast_rot_scale = Tensor::from_floats(
            [[0., 0., 0., 0.003, 0.003, 0.003, 0.003, 0.015, 0.015, 0.015]],
            &device,
        );
        let seed = config.seed;
        Ok(Self {
            batches: 0,
            train_count: 1,
            live_replays: 0,
            last_seed_step: 0,
            pacer: None,
            masks: Default::default(),
            lens_mask: None,
            ray_cache: SeedRayCache::default(),
            occupancy: None,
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

    pub fn with_pacer(mut self, pacer: Box<dyn StepPacer>) -> Self {
        self.pacer = Some(pacer);
        self
    }

    pub(crate) fn init_masks(&mut self, size: UVec2) {
        let density = match self.config.pixel_density {
            0.25 => Density::Quarter,
            0.5 => Density::Half,
            _ => Density::Full,
        };
        self.masks.entry(size).or_insert_with(|| {
            let mask = crate::incremental_types::lens_for_size(self.lens_mask.as_ref(), size);
            StbnMask::new_with_lens_mask(size, density, mask.as_deref(), &self.device)
        });
    }

    fn upload_view(&mut self, frame: &PosedFrame, packed: Option<TensorData>) -> Result<()> {
        ensure!(frame.split == FrameSplit::Train, "holdout in training pool");
        let mask =
            crate::incremental_types::lens_for_size(self.lens_mask.as_ref(), frame.camera.size());
        self.views.push(View::new(
            frame,
            packed,
            &self.config,
            mask.as_deref(),
            &mut self.ray_cache,
            &self.device,
        )?);
        Ok(())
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
                if let Some(p) = &mut self.pacer
                    && !p.ready()?
                {
                    continue;
                }
                break;
            }
            let elapsed = Box::pin(self.step(index, half, run.stream.as_mut())).await?;
            if let Some(stream) = &mut run.stream
                && self.steps.is_multiple_of(32)
                && !stream.inserting
            {
                stream.publish(self)?;
            }
            if let Some(p) = &mut self.pacer {
                p.record_step(elapsed);
            }
            let interval = self.config.eval_every_steps;
            if interval > 0
                && self.steps.is_multiple_of(interval)
                && self.config.max_steps != Some(self.steps)
            {
                let elapsed = run.elapsed().as_secs_f64();
                let before = Instant::now();
                let score = self.evaluate(run.holdout).await?;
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
        let schedule = self.config.schedule;
        let (step, total) = self
            .config
            .max_steps
            .map_or((self.views.len(), self.train_count), |n| (self.steps, n));
        let degree = if schedule.progressive_sh {
            crate::fast_schedule::sh_degree_for_step(step, total, self.config.sh_degree)
        } else {
            self.config.sh_degree
        };
        let active = (degree as usize + 1).pow(2);
        let mut factor = if self.config.downscale_every.is_some() {
            self.config.downscale_factor(self.steps)
        } else if schedule.progressive_resolution {
            crate::fast_schedule::resolution_divisor(step, total)
        } else if half {
            2
        } else {
            1
        };
        while factor > 1 && self.views[index].size.min_element() < factor {
            factor /= 2;
        }
        let size = self.views[index].size / factor;
        self.init_masks(size);
        let progress = self.progress();
        let mut timer = StageTimer::start(self.config.profile_stages, &self.device)?;
        let start = Instant::now();
        let map = self.map.as_mut().context("missing training map")?;
        let view = &self.views[index];
        let gt = match factor {
            4 => view.quarter.as_ref().context("missing quarter level")?,
            2 => view.half.as_ref().context("missing half level")?,
            _ => &view.gt,
        };
        let mask = &self.masks[&size];
        let mut diff = map.splats.clone().train();
        let mut render_splat = diff.clone();
        if active < diff.sh_coeffs.val().dims()[1] {
            // Keep the slice on the autodiff graph so dormant bands get zero gradients.
            let coeffs = diff.sh_coeffs.val().slice(s![.., 0..active, ..]);
            render_splat.sh_coeffs = Param::initialized(ParamId::new(), coeffs);
        }
        if let Some(refiner) = &self.pose_refiner {
            let corrected = refiner.apply(diff.transforms.val(), index, view.position);
            render_splat.transforms = Param::initialized(ParamId::new(), corrected);
        }
        let ssim_every = self.config.schedule.ssim_interval(
            self.config.ssim_every,
            u64::from(size.x) * u64::from(size.y),
            progress,
        );
        let ssim_weight = if schedule.short_loss {
            0.3
        } else {
            self.config.ssim_weight
        };
        let l2 = if schedule.short_loss {
            crate::fast_schedule::short_l2_weight(
                self.config
                    .max_steps
                    .map_or(progress, |n| (self.steps + 1) as f32 / n as f32),
            )
        } else {
            0.
        };
        let ssim = if self.steps.is_multiple_of(ssim_every) {
            ssim_weight * ssim_every as f32
        } else {
            0.
        };
        let tw = brush_render::shaders::helpers::TILE_WIDTH;
        let num_tiles = size.x.div_ceil(tw) * size.y.div_ceil(tw);
        let budget = self
            .render_budgets
            .prepare(num_tiles, map.splats.num_splats());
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
        let surface_pass = self
            .config
            .surface_loss
            .filter(|_| self.steps.is_multiple_of(self.config.surface_loss_every))
            .map(|cfg| (cfg, render_splat.clone()));
        let bg = if self.config.random_background {
            Vec3::new(
                self.rng.random::<f32>(),
                self.rng.random::<f32>(),
                self.rng.random::<f32>(),
            )
        } else {
            Vec3::ZERO
        };
        let out =
            brush_render::bwd::render_splats_with_pass(render_splat, &view.camera, size, bg, pass)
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
            model.set_training_center(view.camera.center(size));
            let every = model.config().spatial_update_every.max(1);
            let start_step = if self.config.schedule.fast_converge {
                16
            } else {
                40
            };
            update_spatial =
                self.steps >= start_step && (self.steps < 160 || self.steps.is_multiple_of(every));
            let cfg = model.config();
            ppisp_active = update_spatial;
            if !update_spatial
                && (cfg.vignette || cfg.rim_falloff)
                && !(cfg.exposure || cfg.ccm || cfg.crf)
            {
                gain = Some(model.cached_gain(size.y as usize, size.x as usize, &self.device));
                out.img.clone()
            } else if !update_spatial && (cfg.exposure || cfg.ccm || cfg.crf) {
                model.apply_to_render_fused_detached(out.img.clone(), index)
            } else {
                let rgb = model.apply_to_render_cached(
                    out.img.clone().slice(s![.., .., 0..3]),
                    index,
                    update_spatial,
                );
                Tensor::cat(vec![rgb, out.img.clone().slice(s![.., .., 3..4])], 2)
            }
        } else {
            out.img.clone()
        };
        timer.lap(&self.device, &mut self.stage_accum.ppisp_fwd_s)?;
        let mut loss = mask.loss_with_l2(
            pred,
            gt.clone(),
            gain,
            self.steps,
            1.0 - ssim_weight,
            ssim,
            l2,
        );
        timer.lap(&self.device, &mut self.stage_accum.loss_fwd_s)?;
        if let Some(model) = &self.ppisp
            && ppisp_active
            && let Some(reg) = model.regularization_for_step(self.views.len(), update_spatial)
        {
            loss = loss + reg * 1e-2;
        }
        if let Some(refiner) = &self.pose_refiner {
            loss = loss + refiner.prior_loss(self.views.len(), 1e-3);
        }
        if let Some((cfg, splats)) = surface_pass {
            use crate::surface::{
                capped_size, compute_surface_losses, normal_from_depth_fast,
                render_surface_with_budget,
            };
            let surface_size = capped_size(size, cfg.max_dim);
            let surface = Box::pin(render_surface_with_budget(
                &splats,
                &view.camera,
                surface_size,
                &mut self.render_budgets,
            ))
            .await;
            let active = self.steps >= cfg.start_step;
            let (depth, prior) = view
                .surface
                .at_size(surface_size, active && cfg.prior_weight > 0.);
            let k = view.camera.build_pinhole_params(surface_size);
            let depth_normal = (active
                && (cfg.consistency_weight > 0. || cfg.final_consistency_weight > 0.))
                .then(|| {
                    normal_from_depth_fast(
                        surface.depth_hw1.clone(),
                        k.fx,
                        k.fy,
                        k.cx,
                        k.cy,
                        surface.valid_hw1.clone(),
                    )
                });
            let mut render_cfg = cfg;
            if self.config.surface_loss_every > 1 {
                // Apply scale-only regularizers on their own cadence below so
                // striding tangent-plane renders does not dilute surfel flattening.
                render_cfg.flat_weight = 0.;
                render_cfg.ratio_weight = 0.;
            }
            loss = loss
                + compute_surface_losses(
                    &surface,
                    depth,
                    prior,
                    depth_normal,
                    diff.log_scales(),
                    self.steps,
                    &render_cfg,
                );
        }
        let use_fast_adam = schedule.packed_adam
            || schedule.flush_every != 0
            || schedule.progressive_sh
            || schedule.relocate_every != 0;
        if self.config.surface_loss_every > 1
            && let Some(cfg) = self.config.surface_loss
            && self.steps >= cfg.start_step
        {
            // Align global scale regularizers with lazy-Adam flush steps so
            // intermediate steps do not mark all splats active.
            let stride = if schedule.flush_every > 0 {
                schedule.flush_every as usize
            } else {
                4
            };
            if cfg.flat_weight > 0. && (self.steps + 1).is_multiple_of(stride) {
                loss = loss
                    + diff.log_scales().exp().min_dim(1).mean() * (cfg.flat_weight * stride as f32);
            }
            if cfg.ratio_weight > 0. && (self.steps + 1).is_multiple_of(stride.max(10)) {
                loss = loss
                    + crate::surface::median_scale_regularization(diff.log_scales(), cfg.max_ratio)
                        * (cfg.ratio_weight * (stride.max(10) as f32 / 10.));
            }
        }
        // Detached-alpha inverse-depth L1 loss at native depth resolution when coarser than RGB.
        if factor == 1
            && self.config.depth_loss_weight > 0.0
            && self.config.depth_loss_every > 0
            && self.steps.is_multiple_of(self.config.depth_loss_every)
            && let Some(dt) = &view.depth_target
        {
            let ad = diff.transforms.val().device();
            let means = diff.transforms.val().slice(s![.., 0..3]);
            let cam_pos = Tensor::<1>::from_floats(view.position.to_array(), &ad).reshape([1, 3]);
            let fwd_v = view.rotation * Vec3::Z;
            let cam_fwd = Tensor::<1>::from_floats(fwd_v.to_array(), &ad).reshape([1, 3]);
            let z = ((means - cam_pos) * cam_fwd).sum_dim(1).clamp_min(0.1);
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
                brush_render::bwd::render_splats(depth_splats, &dt.camera, dt.size, Vec3::ZERO)
                    .await;
            let alpha_det = d_out
                .img
                .clone()
                .slice(s![.., .., 3..4])
                .detach()
                .clamp_min(0.05);
            let pred_inv_d = (d_out.img.slice(s![.., .., 0..1]) / alpha_det)
                .mul_scalar(10.0)
                .reshape([dt.size.y as usize, dt.size.x as usize]);
            let gt_d = dt.inv_depth.clone().autodiff();
            let w_t = dt.weight.clone().autodiff();
            let w_sum = w_t.clone().sum().clamp_min(1.0);
            let depth_l1 = ((pred_inv_d - gt_d).abs() * w_t).sum() / w_sum;
            loss = loss + depth_l1 * self.config.depth_loss_weight;
        }
        const NEEDLE_INTERVAL: usize = 8;
        if self.config.anti_needle_weight > 0.0 && self.steps.is_multiple_of(NEEDLE_INTERVAL) {
            let logs = diff.log_scales();
            let log_max = logs.clone().max_dim(1);
            let log_min = logs.clone().min_dim(1);
            let log_med = logs.sum_dim(1) - log_max.clone() - log_min;
            let ratio = (log_max - log_med).exp();
            loss = loss
                + (ratio - 1.).clamp_min(0.0).mean()
                    * (self.config.anti_needle_weight * NEEDLE_INTERVAL as f32);
        }
        if !use_fast_adam
            && self.config.max_cov_scale > 0.0
            && self.config.max_cov_scale_weight > 0.0
        {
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
                && self.steps.is_multiple_of(16)
            {
                let rgb_det = out.img.clone().slice(s![.., .., 0..3]).without_autodiff();
                model.distill_controller(&rgb_det, index);
            }
        }
        if let Some(refiner) = &mut self.pose_refiner {
            refiner.step_optimizer(&mut grads, self.config.lr_pose_opt);
        }
        timer.lap(&self.device, &mut self.stage_accum.ppisp_opt_s)?;
        let relocate = schedule.relocate_every != 0
            && (self.steps + 1).is_multiple_of(schedule.relocate_every);
        let mut importance = None;
        if use_fast_adam {
            let (scale, sh_lr, sh_rest_lr, opacity_lr) = if let Some(lr) = self.config.lr_override {
                lr.at(progress)
            } else {
                let (mean, shape, sh_lr, opacity_lr) = if self.config.schedule.fast_converge {
                    self.config.schedule.rates(progress)
                } else {
                    (0.001, 1., 0.008, 0.05)
                };
                let rot = 0.003 * shape;
                let log = 0.015 * shape;
                (
                    [mean, mean, mean, rot, rot, rot, rot, log, log, log],
                    sh_lr,
                    sh_lr,
                    opacity_lr,
                )
            };
            let t = diff.transforms.val();
            let s = diff.sh_coeffs.val();
            let o = diff.raw_opacities.val();
            let gradients = (
                t.grad_remove(&mut grads).unwrap(),
                s.grad_remove(&mut grads).unwrap(),
                o.grad_remove(&mut grads).unwrap(),
            );
            if relocate {
                importance = Some(gradients.0.clone());
            }
            let max_log_scale = if self.config.max_cov_scale > 0.0 {
                self.config.max_cov_scale.ln()
            } else {
                f32::INFINITY
            };
            let options = crate::splat_adam::Options {
                packed: self.config.schedule.packed_adam,
                flush_every: self.config.schedule.flush_every,
                flush: relocate || self.config.max_steps == Some(self.steps + 1),
                active_sh_channels: active * 3,
                max_log_scale,
            };
            let (t, s, o) = map.fast_adam.step_with_sh_rest(
                (t.inner(), s.inner(), o.inner()),
                gradients,
                scale,
                sh_lr,
                sh_rest_lr,
                opacity_lr,
                options,
            );
            diff.transforms = diff
                .transforms
                .map(|_| Tensor::from_inner(t).require_grad());
            diff.sh_coeffs = diff.sh_coeffs.map(|_| Tensor::from_inner(s).require_grad());
            diff.raw_opacities = diff
                .raw_opacities
                .map(|_| Tensor::from_inner(o).require_grad());
        } else {
            let (transform_lr, sh_lr, opacity_lr) = if let Some(lr) = self.config.lr_override {
                let (cols, sh, _, opacity) = lr.at(progress);
                (Tensor::<2>::from_floats([cols], &self.device), sh, opacity)
            } else if self.config.schedule.fast_converge {
                let (mean, rot_scale, sh, opacity) = self.config.schedule.rates(progress);
                (
                    self.mean_columns.clone() * mean + self.fast_rot_scale.clone() * rot_scale,
                    sh,
                    opacity,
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
        }
        map.splats = diff.valid();
        if let Some(grad) = importance {
            Box::pin(map.relocate(grad, self.config.max_gaussians)).await?;
            self.occupancy = None;
        }
        timer.lap(&self.device, &mut self.stage_accum.splat_opt_s)?;
        let elapsed = start.elapsed();
        if self.config.profile_stages {
            self.stage_accum.total_s += elapsed.as_secs_f64();
            self.stage_accum.steps += 1;
        }
        self.steps += 1;
        Ok(elapsed)
    }

    pub(crate) fn init(
        &mut self,
        base_cam: FrameCamera,
        depth_camera: Option<(FrameCamera, Mat4)>,
        count: usize,
    ) -> Result<()> {
        ensure!(count > 0, "no training frames");
        self.train_count = count;
        let (w, h) = (base_cam.width, base_cam.height);
        let (_, _, cx, cy) = base_cam.intrinsics_xy();
        if let Some(p) = &mut self.pacer {
            while !p.ready()? {}
        }
        if let Some(path) = &self.config.mask_path {
            let mask_img = image::open(path)
                .with_context(|| format!("failed to open mask {}", path.display()))?
                .to_luma8();
            ensure!(
                (mask_img.width(), mask_img.height()) == (w, h),
                "mask dimensions {}x{} do not match camera {}x{}",
                mask_img.width(),
                mask_img.height(),
                w,
                h
            );
            self.lens_mask = Some(mask_img);
        }
        self.init_masks(uvec2(w, h));
        let (dcam, extr) = depth_camera.unwrap_or((base_cam, Mat4::IDENTITY));
        self.ray_cache
            .get_or_build(base_cam, dcam, extr, self.config.seed_stride);
        let resolved_ppisp = self
            .config
            .ppisp
            .resolved_for(&base_cam, self.config.force_rim_falloff);
        self.config.ppisp = resolved_ppisp;
        if resolved_ppisp.any_enabled() {
            self.ppisp = Some(PpispModel::new(
                count,
                resolved_ppisp,
                Some((h as usize, w as usize)),
                Some((cx as f32, cy as f32)),
                &self.device,
            ));
        }
        if self.config.pose_opt {
            self.pose_refiner = Some(PoseRefiner::new(count, &self.device));
        }
        self.device.sync()?;
        Ok(())
    }

    pub(crate) fn splats(&self) -> Result<&Splats> {
        Ok(&self.map.as_ref().context("map not initialized yet")?.splats)
    }

    pub(crate) fn ppisp(&self) -> Option<&PpispModel> {
        self.ppisp.as_ref()
    }

    pub(crate) fn stage_profile(&self) -> Option<StageProfile> {
        self.stage_accum.mean()
    }

    pub(crate) async fn evaluate(
        &self,
        holdout: &[PosedFrame],
    ) -> Result<crate::metrics::Evaluation> {
        crate::metrics::evaluate_frames(holdout, self.splats()?, self.ppisp(), None, None, false)
            .await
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
        pool: &[PosedFrame],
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
        let anchors_per_batch = self.config.anchors_per_batch;
        let prep_steps = self.config.prep_steps;
        let max_steps = self.config.max_steps;
        let voxel_size = self.config.voxel_size;
        let max_seed_per_anchor = self.config.max_seed_per_anchor;
        let sh_degree = self.config.sh_degree;
        let post_seed_steps = self.config.post_seed_steps;
        let post_prune_steps = self.config.post_prune_steps;
        let seed_stride = self.config.seed_stride;

        let live_progress = run
            .stream
            .as_ref()
            .map(|_| (self.views.len() + pool.len()) as f32 / self.train_count as f32);
        let cap = match live_progress {
            Some(t) if schedule.fast_converge => {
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
            self.upload_view(frame, packed.next())?;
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
        if self.config.downscale_every.is_none() && !schedule.progressive_resolution {
            for view in &mut self.views[base..] {
                view.half = None;
            }
        }
        let count = self.map.as_ref().map_or(0, |map| map.ids.len());
        let live = run.stream.is_some();
        let seed_due = !live
            || count == 0
            || (count < cap && (cap == max_gaussians || cap - count >= max_seed_per_anchor))
            || self.batches.is_multiple_of(6)
            || self.steps - self.last_seed_step >= 48;
        if seed_due && count < budget {
            self.last_seed_step = self.steps;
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
                    for p in means.as_chunks::<3>().0 {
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
                if schedule.fast_converge {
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
                let frame = &pool[i - base];
                let mask = crate::incremental_types::lens_for_size(
                    self.lens_mask.as_ref(),
                    frame.camera.size(),
                );
                let added = if let Some(obs) = &frame.depth {
                    let rays = self.ray_cache.get_or_build(
                        frame.camera,
                        obs.camera,
                        obs.rgb_t_depth,
                        seed_stride,
                    );
                    seed_from_depth(
                        rays,
                        frame,
                        obs,
                        rgba.as_deref().map(|pixels| (pixels, size.x, size.y)),
                        mask.as_deref(),
                        grid,
                        limit,
                        &mut self.rng,
                    )
                } else if self.map.is_none() || frame.sparse_points.is_some() {
                    seed_depth_free(frame, mask.as_deref(), grid, limit, &mut self.rng)
                } else {
                    Vec::new()
                };
                Map::append(&mut self.map, added, sh_degree, &self.device);
            }
        }
        timing.seeded = run.elapsed();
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
        if morton || prune {
            map.prune(max_gaussians, morton, prune).await?;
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
        let mut replay: Vec<_> = (0..base).collect();
        replay.shuffle(&mut self.rng);
        let active: Vec<_> = (base..self.views.len()).chain(replay).collect();
        self.burst(run, &active, post_prune_steps, false, false)
            .await?;
        Ok(timing)
    }

    /// Fixed topology, one random permutation per epoch. With no mesh, seed from metric depth.
    pub async fn train_offline(
        mut self,
        frames: &[PosedFrame],
        mesh: Option<crate::map::MeshSeed>,
        steps: usize,
    ) -> Result<TrainingResult> {
        ensure!(steps > 0, "offline training needs at least one step");
        let first = frames.first().context("no training frames")?;
        self.config.max_steps = Some(steps);
        self.config.eval_every_steps = 0;
        self.init(first.camera, None, frames.len())?;
        let mut run = Run {
            holdout: &[],
            start: Instant::now(),
            eval: Duration::ZERO,
            progress: Progress::default(),
            stream: None,
        };
        let t_offline = Instant::now();
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, frames.len().max(1));
        let chunk_len = frames.len().div_ceil(threads);
        let prepared: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = frames
                .chunks(chunk_len)
                .map(|chunk| {
                    let config = &self.config;
                    let lens_mask = self.lens_mask.as_ref();
                    scope.spawn(move || {
                        let mut local_rays = SeedRayCache::default();
                        chunk
                            .iter()
                            .map(|frame| {
                                ensure!(
                                    frame.split == FrameSplit::Train,
                                    "holdout in training pool"
                                );
                                let mask = crate::incremental_types::lens_for_size(
                                    lens_mask,
                                    frame.camera.size(),
                                );
                                View::prepare_cpu(
                                    frame,
                                    None,
                                    config,
                                    mask.as_deref(),
                                    &mut local_rays,
                                )
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                })
                .collect();
            let mut all = Vec::with_capacity(frames.len());
            for handle in handles {
                all.extend(
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("view preparation thread panicked"))??,
                );
            }
            Result::<_>::Ok(all)
        })?;
        let t_prep = t_offline.elapsed().as_secs_f64();
        for (frame, data) in frames.iter().zip(prepared) {
            let mask = crate::incremental_types::lens_for_size(
                self.lens_mask.as_ref(),
                frame.camera.size(),
            );
            self.views.push(View::from_prepared(
                frame,
                data,
                &self.config,
                mask.as_deref(),
                &mut self.ray_cache,
                &self.device,
            )?);
        }
        let t_upload = t_offline.elapsed().as_secs_f64();
        let budget = self.config.max_gaussians;
        if let Some(mesh) = mesh {
            let mesh = mesh.decimate(None, budget)?;
            self.map = Some(Map::from_mesh_seed(
                mesh,
                self.config.sh_degree,
                &self.device,
            )?);
        } else {
            let mut grid = Occupancy::new(self.config.voxel_size);
            let mut seeds = Vec::new();
            for frame in frames {
                if seeds.len() == budget {
                    break;
                }
                let Some(obs) = &frame.depth else {
                    continue;
                };
                let rays = self.ray_cache.get_or_build(
                    frame.camera,
                    obs.camera,
                    obs.rgb_t_depth,
                    self.config.seed_stride,
                );
                let mask = crate::incremental_types::lens_for_size(
                    self.lens_mask.as_ref(),
                    frame.camera.size(),
                );
                let limit = (budget - seeds.len()).min(self.config.max_seed_per_anchor);
                seeds.extend(seed_from_depth(
                    rays,
                    frame,
                    obs,
                    None,
                    mask.as_deref(),
                    &mut grid,
                    limit,
                    &mut self.rng,
                ));
            }
            Map::append(&mut self.map, seeds, self.config.sh_degree, &self.device);
        }
        let map = self.map.as_mut().context("no mesh or valid depth seeds")?;
        self.peak = map.ids.len();
        if self.config.use_morton {
            map.prune(budget, true, false).await?;
        }
        let t_mesh = t_offline.elapsed().as_secs_f64();
        let mut order: Vec<_> = (0..frames.len()).collect();
        while self.steps < steps {
            order.shuffle(&mut self.rng);
            self.burst(&mut run, &order, order.len(), false, false)
                .await?;
        }
        let t_loop = t_offline.elapsed().as_secs_f64();
        eprintln!(
            "train_offline breakdown: prep={t_prep:.2}s upload={:.2}s mesh_init={:.2}s loop={:.2}s ({:.2} ms/step)",
            t_upload - t_prep,
            t_mesh - t_upload,
            t_loop - t_mesh,
            (t_loop - t_mesh) * 1000.0 / steps as f64,
        );
        self.finish(run)
    }

    pub async fn train(
        mut self,
        source: FrameSource,
        holdout: &[PosedFrame],
        max_frames: Option<usize>,
        log: Option<&rerun::RecordingStream>,
    ) -> Result<TrainingResult> {
        let count = source
            .timestamps_ns
            .len()
            .min(max_frames.unwrap_or(usize::MAX));
        self.init(source.camera, source.depth_camera, count)?;
        let cfg = self.config.clone();
        let mut run = Run {
            holdout,
            start: Instant::now(),
            eval: Duration::ZERO,
            progress: Progress {
                time_to_target_psnr: targets(&cfg.target_psnr),
                ..Default::default()
            },
            stream: None,
        };
        let mut frames = source.frames.take(count).peekable();
        while frames.peek().is_some() {
            let pool = frames
                .by_ref()
                .take(cfg.batch_size)
                .collect::<Result<Vec<_>>>()?;
            self.admit(&mut run, &pool, std::iter::empty()).await?;
            if self.map.is_none() {
                continue;
            }
            if let Some(rec) = log {
                let last = pool.last().unwrap();
                crate::rerun_log::log_frame_stream(rec, last, last.timestamp_ns, None, false)?;
                crate::rerun_log::log_splat_snapshot(
                    rec,
                    &self.map.as_ref().unwrap().splats,
                    run.elapsed().as_secs_f64() * 1000. / self.steps.max(1) as f64,
                    self.steps,
                    true,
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
        self.finish(run)
    }

    fn finish(self, run: Run<'_>) -> Result<TrainingResult> {
        let cfg = self.config;
        self.device.sync()?;
        let map = self.map.context("no frames seeded a map")?;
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
            ppisp_enabled: self.ppisp.is_some(),
            pacer_pauses: self.pacer.as_ref().map_or(0, |p| p.pauses()),
            pacer_sleep_ms: self.pacer.as_ref().map_or(0., |p| p.sleep_ms()),
            train_frames,
            train_steps: self.steps,
            train_ms_per_step: wall_seconds * 1000. / self.steps.max(1) as f64,
            wall_seconds,
            map_fps: train_frames as f64 / wall_seconds.max(1e-9),
            peak_gaussians: self.peak,
            final_gaussians: map.splats.num_splats() as usize,
        };
        Ok(TrainingResult {
            splats: map.splats,
            ppisp: self.ppisp,
            stats,
            progress: run.progress,
            stage_profile: self.stage_accum.mean(),
        })
    }
}

#[cfg(test)]
#[path = "incremental_tests.rs"]
mod tests;
