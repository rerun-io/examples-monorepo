//! Fixed-topology per-step timing benchmark across Gaussian counts.

use crate::{
    fast_train::FastTrainPreset,
    frame::{DatasetManifest, load_frame},
    incremental::{IncrementalConfig, IncrementalTrainer, View},
    map::Map,
    ppisp::{PpispConfig, PpispModel},
    seeding::{Occupancy, SeedRayCache, seed_depth_free, seed_from_depth},
};
use anyhow::{Result, ensure};
use brush_render::{TextureMode, render_splats};
use burn::tensor::Device;
use glam::{Vec3, uvec2};
use rand::seq::SliceRandom;
use serde::Serialize;
use std::{path::Path, time::Instant};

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
    let base_cam = m.base_camera()?;
    let resolved_ppisp = ppisp.resolved_for(&base_cam, false);
    let mut cfg = IncrementalConfig::for_preset(Some(preset));
    cfg.max_gaussians = *counts.iter().max().unwrap();
    cfg.use_pyramid = false;
    cfg.ppisp = resolved_ppisp;
    let mut trainer = IncrementalTrainer::new(cfg.clone(), device)?;
    trainer.init_masks(uvec2(m.width, m.height));
    if resolved_ppisp.any_enabled() {
        trainer.ppisp = Some(PpispModel::new(
            m.train_records().len().max(1),
            resolved_ppisp,
            Some((m.height as usize, m.width as usize)),
            Some((m.cx as f32, m.cy as f32)),
            &trainer.device,
        ));
    }
    let mut grid = Occupancy::new(cfg.voxel_size);
    let mut ray_cache = SeedRayCache::default();
    let mut seeds = Vec::new();
    for record in m.train_records() {
        let frame = load_frame(m, root, record, true)?;
        trainer.views.push(View::new(
            &frame,
            None,
            false,
            None,
            false,
            &mut ray_cache,
            &trainer.device,
        )?);
        let added = if let Some(obs) = &frame.depth {
            let rays = ray_cache.get_or_build(frame.camera, obs.camera, obs.rgb_t_depth, 1);
            seed_from_depth(
                rays,
                &frame,
                obs,
                None,
                None,
                &mut grid,
                cfg.max_gaussians,
                &mut trainer.rng,
            )
        } else {
            seed_depth_free(&frame, None, &mut grid, cfg.max_gaussians, &mut trainer.rng)
        };
        seeds.extend(added);
    }
    ensure!(!seeds.is_empty(), "no training seeds for benchmark");
    seeds.shuffle(&mut trainer.rng);
    let mut results = Vec::new();
    for &n in counts {
        trainer.map = None;
        trainer.steps = 0;
        let exact = seeds.iter().copied().cycle().take(n).collect();
        Map::append(&mut trainer.map, exact, cfg.sh_degree, &trainer.device);
        let map = trainer.map.as_mut().unwrap();
        if cfg.use_morton {
            map.prune(n, true, true).await?;
        }
        ensure!(
            map.splats.num_splats() as usize == n,
            "incorrect benchmark size"
        );
        trainer.device.sync()?;
        let mut views = (0..trainer.views.len()).cycle();
        for index in views.by_ref().take(warmup) {
            trainer.step(index, false, None).await?;
        }
        trainer.device.sync()?;
        let mut times = Vec::with_capacity(steps);
        for index in views.take(steps) {
            let start = Instant::now();
            trainer.step(index, false, None).await?;
            trainer.device.sync()?;
            times.push(start.elapsed().as_secs_f64() * 1000.);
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
        times.sort_by(|a, b| a.total_cmp(b));
        let mean_ms = times.iter().sum::<f64>() / times.len() as f64;
        let median_ms = times[times.len() / 2];
        let p95_ms = times[((times.len() as f64 * 0.95).ceil() as usize).saturating_sub(1)];
        results.push(StepBenchmark {
            gaussians: n,
            preset,
            steps,
            warmup,
            median_ms,
            mean_ms,
            p95_ms,
            num_intersections: intersections as f64 / 5.,
        });
    }
    Ok(results)
}
