//! Fixed-topology per-step timing benchmark across Gaussian counts.

use crate::{
    dataset::{DatasetManifest, load_frame},
    fast_train::FastTrainPreset,
    incremental::{IncrementalConfig, IncrementalTrainer, View},
    map::Map,
    ppisp::{PpispConfig, PpispModel},
    seeding::{Occupancy, seed},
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
        trainer.views.push(View::new(
            m,
            &frame,
            None,
            false,
            None,
            None,
            &trainer.device,
        )?);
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
