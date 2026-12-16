//! Booster K1 CLI wrapping `live-splat-core` with the QCS8550 GPU-only thermal governor.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use k1_splat_device::thermal::{ThermalBudgetConfig, ThermalPacer};
use live_splat_core::{
    exoego::{ExoEgoLoadConfig, ExoEgoReadOptions, load_exoego_dataset},
    fast_train::FastTrainPreset,
    frame::DatasetManifest,
    incremental::IncrementalConfig,
    live::{LiveConfig, live},
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "k1-splat-device",
    about = "Run live Gaussian splatting under the Booster K1 QCS8550 GPU-only thermal duty cap"
)]
struct Cli {
    /// Prepared manifest dataset directory (alternative to `--rrd`).
    #[arg(long)]
    dataset: Option<PathBuf>,
    /// One or more `exoego:v2` `.rrd` recordings (e.g. from `k1-slam-rs` + `k1_stereo_qnn`).
    #[arg(long = "rrd")]
    rrd_paths: Vec<PathBuf>,
    #[arg(long, default_value = "/world/rig_00")]
    rig: String,
    #[arg(long, default_value = "cam_00")]
    camera: String,
    #[arg(long)]
    max_frames: Option<usize>,
    #[arg(long, default_value_t = 30)]
    holdout_every: usize,
    #[arg(long, default_value_t = 40)]
    max_holdout: usize,
    #[arg(long, default_value_t = 0.15)]
    thermal_duty: f64,
    #[arg(long, default_value_t = 25_000)]
    max_gaussians: usize,
    #[arg(long, default_value_t = 1.0)]
    rate_scale: f64,
    /// Override sysfs thermal root (defaults to `/sys/class/thermal`; for replay tests).
    #[arg(long)]
    thermal_root: Option<PathBuf>,
    #[arg(long)]
    out_rrd: Option<PathBuf>,
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Cli::parse();
    ensure!(
        (0.01..=1.0).contains(&args.thermal_duty),
        "thermal_duty must lie in [0.01, 1.0]"
    );
    ensure!(
        args.dataset.is_some() ^ !args.rrd_paths.is_empty(),
        "specify exactly one of --dataset or --rrd"
    );
    let (source, holdout) = if !args.rrd_paths.is_empty() {
        let ds = load_exoego_dataset(&ExoEgoLoadConfig {
            rrd_paths: args.rrd_paths,
            read: ExoEgoReadOptions {
                rig_path: args.rig,
                camera_name: args.camera,
                max_frames: args.max_frames,
                ..Default::default()
            },
            holdout_every: args.holdout_every,
            max_holdout: args.max_holdout,
            min_confidence: 1,
            downscale: 1,
        })
        .await?;
        (ds.train, ds.holdout)
    } else {
        let dataset = args.dataset.context("missing --dataset")?;
        let manifest = DatasetManifest::load(&dataset)?;
        (
            manifest.train_source(&dataset, true)?,
            manifest.load_holdout(&dataset)?,
        )
    };
    let device = brush_process::burn_init_setup().await;
    let cfg = IncrementalConfig::for_live(Some(FastTrainPreset::Mobile), args.max_gaussians, true);
    let opts = LiveConfig::for_live(args.rate_scale, args.out_rrd);
    let tcfg = ThermalBudgetConfig {
        max_duty_cycle: args.thermal_duty,
        max_gaussians: args.max_gaussians,
        ..Default::default()
    };
    let pacer = match args.thermal_root {
        Some(root) => ThermalPacer::with_thermal_root(tcfg, root),
        None => ThermalPacer::new(tcfg),
    };
    let summary = live(
        source,
        &holdout,
        device,
        cfg,
        opts,
        None,
        Some(Box::new(pacer)),
    )
    .await?;
    let text = serde_json::to_string_pretty(&summary)?;
    if let Some(p) = args.out_json {
        std::fs::write(p, &text)?;
    }
    println!("{text}");
    Ok(())
}
