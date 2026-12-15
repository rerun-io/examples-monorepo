//! CLI for incremental K1 mapping and held-out evaluation.
use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use k1_splat_core::{
    dataset::DatasetManifest,
    incremental::{IncrementalConfig, IncrementalTrainer, load_map, save_map},
    metrics::evaluate,
    rerun_log,
};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "k1-splat", about = "Stereo Gaussian mapping with Brush")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct Output {
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    output_json: PathBuf,
    /// Save side-by-side holdout RGB and predicted RGB.
    #[arg(long)]
    save_renders: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a prepared dataset manifest and report split counts.
    Inspect {
        #[arg(long)]
        dataset: PathBuf,
    },
    /// Map training frames in order, then evaluate every holdout.
    Train {
        #[command(flatten)]
        output: Output,
        #[arg(long, default_value_t = 50000)]
        max_gaussians: usize,
        #[arg(long, default_value_t = 1)]
        sh_degree: u32,
        #[arg(long)]
        save_rrd: Option<PathBuf>,
        /// Export a PLY for a separate eval run.
        #[arg(long)]
        save_map: Option<PathBuf>,
        #[arg(long)]
        use_htp_depth: bool,
        /// Limit training records only.
        #[arg(long)]
        max_frames: Option<usize>,
        #[arg(long, default_value_t = 0.05)]
        voxel_size: f32,
        #[arg(long, default_value_t = 3000)]
        max_seed_per_anchor: usize,
    },
    /// Score a saved PLY on every holdout.
    Eval {
        #[command(flatten)]
        output: Output,
        #[arg(long)]
        map: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let start = Instant::now();
    let command = Cli::parse().command;
    let output = match &command {
        Command::Inspect { dataset } => {
            let m = DatasetManifest::load(dataset)?;
            println!(
                "dataset={} model={:?} {}x{} train={} holdout={} poses={} depth={}",
                m.dataset,
                m.camera_model,
                m.width,
                m.height,
                m.num_train,
                m.num_holdout,
                m.pose_source,
                m.depth_source
            );
            return Ok(());
        }
        Command::Train { output, .. } | Command::Eval { output, .. } => output,
    };
    let m = DatasetManifest::load(&output.dataset)?;
    let device = brush_process::burn_init_setup().await;
    let mut log = None;
    let (splats, training, config) = match &command {
        Command::Train {
            max_gaussians,
            sh_degree,
            save_rrd,
            save_map: ply,
            use_htp_depth,
            max_frames,
            voxel_size,
            max_seed_per_anchor,
            ..
        } => {
            let cfg = IncrementalConfig {
                max_gaussians: *max_gaussians,
                sh_degree: *sh_degree,
                voxel_size: *voxel_size,
                max_seed_per_anchor: *max_seed_per_anchor,
                ..Default::default()
            };
            log = save_rrd.as_deref().map(rerun_log::start).transpose()?;
            let result = IncrementalTrainer::new(cfg.clone(), device)?
                .train(
                    &m,
                    &output.dataset,
                    *use_htp_depth,
                    *max_frames,
                    log.as_ref(),
                )
                .await?;
            if let Some(path) = ply {
                save_map(path, result.splats.clone()).await?;
            }
            (result.splats, Some(result.stats), Some(cfg))
        }
        Command::Eval { map, .. } => (load_map(map, &device).await?, None, None),
        Command::Inspect { .. } => unreachable!(),
    };
    let holdout = evaluate(
        &m,
        &output.dataset,
        &splats,
        output.save_renders.as_deref(),
        log.as_ref(),
    )
    .await?;
    if let Some(rec) = log {
        rec.flush_blocking()?;
    }
    #[derive(serde::Serialize)]
    struct Report {
        dataset: String,
        config: Option<IncrementalConfig>,
        training: Option<k1_splat_core::incremental::TrainingStats>,
        gaussians: u32,
        holdout: k1_splat_core::metrics::Evaluation,
        total_wall_seconds: f64,
    }
    let text = serde_json::to_string_pretty(&Report {
        dataset: m.dataset,
        config,
        training,
        gaussians: splats.num_splats(),
        holdout,
        total_wall_seconds: start.elapsed().as_secs_f64(),
    })?;
    std::fs::write(&output.output_json, format!("{text}\n"))?;
    println!("{text}");
    Ok(())
}
