//! CLI for incremental K1 mapping and held-out evaluation.
use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use k1_splat_core::{
    dataset::DatasetManifest,
    fast_train::FastTrainPreset,
    incremental::{IncrementalConfig, IncrementalTrainer, bench_step, load_map, save_map},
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

#[derive(Args)]
struct TrainOptions {
    #[arg(long, value_enum)]
    preset: Option<FastTrainPreset>,
    #[arg(long)]
    sh_degree: Option<u32>,
    #[arg(long)]
    ssim_weight: Option<f32>,
    #[arg(long)]
    pixel_density: Option<f32>,
    #[arg(long, num_args=0..=1, default_missing_value="true", require_equals=true)]
    morton: Option<bool>,
    #[arg(long, num_args=0..=1, default_missing_value="true", require_equals=true)]
    pyramid: Option<bool>,
    #[arg(long)]
    photometric: bool,
    #[arg(long)]
    thermal_duty: Option<f32>,
    #[arg(long, default_value_t=IncrementalConfig::default().prep_steps)]
    prep_steps: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().post_seed_steps)]
    post_seed_steps: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().post_prune_steps)]
    post_prune_steps: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().batch_size)]
    batch_size: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().anchors_per_batch)]
    anchors_per_batch: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().max_gaussians)]
    max_gaussians: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().voxel_size)]
    voxel_size: f32,
    #[arg(long, default_value_t=IncrementalConfig::default().max_seed_per_anchor)]
    max_seed_per_anchor: usize,
}

impl TrainOptions {
    fn config(&self) -> IncrementalConfig {
        let defaults = IncrementalConfig::for_preset(self.preset);
        IncrementalConfig {
            sh_degree: self.sh_degree.unwrap_or(defaults.sh_degree),
            pixel_density: self.pixel_density.unwrap_or(defaults.pixel_density),
            ssim_weight: self.ssim_weight.unwrap_or(defaults.ssim_weight),
            use_morton: self.morton.unwrap_or(defaults.use_morton),
            use_pyramid: self.pyramid.unwrap_or(defaults.use_pyramid),
            photometric: self.photometric,
            thermal_duty: self.thermal_duty,
            prep_steps: self.prep_steps,
            post_seed_steps: self.post_seed_steps,
            post_prune_steps: self.post_prune_steps,
            batch_size: self.batch_size,
            anchors_per_batch: self.anchors_per_batch,
            max_gaussians: self.max_gaussians,
            voxel_size: self.voxel_size,
            max_seed_per_anchor: self.max_seed_per_anchor,
            ..defaults
        }
    }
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
        #[command(flatten)]
        options: TrainOptions,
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
    },
    /// Time full-resolution training steps at fixed Gaussian counts.
    BenchStep {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "10000,25000,50000,100000"
        )]
        gaussians: Vec<usize>,
        #[arg(long, default_value_t = 50)]
        steps: usize,
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        #[arg(long, value_enum)]
        preset: FastTrainPreset,
        #[arg(long)]
        output_json: PathBuf,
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
        Command::BenchStep {
            dataset,
            gaussians,
            steps,
            warmup,
            preset,
            output_json,
        } => {
            let m = DatasetManifest::load(dataset)?;
            let device = brush_process::burn_init_setup().await;
            let rows = bench_step(&m, dataset, device, gaussians, *steps, *warmup, *preset).await?;
            std::fs::write(
                output_json,
                format!("{}\n", serde_json::to_string_pretty(&rows)?),
            )?;
            return Ok(());
        }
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
    let (splats, training, config, photometric) = match &command {
        Command::Train {
            options,
            save_rrd,
            save_map: ply,
            use_htp_depth,
            max_frames,
            ..
        } => {
            let cfg = options.config();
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
            (
                result.splats,
                Some(result.stats),
                Some(cfg),
                result.photometric,
            )
        }
        Command::Eval { map, .. } => (load_map(map, &device).await?, None, None, None),
        Command::Inspect { .. } | Command::BenchStep { .. } => unreachable!(),
    };
    let holdout = evaluate(
        &m,
        &output.dataset,
        &splats,
        photometric.as_ref(),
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
