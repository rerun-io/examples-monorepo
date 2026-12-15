//! CLI entry point for Booster K1 real-time stereo Gaussian splatting SLAM on Brush (wgpu).

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "k1-splat", about = "Real-time stereo 3DGS-SLAM trainer on Brush (wgpu/Vulkan)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a prepared dataset manifest and report split counts.
    Inspect {
        #[arg(long)]
        dataset: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect { dataset } => {
            let m = k1_splat_core::dataset::DatasetManifest::load(&dataset)?;
            println!(
                "dataset={} model={:?} {}x{} train={} holdout={} poses={} depth={}",
                m.dataset, m.camera_model, m.width, m.height, m.num_train, m.num_holdout, m.pose_source, m.depth_source
            );
        }
    }
    Ok(())
}
