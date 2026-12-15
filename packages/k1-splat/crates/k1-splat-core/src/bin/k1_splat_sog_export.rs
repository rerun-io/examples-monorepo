//! Export a Brush PLY to native and SOG v2 recordings for rerun-canonical.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use k1_splat_core::{
    dataset::{DatasetManifest, load_frame},
    rerun_log::{SogCompressionStats, log_frame, log_splats_raw_gaussian, log_splats_sog, start},
    sog::Scene,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Parser)]
#[command(
    about = "Write raw.rrd and sog.rrd from a Brush PLY. Requires the Rerun Rust CLI for RRD optimization."
)]
struct Args {
    #[arg(long)]
    ply: PathBuf,
    #[arg(long)]
    out_dir: PathBuf,
    /// Include poses, RGB and depth from this manifest directory in both recordings.
    #[arg(long)]
    dataset: Option<PathBuf>,
    #[arg(long, requires = "dataset")]
    max_frames: Option<usize>,
    #[arg(long, requires = "dataset")]
    use_htp_depth: bool,
}

fn optimize(input: &Path, output: &Path) -> Result<u64> {
    let result = Command::new("rerun")
        .args(["rrd", "optimize", "--output"])
        .arg(output)
        .arg(input)
        .output()
        .context("running rerun rrd optimize")?;
    ensure!(
        result.status.success(),
        "RRD optimization failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let size = fs::metadata(output)?.len();
    ensure!(size > 0, "empty recording");
    fs::remove_file(input)?;
    Ok(size)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args = Args::parse();
    let file = tokio::fs::File::open(&args.ply).await?;
    let data = brush_serde::load_splat_from_ply(tokio::io::BufReader::new(file), None)
        .await?
        .data;
    let scene = Scene::new(&data)?;
    fs::create_dir_all(&args.out_dir)?;
    let id = rand::random::<u64>();
    let raw = args.out_dir.join(format!("raw-{id}.rrd"));
    let sog = args.out_dir.join(format!("sog-{id}.rrd"));
    {
        let native = start(&raw)?;
        let compressed = start(&sog)?;
        log_splats_raw_gaussian(&native, &scene)?;
        log_splats_sog(&compressed, &scene)?;
        if let Some(dir) = args.dataset {
            let manifest = DatasetManifest::load(&dir)?;
            for record in manifest
                .frames
                .iter()
                .take(args.max_frames.unwrap_or(usize::MAX))
            {
                let frame = load_frame(&dir, record, args.use_htp_depth)?;
                log_frame(&native, &manifest, &frame)?;
                log_frame(&compressed, &manifest, &frame)?;
            }
        }
        native.flush_blocking()?;
        compressed.flush_blocking()?;
    }
    let raw_bytes = optimize(&raw, &args.out_dir.join("raw.rrd"))?;
    let sog_bytes = optimize(&sog, &args.out_dir.join("sog.rrd"))?;
    let stats = SogCompressionStats {
        splats: data.num_splats(),
        raw_bytes,
        sog_bytes,
        compression_ratio: raw_bytes as f64 / sog_bytes as f64,
    };
    println!("{}", serde_json::to_string(&stats)?);
    Ok(())
}
