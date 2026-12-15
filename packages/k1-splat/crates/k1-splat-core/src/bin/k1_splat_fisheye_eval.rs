//! Score exported PLYs without training-time exposure or vignette corrections.
use anyhow::Result;
use clap::Parser;
use k1_splat_core::{
    dataset::{CameraModelKind, DatasetManifest},
    fisheye_eval::{matched, rings},
    incremental::load_map,
};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Training dataset for the source PLY.
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    map: PathBuf,
    /// Render into this pinhole dataset's exact holdouts.
    #[arg(long)]
    target_dataset: Option<PathBuf>,
    /// Second PLY trained on the target dataset.
    #[arg(long, requires = "target_dataset")]
    rectified_map: Option<PathBuf>,
    /// Optional native sensor support PNG. Zero excludes a pixel from both rings.
    #[arg(long)]
    valid_mask: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let m = DatasetManifest::load(&args.dataset)?;
    let device = brush_process::burn_init_setup().await;
    let map = load_map(&args.map, &device).await?;
    let native = if m.depth_camera.is_some() {
        Some(rings(&m, &args.dataset, &map, args.valid_mask.as_deref()).await?)
    } else {
        None
    };
    let target = args
        .target_dataset
        .as_deref()
        .or_else(|| (m.camera_model == CameraModelKind::Pinhole).then_some(args.dataset.as_path()));
    let comparison = if let Some(root) = target {
        let reference = match &args.rectified_map {
            Some(p) => Some(load_map(p, &device).await?),
            None => None,
        };
        Some(matched(&m, root, &map, reference.as_ref()).await?)
    } else {
        None
    };
    anyhow::ensure!(
        native.is_some() || comparison.is_some(),
        "provide a pinhole target or a depth camera"
    );
    let report = serde_json::json!({
        "dataset":m.dataset,"holdouts":m.num_holdout,"map":args.map,"rectified_map":args.rectified_map,
        "matched":comparison,"native":native
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
