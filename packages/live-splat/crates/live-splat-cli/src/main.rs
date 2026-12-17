//! CLI for depth-agnostic, camera-agnostic real-time Gaussian splatting on Brush (wgpu).

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use live_splat_core::{
    exoego::{ExoEgoLoadConfig, ExoEgoReadOptions, load_exoego_dataset},
    fast_schedule::FastSchedule,
    fast_train::FastTrainPreset,
    frame::DatasetManifest,
    incremental::{
        IncrementalConfig, IncrementalTrainer, bench_step_with_ppisp, load_map, save_map,
    },
    live::{LiveConfig, LoopClosureMode, SyntheticDrift, live},
    metrics::evaluate_frames,
    ppisp::PpispConfig,
    rerun_log::{log_splats_sog, open_rrd},
    sog::Scene,
};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
#[value(rename_all = "kebab-case")]
enum DepthProviderChoice {
    Recording,
    None,
}

#[derive(Parser)]
#[command(
    name = "live-splat",
    about = "Depth-agnostic, camera-agnostic Gaussian splatting on Brush"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct TrainArgs {
    #[arg(long)]
    dataset: Option<PathBuf>,
    #[arg(long, default_value = "recording")]
    depth_provider: DepthProviderChoice,
    #[arg(long)]
    preset: Option<FastTrainPreset>,
    #[command(flatten)]
    schedule: FastSchedule,
    #[arg(long)]
    max_gaussians: Option<usize>,
    #[arg(long)]
    sh_degree: Option<u32>,
    #[arg(long)]
    pixel_density: Option<f32>,
    #[arg(long)]
    ssim_weight: Option<f32>,
    #[arg(long)]
    ssim_every: Option<usize>,
    #[arg(long)]
    morton_every_batches: Option<usize>,
    #[arg(long)]
    use_morton: Option<bool>,
    #[arg(long)]
    use_pyramid: Option<bool>,
    #[arg(long)]
    prune: Option<bool>,
    #[arg(long)]
    max_steps: Option<usize>,
    #[arg(long)]
    eval_every_steps: Option<usize>,
    #[arg(long, value_delimiter = ',')]
    target_psnr: Vec<f64>,
    #[arg(long)]
    voxel_size: Option<f32>,
    #[arg(long)]
    max_seed_per_anchor: Option<usize>,
    #[arg(long)]
    seed_stride: Option<usize>,
    #[arg(long)]
    batch_size: Option<usize>,
    #[arg(long)]
    anchors_per_batch: Option<usize>,
    #[arg(long)]
    prep_steps: Option<usize>,
    #[arg(long)]
    post_seed_steps: Option<usize>,
    #[arg(long)]
    post_prune_steps: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long)]
    mask_path: Option<PathBuf>,
    #[arg(long)]
    pose_opt: Option<bool>,
    #[arg(long)]
    lr_pose_opt: Option<f32>,
    #[arg(long)]
    depth_loss_weight: Option<f32>,
    #[arg(long)]
    depth_loss_every: Option<usize>,
    #[arg(long)]
    anti_needle_weight: Option<f32>,
    #[arg(long)]
    max_cov_scale: Option<f32>,
    #[arg(long)]
    max_cov_scale_weight: Option<f32>,
    #[arg(long)]
    ppisp_full: bool,
    #[arg(long)]
    ppisp_exposure: bool,
    #[arg(long)]
    ppisp_vignette: bool,
    #[arg(long)]
    ppisp_rim_falloff: bool,
    #[arg(long)]
    force_rim_falloff: bool,
    #[arg(long)]
    ppisp_ccm: bool,
    #[arg(long)]
    ppisp_crf: bool,
    #[arg(long)]
    ppisp_controller: bool,
    #[arg(long)]
    ppisp_lr: Option<f32>,
    #[arg(long)]
    ppisp_controller_lr: Option<f32>,
    #[arg(long)]
    ppisp_spatial_update_every: Option<usize>,
    #[arg(long)]
    profile_stages: bool,
}

impl TrainArgs {
    fn to_config(&self, is_live: bool) -> IncrementalConfig {
        let fast_converge = self.schedule.fast_converge;
        let mut cfg = if is_live {
            IncrementalConfig::for_live(
                self.preset,
                self.max_gaussians
                    .unwrap_or_else(|| IncrementalConfig::default().max_gaussians),
                fast_converge,
            )
        } else {
            let mut c = IncrementalConfig::for_preset(self.preset);
            c.schedule = self.schedule;
            if fast_converge {
                c.morton_every_batches = 16;
            }
            c
        };
        if let Some(v) = self.max_gaussians {
            cfg.max_gaussians = v;
        }
        if let Some(v) = self.sh_degree {
            cfg.sh_degree = v;
        }
        if let Some(v) = self.pixel_density {
            cfg.pixel_density = v;
        }
        if let Some(v) = self.ssim_weight {
            cfg.ssim_weight = v;
        }
        if let Some(v) = self.ssim_every {
            cfg.ssim_every = v;
        }
        let default_morton_interval = if is_live { 4 } else { 1 };
        let requested_morton = self.morton_every_batches.unwrap_or(default_morton_interval);
        cfg.morton_every_batches = if fast_converge && requested_morton == default_morton_interval {
            16
        } else {
            requested_morton
        };
        if let Some(v) = self.use_morton {
            cfg.use_morton = v;
        }
        if let Some(v) = self.use_pyramid {
            cfg.use_pyramid = v;
        }
        if let Some(v) = self.prune {
            cfg.prune = v;
        }
        cfg.max_steps = self.max_steps;
        if let Some(v) = self.eval_every_steps {
            cfg.eval_every_steps = v;
        }
        cfg.target_psnr = self.target_psnr.clone();
        if let Some(v) = self.voxel_size {
            cfg.voxel_size = v;
        }
        if let Some(v) = self.max_seed_per_anchor {
            cfg.max_seed_per_anchor = v;
        }
        if let Some(v) = self.seed_stride {
            cfg.seed_stride = v;
        }
        if let Some(v) = self.batch_size {
            cfg.batch_size = v;
        }
        if let Some(v) = self.anchors_per_batch {
            cfg.anchors_per_batch = v;
        }
        if let Some(v) = self.prep_steps {
            cfg.prep_steps = v;
        }
        if let Some(v) = self.post_seed_steps {
            cfg.post_seed_steps = v;
        }
        if let Some(v) = self.post_prune_steps {
            cfg.post_prune_steps = v;
        }
        if let Some(v) = self.seed {
            cfg.seed = v;
        }
        cfg.mask_path = self.mask_path.clone();
        if let Some(v) = self.pose_opt {
            cfg.pose_opt = v;
        }
        if let Some(v) = self.lr_pose_opt {
            cfg.lr_pose_opt = v;
        }
        if let Some(v) = self.depth_loss_weight {
            cfg.depth_loss_weight = v;
        }
        if let Some(v) = self.depth_loss_every {
            cfg.depth_loss_every = v;
        }
        if let Some(v) = self.anti_needle_weight {
            cfg.anti_needle_weight = v;
        }
        if let Some(v) = self.max_cov_scale {
            cfg.max_cov_scale = v;
        }
        if let Some(v) = self.max_cov_scale_weight {
            cfg.max_cov_scale_weight = v;
        }
        let default_ppisp = PpispConfig::default();
        cfg.ppisp = PpispConfig {
            exposure: self.ppisp_full || self.ppisp_exposure,
            vignette: self.ppisp_full || self.ppisp_vignette,
            rim_falloff: self.ppisp_full || self.ppisp_rim_falloff || self.force_rim_falloff,
            ccm: self.ppisp_full || self.ppisp_ccm,
            crf: self.ppisp_full || self.ppisp_crf,
            controller: self.ppisp_controller,
            lr: if fast_converge && self.ppisp_lr.is_none_or(|v| v == default_ppisp.lr) {
                0.004
            } else {
                self.ppisp_lr.unwrap_or(default_ppisp.lr)
            },
            controller_lr: self
                .ppisp_controller_lr
                .unwrap_or(default_ppisp.controller_lr),
            spatial_update_every: self.ppisp_spatial_update_every.unwrap_or(if fast_converge {
                8
            } else {
                default_ppisp.spatial_update_every
            }),
        };
        cfg.force_rim_falloff = self.force_rim_falloff;
        cfg.profile_stages = self.profile_stages;
        cfg
    }
}

#[derive(Args)]
struct GaussSurfTrainArgs {
    #[arg(long)]
    video_id: String,
    #[arg(long)]
    bundle: PathBuf,
    #[arg(long)]
    layer: Vec<PathBuf>,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    out_ply: Option<PathBuf>,
    #[arg(long)]
    out_json: Option<PathBuf>,
    #[arg(long, default_value_t = 3000)]
    steps: usize,
    #[arg(long, default_value_t = 250_000)]
    max_gaussians: usize,
    #[arg(long)]
    mesh_voxel_size: Option<f32>,
    #[arg(long, default_value_t = 3)]
    sh_degree: u32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 1.0)]
    pixel_density: f32,
    #[arg(long, default_value_t = 0.2)]
    ssim_weight: f32,
    #[arg(long, default_value_t = 1)]
    ssim_every: usize,
    #[arg(long, default_value_t = 4)]
    surface_every: usize,
    #[arg(long, default_value_t = 480)]
    surface_max_dim: u32,
    #[arg(long, default_value_t = 400)]
    surface_start_step: usize,
    #[arg(long, default_value_t = 400)]
    surface_ramp_steps: usize,
    #[arg(long)]
    surface_gate_start: Option<usize>,
    #[arg(long, default_value_t = 3.2)]
    base_depth_weight: f32,
    #[arg(long, default_value_t = 1.0)]
    prior_weight: f32,
    #[arg(long, default_value_t = 0.5)]
    consistency_weight: f32,
    #[arg(long, default_value_t = 0.55)]
    final_consistency_weight: f32,
    #[arg(long, default_value_t = 2200)]
    consistency_boost_start: usize,
    #[arg(long, default_value_t = 400)]
    consistency_boost_ramp: usize,
    #[arg(long, default_value_t = 1.0)]
    base_flat_weight: f32,
    #[arg(long, default_value_t = 0.1)]
    ratio_weight: f32,
    #[arg(long)]
    downscale_every: Option<usize>,
    #[arg(long, default_value_t = 2.5e-4)]
    base_mean_lr: f32,
    #[arg(long, default_value_t = 2.5e-6)]
    base_mean_lr_final: f32,
    #[arg(long, default_value_t = 0.002)]
    rot_lr: f32,
    #[arg(long, default_value_t = 0.006)]
    scale_lr: f32,
    #[arg(long, default_value_t = 0.005)]
    sh_lr: f32,
    #[arg(long, default_value_t = 0.05)]
    sh_rest_scale: f32,
    #[arg(long, default_value_t = 0.05)]
    opacity_lr: f32,
    #[arg(long, default_value_t = 0.4)]
    init_opacity: f32,
    #[arg(long, default_value_t = 0.05)]
    flat_ratio: f32,
    #[arg(long, default_value_t = 0.85)]
    scale_mult: f32,
    #[arg(long, default_value_t = 1.0)]
    surface_weight_mult: f32,
    #[arg(long, default_value_t = 0.12)]
    max_cov_scale_ratio: f32,
    #[arg(long, default_value_t = 1.0)]
    max_cov_scale_weight: f32,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    fast_converge: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    packed_adam: bool,
    #[arg(long, default_value_t = 16)]
    flush_every: u32,
    #[arg(long)]
    short_loss: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    progressive_resolution: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    progressive_sh: bool,
    #[arg(long, default_value_t = 100)]
    relocate_every: usize,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    morton: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    random_background: bool,
    #[arg(long)]
    ppisp_exposure: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    eval_holdout: bool,
    #[arg(long)]
    raw: bool,
    #[arg(long)]
    profile_stages: bool,
}

#[derive(Subcommand)]
enum Command {
    Train {
        #[command(flatten)]
        train: TrainArgs,
        #[arg(long)]
        max_frames: Option<usize>,
        #[arg(long)]
        out_ply: Option<PathBuf>,
        #[arg(long)]
        out_rrd: Option<PathBuf>,
        #[arg(long)]
        save_renders: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    Live {
        #[command(flatten)]
        train: Box<TrainArgs>,
        #[arg(long)]
        rate_hz: Option<f64>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        use_timestamps: bool,
        #[arg(long, default_value_t = 1.0)]
        rate_scale: f64,
        #[arg(long, default_value_t = 1)]
        min_batch_frames: usize,
        #[arg(long, default_value_t = 80)]
        max_wait_ms: u64,
        #[arg(long, default_value_t = 600.0)]
        checkpoint_every_secs: f64,
        #[arg(long, default_value_t = 0.0)]
        extra_train_secs: f64,
        #[arg(long)]
        synthetic_drift: Option<SyntheticDrift>,
        #[arg(long, value_enum, default_value = "reanchor")]
        loop_closure_mode: LoopClosureMode,
        #[arg(long)]
        pose_revisions: Option<PathBuf>,
        #[arg(long)]
        out_ply: Option<PathBuf>,
        #[arg(long)]
        out_rrd: Option<PathBuf>,
        #[arg(long)]
        connect_rrd: Option<String>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        sog_rrd: bool,
        #[arg(long, default_value_t = 0.5)]
        snapshot_every_secs: f64,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        log_depth: bool,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        z_up: bool,
        #[arg(long)]
        save_renders: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// One or more stacked `exoego:v2` `.rrd` files (alternative to `--dataset`).
        #[arg(long = "rrd")]
        rrd_paths: Vec<PathBuf>,
        #[arg(long, default_value = "/world/rig_00")]
        rig: String,
        #[arg(long, default_value = "cam_00")]
        camera: String,
        #[arg(long)]
        depth_camera: Option<String>,
        #[arg(long)]
        timeline: Option<String>,
        #[arg(long)]
        max_frames: Option<usize>,
        #[arg(long, default_value_t = 1)]
        frame_stride: usize,
        #[arg(long, default_value_t = 10)]
        holdout_every: usize,
        #[arg(long, default_value_t = 40)]
        max_holdout: usize,
        #[arg(long, default_value_t = 1)]
        min_confidence: u8,
        #[arg(long, default_value_t = 1)]
        downscale: u32,
        #[arg(long)]
        force_pinhole: bool,
    },
    Eval {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        ply: PathBuf,
        #[arg(long)]
        save_renders: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    Bench {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, value_delimiter = ',', default_values_t = vec![10_000, 25_000, 50_000])]
        gaussians: Vec<usize>,
        #[arg(long, default_value_t = 30)]
        steps: usize,
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        #[arg(long, default_value = "balanced")]
        preset: FastTrainPreset,
        #[arg(long)]
        ppisp_full: bool,
        #[arg(long)]
        ppisp_controller: bool,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Render a `live` run's map from every logged camera pose as an AV1 `VideoStream` (+ `DepthVideoStream`) layer.
    /// Pass the same input (`--rrd`/`--dataset` and frame flags) the run used; runs offline, after training.
    RenderLayer {
        /// The run's `.rrd` (`live --out-rrd`), with `SogSplats3D` snapshots and camera poses.
        #[arg(long)]
        splats: PathBuf,
        /// Layer `.rrd` to write (same recording id as `--splats`, so it stacks onto it).
        #[arg(long)]
        out_rrd: PathBuf,
        #[arg(long)]
        dataset: Option<PathBuf>,
        #[arg(long = "rrd")]
        rrd_paths: Vec<PathBuf>,
        #[arg(long, default_value = "/world/rig_00")]
        rig: String,
        #[arg(long, default_value = "cam_00")]
        camera: String,
        #[arg(long)]
        timeline: Option<String>,
        #[arg(long)]
        max_frames: Option<usize>,
        #[arg(long, default_value_t = 1)]
        frame_stride: usize,
        #[arg(long, default_value_t = 10)]
        holdout_every: usize,
        #[arg(long, default_value_t = 40)]
        max_holdout: usize,
        #[arg(long, default_value_t = 1)]
        downscale: u32,
        #[arg(long)]
        force_pinhole: bool,
        #[arg(long, default_value = "/world/rig_00/cam_00/pinhole/splat_rgb")]
        rgb_entity: String,
        #[arg(long, default_value = "/world/rig_00/cam_00/pinhole/splat_depth")]
        depth_entity: String,
        /// Skip the depth render.
        #[arg(long)]
        no_depth: bool,
        /// Depth codes per metre (10-bit, so 1023 / meter m is the farthest depth).
        #[arg(long, default_value_t = 100.0)]
        depth_meter: f32,
        /// Colormap range of the depth render (m).
        #[arg(long, default_value_t = 4.0)]
        depth_range_m: f32,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: String,
        #[arg(long, default_value_t = 30)]
        crf: u32,
        #[arg(long, default_value_t = 30)]
        keyint: u32,
        #[arg(long)]
        recording_id: Option<String>,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    GaussSurfPublish {
        #[arg(long)]
        ply: PathBuf,
        #[arg(long)]
        cameras: PathBuf,
        #[arg(long)]
        video_id: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        reference: Vec<PathBuf>,
        #[arg(long)]
        raw: bool,
    },
    GaussSurfTrain(Box<GaussSurfTrainArgs>),
    SogExport {
        #[arg(long)]
        ply: PathBuf,
        #[arg(long)]
        out_rrd: PathBuf,
    },
}

fn write_json(path: Option<&PathBuf>, value: &impl serde::Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    if let Some(p) = path {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, &text)?;
    }
    println!("{text}");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train {
            train,
            max_frames,
            out_ply,
            out_rrd,
            save_renders,
            out_json,
        } => {
            let device = brush_process::burn_init_setup().await;
            let dataset = train
                .dataset
                .as_ref()
                .context("--dataset is required for `train`")?;
            let m = DatasetManifest::load(dataset)?;
            let cfg = train.to_config(false);
            let rec = out_rrd.as_deref().map(open_rrd).transpose()?;
            let load_depth = train.depth_provider == DepthProviderChoice::Recording;
            let holdout = m.load_holdout(dataset)?;
            let trainer = IncrementalTrainer::new(cfg, device)?;
            let result = trainer
                .train(
                    m.train_source(dataset, load_depth)?,
                    &holdout,
                    max_frames,
                    rec.as_ref(),
                )
                .await?;
            let eval = evaluate_frames(
                &holdout,
                &result.splats,
                result.ppisp.as_ref(),
                save_renders.as_deref(),
                rec.as_ref(),
                true,
            )
            .await?;
            if let Some(path) = out_ply {
                save_map(&path, result.splats).await?;
            }
            if let Some(r) = rec {
                r.flush_blocking()?;
            }
            let summary = serde_json::json!({
                "dataset": m.dataset,
                "stats": result.stats,
                "progress": result.progress,
                "stage_profile": result.stage_profile,
                "holdout": eval,
            });
            write_json(out_json.as_ref(), &summary)?;
        }
        Command::Live {
            train,
            rate_hz,
            use_timestamps,
            rate_scale,
            min_batch_frames,
            max_wait_ms,
            checkpoint_every_secs,
            extra_train_secs,
            synthetic_drift,
            loop_closure_mode,
            pose_revisions,
            out_ply,
            out_rrd,
            connect_rrd,
            sog_rrd,
            snapshot_every_secs,
            log_depth,
            z_up,
            save_renders,
            out_json,
            rrd_paths,
            rig,
            camera,
            depth_camera,
            timeline,
            max_frames,
            frame_stride,
            holdout_every,
            max_holdout,
            min_confidence,
            downscale,
            force_pinhole,
        } => {
            let device = brush_process::burn_init_setup().await;
            let cfg = train.to_config(true);
            let opts = LiveConfig {
                rate_hz,
                use_timestamps,
                rate_scale,
                min_batch_frames,
                max_wait_ms,
                checkpoint_every_secs,
                extra_train_secs,
                synthetic_drift,
                loop_closure_mode,
                pose_revisions_path: pose_revisions,
                out_ply,
                out_rrd,
                connect_rrd,
                sog_rrd,
                snapshot_every_secs,
                log_depth,
                z_up,
                save_renders,
            };
            let load_depth = train.depth_provider == DepthProviderChoice::Recording;
            let (source, holdout) = if !rrd_paths.is_empty() {
                let ds = load_exoego_dataset(&ExoEgoLoadConfig {
                    rrd_paths,
                    read: ExoEgoReadOptions {
                        rig_path: rig,
                        camera_name: camera,
                        depth_camera_name: depth_camera,
                        timeline,
                        max_frames,
                        frame_stride,
                        decode_depth: load_depth,
                        force_pinhole,
                    },
                    holdout_every,
                    max_holdout,
                    min_confidence,
                    downscale,
                })
                .await?;
                (ds.train, ds.holdout)
            } else {
                let dataset = train
                    .dataset
                    .as_ref()
                    .context("provide either --dataset <DIR> or --rrd <FILE>")?;
                let m = DatasetManifest::load(dataset)?;
                (
                    m.train_source(dataset, load_depth)?,
                    m.load_holdout(dataset)?,
                )
            };
            let summary = live(source, &holdout, device, cfg, opts, None, None).await?;
            write_json(out_json.as_ref(), &summary)?;
        }
        Command::Eval {
            dataset,
            ply,
            save_renders,
            out_json,
        } => {
            let device = brush_process::burn_init_setup().await;
            let m = DatasetManifest::load(&dataset)?;
            let eval = evaluate_frames(
                &m.load_holdout(&dataset)?,
                &load_map(&ply, &device).await?,
                None,
                save_renders.as_deref(),
                None,
                true,
            )
            .await?;
            write_json(out_json.as_ref(), &eval)?;
        }
        Command::Bench {
            dataset,
            gaussians,
            steps,
            warmup,
            preset,
            ppisp_full,
            ppisp_controller,
            out_json,
        } => {
            let device = brush_process::burn_init_setup().await;
            let m = DatasetManifest::load(&dataset)?;
            let ppisp = if ppisp_full {
                PpispConfig::full(ppisp_controller)
            } else {
                PpispConfig::default()
            };
            let res = bench_step_with_ppisp(
                &m, &dataset, device, &gaussians, steps, warmup, preset, ppisp,
            )
            .await?;
            write_json(out_json.as_ref(), &res)?;
        }
        Command::RenderLayer {
            splats,
            out_rrd,
            dataset,
            rrd_paths,
            rig,
            camera,
            timeline,
            max_frames,
            frame_stride,
            holdout_every,
            max_holdout,
            downscale,
            force_pinhole,
            rgb_entity,
            depth_entity,
            no_depth,
            depth_meter,
            depth_range_m,
            ffmpeg,
            crf,
            keyint,
            recording_id,
            out_json,
        } => {
            let device = brush_process::burn_init_setup().await;
            let source = if !rrd_paths.is_empty() {
                load_exoego_dataset(&ExoEgoLoadConfig {
                    rrd_paths,
                    read: ExoEgoReadOptions {
                        rig_path: rig,
                        camera_name: camera,
                        depth_camera_name: None,
                        timeline,
                        max_frames,
                        frame_stride,
                        decode_depth: false,
                        force_pinhole,
                    },
                    holdout_every,
                    max_holdout,
                    min_confidence: 0,
                    downscale,
                })
                .await?
                .train
            } else {
                let dataset = dataset.context("provide either --dataset <DIR> or --rrd <FILE>")?;
                DatasetManifest::load(&dataset)?.train_source(&dataset, false)?
            };
            // Keep only index and camera per frame; the decoded RGB is dropped as frames are read.
            let frames: Vec<live_splat_core::render_layer::LayerFrame> = source
                .frames
                .map(|f| f.map(|f| (&f).into()))
                .collect::<Result<_>>()?;
            let stats = live_splat_core::render_layer::render_layer(
                &frames,
                &device,
                &live_splat_core::render_layer::RenderLayerOptions {
                    splat_rrd: splats,
                    out_rrd,
                    rgb_entity,
                    depth_entity: (!no_depth).then_some(depth_entity),
                    depth_meter,
                    depth_range_m,
                    ffmpeg,
                    crf,
                    keyint,
                    recording_id,
                },
            )
            .await?;
            write_json(out_json.as_ref(), &stats)?;
        }
        Command::GaussSurfPublish {
            ply,
            cameras,
            video_id,
            output,
            reference,
            raw,
        } => {
            use live_splat_core::gauss_surf_publish::{References, load_render_cameras, publish};
            let start = std::time::Instant::now();
            let cameras = load_render_cameras(&cameras)?;
            let msg =
                brush_serde::import::load_splat_from_ply(tokio::fs::File::open(ply).await?, None)
                    .await?;
            let refs = References::load(&reference).await?;
            let stats = publish(&output, &video_id, &msg.data, &cameras, refs, raw).await?;
            write_json(
                None,
                &serde_json::json!({"total_seconds":start.elapsed().as_secs_f64(),"publication":stats}),
            )?;
        }
        Command::GaussSurfTrain(args) => {
            use live_splat_core::{
                frame::FrameSplit,
                gauss_surf_publish::{
                    load_bundle_for_training, load_render_cameras, publish_splats,
                },
                map::MeshSeed,
                surface::SurfaceLossConfig,
            };
            let total_start = std::time::Instant::now();
            let ingest_start = std::time::Instant::now();
            let surface_cap = (args.surface_max_dim > 0).then_some(args.surface_max_dim);
            let data = load_bundle_for_training(&args.layer, &args.bundle, surface_cap).await?;
            let ingest_seconds = ingest_start.elapsed().as_secs_f64();

            let (train_frames, holdout_frames): (Vec<_>, Vec<_>) = data
                .frames
                .into_iter()
                .partition(|f| f.split == FrameSplit::Train);
            let mut mesh = MeshSeed {
                positions: data
                    .mesh
                    .vertices
                    .into_iter()
                    .map(glam::Vec3::from_array)
                    .collect(),
                colors: data.mesh.colors,
                scales: None,
                normals: data
                    .mesh
                    .normals
                    .map(|ns| ns.into_iter().map(glam::Vec3::from_array).collect()),
                init_opacity: Some(args.init_opacity),
                flat_ratio: Some(args.flat_ratio),
                scale_multiplier: Some(args.scale_mult),
            };
            if args.mesh_voxel_size.is_some() || mesh.positions.len() > args.max_gaussians {
                mesh = mesh.decimate(args.mesh_voxel_size, args.max_gaussians)?;
            }
            let scene_scale = data.scene_scale_m.max(1e-3);
            let sw = args.surface_weight_mult;
            let surface_cfg = SurfaceLossConfig {
                depth_weight: args.base_depth_weight * sw / scene_scale,
                prior_weight: args.prior_weight * sw,
                consistency_weight: args.consistency_weight * sw,
                final_consistency_weight: args.final_consistency_weight * sw,
                consistency_boost_start: args.consistency_boost_start,
                consistency_boost_ramp: args.consistency_boost_ramp,
                flat_weight: args.base_flat_weight / scene_scale,
                ratio_weight: args.ratio_weight,
                start_step: args.surface_start_step,
                ramp_steps: args.surface_ramp_steps,
                gate_start: args.surface_gate_start,
                max_dim: surface_cap,
                ..Default::default()
            };
            let cfg = IncrementalConfig {
                schedule: FastSchedule {
                    fast_converge: args.fast_converge,
                    packed_adam: args.packed_adam,
                    flush_every: args.flush_every,
                    short_loss: args.short_loss,
                    progressive_resolution: args.progressive_resolution
                        && args.downscale_every.is_none(),
                    progressive_sh: args.progressive_sh,
                    relocate_every: args.relocate_every,
                },
                lr_override: Some(live_splat_core::incremental::SplatLrConfig {
                    mean_init: args.base_mean_lr * scene_scale,
                    mean_final: args.base_mean_lr_final * scene_scale,
                    rot: args.rot_lr,
                    scale: args.scale_lr,
                    sh: args.sh_lr,
                    sh_rest_scale: args.sh_rest_scale,
                    opacity: args.opacity_lr,
                }),
                max_cov_scale: args.max_cov_scale_ratio * scene_scale,
                max_cov_scale_weight: args.max_cov_scale_weight,
                max_gaussians: args.max_gaussians,
                sh_degree: args.sh_degree,
                seed: args.seed,
                pixel_density: args.pixel_density,
                ssim_weight: args.ssim_weight,
                ssim_every: args.ssim_every,
                use_morton: args.morton,
                downscale_every: args.downscale_every,
                surface_loss: Some(surface_cfg),
                surface_loss_every: args.surface_every,
                random_background: args.random_background,
                ppisp: PpispConfig {
                    exposure: args.ppisp_exposure,
                    ..Default::default()
                },
                profile_stages: args.profile_stages,
                ..Default::default()
            };
            let device = brush_process::burn_init_setup().await;
            let train_start = std::time::Instant::now();
            let result = IncrementalTrainer::new(cfg, device)?
                .train_offline(&train_frames, Some(mesh), args.steps)
                .await?;
            let train_seconds = train_start.elapsed().as_secs_f64();

            let eval_start = std::time::Instant::now();
            let holdout_eval = if args.eval_holdout && !holdout_frames.is_empty() {
                Some(
                    evaluate_frames(&holdout_frames, &result.splats, None, None, None, false)
                        .await?,
                )
            } else {
                None
            };
            let eval_seconds = eval_start.elapsed().as_secs_f64();

            if let Some(ply_path) = &args.out_ply {
                save_map(ply_path, result.splats.clone()).await?;
            }

            let publication = if let Some(out_dir) = &args.output {
                let cameras = load_render_cameras(&args.bundle.join("cameras_all.json"))?;
                Some(
                    publish_splats(
                        out_dir,
                        &args.video_id,
                        &result.splats,
                        &cameras,
                        data.refs,
                        args.raw,
                    )
                    .await?,
                )
            } else {
                None
            };

            let summary = serde_json::json!({
                "video_id": args.video_id,
                "scene_scale_m": scene_scale,
                "train_frames": train_frames.len(),
                "holdout_frames": holdout_frames.len(),
                "ingest_seconds": ingest_seconds,
                "train_wall_seconds": train_seconds,
                "eval_seconds": eval_seconds,
                "total_seconds": total_start.elapsed().as_secs_f64(),
                "training": result.stats,
                "stage_profile": result.stage_profile,
                "holdout_eval_rust": holdout_eval,
                "publication": publication,
            });
            write_json(args.out_json.as_ref(), &summary)?;
        }
        Command::SogExport { ply, out_rrd } => {
            let msg =
                brush_serde::import::load_splat_from_ply(tokio::fs::File::open(&ply).await?, None)
                    .await?;
            let scene = Scene::new(&msg.data)?;
            let rec = open_rrd(&out_rrd)?;
            log_splats_sog(&rec, &scene)?;
            rec.flush_blocking()?;
            let summary = serde_json::json!({
                "splats": scene.num_splats(),
                "degree": scene.sh_degree(),
                "out_rrd": out_rrd,
            });
            write_json(None, &summary)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn local_gauss_surf_inputs() {
        let cli = Cli::try_parse_from([
            "live-splat",
            "gauss-surf-publish",
            "--video-id",
            "v",
            "--cameras",
            "cameras_all.json",
            "--ply",
            "trained.ply",
            "--output",
            "/tmp/out",
            "--reference",
            "a.rrd",
            "--reference",
            "b.rrd",
        ])
        .unwrap();
        assert!(
            matches!(cli.command,Command::GaussSurfPublish{raw:false,reference,..} if reference.len()==2)
        );
    }
    use super::*;

    #[test]
    fn live_defaults_use_recording_depth_and_no_forced_rim() {
        let cli = Cli::try_parse_from(["live-splat", "live", "--dataset", "/tmp/d"]).unwrap();
        match cli.command {
            Command::Live {
                train,
                sog_rrd,
                log_depth,
                ..
            } => {
                assert_eq!(train.depth_provider, DepthProviderChoice::Recording);
                assert!(sog_rrd);
                assert!(!log_depth);
                assert!(!train.force_rim_falloff);
                let cfg = train.to_config(true);
                assert_eq!(cfg.prep_steps, 0);
                assert_eq!(cfg.post_seed_steps, 2);
                assert_eq!(cfg.post_prune_steps, 0);
                assert_eq!(cfg.anchors_per_batch, 1);
                assert_eq!(cfg.morton_every_batches, 4);
            }
            _ => panic!("expected live subcommand"),
        }
    }

    #[test]
    fn live_fast_converge_applies_low_latency_schedule_defaults() {
        let cli = Cli::try_parse_from([
            "live-splat",
            "live",
            "--dataset",
            "/tmp/d",
            "--morton-every-batches",
            "4",
            "--ppisp-lr",
            "0.002",
            "--fast-converge",
        ])
        .unwrap();
        match cli.command {
            Command::Live { train, .. } => {
                let cfg = train.to_config(true);
                assert_eq!(cfg.prep_steps, 0);
                assert_eq!(cfg.post_seed_steps, 0);
                assert_eq!(cfg.post_prune_steps, 0);
                assert_eq!(cfg.anchors_per_batch, 1);
                assert_eq!(cfg.morton_every_batches, 16);
                assert!((cfg.ppisp.lr - 0.004).abs() < 1e-6);
            }
            _ => panic!("expected live subcommand"),
        }
    }
}
