//! CLI for incremental K1 mapping and held-out evaluation.
use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use k1_splat_core::{
    dataset::DatasetManifest,
    fast_train::FastTrainPreset,
    incremental::{
        IncrementalConfig, IncrementalTrainer, bench_step_with_ppisp, load_map, save_map,
    },
    live::{LiveConfig, LoopClosureMode, SyntheticDrift, live, load_manifest},
    metrics::{EvalSensor, evaluate_with_sensor},
    photometric::PhotometricMode,
    ppisp::PpispConfig,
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
    #[arg(long, default_value = "summary.json")]
    output_json: PathBuf,
    /// Save side-by-side holdout RGB and predicted RGB.
    #[arg(long)]
    save_renders: Option<PathBuf>,
}

#[derive(Args)]
struct TrainOptions<const LIVE: bool> {
    #[command(flatten)]
    schedule: k1_splat_core::fast_schedule::FastSchedule,
    #[arg(long, value_enum)]
    preset: Option<FastTrainPreset>,
    #[arg(long,value_parser=clap::value_parser!(u32).range(0..=3))]
    sh_degree: Option<u32>,
    #[arg(long)]
    ssim_weight: Option<f32>,
    /// Evaluate SSIM every N steps with N times its usual coefficient.
    #[arg(long, default_value_t = 1)]
    ssim_every: usize,
    /// Supported sampling densities are 0.25, 0.5 and 1.0.
    #[arg(long = "stbn-ratio", visible_alias = "pixel-density")]
    pixel_density: Option<f32>,
    #[arg(long, num_args=0..=1, default_missing_value="true")]
    morton: Option<bool>,
    #[arg(long,default_value = if LIVE { "4" } else { "1" })]
    morton_every_batches: usize,
    #[arg(long, num_args=0..=1, default_missing_value="true")]
    pyramid: Option<bool>,
    #[arg(long,num_args=0..=1,default_missing_value="true")]
    prune: Option<bool>,
    #[arg(long)]
    thermal_duty: Option<f32>,
    #[arg(long, default_value = if LIVE { "0" } else { "6" })]
    prep_steps: usize,
    #[arg(long, default_value = if LIVE { "2" } else { "12" }, default_value_if("fast_converge", "true", if LIVE { "0" } else { "12" }))]
    post_seed_steps: usize,
    #[arg(long, default_value = if LIVE { "0" } else { "24" })]
    post_prune_steps: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().batch_size)]
    batch_size: usize,
    #[arg(long, default_value = if LIVE { "1" } else { "4" })]
    anchors_per_batch: usize,
    #[arg(long,visible_alias="budget", default_value_t=IncrementalConfig::default().max_gaussians)]
    max_gaussians: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().voxel_size)]
    voxel_size: f32,
    #[arg(long, default_value_t=IncrementalConfig::default().max_seed_per_anchor)]
    max_seed_per_anchor: usize,
    #[arg(long, default_value_t=IncrementalConfig::default().seed)]
    seed: u64,
    #[arg(long, default_value_t=IncrementalConfig::default().seed_stride)]
    seed_stride: usize,
    #[arg(long, num_args=0..=1, default_missing_value="true")]
    protect_fresh: Option<bool>,
    #[arg(long, num_args=0..=1, default_missing_value="true")]
    lr_schedule: Option<bool>,
    /// Per-camera binary lens-hood mask PNG (0=masked, 255=valid; Stipple AlphaMode::Masked).
    #[arg(long)]
    mask_path: Option<PathBuf>,
    /// Enable zero-kernel autodiff per-view photometric pose refinement (Stipple pose_optimization.rs).
    #[arg(long, num_args=0..=1, default_missing_value="true")]
    pose_opt: Option<bool>,
    #[arg(long, default_value_t=IncrementalConfig::default().lr_pose_opt)]
    lr_pose_opt: f32,
    /// Detached-alpha inverse-depth L1 loss weight (Stipple Eq. 3, 0 disables).
    #[arg(long, default_value_t=IncrementalConfig::default().depth_loss_weight)]
    depth_loss_weight: f32,
    #[arg(long, default_value_t=IncrementalConfig::default().depth_loss_every)]
    depth_loss_every: usize,
    /// Stipple anti-needle scale regularizer weight (max/median - 1; 0 uses legacy lambda_aniso).
    #[arg(long, default_value_t=IncrementalConfig::default().anti_needle_weight)]
    anti_needle_weight: f32,
    #[arg(long, default_value_t=IncrementalConfig::default().max_cov_scale)]
    max_cov_scale: f32,
    #[arg(long, default_value_t=IncrementalConfig::default().max_cov_scale_weight)]
    max_cov_scale_weight: f32,
    /// Photometric calibration mode: off | vignette (5-param V(x) only) | full (V(x) + per-image a_i,b_i).
    #[arg(long, value_enum)]
    photometric_mode: Option<PhotometricMode>,
    #[arg(long, default_value_t=IncrementalConfig::default().photometric_lr)]
    photometric_lr: f32,
    /// Enable full NVIDIA PPISP + GOFish rim falloff (exposure + chromatic vignette + rim + CCM + CRF).
    #[arg(long)]
    ppisp_full: bool,
    /// Enable PPISP per-frame EV exposure offset `2^{e_i}`.
    #[arg(long)]
    ppisp_exposure: bool,
    /// Enable PPISP per-camera 3-channel chromatic radial vignetting.
    #[arg(long)]
    ppisp_vignette: bool,
    /// Enable GOFish wide-angle rim falloff `W(u) = w(rho) * exp(-a(u))` on `rho > 0.5`.
    #[arg(long)]
    ppisp_rim_falloff: bool,
    /// Enable PPISP per-frame 8-param ZCA color-correction / white-balance homography.
    #[arg(long)]
    ppisp_ccm: bool,
    /// Enable PPISP per-camera non-linear toe-shoulder-gamma CRF.
    #[arg(long)]
    ppisp_crf: bool,
    /// Enable PPISP online-distilled novel-view AE/AWB controller.
    #[arg(long)]
    ppisp_controller: bool,
    #[arg(long, default_value_t=PpispConfig::default().lr)]
    ppisp_lr: f32,
    /// Replace the default PPISP rate when early sensor fitting is enabled.
    #[arg(long, default_value_t = 0.004)]
    early_sensor_lr: f32,
    #[arg(long, default_value_t=PpispConfig::default().controller_lr)]
    ppisp_controller_lr: f32,
    /// Enable GPU-synchronized per-stage timing breakdown inside each training step.
    #[arg(long)]
    profile_stages: bool,
}

impl<const LIVE: bool> TrainOptions<LIVE> {
    fn config(&self) -> IncrementalConfig {
        let defaults = IncrementalConfig::for_preset(self.preset);
        let schedule = self.schedule.resolved();
        // Live runners often supply the defaults explicitly. Preserve custom
        // rates and sort intervals when composing them with the preset.
        let default_interval = if LIVE { 4 } else { 1 };
        IncrementalConfig {
            schedule,
            sh_degree: self.sh_degree.unwrap_or(defaults.sh_degree),
            pixel_density: self.pixel_density.unwrap_or(defaults.pixel_density),
            ssim_weight: self.ssim_weight.unwrap_or(defaults.ssim_weight),
            ssim_every: self.ssim_every,
            morton_every_batches: if schedule.sparse_morton
                && self.morton_every_batches == default_interval
            {
                16
            } else {
                self.morton_every_batches
            },
            use_morton: self.morton.unwrap_or(defaults.use_morton),
            use_pyramid: self.pyramid.unwrap_or(defaults.use_pyramid),
            prune: self.prune.unwrap_or(defaults.prune),
            thermal_duty: self.thermal_duty,
            prep_steps: self.prep_steps,
            post_seed_steps: self.post_seed_steps,
            post_prune_steps: self.post_prune_steps,
            batch_size: self.batch_size,
            anchors_per_batch: self.anchors_per_batch,
            max_gaussians: self.max_gaussians,
            voxel_size: self.voxel_size,
            max_seed_per_anchor: self.max_seed_per_anchor,
            seed: self.seed,
            seed_stride: self.seed_stride,
            protect_fresh_batches: self.protect_fresh.unwrap_or(defaults.protect_fresh_batches),
            lr_schedule: self.lr_schedule.unwrap_or(defaults.lr_schedule),
            mask_path: self.mask_path.clone(),
            pose_opt: self.pose_opt.unwrap_or(defaults.pose_opt),
            lr_pose_opt: self.lr_pose_opt,
            depth_loss_weight: self.depth_loss_weight,
            depth_loss_every: self.depth_loss_every,
            anti_needle_weight: self.anti_needle_weight,
            max_cov_scale: self.max_cov_scale,
            max_cov_scale_weight: self.max_cov_scale_weight,
            photometric_mode: self.photometric_mode.unwrap_or(defaults.photometric_mode),
            photometric_lr: self.photometric_lr,
            ppisp: PpispConfig {
                exposure: self.ppisp_full || self.ppisp_exposure,
                vignette: self.ppisp_full || self.ppisp_vignette,
                rim_falloff: self.ppisp_full || self.ppisp_rim_falloff,
                ccm: self.ppisp_full || self.ppisp_ccm,
                crf: self.ppisp_full || self.ppisp_crf,
                controller: self.ppisp_controller,
                lr: if schedule.early_sensor && self.ppisp_lr == PpispConfig::default().lr {
                    self.early_sensor_lr
                } else {
                    self.ppisp_lr
                },
                spatial_update_every: if schedule.early_sensor {
                    8
                } else {
                    PpispConfig::default().spatial_update_every
                },
                controller_lr: self.ppisp_controller_lr,
            },
            profile_stages: self.profile_stages,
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
    /// Stream training frames at capture pace and score the live map.
    Live {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value = "live_summary.json")]
        output_json: PathBuf,
        #[command(flatten)]
        options: TrainOptions<true>,
        /// Explicit Hz overrides timestamps. Default is 15 Hz.
        #[arg(long)]
        rate_hz: Option<f64>,
        #[arg(long)]
        use_timestamps: bool,
        /// Replay speed multiplier for timestamps / rate_hz (1.0 = 1x real time, 10.0 = 10x).
        #[arg(long, default_value_t = 1.0)]
        rate_scale: f64,
        #[arg(long, default_value_t = 1)]
        min_batch_frames: usize,
        #[arg(long, default_value_t = 80)]
        max_wait_ms: u64,
        /// Ramp training poses to a diagonal XZ offset and world-Y yaw.
        #[arg(long, value_name = "TRANS_M,YAW_DEG,LOOP_FRAME")]
        synthetic_drift: Option<SyntheticDrift>,
        #[arg(long, value_enum, default_value = "reanchor")]
        loop_closure_mode: LoopClosureMode,
        /// Optional JSON schedule of causal slam-rs PGO/GBA pose revisions applied live.
        #[arg(long)]
        pose_revisions: Option<PathBuf>,
        /// Enable online radial vignette + per-frame affine exposure calibration during live training.
        #[arg(long, num_args=0..=1, default_missing_value="true")]
        photometric: Option<bool>,
        /// Apply learned shared radial vignette (never per-image exposure) at holdout evaluation.
        #[arg(long, num_args=0..=1, default_missing_value="true")]
        eval_vignette: Option<bool>,
        #[arg(long, default_value_t = 2.)]
        checkpoint_every_secs: f64,
        /// Optional post-sequence refinement duration (s) for Stipple Table 7 (+60 s).
        #[arg(long, default_value_t = 0.)]
        extra_train_secs: f64,
        #[arg(long)]
        thermal_guard: bool,
        #[arg(long)]
        out_ply: Option<PathBuf>,
        #[arg(long)]
        out_rrd: Option<PathBuf>,
        /// Live-stream to a Rerun gRPC viewer URL (e.g. rerun+http://127.0.0.1:9879/proxy).
        #[arg(long)]
        connect_rrd: Option<String>,
        /// Save side-by-side holdout RGB and predicted RGB at terminal evaluation.
        #[arg(long)]
        save_renders: Option<PathBuf>,
        /// Log raw GaussianSplats3D instead of SogSplats3D in --out-rrd/--connect-rrd.
        #[arg(long)]
        raw_rrd: bool,
        /// Log depth images to Rerun (disable for canonical viewer live streaming).
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        log_depth: bool,
        /// Minimum seconds between SOG splat map snapshots in Rerun (0 = every admitted batch).
        #[arg(long, default_value_t = 0.0)]
        snapshot_every_secs: f64,
        /// Log static ViewCoordinates::RIGHT_HAND_Z_UP on `/` (K1 exoego:v2 world convention).
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        z_up: bool,
    },
    /// Map training frames in order, then evaluate every holdout.
    Train {
        #[command(flatten)]
        output: Output,
        #[command(flatten)]
        options: TrainOptions<false>,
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
        #[arg(long)]
        max_steps: Option<usize>,
        #[arg(long,num_args=0..=1,default_missing_value="true")]
        photometric: Option<bool>,
        #[arg(long, default_value_t = 0)]
        eval_every_steps: usize,
        #[arg(long, value_delimiter = ',')]
        target_psnr: Vec<f64>,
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
        ppisp_full: bool,
        #[arg(long)]
        ppisp_controller: bool,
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
    let command = Cli::parse().command;
    let output = match &command {
        Command::Live {
            dataset,
            output_json,
            options,
            rate_hz,
            use_timestamps,
            rate_scale,
            min_batch_frames,
            max_wait_ms,
            synthetic_drift,
            loop_closure_mode,
            pose_revisions,
            photometric,
            eval_vignette,
            checkpoint_every_secs,
            extra_train_secs,
            thermal_guard,
            out_ply,
            out_rrd,
            connect_rrd,
            save_renders,
            raw_rrd,
            log_depth,
            snapshot_every_secs,
            z_up,
        } => {
            let m = load_manifest(dataset)?;
            let mut cfg = options.config();
            if let Some(p) = *photometric {
                cfg.photometric = p;
                if p && cfg.photometric_mode == PhotometricMode::Off {
                    cfg.photometric_mode = PhotometricMode::Full;
                } else if !p {
                    cfg.photometric_mode = PhotometricMode::Off;
                }
            } else {
                cfg.photometric = cfg.photometric_mode != PhotometricMode::Off;
            }
            let eval_vig = eval_vignette.unwrap_or(cfg.photometric);
            cfg.eval_vignette = eval_vig;
            if *thermal_guard {
                cfg.thermal_duty.get_or_insert(0.15);
            }
            let device = brush_process::burn_init_setup().await;
            let summary = live(
                &m,
                dataset,
                device,
                cfg,
                LiveConfig {
                    rate_hz: *rate_hz,
                    use_timestamps: *use_timestamps,
                    rate_scale: *rate_scale,
                    min_batch_frames: *min_batch_frames,
                    max_wait_ms: *max_wait_ms,
                    synthetic_drift: *synthetic_drift,
                    loop_closure_mode: *loop_closure_mode,
                    pose_revisions_path: pose_revisions.clone(),
                    eval_vignette: eval_vig,
                    checkpoint_every_secs: *checkpoint_every_secs,
                    extra_train_secs: *extra_train_secs,
                    out_ply: out_ply.clone(),
                    out_rrd: out_rrd.clone(),
                    connect_rrd: connect_rrd.clone(),
                    save_renders: save_renders.clone(),
                    sog_rrd: !*raw_rrd,
                    log_depth: *log_depth,
                    snapshot_every_secs: *snapshot_every_secs,
                    z_up: *z_up,
                },
            )
            .await?;
            let text = serde_json::to_string_pretty(&summary)?;
            std::fs::write(output_json, format!("{text}\n"))?;
            println!("{text}");
            return Ok(());
        }
        Command::BenchStep {
            dataset,
            gaussians,
            steps,
            warmup,
            preset,
            ppisp_full,
            ppisp_controller,
            output_json,
        } => {
            let m = DatasetManifest::load(dataset)?;
            let device = brush_process::burn_init_setup().await;
            let ppisp_cfg = if *ppisp_full {
                PpispConfig::full(*ppisp_controller)
            } else {
                PpispConfig::default()
            };
            let rows = bench_step_with_ppisp(
                &m, dataset, device, gaussians, *steps, *warmup, *preset, ppisp_cfg,
            )
            .await?;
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
    device.sync()?;
    let start = Instant::now();
    let mut progress = k1_splat_core::incremental::Progress::default();
    let mut log = None;
    let (splats, training, config, photometric, ppisp) = match &command {
        Command::Train {
            options,
            save_rrd,
            save_map: ply,
            use_htp_depth,
            max_frames,
            max_steps,
            photometric,
            eval_every_steps,
            target_psnr,
            ..
        } => {
            let mut cfg = options.config();
            cfg.max_steps = *max_steps;
            cfg.photometric = photometric.unwrap_or(cfg.photometric);
            cfg.eval_every_steps = *eval_every_steps;
            cfg.target_psnr = target_psnr.clone();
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
            progress = result.progress;
            if let Some(path) = ply {
                save_map(path, result.splats.clone()).await?;
            }
            (
                result.splats,
                Some(result.stats),
                Some(cfg),
                result.photometric,
                result.ppisp,
            )
        }
        Command::Eval { map, .. } => (load_map(map, &device).await?, None, None, None, None),
        Command::Live { .. } | Command::Inspect { .. } | Command::BenchStep { .. } => {
            unreachable!()
        }
    };
    splats.device().sync()?;
    let eval_sensor = if let Some(p) = ppisp.as_ref() {
        Some(EvalSensor::Ppisp(p))
    } else {
        photometric.as_ref().map(EvalSensor::Legacy)
    };
    let holdout = evaluate_with_sensor(
        &m,
        &output.dataset,
        &splats,
        eval_sensor,
        output.save_renders.as_deref(),
        log.as_ref(),
        true,
    )
    .await?;
    splats.device().sync()?;
    if let Some(stats) = &training {
        progress.record(
            stats.train_steps,
            stats.wall_seconds,
            stats.final_gaussians,
            &holdout,
        );
    }
    if let Some(rec) = log {
        rec.flush_blocking()?;
    }
    #[derive(serde::Serialize)]
    struct Report {
        mode: &'static str,
        #[serde(flatten)]
        progress: k1_splat_core::incremental::Progress,
        dataset: String,
        config: Option<IncrementalConfig>,
        training: Option<k1_splat_core::incremental::TrainingStats>,
        gaussians: u32,
        holdout: k1_splat_core::metrics::Evaluation,
        total_wall_seconds: f64,
    }
    let text = serde_json::to_string_pretty(&Report {
        mode: if training.is_some() {
            "offline_incremental"
        } else {
            "eval"
        },
        progress,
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

#[test]
fn live_and_train_defaults_and_overrides() {
    let Command::Live {
        options,
        min_batch_frames,
        max_wait_ms,
        ..
    } = Cli::parse_from(["k1-splat", "live", "--dataset", "."]).command
    else {
        panic!()
    };
    let c = options.config();
    assert_eq!(
        (
            min_batch_frames,
            max_wait_ms,
            c.anchors_per_batch,
            c.prep_steps,
            c.post_seed_steps,
            c.post_prune_steps,
            c.morton_every_batches
        ),
        (1, 80, 1, 0, 2, 0, 4)
    );
    let Command::Train { options, .. } =
        Cli::parse_from(["k1-splat", "train", "--dataset", "."]).command
    else {
        panic!()
    };
    let c = options.config();
    assert_eq!(
        (
            c.anchors_per_batch,
            c.prep_steps,
            c.post_seed_steps,
            c.post_prune_steps,
            c.morton_every_batches
        ),
        (4, 6, 12, 24, 1)
    );
    let Command::Live { options, .. } = Cli::parse_from([
        "k1-splat",
        "live",
        "--dataset",
        ".",
        "--morton-every-batches",
        "7",
        "--post-prune-steps",
        "13",
    ])
    .command
    else {
        panic!()
    };
    assert_eq!(
        (
            options.config().morton_every_batches,
            options.config().post_prune_steps
        ),
        (7, 13)
    );
}

#[test]
fn fast_convergence_is_opt_in_and_composes_with_overrides() {
    let Command::Live {
        options,
        min_batch_frames,
        max_wait_ms,
        ..
    } = Cli::parse_from([
        "k1-splat",
        "live",
        "--dataset",
        ".",
        "--fast-converge",
        "--morton-every-batches",
        "4",
        "--ppisp-lr",
        "0.002",
        "--ppisp-vignette",
        "--stbn-polish",
        "--sh-degree",
        "2",
        "--max-gaussians",
        "70000",
    ])
    .command
    else {
        panic!()
    };
    let c = options.config();
    assert_eq!(
        (min_batch_frames, max_wait_ms, c.post_seed_steps),
        (1, 80, 0)
    );
    assert!(c.schedule.fast_lr && c.schedule.dense_seed && c.schedule.stbn_polish);
    assert_eq!(c.morton_every_batches, 16);
    assert_eq!(c.ppisp.lr, 0.004);
    assert_eq!(c.ppisp.spatial_update_every, 8);
    assert!(c.schedule.ssim_polish && c.schedule.early_sensor && c.schedule.paced_seed);
    assert_eq!((c.sh_degree, c.max_gaussians), (2, 70000));
    let Command::Live { options, .. } =
        Cli::parse_from(["k1-splat", "live", "--dataset", "."]).command
    else {
        panic!()
    };
    let c = options.config();
    assert_eq!(c.ppisp.lr, PpispConfig::default().lr);
    assert_eq!(c.ppisp.spatial_update_every, 16);
    assert!(!c.schedule.paced_seed && !c.schedule.early_sensor && !c.schedule.ssim_polish);
    assert!(!c.schedule.fast_lr && !c.schedule.dense_seed && !c.schedule.stbn_polish);
}
