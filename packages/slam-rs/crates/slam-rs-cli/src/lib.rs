//! Native runner for the slam-rs core.
//!
//! `replay` runs the VIO on a catalog segment or a clip written by `slam_rs/apis/dump_clip.py`
//! (PGM framesets, `imu.csv`, `calib.json`, `clip.json`) without Python. Every frame is read into memory before the clock starts; the timed loop is the IMU pushes and
//! `Vio::track`. Accuracy is scored outside, against the catalog's ground truth (the trajectory is on the clip's clock).

mod replay;
use replay::replay;
#[cfg(all(test, feature = "catalog"))]
use slam_rs::replay::{Clip, read_imu};
use slam_rs::replay::{ReplayInput, load_clip, read_frame_extrinsics, write_clip};

#[cfg(feature = "catalog-core")]
mod catalog;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};

/// slam-rs command line.
#[derive(Debug, Parser)]
#[command(
    name = "slam-rs",
    version,
    about = "Native runner for the slam-rs core"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// The frontend backend a replay asks for; `slam_rs::select_backend` resolves it.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    /// The GPU frontend when this build and host can run it, otherwise the CPU with one warning.
    Auto,
    /// The CPU frontend.
    Cpu,
    /// The GPU frontend, or an error naming why it cannot run.
    Gpu,
}

impl From<BackendArg> for slam_rs::BackendRequest {
    fn from(arg: BackendArg) -> Self {
        match arg {
            BackendArg::Auto => Self::Auto,
            BackendArg::Cpu => Self::Cpu,
            BackendArg::Gpu => Self::Gpu,
        }
    }
}

/// Whether `replay` runs under the live tracking guard (`InitGate` + `Recovery`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum GuardArg {
    /// Match live/iOS apps (`InitGate` deferral and divergence/visual-loss recovery resets).
    On,
    /// Run the estimator without `InitGate` or `Recovery`, as the Python tools do.
    Off,
}

impl GuardArg {
    pub(crate) fn enabled(self) -> bool {
        matches!(self, Self::On)
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

// Parsed once per process: boxing the replay arguments would buy nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
enum Command {
    /// Print the version of the core.
    Version,
    /// Replay a catalog segment or local clip, with every frame already in memory before timing.
    Replay {
        /// The clip directory (`clip.json`, `calib.json`, `imu.csv`, `frame_NNN_camK.pgm`).
        #[arg(
            long,
            required_unless_present_any = ["catalog", "rrd"],
            conflicts_with_all = ["catalog", "rrd", "cameras", "rig", "imu", "timeline", "imu_noise", "imu_time_shift_ns"]
        )]
        clip: Option<PathBuf>,
        /// Read an `exoego:v2` recording from one or more local `.rrd` file(s) (requires the catalog build feature).
        #[arg(long, conflicts_with_all = ["clip", "catalog", "frames"])]
        rrd: Vec<PathBuf>,
        /// Read an `exoego:v2` segment from this Rerun catalog, `rerun+http://host:port` (requires the catalog build
        /// feature).
        #[arg(long, requires_all = ["segment", "dataset"])]
        catalog: Option<String>,
        /// Catalog segment ID.
        #[arg(long, requires = "catalog")]
        segment: Option<String>,
        #[command(flatten)]
        read: CatalogArgs,
        /// Resolved VIO config JSON; `-` reads stdin (catalog mode can stream config without copying a file).
        #[arg(long)]
        config: PathBuf,
        /// The frontend backend (`--lane` is the old name).
        #[arg(long, alias = "lane", value_enum, default_value = "auto")]
        backend: BackendArg,
        /// Tracking guard (`InitGate` + `Recovery`): `on` as in the live and iOS apps; `off` for none, as in the
        /// Python tools. `off` also publishes diverged poses.
        #[arg(long, value_enum, default_value = "on")]
        guard: GuardArg,
        /// Skip the global BA at the end: `--out` then holds the raw VIO re-anchored on the map after loops and PGO
        /// only. By default the GBA runs on that map and `--out` is re-anchored on its keyframes.
        #[arg(long)]
        no_gba: bool,
        /// Frontend worker threads (any count gives the same trajectory, D31).
        #[arg(long, default_value_t = slam_rs::sched::default_estimator_threads())]
        threads: usize,
        /// Stop after this many framesets.
        #[arg(long)]
        max_framesets: Option<usize>,
        /// Read the frames from this raw file instead of the PGMs: every frameset's cameras in order, each a tight
        /// width x height gray8 raster (`-` reads stdin, e.g. `xz -dc frames.u8.xz | slam-rs replay --frames - ...`).
        #[arg(long, requires = "clip", conflicts_with = "catalog")]
        frames: Option<PathBuf>,
        /// Stream `--frames` through a two-frameset ring buffer instead of loading every frameset into RAM.
        #[arg(long, requires = "frames")]
        stream_frames: bool,
        /// Optional per-frameset camera-to-IMU extrinsics CSV (`#t_ns,cam_idx,px,py,pz,qx,qy,qz,qw`).
        #[arg(long)]
        extrinsics: Option<PathBuf>,
        /// Pace frameset arrivals at this rate (e.g. `30` for online 30 fps); off by default.
        #[arg(long)]
        pace_fps: Option<f64>,
        /// When `--pace-fps` is set, drop framesets superseded by a newer arrived frameset (like robocap-live).
        #[arg(long, requires = "pace_fps")]
        drop_late: bool,
        #[command(flatten)]
        outputs: ReplayOutputs,
    },
    /// Write a catalog segment as a clip directory (`clip.json`, `calib.json`, `imu.csv`, `frames.u8`) with the
    /// replay's reader and options, for a device that replays the clip instead of reading the catalog.
    Clip {
        /// The Rerun catalog, `rerun+http://host:port` (requires the catalog build feature).
        #[arg(long)]
        catalog: String,
        /// Catalog segment ID.
        #[arg(long)]
        segment: String,
        #[command(flatten)]
        read: CatalogArgs,
        /// Stop after this many framesets.
        #[arg(long)]
        max_framesets: Option<usize>,
        /// The clip directory; created if missing.
        #[arg(long)]
        out: PathBuf,
    },
}

/// How a catalog segment is read. None of these is data: the segment states its own rig, calibration and clocks.
#[derive(Debug, clap::Args)]
pub(crate) struct CatalogArgs {
    /// Catalog dataset that holds the segment.
    #[arg(long, requires = "catalog")]
    pub(crate) dataset: Option<String>,
    /// Cameras to feed, by `name` static or `cam_NN` id, in this order (default: every video/luma camera, rig order).
    #[arg(long, value_delimiter = ',')]
    pub(crate) cameras: Option<Vec<String>>,
    /// Integer area downscale of the frames and intrinsics.
    #[arg(long, default_value_t = 1)]
    pub(crate) downscale: u32,
    /// The rig (`rig_NN`) when the segment has more than one with cameras and an IMU.
    #[arg(long)]
    pub(crate) rig: Option<String>,
    /// The IMU (`imu_NN`) when the rig has more than one.
    #[arg(long)]
    pub(crate) imu: Option<String>,
    /// Optional timeline name for `--rrd` (defaults to `video_time`, falling back to `robot_time`).
    #[arg(long)]
    pub(crate) timeline: Option<String>,
    /// IMU noise model for a segment that states none: gyro and accel noise densities, gyro and accel bias random
    /// walks. The segment's own values win.
    #[arg(long, value_delimiter = ',')]
    pub(crate) imu_noise: Option<Vec<f64>>,
    /// The IMU time shift the conversion applied, for a segment that states none. The segment's own value wins.
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) imu_time_shift_ns: Option<i64>,
}

/// The files one replay writes.
#[derive(Debug, clap::Args)]
pub(crate) struct ReplayOutputs {
    /// Trajectory CSV: `t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z` on the clip's frameset clock, tracked framesets only.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// Express --out in this camera's frame (zero-based). --out-vio always uses the IMU.
    #[arg(long)]
    pub(crate) out_camera: Option<usize>,
    /// Raw VIO trajectory CSV, same format as `--out`. `--out` holds the final trajectory: the raw VIO re-anchored on
    /// the map's keyframes after loops, PGO and the global BA, or the raw VIO itself with the back end off.
    #[arg(long)]
    pub(crate) out_vio: Option<PathBuf>,
    /// Summary JSON: wall time, per-frameset track times, frontend stage means.
    #[arg(long)]
    pub(crate) summary: PathBuf,
}

/// Parse CLI arguments and execute the requested subcommand.
pub fn run_args<I, T>(args: I) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(error) => {
            let _ = error.print();
            return if error.use_stderr() {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            };
        }
    };
    match cli.command {
        Command::Version => {
            println!("slam-rs {}", slam_rs::VERSION);
            ExitCode::SUCCESS
        }
        Command::Replay {
            clip,
            rrd,
            catalog,
            segment,
            read,
            config,
            backend,
            guard,
            no_gba,
            threads,
            max_framesets,
            frames,
            stream_frames,
            extrinsics,
            pace_fps,
            drop_late,
            outputs,
        } => {
            let started = Instant::now();
            let input = match (
                clip.as_deref(),
                rrd.is_empty(),
                catalog.as_deref(),
                segment.as_deref(),
            ) {
                (Some(path), true, None, None) => {
                    load_clip(path, max_framesets, frames.as_deref(), stream_frames)
                }
                (None, false, None, None) => {
                    load_recording(Recording::Rrd(rrd), read, max_framesets)
                }
                (None, true, Some(url), Some(segment)) => {
                    load_recording(Recording::Catalog { url, segment }, read, max_framesets)
                }
                _ => Err("choose one of --clip, --rrd, or --catalog with --segment".into()),
            }
            .and_then(|mut input| {
                if let Some(ext_path) = extrinsics.as_deref() {
                    input.frame_extrinsics = Some(read_frame_extrinsics(
                        ext_path,
                        &input.clip.frame_t_ns,
                        input.clip.num_cameras,
                    )?);
                }
                Ok(input)
            });
            let pacing = replay::Pacing {
                fps: pace_fps,
                drop_late,
            };
            match input.and_then(|input| {
                replay(
                    input,
                    &config,
                    backend.into(),
                    guard,
                    !no_gba,
                    threads,
                    started.elapsed().as_secs_f64(),
                    pacing,
                    &outputs,
                )
            }) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Clip {
            catalog,
            segment,
            read,
            max_framesets,
            out,
        } => match load_recording(
            Recording::Catalog {
                url: &catalog,
                segment: &segment,
            },
            read,
            max_framesets,
        )
            .and_then(|input| write_clip(&input, &out))
        {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::FAILURE
            }
        },
    }
}

/// Where `replay` and `clip` read a recording from.
#[cfg_attr(not(feature = "catalog-core"), allow(dead_code))]
enum Recording<'a> {
    Rrd(Vec<PathBuf>),
    Catalog { url: &'a str, segment: &'a str },
}

/// Read local `.rrd` files or one catalog segment into memory with the caller's reading options.
fn load_recording(
    recording: Recording<'_>,
    read: CatalogArgs,
    limit: Option<usize>,
) -> Result<ReplayInput, String> {
    #[cfg(feature = "catalog-core")]
    {
        let imu_noise = match read.imu_noise.as_deref().map(<[f64; 4]>::try_from) {
            Some(Err(_)) => return Err("--imu-noise takes four comma-separated numbers".into()),
            imu_noise => imu_noise.and_then(Result::ok),
        };
        let options = catalog::ReadOptions {
            cameras: read.cameras,
            downscale: read.downscale,
            rig: read.rig,
            imu: read.imu,
            timeline: read.timeline,
            imu_noise,
            imu_time_shift_ns: read.imu_time_shift_ns,
            limit,
        };
        match recording {
            Recording::Rrd(paths) => catalog::load_rrd(&catalog::RrdRequest { paths, options })
                .map_err(|error| format!("rrd: {error:#}")),
            Recording::Catalog { url, segment } => catalog::load(&catalog::CatalogRequest {
                url: url.into(),
                dataset: read.dataset.unwrap_or_default(),
                segment: segment.into(),
                options,
            })
            .map_err(|error| format!("catalog: {error:#}")),
        }
    }
    #[cfg(not(feature = "catalog-core"))]
    {
        let _ = (recording, read, limit);
        Err("rebuild slam-rs-cli with --features catalog".into())
    }
}

#[cfg(test)]
mod tests {
    use super::{Cli, Command};
    use clap::Parser;
    use std::path::PathBuf;

    const BASE_REPLAY: &[&str] = &[
        "slam-rs",
        "replay",
        "--clip",
        "fixture",
        "--config",
        "config.json",
        "--out",
        "slam_rs.csv",
        "--summary",
        "summary.json",
    ];

    fn parse_replay(extra: &[&str]) -> Command {
        Cli::try_parse_from(BASE_REPLAY.iter().copied().chain(extra.iter().copied()))
            .unwrap()
            .command
    }

    #[test]
    fn catalog_replay_accepts_a_segment_without_fixture_files() {
        let parsed = Cli::try_parse_from([
            "slam-rs",
            "replay",
            "--catalog",
            "rerun+http://localhost:51235",
            "--dataset",
            "dataforge.small.msd-g2",
            "--segment",
            "msd-g2__MGO_others__MGO07_mapping_easy",
            "--cameras",
            "cam0,cam1",
            "--imu-noise",
            "1e-3,2e-3,3e-5,4e-5",
            "--imu-time-shift-ns",
            "-14902432",
            "--max-framesets",
            "2",
            "--config",
            "config.json",
            "--out",
            "poses.csv",
            "--summary",
            "summary.json",
        ]);
        assert!(parsed.is_ok(), "{parsed:?}");
    }

    #[test]
    fn replay_writes_the_raw_vio_csv_only_when_asked() {
        let out_vio = |extra: &[&str]| match parse_replay(extra) {
            Command::Replay { outputs, .. } => outputs.out_vio,
            other => panic!("{other:?}"),
        };
        assert_eq!(out_vio(&[]), None);
        assert_eq!(
            out_vio(&["--out-vio", "slam_rs_vio.csv"]),
            Some(PathBuf::from("slam_rs_vio.csv"))
        );
    }

    #[test]
    fn replay_runs_the_global_ba_unless_told_not_to() {
        let no_gba = |extra: &[&str]| match parse_replay(extra) {
            Command::Replay { no_gba, .. } => no_gba,
            other => panic!("{other:?}"),
        };
        assert!(!no_gba(&[]));
        assert!(no_gba(&["--no-gba"]));
    }

    #[test]
    fn replay_defaults_threads_to_sched_default() {
        let Command::Replay { threads, .. } = parse_replay(&[]) else {
            panic!("expected Replay command");
        };
        assert_eq!(threads, slam_rs::sched::default_estimator_threads());
    }

    #[test]
    fn replay_guard_defaults_to_on_and_parses_off() {
        let guard = |extra: &[&str]| match parse_replay(extra) {
            Command::Replay { guard, .. } => guard,
            other => panic!("{other:?}"),
        };
        assert_eq!(guard(&[]), super::GuardArg::On);
        assert_eq!(guard(&["--guard", "on"]), super::GuardArg::On);
        assert_eq!(guard(&["--guard", "off"]), super::GuardArg::Off);
        assert!(
            Cli::try_parse_from(BASE_REPLAY.iter().copied().chain(["--guard", "invalid"])).is_err()
        );
    }

    #[test]
    fn replay_rejects_missing_or_conflicting_input_sources() {
        for source in [
            vec![],
            vec!["--catalog", "rerun+http://localhost:51235"],
            vec!["--segment", "msd-g2__clip"],
            vec![
                "--catalog",
                "rerun+http://localhost:51235",
                "--segment",
                "msd-g2__clip",
            ],
            vec!["--clip", "fixture", "--cameras", "cam0"],
            vec![
                "--clip",
                "fixture",
                "--catalog",
                "rerun+http://localhost:51235",
                "--segment",
                "msd-g2__clip",
            ],
            vec![
                "--clip",
                "fixture",
                "--rrd",
                "take.rrd",
            ],
            vec![
                "--catalog",
                "rerun+http://localhost:51235",
                "--segment",
                "msd-g2__clip",
                "--frames",
                "-",
            ],
        ] {
            let mut args = vec![
                "slam-rs",
                "replay",
                "--config",
                "config.json",
                "--out",
                "poses.csv",
                "--summary",
                "summary.json",
            ];
            args.extend(source);
            assert!(Cli::try_parse_from(&args).is_err(), "accepted {args:?}");
        }
    }
}

#[cfg(all(test, feature = "catalog"))]
mod catalog_tests;
