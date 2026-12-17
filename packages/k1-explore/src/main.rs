//! Offline K1 perception and frontier evaluation, using only local recording files.
mod depth_io;
mod ground;
mod mapper;
mod planner_eval;
mod rerun_log;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use depth_io::Rejection;
use ground::{GroundEstimator, Plane};
use mapper::{Mapper, world_points};
use nav_rs::{cells::is_occupied, explore::is_free};
use rerun_log::Layer;
use serde::Serialize;
use std::{
    collections::BTreeMap, num::NonZeroUsize, path::PathBuf, process::Command, time::Instant,
};

/// Replay K1 depth and evaluate frontier paths without driving anything.
#[derive(Parser)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    /// Derived RRD layer. Merge with the input to see the source data.
    #[arg(long)]
    output: PathBuf,
    /// Evaluate at this interval in source depth frames, starting at index zero.
    #[arg(long, default_value = "5")]
    plan_every: NonZeroUsize,
    #[arg(long, default_value = "2")]
    pixel_stride: NonZeroUsize,
    #[arg(long)]
    max_frames: Option<NonZeroUsize>,
    /// Override the sliding ground fit with a fixed horizontal plane at this world Z (m).
    #[arg(long, allow_negative_numbers = true)]
    z_floor: Option<f64>,
    /// Highest obstacle above local ground in metres.
    #[arg(long, default_value = "1.50")]
    obstacle_max_height: f64,
    #[arg(long)]
    summary_json: bool,
}

#[derive(Default, Serialize)]
struct Summary {
    total_frames: usize,
    accepted_frames: usize,
    rejected_frames: usize,
    rejections: BTreeMap<Rejection, usize>,
    z_floor: f64,
    final_ground_plane_z: f64,
    known_free_m2: f64,
    occupied_m2: f64,
    planning_steps: usize,
    frontier_detections: usize,
    plans_attempted: usize,
    plans_succeeded: usize,
    steps_with_plan: usize,
    rank_disagreement_steps: usize,
    step_ms_p50: f64,
    step_ms_p95: f64,
    output_bytes: u64,
}

impl Summary {
    fn reject(&mut self, reason: Rejection) {
        self.rejected_frames += 1;
        *self.rejections.entry(reason).or_default() += 1;
    }

    fn areas(&mut self, map: &Mapper) {
        let cell_area = map.grid.res.powi(2);
        self.known_free_m2 =
            map.grid.data.iter().filter(|&&v| is_free(v)).count() as f64 * cell_area;
        self.occupied_m2 =
            map.grid.data.iter().filter(|&&v| is_occupied(v)).count() as f64 * cell_area;
    }
}

fn replay(data: depth_io::Recording, args: &Args, mut layer: Layer) -> Result<Summary> {
    let stride = args.pixel_stride.get();
    ensure!(
        args.obstacle_max_height.is_finite() && args.obstacle_max_height > 0.12,
        "obstacle maximum must exceed 0.12 m"
    );
    ensure!(
        args.z_floor.is_none_or(f64::is_finite),
        "floor must be finite"
    );
    let mut map = Mapper::new(args.obstacle_max_height);
    let mut estimator = GroundEstimator::default();
    let mut summary = Summary {
        total_frames: data.frames.len(),
        ..Default::default()
    };
    let mut durations = Vec::new();
    let mut discontinuity = true;
    for (i, (stamp, frame)) in data.frames.into_iter().enumerate() {
        let frame = match frame {
            Ok(frame) if map.grid.cell_of(frame.robot.x_m, frame.robot.y_m).is_some() => frame,
            other => {
                summary.reject(other.err().unwrap_or(Rejection::OutsideMap));
                if !discontinuity || i.is_multiple_of(args.plan_every.get()) {
                    layer.reject(stamp, summary.rejected_frames, !discontinuity)?;
                }
                discontinuity = true;
                continue;
            }
        };
        let start = Instant::now();
        let points: Vec<_> = world_points(&frame, &data.metres, stride).collect();
        let Some(plane) = args
            .z_floor
            .map(Plane::horizontal)
            .or_else(|| estimator.update(&points, frame.world_t_cam.translation.z))
        else {
            summary.reject(Rejection::NoGround);
            if i.is_multiple_of(args.plan_every.get()) {
                layer.reject(stamp, summary.rejected_frames, false)?;
            }
            continue;
        };
        summary.final_ground_plane_z = plane.z(frame.robot.x_m, frame.robot.y_m);
        if summary.accepted_frames == 0 {
            summary.z_floor = summary.final_ground_plane_z;
        }
        summary.accepted_frames += 1;
        layer.track(&map.grid, frame.robot, discontinuity);
        discontinuity = false;
        map.integrate(frame.robot, plane, points);
        if !i.is_multiple_of(args.plan_every.get()) {
            continue;
        }
        let eval = planner_eval::evaluate(&map.grid, frame.robot);
        let step_ms = start.elapsed().as_secs_f64() * 1000.;
        durations.push(step_ms);
        summary.areas(&map);
        summary.planning_steps += 1;
        summary.frontier_detections += eval.frontiers.len();
        summary.plans_attempted += eval.attempts;
        summary.plans_succeeded += eval.reachable.len();
        summary.steps_with_plan += usize::from(!eval.reachable.is_empty());
        summary.rank_disagreement_steps += usize::from(eval.disagrees());
        layer.set_time(stamp);
        layer.log(&frame, plane, &map, &eval, &summary, step_ms)?;
    }
    ensure!(
        !durations.is_empty(),
        "no accepted planning steps, rejections: {:?}",
        summary.rejections
    );
    durations.sort_by(f64::total_cmp);
    summary.step_ms_p50 = durations[(durations.len() - 1) * 50 / 100];
    summary.step_ms_p95 = durations[(durations.len() - 1) * 95 / 100];
    summary.areas(&map);
    layer.finish()?;
    Ok(summary)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if args.output.exists() {
        ensure!(
            args.input.canonicalize()? != args.output.canonicalize()?,
            "input and output must differ"
        );
    }
    let data = depth_io::load(args.input.clone(), args.max_frames.map(NonZeroUsize::get)).await?;
    let parent = args.output.parent().context("invalid output path")?;
    let tmp = tempfile::tempdir_in(parent)?;
    let raw = tmp.path().join("raw.rrd");
    let layer = Layer::save(&data.id, &raw)?;
    let mut s = replay(data, &args, layer)?;
    // Compact before publishing. A failed write must never replace an existing layer.
    let compact = tmp.path().join("compact.rrd");
    let result = Command::new("rerun")
        .args(["rrd", "optimize", "--output"])
        .arg(&compact)
        .arg(raw)
        .output()
        .context("run rerun rrd optimize")?;
    ensure!(
        result.status.success(),
        "rrd optimize failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    s.output_bytes = compact.metadata()?.len();
    std::fs::rename(compact, &args.output)?;
    if args.summary_json {
        println!("{}", serde_json::to_string(&s)?);
    } else {
        println!(
            "Depth frames {} total, {} accepted, {} rejected {:?}\nInitial floor {:.3} m, known free {:.3} m², occupied {:.3} m²\n{} planning steps, {} frontier detections, {}/{} A* plans succeeded, {} steps with a plan, {} rank disagreements\nStep p50 {:.2} ms, p95 {:.2} ms, output {} bytes",
            s.total_frames,
            s.accepted_frames,
            s.rejected_frames,
            s.rejections,
            s.z_floor,
            s.known_free_m2,
            s.occupied_m2,
            s.planning_steps,
            s.frontier_detections,
            s.plans_succeeded,
            s.plans_attempted,
            s.steps_with_plan,
            s.rank_disagreement_steps,
            s.step_ms_p50,
            s.step_ms_p95,
            s.output_bytes
        );
    }
    Ok(())
}
