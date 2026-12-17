//! End-to-end lying-down -> stand-up tests for shared `slam-rs` recovery (`GuardPolicy::for_rig`,
//! `InitGate`, 4-DoF gravity-preserving re-anchoring) and bit-identical parity between
//! `slam_rs::replay::run_replay` (CLI / iOS) and `GuardedVio::for_rig` (K1 / RoboCap / live).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use nalgebra::Vector3;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::live::{GuardedVio, Step};
use slam_rs::replay::{
    LyingToStandingFixture, LyingToStandingMode, PixelSource, ReplayOptions,
    lying_to_standing_fixture, run_replay, walk_displacement,
};
use slam_rs::{Backend, ImageView, Vio, VioStatus, pose_from_xyzw};

struct LiveRun {
    poses: Vec<(i64, [f64; 7])>,
    resets: u64,
    init_deferred: u64,
    world_from_local: slam_rs::lie::Se3<f64>,
}

/// Drive `GuardedVio::for_rig` + `InitGate` through a `LyingToStandingFixture` frame by frame
/// (the live K1 / RoboCap / iPad loop).
fn run_live_guarded(fixture: &LyingToStandingFixture) -> LiveRun {
    let vio = Vio::<f32>::new(
        fixture.config.clone(),
        fixture.input.calibration.clone(),
        FrontendOptions {
            threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut guarded = GuardedVio::for_rig(vio).with_init_gate(fixture.init_gate);
    let PixelSource::Memory(ref bytes) = fixture.input.pixels else {
        panic!("expected in-memory fixture pixels");
    };
    let (w, h) = fixture.input.clip.resolution_wh[0];
    let cam_bytes = w * h;
    let frame_bytes = 2 * cam_bytes;
    let exts = fixture.input.frame_extrinsics.as_ref().unwrap();

    let mut imu_idx = 0usize;
    let mut published = Vec::new();
    for (i, &t_ns) in fixture.input.clip.frame_t_ns.iter().enumerate() {
        while imu_idx < fixture.input.imu.len() && fixture.input.imu[imu_idx].t_ns <= t_ns {
            let row = &fixture.input.imu[imu_idx];
            guarded.push_imu(row.t_ns, row.gyro, row.accel).unwrap();
            imu_idx += 1;
        }
        if imu_idx < fixture.input.imu.len() {
            let row = &fixture.input.imu[imu_idx];
            guarded.push_imu(row.t_ns, row.gyro, row.accel).unwrap();
            imu_idx += 1;
        }
        let base = i * frame_bytes;
        let views = [
            ImageView {
                width: w,
                height: h,
                stride: w,
                data: &bytes[base..base + cam_bytes],
            },
            ImageView {
                width: w,
                height: h,
                stride: w,
                data: &bytes[base + cam_bytes..base + frame_bytes],
            },
        ];
        if let Step::Tracked(step) = guarded
            .track_with_extrinsics(t_ns, &views, &exts[i])
            .unwrap()
            && step.status == Some(VioStatus::Tracking)
            && let Some(p) = step.pose
        {
            published.push((step.t_ns, p.world_from_rig));
        }
    }
    if let Some(Step::Tracked(step)) = guarded.flush().unwrap()
        && step.status == Some(VioStatus::Tracking)
        && let Some(p) = step.pose
    {
        published.push((step.t_ns, p.world_from_rig));
    }
    let s = guarded.stats.summary();
    LiveRun {
        poses: published,
        resets: s.resets,
        init_deferred: s.init_deferred,
        world_from_local: guarded.world_from_local(),
    }
}

fn gravity_error_deg(world_from_rig: &[f64; 7], body_gravity_dir: Vector3<f64>) -> f64 {
    let se3 = pose_from_xyzw(world_from_rig).unwrap();
    let world_g = se3.rotation * body_gravity_dir.normalize();
    world_g.angle(&(-Vector3::z())).to_degrees()
}

#[test]
fn lying_to_standing_blank_floor_defers_init_and_matches_replay_parity() {
    let fixture = lying_to_standing_fixture(LyingToStandingMode::BlankFloor);
    let LiveRun {
        poses: live_poses,
        resets: live_resets,
        init_deferred,
        ..
    } = run_live_guarded(&fixture);

    // Exact same fixture through shared `run_replay` (CLI / iOS) must be bit-identical.
    let replay = run_replay(
        fixture.input,
        fixture.config,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 2,
            init_gate: Some(fixture.init_gate),
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    )
    .unwrap();
    let replay_poses: Vec<(i64, [f64; 7])> = replay.published.iter().copied().collect();
    assert_eq!(live_poses, replay_poses, "GuardedVio and run_replay must be bit-identical");

    assert_eq!(live_resets, 0);
    assert!(replay.resets.is_empty());
    assert!(init_deferred > 20, "InitGate must defer across stand-up");

    // Must not publish poses during blank-floor lying or violent stand-up.
    for &(t_ns, _) in &live_poses {
        let t_s = (t_ns - fixture.t0_ns) as f64 * 1e-9;
        assert!(
            t_s >= fixture.stand_end_s,
            "unexpected pose before stand-up finished at t={t_s:.2}s"
        );
    }

    let walk_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - fixture.t0_ns) as f64 * 1e-9 >= fixture.walk_start_s)
        .collect();
    assert!(walk_poses.len() > 40, "expected continuous tracking after stand-up");

    // Gravity direction stays within 1 deg of world -Z across the entire standing phase.
    for &(t_ns, p) in &walk_poses {
        let g_err = gravity_error_deg(&p, -Vector3::z());
        assert!(
            g_err < 1.0,
            "standing gravity drifted {g_err:.2} deg from world -Z at t={:.2}s",
            (t_ns - fixture.t0_ns) as f64 * 1e-9
        );
    }

    let p0 = pose_from_xyzw(&walk_poses[0].1).unwrap();
    let last = walk_poses.last().unwrap();
    let p1 = pose_from_xyzw(&last.1).unwrap();
    let (true_dp0, _) = walk_displacement(
        (walk_poses[0].0 - fixture.t0_ns) as f64 * 1e-9,
        fixture.walk_start_s,
        fixture.yaw_rad,
    );
    let (true_dp1, _) = walk_displacement(
        (last.0 - fixture.t0_ns) as f64 * 1e-9,
        fixture.walk_start_s,
        fixture.yaw_rad,
    );
    let est_dist = (p1.translation - p0.translation).norm();
    let true_dist = (true_dp1 - true_dp0).norm();
    assert!(
        (est_dist - true_dist).abs() < 0.08,
        "walk displacement mismatch: est={est_dist:.3}m vs true={true_dist:.3}m"
    );
}

#[test]
fn lying_to_standing_initialized_on_floor_recovers_with_1deg_gravity_and_replay_parity() {
    let fixture = lying_to_standing_fixture(LyingToStandingMode::TexturedFloorWithShock);
    let LiveRun {
        poses: live_poses,
        resets: live_resets,
        world_from_local,
        ..
    } = run_live_guarded(&fixture);

    // Exact same fixture through shared `run_replay` (CLI / iOS) must be bit-identical.
    let replay = run_replay(
        fixture.input,
        fixture.config,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 2,
            init_gate: Some(fixture.init_gate),
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    )
    .unwrap();
    let replay_poses: Vec<(i64, [f64; 7])> = replay.published.iter().copied().collect();
    assert_eq!(live_poses, replay_poses, "GuardedVio and run_replay must be bit-identical");

    assert_eq!(live_resets, 1, "must trigger exactly one clean recovery reset");
    assert_eq!(replay.resets.len(), 1);

    let lying_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - fixture.t0_ns) as f64 * 1e-9 < fixture.stand_start_s)
        .collect();
    let standing_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - fixture.t0_ns) as f64 * 1e-9 >= fixture.stand_end_s)
        .collect();
    assert!(lying_poses.len() >= 15, "must initialize while lying on floor");
    assert!(standing_poses.len() >= 45, "must recover and track after stand-up");

    // 1. Gravity stays within 1 deg of world -Z while lying (body +X points down) AND after standing (body -Z points down).
    for &(t_ns, p) in &lying_poses {
        let g_err = gravity_error_deg(&p, Vector3::x());
        assert!(
            g_err < 1.0,
            "lying gravity error {g_err:.2} deg at t={:.2}s",
            (t_ns - fixture.t0_ns) as f64 * 1e-9
        );
    }
    for &(t_ns, p) in &standing_poses {
        let g_err = gravity_error_deg(&p, -Vector3::z());
        assert!(
            g_err < 1.0,
            "standing gravity error {g_err:.2} deg from world -Z at t={:.2}s",
            (t_ns - fixture.t0_ns) as f64 * 1e-9
        );
    }

    let last_lying = pose_from_xyzw(&lying_poses.last().unwrap().1).unwrap();
    let first_standing = pose_from_xyzw(&standing_poses[0].1).unwrap();

    // 2. Position continuity across the reset (no teleport to origin).
    let jump = (first_standing.translation - last_lying.translation).norm();
    assert!(
        jump < 0.05,
        "re-anchored standing pose must be continuous with pre-shock world (jump={jump:.3}m)"
    );

    // 3. Yaw continuity across the lying -> standing reset.
    let lying_fwd = last_lying.rotation * Vector3::z();
    let lying_heading = lying_fwd.y.atan2(lying_fwd.x);
    let standing_fwd = first_standing.rotation * Vector3::x();
    let standing_heading = standing_fwd.y.atan2(standing_fwd.x);
    let yaw_err_deg = (standing_heading - lying_heading)
        .sin()
        .atan2((standing_heading - lying_heading).cos())
        .abs()
        .to_degrees();
    assert!(
        yaw_err_deg < 2.0,
        "yaw jump across lying->standing reset: {yaw_err_deg:.2} deg"
    );

    // 4. `world_from_local()` is pure yaw + translation (preserves world +Z strictly).
    assert!(((world_from_local.rotation * Vector3::z()) - Vector3::z()).norm() < 1e-12);

    // 5. Post-stand-up walk tracks accurately without further resets.
    let walk_poses: Vec<_> = standing_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - fixture.t0_ns) as f64 * 1e-9 >= fixture.walk_start_s)
        .collect();
    let p_w0 = pose_from_xyzw(&walk_poses[0].1).unwrap();
    let p_w1 = pose_from_xyzw(&walk_poses.last().unwrap().1).unwrap();
    let (true_dp0, _) = walk_displacement(
        (walk_poses[0].0 - fixture.t0_ns) as f64 * 1e-9,
        fixture.walk_start_s,
        fixture.yaw_rad,
    );
    let (true_dp1, _) = walk_displacement(
        (walk_poses.last().unwrap().0 - fixture.t0_ns) as f64 * 1e-9,
        fixture.walk_start_s,
        fixture.yaw_rad,
    );
    let est_dist = (p_w1.translation - p_w0.translation).norm();
    let true_dist = (true_dp1 - true_dp0).norm();
    assert!(
        (est_dist - true_dist).abs() < 0.10,
        "post-recovery walk mismatch: est={est_dist:.3}m vs true={true_dist:.3}m"
    );
}
