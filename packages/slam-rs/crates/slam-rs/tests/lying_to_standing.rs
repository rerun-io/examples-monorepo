//! End-to-end lying-down -> stand-up tests for shared `slam-rs` recovery (`Recovery::for_rig`,
//! canonical `VioConfig` `InitGate`, 4-DoF gravity-preserving re-anchoring) and bit-identical
//! parity between `slam_rs::replay::run_replay` (CLI / iOS) and `GuardedVio::for_rig` (K1 / RoboCap / live).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use nalgebra::Vector3;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::live::{GuardedVio, Step};
use slam_rs::replay::lying_fixture::{
    LyingToStandingFixture, LyingToStandingMeta, LyingToStandingMode, aligned_ate_4dof,
    lying_to_standing_fixture,
};
use slam_rs::replay::{PixelSource, ReplayOptions, run_replay};
use slam_rs::{Backend, ImageView, Vio, VioStatus, pose_from_xyzw};

struct LiveRun {
    poses: Vec<(i64, [f64; 7])>,
    resets: u64,
    init_deferred: u64,
    world_from_local: slam_rs::lie::Se3<f64>,
}

/// Drive `GuardedVio::for_rig` (using canonical `VioConfig` gate defaults) through a fixture.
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
    let mut guarded = GuardedVio::for_rig(vio);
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

fn segment_ate_4dof(meta: &LyingToStandingMeta, poses: &[(i64, [f64; 7])]) -> f64 {
    let est: Vec<Vector3<f64>> = poses
        .iter()
        .map(|(_, p)| pose_from_xyzw(p).unwrap().translation)
        .collect();
    let gt: Vec<Vector3<f64>> = poses
        .iter()
        .map(|&(t_ns, _)| meta.ground_truth_pose(t_ns).translation)
        .collect();
    aligned_ate_4dof(&est, &gt)
}

#[test]
fn lying_to_standing_blank_floor_defers_init_and_matches_replay_parity() {
    let fixture = lying_to_standing_fixture(LyingToStandingMode::BlankFloor);
    let meta = fixture.meta;
    let LiveRun {
        poses: live_poses,
        resets: live_resets,
        init_deferred,
        ..
    } = run_live_guarded(&fixture);

    let replay = run_replay(
        fixture.input,
        fixture.config,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 2,
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    )
    .unwrap();
    let replay_poses: Vec<(i64, [f64; 7])> = replay.published.iter().copied().collect();
    assert_eq!(
        live_poses, replay_poses,
        "GuardedVio and run_replay must be bit-identical"
    );

    assert_eq!(live_resets, 0);
    assert!(replay.resets.is_empty());
    assert!(init_deferred > 20, "InitGate must defer across stand-up");

    for &(t_ns, _) in &live_poses {
        let t_s = (t_ns - meta.t0_ns) as f64 * 1e-9;
        assert!(
            t_s >= meta.stand_end_s,
            "unexpected pose before stand-up finished at t={t_s:.2}s"
        );
    }

    let standing_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - meta.t0_ns) as f64 * 1e-9 >= meta.stand_end_s)
        .collect();
    assert!(
        standing_poses.len() > 50,
        "expected continuous tracking after stand-up"
    );
    for &(t_ns, p) in &standing_poses {
        let g_err = gravity_error_deg(&p, -Vector3::z());
        assert!(
            g_err < 1.0,
            "standing gravity drifted {g_err:.2} deg from world -Z at t={:.2}s",
            (t_ns - meta.t0_ns) as f64 * 1e-9
        );
    }

    let ate = segment_ate_4dof(&meta, &standing_poses);
    assert!(
        ate < 0.03,
        "standing+walk 4-DoF ATE too high: {ate:.4} m"
    );
}

#[test]
fn lying_to_standing_smooth_tracks_real_025m_rise_without_resets() {
    let fixture = lying_to_standing_fixture(LyingToStandingMode::SmoothTracked);
    let meta = fixture.meta;
    let LiveRun {
        poses: live_poses,
        resets: live_resets,
        ..
    } = run_live_guarded(&fixture);

    let replay = run_replay(
        fixture.input,
        fixture.config,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 2,
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    )
    .unwrap();
    let replay_poses: Vec<(i64, [f64; 7])> = replay.published.iter().copied().collect();
    assert_eq!(
        live_poses, replay_poses,
        "GuardedVio and run_replay must be bit-identical"
    );
    assert_eq!(live_resets, 0, "smooth C2 stand-up must track without resetting");
    assert!(replay.resets.is_empty());

    let lying_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - meta.t0_ns) as f64 * 1e-9 < meta.stand_start_s)
        .collect();
    let standing_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - meta.t0_ns) as f64 * 1e-9 >= meta.stand_end_s)
        .collect();
    assert!(lying_poses.len() >= 15);
    assert!(standing_poses.len() >= 50);

    // Every pose stays within 1 deg of true gravity along the entire C2 trajectory.
    for &(t_ns, p) in &live_poses {
        let gt = meta.ground_truth_pose(t_ns);
        let body_g = gt.rotation.inverse() * (-Vector3::z());
        let g_err = gravity_error_deg(&p, body_g);
        assert!(
            g_err < 1.0,
            "gravity drifted {g_err:.2} deg at t={:.2}s",
            (t_ns - meta.t0_ns) as f64 * 1e-9
        );
    }

    // Verify the true 0.25 m vertical rise (z = 0.65 -> 0.90 m) is recovered directly.
    let z_lie_est = pose_from_xyzw(&lying_poses.last().unwrap().1).unwrap().translation.z;
    let z_stand_est = pose_from_xyzw(&standing_poses[0].1).unwrap().translation.z;
    let rise_est = z_stand_est - z_lie_est;
    let rise_true = meta.z_stand - meta.z_lie;
    assert!(
        (rise_est - rise_true).abs() < 0.04,
        "vertical stand-up rise mismatch: est={rise_est:.4} m vs true={rise_true:.4} m"
    );

    let full_ate = segment_ate_4dof(&meta, &live_poses);
    assert!(
        full_ate < 0.03,
        "full lying->standing->walk 4-DoF ATE too high: {full_ate:.4} m"
    );
}

#[test]
fn lying_to_standing_initialized_on_floor_recovers_with_1deg_gravity_and_replay_parity() {
    let fixture = lying_to_standing_fixture(LyingToStandingMode::TexturedFloorWithShock);
    let meta = fixture.meta;
    let LiveRun {
        poses: live_poses,
        resets: live_resets,
        world_from_local,
        ..
    } = run_live_guarded(&fixture);

    let replay = run_replay(
        fixture.input,
        fixture.config,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 2,
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    )
    .unwrap();
    let replay_poses: Vec<(i64, [f64; 7])> = replay.published.iter().copied().collect();
    assert_eq!(
        live_poses, replay_poses,
        "GuardedVio and run_replay must be bit-identical"
    );

    assert_eq!(live_resets, 1, "must trigger exactly one clean recovery reset");
    assert_eq!(replay.resets.len(), 1);

    let lying_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - meta.t0_ns) as f64 * 1e-9 < meta.stand_start_s)
        .collect();
    let standing_poses: Vec<_> = live_poses
        .iter()
        .copied()
        .filter(|&(t_ns, _)| (t_ns - meta.t0_ns) as f64 * 1e-9 >= meta.stand_end_s)
        .collect();
    assert!(lying_poses.len() >= 15, "must initialize while lying on floor");
    assert!(standing_poses.len() >= 45, "must recover and track after stand-up");

    for &(t_ns, p) in &lying_poses {
        let g_err = gravity_error_deg(&p, Vector3::x());
        assert!(
            g_err < 1.0,
            "lying gravity error {g_err:.2} deg at t={:.2}s",
            (t_ns - meta.t0_ns) as f64 * 1e-9
        );
    }
    for &(t_ns, p) in &standing_poses {
        let g_err = gravity_error_deg(&p, -Vector3::z());
        assert!(
            g_err < 1.0,
            "standing gravity error {g_err:.2} deg from world -Z at t={:.2}s",
            (t_ns - meta.t0_ns) as f64 * 1e-9
        );
    }

    // `world_from_local()` is pure yaw + translation (preserves world +Z strictly).
    assert!(((world_from_local.rotation * Vector3::z()) - Vector3::z()).norm() < 1e-12);

    // During the blind VisualLoss reset the rig truly rose `z_stand - z_lie = 0.25 m`, which is
    // unobservable across a blind reset so 4-DoF re-anchoring pins the new epoch to the last
    // trusted lying pose. Verify the standing + walking trajectory against ground truth after
    // accounting for that expected re-anchor offset (4-DoF aligned ATE < 0.03 m).
    let expected_blind_rise_m = meta.z_stand - meta.z_lie;
    assert!((expected_blind_rise_m - 0.25).abs() < 1e-9);
    let standing_ate = segment_ate_4dof(&meta, &standing_poses);
    assert!(
        standing_ate < 0.03,
        "post-recovery standing+walk 4-DoF ATE too high: {standing_ate:.4} m"
    );
}

#[test]
fn replay_guard_false_neither_defers_startup_nor_resets_on_visual_loss() {
    // (1) Startup shock: guarded replay defers frames via InitGate (skipping `track_frameset`),
    // while `guard: false` passes every frameset straight to VIO without deferring.
    let blank = lying_to_standing_fixture(LyingToStandingMode::BlankFloor);
    let blank_framesets = blank.input.clip.framesets;
    let unguarded_blank = run_replay(
        blank.input,
        blank.config,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 2,
            guard: false,
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    )
    .unwrap();
    assert_eq!(
        unguarded_blank.track_ms.len(),
        blank_framesets,
        "guard=false must never defer frames at startup"
    );
    assert!(unguarded_blank.resets.is_empty());

    // (2) Sustained moving visual loss: guarded replay resets once, while `guard: false` rides
    // through without resetting or deferring any frameset.
    let shock = lying_to_standing_fixture(LyingToStandingMode::TexturedFloorWithShock);
    let shock_framesets = shock.input.clip.framesets;
    let unguarded_shock = run_replay(
        shock.input,
        shock.config,
        ReplayOptions {
            backend: Backend::Cpu,
            threads: 2,
            guard: false,
            ..ReplayOptions::default()
        },
        None,
        |_| {},
    )
    .unwrap();
    assert!(
        unguarded_shock.resets.is_empty(),
        "guard=false must not reset on sustained visual loss: {:?}",
        unguarded_shock.resets
    );
    assert_eq!(
        unguarded_shock.track_ms.len(),
        shock_framesets,
        "guard=false must not defer any frameset"
    );
    assert!(
        !unguarded_shock.published.is_empty(),
        "guard=false should still publish tracked poses"
    );
}
