//! Mono + IMU + backend re-anchoring across `MonoRecovery` shock withholding.

#![cfg(feature = "backend")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use nalgebra::Vector3;
use slam_rs as api;
use slam_rs::catalog::ImuRow;
use slam_rs::replay::{Clip, PixelSource, ReplayInput, ReplayOptions, run_replay};

#[path = "common/deferred.rs"]
#[allow(dead_code)]
mod fixture;

const IMU_NS: i64 = 5_000_000;
/// Two smooth vertical bounces: the first excites the inertial bootstrap so it commits early,
/// and the second (after tracking has started) triggers `MonoRecovery` shock withholding
/// (`accel_std > 3.0 m/s^2`) while keeping images and IMU physically consistent.
const BUMPS_S: [f64; 2] = [0.5, 3.0];
const BUMP_DURATION_S: f64 = 0.5;
const BUMP_AMPLITUDE_M: f64 = 0.04;

fn vertical_z(t_s: f64) -> f64 {
    let w = std::f64::consts::TAU / BUMP_DURATION_S;
    BUMPS_S
        .iter()
        .map(|&start| {
            let tau = t_s - start;
            if (0.0..=BUMP_DURATION_S).contains(&tau) {
                BUMP_AMPLITUDE_M * (1.0 - (w * tau).cos())
            } else {
                0.0
            }
        })
        .sum()
}

fn vertical_az(t_s: f64) -> f64 {
    let w = std::f64::consts::TAU / BUMP_DURATION_S;
    BUMPS_S
        .iter()
        .map(|&start| {
            let tau = t_s - start;
            if (0.0..=BUMP_DURATION_S).contains(&tau) {
                BUMP_AMPLITUDE_M * w * w * (w * tau).cos()
            } else {
                0.0
            }
        })
        .sum()
}

fn render_mono(t_s: f64) -> Vec<u8> {
    let centre = fixture::position(t_s) + Vector3::new(0.0, 0.0, vertical_z(t_s));
    let depth = 3.0 - centre.z;
    let mut pixels = vec![0u8; fixture::WIDTH * fixture::HEIGHT];
    let cell_m = 0.06;
    let focal = 300.0;
    for (v, row) in pixels
        .as_chunks_mut::<{ fixture::WIDTH }>()
        .0
        .iter_mut()
        .enumerate()
    {
        for (u, pixel) in row.iter_mut().enumerate() {
            let x = centre.x + depth * (u as f64 - fixture::WIDTH as f64 / 2.0) / focal;
            let y = centre.y + depth * (v as f64 - fixture::HEIGHT as f64 / 2.0) / focal;
            let (gx, gy) = (x / cell_m, y / cell_m);
            let (ix, iy) = (gx.floor(), gy.floor());
            let (fx, fy) = (gx - ix, gy - iy);
            let value = |i: f64, j: f64| {
                let hash = ((i as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (j as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
                .wrapping_mul(0x1656_67B1_9E37_79F9);
                30.0 + (hash >> 56) as f64 * (195.0 / 255.0)
            };
            let top = value(ix, iy) * (1.0 - fx) + value(ix + 1.0, iy) * fx;
            let bottom = value(ix, iy + 1.0) * (1.0 - fx) + value(ix + 1.0, iy + 1.0) * fx;
            *pixel = (top * (1.0 - fy) + bottom * fy).round() as u8;
        }
    }
    pixels
}

#[test]
fn mono_replay_reanchors_across_imu_shock_withholding() {
    let mut calib = fixture::calibration();
    calib.t_i_c.truncate(1);
    calib.intrinsics.truncate(1);
    calib.resolution.truncate(1);

    let mut config = fixture::config(false);
    config.backend_enabled = true;
    config.vio_min_frames_after_kf = 3;
    config.vio_new_kf_keypoints_thresh = 0.95;

    let n_frames: usize = 150; // 5.0 s at 30 Hz
    let t0: i64 = 1_000_000_000;
    let frame_t_ns: Vec<i64> = (0..n_frames)
        .map(|i| t0 + i as i64 * fixture::FRAME_NS)
        .collect();
    let last_t_ns = *frame_t_ns.last().unwrap();

    let mut imu = Vec::new();
    let mut imu_t = t0 - 100_000_000;
    while imu_t <= last_t_ns + 2 * IMU_NS {
        let t_s = ((imu_t - t0) as f64 * 1e-9).max(0.0);
        let a = fixture::acceleration(t_s) + Vector3::new(0.0, 0.0, 9.81 + vertical_az(t_s));
        imu.push(ImuRow {
            t_ns: imu_t,
            gyro: [0.0; 3],
            accel: [a.x, a.y, a.z],
        });
        imu_t += IMU_NS;
    }

    let mut pixels = Vec::with_capacity(n_frames * fixture::WIDTH * fixture::HEIGHT);
    for &t_ns in &frame_t_ns {
        pixels.extend_from_slice(&render_mono((t_ns - t0) as f64 * 1e-9));
    }

    let input = ReplayInput {
        clip: Clip {
            segment_id: "mono-shock-synth".to_owned(),
            num_cameras: 1,
            framesets: n_frames,
            frame_t_ns: frame_t_ns.clone(),
            resolution_wh: vec![(fixture::WIDTH, fixture::HEIGHT)],
        },
        calibration: calib,
        imu,
        pixels: PixelSource::Memory(pixels),
    };

    let mut run = run_replay(
        input,
        config,
        ReplayOptions {
            backend: api::Backend::Cpu,
            threads: 2,
            pace_fps: None,
            drop_late: false,
        },
        None,
        |_| {},
    )
    .unwrap();

    assert!(run.resets.is_empty(), "unexpected resets: {:?}", run.resets);
    let first_t = run.published().first().expect("bootstrap must commit").0;
    let last_t = run.published().last().unwrap().0;
    let span_frames = frame_t_ns
        .iter()
        .filter(|&&t| t >= first_t && t <= last_t)
        .count();
    assert!(
        run.published().len() < span_frames,
        "expected MonoRecovery to withhold shock frames inside tracked span ({} vs {span_frames})",
        run.published().len()
    );

    let map = run.vio.finish_map(false).expect("backend enabled");
    // Unwrapping published poses into a raw slice reproduces the pre-fix crash; the type-level
    // `PublishedPoses` wrapper prevents passing `run.published()` directly to `map.reanchor`.
    let published_raw: Vec<(i64, [f64; 7])> = run.published().iter().copied().collect();
    let Err(api::backend::AnchorError::KeyframeNotAFrame { t_ns: shock_kf_t }) =
        map.reanchor(&published_raw)
    else {
        panic!("synthetic shock must span at least one map keyframe");
    };
    let anchored = run
        .reanchor(&map)
        .expect("re-anchoring must succeed across shock withholding");
    assert_eq!(anchored.len(), run.published().len());
    assert!(
        anchored.iter().all(|p| p.iter().all(|v| v.is_finite())),
        "all re-anchored poses must be finite"
    );
    // Shifting the withheld shock keyframe in the map must propagate to neighboring published
    // frames, proving the shock keyframe is anchored rather than skipped.
    let mut shifted_map = map;
    let kf_idx = shifted_map
        .keyframe_t_ns
        .iter()
        .position(|&t| t == shock_kf_t)
        .expect("shock keyframe must exist in map");
    shifted_map.keyframe_poses[kf_idx].translation.x += 1.0;
    let shifted = run
        .reanchor(&shifted_map)
        .expect("re-anchoring with shifted shock keyframe must succeed");
    let max_dx = anchored
        .iter()
        .zip(&shifted)
        .map(|(a, b)| (b[0] - a[0]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_dx > 0.05,
        "moving the withheld shock keyframe must shift neighboring published poses (max_dx={max_dx})"
    );
}
