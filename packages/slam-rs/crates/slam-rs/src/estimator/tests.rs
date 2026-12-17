#![allow(clippy::unwrap_used)]

use super::*;
use crate::config::VioConfig;

const CALIB: &str = include_str!("../../tests/fixtures/msdmi_calib.json");
const CONFIG: &str = include_str!("../../../../configs/msdmi_config.json");

/// The fixture rig and config, `f32` as the shipped lane runs.
fn estimator() -> SqrtKeypointVio<f32> {
    SqrtKeypointVio::new(
        Calibration::<f64>::from_json_str(CALIB).unwrap().cast(),
        VioConfig::from_json_str(CONFIG).unwrap(),
    )
    .unwrap()
}

/// A sample the initialization can take a gravity direction from.
fn sample(t_ns: i64) -> CombinedImuSample {
    CombinedImuSample {
        timestamp_ns: t_ns,
        gyro: [0.0; 3].into(),
        accel: [0.0, 0.0, 9.81].into(),
    }
}

/// Check rig list lengths and all scalar domains at the boundary (D32).
/// Negative prior weights or IMU rates produce NaNs under square root; zero bias
/// or observation deviations produce infinities. Valid shipped calibrations
/// cannot exercise these failures, so explicit invalid inputs are required.
/// The probes use values exactly representable in f32 before widening to f64.
#[test]
fn a_scalar_outside_its_domain_is_refused_before_the_estimator_exists() {
    let refuse_config = |mutate: &dyn Fn(&mut VioConfig)| -> EstimatorError {
        let mut config: VioConfig = VioConfig::from_json_str(CONFIG).unwrap();
        mutate(&mut config);
        SqrtKeypointVio::<f32>::new(
            Calibration::<f64>::from_json_str(CALIB).unwrap().cast(),
            config,
        )
        .unwrap_err()
    };
    let refuse_calibration = |mutate: &dyn Fn(&mut Calibration<f64>)| -> EstimatorError {
        let mut calibration: Calibration<f64> = Calibration::from_json_str(CALIB).unwrap();
        mutate(&mut calibration);
        SqrtKeypointVio::<f32>::new(
            calibration.cast(),
            VioConfig::from_json_str(CONFIG).unwrap(),
        )
        .unwrap_err()
    };

    // The shipped pair, which every domain accepts.
    estimator();

    // The three initial prior weights, whose square roots the prior is.
    assert_eq!(
        refuse_config(&|config| config.vio_init_pose_weight = -1.0),
        EstimatorError::NegativeScalar {
            field: "vio_init_pose_weight",
            value: -1.0,
        }
    );
    assert_eq!(
        refuse_config(&|config| config.vio_init_ba_weight = f64::NEG_INFINITY),
        EstimatorError::NegativeScalar {
            field: "vio_init_ba_weight",
            value: f64::NEG_INFINITY,
        }
    );
    assert_eq!(
        refuse_config(&|config| config.vio_init_bg_weight = f64::INFINITY),
        EstimatorError::NegativeScalar {
            field: "vio_init_bg_weight",
            value: f64::INFINITY,
        }
    );

    // The reprojection cost's two scalars.
    assert_eq!(
        refuse_config(&|config| config.vio_obs_std_dev = 0.0),
        EstimatorError::NonPositiveScalar {
            field: "vio_obs_std_dev",
            value: 0.0,
        }
    );
    assert_eq!(
        refuse_config(&|config| config.vio_obs_huber_thresh = -1.0),
        EstimatorError::NonPositiveScalar {
            field: "vio_obs_huber_thresh",
            value: -1.0,
        }
    );

    // The damping: three positive bounds, and they must not cross.
    assert_eq!(
        refuse_config(&|config| config.vio_lm_lambda_initial = f64::INFINITY),
        EstimatorError::NonPositiveScalar {
            field: "vio_lm_lambda_initial",
            value: f64::INFINITY,
        }
    );
    assert_eq!(
        refuse_config(&|config| config.vio_lm_lambda_min = 0.0),
        EstimatorError::NonPositiveScalar {
            field: "vio_lm_lambda_min",
            value: 0.0,
        }
    );
    assert_eq!(
        refuse_config(&|config| {
            config.vio_lm_lambda_min = 1.0;
            config.vio_lm_lambda_max = 0.5;
        }),
        EstimatorError::DampingRangeReversed { min: 1.0, max: 0.5 }
    );

    // The IMU rate and the four deviations, one probe each.
    assert_eq!(
        refuse_calibration(&|calibration| calibration.imu_update_rate = -200.0),
        EstimatorError::NonPositiveScalar {
            field: "imu_update_rate",
            value: -200.0,
        }
    );
    assert_eq!(
        refuse_calibration(&|calibration| calibration.gyro_bias_std.y = 0.0),
        EstimatorError::NonPositiveScalar {
            field: "gyro_bias_std",
            value: 0.0,
        }
    );
    assert_eq!(
        refuse_calibration(&|calibration| calibration.accel_bias_std.z = -0.5),
        EstimatorError::NonPositiveScalar {
            field: "accel_bias_std",
            value: -0.5,
        }
    );
    assert_eq!(
        refuse_calibration(&|calibration| calibration.accel_noise_std.x = f64::INFINITY),
        EstimatorError::NonPositiveScalar {
            field: "accel_noise_std",
            value: f64::INFINITY,
        }
    );
    // A NaN cannot be compared with `assert_eq!`; it is refused as well.
    assert!(matches!(
        refuse_calibration(&|calibration| calibration.gyro_noise_std.x = f64::NAN),
        EstimatorError::NonPositiveScalar {
            field: "gyro_noise_std",
            ..
        }
    ));
}

#[test]
fn a_rig_whose_intrinsics_and_extrinsics_disagree_is_refused() {
    let config: VioConfig = VioConfig::from_json_str(CONFIG).unwrap();
    let mut calibration: Calibration<f64> = Calibration::from_json_str(CALIB).unwrap();
    calibration.intrinsics.pop();
    let refused: EstimatorError = SqrtKeypointVio::new(calibration, config).unwrap_err();
    assert!(
        matches!(
            refused,
            EstimatorError::CameraCountMismatch {
                expected: 2,
                actual: 1
            }
        ),
        "two extrinsics and one intrinsic is not a rig, got {refused:?}"
    );
}

/// Compare IMU timestamps with the newest accepted sample, including `pending`.
/// Comparing only with an empty queue would let an older sample enter behind it
/// and reverse timestamps during integration.
#[test]
fn an_imu_sample_behind_the_pending_one_is_dropped() {
    let mut estimator: SqrtKeypointVio<f32> = estimator();
    estimator.push_imu(sample(10));
    // One frameset before the sample: the initialization pops it into
    // `pending` and leaves the queue empty, which is the whole setup.
    estimator
        .process_frame(Arc::new(FlowObservations::new(5, 2)), None)
        .unwrap();
    assert!(estimator.imu_queue.is_empty());
    assert_eq!(estimator.pending.map(|(t_ns, _, _)| t_ns), Some(10));

    estimator.push_imu(sample(7));
    assert!(
        estimator.imu_queue.is_empty(),
        "a sample older than the pending one was accepted behind it"
    );
    assert_eq!(estimator.newest_imu_t_ns, Some(10));

    // A sample that does follow the pending one is still accepted.
    estimator.push_imu(sample(12));
    assert_eq!(
        estimator.imu_queue.back().map(|s| s.timestamp_ns),
        Some(12),
        "the ordering check rejected a sample that does follow"
    );
}

/// A missing host pixel must return an error instead of silently skipping a landmark.
/// Production `measure` builds both maps from the same frameset. This test
/// constructs inconsistent input explicitly to check that invariant (D32).
#[test]
fn an_unconnected_keypoint_missing_from_its_own_frameset_is_refused() {
    let mut estimator: SqrtKeypointVio<f32> = estimator();
    // This triangulation-error probe needs a host pose. A blank frameset no
    // longer initializes a world, so supply that precondition directly.
    estimator.ba.frame_states.insert(
        5,
        PoseVelBiasStateWithLin::new(
            PoseVelBiasState::new(
                5,
                Se3::identity(),
                Vector3::zeros(),
                Vector3::zeros(),
                Vector3::zeros(),
            ),
            true,
        ),
    );

    let frame: FlowObservations = FlowObservations::new(5, 2);
    let unconnected: Vec<BTreeSet<KeypointId>> =
        vec![BTreeSet::from([KeypointId(7)]), BTreeSet::new()];
    assert_eq!(
        estimator
            .triangulate_unconnected(&frame, &unconnected)
            .unwrap_err(),
        EstimatorError::UnconnectedKeypointMissing {
            cam_id: 0,
            kpt_id: KeypointId(7),
        }
    );

    // The same call over an id the frameset does carry gets as far as the
    // triangulation, which one view cannot satisfy: no landmark, no error.
    let mut carried: FlowObservations = FlowObservations::new(5, 2);
    carried.cameras[0].insert(KeypointId(7), Vector2::new(480.0, 480.0));
    assert_eq!(
        estimator
            .triangulate_unconnected(&carried, &unconnected)
            .unwrap(),
        0
    );
}

#[test]
fn calm_init_sets_roll_pitch_and_accel_bias_priors_and_averages_pre_init_accel() {
    // Disabling the init gate leaves roll/pitch unconstrained and uses the single boundary sample.
    let mut cfg_off = VioConfig::from_json_str(CONFIG).unwrap();
    cfg_off.vio_init_max_gyro_rad_s = 0.0;
    cfg_off.vio_init_max_accel_err_ms2 = 0.0;
    let est_off: SqrtKeypointVio<f32> = SqrtKeypointVio::new(
        Calibration::<f64>::from_json_str(CALIB).unwrap().cast(),
        cfg_off,
    )
    .unwrap();
    assert_eq!(est_off.marg_data.h[(ROT_X_IDX, ROT_X_IDX)], 0.0);
    assert_eq!(est_off.marg_data.h[(ROT_Y_IDX, ROT_Y_IDX)], 0.0);

    // Default VioConfig enables calm-init priors derived from IMU calibration noise.
    let mut est: SqrtKeypointVio<f32> = estimator();
    assert!(est.marg_data.h[(ROT_X_IDX, ROT_X_IDX)] > 50.0);
    assert!(est.marg_data.h[(ROT_Y_IDX, ROT_Y_IDX)] > 50.0);
    for i in 0..3 {
        assert!(est.marg_data.h[(BA_IDX + i, BA_IDX + i)] > 20.0);
    }

    // Feed 100 calm samples at +Z gravity (0..198ms) plus one 15-deg vibration spike right at t=200ms.
    let frame_t = 200_000_000_i64;
    for k in 0..100 {
        est.push_imu(sample(k * 2_000_000));
    }
    est.push_imu(CombinedImuSample {
        timestamp_ns: frame_t,
        gyro: [0.0; 3].into(),
        accel: [2.6, 0.0, 9.46].into(), // ~15 deg jitter on the exact boundary sample
    });
    est.push_imu(sample(frame_t + 2_000_000));

    // Project valid 3D points in front of the calibrated stereo pair so triangulation succeeds.
    let mut frame = FlowObservations::new(frame_t, est.ba.calib.camera_count());
    let mut kpt = 0u64;
    for ix in -2..=2 {
        for iy in -2..=2 {
            let p_imu = est.ba.calib.t_i_c[0] * Vector3::new(ix as f32 * 0.4, iy as f32 * 0.4, 3.0);
            let mut projs = Vec::new();
            for cam in 0..2 {
                let p_cam = est.ba.calib.t_i_c[cam].inverse() * p_imu;
                let mut uv = Vector2::zeros();
                if est.ba.cameras()[cam].project_point(&p_cam.to_homogeneous(), &mut uv, None) {
                    projs.push((cam, uv));
                }
            }
            if projs.len() == 2 {
                for (cam, uv) in projs {
                    frame.cameras[cam].insert(KeypointId(kpt), uv);
                }
                kpt += 1;
            }
        }
    }
    assert!(kpt >= 10, "fixture stereo pair must see >=10 test points (got {kpt})");
    let _outcome = est.process_frame(Arc::new(frame), None).unwrap();
    assert!(est.is_initialized());
    let world_up = est.t_w_i_init.rotation * Vector3::z();
    let tilt_deg = f64::from(world_up.angle(&Vector3::z())).to_degrees();
    assert!(
        tilt_deg < 0.25,
        "calm_init must average pre-init accel rather than trusting a 15-deg boundary spike (got {tilt_deg:.2} deg)"
    );
}
