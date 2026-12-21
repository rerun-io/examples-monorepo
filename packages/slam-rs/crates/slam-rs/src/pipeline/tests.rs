#![allow(clippy::unwrap_used)]

use super::*;
use crate::VERSION;
use proptest::prelude::*;

fn image(bytes: &[u8], width: usize, height: usize) -> ImageView<'_> {
    ImageView {
        width,
        height,
        stride: width,
        data: bytes,
    }
}

/// MSDMI configuration named by the package manifest.
const MSDMI_CONFIG: &str = include_str!("../../../../configs/msdmi_config.json");
const MSDMI_CALIB: &str = include_str!("../../tests/fixtures/msdmi_calib.json");

fn pipeline() -> Vio<f32> {
    let config: config::VioConfig = config::VioConfig::from_json_str(MSDMI_CONFIG).unwrap();
    let calibration: calib::Calibration<f64> =
        calib::Calibration::from_json_str(MSDMI_CALIB).unwrap();
    Vio::new(
        config,
        calibration,
        frontend::flow::FrontendOptions {
            threads: 1,
            ..frontend::flow::FrontendOptions::default()
        },
    )
    .unwrap()
}

/// Insufficient IMU coverage must return [`VioStatus::NeedMoreImu`] before the
/// frontend advances pyramids, clock or ids. Otherwise a retry tracks the frame
/// against itself. This test checks that nothing moved (D17).
#[test]
fn a_frameset_ahead_of_the_imu_needs_more_imu() {
    let mut vio: Vio<f32> = pipeline();
    let blank: Vec<u8> = vec![0; 960 * 960];
    let views: [ImageView<'_>; 2] = [image(&blank, 960, 960), image(&blank, 960, 960)];
    let before: String = format!("{vio:?}");
    let result: VioResult = vio.track(1_000, &views).unwrap();
    assert_eq!(result.status, VioStatus::NeedMoreImu);
    assert!(!vio.estimator().is_initialized());
    assert!(result.pose.is_none());
    assert_eq!(vio.frontend().frame_counter(), 0);
    // `None` rather than a sentinel: the frontend has seen no frameset.
    assert_eq!(vio.frontend().t_ns(), None);
    assert_eq!(
        format!("{vio:?}"),
        before,
        "the refused frameset moved a field"
    );
}

/// A rig whose every camera is wider than [`MAX_FULL_RESOLUTION_WIDTH`] is tracked at half resolution: its
/// calibration is halved and it takes full-size frames, not half-size ones.
#[test]
fn a_rig_wider_than_the_full_resolution_limit_tracks_at_half_resolution() {
    let config: config::VioConfig = config::VioConfig::from_json_str(MSDMI_CONFIG).unwrap();
    let mut calibration: calib::Calibration<f64> =
        calib::Calibration::from_json_str(MSDMI_CALIB).unwrap();
    calibration.resolution = vec![[3840, 3840]; 2];
    let options = frontend::flow::FrontendOptions {
        threads: 1,
        ..frontend::flow::FrontendOptions::default()
    };
    let mut vio: Vio<f32> = Vio::new(config, calibration.clone(), options).unwrap();
    assert_eq!(vio.calibration().resolution, vec![[1920, 1920]; 2]);
    assert_eq!(
        vio.calibration().intrinsics[0].params()[0],
        (0.5 * calibration.intrinsics[0].params()[0]) as f32
    );
    let full: Vec<u8> = vec![0; 3840 * 3840];
    let views = [image(&full, 3840, 3840), image(&full, 3840, 3840)];
    assert_eq!(
        vio.track(1_000, &views).unwrap().status,
        VioStatus::NeedMoreImu
    );
    let half: Vec<u8> = vec![0; 1920 * 1920];
    let views = [image(&half, 1920, 1920), image(&half, 1920, 1920)];
    assert!(vio.track(2_000, &views).is_err());
}

/// `vio_enforce_realtime` drops framesets, which Offline mode cannot do
/// without letting arrival order reach a decision, so it is refused at
/// construction rather than silently ignored.
#[test]
fn realtime_frame_dropping_is_refused() {
    let mut config: config::VioConfig = config::VioConfig::from_json_str(MSDMI_CONFIG).unwrap();
    config.vio_enforce_realtime = true;
    let calibration: calib::Calibration<f64> =
        calib::Calibration::from_json_str(MSDMI_CALIB).unwrap();
    assert_eq!(
        Vio::<f32>::new(
            config,
            calibration,
            frontend::flow::FrontendOptions::default()
        )
        .err(),
        Some(VioError::Estimator(
            estimator::EstimatorError::EnforceRealtime
        ))
    );
}

/// The map runs by default; a build without the `backend` feature refuses a
/// config that leaves it on, and starts once the config turns it off.
#[test]
fn a_back_end_the_build_lacks_is_refused() {
    let calibration: calib::Calibration<f64> =
        calib::Calibration::from_json_str(MSDMI_CALIB).unwrap();
    let start = |config: config::VioConfig| {
        Vio::<f32>::new(
            config,
            calibration.clone(),
            frontend::flow::FrontendOptions::default(),
        )
        .err()
    };
    let config: config::VioConfig = config::VioConfig::from_json_str(MSDMI_CONFIG).unwrap();
    assert!(config::VioConfig::default().backend_enabled);
    let mut enabled = config.clone();
    enabled.backend_enabled = true;
    let refusal = (!cfg!(feature = "backend")).then_some(VioError::BackendUnavailable);
    assert_eq!(start(enabled), refusal);
    assert_eq!(start(config.with_backend(None)), None);
}

#[test]
fn version_is_the_crate_version() {
    assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
}

#[test]
fn repeated_imu_timestamps_are_rejected() {
    let mut vio: Vio<f32> = pipeline();
    vio.push_imu(5, [0.0; 3], [0.0; 3]).unwrap();
    assert_eq!(
        vio.push_imu(5, [0.0; 3], [0.0; 3]),
        Err(VioError::NonMonotonicImu {
            previous_t_ns: 5,
            t_ns: 5
        })
    );
}

/// A component that is not a number is bad input, not a value to integrate:
/// it reaches both preintegrators and there is nothing that undoes it (D32).
#[test]
fn a_non_finite_imu_sample_is_rejected() {
    let mut vio: Vio<f32> = pipeline();
    assert_eq!(
        vio.push_imu(5, [0.0, f64::NAN, 0.0], [0.0; 3]),
        Err(VioError::NonFiniteImu {
            t_ns: 5,
            field: "gyro"
        })
    );
    assert_eq!(
        vio.push_imu(5, [0.0; 3], [f64::NEG_INFINITY, 0.0, 0.0]),
        Err(VioError::NonFiniteImu {
            t_ns: 5,
            field: "accel"
        })
    );
    // The guard is the only thing that moved, so the same timestamp is
    // still the one the next sample has to take.
    assert!(vio.push_imu(5, [0.0; 3], [0.0; 3]).is_ok());
}

#[test]
fn a_frameset_of_the_wrong_width_is_rejected() {
    let mut vio: Vio<f32> = pipeline();
    let pixels: Vec<u8> = vec![0; 16];
    assert_eq!(
        vio.track(0, &[image(&pixels, 4, 4)]),
        Err(VioError::CameraCountMismatch {
            expected: 2,
            actual: 1
        })
    );
}

/// The geometry of the buffer is checked before a pixel is read, so an
/// under-long or a narrow-stride frameset is a typed refusal rather than the
/// out-of-range read the widening would otherwise make (D32).
#[test]
fn a_short_buffer_is_rejected() {
    let mut vio: Vio<f32> = pipeline();
    let pixels: Vec<u8> = vec![0; 8];
    let short: [ImageView<'_>; 2] = [image(&pixels, 4, 4), image(&pixels, 4, 4)];
    assert_eq!(
        vio.track(0, &short),
        Err(VioError::ShortImage {
            index: 0,
            height: 4,
            stride: 4,
            len: 8
        })
    );
    let narrow: [ImageView<'_>; 2] = [
        ImageView {
            width: 4,
            height: 2,
            stride: 2,
            data: &pixels,
        },
        image(&pixels, 4, 2),
    ];
    assert_eq!(
        vio.track(0, &narrow),
        Err(VioError::StrideTooSmall {
            index: 0,
            width: 4,
            stride: 2,
        })
    );
}

#[test]
fn an_image_whose_size_overflows_is_rejected() {
    let mut vio: Vio<f32> = pipeline();
    let huge: [ImageView<'_>; 2] = [
        ImageView {
            width: 1,
            height: 2,
            stride: 1 << 63,
            data: &[],
        },
        image(&[], 0, 0),
    ];
    assert_eq!(
        vio.track(0, &huge),
        Err(VioError::ImageSizeOverflow {
            index: 0,
            height: 2,
            stride: 1 << 63,
        })
    );
}

proptest! {
    // The pipeline reads two JSON fixtures and builds a frontend per case,
    // so the case count is cut to what the ordering guard needs.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Whatever the first timestamp is, a second one that does not strictly
    /// follow it is rejected, and the accepted state does not move.
    #[test]
    fn non_monotonic_imu_is_always_rejected(first in -1_000_000i64..1_000_000, back in 0i64..1_000_000) {
        let mut vio: Vio<f32> = pipeline();
        vio.push_imu(first, [0.0; 3], [0.0; 3]).unwrap();
        prop_assert_eq!(
            vio.push_imu(first - back, [0.0; 3], [0.0; 3]),
            Err(VioError::NonMonotonicImu { previous_t_ns: first, t_ns: first - back })
        );
        // The guard is the only thing that moved, so the next in-order
        // sample is still accepted.
        prop_assert!(vio.push_imu(first + 1, [0.0; 3], [0.0; 3]).is_ok());
    }
}

#[test]
fn lookahead_preserves_the_imu_refusal_and_rejects_bad_geometry() {
    let mut vio = pipeline();
    let pixels = vec![0; 960 * 960];
    let views = [image(&pixels, 960, 960), image(&pixels, 960, 960)];
    let before = format!("{vio:?}");
    assert_eq!(
        vio.track_with_lookahead(1_000, &views, Some((2_000, &views)))
            .unwrap()
            .status,
        VioStatus::NeedMoreImu
    );
    assert_eq!(format!("{vio:?}"), before);
    assert!(matches!(
        vio.track_with_lookahead(1_000, &views, Some((2_000, &views[..1]))),
        Err(VioError::CameraCountMismatch {
            expected: 2,
            actual: 1
        })
    ));
    assert_eq!(format!("{vio:?}"), before);
}

#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires a GPU; run explicitly on the RTX validation host"]
fn gpu_lookahead_matches_tracking_with_changed_and_skipped_hints() {
    let mut config =
        config::VioConfig::from_json_str(include_str!("../../../../configs/msdmg_config.json"))
            .unwrap();

    config.port_frontend_lag = true;
    let calibration =
        calib::Calibration::from_json_str(include_str!("../../tests/fixtures/msdmg_calib.json"))
            .unwrap();
    let make = || {
        Vio::<f32>::with_backend(
            config.clone(),
            calibration.clone(),
            frontend::flow::FrontendOptions {
                threads: 1,
                ..Default::default()
            },
            Backend::Gpu,
        )
        .unwrap()
    };
    let mut reference = make();
    let mut lookahead = make();
    for tick in 0..200 {
        for vio in [&mut reference, &mut lookahead] {
            vio.push_imu(tick * 5_000_000, [0.0; 3], [0.0, 0.0, 9.81])
                .unwrap();
        }
    }
    let frames: Vec<Vec<Vec<u8>>> = (0..9)
        .map(|frame| {
            (0..4)
                .map(|camera| {
                    (0..648 * 480)
                        .map(|pixel| {
                            let x = (pixel % 648 + frame + camera * 2) as u32;
                            let y = (pixel / 648) as u32;
                            let value = (x / 3).wrapping_mul(374_761_393)
                                ^ (y / 3).wrapping_mul(668_265_263);
                            (value.wrapping_mul(1_274_126_177) >> 24) as u8
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let views = |frame: usize| {
        frames[frame]
            .iter()
            .map(|pixels| ImageView {
                data: pixels,
                width: 640,
                height: 480,
                stride: 648,
            })
            .collect::<Vec<_>>()
    };
    // Valid hints (one masked), changed pixels, a skipped timestamp, and plain-track cancellation.
    let mut one_wait_resumed = false;
    for (index, (actual, hinted)) in [
        (0, Some(1)),
        (1, Some(2)),
        (2, Some(3)),
        (8, Some(4)),
        (5, Some(6)),
        (6, Some(8)),
        (7, None),
    ]
    .into_iter()
    .enumerate()
    {
        for vio in [&mut reference, &mut lookahead] {
            vio.masks[0].masks.clear();
            if index == 2 {
                vio.masks[0]
                    .masks
                    .push(kornia_staging_imgproc::features::MaskRect {
                        x: 100.0,
                        y: 100.0,
                        w: 200.0,
                        h: 200.0,
                    });
            }
        }
        let current = views(actual);
        let next = hinted.map(views);
        let t_ns = (index as i64 + 1 + i64::from(index >= 4)) * 33_000_000;
        let expected = reference.track(t_ns, &current).unwrap();
        let result = if index == 6 {
            lookahead.track(t_ns, &current)
        } else {
            lookahead.track_with_lookahead(
                t_ns,
                &current,
                next.as_deref().map(|images| (t_ns + 33_000_000, images)),
            )
        }
        .unwrap();
        let paths = lookahead.frontend_timings().flow;
        if index == 0 || index == 2 {
            assert!(!paths.gpu_one_wait, "first-frame and masked fallbacks");
        } else if index > 2 {
            one_wait_resumed |= paths.gpu_one_wait;
        }
        if index == 1 || index == 2 || index == 5 {
            assert!(paths.gpu_lookahead, "valid timestamp-bound hint");
        }
        if index == 3 || index == 4 || index == 6 {
            assert!(!paths.gpu_lookahead, "changed, skipped, or cancelled hint");
        }
        assert_eq!(result, expected, "pose at frame {index}");
        assert_eq!(
            lookahead.frontend().frame(),
            reference.frontend().frame(),
            "keypoints at frame {index}"
        );
    }
    assert!(one_wait_resumed, "one-wait resumes after the mask clears");
    assert_eq!(lookahead.flush().unwrap(), reference.flush().unwrap());
}

/// Framesets of a RoboCap rig (4 x KB4 640x360) on the GPU lane that took the
/// one-wait path, with `config.optical_flow_gpu_one_wait_any_model` as given.
#[cfg(feature = "gpu-wgpu")]
fn kb4_rig_one_wait_framesets(any_model: bool) -> usize {
    let config = config::VioConfig {
        optical_flow_gpu_one_wait_any_model: any_model,
        ..config::VioConfig::from_json_str(include_str!("../../../../configs/msdmo_config.json"))
            .unwrap()
    };
    let calibration = calib::Calibration::from_json_str(crate::robocap::CAP_A_CALIBRATION)
    .unwrap();
    let mut vio = Vio::<f32>::with_backend(
        config,
        calibration,
        frontend::flow::FrontendOptions {
            threads: 1,
            ..Default::default()
        },
        Backend::Gpu,
    )
    .unwrap();
    for tick in 0..400 {
        vio.push_imu(tick * 5_000_000, [0.0; 3], [0.0, 0.0, 9.81])
            .unwrap();
    }
    let mut one_wait = 0;
    for frame in 0..12usize {
        let images: Vec<Vec<u8>> = (0..4)
            .map(|camera| {
                (0..640 * 360)
                    .map(|pixel| {
                        let x = (pixel % 640 + frame + camera * 2) as u32;
                        let y = (pixel / 640) as u32;
                        let value =
                            (x / 3).wrapping_mul(374_761_393) ^ (y / 3).wrapping_mul(668_265_263);
                        (value.wrapping_mul(1_274_126_177) >> 24) as u8
                    })
                    .collect()
            })
            .collect();
        let views: Vec<ImageView<'_>> = images
            .iter()
            .map(|data| ImageView {
                data,
                width: 640,
                height: 360,
                stride: 640,
            })
            .collect();
        vio.track((frame as i64 + 1) * 50_000_000, &views).unwrap();
        let flow = vio.frontend_timings().flow;
        assert!(
            frame > 0 || !flow.gpu_one_wait,
            "the first frameset has no temporal pass"
        );
        one_wait += usize::from(flow.gpu_one_wait);
    }
    one_wait
}

/// With the key on, a RoboCap rig takes the one-wait path once tracking starts.
#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires a GPU; run explicitly on the RTX validation host"]
fn gpu_kb4_rig_takes_one_wait() {
    assert!(
        kb4_rig_one_wait_framesets(true) > 0,
        "KB4 one-wait never ran"
    );
}

/// With `optical_flow_gpu_one_wait_any_model` explicitly disabled, a RoboCap
/// rig keeps the host stereo guesses instead of taking the one-wait stage.
#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires a GPU; run explicitly on the RTX validation host"]
fn gpu_kb4_rig_skips_one_wait_when_disabled() {
    assert_eq!(
        kb4_rig_one_wait_framesets(false),
        0,
        "KB4 took one-wait when disabled"
    );
}

#[cfg(feature = "backend")]
fn run_stalled_backend(
    mode: crate::config::BackendMode,
    queued: usize,
) -> (Vio<f32>, crate::backend::LoopCounts) {
    use std::collections::BTreeMap;

    use crate::estimator::{KeyframeImages, KeyframeStamp, MapStamp};
    use crate::lie::Se3;

    let mut config: config::VioConfig = config::VioConfig::from_json_str(MSDMI_CONFIG).unwrap();
    config.backend_enabled = true;
    config.backend_mode = mode;
    config.backend_loop_closing.enabled = true;
    assert_eq!(config.backend_realtime_max_queued_queries.get(), 4);
    let calibration: calib::Calibration<f64> =
        calib::Calibration::from_json_str(MSDMI_CALIB).unwrap();
    let mut vio: Vio<f32> = Vio::new(
        config,
        calibration,
        frontend::flow::FrontendOptions {
            threads: 1,
            ..frontend::flow::FrontendOptions::default()
        },
    )
    .unwrap();

    let stall_handle = vio.map_runner.as_ref().unwrap().stall_handle_for_test();
    {
        let _stall = stall_handle.stall();
        for i in 1..=(queued as i64) {
            let t_ns = i * 1_000_000_000;
            let images = KeyframeImages::from_u16_images(&[
                kornia_image::Image::from_size_val([16, 16].into(), 128u16).unwrap(),
                kornia_image::Image::from_size_val([16, 16].into(), 128u16).unwrap(),
            ]);
            vio.keyframe_images.insert(t_ns, images);
            let mut keyframe_poses = BTreeMap::new();
            keyframe_poses.insert(t_ns, Se3::identity());
            let stamp = MapStamp::Keyframe(Box::new(KeyframeStamp {
                t_ns,
                keyframe_poses,
                landmarks: Vec::new(),
                keypoints: vec![Vec::new(), Vec::new()],
                images: None,
            }));
            vio.submit_map_stamp(stamp);
        }
    }
    vio.flush_backend();
    let counts = vio
        .read_map(|map_backend| {
            let loops = map_backend.loop_closing().unwrap();
            assert_eq!(loops.held_images(), 0);
            loops.counts()
        })
        .unwrap();
    (vio, counts)
}

/// Regression test for #1024: a stalled Offline worker with more than
/// `backend_realtime_max_queued_queries` (default 4) queued keyframe stamps
/// must not lose any keyframe images (`images_stripped == 0`, `without_images == 0`).
#[cfg(feature = "backend")]
#[test]
fn a_stalled_offline_worker_loses_no_keyframe_images() {
    let queued: usize = 10; // strictly > 4 (query_cap) and <= OFFLINE_QUEUE_BOUND (32)
    let (vio, counts) = run_stalled_backend(crate::config::BackendMode::Offline, queued);
    assert_eq!(
        counts.images_stripped, 0,
        "Offline mode must never strip keyframe images: {counts:?}"
    );
    assert_eq!(
        counts.without_images, 0,
        "Offline mode must never run a query without images: {counts:?}"
    );
    assert_eq!(
        counts.indexed, queued as u64,
        "every Offline keyframe must be indexed: {counts:?}"
    );
    assert_eq!(vio.offline_unexpected_without_images(), 0);
}

/// Companion check: Realtime mode keeps `ImageSlots` capped at
/// `backend_realtime_max_queued_queries` so an unbounded Realtime queue bounds RAM.
#[cfg(feature = "backend")]
#[test]
fn a_stalled_realtime_worker_still_evicts_images_past_query_cap() {
    let queued: usize = 10;
    let (_vio, counts) = run_stalled_backend(crate::config::BackendMode::Realtime, queued);
    assert_eq!(
        counts.images_stripped,
        (queued - 4) as u64,
        "Realtime mode must still strip queued images past query_cap: {counts:?}"
    );
}

/// Inertial-bootstrap keyframes replayed before the bootstrap commit timestamp
/// intentionally carry no images and must not trigger `offline_unexpected_without_images`;
/// post-bootstrap keyframes without images must.
#[cfg(feature = "backend")]
#[test]
fn offline_unexpected_without_images_excludes_bootstrap_replay_only() {
    use std::collections::BTreeMap;

    use crate::config::BackendMode;
    use crate::estimator::{KeyframeStamp, MapStamp};
    use crate::lie::Se3;

    let mut config: config::VioConfig = config::VioConfig::from_json_str(MSDMI_CONFIG).unwrap();
    config.backend_enabled = true;
    config.backend_mode = BackendMode::Offline;
    config.backend_loop_closing.enabled = true;
    let calibration: calib::Calibration<f64> =
        calib::Calibration::from_json_str(MSDMI_CALIB).unwrap();
    let mut vio: Vio<f32> = Vio::new(
        config,
        calibration,
        frontend::flow::FrontendOptions {
            threads: 1,
            ..frontend::flow::FrontendOptions::default()
        },
    )
    .unwrap();

    let commit_t_ns: i64 = 5_000_000_000;
    vio.bootstrap_unimaged_before_t_ns = Some(commit_t_ns);
    let submit_unimaged = |vio: &mut Vio<f32>, t_ns: i64| {
        let mut keyframe_poses = BTreeMap::new();
        keyframe_poses.insert(t_ns, Se3::identity());
        vio.submit_map_stamp(MapStamp::Keyframe(Box::new(KeyframeStamp {
            t_ns,
            keyframe_poses,
            landmarks: Vec::new(),
            keypoints: vec![Vec::new(), Vec::new()],
            images: None,
        })));
    };
    submit_unimaged(&mut vio, 1_000_000_000);
    submit_unimaged(&mut vio, 2_000_000_000);
    vio.flush_backend();
    assert_eq!(vio.offline_unexpected_without_images(), 0);

    // A post-bootstrap keyframe without images is unexpected.
    submit_unimaged(&mut vio, commit_t_ns);
    vio.flush_backend();
    assert_eq!(vio.offline_unexpected_without_images(), 1);
}

#[test]
fn camera_offset_only_fills_a_missing_mono_translation() {
    let config = config::VioConfig::from_json_str(r#"{"value0":{"config.vio_mono_camera_offset_m":[0.07,0.05,0.005],"config.vio_bootstrap":"inertial"}}"#).unwrap();
    let mut calib = calib::Calibration::<f64>::from_json_str(MSDMI_CALIB).unwrap();
    let build = |calib| {
        let vio: Vio<f32> = Vio::new(
            config.clone(),
            calib,
            frontend::flow::FrontendOptions {
                threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        vio.inputs.calibration.t_i_c[0].translation
    };
    calib.t_i_c[0].translation.fill(0.);
    assert_eq!(build(calib.clone()), nalgebra::Vector3::zeros());
    calib.t_i_c.truncate(1);
    calib.resolution.truncate(1);
    calib.intrinsics.truncate(1);
    calib.readout_s.truncate(1);
    assert_eq!(
        build(calib.clone()),
        nalgebra::Vector3::new(0.07, 0.05, 0.005)
    );
    calib.t_i_c[0].translation.x = -0.02;
    assert_eq!(build(calib), nalgebra::Vector3::new(-0.02, 0., 0.));
}
