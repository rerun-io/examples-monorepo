//! Self-contained whole-pipeline and retry tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use kornia_staging_algebra::Scalar;
use std::path::PathBuf;

use slam_rs::config::VioConfig;
use slam_rs::estimator::FrameUpdateOutcome;
use slam_rs::frontend::flow::{FrontendError, FrontendOptions};
use slam_rs::{Backend, ImageView, Vio, VioError, VioResult, VioStatus};

mod common;
use common::{IMU, Pgm};
use std::sync::LazyLock;

static TIMESTAMPS: LazyLock<Vec<i64>> = LazyLock::new(|| {
    include_str!("../../../../kornia-staging/fixtures/frames/timestamps.txt")
        .lines()
        .map(|line| line.parse().unwrap())
        .collect()
});

/// Framesets `tests/fixtures/flow/frames/` carries.
const COMMITTED_FRAMESETS: usize = 3;

/// Side of the square frame the wrong-size probe offers; the rig's is 960.
const CROPPED_SIDE: usize = 64;

/// The last of them, `TIMESTAMPS[2]`.
const LAST_COMMITTED_T_NS: i64 = 37_012_000;

/// How far the IMU is pushed for the committed run: one frameset interval past
/// [`LAST_COMMITTED_T_NS`].
///
/// It has to reach *past* the last frameset. closes the last
/// preintegration by re-stamping the first sample after the frameset, so a
/// queue that stops on the frameset leaves the interval short and `track`
/// reports `NeedMoreImu` for it.
const COMMITTED_IMU_HORIZON_NS: i64 = 40_000_000;

/// The pipeline both tests drive: the fixture's config and calibration, one
/// frontend thread so the reduction shape is fixed (D31), and the back end off:
/// the window is the subject, and the back end's step timers are wall clocks
/// the fingerprint would hash.
fn pipeline<S: Scalar>() -> Vio<S> {
    Vio::new(
        common::config().with_backend(None),
        common::calibration(),
        FrontendOptions {
            threads: 1,
            ..FrontendOptions::default()
        },
    )
    .unwrap()
}

/// A config field that counts cannot be negative, and the refusal is the same
/// on both backends because it happens before either one is looked at.
///
/// The GPU arm sizes its device buffers with `optical_flow_levels as usize + 1`
/// and `optical_flow_max_iterations as usize`, so it used to cast `-1` — a
/// debug-build panic, and in release a wrap to `usize::MAX` that asked the
/// device for a pyramid it cannot hold and reported *that* instead of the
/// frontend's own `NegativeConfig`. The CPU arm validated first. The check is
/// ahead of the branch now, so both arms refuse the same field with the same
/// value, and no device is constructed for a config no backend can run.
#[test]
fn a_negative_config_count_is_refused_on_both_lanes_before_any_cast() {
    let options = || FrontendOptions {
        threads: 1,
        ..FrontendOptions::default()
    };
    for field in ["optical_flow_levels", "optical_flow_max_iterations"] {
        for backend in [Backend::Cpu, Backend::Gpu] {
            let mut config: VioConfig = common::config();
            match field {
                "optical_flow_levels" => config.optical_flow_levels = -1,
                _ => config.optical_flow_max_iterations = -1,
            }
            let refused: VioError =
                Vio::<f32>::with_backend(config, common::calibration(), options(), backend)
                    .unwrap_err();
            assert_eq!(
                refused,
                VioError::Frontend(FrontendError::NegativeConfig { field, value: -1 }),
                "{backend:?} refused {field} = -1 as {refused}"
            );
        }
    }
}

/// A read PGM as the byte view `Vio::track` takes.
fn view(pgm: &Pgm) -> ImageView<'_> {
    ImageView {
        width: pgm.width,
        height: pgm.height,
        stride: pgm.width,
        data: &pgm.pixels,
    }
}

/// The three committed framesets, and the IMU that covers them.
///
/// The whole pipeline needs real pixels: `Vio::track` runs the KLT before the
/// estimator sees anything, and a constant frame detects no corners. Three is
/// what `tests/fixtures/flow/frames/` carries, so this cannot reach
/// `opt_started` (five states). The schedule test extends the input by holding the last image.
fn drive_the_committed_framesets<S: Scalar>(vio: &mut Vio<S>) -> Vec<VioResult> {
    let directory: PathBuf = common::shared_frames();
    let cameras: usize = common::calibration().t_i_c.len();
    let framesets: usize = common::available_framesets(&directory, cameras, COMMITTED_FRAMESETS);
    assert_eq!(framesets, COMMITTED_FRAMESETS, "{}", directory.display());

    for row in IMU
        .iter()
        .take_while(|row| row.t_ns <= COMMITTED_IMU_HORIZON_NS)
    {
        vio.push_imu(row.t_ns, row.gyro, row.accel).unwrap();
    }
    TIMESTAMPS
        .iter()
        .take(framesets)
        .enumerate()
        .map(|(frame, flow)| {
            let rasters: Vec<Pgm> = (0..cameras)
                .map(|camera| common::read_pgm(&directory, frame, camera))
                .collect();
            let views: Vec<ImageView<'_>> = rasters.iter().map(view).collect();
            vio.track(*flow, &views).unwrap()
        })
        .collect()
}

/// The frontend and the estimator are wired together, and a repeat run is
/// bit-identical (D17).
///
/// In the default lane: three framesets of 960x960 KLT twice over is 0.31 s
/// with the optimized test profile (`Cargo.toml`), where it was 14 s of the
/// suite's 15 s budget unoptimized, which is why it used to be `#[ignore]`d.
#[test]
fn the_whole_pipeline_tracks_and_repeats_bit_identically() {
    check_pipeline::<f32>();
    check_pipeline::<f64>();
}

fn check_pipeline<S: Scalar>() {
    let mut vio: Vio<S> = pipeline();
    let results: Vec<VioResult> = drive_the_committed_framesets(&mut vio);

    assert_eq!(
        results.iter().map(|r| r.status).collect::<Vec<VioStatus>>(),
        vec![VioStatus::Tracking; COMMITTED_FRAMESETS]
    );
    assert_eq!(
        results.iter().map(|r| r.t_ns).collect::<Vec<i64>>(),
        TIMESTAMPS[..COMMITTED_FRAMESETS].to_vec()
    );
    let estimator = vio.estimator();
    assert_eq!(estimator.snapshot().states.len(), COMMITTED_FRAMESETS);
    assert_eq!(estimator.last_state_t_ns(), LAST_COMMITTED_T_NS);
    // The first frameset is always a keyframe
    // and three framesets cannot reach `opt_started`.
    let Some(stats) = vio.last_stats() else {
        panic!("three framesets measured, so the last one left stats");
    };
    assert_eq!(stats.kf_ids, vec![0]);
    assert!(!stats.opt_started);
    assert!(stats.num_landmarks > 0);

    assert_eq!(
        drive_the_committed_framesets(&mut pipeline::<S>()),
        results,
        "a repeat run is not bit-identical"
    );
}

/// `reset` and `warm_up` leave nothing behind: the next run is bit-identical to a new pipeline's.
#[test]
fn a_reset_or_warmed_up_pipeline_tracks_like_a_new_one() {
    let fresh: Vec<VioResult> = drive_the_committed_framesets(&mut pipeline::<f32>());

    let mut vio: Vio<f32> = pipeline();
    drive_the_committed_framesets(&mut vio);
    vio.reset().unwrap();
    assert_eq!(
        drive_the_committed_framesets(&mut vio),
        fresh,
        "after reset"
    );

    let mut vio: Vio<f32> = pipeline();
    vio.warm_up().unwrap();
    assert_eq!(
        drive_the_committed_framesets(&mut vio),
        fresh,
        "after warm_up"
    );
}

#[test]
fn frontend_lag_returns_estimates_one_call_late() {
    let mut config = common::config();
    config.port_frontend_lag = true;
    let mut vio = Vio::<f32>::new(
        config,
        common::calibration(),
        FrontendOptions {
            threads: 1,
            ..FrontendOptions::default()
        },
    )
    .unwrap();
    assert_eq!(vio.pending_t_ns(), None);
    let results = drive_the_committed_framesets(&mut vio);
    assert_eq!(vio.pending_t_ns(), Some(TIMESTAMPS[2]));
    assert_ne!(results[0].status, VioStatus::Tracking);
    assert_eq!(results[1].status, VioStatus::Tracking);
    assert_eq!(results[1].t_ns, TIMESTAMPS[0]);
    assert_eq!(results[2].t_ns, TIMESTAMPS[1]);
    assert_eq!(vio.estimator().last_state_t_ns(), TIMESTAMPS[1]);
    assert_eq!(results[0].status, VioStatus::Buffered);
    let last = vio.flush().unwrap().unwrap();
    assert_eq!(last.status, VioStatus::Tracking);
    assert_eq!(last.t_ns, TIMESTAMPS[2]);
    assert_eq!(vio.estimator().last_state_t_ns(), TIMESTAMPS[2]);
    assert_eq!(vio.pending_t_ns(), None);
    assert_eq!(vio.flush().unwrap(), None);
}

#[test]
fn frontend_lag_retries_and_thread_counts_preserve_order_and_results() {
    fn run<S: Scalar>(threads: usize, retry: bool) -> Vec<VioResult> {
        let mut config = common::config();
        config.port_frontend_lag = true;
        config.port_frame_update_max_iterations = 5;
        let mut vio = Vio::<S>::new(
            config,
            common::calibration(),
            FrontendOptions {
                threads,
                ..FrontendOptions::default()
            },
        )
        .unwrap();
        assert_eq!(vio.pending_t_ns(), None);
        assert_eq!(vio.flush().unwrap(), None);
        let directory = common::shared_frames();
        let mut cursor = 0;
        let mut results = Vec::new();
        for (index, &t_ns) in TIMESTAMPS.iter().enumerate() {
            let rasters: Vec<_> = (0..2)
                .map(|camera| common::read_pgm(&directory, index.min(2), camera))
                .collect();
            let views: Vec<_> = rasters.iter().map(view).collect();
            if retry {
                let count = vio.frontend().frame_counter();
                let previous = vio.estimator().last_state_t_ns();
                assert_eq!(
                    vio.track(t_ns, &views).unwrap().status,
                    VioStatus::NeedMoreImu
                );
                assert_eq!(vio.frontend().frame_counter(), count);
                assert_eq!(vio.estimator().last_state_t_ns(), previous);
                let bad = [ImageView {
                    width: 64,
                    height: 64,
                    stride: 64,
                    data: &[0; 4096],
                }; 2];
                assert!(vio.track(t_ns, &bad).is_err());
                assert_eq!(vio.frontend().frame_counter(), count);
            }
            while cursor < IMU.len() {
                let row = &IMU[cursor];
                vio.push_imu(row.t_ns, row.gyro, row.accel).unwrap();
                cursor += 1;
                if row.t_ns > t_ns {
                    break;
                }
            }
            let result = vio.track(t_ns, &views).unwrap();
            if index == 0 {
                assert_eq!(result.status, VioStatus::Buffered);
                assert!(vio.last_stats().is_none());
            } else {
                assert_eq!(result.status, VioStatus::Tracking);
                assert_eq!(result.t_ns, TIMESTAMPS[index - 1]);
                assert_eq!(vio.last_stats().unwrap().t_ns, result.t_ns);
                results.push(result);
            }
        }
        results.push(vio.flush().unwrap().unwrap());
        assert_eq!(vio.pending_t_ns(), None);
        assert_eq!(vio.flush().unwrap(), None);
        assert_eq!(
            results.iter().map(|result| result.t_ns).collect::<Vec<_>>(),
            *TIMESTAMPS
        );
        results
    }
    assert_eq!(run::<f32>(1, false), run::<f32>(4, true));
    assert_eq!(run::<f64>(1, false), run::<f64>(4, true));
}

/// Every field of the pipeline as one number.
///
/// `Vio` formats every field in `Debug`, so this reads all of them — the frontend's pyramids,
/// clock, counter, cells and keypoints, both IMU buffers and their popped
/// samples, the published state and depth guess, the whole estimator window.
/// 85 MB of text, so it is hashed rather than kept.
///
/// The fields that cannot be compared across runs are the three wall-clock
/// blocks, which their own docs call wall-clock: each is replaced by a fixed
/// string, and each replacement is asserted to have found exactly the one block
/// that this pipeline's state says is there — so a renamed, removed or repeated
/// block fails the test instead of quietly leaving a clock in the hash.
fn fingerprint(vio: &Vio<f32>) -> u64 {
    use std::hash::{Hash, Hasher};

    let mut text: String = format!("{vio:?}");
    // Every wall-clock block comes out: they are measurements of this run's own
    // speed and differ run to run by design, where the fingerprint is what must
    // not. `FlowTimings` appears in the frontend and inside `FrontendTimings`;
    // remove both inner copies before the outer block. `StageTimings` is the estimator's
    // six on the last measured frame, so it is in the text exactly when a frame
    // has been measured and not at all on a pipeline that has refused every one.
    // Each holds integers only, so its first `}` closes it.
    let blocks: [(&str, usize); 3] = [
        ("FlowTimings {", 2),
        ("FrontendTimings {", 1),
        ("StageTimings {", usize::from(vio.last_stats().is_some())),
    ];
    for (marker, wanted) in blocks {
        let found: usize = text.matches(marker).count();
        assert_eq!(
            found, wanted,
            "`{marker}` is in the Debug output {found} times, not {wanted}: \
             the fingerprint either hashes a wall clock or no longer covers one"
        );
        for _ in 0..wanted {
            let start: usize = text.find(marker).unwrap();
            let length: usize = text[start..].find('}').unwrap_or_else(|| {
                panic!("`{marker}` is never closed in the Debug output, so its wall clock cannot be cut out")
            }) + 1;
            text.replace_range(start..start + length, "<wall clock>");
        }
    }
    let mut hasher: std::collections::hash_map::DefaultHasher = Default::default();
    text.hash(&mut hasher);
    hasher.finish()
}

/// The fixture's IMU rows up to and including `horizon`, from `next`; returns
/// where it stopped.
fn push_imu_through(vio: &mut Vio<f32>, next: usize, horizon: i64) -> usize {
    let mut index: usize = next;
    while index < IMU.len() && IMU[index].t_ns <= horizon {
        let row = &IMU[index];
        vio.push_imu(row.t_ns, row.gyro, row.accel).unwrap();
        index += 1;
    }
    index
}

/// A frameset that is not the size the calibration gives its cameras is refused
/// **before** anything moves, so the corrected frameset behind it takes the
/// trajectory it would have taken on its own.
///
/// The frontend checks the size itself and undoes its own passes, but by the
/// time it looks, `track` has already spent the frontend's preintegration on the
/// interval ( eats the buffer to seed the
/// KLT), and that cannot be spent again: the retry then predicts from a shorter
/// interval and the run parts from a clean one by ~6e-8 m within a few
/// framesets. The first frameset cannot show it — there is no state to predict
/// from yet — so the probe is made against all three, initialized or not.
#[test]
fn a_wrong_size_frameset_is_refused_without_moving_the_pipeline() {
    let directory: PathBuf = common::shared_frames();
    let cameras: usize = common::calibration().t_i_c.len();
    let rasters: Vec<Vec<Pgm>> = (0..COMMITTED_FRAMESETS)
        .map(|frame| {
            (0..cameras)
                .map(|camera| common::read_pgm(&directory, frame, camera))
                .collect()
        })
        .collect();

    // Nothing is ever refused: the reference run.
    let mut clean: Vio<f32> = pipeline();
    push_imu_through(&mut clean, 0, COMMITTED_IMU_HORIZON_NS);
    let wanted: Vec<VioResult> = rasters
        .iter()
        .enumerate()
        .map(|(frame, raster)| {
            let views: Vec<ImageView<'_>> = raster.iter().map(view).collect();
            clean.track(TIMESTAMPS[frame], &views).unwrap()
        })
        .collect();

    // A cropped frameset is offered before each of them, and corrected.
    let cropped: Vec<u8> = vec![0; CROPPED_SIDE * CROPPED_SIDE];
    let wrong: Vec<ImageView<'_>> = (0..cameras)
        .map(|_| ImageView {
            width: CROPPED_SIDE,
            height: CROPPED_SIDE,
            stride: CROPPED_SIDE,
            data: &cropped,
        })
        .collect();
    let mut probed: Vio<f32> = pipeline();
    push_imu_through(&mut probed, 0, COMMITTED_IMU_HORIZON_NS);
    let mut got: Vec<VioResult> = Vec::new();
    for (frame, raster) in rasters.iter().enumerate() {
        let t_ns: i64 = TIMESTAMPS[frame];

        let before: u64 = fingerprint(&probed);
        let refused: VioError = probed.track(t_ns, &wrong).unwrap_err();
        assert!(
            matches!(
                refused,
                VioError::Frontend(FrontendError::FrameSizeMismatch { .. })
            ),
            "frame {frame}: the cropped frameset was refused as {refused}, not for its size"
        );
        assert_eq!(
            fingerprint(&probed),
            before,
            "frame {frame}: the refused frameset moved the pipeline"
        );

        let views: Vec<ImageView<'_>> = raster.iter().map(view).collect();
        got.push(probed.track(t_ns, &views).unwrap());
    }

    assert_eq!(got, wanted, "the corrected run took a different trajectory");
    assert_eq!(
        fingerprint(&probed),
        fingerprint(&clean),
        "the two runs agree on the poses but not on the rest of the pipeline"
    );
}

/// A frameset the IMU does not yet cover leaves the **whole** pipeline
/// untouched, so pushing the samples and tracking the same frameset again gives
/// what a run that had them all along gives (D17: no arrival order may reach
/// the trajectory).
///
/// This is the property `VioStatus::NeedMoreImu` promises and the one the
/// frontend threatens: `track` runs the KLT before the estimator sees anything,
/// and the KLT swaps the pyramids, advances `t_ns` and the frame counter and
/// eats the frontend's own IMU buffer. A coverage test placed after all that
/// would make the retry track the frameset against itself, and the second and
/// third framesets below — refused *after* initialization — would each lose a
/// preintegration interval as well.
#[test]
fn a_refused_frameset_is_retried_bit_identically() {
    let directory: PathBuf = common::shared_frames();
    let cameras: usize = common::calibration().t_i_c.len();
    let rasters: Vec<Vec<Pgm>> = (0..COMMITTED_FRAMESETS)
        .map(|frame| {
            (0..cameras)
                .map(|camera| common::read_pgm(&directory, frame, camera))
                .collect()
        })
        .collect();

    // The IMU arrives first: the reference run.
    let mut ahead: Vio<f32> = pipeline();
    push_imu_through(&mut ahead, 0, COMMITTED_IMU_HORIZON_NS);
    let wanted: Vec<VioResult> = rasters
        .iter()
        .enumerate()
        .map(|(frame, raster)| {
            let views: Vec<ImageView<'_>> = raster.iter().map(view).collect();
            ahead.track(TIMESTAMPS[frame], &views).unwrap()
        })
        .collect();

    // Every frameset arrives before the samples that cover it, is refused, and
    // is tracked again once they land.
    let mut behind: Vio<f32> = pipeline();
    let mut next: usize = 0;
    let mut got: Vec<VioResult> = Vec::new();
    for (frame, raster) in rasters.iter().enumerate() {
        let t_ns: i64 = TIMESTAMPS[frame];
        let views: Vec<ImageView<'_>> = raster.iter().map(view).collect();

        let before: u64 = fingerprint(&behind);
        let refused: VioResult = behind.track(t_ns, &views).unwrap();
        assert_eq!(
            refused.status,
            VioStatus::NeedMoreImu,
            "frame {frame} was not refused, so the retry it is asked to model never happens"
        );
        assert_eq!(
            fingerprint(&behind),
            before,
            "frame {frame}: the refused frameset moved the pipeline"
        );

        // Up to the next frameset: past this one, so can close its
        // preintegration, and not past the next, so the next is refused too.
        // The last horizon is the reference run's, so both runs end holding the
        // same samples.
        let horizon: i64 = if frame + 1 < COMMITTED_FRAMESETS {
            TIMESTAMPS[frame + 1]
        } else {
            COMMITTED_IMU_HORIZON_NS
        };
        next = push_imu_through(&mut behind, next, horizon);
        got.push(behind.track(t_ns, &views).unwrap());
    }

    assert_eq!(got, wanted, "the retried run took a different trajectory");
    assert_eq!(
        fingerprint(&behind),
        fingerprint(&ahead),
        "the two runs agree on the poses but not on the rest of the pipeline"
    );
}

#[test]
fn the_frame_update_lane_is_deterministic_and_takes_its_branch() {
    fn drive<S: Scalar>() -> Vec<(VioResult, FrameUpdateOutcome, bool, usize)> {
        let mut config = common::config();
        config.port_frame_update_max_iterations = 5;
        let mut vio =
            Vio::<S>::new(config, common::calibration(), FrontendOptions::default()).unwrap();
        for row in IMU.iter() {
            vio.push_imu(row.t_ns, row.gyro, row.accel).unwrap();
        }
        let directory = common::shared_frames();
        let mut output = Vec::new();
        let mut optimized = false;
        for (index, &time) in TIMESTAMPS.iter().enumerate() {
            // Only three raster framesets are shipped. Hold the final image for
            // the remaining timestamps to exercise scheduling beyond warmup.
            // This is a schedule probe, not an accuracy measurement.
            let rasters: Vec<_> = (0..2)
                .map(|camera| common::read_pgm(&directory, index.min(2), camera))
                .collect();
            let views: Vec<_> = rasters.iter().map(view).collect();
            let result = vio.track(time, &views).unwrap();
            assert_eq!(result.status, VioStatus::Tracking);
            let stats = vio.last_stats().unwrap();
            if !optimized || stats.took_keyframe {
                assert_eq!(stats.frame_update, FrameUpdateOutcome::NotAttempted);
            } else {
                assert_eq!(stats.frame_update, FrameUpdateOutcome::Taken);
                assert!(stats.lm.len() <= 6);
            }
            optimized = stats.opt_started;
            output.push((
                result,
                stats.frame_update,
                stats.took_keyframe,
                stats.lm.len(),
            ));
        }
        assert!(output.iter().any(|row| row.1 == FrameUpdateOutcome::Taken));
        output
    }
    assert_eq!(drive::<f32>(), drive::<f32>());
    assert_eq!(drive::<f64>(), drive::<f64>());
}

/// Keypoints `camera` holds on the last frameset, as pixel positions.
fn keypoint_positions<S: Scalar>(vio: &Vio<S>, camera: usize) -> Vec<(f32, f32)> {
    let keypoints = &vio.frontend().frame().cameras[camera];
    (0..keypoints.len())
        .map(|index| {
            let translation = keypoints.transform(index).translation;
            (translation[0], translation[1])
        })
        .collect()
}

/// A per-frame mask keeps every keypoint, new or tracked, out of the cells it
/// covers, and only there; given at a quarter of the image's resolution, it is
/// read through its scale. Masks of `None` change nothing, bit for bit.
#[test]
fn frame_masks_keep_keypoints_out_of_masked_cells() {
    let calibration = common::calibration();
    let cameras: usize = calibration.t_i_c.len();
    let [width, height] = calibration.resolution[0];
    let (width, height) = (width as usize, height as usize);
    // Camera 0's left half, at a quarter of its resolution.
    let (mask_width, mask_height) = (width / 4, height / 4);
    let left_half: Vec<u8> = (0..mask_width * mask_height)
        .map(|index| u8::from(index % mask_width < mask_width / 2))
        .collect();

    let mut unmasked: Vio<f32> = pipeline();
    drive_the_committed_framesets(&mut unmasked);
    let left = |points: &[(f32, f32)]| {
        points
            .iter()
            .filter(|(x, _)| (*x as usize) < width / 2)
            .count()
    };
    assert!(
        left(&keypoint_positions(&unmasked, 0)) > 0,
        "the fixture has corners on the left"
    );

    let mut masked: Vio<f32> = pipeline();
    let mut masks: Vec<Option<slam_rs::frontend::masks::PixelMask<'_>>> = vec![None; cameras];
    masks[0] = Some(slam_rs::frontend::masks::PixelMask {
        width: mask_width,
        height: mask_height,
        data: &left_half,
    });
    masked.set_frame_masks(&masks).unwrap();
    drive_the_committed_framesets(&mut masked);
    let grid = masked.frontend().detection_grid(0);
    // The last cell column that touches the masked half is the one holding x = width / 2 - 1.
    let masked_until: f32 =
        (grid.x_start + (((width / 2 - 1) - grid.x_start) / grid.cell + 1) * grid.cell) as f32;
    let positions = keypoint_positions(&masked, 0);
    assert!(!positions.is_empty());
    assert!(
        positions.iter().all(|(x, _)| *x >= masked_until),
        "{positions:?}"
    );
    // The unmasked camera is free to differ (the rig's estimator sees fewer
    // stereo matches), but it still tracks.
    assert!(!keypoint_positions(&masked, 1).is_empty());

    let mut cleared: Vio<f32> = pipeline();
    cleared.set_frame_masks(&vec![None; cameras]).unwrap();
    drive_the_committed_framesets(&mut cleared);
    assert_eq!(fingerprint(&cleared), fingerprint(&unmasked));
}

#[test]
fn a_malformed_frame_mask_is_refused_without_change() {
    let mut vio: Vio<f32> = pipeline();
    let cameras: usize = common::calibration().t_i_c.len();
    let short = [0u8; 10];
    let mut masks: Vec<Option<slam_rs::frontend::masks::PixelMask<'_>>> = vec![None; cameras];
    masks[1] = Some(slam_rs::frontend::masks::PixelMask {
        width: 4,
        height: 4,
        data: &short,
    });
    assert_eq!(
        vio.set_frame_masks(&masks).unwrap_err(),
        VioError::FrameMask {
            camera: 1,
            width: 4,
            height: 4,
            len: 10
        }
    );
    assert_eq!(
        vio.set_frame_masks(&masks[..1]).unwrap_err(),
        VioError::CameraCountMismatch {
            expected: cameras,
            actual: 1
        }
    );
}

#[test]
fn a_frame_mask_whose_size_overflows_is_refused_without_change() {
    let mut vio: Vio<f32> = pipeline();
    let cameras: usize = common::calibration().t_i_c.len();
    let short = [0u8; 10];
    let mut masks: Vec<Option<slam_rs::frontend::masks::PixelMask<'_>>> = vec![None; cameras];
    masks[0] = Some(slam_rs::frontend::masks::PixelMask {
        width: usize::MAX / 2 + 1,
        height: 2,
        data: &short,
    });
    assert_eq!(
        vio.set_frame_masks(&masks).unwrap_err(),
        VioError::FrameMask {
            camera: 0,
            width: usize::MAX / 2 + 1,
            height: 2,
            len: 10
        }
    );
}
