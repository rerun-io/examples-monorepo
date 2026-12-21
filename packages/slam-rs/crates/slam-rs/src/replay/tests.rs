#![allow(clippy::unwrap_used)]

use super::*;

#[test]
fn drift_summary_matches_the_closed_form() {
    // Out to x = 0.3 m and back to 0.1 m over 60 s while the yaw turns 0 -> 90 deg.
    let yaw90 = std::f64::consts::FRAC_1_SQRT_2;
    let mut stats = DriftStats::default();
    for (i, (x, qz, qw)) in [(0.0, 0.0, 1.0), (0.3, yaw90, yaw90), (0.1, yaw90, yaw90)]
        .into_iter()
        .enumerate()
    {
        stats.push(i as i64 * 30_000_000_000, &[x, 0.0, 0.0, 0.0, 0.0, qz, qw]);
    }
    let s = stats.summary();
    assert!((s.duration_s - 60.0).abs() < 1e-12);
    assert!((s.endpoint_drift_m - 0.1).abs() < 1e-12);
    assert!((s.drift_m_per_min - 0.1).abs() < 1e-12);
    assert!((s.max_excursion_m - 0.3).abs() < 1e-12);
    // Population std of {0, 0.3, 0.1} around their mean 0.1333 m.
    assert!(
        (s.position_std_m - 0.124_721_9).abs() < 1e-6,
        "{}",
        s.position_std_m
    );
    assert!((s.yaw_drift_deg - 90.0).abs() < 1e-9);
    assert_eq!(DriftStats::default().summary(), DriftSummary::default());
}

#[test]
fn percentile_uses_the_nearest_rank_and_keeps_empty_reports_unscored() {
    assert_eq!(percentile(&[2.0, 3.0, 9.0, 20.0], 0.5), 9.0);
    assert_eq!(percentile(&[2.0, 3.0, 9.0, 20.0], 0.95), 20.0);
    assert!(percentile(&[], 0.5).is_nan());
}

#[test]
fn imu_feed_includes_one_sample_after_the_frame_without_repeating_it() -> Result<(), ()> {
    let samples = [10, 20, 30, 40];
    let mut cursor = 0;
    let mut fed = Vec::new();
    feed_imu_through(
        &samples,
        &mut cursor,
        20,
        |&t| t,
        |&t| {
            fed.push(t);
            Ok::<(), ()>(())
        },
    )?;
    assert_eq!(fed, [10, 20, 30]);
    feed_imu_through(
        &samples,
        &mut cursor,
        40,
        |&t| t,
        |&t| {
            fed.push(t);
            Ok::<(), ()>(())
        },
    )?;
    assert_eq!(fed, [10, 20, 30, 40]);
    Ok(())
}

#[test]
fn imu_lines_parse_and_comments_are_skipped() {
    let rows =
        parse_imu("#t_ns,gx,gy,gz,ax,ay,az\n10,0.1,0.2,0.3,1,2,9.8\n\n20,0,0,0,0,0,9.81\n")
            .unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].t_ns, 10);
    assert_eq!(rows[0].gyro, [0.1, 0.2, 0.3]);
    assert_eq!(rows[1].accel, [0.0, 0.0, 9.81]);
    assert!(parse_imu("10,0.1,0.2\n").is_err());
}

#[test]
fn streamed_hint_keeps_its_storage_and_survives_ring_wrap() {
    let mut source = StreamSource::new(std::io::Cursor::new((0u8..32).collect::<Vec<_>>()), 4);
    let (_, hint) = source.pair(0, true).unwrap();
    let hint = hint.unwrap().clone();
    let (current, _) = source.pair(1, true).unwrap();
    assert_eq!(current.as_ptr(), hint.as_ptr());
    let (later, _) = source.pair(5, false).unwrap();
    assert_eq!(&later[..], &[20, 21, 22, 23]);
    assert_eq!(&hint[..], &[4, 5, 6, 7]);
}

#[test]
fn stream_pixels_come_in_order_with_lookahead_and_skips() {
    let data: Vec<u8> = (0u8..5).flat_map(|i| [i, i]).collect();
    let mut source = PixelSource::from_reader(std::io::Cursor::new(data), 2);
    let (cur, next) = source.pair(0, true, 2).unwrap();
    assert_eq!((cur, next), (&[0u8, 0][..], Some(&[1u8, 1][..])));
    let (cur, next) = source.pair(1, false, 2).unwrap();
    assert_eq!((cur, next), (&[1u8, 1][..], None));
    let (cur, _) = source.pair(3, false, 2).unwrap();
    assert_eq!(cur, &[3u8, 3][..]);
    assert!(source.pair(2, false, 2).is_err());
    assert!(source.pair(5, false, 2).is_err());
}

#[test]
fn trajectory_csv_is_written_w_first() {
    let text = trajectory_csv([(5, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])]);
    assert_eq!(text.lines().nth(1), Some("5,1.0,2.0,3.0,1.0,0.0,0.0,0.0"));
}
