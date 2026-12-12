//! The IMU and the magnetometer in the save stream, on DataForge's exoego:v2 paths.

use super::*;

#[test]
fn imu_samples_save_on_the_dataforge_gyro_and_accel_paths() -> Result<(), LogError> {
    use kornia_staging_sensors::imu::CombinedImuSample;
    let save = temp_dir("imu").join("out.rrd");
    let options = LoggerConfig {
        save: Some(save.clone()),
        video: VideoMode::Off,
        recording_id: Some("imu".into()),
        time_origin: TimeOrigin::fixed(0),
        lossless: true,
        ..LoggerConfig::default()
    };
    let mut logger = Logger::new(&test_rig(), options)?;
    for frame in 0..10_i64 {
        // ~200 Hz: 6-7 samples per 30 Hz frameset.
        let imu: Vec<CombinedImuSample> = (0..7)
            .map(|i| CombinedImuSample {
                timestamp_ns: frame * 33_333_333 + i * 5_000_000,
                gyro: [0.1, 0.2, 0.3 + i as f64].into(),
                accel: [0.0, 0.0, 9.81].into(),
            })
            .collect();
        let timings = FrameTimings::downsampled(1.0);
        logger.log_frameset(&FrameLog {
            t_ns: frame * 33_333_333,
            small: [None; NUM_CAMERAS],
            world_from_rig: None,
            slam_status: "tracking",
            hands: None,
            timings: &timings,
            imu: &imu,
        })?;
    }
    logger.finish()?;
    assert_eq!(rows_with_component(&save, scene::GYRO_PATH, "Scalars:scalars"), 70);
    assert_eq!(rows_with_component(&save, scene::ACCEL_PATH, "Scalars:scalars"), 70);
    assert_eq!((scene::GYRO_PATH, scene::ACCEL_PATH), ("/world/rig_00/imu_00/gyro", "/world/rig_00/imu_00/accel"));
    Ok(())
}

#[test]
fn magnetometer_readings_save_on_the_dataforge_field_path() -> Result<(), LogError> {
    use crate::capture::mag::MagSample;
    let save = temp_dir("mag").join("out.rrd");
    let (tx, rx) = std::sync::mpsc::sync_channel(1024);
    for i in 0..30_i64 {
        tx.send(MagSample { timestamp_ns: i * 9_000_000, field: [-0.48, -0.036, 0.88] }).map_err(|e| LogError::Invalid(e.to_string()))?;
    }
    let options = LoggerConfig {
        save: Some(save.clone()),
        video: VideoMode::Off,
        recording_id: Some("mag".into()),
        lossless: true,
        time_origin: TimeOrigin::fixed(0),
        mag: Some(rx),
        ..LoggerConfig::default()
    };
    let mut logger = Logger::new(&test_rig(), options)?;
    let timings = FrameTimings::downsampled(1.0);
    for frame in 0..3_i64 {
        logger.log_frameset(&FrameLog {
            t_ns: frame * 33_333_333,
            small: [None; NUM_CAMERAS],
            world_from_rig: None,
            slam_status: "tracking",
            hands: None,
            timings: &timings,
            imu: &[],
        })?;
    }
    logger.finish()?;
    assert_eq!(scene::MAG_FIELD_PATH, "/world/rig_00/mag_00/field");
    assert_eq!(rows_with_component(&save, scene::MAG_FIELD_PATH, "Scalars:scalars"), 30);
    Ok(())
}
