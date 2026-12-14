//! Read-only catalog/fixture contract check. Run explicitly with the two env vars below.
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use super::{Clip, PixelSource, catalog, read_imu};

#[test]
#[ignore = "requires SLAM_RS_CATALOG_URL, SLAM_RS_CATALOG_DATASET, SLAM_RS_TEST_FIXTURE, SLAM_RS_TEST_OUTPUT, and dav1d for G2"]
fn catalog_inputs_match_python_fixture() -> anyhow::Result<()> {
    let url = std::env::var("SLAM_RS_CATALOG_URL")?;
    let dataset = std::env::var("SLAM_RS_CATALOG_DATASET")?;
    let fixture = PathBuf::from(std::env::var("SLAM_RS_TEST_FIXTURE")?);
    let output = PathBuf::from(std::env::var("SLAM_RS_TEST_OUTPUT")?);
    std::fs::create_dir_all(&output)?;
    let reference: Clip =
        serde_json::from_str(&std::fs::read_to_string(fixture.join("clip.json"))?)?;
    // The fixture is RoboCap's four coverage cameras at a third of their size, or every MSD G2 camera as stored.
    let robocap = reference.segment_id.starts_with("robocap__");
    let input = catalog::load(&catalog::CatalogRequest {
        url,
        dataset,
        segment: reference.segment_id.clone(),
        cameras: robocap.then(|| {
            ["left_front", "right_front", "left", "right"]
                .map(String::from)
                .to_vec()
        }),
        downscale: if robocap { 3 } else { 1 },
        rig: None,
        imu: None,
        imu_noise: None,
        imu_time_shift_ns: None,
        limit: Some(reference.framesets),
    })?;
    assert_eq!(input.clip.frame_t_ns, reference.frame_t_ns);
    assert_eq!(input.clip.resolution_wh, reference.resolution_wh);
    let expected_imu = read_imu(&fixture.join("imu.csv")).map_err(anyhow::Error::msg)?;
    let mut checked_imu = 0;
    let mut max_imu_difference = 0.0_f64;
    for row in &input.imu {
        // The loader keeps its trailing interpolation margin; replay stops at the
        // first sample after the last frame, just like the fixture writer.
        if row.t_ns > expected_imu.last().unwrap().t_ns {
            break;
        }
        let index = expected_imu
            .binary_search_by_key(&row.t_ns, |v| v.t_ns)
            .expect("IMU timestamp missing from fixture");
        let expected = &expected_imu[index];
        for (actual, expected) in row
            .gyro
            .iter()
            .chain(&row.accel)
            .zip(expected.gyro.iter().chain(&expected.accel))
        {
            max_imu_difference = max_imu_difference.max((actual - expected).abs());
        }
        checked_imu += 1;
    }
    assert_eq!(
        checked_imu,
        expected_imu.len(),
        "same initial IMU history and one-sample lead"
    );
    assert!(
        max_imu_difference < 1e-12,
        "IMU difference {max_imu_difference}"
    );
    std::fs::write(
        output.join("catalog-calib.json"),
        input.calibration.to_json_string()?,
    )?;

    let raw = fixture.join("frames.u8");
    let mut xz = None;
    let mut reader: Box<dyn Read> = if raw.exists() {
        Box::new(std::fs::File::open(raw)?)
    } else {
        let mut child = Command::new("xz")
            .args(["-T2", "-dc"])
            .arg(fixture.join("frames.u8.xz"))
            .stdout(Stdio::piped())
            .spawn()?;
        let reader = child.stdout.take().unwrap();
        xz = Some(child);
        Box::new(reader)
    };
    let PixelSource::Memory(pixels) = &input.pixels else {
        unreachable!("catalog::load returns in-memory pixels")
    };
    let cameras = input.clip.num_cameras;
    let mut counts = vec![0usize; cameras];
    let mut sums = vec![0u64; cameras];
    let mut maxima = vec![0u8; cameras];
    let mut offset = 0;
    for _ in 0..input.clip.framesets {
        for (camera, &(width, height)) in input.clip.resolution_wh.iter().enumerate() {
            let actual = &pixels[offset..offset + width * height];
            let mut expected = vec![0; actual.len()];
            reader.read_exact(&mut expected)?;
            for (&a, &b) in actual.iter().zip(&expected) {
                let difference = a.abs_diff(b);
                counts[camera] += usize::from(difference != 0);
                sums[camera] += u64::from(difference);
                maxima[camera] = maxima[camera].max(difference);
            }
            offset += actual.len();
        }
    }
    if let Some(mut xz) = xz {
        assert!(xz.wait()?.success());
    }
    if !robocap {
        assert!(
            counts.iter().all(|&c| c == 0),
            "AV1 decoded pixels must match the Python fixture"
        );
    }
    let per_camera: Vec<_> = (0..cameras)
        .map(|camera| {
            let (w, h) = input.clip.resolution_wh[camera];
            let pixels = w * h * input.clip.framesets;
            serde_json::json!({ "camera": camera, "pixels": pixels, "different": counts[camera],
            "mae": sums[camera] as f64 / pixels as f64, "max_abs": maxima[camera] })
        })
        .collect();
    let report = serde_json::json!({ "segment": reference.segment_id, "framesets": input.clip.framesets,
        "imu_checked": checked_imu, "max_imu_difference": max_imu_difference, "pixels": per_camera });
    std::fs::write(
        output.join("comparison.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}

/// The catalog address is checked before anything connects; the dataset is named, never guessed from the segment id.
#[test]
fn a_malformed_catalog_url_is_refused_before_connecting() {
    let Err(error) = catalog::load(&catalog::CatalogRequest {
        url: "not-a-url".into(),
        dataset: "dataforge-euroc-small".into(),
        segment: "euroc__MH_01_easy".into(),
        cameras: None,
        downscale: 1,
        rig: None,
        imu: None,
        imu_noise: None,
        imu_time_shift_ns: None,
        limit: None,
    }) else {
        panic!("a malformed catalog URL was accepted");
    };
    assert!(
        error.to_string().contains("rerun+http(s)://host:port"),
        "{error}"
    );
}

/// The synthetic segment of `tests/synthetic_segment.py`: every rule comes from its data. Its cameras sit 1 ms apart,
/// so framesets are matched with a tolerance taken from the stamps; its accel is off the gyro clock, so it is
/// interpolated; its IMU node has no transform because it is the rig's reference.
#[test]
#[ignore = "requires SLAM_RS_SYNTHETIC_CATALOG_URL: python tests/synthetic_segment.py <dir> prints it"]
fn a_synthetic_segment_is_read_with_rules_from_its_own_data() -> anyhow::Result<()> {
    let request = catalog::CatalogRequest {
        url: std::env::var("SLAM_RS_SYNTHETIC_CATALOG_URL")?,
        dataset: "synthetic".into(),
        segment: "synthetic__two_cameras".into(),
        cameras: None,
        downscale: 1,
        rig: None,
        imu: None,
        imu_noise: None,
        imu_time_shift_ns: None,
        limit: None,
    };
    let input = catalog::load(&request)?;
    assert_eq!(input.clip.num_cameras, 2);
    assert_eq!(input.clip.framesets, 30);
    assert_eq!(input.clip.resolution_wh, [(16, 16), (16, 16)]);
    // The integer median of the two cameras' stamps, 1 ms apart.
    assert_eq!(input.clip.frame_t_ns[..2], [500_000, 33_833_333]);
    let PixelSource::Memory(pixels) = &input.pixels else {
        unreachable!("catalog::load returns in-memory pixels")
    };
    assert!(
        pixels.iter().all(|&p| p == 16),
        "black-16 decodes to luma 16"
    );
    // Gyro stamps, with acceleration interpolated half-way between its samples: sample k of each channel adds
    // k * 1e-4, and the accel's samples sit half a gyro period later.
    let row = &input.imu[20];
    assert_eq!(row.t_ns % 5_000_000, 0);
    let interpolated = (row.accel[2] - 9.81) - (row.gyro[2] - 0.01);
    assert!((interpolated + 0.5e-4).abs() < 1e-12, "{row:?}");
    assert_eq!(input.calibration.gyro_noise_std[0], 1e-3);
    // cam_01 ships K and its coefficients per frame: the median focal (20, 21, 22 cycling) and k1 = 0.01 as is.
    let json: serde_json::Value = serde_json::from_str(&input.calibration.to_json_string()?)?;
    let intrinsics = &json["value0"]["intrinsics"][1]["intrinsics"];
    assert_eq!(intrinsics["fx"], 21.0, "{intrinsics}");
    assert!(
        (intrinsics["k1"].as_f64().unwrap_or(0.0) - 0.01).abs() < 1e-7,
        "{intrinsics}"
    );
    // The stored ChildFromParent transform is cam_T_rig; the IMU is the rig frame, so imu_T_cam is its inverse.
    let right = input.calibration.t_i_c[1].translation;
    assert!((right.x + 0.05).abs() < 1e-7, "float32 on disk: {right:?}");

    // A camera subset in another order, by name and by id, and a refusal that names the cameras the rig has.
    let mut subset = request.clone();
    subset.cameras = Some(vec!["right".into()]);
    let input = catalog::load(&subset)?;
    assert_eq!(input.clip.num_cameras, 1);
    subset.cameras = Some(vec!["middle".into()]);
    let error = catalog::load(&subset).map(|_| ()).unwrap_err().to_string();
    assert!(
        error.contains("cam_00 (left)") && error.contains("cam_01 (right)"),
        "{error}"
    );
    Ok(())
}
