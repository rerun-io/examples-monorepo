use exoego_reader::{ExoEgoReadOptions, read_rrd_segment};
use std::path::PathBuf;

#[test]
fn reads_arkitscenes_47430408_stacked_layers() {
    let paths = vec![
        PathBuf::from(
            "/mnt/nas/ssd-8tb/datasets/dataforge-smoke/arkitscenes/base/v20261213-032456-000000/arkitscenes__47430408.rrd",
        ),
        PathBuf::from(
            "/mnt/nas/ssd-8tb/datasets/dataforge-smoke/arkitscenes/depth/v20261213-103647-000000/arkitscenes__47430408.rrd",
        ),
        PathBuf::from(
            "/mnt/nas/ssd-8tb/datasets/dataforge-smoke/arkitscenes/video_wide/arkitscenes__47430408.rrd",
        ),
    ];
    if !paths.iter().all(|p| p.exists()) {
        return;
    }
    let seg = read_rrd_segment(
        &paths,
        &ExoEgoReadOptions {
            max_frames: Some(10),
            frame_stride: 30,
            ..Default::default()
        },
    )
    .expect("read ARKitScenes 47430408");
    assert_eq!(seg.frames.len(), 10);
    assert_eq!(
        seg.depth_camera_path.as_deref(),
        Some("/world/rig_00/cam_02")
    );
    let f0 = &seg.frames[0];
    assert_eq!(
        f0.rgb.len(),
        (f0.camera.width * f0.camera.height * 3) as usize
    );
    let d0 = f0
        .depth
        .as_ref()
        .expect("expected LiDAR depth on ARKitScenes");
    assert!(
        d0.confidence.is_some(),
        "expected ARKitScenes LiDAR confidence mask"
    );
    let valid_count = d0.depth_m.iter().filter(|&&z| z > 0.1 && z < 10.0).count();
    assert!(
        valid_count > 1000,
        "expected valid LiDAR depth pixels, got {valid_count}"
    );
    println!(
        "ARKitScenes 47430408: rgb={}x{}, depth={}x{}, valid={}, mapping={:?}",
        f0.camera.width,
        f0.camera.height,
        d0.camera.width,
        d0.camera.height,
        valid_count,
        d0.mapping
    );
}

#[test]
fn reads_k1_soak_h265_and_detects_10bit_depth() {
    let path =
        PathBuf::from("/home/pablo/data/k1-video/takes/soak-20261215-1940/soak-20261215-1940.rrd");
    if !path.exists() {
        return;
    }
    let seg = read_rrd_segment(
        &[path],
        &ExoEgoReadOptions {
            max_frames: Some(5),
            frame_stride: 10,
            ..Default::default()
        },
    )
    .expect("read K1 soak H.265 .rrd");
    assert_eq!(seg.frames.len(), 5);
    let d0 = seg
        .frames
        .iter()
        .find_map(|f| f.depth.as_ref())
        .expect("expected H.265 depth on K1 soak");
    let valid_count = d0.depth_m.iter().filter(|&&z| z > 0.1 && z < 10.0).count();
    assert!(valid_count > 1000, "expected valid K1 depth pixels");
    println!(
        "K1 soak: depth={}x{}, valid={}, mapping={:?}",
        d0.camera.width, d0.camera.height, valid_count, d0.mapping
    );
    match d0.mapping {
        exoego_reader::DepthRangeMapping::LeRobotCodes { bits, .. }
        | exoego_reader::DepthRangeMapping::LinearCodes { bits, .. }
        | exoego_reader::DepthRangeMapping::LogCodes { bits, .. } => assert_eq!(bits, 10),
        exoego_reader::DepthRangeMapping::MetersF32 => panic!("expected coded depth mapping"),
    }
}
