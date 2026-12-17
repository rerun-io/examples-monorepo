use super::*;
use rerun::{ChunkStore, ComponentIdentifier};
use std::fs::File;

fn read(path: &Path) -> Result<ChunkStore> {
    let stores = ChunkStore::from_rrd_reader(&Default::default(), &mut File::open(path)?)?;
    assert_eq!(stores.len(), 1);
    let (id, store) = stores.into_iter().next().unwrap();
    assert_eq!(id.application_id().to_string(), "dataforge");
    assert_eq!(id.recording_id().to_string(), "video-1");
    Ok(store)
}

#[test]
fn splat_layer_keeps_one_over_255_and_preview() -> Result<()> {
    let dir = tempfile::tempdir_in("/tmp")?;
    let data = SplatData {
        means: vec![0.; 9],
        rotations: Some([1., 0., 0., 0.].repeat(3)),
        log_scales: Some(vec![0.; 9]),
        sh_coeffs: Some(vec![0.; 144]),
        raw_opacities: Some(vec![-6., -254_f32.ln(), 0.]),
    };
    for raw in [false, true] {
        let path = dir.path().join("splat.rrd");
        assert_eq!(write_splat_layer(&path, "video-1", &data, raw)?, 2);
        let store = read(&path)?;
        assert!(store.physical_chunks().all(|c| c.is_static()));
        assert!(store.physical_chunks().any(|c| {
            c.entity_path().to_string() == "/world"
                && c.components()
                    .contains_component(rerun::ViewCoordinates::descriptor_xyz().component)
        }));
        let chunk = store
            .physical_chunks()
            .find(|c| c.entity_path().to_string() == "/world/pred/gauss_surf/splats")
            .unwrap();
        let components = chunk.components();
        assert_eq!(
            components
                .get_array(rerun::GaussianSplats3D::descriptor_centers().component)
                .unwrap()
                .value(0)
                .len(),
            2
        );
        for field in [
            "format",
            "meta",
            "means_l",
            "means_u",
            "scales",
            "quats",
            "sh0",
            "shN_centroids",
            "shN_labels",
        ] {
            assert_eq!(
                components.contains_component(ComponentIdentifier::from_archetype_field(
                    "SogSplats3D".into(),
                    field
                )),
                !raw
            );
        }
    }
    Ok(())
}
fn camera(camera: CameraTag, timestamp_ns: i64, w: u32, h: u32) -> RenderCamera {
    RenderCamera {
        camera,
        timestamp_ns,
        stem: format!("{camera:?}{timestamp_ns}"),
        w,
        h,
        fl_x: w as f64,
        fl_y: w as f64,
        cx: w as f64 / 2.,
        cy: h as f64 / 2.,
        transform_matrix: glam::Mat4::from_scale(glam::vec3(1., -1., -1.)).to_cols_array_2d(),
    }
}

#[test]
fn grid_schema_and_depth_summary() -> Result<()> {
    use rerun::{
        EncodedDepthImage,
        components::{Blob, DepthMeter, ValueRange},
    };
    let dir = tempfile::tempdir_in("/tmp")?;
    let t = 1234567890123;
    let cameras = [
        camera(CameraTag::Wide, t, 2, 1),
        camera(CameraTag::Uw, t, 2, 1),
    ];
    let mut refs = References::default();
    refs.wide.insert(
        t,
        DepthCodes {
            w: 1,
            h: 1,
            meter: 100.,
            codes: vec![150],
        },
    );
    let stats = write_grid(dir.path(), "video-1", &cameras, refs, |c| {
        Ok(Pixels {
            depth_mm: vec![1000, 0],
            normal: vec![128, 128, 255, 128, 128, 128],
            rgb: (c.camera == CameraTag::Uw).then(|| vec![255; 6]),
        })
    })?;
    assert_eq!(stats.wide_depth.mae_m, 0.5);
    assert_eq!(stats.wide_depth.resized_reference_frames, 1);
    assert_eq!(stats.wide_depth.joint_valid_fraction, 0.5);
    for (layer, expected) in [
        (
            "splat_depth",
            vec![
                "cam_00/pinhole/depth_splat",
                "cam_01/pinhole_rect/depth_splat",
            ],
        ),
        (
            "splat_triage",
            vec![
                "cam_00/pinhole/normals_splat",
                "cam_01/pinhole_rect/normals_splat",
                "cam_01/pinhole_rect/rgb_splat",
            ],
        ),
    ] {
        let store = read(&dir.path().join(layer).join("video-1.rrd"))?;
        let mut paths = vec![];
        for chunk in store.physical_chunks().filter(|c| !c.is_static()) {
            paths.push(chunk.entity_path().to_string());
            assert_eq!(chunk.timelines().len(), 1);
            let time = chunk.timelines().values().next().unwrap();
            assert_eq!(time.timeline().name().to_string(), "video_time");
            assert_eq!(time.times_raw(), [t]);
            assert_eq!(time.timeline().typ(), rerun::time::TimeType::DurationNs);
            if layer == "splat_depth" {
                let meter = chunk
                    .iter_component::<DepthMeter>(EncodedDepthImage::descriptor_meter().component)
                    .next()
                    .unwrap();
                assert_eq!(meter.as_slice()[0].0.0, 1000.);
                let range = chunk
                    .iter_component::<ValueRange>(
                        EncodedDepthImage::descriptor_depth_range().component,
                    )
                    .next()
                    .unwrap();
                assert_eq!(range.as_slice()[0].0.0, [0., 4000.]);
                let blob = chunk
                    .iter_component::<Blob>(EncodedDepthImage::descriptor_blob().component)
                    .next()
                    .unwrap();
                assert_eq!(
                    image::load_from_memory(blob.as_slice()[0].as_ref())?
                        .into_luma16()
                        .into_raw(),
                    [1000, 0]
                );
            }
        }
        paths.sort();
        assert_eq!(
            paths,
            expected
                .iter()
                .map(|p| format!("/world/rig_00/{p}"))
                .collect::<Vec<_>>()
        );
        if layer == "splat_triage" {
            for (suffix, field) in [
                ("normals_splat", "normal_convention"),
                ("rgb_splat", "jpeg_quality"),
                ("error_depth", "error_range"),
                ("error_normal", "error_unit"),
                ("error_rgb", "error_quantity"),
            ] {
                assert!(store.physical_chunks().any(|c| {
                    c.is_static()
                        && c.entity_path().to_string().ends_with(suffix)
                        && c.components()
                            .contains_component(ComponentIdentifier::from_static_str(field))
                }));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "full-resolution CPU encoding benchmark"]
fn benchmark_grid() -> Result<()> {
    let dir = tempfile::tempdir_in("/tmp")?;
    let mut cameras = Vec::new();
    let mut templates = vec![];
    for (tag, w, h) in [(CameraTag::Wide, 1920, 1440), (CameraTag::Uw, 640, 480)] {
        cameras.extend((0..651).map(|i| camera(tag, i * 100000000, w, h)));
        let mut depth_mm = vec![];
        let mut normal = vec![];
        for y in 0..h {
            for x in 0..w {
                let a = (x as f32 * 0.011).sin();
                let b = (y as f32 * 0.013).cos();
                depth_mm.push((2000. + 700. * a + 300. * b) as u16);
                normal.extend(
                    [a * 0.6, b * 0.6, (1. - 0.36 * (a * a + b * b)).sqrt()]
                        .map(metrics::quantize_normal_to_uint8),
                );
            }
        }
        templates.push(Pixels {
            depth_mm,
            normal,
            rgb: None,
        });
    }
    let start = std::time::Instant::now();
    let stats = write_grid(dir.path(), "bench", &cameras, References::default(), |c| {
        let uw = c.camera == CameraTag::Uw;
        let p = &templates[usize::from(uw)];
        Ok(Pixels {
            depth_mm: p.depth_mm.clone(),
            normal: p.normal.clone(),
            rgb: uw.then(|| p.normal.clone()),
        })
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    assert_eq!(stats.wide_depth.frame_count, 651);
    assert_eq!(stats.ultrawide_depth.frame_count, 651);
    for layer in ["splat_depth", "splat_triage"] {
        println!(
            "{layer} {} bytes",
            dir.path().join(layer).join("bench.rrd").metadata()?.len()
        );
    }
    println!(
        "1302 frames {elapsed:.4} s {:.2} fps, {} threads",
        1302. / elapsed,
        rayon::current_num_threads()
    );
    Ok(())
}
