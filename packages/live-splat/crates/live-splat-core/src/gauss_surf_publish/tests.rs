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
            let mime = if layer == "splat_depth" {
                EncodedDepthImage::descriptor_media_type()
            } else {
                rerun::EncodedImage::descriptor_media_type()
            };
            let value = chunk
                .components()
                .get_array(mime.component)
                .unwrap()
                .value(0);
            let actual = value
                .as_any()
                .downcast_ref::<rerun::external::arrow::array::StringArray>()
                .unwrap()
                .value(0);
            assert_eq!(
                actual,
                if chunk.entity_path().to_string().ends_with("rgb_splat") {
                    "image/jpeg"
                } else {
                    "image/png"
                }
            );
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
            use rerun::external::arrow::array::{Float64Array, Int64Array, StringArray};
            let field = |suffix: &str, name: &'static str| {
                store
                    .physical_chunks()
                    .filter(|c| c.is_static() && c.entity_path().to_string().ends_with(suffix))
                    .find_map(|c| {
                        c.components()
                            .get_array(ComponentIdentifier::from_static_str(name))
                    })
                    .unwrap()
                    .value(0)
            };
            assert_eq!(
                field("rgb_splat", "jpeg_quality")
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .value(0),
                90
            );
            assert_eq!(
                field("error_normal", "error_range")
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .values()
                    .as_ref(),
                &[0., 45.]
            );
            assert_eq!(
                field("normals_splat", "normal_convention")
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .value(0),
                "camera-space RDF, away-from-camera; direct Gaussian plane pass, no sign flip"
            );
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
#[tokio::test]
#[ignore = "integration: GPU"]
async fn tangent_plane_rdf_and_invalid_background() -> Result<()> {
    let data = SplatData {
        means: vec![0., 0., 2.],
        rotations: Some(vec![1., 0., 0., 0.]),
        log_scales: Some(vec![-2., -2., -6.]),
        sh_coeffs: Some(vec![0.; 3]),
        raw_opacities: Some(vec![5.]),
    };
    let mut gpu = PlaneRenderer::new(&data).await?;
    let p: Pixels = gpu.render(&camera(CameraTag::Uw, 0, 33, 33))?.into();
    let mid = 16 * 33 + 16;
    assert_eq!(p.depth_mm[mid], 2000);
    assert_eq!(&p.normal[mid * 3..mid * 3 + 3], &[128, 128, 255]);
    assert_eq!(p.depth_mm[0], 0);
    assert_eq!(&p.normal[..3], &[128; 3]);
    assert_eq!(&p.rgb.unwrap()[..3], &[38, 42, 55]);
    let (s, c) = std::f32::consts::FRAC_PI_8.sin_cos();
    let tilted = SplatData {
        rotations: Some(vec![c, 0., s, 0.]),
        ..data
    };
    let mut gpu = PlaneRenderer::new(&tilted).await?;
    for t in 0..2 {
        let p: Pixels = gpu.render(&camera(CameraTag::Wide, t, 33, 33))?.into();
        // For the tilted plane x + z = 2, z varies across even a single Gaussian.
        assert_eq!(p.depth_mm[mid - 2], 2129);
        assert_eq!(p.depth_mm[mid + 1], 1941);
        assert_eq!(&p.normal[mid * 3..mid * 3 + 3], &[218, 128, 218]);
        assert!(p.rgb.is_none());
    }
    Ok(())
}

#[tokio::test]
async fn local_layers_join_on_exact_time_and_training_depth_is_latest_at() -> Result<()> {
    use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
    use rerun::{
        AnyValues, EncodedDepthImage, EncodedImage, Mesh3D, VideoStream,
        components::{DepthMeter, VideoCodec, VideoSample},
    };
    let dir = tempfile::tempdir_in("/tmp")?;
    let paths = ["rgb.rrd", "promptda.rrd", "normals.rrd"].map(|x| dir.path().join(x));
    let rgb = Layer::new(&paths[0], "video-1")?;
    let wide = "world/rig_00/cam_00/pinhole/video";
    rgb.rec
        .log_static(wide, &VideoStream::new(VideoCodec::AV1))?;
    rgb.rec
        .set_time("video_time", rerun::TimeCell::from_duration_nanos(42));
    // Single 16x16 AV1 keyframes isolate packet and meter handling from the encoder.
    let red = vec![
        18u8, 0, 10, 10, 0, 0, 0, 1, 159, 249, 181, 243, 0, 128, 50, 20, 16, 0, 128, 0, 0, 20, 185,
        185, 172, 110, 77, 20, 94, 145, 54, 186, 233, 188, 100, 160,
    ];
    rgb.rec.log(
        wide,
        &VideoStream::update_fields()
            .with_sample(red)
            .with_is_keyframe(true),
    )?;
    rgb.finish()?;
    let prompt = Layer::new(&paths[1], "video-1")?;
    prompt.rec.log_static(
        "world/pred/promptda/mesh",
        &Mesh3D::new([[1., 2., 3.]]).with_vertex_colors([rerun::Color::from_rgb(5, 6, 7)]),
    )?;
    let d = "world/rig_00/cam_00/pinhole/pred/promptda/depth";
    prompt.rec.log_static(
        d,
        &AnyValues::default()
            .with_component::<DepthMeter>("DepthVideoStream:meter", [500f32])
            .with_component::<VideoCodec>("DepthVideoStream:codec", [VideoCodec::AV1]),
    )?;
    prompt
        .rec
        .set_time("video_time", rerun::TimeCell::from_duration_nanos(41));
    let white = vec![
        18u8, 0, 10, 10, 0, 0, 0, 1, 159, 249, 181, 243, 128, 128, 50, 11, 16, 0, 128, 0, 0, 20,
        183, 135, 182, 168, 62,
    ];
    prompt.rec.log(
        d,
        &AnyValues::default().with_component::<VideoSample>("DepthVideoStream:sample", [white]),
    )?;
    prompt.finish()?;
    let signals = Layer::new(&paths[2], "video-1")?;
    signals
        .rec
        .set_time("video_time", rerun::TimeCell::from_duration_nanos(42));
    let mut bytes = vec![];
    PngEncoder::new(&mut bytes).write_image(&[128, 128, 255], 1, 1, ExtendedColorType::Rgb8)?;
    for path in [
        "world/rig_00/cam_00/pinhole_moge/normals",
        "world/rig_00/cam_01/pinhole_rect/normals",
        "world/rig_00/cam_01/pinhole_rect/rgb",
    ] {
        signals.rec.log(path, &EncodedImage::new(bytes.clone()))?;
    }
    let mut bytes = vec![];
    PngEncoder::new(&mut bytes).write_image(
        &1500u16.to_ne_bytes(),
        1,
        1,
        ExtendedColorType::L16,
    )?;
    signals.rec.log(
        "world/rig_00/cam_01/pinhole_rect/depth",
        &EncodedDepthImage::new(bytes),
    )?;
    signals.finish()?;
    let mut cameras = [
        camera(CameraTag::Wide, 42, 16, 16),
        camera(CameraTag::Uw, 42, 1, 1),
    ];
    let dataset = load_posed_frames(&paths, &cameras, &Default::default()).await?;
    assert_eq!(dataset.mesh.vertices, [[1., 2., 3.]]);
    assert_eq!(dataset.mesh.colors, [[5, 6, 7]]);
    assert_eq!(dataset.frames.len(), 2);
    assert!(dataset.frames[0].rgb[0] > 200);
    assert_eq!(dataset.frames[0].depth.as_ref().unwrap().depth_m[0], 1.88);
    assert_eq!(dataset.frames[1].depth.as_ref().unwrap().depth_m[0], 1.5);
    assert_eq!(dataset.normals[0].as_raw(), &[128, 128, 255]);
    let refs = References::load(&paths).await?;
    assert_eq!(refs.wide.keys().copied().collect::<Vec<_>>(), [41]);
    cameras[0].timestamp_ns = 41;
    let stats = write_grid(dir.path(), "video-1", &cameras, refs, |c| {
        let n = (c.w * c.h) as usize;
        Ok(Pixels {
            depth_mm: vec![1000; n],
            normal: [128, 255, 128].repeat(n),
            rgb: (c.camera == CameraTag::Uw).then(|| vec![128, 128, 255]),
        })
    })?;
    assert_eq!(stats.diagnostic_frames, 1);
    assert_eq!(stats.depth.mean, 0.5);
    assert_eq!(stats.normal.mean, 90.);
    assert_eq!(stats.rgb.mean, 0.);
    let triage = read(&dir.path().join("splat_triage/video-1.rrd"))?;
    for (suffix, expected) in [
        ("error_rgb", [68, 1, 84]),
        ("error_depth", [253, 231, 37]),
        ("error_normal", [253, 231, 37]),
    ] {
        let entity = format!("/world/rig_00/cam_01/pinhole_rect/{suffix}");
        let chunk = triage
            .physical_chunks()
            .find(|c| !c.is_static() && c.entity_path().to_string() == entity)
            .unwrap();
        assert_eq!(chunk.timelines().values().next().unwrap().times_raw(), [42]);
        let blob = chunk
            .iter_component::<rerun::components::Blob>(EncodedImage::descriptor_blob().component)
            .next()
            .unwrap();
        assert_eq!(
            image::load_from_memory(blob.as_slice()[0].as_ref())?
                .into_rgb8()
                .into_raw(),
            expected
        );
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires GAUSS_SURF_BUNDLE and GAUSS_SURF_RRDS (path list)"]
async fn benchmark_local_bundle() -> Result<()> {
    let bundle = std::env::var("GAUSS_SURF_BUNDLE")?;
    let paths = std::env::split_paths(&std::env::var("GAUSS_SURF_RRDS")?).collect::<Vec<_>>();
    let start = std::time::Instant::now();
    let data = load_bundle(&paths, Path::new(&bundle)).await?;
    let count = data.frames.len();
    assert_eq!(count, data.normals.len());
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{count} frames, {} mesh vertices, {seconds:.4} s, {:.2} fps",
        data.mesh.vertices.len(),
        count as f64 / seconds
    );
    Ok(())
}

#[test]
#[ignore = "CPU SOG export benchmark"]
fn benchmark_sog() -> Result<()> {
    let dir = tempfile::tempdir_in("/tmp")?;
    for n in [200000, 500000] {
        let data = SplatData {
            means: (0..3 * n).map(|i| (i as f32 * 0.003).sin()).collect(),
            log_scales: Some((0..3 * n).map(|i| (i as f32 * 0.0003).cos() - 5.).collect()),
            rotations: Some([1., 0., 0., 0.].repeat(n)),
            sh_coeffs: Some((0..48 * n).map(|i| (i as f32 * 0.0047).sin()).collect()),
            raw_opacities: Some(vec![0.; n]),
        };
        let out = dir.path().join("sog.rrd");
        let start = std::time::Instant::now();
        assert_eq!(write_splat_layer(&out, "bench", &data, false)?, n);
        println!(
            "{n} splats, {:.4} s, {} bytes",
            start.elapsed().as_secs_f64(),
            out.metadata()?.len()
        );
    }
    Ok(())
}
