//! One snapshot per completed batch.
use crate::dataset::{DatasetManifest, LoadedFrame, mat4_from_row_major};
use crate::sog::Scene;
use anyhow::Result;
use brush_render::gaussian_splats::Splats;
use rerun::{Pinhole, Quaternion, RecordingStream, Scalars, Transform3D};

pub fn start(path: &std::path::Path) -> Result<RecordingStream> {
    Ok(rerun::RecordingStreamBuilder::new("k1-splat").save(path)?)
}

/// Start a Rerun stream fanning out to an `.rrd` file, a live gRPC viewer (`rerun+http://...`), or both.
pub fn start_sinks(
    out_rrd: Option<&std::path::Path>,
    connect_url: Option<&str>,
    z_up: bool,
) -> Result<Option<RecordingStream>> {
    if out_rrd.is_none() && connect_url.is_none() {
        return Ok(None);
    }
    let mut sinks: Vec<Box<dyn rerun::sink::LogSink>> = Vec::new();
    if let Some(path) = out_rrd {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        sinks.push(Box::new(rerun::sink::FileSink::new(path)?));
    }
    if let Some(url) = connect_url {
        sinks.push(Box::new(rerun::sink::GrpcSink::new(url.parse()?)));
    }
    let rec = rerun::RecordingStreamBuilder::new("k1-splat").set_sinks(sinks)?;
    if z_up {
        rec.log_static("/", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())?;
    }
    Ok(Some(rec))
}

fn encode_jpeg_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity((width * height / 6) as usize);
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 85);
    enc.encode(rgb, width, height, image::ExtendedColorType::Rgb8)?;
    Ok(buf)
}

/// Log moving camera frustum, JPEG-compressed left RGB image, growing trajectory trail,
/// and optional depth image on both `video_time` (duration) and `frame` (sequence) timelines.
pub fn log_frame_stream(
    rec: &RecordingStream,
    m: &DatasetManifest,
    f: &LoadedFrame,
    elapsed_ns: i64,
    trail: &[[f32; 3]],
    log_depth: bool,
) -> Result<()> {
    rec.set_time("video_time", rerun::TimeCell::from_duration_nanos(elapsed_ns));
    rec.set_time_sequence("frame", f.record.seq_index as i64);
    rec.log(
        "world/camera",
        &Transform3D::from_translation_rotation(
            f.position.to_array(),
            Quaternion::from_xyzw(f.rotation.to_array()),
        ),
    )?;
    rec.log(
        "world/camera/rgb",
        &Pinhole::from_focal_length_and_resolution(
            [m.fx as f32, m.fy as f32],
            [m.width as f32, m.height as f32],
        )
        .with_principal_point([m.cx as f32, m.cy as f32])
        .with_image_plane_distance(0.35),
    )?;
    let jpg = encode_jpeg_rgb(&f.rgb, f.width, f.height)?;
    rec.log(
        "world/camera/rgb",
        &rerun::EncodedImage::from_file_contents(jpg),
    )?;
    if trail.len() >= 2 {
        rec.log(
            "world/trajectory",
            &rerun::LineStrips3D::new([trail.to_vec()])
                .with_colors([rerun::Color::from_rgb(255, 200, 40)])
                .with_radii([0.003f32]),
        )?;
    }
    if log_depth {
        let (fx, fy, cx, cy) = if let Some(d) = &m.depth_camera {
            let (_, q, t) = mat4_from_row_major(&d.cam_t_depth_cam).to_scale_rotation_translation();
            rec.log(
                "world/camera/stereo",
                &Transform3D::from_translation_rotation(
                    t.to_array(),
                    Quaternion::from_xyzw(q.to_array()),
                ),
            )?;
            (d.fx, d.fy, d.cx, d.cy)
        } else {
            (m.fx, m.fy, m.cx, m.cy)
        };
        rec.log(
            "world/camera/stereo/depth",
            &Pinhole::from_focal_length_and_resolution(
                [fx as f32, fy as f32],
                [f.depth_width as f32, f.depth_height as f32],
            )
            .with_principal_point([cx as f32, cy as f32]),
        )?;
        let bytes: Vec<u8> = f
            .depth_m
            .iter()
            .flat_map(|v| ((v * 1000.).round() as u16).to_le_bytes())
            .collect();
        rec.log(
            "world/camera/stereo/depth",
            &rerun::DepthImage::from_gray16(bytes, [f.depth_width, f.depth_height])
                .with_meter(1000.),
        )?;
    }
    Ok(())
}

/// Log only the growing splat map (`SogSplats3D` or raw `GaussianSplats3D`) + training scalars
/// on the currently active Rerun timeline.
pub async fn log_splat_snapshot(
    rec: &RecordingStream,
    map: &Splats,
    step_ms: f64,
    steps: usize,
    sog: bool,
) -> Result<()> {
    let baked = map.clone().bake_min_scale();
    let transforms = baked
        .transforms
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let sh = baked
        .sh_coeffs
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let raw_opacities = baked
        .raw_opacities
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let n = raw_opacities.len();
    let mut means = Vec::with_capacity(3 * n);
    let mut rotations = Vec::with_capacity(4 * n);
    let mut log_scales = Vec::with_capacity(3 * n);
    for t in transforms.chunks_exact(10) {
        means.extend_from_slice(&t[0..3]);
        rotations.extend_from_slice(&t[3..7]);
        log_scales.extend_from_slice(&t[7..10]);
    }
    let data = brush_serde::SplatData {
        means,
        rotations: Some(rotations),
        log_scales: Some(log_scales),
        sh_coeffs: Some(sh),
        raw_opacities: Some(raw_opacities),
    };
    let scene = Scene::new(&data)?;
    if sog {
        log_splats_sog_at(rec, &scene, false)?;
    } else {
        log_splats_raw_gaussian_at(rec, &scene, false)?;
    }
    rec.log("training/splats", &Scalars::single(n as f64))?;
    rec.log("training/step_ms", &Scalars::single(step_ms))?;
    rec.log("training/steps", &Scalars::single(steps as f64))?;
    Ok(())
}

pub async fn snapshot(
    rec: &RecordingStream,
    m: &DatasetManifest,
    f: &LoadedFrame,
    map: &Splats,
    step_ms: f64,
) -> Result<()> {
    log_frame(rec, m, f)?;
    log_training(rec, map, step_ms).await
}

pub fn log_frame(rec: &RecordingStream, m: &DatasetManifest, f: &LoadedFrame) -> Result<()> {
    rec.set_time_sequence("frame", f.record.seq_index as i64);
    rec.log(
        "world/camera",
        &Transform3D::from_translation_rotation(
            f.position.to_array(),
            Quaternion::from_xyzw(f.rotation.to_array()),
        ),
    )?;
    rec.log(
        "world/camera/rgb",
        &Pinhole::from_focal_length_and_resolution(
            [m.fx as f32, m.fy as f32],
            [m.width as f32, m.height as f32],
        )
        .with_principal_point([m.cx as f32, m.cy as f32]),
    )?;
    rec.log(
        "world/camera/rgb",
        &rerun::Image::from_rgb24(f.rgb.clone(), [f.width, f.height]),
    )?;
    let (fx, fy, cx, cy) = if let Some(d) = &m.depth_camera {
        let (_, q, t) = mat4_from_row_major(&d.cam_t_depth_cam).to_scale_rotation_translation();
        rec.log(
            "world/camera/stereo",
            &Transform3D::from_translation_rotation(
                t.to_array(),
                Quaternion::from_xyzw(q.to_array()),
            ),
        )?;
        (d.fx, d.fy, d.cx, d.cy)
    } else {
        (m.fx, m.fy, m.cx, m.cy)
    };
    rec.log(
        "world/camera/stereo/depth",
        &Pinhole::from_focal_length_and_resolution(
            [fx as f32, fy as f32],
            [f.depth_width as f32, f.depth_height as f32],
        )
        .with_principal_point([cx as f32, cy as f32]),
    )?;
    let bytes: Vec<u8> = f
        .depth_m
        .iter()
        .flat_map(|v| ((v * 1000.).round() as u16).to_le_bytes())
        .collect();
    rec.log(
        "world/camera/stereo/depth",
        &rerun::DepthImage::from_gray16(bytes, [f.depth_width, f.depth_height]).with_meter(1000.),
    )?;
    Ok(())
}

async fn log_training(rec: &RecordingStream, map: &Splats, step_ms: f64) -> Result<()> {
    let transforms = map
        .transforms
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let sh = map
        .sh_coeffs
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let alpha = map
        .opacities()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let rows = transforms.chunks_exact(10);
    let colors = sh
        .chunks_exact(sh.len() / alpha.len())
        .zip(alpha)
        .map(|(c, a)| {
            let byte = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
            let dc = |x| byte(0.5 + 0.2820948 * x);
            rerun::Color::from_unmultiplied_rgba(dc(c[0]), dc(c[1]), dc(c[2]), byte(a))
        });
    let splats = rerun::GaussianSplats3D::new(rows.clone().map(|t| [t[0], t[1], t[2]]))
        .with_scales(rows.clone().map(|t| [t[7].exp(), t[8].exp(), t[9].exp()]))
        .with_quaternions(rows.map(|t| {
            Quaternion::from_xyzw(
                glam::Quat::from_xyzw(t[4], t[5], t[6], t[3])
                    .normalize()
                    .to_array(),
            )
        }))
        .with_colors(colors);
    rec.log("world/map", &splats)?;
    rec.log("training/splats", &Scalars::single(map.num_splats() as f64))?;
    rec.log("training/step_ms", &Scalars::single(step_ms))?;
    Ok(())
}

const MAP: &str = "world/map/splats";

#[derive(serde::Serialize)]
pub struct SogCompressionStats {
    pub splats: usize,
    pub raw_bytes: u64,
    pub sog_bytes: u64,
    pub compression_ratio: f64,
}

fn gaussian_rows(
    scene: &Scene<'_>,
    rows: impl Iterator<Item = usize> + Clone,
) -> rerun::GaussianSplats3D {
    rerun::GaussianSplats3D::new(rows.clone().map(|i| scene.means[i]))
        .with_scales(rows.clone().map(|i| scene.scales[i].map(f32::exp)))
        .with_quaternions(rows.clone().map(|i| {
            let [w, x, y, z] = scene.rotation(i);
            Quaternion::from_xyzw([x, y, z, w])
        }))
        .with_colors(rows.map(|i| {
            let [r, g, b] = scene.sh[i * scene.stride]
                .map(|x| ((0.5 + 0.2820948 * x).clamp(0., 1.) * 255.).round() as u8);
            rerun::Color::from_unmultiplied_rgba(r, g, b, scene.alpha(i))
        }))
}

/// Full native rows including all non-DC coefficients supported by Rerun.
pub fn log_splats_raw_gaussian(rec: &RecordingStream, scene: &Scene<'_>) -> Result<()> {
    log_splats_raw_gaussian_at(rec, scene, true)
}

pub fn log_splats_raw_gaussian_at(
    rec: &RecordingStream,
    scene: &Scene<'_>,
    is_static: bool,
) -> Result<()> {
    let mut rows = gaussian_rows(scene, 0..scene.means.len());
    if scene.degree > 0 {
        rows = rows
            .with_spherical_harmonics_degree(scene.degree)
            .with_sh_coefficients(scene.sh.chunks_exact(scene.stride).map(|sh| {
                let mut coefficients = [[0.; 3]; 15];
                coefficients[..sh.len() - 1].copy_from_slice(&sh[1..]);
                coefficients
            }));
    }
    if is_static {
        rec.log_static(MAP, &rows)?;
    } else {
        rec.log(MAP, &rows)?;
    }
    Ok(())
}

/// One static row containing the canonical payload and a stock-viewer preview.
pub fn log_splats_sog(rec: &RecordingStream, scene: &Scene<'_>) -> Result<()> {
    log_splats_sog_at(rec, scene, true)
}

/// Log a `SogSplats3D` payload + stock-viewer preview (static or temporal timeline row).
pub fn log_splats_sog_at(rec: &RecordingStream, scene: &Scene<'_>, is_static: bool) -> Result<()> {
    use rerun::external::arrow::array::{StringArray, UInt8Array};
    use rerun::{AsComponents, ComponentDescriptor, ComponentIdentifier, SerializedComponentBatch};
    use std::sync::Arc;

    let encoded = scene.encode()?;
    // Budget about one byte per input splat for native rows. Keep at least
    // 128 samples for bounds on small scenes, or all rows if smaller.
    let n = encoded.order.len();
    let step = n.div_ceil(16_384).max((n / 128).min(48));
    let preview = gaussian_rows(
        scene,
        encoded.order.iter().step_by(step).map(|&i| i as usize),
    );
    let mut batches = preview.as_serialized_batches();
    let descriptor = |field| {
        let archetype = "SogSplats3D".into();
        ComponentDescriptor::partial(ComponentIdentifier::from_archetype_field(archetype, field))
            .with_archetype(archetype)
    };
    for (field, value) in [("format", "sog/2"), ("meta", encoded.meta.as_str())] {
        batches.push(SerializedComponentBatch {
            descriptor: descriptor(field),
            array: Arc::new(StringArray::from(vec![value])),
        });
    }
    for (field, bytes) in encoded.planes {
        batches.push(SerializedComponentBatch {
            descriptor: descriptor(field),
            array: Arc::new(UInt8Array::from(bytes)),
        });
    }
    rec.log_serialized_batches(MAP, is_static, batches)?;
    Ok(())
}

/// Read live GPU `Splats` back to CPU and log on the active timeline as SOG v2 or raw `GaussianSplats3D`.
pub async fn snapshot_live(
    rec: &RecordingStream,
    m: &DatasetManifest,
    f: &LoadedFrame,
    map: &Splats,
    step_ms: f64,
    sog: bool,
) -> Result<()> {
    log_frame(rec, m, f)?;
    let baked = map.clone().bake_min_scale();
    let transforms = baked
        .transforms
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let sh = baked
        .sh_coeffs
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let raw_opacities = baked
        .raw_opacities
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let n = raw_opacities.len();
    let mut means = Vec::with_capacity(3 * n);
    let mut rotations = Vec::with_capacity(4 * n);
    let mut log_scales = Vec::with_capacity(3 * n);
    for t in transforms.chunks_exact(10) {
        means.extend_from_slice(&t[0..3]);
        rotations.extend_from_slice(&t[3..7]);
        log_scales.extend_from_slice(&t[7..10]);
    }
    let data = brush_serde::SplatData {
        means,
        rotations: Some(rotations),
        log_scales: Some(log_scales),
        sh_coeffs: Some(sh),
        raw_opacities: Some(raw_opacities),
    };
    let scene = Scene::new(&data)?;
    if sog {
        log_splats_sog_at(rec, &scene, false)?;
    } else {
        log_splats_raw_gaussian_at(rec, &scene, false)?;
    }
    rec.log("training/splats", &Scalars::single(n as f64))?;
    rec.log("training/step_ms", &Scalars::single(step_ms))?;
    Ok(())
}
