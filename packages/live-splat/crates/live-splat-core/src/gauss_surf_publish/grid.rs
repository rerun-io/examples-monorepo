use super::{CameraTag, Layer, RenderCamera, metrics};
use anyhow::{Context, Result, ensure};
use image::{
    ExtendedColorType, ImageEncoder,
    codecs::{
        jpeg::JpegEncoder,
        png::{CompressionType, FilterType, PngEncoder},
    },
};
use rerun::{
    AnyValues, EncodedDepthImage, EncodedImage, RecordingStream, TimeColumn,
    external::arrow::array::{Float64Array, Int64Array, StringArray},
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, mpsc},
};

pub(super) const TIME: &str = "video_time";
pub(super) const WIDE: &str = "world/rig_00/cam_00/pinhole";
pub(super) const UW: &str = "world/rig_00/cam_01/pinhole_rect";
const JPEG: u8 = 90;
const ERRORS: [(&str, &str, &str); 3] = [
    (
        "error_rgb",
        "per-pixel mean absolute RGB error",
        "normalized RGB [0,1]",
    ),
    ("error_depth", "absolute z-depth error", "metres"),
    ("error_normal", "normal angular error", "degrees"),
];

fn metadata(rec: &RecordingStream) -> Result<()> {
    let string = |v: &str| Arc::new(StringArray::from(vec![v]));
    for path in [WIDE, UW] {
        rec.log_static(
            format!("{path}/normals_splat"),
            &AnyValues::default().with_component_from_data(
                "normal_convention",
                string(
                    "camera-space RDF, away-from-camera; direct Gaussian plane pass, no sign flip",
                ),
            ),
        )?;
    }
    rec.log_static(
        format!("{UW}/rgb_splat"),
        &AnyValues::default().with_component_from_data(
            "jpeg_quality",
            Arc::new(Int64Array::from(vec![JPEG as i64])),
        ),
    )?;
    for ((path, quantity, unit), max) in ERRORS.into_iter().zip(metrics::MAXIMA) {
        rec.log_static(
            format!("{UW}/{path}"),
            &AnyValues::default()
                .with_component_from_data("colormap", string("viridis-like"))
                .with_component_from_data("error_quantity", string(quantity))
                .with_component_from_data(
                    "error_range",
                    Arc::new(Float64Array::from(vec![0., max as f64])),
                )
                .with_component_from_data("error_unit", string(unit))
                .with_component_from_data("invalid_color", string("black")),
        )?;
    }
    Ok(())
}

pub struct Pixels {
    pub depth_mm: Vec<u16>,
    pub normal: Vec<u8>,
    pub rgb: Option<Vec<u8>>,
}

pub struct DepthCodes {
    pub w: u32,
    pub h: u32,
    pub meter: f32,
    pub codes: Vec<u16>,
}

#[derive(Default)]
pub struct References {
    pub wide: BTreeMap<i64, DepthCodes>,
    pub uw_depth: BTreeMap<i64, Vec<u8>>,
    pub uw_rgb: BTreeMap<i64, Vec<u8>>,
    pub uw_normals: BTreeMap<i64, Vec<u8>>,
}

pub(super) fn decode_depth(blob: &[u8]) -> Result<DepthCodes> {
    let depth = image::load_from_memory(blob)?;
    ensure!(depth.as_luma16().is_some(), "expected uint16 depth");
    Ok(DepthCodes {
        w: depth.width(),
        h: depth.height(),
        meter: 1000.,
        codes: depth.into_luma16().into_raw(),
    })
}

pub(super) fn decode_rgb(blob: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    let rgb = image::load_from_memory(blob)?.into_rgb8();
    ensure!(rgb.dimensions() == (w, h), "reference image size mismatch");
    Ok(rgb.into_raw())
}

#[derive(Default)]
struct Comparison {
    coverage: f32,
    pixels: usize,
    valid: usize,
    sum: f64,
    resized: bool,
}

#[derive(Serialize, Debug)]
pub struct CameraSummary {
    pub camera: CameraTag,
    pub frame_count: usize,
    pub compared_frames: usize,
    pub coverage_min: f32,
    pub coverage_mean: f32,
    pub coverage_max: f32,
    pub joint_valid_fraction: f64,
    pub joint_valid_pixels: usize,
    pub total_pixels: usize,
    pub mae_m: f64,
    pub resized_reference_frames: usize,
}

#[derive(Serialize, Debug)]
pub struct MetricSummary {
    pub mean: f32,
    pub minimum: f32,
    pub maximum: f32,
}

fn summary(values: impl Iterator<Item = f32>) -> MetricSummary {
    let mut sum = 0.;
    let mut minimum = f32::NAN;
    let mut maximum = f32::NAN;
    let mut n = 0;
    for x in values.filter(|x| x.is_finite()) {
        sum += x as f64;
        minimum = minimum.min(x);
        maximum = maximum.max(x);
        n += 1;
    }
    MetricSummary {
        mean: (sum / n as f64) as f32,
        minimum,
        maximum,
    }
}

impl CameraSummary {
    fn new(camera: CameraTag, frames: &[Comparison]) -> Self {
        let coverage = summary(frames.iter().map(|f| f.coverage));
        let joint_valid_pixels = frames.iter().map(|f| f.valid).sum();
        let total_pixels = frames.iter().map(|f| f.pixels).sum();
        Self {
            camera,
            frame_count: frames.len(),
            compared_frames: frames.iter().filter(|f| f.pixels > 0).count(),
            coverage_min: coverage.minimum,
            coverage_mean: coverage.mean,
            coverage_max: coverage.maximum,
            joint_valid_fraction: joint_valid_pixels as f64 / total_pixels as f64,
            joint_valid_pixels,
            total_pixels,
            mae_m: frames.iter().map(|f| f.sum).sum::<f64>() / joint_valid_pixels as f64,
            resized_reference_frames: frames.iter().filter(|f| f.resized).count(),
        }
    }
}

#[derive(Serialize, Debug)]
pub struct GridStats {
    pub wide_depth: CameraSummary,
    pub ultrawide_depth: CameraSummary,
    pub diagnostic_frames: usize,
    pub rgb: MetricSummary,
    pub depth: MetricSummary,
    pub normal: MetricSummary,
}

struct Product {
    t: i64,
    depth: Vec<u8>,
    normal: Vec<u8>,
    rgb: Vec<u8>,
    comparison: Comparison,
    errors: Option<metrics::TriageErrors>,
}

fn png(w: u32, h: u32, bytes: &[u8], color: ExtendedColorType) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Up)
        .write_image(bytes, w, h, color)?;
    Ok(out)
}

fn encode(c: &RenderCamera, p: Pixels, refs: &References) -> Result<Product> {
    let (w, h, t) = (c.w, c.h, c.timestamp_ns);
    let n = w as usize * h as usize;
    ensure!(
        n > 0
            && p.depth_mm.len() == n
            && p.normal.len() == 3 * n
            && p.rgb.as_ref().map(Vec::len) == (c.camera == CameraTag::Uw).then_some(3 * n),
        "invalid pixels for {}",
        c.stem
    );
    let uw = if c.camera == CameraTag::Uw {
        refs.uw_depth.get(&t).map(|b| decode_depth(b)).transpose()?
    } else {
        None
    };
    let reference = if c.camera == CameraTag::Wide {
        refs.wide.get(&t)
    } else {
        uw.as_ref()
    };
    let mut comparison = Comparison {
        coverage: p.depth_mm.iter().filter(|&&v| v != 0).count() as f32 / n as f32,
        ..Default::default()
    };
    if let Some(r) = reference {
        ensure!(
            r.meter.is_finite()
                && r.meter > 0.
                && r.w > 0
                && r.h > 0
                && r.codes.len() == r.w as usize * r.h as usize,
            "invalid depth reference at {t}"
        );
        comparison.resized = (r.w, r.h) != (w, h);
        comparison.pixels = n;
        let mut add = |a: u16, b: u16| {
            if a != 0 && b != 0 {
                comparison.valid += 1;
                comparison.sum += ((a as f32 / 1000.) as f64 - (b as f32 / r.meter) as f64).abs();
            }
        };
        if comparison.resized {
            for (y, row) in p.depth_mm.chunks_exact(w as usize).enumerate() {
                let offset = (y * r.h as usize / h as usize) * r.w as usize;
                for (x, &a) in row.iter().enumerate() {
                    add(a, r.codes[offset + x * r.w as usize / w as usize]);
                }
            }
        } else {
            for (&a, &b) in p.depth_mm.iter().zip(&r.codes) {
                add(a, b);
            }
        }
    }
    let mut rgb = vec![];
    let mut errors = None;
    if let Some(pixels) = p.rgb {
        JpegEncoder::new_with_quality(&mut rgb, JPEG).encode(
            &pixels,
            w,
            h,
            ExtendedColorType::Rgb8,
        )?;
        if let Some(source) = refs.uw_rgb.get(&t)
            && !refs.uw_normals.is_empty()
        {
            let depth = uw.context("missing rectified depth")?;
            ensure!(!comparison.resized, "unaligned triage depth");
            let normals = refs
                .uw_normals
                .get(&t)
                .context("missing rectified normals")?;
            let mesh = depth
                .codes
                .iter()
                .map(|&d| d as f32 / 1000.)
                .collect::<Vec<_>>();
            let mut triage = metrics::compute_triage_errors(
                &decode_rgb(source, w, h)?,
                &pixels,
                &mesh,
                &p.depth_mm,
                &decode_rgb(normals, w, h)?,
                &p.normal,
            )
            .context("unaligned triage inputs")?;
            for map in &mut triage.maps {
                *map = png(w, h, map, ExtendedColorType::Rgb8)?;
            }
            errors = Some(triage);
        }
    }
    let depth = png(
        w,
        h,
        bytemuck::cast_slice(&p.depth_mm),
        ExtendedColorType::L16,
    )?;
    let normal = png(w, h, &p.normal, ExtendedColorType::Rgb8)?;
    Ok(Product {
        t,
        depth,
        normal,
        rgb,
        comparison,
        errors,
    })
}

fn send_batch(
    depth: &RecordingStream,
    triage: &RecordingStream,
    tag: CameraTag,
    products: &mut [Product],
) -> Result<()> {
    let path = if tag == CameraTag::Wide { WIDE } else { UW };
    let times = TimeColumn::new_duration_nanos(TIME, products.iter().map(|p| p.t));
    let n = products.len();
    depth.send_columns(
        format!("{path}/depth_splat"),
        [times.clone()],
        EncodedDepthImage::update_fields()
            .with_many_blob(products.iter_mut().map(|p| std::mem::take(&mut p.depth)))
            .with_many_meter(std::iter::repeat_n(1000_f32, n))
            .with_many_media_type(std::iter::repeat_n("image/png", n))
            .with_many_depth_range(std::iter::repeat_n([0., 4000.], n))
            .columns_of_unit_batches()?,
    )?;
    let image = |suffix: &str, time: TimeColumn, mime: &str, bytes: Vec<Vec<u8>>| -> Result<()> {
        let count = bytes.len();
        triage.send_columns(
            format!("{path}/{suffix}"),
            [time],
            EncodedImage::update_fields()
                .with_many_blob(bytes)
                .with_many_media_type(std::iter::repeat_n(mime, count))
                .columns_of_unit_batches()?,
        )?;
        Ok(())
    };
    image(
        "normals_splat",
        times.clone(),
        "image/png",
        products
            .iter_mut()
            .map(|p| std::mem::take(&mut p.normal))
            .collect(),
    )?;
    if tag == CameraTag::Uw {
        image(
            "rgb_splat",
            times,
            "image/jpeg",
            products
                .iter_mut()
                .map(|p| std::mem::take(&mut p.rgb))
                .collect(),
        )?;
        let mut rows: Vec<_> = products
            .iter_mut()
            .filter_map(|p| p.errors.as_mut().map(|e| (p.t, e)))
            .collect();
        if !rows.is_empty() {
            let times = TimeColumn::new_duration_nanos(TIME, rows.iter().map(|r| r.0));
            for (i, (suffix, _, _)) in ERRORS.iter().enumerate() {
                image(
                    suffix,
                    times.clone(),
                    "image/png",
                    rows.iter_mut()
                        .map(|(_, e)| std::mem::take(&mut e.maps[i]))
                        .collect(),
                )?;
            }
        }
    }
    Ok(())
}

pub fn write_grid<P: Into<Pixels> + Send + 'static>(
    root: &Path,
    video_id: &str,
    cameras: &[RenderCamera],
    references: References,
    mut render: impl FnMut(&RenderCamera) -> Result<P>,
) -> Result<GridStats> {
    ensure!(
        Path::new(video_id)
            .file_name()
            .is_some_and(|s| s == video_id),
        "invalid video id"
    );
    let name = format!("{video_id}.rrd");
    let depth_path = root.join("splat_depth").join(&name);
    let triage_path = root.join("splat_triage").join(name);
    let depth = Layer::new(&depth_path, video_id)?;
    let triage = Layer::new(&triage_path, video_id)?;
    metadata(&triage.rec)?;
    let refs = Arc::new(references);
    let mut means = vec![];
    let mut run = |tag| -> Result<CameraSummary> {
        let mut views: Vec<_> = cameras.iter().filter(|c| c.camera == tag).collect();
        views.sort_by_key(|c| c.timestamp_ns);
        ensure!(
            !views.is_empty()
                && views
                    .windows(2)
                    .all(|p| p[0].timestamp_ns < p[1].timestamp_ns),
            "missing or duplicate {tag:?} cameras"
        );
        // Bound uncompressed frames and keep Arrow copies off the GPU submission thread.
        let window = (rayon::current_num_threads() + 8).clamp(8, 48);
        let comparisons = std::thread::scope(|scope| -> Result<_> {
            let (queue, pending) = mpsc::sync_channel::<mpsc::Receiver<Result<Product>>>(window);
            let (depth, triage, means) = (&depth.rec, &triage.rec, &mut means);
            let writer = scope.spawn(move || -> Result<_> {
                let mut comparisons = vec![];
                let mut pending = pending.into_iter();
                loop {
                    let mut batch = vec![];
                    for rx in pending.by_ref().take(8) {
                        batch.push(rx.recv()??);
                    }
                    if batch.is_empty() {
                        return Ok(comparisons);
                    }
                    send_batch(depth, triage, tag, &mut batch)?;
                    for p in batch {
                        comparisons.push(p.comparison);
                        if let Some(errors) = p.errors {
                            means.push(errors.means);
                        }
                    }
                }
            });
            for view in views {
                let pixels = render(view)?;
                let (tx, rx) = mpsc::sync_channel(1);
                if queue.send(rx).is_err() {
                    break;
                }
                let c = view.clone();
                let refs = refs.clone();
                rayon::spawn(move || {
                    let _ = tx.send(encode(&c, pixels.into(), &refs));
                });
            }
            drop(queue);
            writer
                .join()
                .map_err(|_| anyhow::anyhow!("grid writer panicked"))?
        })?;
        let count = if tag == CameraTag::Wide {
            refs.wide.len()
        } else {
            refs.uw_depth.len()
        };
        let stats = CameraSummary::new(tag, &comparisons);
        ensure!(
            stats.compared_frames == count,
            "{tag:?} reference missing an exact render timestamp"
        );
        Ok(stats)
    };
    let wide_depth = run(CameraTag::Wide)?;
    let ultrawide_depth = run(CameraTag::Uw)?;
    if !refs.uw_normals.is_empty() {
        ensure!(
            means.len() == refs.uw_rgb.len(),
            "missing triage render timestamps"
        );
    }
    depth.finish()?;
    triage.finish()?;
    let metric = |i: usize| summary(means.iter().map(|m| m[i] as f32));
    Ok(GridStats {
        wide_depth,
        ultrawide_depth,
        diagnostic_frames: means.len(),
        rgb: metric(0),
        depth: metric(1),
        normal: metric(2),
    })
}
