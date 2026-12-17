//! Shared camera intrinsics loading (`Pinhole`, `DistortionModel`, `DistortionCoefficients`)
//! and `median_rows` used by both `slam-rs` and `live-splat`.

use crate::{
    source::Segment,
    statics::{Statics, flat_values, optional_string},
};
use anyhow::{Context, Result, bail, ensure};
use kornia_staging_3d::camera::{BrownConrady, CameraModelKind, KannalaBrandt4, Pinhole};
use re_chunk::{ArrowArray as _, Chunk, ComponentIdentifier, TimelineName};
use re_sdk_types::{
    archetypes::Pinhole as RerunPinhole,
    components::{PinholeProjection, Resolution},
};
use std::collections::BTreeMap;

pub const DISTORTION_MODEL_COMP: &str = "simplecv.components.DistortionModel";
pub const DISTORTION_COEFFS_COMP: &str = "simplecv.components.DistortionCoefficients";

/// Element-wise median across equal-length finite float vectors plus the largest absolute deviation.
pub fn median_rows(rows: &[Vec<f64>]) -> Result<(Vec<f64>, f64)> {
    let width = rows
        .first()
        .map(Vec::len)
        .context("no per-frame values to take a median of")?;
    ensure!(
        rows.iter()
            .all(|r| r.len() == width && r.iter().all(|v| v.is_finite())),
        "per-frame values differ in length or are not finite"
    );
    let median: Vec<f64> = (0..width)
        .map(|col| {
            let mut vals: Vec<f64> = rows.iter().map(|r| r[col]).collect();
            vals.sort_by(f64::total_cmp);
            let m = vals.len() / 2;
            if vals.len() % 2 == 1 {
                vals[m]
            } else {
                (vals[m - 1] + vals[m]) / 2.0
            }
        })
        .collect();
    let deviation = rows
        .iter()
        .flat_map(|r| r.iter().zip(&median).map(|(a, b)| (a - b).abs()))
        .fold(0.0, f64::max);
    Ok((median, deviation))
}

/// Per-frame calibrated camera model paired with sensor dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraTrack {
    pub width: u32,
    pub height: u32,
    pub model: CameraModelKind<f64>,
}

/// Single-camera static (or median-summarised) intrinsics record consumed by `slam-rs`.
#[derive(Debug, Clone)]
pub struct StaticIntrinsics {
    pub camera: String,
    pub image_from_camera: [f64; 9],
    pub resolution_wh: [f64; 2],
    pub distortion_model: String,
    pub coefficients: Vec<f64>,
}

/// Per-camera static or moving-K calibration series with exact Rerun latest-at lookup.
pub struct CameraSeries {
    static_cam: Option<CameraTrack>,
    temporal: Vec<(i64, CameraTrack)>,
}

impl CameraSeries {
    /// Rerun latest-at lookup on `timeline` (falls back to first calibration before the first sample).
    pub fn latest_at(&self, t_ns: i64) -> Result<CameraTrack> {
        if let Some(cam) = self.static_cam {
            return Ok(cam);
        }
        ensure!(
            !self.temporal.is_empty(),
            "camera has no pinhole calibration"
        );
        let idx = self
            .temporal
            .partition_point(|&(t, _)| t <= t_ns)
            .saturating_sub(1);
        Ok(self.temporal[idx].1)
    }

    pub fn first(&self) -> Result<CameraTrack> {
        if let Some(cam) = self.static_cam {
            return Ok(cam);
        }
        self.temporal
            .first()
            .map(|x| x.1)
            .context("camera has no pinhole calibration")
    }
}

/// Construct a canonical `kornia-staging-3d` camera model from column-major `K[9]`, `res[2]`,
/// distortion model tag, and distortion coefficients.
pub fn build_camera_track(
    k: &[f64],
    res: &[f64],
    model_name: Option<&str>,
    coeffs: &[f64],
    force_pinhole: bool,
) -> Result<CameraTrack> {
    ensure!(
        k.len() == 9 && res.len() == 2,
        "malformed pinhole intrinsics (K len={}, res len={})",
        k.len(),
        res.len()
    );
    let (fx, fy, cx, cy) = (k[0], k[4], k[6], k[7]);
    let (width, height) = (res[0].round() as u32, res[1].round() as u32);
    ensure!(
        width > 0 && height > 0,
        "invalid camera resolution {width}x{height}"
    );

    let non_zero_dist = coeffs.iter().any(|v| v.abs() > 1e-12);
    let tag = model_name.unwrap_or("pinhole").trim().to_ascii_lowercase();
    let model = if force_pinhole || !non_zero_dist || tag == "pinhole" {
        CameraModelKind::Pinhole(Pinhole::new([fx, fy, cx, cy])?)
    } else if matches!(
        tag.as_str(),
        "kb4" | "kannala_brandt" | "kannala_brandt4" | "fisheye"
    ) {
        let g = |i: usize| coeffs.get(i).copied().unwrap_or(0.0);
        CameraModelKind::Kb4(KannalaBrandt4::new([
            fx,
            fy,
            cx,
            cy,
            g(0),
            g(1),
            g(2),
            g(3),
        ])?)
    } else if matches!(
        tag.as_str(),
        "brown_conrady" | "rt8" | "rational_polynomial" | "opencv"
    ) {
        let mut p = [0.0f64; 18];
        p[0] = fx;
        p[1] = fy;
        p[2] = cx;
        p[3] = cy;
        for (i, &c) in coeffs.iter().take(14).enumerate() {
            p[4 + i] = c;
        }
        CameraModelKind::BrownConrady(BrownConrady::new(p, None)?)
    } else {
        CameraModelKind::Pinhole(Pinhole::new([fx, fy, cx, cy])?)
    };
    Ok(CameraTrack {
        width,
        height,
        model,
    })
}

struct RawCameraData {
    model_name: Option<String>,
    static_k: Option<Vec<f64>>,
    static_res: Option<Vec<f64>>,
    static_coeffs: Option<Vec<f64>>,
    temporal_k: BTreeMap<i64, Vec<f64>>,
    temporal_res: BTreeMap<i64, Vec<f64>>,
    temporal_coeffs: BTreeMap<i64, Vec<f64>>,
}

fn collect_typed_pinhole(
    chunk: &Chunk,
    tl: TimelineName,
    window: (i64, i64),
    k_comp: ComponentIdentifier,
    res_comp: ComponentIdentifier,
    dist_comp: ComponentIdentifier,
    out: &mut RawCameraData,
) -> Result<()> {
    for ((time, _), projections) in chunk
        .iter_component_indices(tl, k_comp)
        .zip(chunk.iter_component::<PinholeProjection>(k_comp))
    {
        let t = time.as_i64();
        if (window.0..=window.1).contains(&t)
            && let Some(proj) = projections.as_slice().first()
        {
            out.temporal_k
                .insert(t, proj.0.0.into_iter().map(f64::from).collect());
        }
    }
    for ((time, _), resolutions) in chunk
        .iter_component_indices(tl, res_comp)
        .zip(chunk.iter_component::<Resolution>(res_comp))
    {
        let t = time.as_i64();
        if (window.0..=window.1).contains(&t)
            && let Some(res) = resolutions.as_slice().first()
        {
            out.temporal_res
                .insert(t, vec![f64::from(res.0.x()), f64::from(res.0.y())]);
        }
    }
    // `simplecv.components.DistortionCoefficients` is a custom float list component (no SDK type).
    if let Some(list) = chunk.components().get_array(dist_comp)
        && let Some(time_col) = chunk
            .timelines()
            .iter()
            .find(|(name, _)| **name == tl)
            .map(|(_, c)| c)
    {
        for (row, &t) in time_col.times_raw().iter().enumerate() {
            if (window.0..=window.1).contains(&t) && row < list.len() && !list.is_null(row) {
                out.temporal_coeffs
                    .insert(t, flat_values(&list.value(row))?);
            }
        }
    }
    Ok(())
}

async fn load_raw_camera_data(
    segment: &mut Segment,
    statics: &Statics,
    cam_path: &str,
    timeline: &str,
    window: (i64, i64),
) -> Result<RawCameraData> {
    let pinhole = format!("{cam_path}/pinhole");
    let k_comp = RerunPinhole::descriptor_image_from_camera().component;
    let res_comp = RerunPinhole::descriptor_resolution().component;
    let dist_comp = ComponentIdentifier::from_static_str(DISTORTION_COEFFS_COMP);

    let model_name = optional_string(statics, &format!("{pinhole}:{DISTORTION_MODEL_COMP}"))?.or(
        optional_string(statics, &format!("{cam_path}:camera_model"))?,
    );
    let static_k = statics
        .get(&format!("{pinhole}:{k_comp}"))
        .map(flat_values)
        .transpose()?;
    let static_res = statics
        .get(&format!("{pinhole}:{res_comp}"))
        .map(flat_values)
        .transpose()?;
    let static_coeffs = statics
        .get(&format!("{pinhole}:{dist_comp}"))
        .map(flat_values)
        .transpose()?;

    let mut data = RawCameraData {
        model_name,
        static_k,
        static_res,
        static_coeffs,
        temporal_k: BTreeMap::new(),
        temporal_res: BTreeMap::new(),
        temporal_coeffs: BTreeMap::new(),
    };

    let mut queries = Vec::new();
    if data.static_k.is_none() {
        queries.push((pinhole.as_str(), k_comp));
    }
    if data.static_res.is_none() {
        queries.push((pinhole.as_str(), res_comp));
    }
    let needs_coeffs =
        data.model_name.as_deref() != Some("pinhole") || data.static_coeffs.is_some();
    if needs_coeffs && data.static_coeffs.is_none() {
        queries.push((pinhole.as_str(), dist_comp));
    }
    if !queries.is_empty() {
        let tl = TimelineName::try_new(timeline).context("empty timeline name")?;
        let ids = segment.temporal_ids_in(&queries, timeline, window);
        segment
            .fetch(&ids, |chunk| {
                collect_typed_pinhole(&chunk, tl, window, k_comp, res_comp, dist_comp, &mut data)
            })
            .await?;
    }
    Ok(data)
}

/// Load a camera's static or moving-K calibration series (`median_rows` fixes per-camera distortion
/// so GPU projection shaders compile once while per-frame `(fx, fy, cx, cy)` uses latest-at).
pub async fn load_camera_series(
    segment: &mut Segment,
    statics: &Statics,
    cam_path: &str,
    timeline: &str,
    window: (i64, i64),
    force_pinhole: bool,
) -> Result<CameraSeries> {
    let data = load_raw_camera_data(segment, statics, cam_path, timeline, window).await?;
    let resolved_coeffs = if let Some(sc) = &data.static_coeffs {
        sc.clone()
    } else if !data.temporal_coeffs.is_empty() {
        let rows: Vec<Vec<f64>> = data.temporal_coeffs.values().cloned().collect();
        median_rows(&rows)?.0
    } else {
        Vec::new()
    };

    if let (Some(k), Some(res)) = (&data.static_k, &data.static_res) {
        let cam = build_camera_track(
            k,
            res,
            data.model_name.as_deref(),
            &resolved_coeffs,
            force_pinhole,
        )?;
        return Ok(CameraSeries {
            static_cam: Some(cam),
            temporal: Vec::new(),
        });
    }

    let mut temporal = Vec::with_capacity(data.temporal_k.len());
    for (t, k) in &data.temporal_k {
        let res = data
            .temporal_res
            .range(..=*t)
            .next_back()
            .map(|(_, r)| r)
            .or(data.static_res.as_ref())
            .with_context(|| format!("{cam_path}/pinhole: missing resolution at t={t}"))?;
        let cam = build_camera_track(
            k,
            res,
            data.model_name.as_deref(),
            &resolved_coeffs,
            force_pinhole,
        )?;
        temporal.push((*t, cam));
    }
    Ok(CameraSeries {
        static_cam: None,
        temporal,
    })
}

/// Load static (or median-summarised over `window`) intrinsics for one or more cameras.
/// Used directly by `slam_rs::catalog::reader` so there is one intrinsics loader in the monorepo.
pub async fn load_static_intrinsics(
    segment: &mut Segment,
    statics: &Statics,
    cameras: &[String],
    timeline: &str,
    window: (i64, i64),
) -> Result<Vec<StaticIntrinsics>> {
    let mut result = Vec::with_capacity(cameras.len());
    for camera in cameras {
        let pinhole = format!("{camera}/pinhole");
        let data = load_raw_camera_data(segment, statics, camera, timeline, window).await?;
        let Some(distortion_model) = data.model_name else {
            bail!("missing static {pinhole}:{DISTORTION_MODEL_COMP}");
        };
        let resolve = |name: &str,
                       static_val: Option<Vec<f64>>,
                       temporal: &BTreeMap<i64, Vec<f64>>|
         -> Result<Vec<f64>> {
            if let Some(v) = static_val {
                return Ok(v);
            }
            ensure!(
                !temporal.is_empty(),
                "{pinhole}: no {name}, neither static nor in the replayed frames"
            );
            let rows: Vec<Vec<f64>> = temporal.values().cloned().collect();
            let (median, deviation) = median_rows(&rows)?;
            if deviation > 0.0 {
                eprintln!(
                    "catalog: {pinhole}: {name} changes per frame; the median of {} frames is used (largest deviation {deviation:.3e})",
                    rows.len()
                );
            }
            Ok(median)
        };
        let k = resolve("Pinhole:image_from_camera", data.static_k, &data.temporal_k)?;
        let resolution = resolve("Pinhole:resolution", data.static_res, &data.temporal_res)?;
        ensure!(
            k.len() == 9 && resolution.len() == 2,
            "{pinhole}: malformed intrinsics"
        );
        let has_coefficients = distortion_model != "pinhole"
            || data.static_coeffs.is_some()
            || !data.temporal_coeffs.is_empty();
        let coefficients = if has_coefficients {
            resolve(
                DISTORTION_COEFFS_COMP,
                data.static_coeffs,
                &data.temporal_coeffs,
            )?
        } else {
            Vec::new()
        };
        result.push(StaticIntrinsics {
            camera: camera.clone(),
            image_from_camera: std::array::from_fn(|i| k[i]),
            resolution_wh: [resolution[0], resolution[1]],
            distortion_model,
            coefficients,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_rows_handles_odd_even_and_deviation() -> Result<()> {
        let (med, dev) = median_rows(&[vec![1.0, 10.0], vec![2.0, 20.0], vec![4.0, 30.0]])?;
        assert_eq!(med, vec![2.0, 20.0]);
        assert!((dev - 10.0).abs() < 1e-12);
        let (med_even, _) = median_rows(&[vec![1.0], vec![3.0]])?;
        assert_eq!(med_even, vec![2.0]);
        Ok(())
    }
}
