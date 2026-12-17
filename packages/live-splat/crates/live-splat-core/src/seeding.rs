//! Depth-initialized and depth-free Gaussian seeding over canonical `kornia-staging-3d` cameras.

use crate::{
    camera::FrameCamera,
    frame::{DepthObservation, DepthScaleKind, PosedFrame},
};
use brush_render::sh::rgb_to_sh;
use glam::{Mat4, Quat, Vec3};
use rand::{Rng, RngExt};
use std::collections::{HashMap, HashSet};

pub struct Occupancy {
    size: f32,
    cells: HashSet<(i32, i32, i32)>,
}

impl Occupancy {
    pub fn new(size: f32) -> Self {
        assert!(size.is_finite() && size > 0.);
        Self {
            size,
            cells: HashSet::new(),
        }
    }

    pub fn insert(&mut self, p: Vec3) -> bool {
        let v = (p / self.size).floor().as_ivec3();
        self.cells.insert((v.x, v.y, v.z))
    }
}

/// Apply rigid loop-closure delta `new_world_T_cam * inverse(old_world_T_cam)` to anchored splats.
pub fn apply_anchor_pose_update(
    means: &mut [Vec3],
    rotations: &mut [Quat],
    anchor_ids: &[u32],
    anchor_id: u32,
    delta_world_t: Mat4,
) {
    assert_eq!(means.len(), rotations.len());
    assert_eq!(means.len(), anchor_ids.len());
    let (_, r, _) = delta_world_t.to_scale_rotation_translation();
    for ((p, q), &id) in means.iter_mut().zip(rotations).zip(anchor_ids) {
        if id == anchor_id {
            *p = delta_world_t.transform_point3(*p);
            *q = (r * *q).normalize();
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Seed {
    pub mean: Vec3,
    pub dc: Vec3,
    pub log_scale: f32,
    pub anchor_id: u32,
}

struct Ray {
    depth_index: usize,
    direction: Vec3,
    rgb_index: usize,
}

pub(crate) struct SeedRays {
    rays: Vec<Ray>,
    rgb: FrameCamera,
    translation: Vec3,
    focal: f32,
}

fn project_to_index(cam: &FrameCamera, p: Vec3) -> Option<usize> {
    if p.z <= 0.0 || !p.is_finite() {
        return None;
    }
    let uv = cam.project([f64::from(p.x), f64::from(p.y), f64::from(p.z)])?;
    let x = uv[0].round();
    let y = uv[1].round();
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x >= f64::from(cam.width)
        || y >= f64::from(cam.height)
    {
        return None;
    }
    Some((y as u32 * cam.width + x as u32) as usize)
}

impl SeedRays {
    pub(crate) fn new(
        rgb: FrameCamera,
        depth: FrameCamera,
        rgb_t_depth: Mat4,
        stride: usize,
    ) -> Self {
        let translation = rgb_t_depth.w_axis.truncate();
        let coincident = translation.length_squared() < 1e-12;
        let same_camera =
            coincident && rgb == depth && rgb_t_depth.abs_diff_eq(Mat4::IDENTITY, 1e-6);
        let stride = stride.max(1);
        let mut rays = Vec::new();
        for y in (0..depth.height).step_by(stride) {
            for x in (0..depth.width).step_by(stride) {
                let Some(ray) = depth.unproject_z1([f64::from(x), f64::from(y)]) else {
                    continue;
                };
                let direction = rgb_t_depth.transform_vector3(ray);
                let depth_index = (y * depth.width + x) as usize;
                let rgb_index = if same_camera {
                    depth_index
                } else if coincident {
                    let Some(i) = project_to_index(&rgb, direction) else {
                        continue;
                    };
                    i
                } else {
                    depth_index
                };
                rays.push(Ray {
                    depth_index,
                    direction,
                    rgb_index,
                });
            }
        }
        let (fx, _, _, _) = depth.intrinsics_xy();
        Self {
            rays,
            rgb,
            translation,
            focal: fx as f32,
        }
    }

    fn samples<'a>(
        &'a self,
        depth_m: &'a [f32],
        confidence: Option<&'a [u8]>,
        min_confidence: u8,
        mask: Option<&'a [u8]>,
        scale: f32,
    ) -> impl Iterator<Item = (usize, Vec3, f32)> + 'a {
        let coincident = self.translation.length_squared() < 1e-12;
        self.rays.iter().filter_map(move |r| {
            if let Some(conf) = confidence
                && conf[r.depth_index] < min_confidence
            {
                return None;
            }
            let z = depth_m[r.depth_index] * scale;
            if !(z > 0. && z.is_finite()) {
                return None;
            }
            let cam = r.direction * z + self.translation;
            if !cam.is_finite() || cam.z <= 0. {
                return None;
            }
            let i = if coincident {
                r.rgb_index
            } else {
                project_to_index(&self.rgb, cam)?
            };
            if mask.is_some_and(|m| m[i] == 0) {
                return None;
            }
            Some((i, cam, z))
        })
    }
}

/// Cache of ray lookup tables keyed by quantized `(rgb_camera, depth_camera, rgb_t_depth, stride)`.
/// Static-K rigs hit the cache on every frame; moving-K rigs (ARKitScenes) refresh lazily.
type SeedRayKey = ([u64; 21], [u64; 21], [u32; 16], usize);

#[derive(Default)]
pub(crate) struct SeedRayCache {
    entries: HashMap<SeedRayKey, SeedRays>,
}

impl SeedRayCache {
    pub(crate) fn get_or_build(
        &mut self,
        rgb: FrameCamera,
        depth: FrameCamera,
        rgb_t_depth: Mat4,
        stride: usize,
    ) -> &SeedRays {
        let mut mat_bits = [0u32; 16];
        for (dst, v) in mat_bits.iter_mut().zip(rgb_t_depth.to_cols_array()) {
            *dst = v.to_bits();
        }
        let key = (rgb.cache_key(), depth.cache_key(), mat_bits, stride.max(1));
        if !self.entries.contains_key(&key) && self.entries.len() >= 64 {
            self.entries.clear();
        }
        self.entries
            .entry(key)
            .or_insert_with(|| SeedRays::new(rgb, depth, rgb_t_depth, stride))
    }
}

/// Robust median scale alignment of `RelativeAffine` mono depth against sparse landmarks.
pub(crate) fn estimate_relative_scale(
    obs: &DepthObservation,
    depth_m: &[f32],
    sparse_world: Option<&[Vec3]>,
    frame: &PosedFrame,
) -> f32 {
    if obs.scale_kind == DepthScaleKind::Metric {
        return 1.0;
    }
    let Some(points) = sparse_world.filter(|p| !p.is_empty()) else {
        return 1.0;
    };
    let inv_rot = frame.rotation.inverse();
    let depth_t_rgb = obs.rgb_t_depth.inverse();
    let mut ratios = Vec::new();
    for &pw in points {
        let p_rgb = inv_rot * (pw - frame.position);
        let p_dep = depth_t_rgb.transform_point3(p_rgb);
        if p_dep.z <= obs.min_depth_m {
            continue;
        }
        if let Some(idx) = project_to_index(&obs.camera, p_dep) {
            let z_pred = depth_m[idx];
            if z_pred > 1e-3 && z_pred.is_finite() {
                ratios.push(p_dep.z / z_pred);
            }
        }
    }
    if ratios.len() < 8 {
        return 1.0;
    }
    let mid = ratios.len() / 2;
    ratios.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    ratios[mid].clamp(0.05, 20.0)
}

pub(crate) fn seed_from_depth(
    rays: &SeedRays,
    f: &PosedFrame,
    obs: &DepthObservation,
    render: Option<(&[f32], u32, u32)>,
    lens_mask: Option<&[u8]>,
    grid: &mut Occupancy,
    limit: usize,
    rng: &mut impl Rng,
) -> Vec<Seed> {
    let depth_m = &obs.depth_m;
    let scale = estimate_relative_scale(obs, depth_m, f.sparse_points.as_deref(), f);
    let mut candidates = Vec::with_capacity(rays.rays.len());
    for (index, cam, z) in rays.samples(
        depth_m,
        obs.confidence.as_deref(),
        obs.min_confidence,
        lens_mask,
        scale,
    ) {
        let color = Vec3::new(
            f.rgb[3 * index] as f32,
            f.rgb[3 * index + 1] as f32,
            f.rgb[3 * index + 2] as f32,
        ) / 255.;
        let weight = render.map_or(1., |(image, w, h)| {
            let x = index as u32 % f.width() * w / f.width();
            let y = index as u32 / f.width() * h / f.height();
            let pixel = &image[4 * (y * w + x) as usize..];
            let error = (Vec3::from_slice(pixel) - color).abs().element_sum() / 3.;
            error + if pixel[3] < 0.5 { 1. } else { 0. }
        });
        if weight <= 0. {
            continue;
        }
        let rank = -rng.random::<f32>().ln() / weight;
        candidates.push((rank, cam, z, color));
    }
    let mut result = Vec::new();
    let mut rest = candidates.as_mut_slice();
    let mut prefix_size = limit.saturating_mul(2).max(128);
    while !rest.is_empty() && result.len() < limit {
        let n = rest.len().min(prefix_size);
        prefix_size = prefix_size.saturating_mul(2);
        if n < rest.len() {
            rest.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0));
        }
        let (prefix, tail) = rest.split_at_mut(n);
        prefix.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, cam, z, color) in prefix.iter() {
            let mean = f.rotation * cam + f.position;
            if grid.insert(mean) {
                result.push(Seed {
                    mean,
                    dc: rgb_to_sh(color),
                    log_scale: (1.5 * z / rays.focal).clamp(0.005, 0.25).ln(),
                    anchor_id: f.frame_id,
                });
                if result.len() == limit {
                    break;
                }
            }
        }
        rest = tail;
    }
    result
}

/// Depth-free seeding from sparse 3D SLAM landmarks (or uniform frustum shells when landmarks are absent).
pub(crate) fn seed_depth_free(
    f: &PosedFrame,
    lens_mask: Option<&[u8]>,
    grid: &mut Occupancy,
    limit: usize,
    rng: &mut impl Rng,
) -> Vec<Seed> {
    let mut out = Vec::new();
    let (fx, _, _, _) = f.camera.intrinsics_xy();
    let focal = fx as f32;
    if let Some(points) = f.sparse_points.as_deref() {
        let inv_rot = f.rotation.inverse();
        for &pw in points {
            let cam = inv_rot * (pw - f.position);
            if cam.z <= 0.1 || !cam.is_finite() {
                continue;
            }
            let Some(idx) = project_to_index(&f.camera, cam) else {
                continue;
            };
            if lens_mask.is_some_and(|m| m[idx] == 0) {
                continue;
            }
            if grid.insert(pw) {
                let color = Vec3::new(
                    f.rgb[3 * idx] as f32,
                    f.rgb[3 * idx + 1] as f32,
                    f.rgb[3 * idx + 2] as f32,
                ) / 255.;
                out.push(Seed {
                    mean: pw,
                    dc: rgb_to_sh(color),
                    log_scale: (3.0 * cam.z / focal).clamp(0.01, 0.35).ln(),
                    anchor_id: f.frame_id,
                });
                if out.len() >= limit {
                    return out;
                }
            }
        }
    }
    if !out.is_empty() {
        return out;
    }
    // Pure photometric fallback: seed stratified frustum points across log-spaced depths [0.8m, 6.0m].
    let target = limit.min(2048);
    let mut attempts = 0usize;
    while out.len() < target && attempts < target * 4 {
        attempts += 1;
        let x = rng.random_range(0..f.width());
        let y = rng.random_range(0..f.height());
        let idx = (y * f.width() + x) as usize;
        if lens_mask.is_some_and(|m| m[idx] == 0) {
            continue;
        }
        let Some(ray) = f.camera.unproject_z1([f64::from(x), f64::from(y)]) else {
            continue;
        };
        let z = (0.8_f32.ln() + rng.random::<f32>() * (6.0_f32.ln() - 0.8_f32.ln())).exp();
        let mean = f.rotation * (ray * z) + f.position;
        if grid.insert(mean) {
            let color = Vec3::new(
                f.rgb[3 * idx] as f32,
                f.rgb[3 * idx + 1] as f32,
                f.rgb[3 * idx + 2] as f32,
            ) / 255.;
            out.push(Seed {
                mean,
                dc: rgb_to_sh(color),
                log_scale: (4.0 * z / focal).clamp(0.02, 0.35).ln(),
                anchor_id: f.frame_id,
            });
        }
    }
    out
}

/// Build an inverse-depth target (`1 / z`, `0.0` = invalid) at the depth camera's native resolution
/// when coarser than RGB, or warped onto RGB when matching resolution.
pub(crate) fn build_inv_depth_target(
    rays: &SeedRays,
    f: &PosedFrame,
    obs: &DepthObservation,
    lens_mask: Option<&[u8]>,
) -> (FrameCamera, Vec<f32>, Vec<f32>) {
    let depth_m = &obs.depth_m;
    let scale = estimate_relative_scale(obs, depth_m, f.sparse_points.as_deref(), f);
    let coarse = obs.camera.width < f.width()
        && obs.camera.height < f.height()
        && obs.rgb_t_depth.abs_diff_eq(Mat4::IDENTITY, 1e-5);
    if coarse {
        let n = (obs.camera.width * obs.camera.height) as usize;
        let mut inv = vec![0.0_f32; n];
        let mut weights = vec![0.0_f32; n];
        for i in 0..n {
            let conf_w = match obs.confidence.as_deref() {
                Some(c) if c[i] < obs.min_confidence => continue,
                Some(c) => f32::from(c[i]).max(1.0) / 2.0,
                None => 1.0,
            };
            let z = depth_m[i] * scale;
            if z > obs.min_depth_m && z <= obs.max_depth_m && z.is_finite() {
                inv[i] = 1.0 / z;
                weights[i] = conf_w.min(1.0);
            }
        }
        return (obs.camera, inv, weights);
    }
    let n = (f.width() * f.height()) as usize;
    let mut inv = vec![0.0_f32; n];
    let mut weights = vec![0.0_f32; n];
    for (index, cam, z) in rays.samples(
        depth_m,
        obs.confidence.as_deref(),
        obs.min_confidence,
        lens_mask,
        scale,
    ) {
        if z > obs.min_depth_m && cam.z > 0.1 {
            let d = 1.0 / cam.z;
            if d > inv[index] {
                inv[index] = d;
                weights[index] = 1.0;
            }
        }
    }
    (f.camera, inv, weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::LegacyModelTag;
    use crate::frame::FrameSplit;
    use rand::SeedableRng;

    #[test]
    fn voxel_dedup() {
        let mut grid = Occupancy::new(0.05);
        assert!(grid.insert(Vec3::ZERO));
        assert!(!grid.insert(Vec3::splat(0.049)));
        assert!(grid.insert(Vec3::splat(-0.001)));
    }

    #[test]
    fn confidence_gating_and_coarse_lidar_seeding() {
        let rgb_cam = FrameCamera::pinhole(4, 4, 40.0, 40.0, 2.0, 2.0).unwrap();
        let dep_cam = FrameCamera::pinhole(2, 2, 20.0, 20.0, 1.0, 1.0).unwrap();
        let obs = DepthObservation {
            depth_m: vec![2.0, 2.0, 2.0, 2.0],
            camera: dep_cam,
            rgb_t_depth: Mat4::IDENTITY,
            confidence: Some(vec![0, 2, 1, 0]),
            min_confidence: 1,
            min_depth_m: 0.1,
            max_depth_m: 20.0,
            scale_kind: DepthScaleKind::Metric,
        };
        let frame = PosedFrame {
            frame_id: 7,
            seq_index: 0,
            timestamp_ns: 0,
            split: FrameSplit::Train,
            rgb: vec![200; 4 * 4 * 3],
            camera: rgb_cam,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            depth: Some(obs.clone()),
            sparse_points: None,
            pose_source: "arkit".into(),
        };
        let mut cache = SeedRayCache::default();
        let rays = cache.get_or_build(rgb_cam, dep_cam, Mat4::IDENTITY, 1);
        let mut grid = Occupancy::new(0.01);
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
        let seeds = seed_from_depth(rays, &frame, &obs, None, None, &mut grid, 16, &mut rng);
        assert_eq!(seeds.len(), 2, "only confidence >= 1 pixels should seed");

        let (inv_cam, inv, weights) = build_inv_depth_target(rays, &frame, &obs, None);
        assert_eq!(inv_cam, dep_cam, "coarse depth stays at native depth res");
        assert_eq!(weights, vec![0.0, 1.0, 0.5, 0.0]);
        assert!((inv[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn depth_free_seeds_from_sparse_and_frustum_fallback() {
        let cam =
            FrameCamera::from_legacy(LegacyModelTag::Pinhole, 32, 32, 25.0, 25.0, 16.0, 16.0, &[])
                .unwrap();
        let mut frame = PosedFrame {
            frame_id: 1,
            seq_index: 0,
            timestamp_ns: 0,
            split: FrameSplit::Train,
            rgb: vec![128; 32 * 32 * 3],
            camera: cam,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            depth: None,
            sparse_points: Some(vec![Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.2, -0.1, 3.0)]),
            pose_source: "slam".into(),
        };
        let mut grid = Occupancy::new(0.05);
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
        let sparse = seed_depth_free(&frame, None, &mut grid, 64, &mut rng);
        assert_eq!(sparse.len(), 2);

        frame.sparse_points = None;
        let mut grid2 = Occupancy::new(0.05);
        let fallback = seed_depth_free(&frame, None, &mut grid2, 64, &mut rng);
        assert_eq!(fallback.len(), 64);
    }
}
