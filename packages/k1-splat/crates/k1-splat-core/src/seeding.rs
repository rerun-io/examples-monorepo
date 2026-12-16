//! Depth-initialized Gaussian seeding, render-error probability map, and voxel occupancy dedup.

use crate::{
    camera::build_brush_camera,
    dataset::{DatasetManifest, LoadedFrame, mat4_from_row_major},
};
use brush_render::{kernels::camera_model::CameraModel, sh::rgb_to_sh};
use rand::{Rng, RngExt};

use glam::{Mat4, Quat, Vec2, Vec3};
use std::collections::HashSet;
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

/// delta_world_t = new_world_T_cam * inverse(old_world_T_cam).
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
struct Lens {
    focal: Vec2,
    center: Vec2,
    model: CameraModel,
}
impl Lens {
    fn distort(self, p: Vec2) -> Vec2 {
        let r = p.length_squared();
        match self.model {
            CameraModel::Pinhole => p,
            CameraModel::KannalaBrandt4(k) => {
                if r < 1e-12 {
                    return p;
                }
                let theta = r.sqrt().atan();
                let t = theta * theta;
                p * (theta / r.sqrt() * (1. + t * (k.k1 + t * (k.k2 + t * (k.k3 + t * k.k4)))))
            }
            CameraModel::RadialTangential8(k) => {
                let d = (1. + r * (k.k1 + r * (k.k2 + r * k.k3)))
                    / (1. + r * (k.k4 + r * (k.k5 + r * k.k6)));
                let tangent = Vec2::new(k.p2, k.p1);
                p * (d + 2. * p.dot(tangent)) + r * tangent
            }
            _ => unreachable!("model unavailable in K1 manifest"),
        }
    }
    fn unproject(self, uv: Vec2, z: f32) -> Option<Vec3> {
        let target = (uv - self.center) / self.focal;
        if matches!(self.model, CameraModel::Pinhole) {
            return Some(target.extend(1.) * z);
        }
        let mut p = target;
        // Invert the calibrated projection by Newton iteration. Reject rays outside
        // the invertible domain instead of using unconverged corner estimates.
        for _ in 0..15 {
            let projected = self.distort(p);
            let residual = projected - target;
            if residual.length_squared() < 1e-12 {
                return Some(p.extend(1.) * z);
            }
            let derivative = |axis| (self.distort(p + axis * 0.001) - projected) * 1000.;
            let j = glam::Mat2::from_cols(derivative(Vec2::X), derivative(Vec2::Y));
            if j.determinant() <= 1e-8 {
                return None;
            }
            p -= j.inverse() * residual;
        }
        None
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Seed {
    pub mean: Vec3,
    pub dc: Vec3,
    pub log_scale: f32,
    pub anchor_id: u32,
}

pub(crate) fn seed(
    m: &DatasetManifest,
    f: &LoadedFrame,
    render: Option<&[f32]>,
    grid: &mut Occupancy,
    limit: usize,
    rng: &mut impl Rng,
) -> Vec<Seed> {
    let rays = SeedRays::new(m, 1);
    seed_with_stride_and_mask(
        &rays,
        f,
        render.map(|p| (p, f.width, f.height)),
        None,
        grid,
        limit,
        rng,
    )
}

struct Ray {
    depth_index: usize,
    direction: Vec3,
    rgb_index: usize,
}

pub(crate) struct SeedRays {
    rays: Vec<Ray>,
    rgb: Lens,
    translation: Vec3,
    focal: f32,
}

impl SeedRays {
    pub(crate) fn new(m: &DatasetManifest, stride: usize) -> Self {
        let rgb = Lens {
            focal: Vec2::new(m.fx as f32, m.fy as f32),
            center: Vec2::new(m.cx as f32, m.cy as f32),
            model: build_brush_camera(m, Vec3::ZERO, Quat::IDENTITY).camera_model,
        };
        let (depth, extrinsics) = if let Some(d) = &m.depth_camera {
            // DepthCameraSpec carries no separate distortion coefficients.
            let mut spec = m.clone();
            spec.camera_model = d.camera_model;
            (
                Lens {
                    focal: Vec2::new(d.fx as f32, d.fy as f32),
                    center: Vec2::new(d.cx as f32, d.cy as f32),
                    model: build_brush_camera(&spec, Vec3::ZERO, Quat::IDENTITY).camera_model,
                },
                mat4_from_row_major(&d.cam_t_depth_cam),
            )
        } else {
            (rgb, Mat4::IDENTITY)
        };

        let translation = extrinsics.w_axis.truncate();
        let (w, h) = m
            .depth_camera
            .as_ref()
            .map_or((m.width, m.height), |d| (d.width, d.height));
        let stride = stride.max(1);
        let mut rays = Vec::new();
        for y in (0..h).step_by(stride) {
            for x in (0..w).step_by(stride) {
                let Some(ray) = depth.unproject(Vec2::new(x as f32, y as f32), 1.) else {
                    continue;
                };
                let direction = extrinsics.transform_vector3(ray);
                let depth_index = (y * w + x) as usize;
                // With coincident optical centers projection is independent of depth.
                let rgb_index = if m.depth_camera.is_some() && translation == Vec3::ZERO {
                    let Some(i) = rgb.project(direction, m.width, m.height) else {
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
        Self {
            rays,
            rgb,
            translation,
            focal: depth.focal.x,
        }
    }

    fn samples<'a>(
        &'a self,
        f: &'a LoadedFrame,
        mask: Option<&'a [u8]>,
    ) -> impl Iterator<Item = (usize, Vec3, f32)> + 'a {
        self.rays.iter().filter_map(move |r| {
            let z = f.depth_m[r.depth_index];
            if !(z > 0. && z.is_finite()) {
                return None;
            }
            let cam = r.direction * z + self.translation;
            if !cam.is_finite() || cam.z <= 0. {
                return None;
            }
            let i = if self.translation == Vec3::ZERO {
                r.rgb_index
            } else {
                self.rgb.project(cam, f.width, f.height)?
            };
            if mask.is_some_and(|m| m[i] == 0) {
                return None;
            }
            Some((i, cam, z))
        })
    }
}

impl Lens {
    fn project(self, cam: Vec3, w: u32, h: u32) -> Option<usize> {
        let xy = (self.center + self.focal * self.distort(cam.truncate() / cam.z)).round();
        if cam.z <= 0.
            || !xy.is_finite()
            || xy.min_element() < 0.
            || xy.x >= w as f32
            || xy.y >= h as f32
        {
            return None;
        }
        Some((xy.y as u32 * w + xy.x as u32) as usize)
    }
}

pub(crate) fn seed_with_stride_and_mask(
    rays: &SeedRays,
    f: &LoadedFrame,
    render: Option<(&[f32], u32, u32)>,
    lens_mask: Option<&[u8]>,
    grid: &mut Occupancy,
    limit: usize,
    rng: &mut impl Rng,
) -> Vec<Seed> {
    let mut candidates = Vec::with_capacity(rays.rays.len());
    for (index, cam, z) in rays.samples(f, lens_mask) {
        let color = Vec3::new(
            f.rgb[3 * index] as f32,
            f.rgb[3 * index + 1] as f32,
            f.rgb[3 * index + 2] as f32,
        ) / 255.;
        let weight = render.map_or(1., |(image, w, h)| {
            let x = index as u32 % f.width * w / f.width;
            let y = index as u32 / f.width * h / f.height;
            let pixel = &image[4 * (y * w + x) as usize..];
            let error = (Vec3::from_slice(pixel) - color).abs().element_sum() / 3.;
            error + if pixel[3] < 0.5 { 1. } else { 0. }
        });
        if weight <= 0. {
            continue;
        }
        // Exponential races sample without replacement proportional to error.
        let rank = -rng.random::<f32>().ln() / weight;

        candidates.push((rank, cam, z, color));
    }
    // Order only the prefix needed to fill the quota. Continue into the
    // remainder when collisions reject too many of the best candidates.
    let mut result = Vec::new();
    let mut rest = candidates.as_mut_slice();
    // Grow geometrically so a nearly occupied view cannot turn repeated
    // partitioning of the tail into quadratic work.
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
                    anchor_id: f.record.frame_id,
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

/// Warp rectified stereo depth into a raw-camera `[H * W]` inverse-depth (`1 / z`) map.
/// Invalid or masked pixels carry `0.0`.
pub(crate) fn warp_depth_to_raw_inv_depth(
    rays: &SeedRays,
    f: &LoadedFrame,
    lens_mask: Option<&[u8]>,
) -> Vec<f32> {
    let w = f.width as usize;
    let h = f.height as usize;
    let mut inv_depth = vec![0.0_f32; w * h];
    for (index, cam, z) in rays.samples(f, lens_mask) {
        if z > 0.1 && cam.z > 0.1 {
            inv_depth[index] = f32::max(inv_depth[index], 1. / cam.z);
        }
    }
    inv_depth
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn anchor_correction() {
        let old = Mat4::from_translation(Vec3::X);
        let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let new = Mat4::from_rotation_translation(q, Vec3::Z);
        let mut means = [2. * Vec3::X, Vec3::Y];
        let mut rotations = [Quat::from_rotation_x(0.4), Quat::IDENTITY];
        let expected = q * rotations[0];
        apply_anchor_pose_update(&mut means, &mut rotations, &[7, 8], 7, new * old.inverse());
        assert!(means[0].abs_diff_eq(Vec3::Y + Vec3::Z, 1e-5));
        assert!(rotations[0].abs_diff_eq(expected, 1e-5));
        assert_eq!((means[1], rotations[1]), (Vec3::Y, Quat::IDENTITY));
    }
    #[test]
    fn voxel_dedup() {
        let mut grid = Occupancy::new(0.05);
        assert!(grid.insert(Vec3::ZERO));
        assert!(!grid.insert(Vec3::splat(0.049)));
        assert!(grid.insert(Vec3::splat(-0.001)));
    }
    #[test]
    fn metric_unprojection() {
        let cam = Lens {
            focal: Vec2::splat(100.),
            center: Vec2::new(50., 60.),
            model: CameraModel::Pinhole,
        };
        assert_eq!(
            cam.unproject(Vec2::new(75., 10.), 2.),
            Some(Vec3::new(0.5, -1., 2.))
        );
        let fisheye = Lens {
            model: CameraModel::KannalaBrandt4(Default::default()),
            ..cam
        };
        let uv = cam.center + Vec2::X * 100. * std::f32::consts::FRAC_PI_4;
        assert!(
            fisheye
                .unproject(uv, 2.)
                .unwrap()
                .abs_diff_eq(Vec3::new(2., 0., 2.), 1e-4)
        );
    }
    #[test]
    fn stereo_seed_uses_rgb_pixel_and_world_pose() {
        use crate::dataset::FrameRecord;
        use rand::SeedableRng;
        let record:FrameRecord=serde_json::from_value(serde_json::json!({
        "seq_index":0,"timestamp_ns":0,"frame_id":12,"split":"train","image_path":"","depth_path":"",
        "world_T_cam":[1,0,0,0, 0,1,0,3, 0,0,1,0, 0,0,0,1],"pose_source":"test"
    })).unwrap();
        let m:DatasetManifest=serde_json::from_value(serde_json::json!({
        "dataset":"test","camera_model":"pinhole","width":2,"height":1,"fx":20,"fy":20,"cx":0,"cy":0,
        "baseline_m":0.1,"depth_source":"test","pose_source":"test","num_train":1,"num_holdout":0,
        "frames":[record],"depth_camera":{"camera_model":"pinhole","width":1,"height":1,"fx":20,"fy":20,"cx":0,"cy":0,
        "cam_T_depth_cam":[1,0,0,0.1, 0,1,0,0, 0,0,1,0, 0,0,0,1]}
    })).unwrap();
        let f = LoadedFrame {
            record,
            width: 2,
            height: 1,
            rgb: vec![0, 0, 0, 255, 0, 0],
            depth_m: vec![2.],
            depth_width: 1,
            depth_height: 1,
            position: 3. * Vec3::Y,
            rotation: Quat::IDENTITY,
        };
        let mut grid = Occupancy::new(0.05);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let mut rendered = [0., 0., 0., 0., 1., 0., 0., 1.];
        assert!(seed(&m, &f, Some(&rendered), &mut grid, 1, &mut rng).is_empty());
        rendered[7] = 0.2;
        let seeds = seed(&m, &f, Some(&rendered), &mut grid, 1, &mut rng);
        assert_eq!(seeds.len(), 1);
        assert_eq!(seeds[0].mean, Vec3::new(0.1, 3., 2.));
        assert_eq!(seeds[0].dc, rgb_to_sh(Vec3::X));
        assert_eq!(seeds[0].anchor_id, 12);
    }
    #[test]
    fn rt8_inverts_radial_and_tangential_distortion() {
        let lens = Lens {
            focal: Vec2::ONE,
            center: Vec2::ZERO,
            model: CameraModel::RadialTangential8(crate::camera::opencv_rt8_to_brush(&[
                0.4, 0., 0.02, 0.01, 0., 0.2, 0., 0.,
            ])),
        };
        let pixel = Vec2::new(0.55 / 1.05 + 0.0075, 0.005);
        assert!(
            lens.unproject(pixel, 2.)
                .unwrap()
                .abs_diff_eq(Vec3::new(1., 0., 2.), 1e-5)
        );
    }
}
