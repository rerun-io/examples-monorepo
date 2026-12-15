//! Depth-initialized Gaussian seeding, render-error probability map, and voxel occupancy dedup.

use crate::{
    camera::build_brush_camera,
    dataset::{DatasetManifest, LoadedFrame, mat4_from_row_major},
};
use brush_render::{kernels::camera_model::CameraModel, sh::rgb_to_sh};
use rand::Rng;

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
    seed_with_stride(m, f, render, grid, limit, 1, rng)
}

pub(crate) fn seed_with_stride(
    m: &DatasetManifest,
    f: &LoadedFrame,
    render: Option<&[f32]>,
    grid: &mut Occupancy,
    limit: usize,
    stride: usize,
    rng: &mut impl Rng,
) -> Vec<Seed> {
    seed_with_stride_and_mask(m, f, render, None, grid, limit, stride, rng)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn seed_with_stride_and_mask(
    m: &DatasetManifest,
    f: &LoadedFrame,
    render: Option<&[f32]>,
    lens_mask: Option<&[u8]>,
    grid: &mut Occupancy,
    limit: usize,
    stride: usize,
    rng: &mut impl Rng,
) -> Vec<Seed> {
    let stride = stride.max(1);
    let rgb = Lens {
        focal: Vec2::new(m.fx as f32, m.fy as f32),
        center: Vec2::new(m.cx as f32, m.cy as f32),
        model: build_brush_camera(m, f.position, f.rotation).camera_model,
    };
    let (depth, extrinsics) = if let Some(d) = &m.depth_camera {
        // DepthCameraSpec carries no separate distortion coefficients.
        let mut spec = m.clone();
        spec.camera_model = d.camera_model;
        (
            Lens {
                focal: Vec2::new(d.fx as f32, d.fy as f32),
                center: Vec2::new(d.cx as f32, d.cy as f32),
                model: build_brush_camera(&spec, f.position, f.rotation).camera_model,
            },
            mat4_from_row_major(&d.cam_t_depth_cam),
        )
    } else {
        (rgb, Mat4::IDENTITY)
    };
    let mut candidates = Vec::new();
    let dw = f.depth_width as usize;
    let dh = f.depth_height as usize;
    for y in (0..dh).step_by(stride) {
        let row_off = y * dw;
        for x in (0..dw).step_by(stride) {
            let i = row_off + x;
            let z = f.depth_m[i];
            if !(z > 0. && z.is_finite()) {
                continue;
            }
            let uv = Vec2::new(x as f32, y as f32);
        let Some(point) = depth.unproject(uv, z) else {
            continue;
        };
        let cam = extrinsics.transform_point3(point);
        if !cam.is_finite() || cam.z <= 0. {
            continue;
        }
        let index = if m.depth_camera.is_none() {
            i
        } else {
            let xy = (rgb.center + rgb.focal * rgb.distort(cam.truncate() / cam.z)).round();
            if !xy.is_finite()
                || xy.min_element() < 0.
                || xy.x >= f.width as f32
                || xy.y >= f.height as f32
            {
                continue;
            }
            (xy.y as u32 * f.width + xy.x as u32) as usize
        };
        if let Some(mask) = lens_mask
            && mask[index] == 0
        {
            continue;
        }
        let color = Vec3::new(
            f.rgb[3 * index] as f32,
            f.rgb[3 * index + 1] as f32,
            f.rgb[3 * index + 2] as f32,
        ) / 255.;
        let weight = render.map_or(1., |image| {
            let pixel = &image[4 * index..];
            let error = (Vec3::from_slice(pixel) - color).abs().element_sum() / 3.;
            error + if pixel[3] < 0.5 { 1. } else { 0. }
        });
        if weight <= 0. {
            continue;
        }
        // Exponential races sample without replacement proportional to error.
        let rank = -rng.random::<f32>().ln() / weight;
            candidates.push((
                rank,
                Seed {
                    mean: f.rotation * cam + f.position,
                    dc: rgb_to_sh(color),
                    log_scale: (1.5 * z / depth.focal.x).clamp(0.005, 0.25).ln(),
                    anchor_id: f.record.frame_id,
                },
            ));
        }
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    candidates
        .into_iter()
        .map(|(_, s)| s)
        .filter(|s| grid.insert(s.mean))
        .take(limit)
        .collect()
}

/// Warp rectified stereo depth into a raw-camera `[H * W]` inverse-depth (`1 / z`) map.
/// Invalid or masked pixels carry `0.0`.
pub(crate) fn warp_depth_to_raw_inv_depth(
    m: &DatasetManifest,
    f: &LoadedFrame,
    lens_mask: Option<&[u8]>,
) -> Vec<f32> {
    let w = m.width as usize;
    let h = m.height as usize;
    let mut inv_depth = vec![0.0_f32; w * h];
    let rgb = Lens {
        focal: Vec2::new(m.fx as f32, m.fy as f32),
        center: Vec2::new(m.cx as f32, m.cy as f32),
        model: build_brush_camera(m, f.position, f.rotation).camera_model,
    };
    let (depth, extrinsics) = if let Some(d) = &m.depth_camera {
        let mut spec = m.clone();
        spec.camera_model = d.camera_model;
        (
            Lens {
                focal: Vec2::new(d.fx as f32, d.fy as f32),
                center: Vec2::new(d.cx as f32, d.cy as f32),
                model: build_brush_camera(&spec, f.position, f.rotation).camera_model,
            },
            mat4_from_row_major(&d.cam_t_depth_cam),
        )
    } else {
        (rgb, Mat4::IDENTITY)
    };
    let dw = f.depth_width as usize;
    let dh = f.depth_height as usize;
    for y in 0..dh {
        let row_off = y * dw;
        for x in 0..dw {
            let z = f.depth_m[row_off + x];
            if !(z > 0.1 && z.is_finite()) {
                continue;
            }
            let Some(point) = depth.unproject(Vec2::new(x as f32, y as f32), z) else {
                continue;
            };
            let cam = extrinsics.transform_point3(point);
            if !cam.is_finite() || cam.z <= 0.1 {
                continue;
            }
            let index = if m.depth_camera.is_none() {
                row_off + x
            } else {
                let xy = (rgb.center + rgb.focal * rgb.distort(cam.truncate() / cam.z)).round();
                if !xy.is_finite()
                    || xy.min_element() < 0.
                    || xy.x >= m.width as f32
                    || xy.y >= m.height as f32
                {
                    continue;
                }
                xy.y as usize * w + xy.x as usize
            };
            if let Some(mask) = lens_mask
                && mask[index] == 0
            {
                continue;
            }
            let inv_z = 1.0 / cam.z;
            // Keep nearest surface when multiple depth pixels project to the same raw pixel.
            if inv_z > inv_depth[index] {
                inv_depth[index] = inv_z;
            }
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
