//! Camera models (Pinhole, KB4 fisheye, K1 RT8 rational_polynomial) and depth-to-3D unprojection.

use crate::dataset::{CameraModelKind, DatasetManifest, LoadedFrame, mat4_from_row_major};
use brush_render::camera::Camera;
use brush_render::kernels::camera_model::CameraModel;
use brush_render::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
use brush_render::kernels::camera_model::radial_tangential_8::RadialTangential8Params;
use glam::{DMat2, DVec2, DVec3};
use glam::{Quat, Vec2, Vec3};

/// Map OpenCV 8-coefficient rational_polynomial `[k1, k2, p1, p2, k3, k4, k5, k6]`
/// into Brush's `RadialTangential8Params { k1, k2, k3, k4, k5, k6, p1, p2 }`.
pub fn opencv_rt8_to_brush(dist: &[f64]) -> RadialTangential8Params {
    let get = |i: usize| dist.get(i).copied().unwrap_or(0.0) as f32;
    RadialTangential8Params {
        k1: get(0),
        k2: get(1),
        k3: get(4),
        k4: get(5),
        k5: get(6),
        k6: get(7),
        p1: get(2),
        p2: get(3),
    }
}

pub fn camera_model(manifest: &DatasetManifest) -> CameraModel {
    match manifest.camera_model {
        CameraModelKind::Pinhole => CameraModel::Pinhole,
        CameraModelKind::Kb4 => {
            let get = |i: usize| manifest.dist.get(i).copied().unwrap_or(0.0) as f32;
            CameraModel::KannalaBrandt4(KannalaBrandt4Params {
                k1: get(0),
                k2: get(1),
                k3: get(2),
                k4: get(3),
            })
        }
        CameraModelKind::Rt8 => CameraModel::RadialTangential8(opencv_rt8_to_brush(&manifest.dist)),
    }
}

pub fn build_brush_camera(manifest: &DatasetManifest, position: Vec3, rotation: Quat) -> Camera {
    let model = camera_model(manifest);
    let fov_x = brush_render::camera::focal_to_fov(manifest.fx, manifest.width, &model);
    let fov_y = brush_render::camera::focal_to_fov(manifest.fy, manifest.height, &model);
    let center_uv = Vec2::new(
        (manifest.cx / manifest.width as f64) as f32,
        (manifest.cy / manifest.height as f64) as f32,
    );
    Camera::new(position, rotation, fov_x, fov_y, center_uv, model)
}

/// Compatibility for Brush builds without patches/rt8-*.patch. The square
/// viewport opens Brush's angular cull and covariance clamp enough for the K1
/// X5 corners. Crop rows top..top+height after rendering. No resampling.
/// Patched Brush can use build_brush_camera and the native size directly.
pub fn k1_rt8_guard_band(mut camera: Camera, size: glam::UVec2) -> (Camera, glam::UVec2, u32) {
    assert!(matches!(
        camera.camera_model,
        CameraModel::RadialTangential8(_)
    ));
    assert!(size.x >= size.y);
    let top = (size.x - size.y) / 2;
    let fy = camera.focal(size).y;
    camera.center_uv.y = (camera.center(size).y + top as f32) / size.x as f32;
    camera.fov_y = brush_render::camera::focal_to_fov(fy as f64, size.x, &camera.camera_model);
    (camera, glam::UVec2::splat(size.x), top)
}

/// Angular radius and its derivative. Use the same rounded coefficients as Brush.
fn kb(theta: f64, p: KannalaBrandt4Params) -> (f64, f64) {
    let [a, b, c, d] = [p.k1, p.k2, p.k3, p.k4].map(f64::from);
    let s = theta * theta;
    (
        theta * (1. + s * (a + s * (b + s * (c + s * d)))),
        1. + s * (3. * a + s * (5. * b + s * (7. * c + s * 9. * d))),
    )
}

/// OpenCV rational distortion and full Jacobian, including decentering.
fn rt(q: DVec2, p: RadialTangential8Params) -> (DVec2, DMat2) {
    let s = q.length_squared();
    let [a, b, c, d, e, f] = [p.k1, p.k2, p.k3, p.k4, p.k5, p.k6].map(f64::from);
    let den = 1. + s * (d + s * (e + s * f));
    let radial = (1. + s * (a + s * (b + s * c))) / den;
    let dr = (a + s * (2. * b + 3. * c * s) - radial * (d + s * (2. * e + 3. * f * s))) / den;
    let t = DVec2::new(p.p2 as f64, p.p1 as f64);
    let scale = radial + 2. * q.dot(t);
    let col =
        |axis: DVec2| axis * scale + 2. * (q * (dr * q.dot(axis) + t.dot(axis)) + t * q.dot(axis));
    (
        q * scale + s * t,
        DMat2::from_cols(col(DVec2::X), col(DVec2::Y)),
    )
}

/// Project an RDF camera point. KB4 can see past the equator. No sensor clipping.
pub fn project_point(
    model: CameraModel,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    p: DVec3,
) -> Option<DVec2> {
    let xy = p.truncate();
    let q = match model {
        CameraModel::Pinhole if p.z > 0. => xy / p.z,
        CameraModel::RadialTangential8(k) if p.z > 0. => rt(xy / p.z, k).0,
        CameraModel::KannalaBrandt4(k) => {
            let theta = xy.length().atan2(p.z);
            if theta > brush_render::camera::max_render_theta(&model)
                || (xy == DVec2::ZERO && p.z <= 0.)
            {
                return None;
            }
            xy.normalize_or_zero() * kb(theta, k).0
        }
        _ => return None,
    };
    let pixel = q * DVec2::new(fx, fy) + DVec2::new(cx, cy);
    (pixel.is_finite() && p.is_finite()).then_some(pixel)
}

/// Unit ray. Divide by ray.z before multiplying by axial depth.
pub fn unproject_pixel(
    model: CameraModel,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    u: f64,
    v: f64,
) -> Option<DVec3> {
    inverse(
        model,
        brush_render::camera::max_render_theta(&model),
        DVec2::new((u - cx) / fx, (v - cy) / fy),
    )
}

fn inverse(model: CameraModel, limit: f64, target: DVec2) -> Option<DVec3> {
    if !target.is_finite() {
        return None;
    }
    match model {
        CameraModel::Pinhole => target.extend(1.).try_normalize(),
        CameraModel::KannalaBrandt4(k) => {
            let r = target.length();
            if r == 0. {
                return Some(DVec3::Z);
            }
            if r > kb(limit, k).0 {
                return None;
            }
            // Safeguarded Newton on the rising branch only.
            let (mut lo, mut hi) = (0., limit);
            let mut theta = r.min(hi);
            for _ in 0..48 {
                let (d, slope) = kb(theta, k);
                if (d - r).abs() < 1e-12 {
                    return Some((target * (theta.sin() / r)).extend(theta.cos()));
                }
                if d < r {
                    lo = theta;
                } else {
                    hi = theta;
                }
                let next = theta - (d - r) / slope;
                theta = if next > lo && next < hi {
                    next
                } else {
                    (lo + hi) * 0.5
                };
            }
            None
        }
        CameraModel::RadialTangential8(k) => {
            let mut q = target;
            for _ in 0..32 {
                let (pixel, j) = rt(q, k);
                if j.x_axis.x <= 0. || j.determinant() <= 1e-14 || !j.is_finite() {
                    return None;
                }
                let residual = pixel - target;
                if residual.length_squared() < 1e-24 {
                    return q.extend(1.).try_normalize();
                }
                q -= j.inverse() * residual;
            }
            None
        }
        CameraModel::ThinPrismFisheye(_) => None,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ColoredPoint {
    pub position: Vec3,
    pub rgb: [u8; 3],
}

/// Depth is optical Z in metres. OpenCV pixel centers are integers. Keep native
/// RGB bytes (nearest pixel), never interpolate across a foreground boundary.
pub fn backproject_depth_to_world(
    frame: &LoadedFrame,
    m: &DatasetManifest,
) -> anyhow::Result<Vec<ColoredPoint>> {
    use anyhow::ensure;
    let model = camera_model(m);
    let (w, h, fx, fy, cx, cy, depth_model, to_cam) = if let Some(d) = &m.depth_camera {
        ensure!(
            d.camera_model == CameraModelKind::Pinhole,
            "separate depth camera must be rectified"
        );
        (
            d.width,
            d.height,
            d.fx,
            d.fy,
            d.cx,
            d.cy,
            CameraModel::Pinhole,
            mat4_from_row_major(&d.cam_T_depth_cam),
        )
    } else {
        (
            m.width,
            m.height,
            m.fx,
            m.fy,
            m.cx,
            m.cy,
            model,
            glam::Mat4::IDENTITY,
        )
    };
    ensure!(
        (w, h) == (frame.depth_width, frame.depth_height)
            && frame.depth_m.len() == w as usize * h as usize,
        "depth dimensions disagree with calibration"
    );
    ensure!(
        (m.width, m.height) == (frame.width, frame.height)
            && frame.rgb.len() == m.width as usize * m.height as usize * 3,
        "RGB dimensions disagree with calibration"
    );
    let limit = brush_render::camera::max_render_theta(&depth_model);
    let mut points = Vec::new();
    for (i, &z) in frame.depth_m.iter().enumerate() {
        if !z.is_finite() || z <= 0. {
            continue;
        }
        let x = (i % w as usize) as f64;
        let y = (i / w as usize) as f64;
        let Some(ray) = inverse(depth_model, limit, DVec2::new((x - cx) / fx, (y - cy) / fy))
        else {
            continue;
        };
        if ray.z <= 0. {
            continue;
        }
        let p = to_cam.transform_point3((ray * (z as f64 / ray.z)).as_vec3());
        if !p.is_finite() {
            continue;
        }
        let index = if m.depth_camera.is_some() {
            let Some(uv) = project_point(model, m.fx, m.fy, m.cx, m.cy, p.as_dvec3()) else {
                continue;
            };
            let (u, v) = (uv.x.round(), uv.y.round());
            if !(0. ..m.width as f64).contains(&u) || !(0. ..m.height as f64).contains(&v) {
                continue;
            }
            v as usize * m.width as usize + u as usize
        } else {
            i
        };
        points.push(ColoredPoint {
            position: frame.rotation * p + frame.position,
            rgb: frame.rgb[3 * index..3 * index + 3].try_into().unwrap(),
        });
    }
    Ok(points)
}

/// Horizontal and vertical angular spans through the principal point, in degrees.
/// Use signed angles so a lens spanning more than 180 degrees keeps its extent.
pub fn compute_fov_coverage_deg(m: &DatasetManifest) -> Option<(f64, f64)> {
    let ray = |u, v| unproject_pixel(camera_model(m), m.fx, m.fy, m.cx, m.cy, u, v);
    let x = |p: DVec3| p.x.atan2(p.z);
    let y = |p: DVec3| p.y.atan2(p.z);
    Some((
        (x(ray(m.width as f64 - 0.5, m.cy)?) - x(ray(-0.5, m.cy)?)).to_degrees(),
        (y(ray(m.cx, m.height as f64 - 0.5)?) - y(ray(m.cx, -0.5)?)).to_degrees(),
    ))
}

/// Steradians of a circular field with the given full opening angle.
pub fn circular_solid_angle(deg: f64) -> f64 {
    4. * std::f64::consts::PI * (deg.to_radians() / 4.).sin().powi(2)
}

#[derive(Debug)]
pub struct CoverageComparison {
    pub native_sr: f64,
    pub rectified_sr: f64,
    pub native_pixels: usize,
    pub rectified_pixels: usize,
}
impl CoverageComparison {
    pub fn solid_angle_ratio(&self) -> f64 {
        self.native_sr / self.rectified_sr
    }
    pub fn pixel_ratio(&self) -> f64 {
        self.native_pixels as f64 / self.rectified_pixels as f64
    }
}

/// A valid pixel has four invertible corners. This is a geometric mask only:
/// the manifest does not describe mechanical occlusion or black borders.
pub fn compute_valid_fisheye_mask(m: &DatasetManifest) -> Vec<bool> {
    let mut mask = Vec::with_capacity(m.width as usize * m.height as usize);
    visit_pixels(m, |quad| mask.push(quad.is_some()));
    mask
}

fn visit_pixels(m: &DatasetManifest, mut visit: impl FnMut(Option<[DVec3; 4]>)) {
    let model = camera_model(m);
    let limit = brush_render::camera::max_render_theta(&model);
    let row = |y: u32| {
        (0..=m.width)
            .map(|x| {
                inverse(
                    model,
                    limit,
                    DVec2::new(
                        (x as f64 - 0.5 - m.cx) / m.fx,
                        (y as f64 - 0.5 - m.cy) / m.fy,
                    ),
                )
            })
            .collect::<Vec<_>>()
    };
    let mut top = row(0);
    for y in 1..=m.height {
        let bottom = row(y);
        for x in 0..m.width as usize {
            visit(match (top[x], top[x + 1], bottom[x + 1], bottom[x]) {
                (Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
                _ => None,
            });
        }
        top = bottom;
    }
}

/// Sum exact spherical triangle areas for the two triangles of each valid
/// pixel. Curved sensor edges are approximated by one great-circle arc per pixel.
fn sensor_area(m: &DatasetManifest) -> (usize, f64) {
    let triangle = |a: DVec3, b: DVec3, c: DVec3| {
        2. * ((b - a).cross(c - a).dot(a))
            .abs()
            .atan2(1. + a.dot(b) + b.dot(c) + c.dot(a))
    };
    let mut sr = 0.;
    let mut count = 0;
    visit_pixels(m, |quad| {
        if let Some([a, b, c, d]) = quad {
            sr += triangle(a, b, c) + triangle(c, d, a);
            count += 1;
        }
    });
    (count, sr)
}

pub fn compare_fov_coverage(
    native: &DatasetManifest,
    rectified: &DatasetManifest,
) -> CoverageComparison {
    let (native_pixels, native_sr) = sensor_area(native);
    let (rectified_pixels, rectified_sr) = sensor_area(rectified);
    CoverageComparison {
        native_pixels,
        rectified_pixels,
        native_sr,
        rectified_sr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn camera_rejects_folded_kb4_rays() {
        let lens = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
            k1: -1.,
            ..Default::default()
        });
        assert!(unproject_pixel(lens, 1., 1., 0., 0., 0.4, 0.).is_none());
        assert!(project_point(lens, 1., 1., 0., 0., DVec3::ONE).is_none());
    }
    #[test]
    fn camera_opencv_order() {
        let p = opencv_rt8_to_brush(&[1., 2., 3., 4., 5., 6., 7., 8.]);
        assert_eq!(
            [p.k1, p.k2, p.k3, p.k4, p.k5, p.k6, p.p1, p.p2],
            [1., 2., 5., 6., 7., 8., 3., 4.]
        );
    }
}
