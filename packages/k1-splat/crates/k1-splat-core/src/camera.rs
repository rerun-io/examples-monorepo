//! Camera models (Pinhole, KB4 fisheye, K1 RT8 rational_polynomial) and depth-to-3D unprojection.

use crate::dataset::{CameraModelKind, DatasetManifest};
use brush_render::camera::Camera;
use brush_render::kernels::camera_model::CameraModel;
use brush_render::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
use brush_render::kernels::camera_model::radial_tangential_8::RadialTangential8Params;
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

pub fn build_brush_camera(manifest: &DatasetManifest, position: Vec3, rotation: Quat) -> Camera {
    let model = match manifest.camera_model {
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
    };
    let fov_x = brush_render::camera::focal_to_fov(manifest.fx, manifest.width, &model);
    let fov_y = brush_render::camera::focal_to_fov(manifest.fy, manifest.height, &model);
    let center_uv = Vec2::new(
        (manifest.cx / manifest.width as f64) as f32,
        (manifest.cy / manifest.height as f64) as f32,
    );
    Camera::new(position, rotation, fov_x, fov_y, center_uv, model)
}
