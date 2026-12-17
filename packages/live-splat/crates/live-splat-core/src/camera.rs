//! Canonical lens model over `kornia-staging-3d` with thin adapters into `gsplat-core` and Brush.

use anyhow::{Result, bail, ensure};
use brush_render::camera::Camera as BrushCamera;
use brush_render::kernels::camera_model::{
    CameraModel as BrushCameraModel, kannala_brandt_4::KannalaBrandt4Params,
    radial_tangential_8::RadialTangential8Params,
};
use glam::{Quat, UVec2, Vec2, Vec3};
use gsplat_core::CameraModel as GsplatCameraModel;
pub use kornia_staging_3d::camera::{
    BrownConrady, CameraModel as KorniaCameraModel, CameraModelKind, DoubleSphere, Equirectangular,
    Eucm, Fisheye624, KannalaBrandt4, Mei, Pinhole,
};
use serde::{Deserialize, Serialize};

/// Per-frame camera calibration backed by `kornia-staging-3d::camera::CameraModelKind`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameCamera {
    pub width: u32,
    pub height: u32,
    pub model: CameraModelKind<f64>,
    #[serde(default)]
    pub valid_radius_px: Option<f32>,
}

/// Legacy manifest string tag retained only for loading existing benchmark manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LegacyModelTag {
    Pinhole,
    Kb4,
    Rt8,
}

impl FrameCamera {
    pub fn pinhole(width: u32, height: u32, fx: f64, fy: f64, cx: f64, cy: f64) -> Result<Self> {
        ensure!(
            width > 0 && height > 0,
            "camera dimensions must be positive"
        );
        Ok(Self {
            width,
            height,
            model: CameraModelKind::Pinhole(Pinhole::new([fx, fy, cx, cy])?),
            valid_radius_px: None,
        })
    }

    pub fn from_legacy(
        tag: LegacyModelTag,
        width: u32,
        height: u32,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        dist: &[f64],
    ) -> Result<Self> {
        ensure!(
            width > 0 && height > 0,
            "camera dimensions must be positive"
        );
        let get = |i: usize| dist.get(i).copied().unwrap_or(0.0);
        let model = match tag {
            LegacyModelTag::Pinhole => CameraModelKind::Pinhole(Pinhole::new([fx, fy, cx, cy])?),
            LegacyModelTag::Kb4 => CameraModelKind::Kb4(KannalaBrandt4::new([
                fx,
                fy,
                cx,
                cy,
                get(0),
                get(1),
                get(2),
                get(3),
            ])?),
            LegacyModelTag::Rt8 => CameraModelKind::BrownConrady(BrownConrady::new(
                [
                    fx,
                    fy,
                    cx,
                    cy,
                    get(0),
                    get(1),
                    get(2),
                    get(3),
                    get(4),
                    get(5),
                    get(6),
                    get(7),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                None,
            )?),
        };
        Ok(Self {
            width,
            height,
            model,
            valid_radius_px: None,
        })
    }

    #[inline]
    pub fn is_pinhole(&self) -> bool {
        matches!(self.model, CameraModelKind::Pinhole(_))
    }

    #[inline]
    pub fn size(&self) -> UVec2 {
        UVec2::new(self.width, self.height)
    }

    /// Return a copy of this camera rescaled to `(new_width, new_height)` (preserving distortion).
    pub fn resized(&self, new_width: u32, new_height: u32) -> Result<Self> {
        ensure!(
            new_width > 0 && new_height > 0,
            "camera dimensions must be positive"
        );
        if (new_width, new_height) == (self.width, self.height) {
            return Ok(*self);
        }
        let sx = f64::from(new_width) / f64::from(self.width);
        let sy = f64::from(new_height) / f64::from(self.height);
        let model = match self.model {
            CameraModelKind::Pinhole(c) => {
                let [fx, fy, cx, cy] = c.params();
                CameraModelKind::Pinhole(Pinhole::new([fx * sx, fy * sy, cx * sx, cy * sy])?)
            }
            CameraModelKind::Kb4(c) => {
                let mut p = c.params();
                p[0] *= sx;
                p[1] *= sy;
                p[2] *= sx;
                p[3] *= sy;
                CameraModelKind::Kb4(KannalaBrandt4::new(p)?)
            }
            CameraModelKind::BrownConrady(c) => {
                let mut p = c.params();
                p[0] *= sx;
                p[1] *= sy;
                p[2] *= sx;
                p[3] *= sy;
                CameraModelKind::BrownConrady(BrownConrady::new(p, None)?)
            }
            other => bail!("cannot resize camera model {other:?}"),
        };
        Ok(Self {
            width: new_width,
            height: new_height,
            model,
            valid_radius_px: self.valid_radius_px.map(|r| r * sx.min(sy) as f32),
        })
    }

    pub fn intrinsics_xy(&self) -> (f64, f64, f64, f64) {
        match self.model {
            CameraModelKind::Pinhole(c) => {
                let [fx, fy, cx, cy] = c.params();
                (fx, fy, cx, cy)
            }
            CameraModelKind::Kb4(c) => {
                let p = c.params();
                (p[0], p[1], p[2], p[3])
            }
            CameraModelKind::BrownConrady(c) => {
                let p = c.params();
                (p[0], p[1], p[2], p[3])
            }
            CameraModelKind::Fisheye624(c) => {
                let p = c.params();
                (p[0], p[1], p[2], p[3])
            }
            CameraModelKind::DoubleSphere(c) => {
                let p = c.params();
                (p[0], p[1], p[2], p[3])
            }
            CameraModelKind::Eucm(c) => {
                let p = c.params();
                (p[0], p[1], p[2], p[3])
            }
            CameraModelKind::Mei(c) => {
                let p = c.params();
                (p[0], p[1], p[2], p[3])
            }
            CameraModelKind::Equirectangular(c) => {
                let p = c.params();
                (p[0], p[1], p[2], p[3])
            }
        }
    }

    #[inline]
    pub fn project(&self, point: [f64; 3]) -> Option<[f64; 2]> {
        self.model.project(point).ok()
    }

    /// Unproject a pixel onto the `z = 1` plane for axial depth scaling (`point = ray_z1 * z`).
    #[inline]
    pub fn unproject_z1(&self, uv: [f64; 2]) -> Option<Vec3> {
        if let CameraModelKind::Pinhole(c) = self.model {
            let [fx, fy, cx, cy] = c.params();
            return Some(Vec3::new(
                ((uv[0] - cx) / fx) as f32,
                ((uv[1] - cy) / fy) as f32,
                1.0,
            ));
        }
        let bearing = self.model.unproject(uv).ok()?;
        if !bearing[2].is_finite() || bearing[2] <= 1e-6 {
            return None;
        }
        Some(Vec3::new(
            (bearing[0] / bearing[2]) as f32,
            (bearing[1] / bearing[2]) as f32,
            1.0,
        ))
    }

    /// Thin adapter into `gsplat-core`'s GPU shader lens enum (shared with Brush).
    pub fn to_gsplat_model(&self) -> Result<GsplatCameraModel> {
        match self.model {
            CameraModelKind::Pinhole(_) => Ok(GsplatCameraModel::Pinhole),
            CameraModelKind::Kb4(c) => {
                let p = c.params();
                Ok(GsplatCameraModel::KannalaBrandt4 {
                    k1: p[4] as f32,
                    k2: p[5] as f32,
                    k3: p[6] as f32,
                    k4: p[7] as f32,
                })
            }
            CameraModelKind::BrownConrady(c) => {
                let p = c.params();
                let tail = &p[12..18];
                if tail.iter().any(|v| v.abs() > 1e-12) {
                    bail!("Brush/gsplat-core RT8 does not support prism/tilt terms: {tail:?}");
                }
                Ok(GsplatCameraModel::RadialTangential8 {
                    k1: p[4] as f32,
                    k2: p[5] as f32,
                    k3: p[8] as f32,
                    k4: p[9] as f32,
                    k5: p[10] as f32,
                    k6: p[11] as f32,
                    p1: p[6] as f32,
                    p2: p[7] as f32,
                })
            }
            other => bail!("camera model {other:?} has no GPU rasterizer shader yet"),
        }
    }

    pub fn to_brush_model(&self) -> Result<BrushCameraModel> {
        Ok(match self.to_gsplat_model()? {
            GsplatCameraModel::Pinhole => BrushCameraModel::Pinhole,
            GsplatCameraModel::KannalaBrandt4 { k1, k2, k3, k4 } => {
                BrushCameraModel::KannalaBrandt4(KannalaBrandt4Params { k1, k2, k3, k4 })
            }
            GsplatCameraModel::RadialTangential8 {
                k1,
                k2,
                k3,
                k4,
                k5,
                k6,
                p1,
                p2,
            } => BrushCameraModel::RadialTangential8(RadialTangential8Params {
                k1,
                k2,
                k3,
                k4,
                k5,
                k6,
                p1,
                p2,
            }),
            GsplatCameraModel::ThinPrismFisheye { .. } => {
                unreachable!("ThinPrismFisheye not produced by to_gsplat_model")
            }
        })
    }

    pub fn to_brush_camera(&self, position: Vec3, rotation: Quat) -> Result<BrushCamera> {
        let model = self.to_brush_model()?;
        let (fx, fy, cx, cy) = self.intrinsics_xy();
        let fov_x = brush_render::camera::focal_to_fov(fx, self.width, &model);
        let fov_y = brush_render::camera::focal_to_fov(fy, self.height, &model);
        let center_uv = Vec2::new(
            (cx / f64::from(self.width)) as f32,
            (cy / f64::from(self.height)) as f32,
        );
        Ok(BrushCamera::new(
            position, rotation, fov_x, fov_y, center_uv, model,
        ))
    }

    pub fn to_gsplat_camera(&self, position: Vec3, rotation: Quat) -> Result<gsplat_core::Camera> {
        let model = self.to_gsplat_model()?;
        let brush = self.to_brush_camera(position, rotation)?;
        Ok(gsplat_core::Camera {
            model,
            position,
            rotation,
            fov_x: brush.fov_x,
            fov_y: brush.fov_y,
            center_uv: brush.center_uv,
            size: self.size(),
        })
    }

    /// Hashable quantized key for caching per-camera ray tables across moving-K frames.
    pub fn cache_key(&self) -> [u64; 21] {
        let mut out = [0u64; 21];
        out[0] = (u64::from(self.width) << 32) | u64::from(self.height);
        out[1] = self.valid_radius_px.map_or(0, |r| u64::from(r.to_bits()));
        let write = |out: &mut [u64; 21], tag: u64, slice: &[f64]| {
            out[2] = tag;
            for (i, &v) in slice.iter().take(18).enumerate() {
                // Quantize focal/principal point to 0.5 px and distortion to 1e-4 so minor
                // autofocus jitter hits SeedRayCache instead of rebuilding ray LUTs every frame.
                let q = if i < 4 {
                    (v * 2.0).round() as i64 as u64
                } else {
                    (v * 1e4).round() as i64 as u64
                };
                out[3 + i] = q;
            }
        };
        match self.model {
            CameraModelKind::Pinhole(c) => write(&mut out, 1, &c.params()),
            CameraModelKind::Kb4(c) => write(&mut out, 2, &c.params()),
            CameraModelKind::BrownConrady(c) => write(&mut out, 3, &c.params()),
            CameraModelKind::Fisheye624(c) => write(&mut out, 4, &c.params()),
            CameraModelKind::DoubleSphere(c) => write(&mut out, 5, &c.params()),
            CameraModelKind::Eucm(c) => write(&mut out, 6, &c.params()),
            CameraModelKind::Equirectangular(c) => write(&mut out, 7, &c.params()),
            CameraModelKind::Mei(c) => write(&mut out, 8, &c.params()),
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinhole_kb4_rt8_parity_with_gsplat_core_and_brush() {
        let cases = [
            FrameCamera::pinhole(1920, 1440, 1450.0, 1450.0, 960.0, 720.0).unwrap(),
            FrameCamera::from_legacy(
                LegacyModelTag::Kb4,
                512,
                512,
                190.978,
                190.973,
                254.931,
                256.897,
                &[0.00348, 0.000715, -0.00205, 0.000203],
            )
            .unwrap(),
            FrameCamera::from_legacy(
                LegacyModelTag::Rt8,
                1280,
                1088,
                530.0,
                530.0,
                640.0,
                544.0,
                &[-0.2, 0.012, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
            .unwrap(),
        ];
        for cam in cases {
            let brush = cam.to_brush_camera(Vec3::ZERO, Quat::IDENTITY).unwrap();
            let gsplat = cam.to_gsplat_camera(Vec3::ZERO, Quat::IDENTITY).unwrap();
            let brush_fov = brush_render::camera::half_max_render_fov(&brush, cam.size());
            let gsplat_fov = gsplat.clamp_limits().half_max_render_fov;
            assert!(
                (brush_fov - gsplat_fov).abs() < 1e-5,
                "half_max_render_fov drift: brush={brush_fov} gsplat={gsplat_fov}"
            );
            let center = cam.project([0.0, 0.0, 2.0]).unwrap();
            let ray = cam.unproject_z1(center).unwrap();
            assert!(ray.abs_diff_eq(Vec3::Z, 1e-4));
        }
    }

    #[test]
    fn rejects_unsupported_gpu_lens_and_prism_terms() {
        let prism = FrameCamera {
            width: 640,
            height: 480,
            model: CameraModelKind::BrownConrady(
                BrownConrady::new(
                    [
                        400.0, 400.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01,
                        0.0, 0.0, 0.0, 0.0, 0.0,
                    ],
                    None,
                )
                .unwrap(),
            ),
            valid_radius_px: None,
        };
        assert!(prism.to_gsplat_model().is_err());
    }
}
