//! Pure-Rust NVIDIA PPISP (arXiv:2601.18336) + GOFish wide-angle attenuation
//! (arXiv:2610.37818 Eq. 6) + lightweight online-distilled novel-view controller.
//!
//! Pipeline order (linear radiance -> display sRGB):
//!   1. Per-frame exposure compensation:  I_1 = 2^{e_i} * I
//!   2. Per-camera chromatic vignetting:  I_2 = V_c(u, v) * I_1
//!      + GOFish wide-angle attenuation:  I_2 = W(u, v) * I_2,  W(u) = w(rho) * exp(-a(u))
//!   3. Per-frame color-correction homography (8-param ZCA chromaticity): I_3 = H_i(I_2)
//!   4. Per-camera non-linear CRF (toe-shoulder-gamma S-curve): I_4 = CRF_c(clamp(I_3, 0, 1))
//!
//! All five stages plus the novel-view controller can be toggled independently for
//! one-by-one A/B ablations or enabled together for full-colour cameras (iPad / ARKitScenes).

mod color_kernel;
mod controller;
mod spatial;

use burn::{
    Tensor,
    tensor::{Device, Gradients, s},
};

use crate::adam::AdamBuf;

use self::{controller::PpispController, spatial::SpatialCache};

/// Number of outer-radius monotonic hinge knots for GOFish `w(rho)` on `rho in [0.5, 1.0]`.
pub const RIM_KNOTS: usize = 8;
/// Low-resolution grid size for GOFish flat-field log-attenuation `a(u) >= 0`.
pub const FLAT_GRID: usize = 16;
/// Number of PPISP per-frame chromaticity parameters (`[db_r, db_g, dr_r, dr_g, dg_r, dg_g, dn_r, dn_g]`).
pub const COLOR_PARAMS: usize = 8;
/// Controller spatial pooling grid (`4x4`).
const CTRL_GRID: usize = 4;
/// Controller feature dimension (`4*4*3 + 12 = 60`).
const CTRL_IN: usize = CTRL_GRID * CTRL_GRID * 3 + 12;
const CTRL_HID: usize = 64;
const CTRL_OUT: usize = 1 + COLOR_PARAMS;

/// NVIDIA PPISP ZCA pinv 8x8 block-diagonal matrix `[Blue, Red, Green, Neutral]`
/// (verbatim from `nv-tlabs/ppisp` `ppisp/__init__.py:50-56`).
#[rustfmt::skip]
const COLOR_PINV_8X8: [[f32; 8]; 8] = [
    [ 0.0480542, -0.0043631,  0.0,        0.0,        0.0,        0.0,        0.0,        0.0      ],
    [-0.0043631,  0.0481283,  0.0,        0.0,        0.0,        0.0,        0.0,        0.0      ],
    [ 0.0,        0.0,        0.0580570, -0.0179872,  0.0,        0.0,        0.0,        0.0      ],
    [ 0.0,        0.0,       -0.0179872,  0.0431061,  0.0,        0.0,        0.0,        0.0      ],
    [ 0.0,        0.0,        0.0,        0.0,        0.0433336, -0.0180537,  0.0,        0.0      ],
    [ 0.0,        0.0,        0.0,        0.0,       -0.0180537,  0.0580500,  0.0,        0.0      ],
    [ 0.0,        0.0,        0.0,        0.0,        0.0,        0.0,        0.0128369, -0.0034654],
    [ 0.0,        0.0,        0.0,        0.0,        0.0,        0.0,       -0.0034654,  0.0128158],
];

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct PpispConfig {
    /// Enable per-frame EV exposure offset `2^{e_i}`.
    pub exposure: bool,
    /// Enable per-camera 3-channel chromatic radial vignetting `V_c(u, v)`.
    pub vignette: bool,
    /// Enable GOFish wide-angle rim-falloff `W(u) = w(rho) * exp(-a(u))` on `rho > 0.5`.
    pub rim_falloff: bool,
    /// Enable per-frame 8-param ZCA color-correction / white-balance homography `H_i`.
    pub ccm: bool,
    /// Enable per-camera non-linear toe-shoulder-gamma camera response function `CRF_c`.
    pub crf: bool,
    /// Enable lightweight online-distilled novel-view AE/AWB controller.
    pub controller: bool,
    /// Base Adam learning rate for PPISP parameters.
    pub lr: f32,
    /// Adam learning rate for controller distillation.
    pub controller_lr: f32,
    /// Step interval for refreshing camera-fixed spatial attenuation cache `V_c * W`.
    pub spatial_update_every: usize,
}

impl Default for PpispConfig {
    fn default() -> Self {
        Self {
            exposure: false,
            vignette: false,
            rim_falloff: false,
            ccm: false,
            crf: false,
            controller: false,
            lr: 0.002,
            controller_lr: 0.001,
            spatial_update_every: 16,
        }
    }
}

impl PpispConfig {
    pub fn any_enabled(&self) -> bool {
        self.exposure
            || self.vignette
            || self.rim_falloff
            || self.ccm
            || self.crf
            || self.controller
    }

    pub fn full(with_controller: bool) -> Self {
        Self {
            exposure: true,
            vignette: true,
            rim_falloff: true,
            ccm: true,
            crf: true,
            controller: with_controller,
            ..Self::default()
        }
    }

    /// Resolve camera-dependent defaults: GOFish wide-angle rim falloff applies to fisheye/wide lenses,
    /// not standard pinhole cameras unless explicitly forced.
    pub fn resolved_for(mut self, camera: &crate::camera::FrameCamera, force_rim: bool) -> Self {
        if camera.is_pinhole() && !force_rim {
            self.rim_falloff = false;
        }
        self
    }
}

fn softplus_inv(x: f32, min_val: f32) -> f32 {
    let v = (x - min_val).max(1e-5);
    v.exp_m1().ln()
}

fn crf_identity_row() -> [f32; 4] {
    [
        softplus_inv(1.0, 0.3),
        softplus_inv(1.0, 0.3),
        softplus_inv(1.0, 0.1),
        0.0,
    ]
}

fn stable_softplus<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let pos = x.clone().clamp_min(0.0);
    let neg_exp = x.abs().neg().exp();
    pos + (neg_exp + 1.0).log()
}

fn stable_sigmoid<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    (x.neg().exp() + 1.0).recip()
}

pub struct PpispModel {
    cfg: PpispConfig,
    views: usize,
    cx_px: f32,
    cy_px: f32,
    /// Per-frame exposure EV offsets `[views]`.
    exposure: Tensor<1>,
    /// Per-camera chromatic vignetting `[3, 5]`: `[cx, cy, a0, a1, a2]` per channel.
    vignetting: Tensor<2>,
    /// GOFish monotonic outer-radius hinge decrements `[RIM_KNOTS]` (initialized to `-10.0`).
    rim_knots: Tensor<1>,
    /// GOFish low-res flat-field log-attenuation grid `[FLAT_GRID, FLAT_GRID]` (initialized to `-10.0`).
    flat_grid: Tensor<2>,
    /// Per-frame ZCA color-correction offsets `[views, 8]`.
    color: Tensor<2>,
    /// Per-camera CRF `[3, 4]`: `[toe_raw, shoulder_raw, gamma_raw, center_raw]`.
    crf: Tensor<2>,
    /// Cached spatial grids for `[h, w]`.
    spatial: Option<SpatialCache>,
    alternate_grid: Option<(glam::Vec2, SpatialCache)>,
    /// Cached detached `[h, w, 3]` composite attenuation `V_c(u, v) * W(u, v)`.
    cached_vw: Option<(usize, usize, Tensor<3>)>,
    opt_exp: AdamBuf<1>,
    opt_vig: AdamBuf<2>,
    opt_rim: AdamBuf<1>,
    opt_flat: AdamBuf<2>,
    opt_col: AdamBuf<2>,
    opt_crf: AdamBuf<2>,
    controller: Option<PpispController>,
}

impl PpispModel {
    pub fn new(
        views: usize,
        cfg: PpispConfig,
        image_hw: Option<(usize, usize)>,
        principal_px: Option<(f32, f32)>,
        device: &Device,
    ) -> Self {
        assert!(views > 0);
        let inner = device.clone().without_autodiff();
        let (cx_px, cy_px) = principal_px.unwrap_or_else(|| {
            image_hw
                .map(|(h, w)| (w as f32 * 0.5, h as f32 * 0.5))
                .unwrap_or((0.0, 0.0))
        });

        let exposure = Tensor::<1>::zeros([views], &inner)
            .autodiff()
            .require_grad();
        let vignetting = Tensor::<2>::zeros([3, 5], &inner).autodiff().require_grad();
        // softplus(-10.0) = 4.5e-5 -> W(u) = 0.9999+ (near-exact identity at init with live gradient).
        let rim_knots = Tensor::<1>::full([RIM_KNOTS], -10.0, &inner)
            .autodiff()
            .require_grad();
        let flat_grid = Tensor::<2>::full([FLAT_GRID, FLAT_GRID], -10.0, &inner)
            .autodiff()
            .require_grad();
        let color = Tensor::<2>::zeros([views, COLOR_PARAMS], &inner)
            .autodiff()
            .require_grad();

        let crf_row = crf_identity_row();
        let crf = Tensor::<2>::from_floats([crf_row, crf_row, crf_row], &inner)
            .autodiff()
            .require_grad();

        let spatial = image_hw.map(|(h, w)| SpatialCache::build(h, w, cx_px, cy_px, &inner));
        let controller = cfg.controller.then(|| PpispController::new(&inner));

        Self {
            cfg,
            views,
            cx_px,
            cy_px,
            exposure,
            vignetting,
            rim_knots,
            flat_grid,
            color,
            crf,
            spatial,
            alternate_grid: None,
            cached_vw: None,
            opt_exp: AdamBuf::zeros([views], &inner),
            opt_vig: AdamBuf::zeros([3, 5], &inner),
            opt_rim: AdamBuf::zeros([RIM_KNOTS], &inner),
            opt_flat: AdamBuf::zeros([FLAT_GRID, FLAT_GRID], &inner),
            opt_col: AdamBuf::zeros([views, COLOR_PARAMS], &inner),
            opt_crf: AdamBuf::zeros([3, 4], &inner),
            controller,
        }
    }

    pub fn config(&self) -> PpispConfig {
        self.cfg
    }

    pub(crate) fn set_training_center(&mut self, center: glam::Vec2) {
        let current = glam::vec2(self.cx_px, self.cy_px);
        if current != center {
            // Keep the other lens hot without retaining a full grid for every moving calibration.
            let next = self.alternate_grid.take().filter(|(c, _)| *c == center);
            self.alternate_grid = self.spatial.take().map(|grid| (current, grid));
            self.spatial = next.map(|(_, grid)| grid);
            self.cx_px = center.x;
            self.cy_px = center.y;
            self.cached_vw = None;
        }
    }

    fn ensure_spatial(&mut self, h: usize, w: usize, device: &Device) -> SpatialCache {
        if let Some(ref c) = self.spatial
            && c.h == h
            && c.w == w
        {
            return c.clone();
        }
        let inner = device.clone().without_autodiff();
        let cx = if self.cx_px > 0.0 {
            self.cx_px
        } else {
            w as f32 * 0.5
        };
        let cy = if self.cy_px > 0.0 {
            self.cy_px
        } else {
            h as f32 * 0.5
        };
        let cache = SpatialCache::build(h, w, cx, cy, &inner);
        self.spatial = Some(cache.clone());
        cache
    }

    fn compute_vw(&self, cache: &SpatialCache, autodiff: bool) -> Tensor<3> {
        let lift3 = |t: &Tensor<3>| {
            if autodiff {
                t.clone().autodiff()
            } else {
                t.clone()
            }
        };
        let lift2 = |t: &Tensor<2>| {
            if autodiff {
                t.clone().autodiff()
            } else {
                t.clone()
            }
        };
        let param1 = |t: &Tensor<1>| {
            if autodiff {
                t.clone()
            } else {
                t.clone().without_autodiff()
            }
        };
        let param2 = |t: &Tensor<2>| {
            if autodiff {
                t.clone()
            } else {
                t.clone().without_autodiff()
            }
        };
        let device = if autodiff {
            self.vignetting.device()
        } else {
            self.vignetting.device().without_autodiff()
        };
        let mut atten = if self.cfg.vignette {
            let vig = param2(&self.vignetting);
            let u = lift3(&cache.u_grid);
            let v = lift3(&cache.v_grid);
            let q = |j: usize| vig.clone().slice(s![.., j..j + 1]).reshape([1, 1, 3]);
            let cx = q(0);
            let cy = q(1);
            let a0 = q(2);
            let a1 = q(3);
            let a2 = q(4);
            let r2 = (u - cx).square() + (v - cy).square();
            (((r2.clone() * a2 + a1) * r2.clone() + a0) * r2 + 1.0).clamp(0.05, 1.2)
        } else {
            Tensor::<3>::ones([cache.h, cache.w, 3], &device)
        };

        if self.cfg.rim_falloff {
            let knots = param1(&self.rim_knots);
            let flat = param2(&self.flat_grid);
            let outer_mask = lift3(&cache.outer_mask);
            let wy = lift2(&cache.flat_wy);
            let wx = lift2(&cache.flat_wx);

            // Monotonic non-increasing outer-half radial profile:
            // log w(t) = -sum_k softplus(delta_k) * relu(t - k/K), so w(rho <= 0.5) == 1.
            let deltas = stable_softplus(knots);
            let mut log_w = Tensor::<3>::zeros([cache.h, cache.w, 1], &device);
            for k in 0..RIM_KNOTS {
                let hinge = lift3(&cache.rim_hinges[k]);
                let dk = deltas.clone().slice(k..k + 1).reshape([1, 1, 1]);
                log_w = log_w - hinge * dk;
            }
            // Low-resolution flat-field log-attenuation a(u) >= 0, zero inside inner half.
            let a_pos = stable_softplus(flat);
            let a_hw = wy.matmul(a_pos).matmul(wx).reshape([cache.h, cache.w, 1]) * outer_mask;
            let w_map = (log_w - a_hw).clamp(-4.0, 0.0).exp();
            atten = atten * w_map;
        }
        atten
    }

    /// Compute the 9 scalar entries `[h00, h01, h02, h10, h11, h12, h20, h21, h22]` of PPISP's
    /// chromaticity homography without launching tall-skinny or 3x3 GPU GEMM kernels.
    fn homography_entries(&self, cp: Tensor<1>) -> [Tensor<1>; 9] {
        let c = |i: usize| cp.clone().slice(i..i + 1);
        // Exact 2x2 ZCA pinv blocks [Blue, Red, Green, Neutral]
        let zca2 = |i0: usize, i1: usize, a: f32, b: f32, d: f32| -> (Tensor<1>, Tensor<1>) {
            let x0 = c(i0);
            let x1 = c(i1);
            (x0.clone() * a + x1.clone() * b, x0 * b + x1 * d)
        };
        let (bd0, bd1) = zca2(
            0,
            1,
            COLOR_PINV_8X8[0][0],
            COLOR_PINV_8X8[0][1],
            COLOR_PINV_8X8[1][1],
        );
        let (rd0, rd1) = zca2(
            2,
            3,
            COLOR_PINV_8X8[2][2],
            COLOR_PINV_8X8[2][3],
            COLOR_PINV_8X8[3][3],
        );
        let (gd0, gd1) = zca2(
            4,
            5,
            COLOR_PINV_8X8[4][4],
            COLOR_PINV_8X8[4][5],
            COLOR_PINV_8X8[5][5],
        );
        let (nd0, nd1) = zca2(
            6,
            7,
            COLOR_PINV_8X8[6][6],
            COLOR_PINV_8X8[6][7],
            COLOR_PINV_8X8[7][7],
        );

        // Target chromaticities: t_b=(bd0,bd1,1), t_r=(1+rd0,rd1,1), t_g=(gd0,1+gd1,1), t_n=(1/3+nd0,1/3+nd1,1)
        let tb0 = bd0;
        let tb1 = bd1;
        let tr0 = rd0 + 1.0;
        let tr1 = rd1;
        let tg0 = gd0;
        let tg1 = gd1 + 1.0;
        let tn0 = nd0 + (1.0 / 3.0);
        let tn1 = nd1 + (1.0 / 3.0);

        // M = skew(t_n) @ T, rows 0 and 1:
        // row 0 = [0, -1, tn1] @ T = [tn1 - tb1, tn1 - tr1, tn1 - tg1]
        // row 1 = [1,  0, -tn0] @ T = [tb0 - tn0, tr0 - tn0, tg0 - tn0]
        let m00 = tn1.clone() - tb1.clone();
        let m01 = tn1.clone() - tr1.clone();
        let m02 = tn1 - tg1.clone();
        let m10 = tb0.clone() - tn0.clone();
        let m11 = tr0.clone() - tn0.clone();
        let m12 = tg0.clone() - tn0;

        // Nullspace lambda = row0 x row1
        let l0 = m01.clone() * m12.clone() - m02.clone() * m11.clone();
        let l1 = m02 * m10.clone() - m00.clone() * m12;
        let l2 = m00 * m11 - m01 * m10;

        // H_raw = T @ diag(l0, l1, l2) @ S_inv, where S_inv = [[-1,-1,1],[1,0,0],[0,1,0]]
        // Col 0 of H_raw = l1*t_r - l0*t_b, Col 1 = l2*t_g - l0*t_b, Col 2 = l0*t_b
        let h00 = l1.clone() * tr0 - l0.clone() * tb0.clone();
        let h01 = l2.clone() * tg0 - l0.clone() * tb0.clone();
        let h02 = l0.clone() * tb0;
        let h10 = l1.clone() * tr1 - l0.clone() * tb1.clone();
        let h11 = l2.clone() * tg1 - l0.clone() * tb1.clone();
        let h12 = l0.clone() * tb1;
        let h20 = l1 - l0.clone();
        let h21 = l2 - l0.clone();
        let h22 = l0;

        // Normalize so h22 ~ 1 (preserve sign if negative, avoid div by 0)
        let inv = h22.clone().abs().clamp_min(1e-6).recip();
        [
            h00 * inv.clone(),
            h01 * inv.clone(),
            h02 * inv.clone(),
            h10 * inv.clone(),
            h11 * inv.clone(),
            h12 * inv.clone(),
            h20 * inv.clone(),
            h21 * inv.clone(),
            h22 * inv,
        ]
    }

    fn apply_ccm(&self, rgb: Tensor<3>, cp: Tensor<1>) -> Tensor<3> {
        let [h00, h01, h02, h10, h11, h12, h20, h21, h22] =
            self.homography_entries(cp).map(|t| t.reshape([1, 1, 1]));
        let r = rgb.clone().slice(s![.., .., 0..1]);
        let g = rgb.clone().slice(s![.., .., 1..2]);
        let b = rgb.slice(s![.., .., 2..3]);
        let intensity = r.clone() + g.clone() + b;
        let m0 = r.clone() * h00 + g.clone() * h01 + intensity.clone() * h02;
        let m1 = r.clone() * h10 + g.clone() * h11 + intensity.clone() * h12;
        let m2 = r * h20 + g * h21 + intensity.clone() * h22;
        let scale = intensity / m2.clone().clamp_min(1e-5);
        let ro = m0 * scale.clone();
        let go = m1 * scale.clone();
        let bo = m2 * scale - ro.clone() - go.clone();
        Tensor::cat(vec![ro, go, bo], 2)
    }

    fn apply_crf(&self, rgb: Tensor<3>, autodiff: bool) -> Tensor<3> {
        let crf = if autodiff {
            self.crf.clone()
        } else {
            self.crf.clone().without_autodiff()
        };
        let x = rgb.clamp(0.0, 1.0);
        let p = |j: usize| crf.clone().slice(s![.., j..j + 1]).reshape([1, 1, 3]);
        let toe = stable_softplus(p(0)) + 0.3;
        let shoulder = stable_softplus(p(1)) + 0.3;
        let gamma = stable_softplus(p(2)) + 0.1;
        let center = stable_sigmoid(p(3)).clamp(0.05, 0.95);
        let lerp_val = toe.clone() + center.clone() * (shoulder.clone() - toe.clone());
        let a = (shoulder.clone() * center.clone()) / lerp_val;
        let b = a.clone().neg() + 1.0;

        let mask_low = x.clone().lower_equal(center.clone());
        // Clamp normalized bases to >= 1e-5 to avoid singular 0^(p-1) gradients (matches _PowDeadZone).
        let base_low = (x.clone() / center.clone()).clamp_min(1e-5);
        let y_low = a * (base_low.log() * toe).exp();
        let base_high = ((x.neg() + 1.0) / (center.neg() + 1.0)).clamp_min(1e-5);
        let y_high = (b * (base_high.log() * shoulder).exp()).neg() + 1.0;
        let y = y_high.mask_where(mask_low, y_low).clamp_min(1e-5);
        (y.log() * gamma).exp().clamp(0.0, 1.0)
    }

    pub(crate) fn cached_gain(&mut self, h: usize, w: usize, device: &Device) -> Tensor<3> {
        if let Some((ch, cw, gain)) = &self.cached_vw
            && (*ch, *cw) == (h, w)
        {
            return gain.clone();
        }
        let cache = self.ensure_spatial(h, w, device);
        let gain = self.compute_vw(&cache, false);
        self.cached_vw = Some((h, w, gain.clone()));
        gain
    }

    /// Single-kernel detached full-colour PPISP on `[H, W, 4]` with exact analytical splat gradients.
    pub fn apply_to_render_fused_detached(
        &mut self,
        img_rgba: Tensor<3>,
        view_idx: usize,
    ) -> Tensor<3> {
        assert!(view_idx < self.views);
        let [h, w, c] = img_rgba.dims();
        assert_eq!(c, 4);
        let inner = img_rgba.device().without_autodiff();
        let use_gain = self.cfg.vignette || self.cfg.rim_falloff;
        let gain = if use_gain {
            self.cached_gain(h, w, &img_rgba.device())
        } else {
            Tensor::<3>::ones([1, 1, 3], &inner)
        };
        let exp_t = if self.cfg.exposure {
            let e = self
                .exposure
                .clone()
                .without_autodiff()
                .slice(view_idx..view_idx + 1);
            (e * std::f32::consts::LN_2).exp()
        } else {
            Tensor::<1>::ones([1], &inner)
        };
        let ccm_t = if self.cfg.ccm {
            let cp = self
                .color
                .clone()
                .without_autodiff()
                .slice(s![view_idx..view_idx + 1, ..])
                .reshape([COLOR_PARAMS]);
            let [h00, h01, h02, h10, h11, h12, h20, h21, h22] = self.homography_entries(cp);
            Tensor::cat(vec![exp_t, h00, h01, h02, h10, h11, h12, h20, h21, h22], 0)
        } else {
            Tensor::cat(vec![exp_t, Tensor::<1>::zeros([9], &inner)], 0)
        };
        let crf_t = if self.cfg.crf {
            let crf = self.crf.clone().without_autodiff();
            let p = |j: usize| crf.clone().slice(s![.., j..j + 1]);
            let toe = stable_softplus(p(0)) + 0.3;
            let shoulder = stable_softplus(p(1)) + 0.3;
            let gamma = stable_softplus(p(2)) + 0.1;
            let center = stable_sigmoid(p(3)).clamp(0.05, 0.95);
            Tensor::cat(vec![toe, shoulder, gamma, center], 1)
        } else {
            Tensor::<2>::zeros([3, 4], &inner)
        };
        color_kernel::apply_color_detached_fused(
            img_rgba,
            gain.autodiff(),
            ccm_t.autodiff(),
            crf_t.autodiff(),
            use_gain,
            self.cfg.ccm,
            self.cfg.crf,
        )
    }

    /// Forward pass during training with optional cached camera-fixed attenuation (`V_c * W`).
    pub fn apply_to_render_cached(
        &mut self,
        render_rgb: Tensor<3>,
        view_idx: usize,
        update_spatial: bool,
    ) -> Tensor<3> {
        assert!(view_idx < self.views);
        let [h, w, _] = render_rgb.dims();
        let mut rgb = render_rgb.autodiff();

        // 1. Per-frame exposure: 2^{e_i}
        if self.cfg.exposure {
            let e = self
                .exposure
                .clone()
                .slice(view_idx..view_idx + 1)
                .reshape([1, 1, 1]);
            rgb = rgb * (e * std::f32::consts::LN_2).exp();
        }

        // 2. Per-camera chromatic vignetting + GOFish wide-angle rim falloff
        if self.cfg.vignette || self.cfg.rim_falloff {
            let vw = if update_spatial {
                let cache = self.ensure_spatial(h, w, &rgb.device());
                self.compute_vw(&cache, true)
            } else {
                self.cached_gain(h, w, &rgb.device()).autodiff()
            };
            rgb = rgb * vw;
        }

        // 3. Per-frame ZCA chromaticity homography (CCM / WB)
        if self.cfg.ccm {
            let cp = self
                .color
                .clone()
                .slice(s![view_idx..view_idx + 1, ..])
                .reshape([COLOR_PARAMS]);
            rgb = self.apply_ccm(rgb, cp);
        }

        // 4. Per-camera non-linear CRF
        if self.cfg.crf {
            rgb = self.apply_crf(rgb, true);
        }

        rgb.clamp(0.0, 1.0)
    }

    /// Novel-view / holdout evaluation (strictly ZERO ground-truth peeking).
    /// Applies learned camera-fixed `V_c * W` and `CRF_c`; if `--ppisp-controller` is enabled
    /// and trained, predicts per-frame `(exposure, CCM)` from rendered radiance alone.
    pub fn eval_render_aligned(&self, render_rgb: Tensor<3>) -> Tensor<3> {
        self.eval_render_at(render_rgb, glam::vec2(self.cx_px, self.cy_px))
    }

    pub(crate) fn eval_render_at(&self, render_rgb: Tensor<3>, center: glam::Vec2) -> Tensor<3> {
        let [h, w, _] = render_rgb.dims();
        let mut rgb = render_rgb.without_autodiff();
        let inner = rgb.device();
        let cache = match &self.spatial {
            Some(c) if c.h == h && c.w == w && (self.cx_px, self.cy_px) == (center.x, center.y) => {
                c.clone()
            }
            _ => {
                let cx = if center.x > 0.0 {
                    center.x
                } else {
                    w as f32 * 0.5
                };
                let cy = if center.y > 0.0 {
                    center.y
                } else {
                    h as f32 * 0.5
                };
                SpatialCache::build(h, w, cx, cy, &inner)
            }
        };

        let ctrl_pred = self
            .controller
            .as_ref()
            .filter(|c| c.trained_steps >= 20)
            .map(|c| c.predict_detached(&rgb, &cache));

        if self.cfg.exposure
            && let Some((ref exp_pred, _)) = ctrl_pred
        {
            let gain = (exp_pred.clone().reshape([1, 1, 1]) * std::f32::consts::LN_2).exp();
            rgb = rgb * gain;
        }

        if self.cfg.vignette || self.cfg.rim_falloff {
            let vw = self.compute_vw(&cache, false);
            rgb = rgb * vw;
        }

        if self.cfg.ccm
            && let Some((_, ref col_pred)) = ctrl_pred
        {
            rgb = self.apply_ccm(rgb, col_pred.clone());
        }

        if self.cfg.crf {
            rgb = self.apply_crf(rgb, false);
        }

        rgb.clamp(0.0, 1.0)
    }

    // Regularizing detached spatial parameters would still feed Adam and
    // invalidate the gain cache on every step. All terms stay fixed-shape
    // (`[self.views, ...]`) and GEMM-free so growing `active_views` never
    // triggers CubeCL kernel recompilation or matmul autotuning.
    pub(crate) fn regularization_for_step(
        &self,
        active_views: usize,
        update_spatial: bool,
    ) -> Option<Tensor<1>> {
        let n = active_views.clamp(1, self.views) as f32;
        let inv_n = 1.0 / n;
        let mut total: Option<Tensor<1>> = None;
        let mut add = |term: Tensor<1>| {
            total = Some(match total.take() {
                Some(acc) => acc + term,
                None => term,
            });
        };

        if self.cfg.exposure {
            // Unadmitted views stay at 0.0, so sum * inv_n equals the active-view mean
            // with fixed tensor shape [self.views].
            let e = self.exposure.clone();
            let mean_e = e.clone().sum() * inv_n;
            let mean_sq = e.square().sum() * inv_n;
            add(mean_e.square() * 1.0 + mean_sq * 0.002);
        }
        if update_spatial && self.cfg.vignette {
            let centers = self.vignetting.clone().slice(s![.., 0..2]);
            let alphas = self.vignetting.clone().slice(s![.., 2..5]);
            let l_center = centers.square().mean() * 0.02;
            let mean_ch = self.vignetting.clone().mean_dim(0);
            let l_chan = (self.vignetting.clone() - mean_ch).square().mean() * 0.1;
            let l_nonpos = alphas.clamp_min(0.0).square().mean() * 0.01;
            add(l_center + l_chan + l_nonpos);
        }
        if update_spatial && self.cfg.rim_falloff {
            // Smoothness weight 1e-4 on radial knots and 2D flat field (GOFish Appendix A.4)
            let k = stable_softplus(self.rim_knots.clone());
            let dk = k.clone().slice(1..RIM_KNOTS) - k.slice(0..RIM_KNOTS - 1);
            let f = stable_softplus(self.flat_grid.clone());
            let dy =
                f.clone().slice(s![1..FLAT_GRID, ..]) - f.clone().slice(s![0..FLAT_GRID - 1, ..]);
            let dx = f.clone().slice(s![.., 1..FLAT_GRID]) - f.slice(s![.., 0..FLAT_GRID - 1]);
            add((dk.square().mean() + dy.square().mean() + dx.square().mean()) * 1e-4);
        }
        if self.cfg.ccm {
            // Fixed-shape, GEMM-free 4x(2x2) block-diagonal ZCA transform on self.color [V, 8].
            let c = self.color.clone();
            let mut sum_mean_sq: Option<Tensor<1>> = None;
            let mut sum_l2: Option<Tensor<1>> = None;
            for blk in 0..4 {
                let i0 = blk * 2;
                let i1 = i0 + 1;
                let a = COLOR_PINV_8X8[i0][i0];
                let b = COLOR_PINV_8X8[i0][i1];
                let d = COLOR_PINV_8X8[i1][i1];
                let c0 = c.clone().slice(s![.., i0..i0 + 1]);
                let c1 = c.clone().slice(s![.., i1..i1 + 1]);
                let o0 = c0.clone() * a + c1.clone() * b;
                let o1 = c0 * b + c1 * d;
                let m0 = o0.clone().sum() * inv_n;
                let m1 = o1.clone().sum() * inv_n;
                let ms = m0.square() + m1.square();
                let l2 = (o0.square().sum() + o1.square().sum()) * inv_n;
                sum_mean_sq = Some(match sum_mean_sq {
                    Some(acc) => acc + ms,
                    None => ms,
                });
                sum_l2 = Some(match sum_l2 {
                    Some(acc) => acc + l2,
                    None => l2,
                });
            }
            if let (Some(ms), Some(l2)) = (sum_mean_sq, sum_l2) {
                add(ms * (1.0 / 8.0) + l2 * (0.002 / 8.0));
            }
        }
        if self.cfg.crf {
            let mean_ch = self.crf.clone().mean_dim(0);
            let crf_row = crf_identity_row();
            let init = Tensor::<2>::from_floats(
                [crf_row, crf_row, crf_row],
                &self.crf.device().without_autodiff(),
            )
            .autodiff();
            // Anchor CRF gently toward identity so early sparse batches cannot push gamma -> 4.
            add((self.crf.clone() - mean_ch).square().mean() * 0.1
                + (self.crf.clone() - init).square().mean() * 0.02);
        }
        total
    }

    /// Consume PPISP parameter gradients and update enabled stages with Adam.
    pub fn step_optimizer(&mut self, grads: &mut Gradients, lr_scale: f32) {
        let lr = self.cfg.lr * lr_scale;
        let spatial_lr = lr * (self.cfg.spatial_update_every.max(1) as f32).min(4.0);
        let mut spatial_dirty = false;

        if self.cfg.exposure
            && let Some(g) = self.exposure.grad_remove(grads)
        {
            let next = self
                .opt_exp
                .update(self.exposure.clone().without_autodiff(), g, lr)
                .clamp(-3.0, 3.0);
            self.exposure = next.autodiff().require_grad();
        }
        if self.cfg.vignette
            && let Some(g) = self.vignetting.grad_remove(grads)
        {
            let updated =
                self.opt_vig
                    .update(self.vignetting.clone().without_autodiff(), g, spatial_lr);
            let ctr = updated.clone().slice(s![.., 0..2]).clamp(-0.25, 0.25);
            let alp = updated.slice(s![.., 2..5]).clamp(-3.0, 0.5);
            self.vignetting = Tensor::cat(vec![ctr, alp], 1).autodiff().require_grad();
            spatial_dirty = true;
        }
        if self.cfg.rim_falloff {
            if let Some(g) = self.rim_knots.grad_remove(grads) {
                let next = self
                    .opt_rim
                    .update(
                        self.rim_knots.clone().without_autodiff(),
                        g,
                        spatial_lr * 2.0,
                    )
                    .clamp(-12.0, 2.0);
                self.rim_knots = next.autodiff().require_grad();
                spatial_dirty = true;
            }
            if let Some(g) = self.flat_grid.grad_remove(grads) {
                let next = self
                    .opt_flat
                    .update(
                        self.flat_grid.clone().without_autodiff(),
                        g,
                        spatial_lr * 2.0,
                    )
                    .clamp(-12.0, 2.0);
                self.flat_grid = next.autodiff().require_grad();
                spatial_dirty = true;
            }
        }
        if self.cfg.ccm
            && let Some(g) = self.color.grad_remove(grads)
        {
            let next = self
                .opt_col
                .update(self.color.clone().without_autodiff(), g, lr)
                .clamp(-4.0, 4.0);
            self.color = next.autodiff().require_grad();
        }
        if self.cfg.crf
            && let Some(g) = self.crf.grad_remove(grads)
        {
            let next = self
                .opt_crf
                .update(self.crf.clone().without_autodiff(), g, lr * 0.5)
                .clamp(-2.0, 2.0);
            self.crf = next.autodiff().require_grad();
        }
        if spatial_dirty {
            self.cached_vw = None;
        }
    }

    /// Online distillation step for the novel-view AE/AWB controller (completely detached from scene & ISP).
    pub fn distill_controller(&mut self, render_rgb_det: &Tensor<3>, view_idx: usize) {
        if !self.cfg.controller || (!self.cfg.exposure && !self.cfg.ccm) {
            return;
        }
        let [h, w, _] = render_rgb_det.dims();
        let cache = self.ensure_spatial(h, w, &render_rgb_det.device());
        let inner = render_rgb_det.device();
        let target_exp = if self.cfg.exposure {
            self.exposure
                .clone()
                .without_autodiff()
                .slice(view_idx..view_idx + 1)
        } else {
            Tensor::<1>::zeros([1], &inner)
        };
        let target_col = if self.cfg.ccm {
            self.color
                .clone()
                .without_autodiff()
                .slice(s![view_idx..view_idx + 1, ..])
                .reshape([COLOR_PARAMS])
        } else {
            Tensor::<1>::zeros([COLOR_PARAMS], &inner)
        };
        let lr = self.cfg.controller_lr;
        if let Some(ctrl) = &mut self.controller {
            ctrl.distill_step(render_rgb_det, &cache, target_exp, target_col, lr);
        }
    }

    pub fn clone_detached(&self) -> Self {
        Self {
            cfg: self.cfg,
            views: self.views,
            cx_px: self.cx_px,
            cy_px: self.cy_px,
            exposure: self.exposure.clone().without_autodiff(),
            vignetting: self.vignetting.clone().without_autodiff(),
            rim_knots: self.rim_knots.clone().without_autodiff(),
            flat_grid: self.flat_grid.clone().without_autodiff(),
            color: self.color.clone().without_autodiff(),
            crf: self.crf.clone().without_autodiff(),
            spatial: self.spatial.clone(),
            alternate_grid: None,
            cached_vw: self.cached_vw.clone(),
            opt_exp: self.opt_exp.clone_detached(),
            opt_vig: self.opt_vig.clone_detached(),
            opt_rim: self.opt_rim.clone_detached(),
            opt_flat: self.opt_flat.clone_detached(),
            opt_col: self.opt_col.clone_detached(),
            opt_crf: self.opt_crf.clone_detached(),
            controller: self
                .controller
                .as_ref()
                .map(PpispController::clone_detached),
        }
    }
}

#[cfg(test)]
mod tests;
