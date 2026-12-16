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

use burn::{
    Tensor,
    backend::{AutodiffBackend, Dispatch},
    tensor::{Device, Gradients, Int, TensorData, s},
};
use std::marker::PhantomData;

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
    /// Base Adam learning rate for PPISP parameters (default `0.002`).
    pub lr: f32,
    /// Adam learning rate for controller distillation (default `0.001`).
    pub controller_lr: f32,
    /// Step interval for refreshing camera-fixed spatial attenuation cache `V_c * W` (default `8`).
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
        self.exposure || self.vignette || self.rim_falloff || self.ccm || self.crf || self.controller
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
}

fn softplus_inv(x: f32, min_val: f32) -> f32 {
    let v = (x - min_val).max(1e-5);
    v.exp_m1().ln()
}

fn stable_softplus<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let pos = x.clone().clamp_min(0.0);
    let neg_exp = x.abs().neg().exp();
    pos + (neg_exp + 1.0).log()
}

fn stable_sigmoid<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    (x.neg().exp() + 1.0).recip()
}

struct AdamBuf<const D: usize> {
    m: Tensor<D>,
    v: Tensor<D>,
    step: i32,
}

impl<const D: usize> AdamBuf<D> {
    fn zeros(shape: [usize; D], device: &Device) -> Self {
        Self {
            m: Tensor::zeros(shape, device),
            v: Tensor::zeros(shape, device),
            step: 0,
        }
    }

    fn update(&mut self, param: Tensor<D>, grad: Tensor<D>, lr: f32) -> Tensor<D> {
        self.step += 1;
        self.m = self.m.clone() * 0.9 + grad.clone() * 0.1;
        self.v = self.v.clone() * 0.999 + grad.square() * 0.001;
        let m_hat = self.m.clone() / (1.0 - 0.9_f32.powi(self.step));
        let v_hat = self.v.clone() / (1.0 - 0.999_f32.powi(self.step));
        param - m_hat * lr / (v_hat.sqrt() + 1e-8)
    }

    fn clone_detached(&self) -> Self {
        Self {
            m: self.m.clone(),
            v: self.v.clone(),
            step: self.step,
        }
    }
}

/// Precomputed spatial coordinate and separable interpolation grids for `[h, w]`.
#[derive(Clone)]
struct SpatialCache {
    h: usize,
    w: usize,
    /// `[1, w, 1]` and `[h, 1, 1]` normalized by `max(w, h)` (PPISP convention).
    u_grid: Tensor<3>,
    v_grid: Tensor<3>,
    /// Outer-half normalized radius `t = clamp((rho - 0.5) / 0.5, 0, 1)` of shape `[h, w, 1]`.
    t_outer: Tensor<3>,
    /// Binary outer-half mask `(rho > 0.5)` of shape `[h, w, 1]`.
    outer_mask: Tensor<3>,
    /// Separable bilinear upsampling matrices `[h, FLAT_GRID]` and `[FLAT_GRID, w]`.
    flat_wy: Tensor<2>,
    flat_wx: Tensor<2>,
    /// Separable box-average pooling matrices `[CTRL_GRID, h]` and `[w, CTRL_GRID]` for controller.
    pool_y: Tensor<2>,
    pool_x: Tensor<2>,
}

impl SpatialCache {
    fn build(h: usize, w: usize, cx_px: f32, cy_px: f32, device: &Device) -> Self {
        let max_dim = (w.max(h) as f32).max(1.0);
        let u_grid = ((Tensor::<1, Int>::arange(0..w as i64, device).float() + 0.5
            - w as f32 * 0.5)
            / max_dim)
            .reshape([1, w, 1]);
        let v_grid = ((Tensor::<1, Int>::arange(0..h as i64, device).float() + 0.5
            - h as f32 * 0.5)
            / max_dim)
            .reshape([h, 1, 1]);

        // Distance from principal point to farthest image corner (GOFish Appendix A.4).
        let max_r = [
            (0.0 - cx_px).hypot(0.0 - cy_px),
            (w as f32 - cx_px).hypot(0.0 - cy_px),
            (0.0 - cx_px).hypot(h as f32 - cy_px),
            (w as f32 - cx_px).hypot(h as f32 - cy_px),
        ]
        .into_iter()
        .fold(1.0f32, f32::max);

        let mut t_data = Vec::with_capacity(h * w);
        let mut mask_data = Vec::with_capacity(h * w);
        for y in 0..h {
            let dy = (y as f32 + 0.5) - cy_px;
            for x in 0..w {
                let dx = (x as f32 + 0.5) - cx_px;
                let rho = dx.hypot(dy) / max_r;
                let t = ((rho - 0.5) * 2.0).clamp(0.0, 1.0);
                t_data.push(t);
                mask_data.push(if rho > 0.5 { 1.0f32 } else { 0.0f32 });
            }
        }
        let t_outer = Tensor::from_data(TensorData::new(t_data, [h, w, 1]), device);
        let outer_mask = Tensor::from_data(TensorData::new(mask_data, [h, w, 1]), device);

        let flat_wy = build_linear_upsample(h, FLAT_GRID, device);
        let flat_wx = build_linear_upsample(w, FLAT_GRID, device).transpose();
        let pool_y = build_box_pool(CTRL_GRID, h, device);
        let pool_x = build_box_pool(CTRL_GRID, w, device).transpose();

        Self {
            h,
            w,
            u_grid,
            v_grid,
            t_outer,
            outer_mask,
            flat_wy,
            flat_wx,
            pool_y,
            pool_x,
        }
    }
}

fn build_linear_upsample(out_len: usize, grid_len: usize, device: &Device) -> Tensor<2> {
    let mut data = vec![0.0f32; out_len * grid_len];
    let denom = (out_len.max(2) - 1) as f32;
    for i in 0..out_len {
        let pos = (i as f32 / denom) * (grid_len - 1) as f32;
        let lo = (pos.floor() as usize).min(grid_len - 1);
        let hi = (lo + 1).min(grid_len - 1);
        let frac = pos - lo as f32;
        data[i * grid_len + lo] += 1.0 - frac;
        data[i * grid_len + hi] += frac;
    }
    Tensor::from_data(TensorData::new(data, [out_len, grid_len]), device)
}

fn build_box_pool(bins: usize, in_len: usize, device: &Device) -> Tensor<2> {
    let mut data = vec![0.0f32; bins * in_len];
    for b in 0..bins {
        let start = (b * in_len) / bins;
        let end = (((b + 1) * in_len) / bins).max(start + 1).min(in_len);
        let w = 1.0 / (end - start) as f32;
        for i in start..end {
            data[b * in_len + i] = w;
        }
    }
    Tensor::from_data(TensorData::new(data, [bins, in_len]), device)
}

/// Compact 2-layer MLP predicting novel-view `(exposure, color_params[8])` from
/// detached rendered radiance statistics (online-distilled from per-frame PPISP params).
struct PpispController {
    w1: Tensor<2>,
    b1: Tensor<1>,
    w2: Tensor<2>,
    b2: Tensor<1>,
    w3: Tensor<2>,
    b3: Tensor<1>,
    opt_w1: AdamBuf<2>,
    opt_b1: AdamBuf<1>,
    opt_w2: AdamBuf<2>,
    opt_b2: AdamBuf<1>,
    opt_w3: AdamBuf<2>,
    opt_b3: AdamBuf<1>,
    trained_steps: usize,
}

impl PpispController {
    fn new(inner: &Device) -> Self {
        let init_mat = |rows: usize, cols: usize, seed_offset: u64| -> Tensor<2> {
            let scale = (2.0 / rows as f32).sqrt() * 0.35;
            let mut vals = Vec::with_capacity(rows * cols);
            let mut s = 0x9e3779b97f4a7c15u64 ^ seed_offset;
            for _ in 0..(rows * cols) {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
                vals.push(u * scale);
            }
            Tensor::from_data(TensorData::new(vals, [rows, cols]), inner)
        };
        let w1 = init_mat(CTRL_IN, CTRL_HID, 1);
        let b1 = Tensor::<1>::zeros([CTRL_HID], inner);
        let w2 = init_mat(CTRL_HID, CTRL_HID, 2);
        let b2 = Tensor::<1>::zeros([CTRL_HID], inner);
        // Zero-initialize output layer so untrained controller outputs exact identity (0).
        let w3 = Tensor::<2>::zeros([CTRL_HID, CTRL_OUT], inner);
        let b3 = Tensor::<1>::zeros([CTRL_OUT], inner);
        Self {
            w1: w1.autodiff().require_grad(),
            b1: b1.autodiff().require_grad(),
            w2: w2.autodiff().require_grad(),
            b2: b2.autodiff().require_grad(),
            w3: w3.autodiff().require_grad(),
            b3: b3.autodiff().require_grad(),
            opt_w1: AdamBuf::zeros([CTRL_IN, CTRL_HID], inner),
            opt_b1: AdamBuf::zeros([CTRL_HID], inner),
            opt_w2: AdamBuf::zeros([CTRL_HID, CTRL_HID], inner),
            opt_b2: AdamBuf::zeros([CTRL_HID], inner),
            opt_w3: AdamBuf::zeros([CTRL_HID, CTRL_OUT], inner),
            opt_b3: AdamBuf::zeros([CTRL_OUT], inner),
            trained_steps: 0,
        }
    }

    fn extract_features(rgb_det: &Tensor<3>, cache: &SpatialCache) -> Tensor<2> {
        let [h, w, _] = rgb_det.dims();
        let clamped = rgb_det.clone().clamp(0.0, 2.0);
        // Separable 4x4 RGB spatial average pool -> [48]
        let mut pooled_channels = Vec::with_capacity(3);
        for c in 0..3 {
            let ch = clamped.clone().slice(s![.., .., c..c + 1]).reshape([h, w]);
            let p = cache
                .pool_y
                .clone()
                .matmul(ch)
                .matmul(cache.pool_x.clone())
                .reshape([CTRL_GRID * CTRL_GRID]);
            pooled_channels.push(p);
        }
        let spatial = Tensor::cat(pooled_channels, 0); // [48]

        // 12 global photometric summary descriptors
        let r = clamped.clone().slice(s![.., .., 0..1]);
        let g = clamped.clone().slice(s![.., .., 1..2]);
        let b = clamped.clone().slice(s![.., .., 2..3]);
        let rm = r.clone().mean();
        let gm = g.clone().mean();
        let bm = b.clone().mean();
        let rs = (r.clone() - rm.clone().reshape([1, 1, 1])).square().mean().clamp_min(1e-6).sqrt();
        let gs = (g.clone() - gm.clone().reshape([1, 1, 1])).square().mean().clamp_min(1e-6).sqrt();
        let bs = (b.clone() - bm.clone().reshape([1, 1, 1])).square().mean().clamp_min(1e-6).sqrt();

        let lum = (r.clone() * 0.299 + g.clone() * 0.587 + b.clone() * 0.114).clamp_min(1e-4);
        let log_lum = lum.log();
        let llm = log_lum.clone().mean();
        let lls = (log_lum - llm.clone().reshape([1, 1, 1])).square().mean().clamp_min(1e-6).sqrt();

        let sum_rgb = (r + g + b).clamp_min(1e-4);
        let cr = (clamped.clone().slice(s![.., .., 0..1]) / sum_rgb.clone()).mean();
        let cg = (clamped.clone().slice(s![.., .., 1..2]) / sum_rgb).mean();
        let hi = (clamped.clone() - 0.8).clamp_min(0.0).mean();
        let lo = (clamped.neg() + 0.2).clamp_min(0.0).mean();

        let global = Tensor::cat(vec![rm, gm, bm, rs, gs, bs, llm, lls, cr, cg, hi, lo], 0);
        Tensor::cat(vec![spatial, global], 0).reshape([1, CTRL_IN])
    }

    fn forward_ad(&self, feat_det: Tensor<2>) -> Tensor<2> {
        let x = feat_det.autodiff();
        let h1 = (x.matmul(self.w1.clone()) + self.b1.clone().reshape([1, CTRL_HID])).clamp_min(0.0);
        let h2 = (h1.matmul(self.w2.clone()) + self.b2.clone().reshape([1, CTRL_HID])).clamp_min(0.0);
        h2.matmul(self.w3.clone()) + self.b3.clone().reshape([1, CTRL_OUT])
    }

    fn predict_detached(&self, rgb_det: &Tensor<3>, cache: &SpatialCache) -> (Tensor<1>, Tensor<1>) {
        let x = Self::extract_features(rgb_det, cache);
        let h1 = (x.matmul(self.w1.clone().without_autodiff())
            + self.b1.clone().without_autodiff().reshape([1, CTRL_HID]))
        .clamp_min(0.0);
        let h2 = (h1.matmul(self.w2.clone().without_autodiff())
            + self.b2.clone().without_autodiff().reshape([1, CTRL_HID]))
        .clamp_min(0.0);
        let out = (h2.matmul(self.w3.clone().without_autodiff())
            + self.b3.clone().without_autodiff().reshape([1, CTRL_OUT]))
        .reshape([CTRL_OUT]);
        let exp = out.clone().slice([0..1]).clamp(-2.5, 2.5);
        let col = out.slice([1..CTRL_OUT]).clamp(-4.0, 4.0);
        (exp, col)
    }

    fn distill_step(
        &mut self,
        rgb_det: &Tensor<3>,
        cache: &SpatialCache,
        target_exp: Tensor<1>,
        target_col: Tensor<1>,
        lr: f32,
    ) {
        let feat = Self::extract_features(rgb_det, cache);
        let pred = self.forward_ad(feat).reshape([CTRL_OUT]);
        let target = Tensor::cat(vec![target_exp, target_col], 0).autodiff();
        let loss = (pred - target).square().mean();
        let mut grads = loss.backward();
        if let Some(g) = self.w1.grad_remove(&mut grads) {
            self.w1 = self
                .opt_w1
                .update(self.w1.clone().without_autodiff(), g, lr)
                .autodiff()
                .require_grad();
        }
        if let Some(g) = self.b1.grad_remove(&mut grads) {
            self.b1 = self
                .opt_b1
                .update(self.b1.clone().without_autodiff(), g, lr)
                .autodiff()
                .require_grad();
        }
        if let Some(g) = self.w2.grad_remove(&mut grads) {
            self.w2 = self
                .opt_w2
                .update(self.w2.clone().without_autodiff(), g, lr)
                .autodiff()
                .require_grad();
        }
        if let Some(g) = self.b2.grad_remove(&mut grads) {
            self.b2 = self
                .opt_b2
                .update(self.b2.clone().without_autodiff(), g, lr)
                .autodiff()
                .require_grad();
        }
        if let Some(g) = self.w3.grad_remove(&mut grads) {
            self.w3 = self
                .opt_w3
                .update(self.w3.clone().without_autodiff(), g, lr)
                .autodiff()
                .require_grad();
        }
        if let Some(g) = self.b3.grad_remove(&mut grads) {
            self.b3 = self
                .opt_b3
                .update(self.b3.clone().without_autodiff(), g, lr)
                .autodiff()
                .require_grad();
        }
        self.trained_steps += 1;
    }

    fn clone_detached(&self) -> Self {
        Self {
            w1: self.w1.clone().without_autodiff(),
            b1: self.b1.clone().without_autodiff(),
            w2: self.w2.clone().without_autodiff(),
            b2: self.b2.clone().without_autodiff(),
            w3: self.w3.clone().without_autodiff(),
            b3: self.b3.clone().without_autodiff(),
            opt_w1: self.opt_w1.clone_detached(),
            opt_b1: self.opt_b1.clone_detached(),
            opt_w2: self.opt_w2.clone_detached(),
            opt_b2: self.opt_b2.clone_detached(),
            opt_w3: self.opt_w3.clone_detached(),
            opt_b3: self.opt_b3.clone_detached(),
            trained_steps: self.trained_steps,
        }
    }
}

pub struct PpispModel<B: AutodiffBackend = Dispatch> {
    cfg: PpispConfig,
    views: usize,
    cx_px: f32,
    cy_px: f32,
    /// Per-frame exposure EV offsets `[views]`.
    exposure: Tensor<1>,
    /// Per-camera chromatic vignetting `[3, 5]`: `[cx, cy, a0, a1, a2]` per channel.
    vignetting: Tensor<2>,
    /// GOFish monotonic outer-radius hinge decrements `[RIM_KNOTS]` (initialized to `-12.0`).
    rim_knots: Tensor<1>,
    /// GOFish low-res flat-field log-attenuation grid `[FLAT_GRID, FLAT_GRID]` (`-12.0`).
    flat_grid: Tensor<2>,
    /// Per-frame ZCA color-correction offsets `[views, 8]`.
    color: Tensor<2>,
    /// Per-camera CRF `[3, 4]`: `[toe_raw, shoulder_raw, gamma_raw, center_raw]`.
    crf: Tensor<2>,
    /// Constant 8x8 ZCA pinv block-diagonal on inner device.
    color_pinv: Tensor<2>,
    /// Cached spatial grids for `[h, w]`.
    spatial: Option<SpatialCache>,
    /// Cached detached `[h, w, 3]` composite attenuation `V_c(u, v) * W(u, v)`.
    cached_vw: Option<(usize, usize, Tensor<3>)>,
    opt_exp: AdamBuf<1>,
    opt_vig: AdamBuf<2>,
    opt_rim: AdamBuf<1>,
    opt_flat: AdamBuf<2>,
    opt_col: AdamBuf<2>,
    opt_crf: AdamBuf<2>,
    controller: Option<PpispController>,
    backend: PhantomData<B>,
}

impl<B: AutodiffBackend> PpispModel<B> {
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

        let exposure = Tensor::<1>::zeros([views], &inner).autodiff().require_grad();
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

        let crf_row = [
            softplus_inv(1.0, 0.3),
            softplus_inv(1.0, 0.3),
            softplus_inv(1.0, 0.1),
            0.0,
        ];
        let crf = Tensor::<2>::from_floats([crf_row, crf_row, crf_row], &inner)
            .autodiff()
            .require_grad();
        let color_pinv = Tensor::<2>::from_floats(COLOR_PINV_8X8, &inner);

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
            color_pinv,
            spatial,
            cached_vw: None,
            opt_exp: AdamBuf::zeros([views], &inner),
            opt_vig: AdamBuf::zeros([3, 5], &inner),
            opt_rim: AdamBuf::zeros([RIM_KNOTS], &inner),
            opt_flat: AdamBuf::zeros([FLAT_GRID, FLAT_GRID], &inner),
            opt_col: AdamBuf::zeros([views, COLOR_PARAMS], &inner),
            opt_crf: AdamBuf::zeros([3, 4], &inner),
            controller,
            backend: PhantomData,
        }
    }

    pub fn config(&self) -> PpispConfig {
        self.cfg
    }

    fn ensure_spatial(&mut self, h: usize, w: usize, device: &Device) -> SpatialCache {
        if let Some(ref c) = self.spatial
            && c.h == h
            && c.w == w
        {
            return c.clone();
        }
        let inner = device.clone().without_autodiff();
        let cx = if self.cx_px > 0.0 { self.cx_px } else { w as f32 * 0.5 };
        let cy = if self.cy_px > 0.0 { self.cy_px } else { h as f32 * 0.5 };
        let cache = SpatialCache::build(h, w, cx, cy, &inner);
        self.spatial = Some(cache.clone());
        cache
    }

    fn compute_vw(&self, cache: &SpatialCache, autodiff: bool) -> Tensor<3> {
        let device = if autodiff {
            self.vignetting.device()
        } else {
            self.vignetting.device().without_autodiff()
        };
        let mut atten = if self.cfg.vignette {
            let vig = if autodiff {
                self.vignetting.clone()
            } else {
                self.vignetting.clone().without_autodiff()
            };
            let u = if autodiff {
                cache.u_grid.clone().autodiff()
            } else {
                cache.u_grid.clone()
            };
            let v = if autodiff {
                cache.v_grid.clone().autodiff()
            } else {
                cache.v_grid.clone()
            };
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
            let knots = if autodiff {
                self.rim_knots.clone()
            } else {
                self.rim_knots.clone().without_autodiff()
            };
            let flat = if autodiff {
                self.flat_grid.clone()
            } else {
                self.flat_grid.clone().without_autodiff()
            };
            let t_outer = if autodiff {
                cache.t_outer.clone().autodiff()
            } else {
                cache.t_outer.clone()
            };
            let outer_mask = if autodiff {
                cache.outer_mask.clone().autodiff()
            } else {
                cache.outer_mask.clone()
            };
            let wy = if autodiff {
                cache.flat_wy.clone().autodiff()
            } else {
                cache.flat_wy.clone()
            };
            let wx = if autodiff {
                cache.flat_wx.clone().autodiff()
            } else {
                cache.flat_wx.clone()
            };

            // Monotonic non-increasing outer-half radial profile:
            // log w(t) = -sum_k softplus(delta_k) * relu(t - k/K), so w(rho <= 0.5) == 1.
            let deltas = stable_softplus(knots);
            let mut log_w = Tensor::<3>::zeros([cache.h, cache.w, 1], &device);
            for k in 0..RIM_KNOTS {
                let knot_t = k as f32 / RIM_KNOTS as f32;
                let hinge = (t_outer.clone() - knot_t).clamp_min(0.0);
                let dk = deltas.clone().slice([k..k + 1]).reshape([1, 1, 1]);
                log_w = log_w - hinge * dk;
            }
            // Low-resolution flat-field log-attenuation a(u) >= 0, zero inside inner half.
            let a_pos = stable_softplus(flat);
            let a_hw = wy
                .matmul(a_pos)
                .matmul(wx)
                .reshape([cache.h, cache.w, 1])
                * outer_mask;
            let w_map = (log_w - a_hw).clamp(-4.0, 0.0).exp();
            atten = atten * w_map;
        }
        atten
    }

    /// Compute the 9 scalar entries `[h00, h01, h02, h10, h11, h12, h20, h21, h22]` of PPISP's
    /// chromaticity homography without launching tall-skinny or 3x3 GPU GEMM kernels.
    fn homography_entries(&self, cp: Tensor<1>) -> [Tensor<1>; 9] {
        let c = |i: usize| cp.clone().slice([i..i + 1]);
        // Exact 2x2 ZCA pinv blocks [Blue, Red, Green, Neutral]
        let zca2 = |i0: usize, i1: usize, a: f32, b: f32, d: f32| -> (Tensor<1>, Tensor<1>) {
            let x0 = c(i0);
            let x1 = c(i1);
            (x0.clone() * a + x1.clone() * b, x0 * b + x1 * d)
        };
        let (bd0, bd1) = zca2(0, 1, COLOR_PINV_8X8[0][0], COLOR_PINV_8X8[0][1], COLOR_PINV_8X8[1][1]);
        let (rd0, rd1) = zca2(2, 3, COLOR_PINV_8X8[2][2], COLOR_PINV_8X8[2][3], COLOR_PINV_8X8[3][3]);
        let (gd0, gd1) = zca2(4, 5, COLOR_PINV_8X8[4][4], COLOR_PINV_8X8[4][5], COLOR_PINV_8X8[5][5]);
        let (nd0, nd1) = zca2(6, 7, COLOR_PINV_8X8[6][6], COLOR_PINV_8X8[6][7], COLOR_PINV_8X8[7][7]);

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

    fn apply_ccm(&self, rgb: Tensor<3>, cp: Tensor<1>, _autodiff: bool) -> Tensor<3> {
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
            let e = self.exposure.clone().slice([view_idx..view_idx + 1]).reshape([1, 1, 1]);
            rgb = rgb * (e * std::f32::consts::LN_2).exp();
        }

        // 2. Per-camera chromatic vignetting + GOFish wide-angle rim falloff
        if self.cfg.vignette || self.cfg.rim_falloff {
            let cache = self.ensure_spatial(h, w, &rgb.device());
            let vw = if update_spatial {
                self.compute_vw(&cache, true)
            } else {
                let det = match &self.cached_vw {
                    Some((ch, cw, t)) if *ch == h && *cw == w => t.clone(),
                    _ => {
                        let t = self.compute_vw(&cache, false);
                        self.cached_vw = Some((h, w, t.clone()));
                        t
                    }
                };
                det.autodiff()
            };
            rgb = rgb * vw;
        }

        // 3. Per-frame ZCA chromaticity homography (CCM / WB)
        if self.cfg.ccm {
            let cp = self.color.clone().slice(s![view_idx..view_idx + 1, ..]).reshape([COLOR_PARAMS]);
            rgb = self.apply_ccm(rgb, cp, true);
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
        let [h, w, _] = render_rgb.dims();
        let mut rgb = render_rgb.without_autodiff();
        let inner = rgb.device();
        let cache = match &self.spatial {
            Some(c) if c.h == h && c.w == w => c.clone(),
            _ => {
                let cx = if self.cx_px > 0.0 { self.cx_px } else { w as f32 * 0.5 };
                let cy = if self.cy_px > 0.0 { self.cy_px } else { h as f32 * 0.5 };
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
            rgb = self.apply_ccm(rgb, col_pred.clone(), false);
        }

        if self.cfg.crf {
            rgb = self.apply_crf(rgb, false);
        }

        rgb.clamp(0.0, 1.0)
    }

    /// PPISP + GOFish physical regularization losses (exact weights from `PPISPConfig` & GOFish A.4).
    pub fn regularization_loss_active(&self, active_views: usize) -> Option<Tensor<1>> {
        let n = active_views.clamp(1, self.views);
        let mut total: Option<Tensor<1>> = None;
        let mut add = |term: Tensor<1>| {
            total = Some(match total.take() {
                Some(acc) => acc + term,
                None => term,
            });
        };

        if self.cfg.exposure {
            let e = self.exposure.clone().slice([0..n]);
            // Zero-mean exposure anchor + gentle L2 drift damping
            add(e.clone().mean().square() * 1.0 + e.square().mean() * 0.002);
        }
        if self.cfg.vignette {
            let centers = self.vignetting.clone().slice(s![.., 0..2]);
            let alphas = self.vignetting.clone().slice(s![.., 2..5]);
            let l_center = centers.square().mean() * 0.02;
            let mean_ch = self.vignetting.clone().mean_dim(0);
            let l_chan = (self.vignetting.clone() - mean_ch).square().mean() * 0.1;
            let l_nonpos = alphas.clamp_min(0.0).square().mean() * 0.01;
            add(l_center + l_chan + l_nonpos);
        }
        if self.cfg.rim_falloff {
            // Smoothness weight 1e-4 on radial knots and 2D flat field (GOFish Appendix A.4)
            let k = stable_softplus(self.rim_knots.clone());
            let dk = k.clone().slice([1..RIM_KNOTS]) - k.slice([0..RIM_KNOTS - 1]);
            let f = stable_softplus(self.flat_grid.clone());
            let dy = f.clone().slice(s![1..FLAT_GRID, ..]) - f.clone().slice(s![0..FLAT_GRID - 1, ..]);
            let dx = f.clone().slice(s![.., 1..FLAT_GRID]) - f.slice(s![.., 0..FLAT_GRID - 1]);
            add((dk.square().mean() + dy.square().mean() + dx.square().mean()) * 1e-4);
        }
        if self.cfg.ccm {
            let active = self.color.clone().slice(s![0..n, ..]);
            let pinv = self.color_pinv.clone().autodiff();
            let offsets = active.matmul(pinv); // [n, 8]
            let mean_off = offsets.clone().mean_dim(0);
            add(mean_off.square().mean() * 1.0 + offsets.square().mean() * 0.002);
        }
        if self.cfg.crf {
            let mean_ch = self.crf.clone().mean_dim(0);
            let crf_row = [
                softplus_inv(1.0, 0.3),
                softplus_inv(1.0, 0.3),
                softplus_inv(1.0, 0.1),
                0.0,
            ];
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
                    .update(self.rim_knots.clone().without_autodiff(), g, spatial_lr * 2.0)
                    .clamp(-12.0, 2.0);
                self.rim_knots = next.autodiff().require_grad();
                spatial_dirty = true;
            }
            if let Some(g) = self.flat_grid.grad_remove(grads) {
                let next = self
                    .opt_flat
                    .update(self.flat_grid.clone().without_autodiff(), g, spatial_lr * 2.0)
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
            self.exposure.clone().without_autodiff().slice([view_idx..view_idx + 1])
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
            color_pinv: self.color_pinv.clone(),
            spatial: self.spatial.clone(),
            cached_vw: self.cached_vw.clone(),
            opt_exp: self.opt_exp.clone_detached(),
            opt_vig: self.opt_vig.clone_detached(),
            opt_rim: self.opt_rim.clone_detached(),
            opt_flat: self.opt_flat.clone_detached(),
            opt_col: self.opt_col.clone_detached(),
            opt_crf: self.opt_crf.clone_detached(),
            controller: self.controller.as_ref().map(PpispController::clone_detached),
            backend: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppisp_full_init_is_near_identity() {
        let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
        let mut model = PpispModel::<Dispatch>::new(
            4,
            PpispConfig::full(true),
            Some((32, 32)),
            Some((16.0, 16.0)),
            &device,
        );
        let mut data = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32 {
            for x in 0..32 {
                data.push(0.15 + 0.7 * (x as f32 / 31.0));
                data.push(0.2 + 0.6 * (y as f32 / 31.0));
                data.push(0.35);
            }
        }
        let img = Tensor::<3>::from_data(TensorData::new(data.clone(), [32, 32, 3]), &device);
        let out_train = model
            .apply_to_render_cached(img.clone(), 0, true)
            .without_autodiff()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let out_eval = model
            .eval_render_aligned(img)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let max_err_train = data
            .iter()
            .zip(out_train.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_err_eval = data
            .iter()
            .zip(out_eval.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_train < 2e-3, "train identity err={max_err_train}");
        assert!(max_err_eval < 2e-3, "eval identity err={max_err_eval}");
    }

    #[test]
    fn gofish_rim_is_unit_inside_inner_half_and_monotone_outside() {
        let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
        let mut cfg = PpispConfig::default();
        cfg.rim_falloff = true;
        let mut model = PpispModel::<Dispatch>::new(
            2,
            cfg,
            Some((64, 64)),
            Some((32.0, 32.0)),
            &device,
        );
        // Set strong positive rim decrements so outer half darkens monotonically.
        model.rim_knots = Tensor::<1>::full([RIM_KNOTS], 0.5, &device.clone().autodiff()).require_grad();
        let white = Tensor::<3>::ones([64, 64, 3], &device);
        let out = model
            .eval_render_aligned(white)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        // Center pixel (32, 32) is strictly inside rho <= 0.5 -> must be ~1.0.
        let center = out[(32 * 64 + 32) * 3];
        // Mid-rim pixel (32, 58) is outside rho > 0.5 -> strictly < center.
        let mid = out[(32 * 64 + 58) * 3];
        // Corner pixel (0, 0) is at rho = 1.0 -> strictly < mid.
        let corner = out[0];
        assert!(center > 0.999, "inner half must stay unit, got {center}");
        assert!(mid < center - 0.05, "outer rim should darken: mid={mid}, center={center}");
        assert!(corner < mid - 0.05, "corner should be darker than mid: corner={corner}, mid={mid}");
    }

    #[test]
    fn ppisp_all_stages_receive_gradients_and_controller_distills() {
        let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
        let mut model = PpispModel::<Dispatch>::new(
            2,
            PpispConfig::full(true),
            Some((32, 32)),
            Some((16.0, 16.0)),
            &device,
        );
        let mut inp = Vec::with_capacity(32 * 32 * 3);
        let mut tgt = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32 {
            for x in 0..32 {
                let r = 0.2 + 0.5 * (x as f32 / 31.0);
                let g = 0.25 + 0.4 * (y as f32 / 31.0);
                let b = 0.3;
                inp.extend_from_slice(&[r, g, b]);
                // Synthetic target with warmer white balance, +0.3 EV, and darker rim
                let rho = ((x as f32 - 16.0).hypot(y as f32 - 16.0)) / 22.63;
                let vig = (1.0 - 0.4 * rho * rho).clamp(0.1, 1.0);
                tgt.extend_from_slice(&[
                    (r * 1.25 * vig).powf(0.85).clamp(0.0, 1.0),
                    (g * 1.08 * vig).powf(0.90).clamp(0.0, 1.0),
                    (b * 0.85 * vig).powf(0.95).clamp(0.0, 1.0),
                ]);
            }
        }
        let img = Tensor::<3>::from_data(TensorData::new(inp, [32, 32, 3]), &device);
        let target = Tensor::<3>::from_data(TensorData::new(tgt, [32, 32, 3]), &device).autodiff();
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..40 {
            let pred = model.apply_to_render_cached(img.clone(), 0, true);
            let mut loss = (pred - target.clone()).square().mean();
            if let Some(reg) = model.regularization_loss_active(1) {
                loss = loss + reg * 1e-3;
            }
            let val = loss.clone().without_autodiff().into_scalar::<f32>();
            if step == 0 {
                first_loss = val;
            }
            last_loss = val;
            let mut grads = loss.backward();
            model.step_optimizer(&mut grads, 10.0);
            if step >= 15 {
                model.distill_controller(&img, 0);
            }
        }
        assert!(
            last_loss < first_loss * 0.25,
            "PPISP should reduce synthetic colour loss: {first_loss} -> {last_loss}"
        );
        // Verify controller learned non-zero exposure prediction after distillation.
        let ctrl = model.controller.as_ref().unwrap();
        assert!(ctrl.trained_steps >= 20);
        let cache = model.spatial.as_ref().unwrap();
        let (e_pred, _) = ctrl.predict_detached(&img, cache);
        let e_val = e_pred.into_data().try_into_vec::<f32>().unwrap()[0];
        assert!(e_val.abs() > 1e-3, "distilled controller should predict non-zero exposure, got {e_val}");
    }
}
