//! Lightweight online-distilled novel-view AE/AWB controller for PPISP.

use burn::{
    Tensor,
    tensor::{Device, TensorData, s},
};

use crate::adam::AdamBuf;

use super::{CTRL_GRID, CTRL_HID, CTRL_IN, CTRL_OUT, spatial::SpatialCache};

/// Compact 2-layer MLP predicting novel-view `(exposure, color_params[8])` from
/// detached rendered radiance statistics (online-distilled from per-frame PPISP params).
pub(super) struct PpispController {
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
    pub(super) trained_steps: usize,
}

impl PpispController {
    pub(super) fn new(inner: &Device) -> Self {
        let init_mat = |rows: usize, cols: usize, seed_offset: u64| -> Tensor<2> {
            let scale = (2.0 / rows as f32).sqrt() * 0.35;
            let mut vals = Vec::with_capacity(rows * cols);
            let mut s = 0x9e3779b97f4a7c15u64 ^ seed_offset;
            for _ in 0..(rows * cols) {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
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
        let rs = (r.clone() - rm.clone().reshape([1, 1, 1]))
            .square()
            .mean()
            .clamp_min(1e-6)
            .sqrt();
        let gs = (g.clone() - gm.clone().reshape([1, 1, 1]))
            .square()
            .mean()
            .clamp_min(1e-6)
            .sqrt();
        let bs = (b.clone() - bm.clone().reshape([1, 1, 1]))
            .square()
            .mean()
            .clamp_min(1e-6)
            .sqrt();

        let lum = (r.clone() * 0.299 + g.clone() * 0.587 + b.clone() * 0.114).clamp_min(1e-4);
        let log_lum = lum.log();
        let llm = log_lum.clone().mean();
        let lls = (log_lum - llm.clone().reshape([1, 1, 1]))
            .square()
            .mean()
            .clamp_min(1e-6)
            .sqrt();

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
        let h1 =
            (x.matmul(self.w1.clone()) + self.b1.clone().reshape([1, CTRL_HID])).clamp_min(0.0);
        let h2 =
            (h1.matmul(self.w2.clone()) + self.b2.clone().reshape([1, CTRL_HID])).clamp_min(0.0);
        h2.matmul(self.w3.clone()) + self.b3.clone().reshape([1, CTRL_OUT])
    }

    pub(super) fn predict_detached(
        &self,
        rgb_det: &Tensor<3>,
        cache: &SpatialCache,
    ) -> (Tensor<1>, Tensor<1>) {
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
        let exp = out.clone().slice(0..1).clamp(-2.5, 2.5);
        let col = out.slice(1..CTRL_OUT).clamp(-4.0, 4.0);
        (exp, col)
    }

    pub(super) fn distill_step(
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

    pub(super) fn clone_detached(&self) -> Self {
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
