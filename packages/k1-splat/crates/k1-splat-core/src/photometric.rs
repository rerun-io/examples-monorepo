//! Stipple v2 online radial vignette and per-image affine exposure calibration.

use burn::{
    Tensor,
    backend::{AutodiffBackend, Dispatch},
    tensor::{Device, Gradients, Int},
};
use std::marker::PhantomData;

/// One sensor with a dense table indexed only by training view. Burn 0.22
/// dispatches Tensor<D> on the supplied device at runtime; B names the intended
/// autodiff backend. All optimizer state stays on the inner device.
pub struct PhotometricModel<B: AutodiffBackend = Dispatch> {
    params: Tensor<1>,
    views: usize,
    first: Tensor<1>,
    second: Tensor<1>,
    step: i32,
    backend: PhantomData<B>,
}

impl<B: AutodiffBackend> PhotometricModel<B> {
    pub fn new(views: usize, device: &Device) -> Self {
        assert!(views > 0);
        let zeros = Tensor::zeros([5 + 2 * views], &device.clone().without_autodiff());
        Self {
            params: zeros.clone().autodiff().require_grad(),
            views,
            first: zeros.clone(),
            second: zeros,
            step: 0,
            backend: PhantomData,
        }
    }

    /// Detached [v1,v2,v3,vx,vy,a...,b...]. Center offsets use half diagonals.
    pub fn parameters(&self) -> Tensor<1> {
        let p = self.params.clone().without_autodiff();
        let [a, b, c] = Self::radial_coefficients(&p);
        Tensor::cat(vec![a, b, c, p.slice([3..5 + 2 * self.views])], 0)
    }

    // Optimize in an orthogonal basis on s=r² in [0,1]. Raw powers are
    // highly correlated. Gram-Schmidt gives s, s(s-3/4), s(s²-4s/3+2/5).
    // Convert back to the physical polynomial for rendering and readout.
    fn radial_coefficients(p: &Tensor<1>) -> [Tensor<1>; 3] {
        let a = p.clone().slice([0..1]);
        let b = p.clone().slice([1..2]) * 4.;
        let c = p.clone().slice([2..3]) * 12.;
        [
            a - b.clone() * 0.75 + c.clone() * 0.4,
            b - c.clone() * (4. / 3.),
            c,
        ]
    }

    fn vignette(params: Tensor<1>, [h, w, c]: [usize; 3]) -> Tensor<3> {
        assert_eq!(c, 3);
        let device = params.device();
        let radius = 0.5 * (w as f32).hypot(h as f32);
        let coordinate = |n: usize| {
            (Tensor::<1, Int>::arange(0..n as i64, &device).float() - (n as f32 - 1.) * 0.5)
                / radius
        };
        let v = |i: usize| params.clone().slice([i..i + 1]);
        let x = (coordinate(w) - v(3)).reshape([1, w, 1]);
        let y = (coordinate(h) - v(4)).reshape([h, 1, 1]);
        let r2 = x.square() + y.square();
        let [a, b, c] = Self::radial_coefficients(&params).map(|t| t.reshape([1, 1, 1]));
        ((r2.clone() * c + b) * r2.clone() + a) * r2 + 1.
    }

    /// HWC RGB, with gradients through the render and the sensor parameters.
    pub fn apply_to_render(&self, render_rgb: Tensor<3>, view_idx: usize) -> Tensor<3> {
        assert!(view_idx < self.views);
        let v = Self::vignette(self.params.clone(), render_rgb.dims());
        let scalar = |i: usize| self.params.clone().slice([i..i + 1]).reshape([1, 1, 1]);
        let a = scalar(5 + view_idx);
        let b = scalar(5 + self.views + view_idx);
        (render_rgb.autodiff() * v * a.exp() + b).clamp(0., 1.)
    }

    /// No exposure lookup or fitting on a held-out image.
    pub fn eval_render_aligned(&self, render_rgb: Tensor<3>) -> Tensor<3> {
        let v = Self::vignette(self.params.clone().without_autodiff(), render_rgb.dims());
        (render_rgb.without_autodiff() * v).clamp(0., 1.)
    }

    /// Detached snapshot copy for frozen live-stream evaluation.
    pub fn clone_detached(&self) -> Self {
        Self {
            params: self.params.clone().without_autodiff(),
            views: self.views,
            first: self.first.clone(),
            second: self.second.clone(),
            step: self.step,
            backend: PhantomData,
        }
    }

    pub fn regularization_loss(&self) -> Tensor<1> {
        self.regularization_loss_active(self.views, false)
    }

    /// Huber mean anchor over active training views `0..active_views`, with optional L2 drift damping.
    pub fn regularization_loss_active(&self, active_views: usize, l2_anchor: bool) -> Tensor<1> {
        let n = active_views.clamp(1, self.views);
        let huber = |start: usize| {
            let slice = self.params.clone().slice([start..start + n]);
            let abs = slice.clone().mean().abs();
            let q = abs.clone().clamp_max(0.1);
            let h = q.clone().square() * 0.5 + (abs - q) * 0.1;
            if l2_anchor {
                h + slice.square().mean() * 0.002
            } else {
                h
            }
        };
        huber(5) + huber(5 + self.views)
    }

    /// Adam on detached tensors. Consume only this model's gradient so Brush
    /// can still update the splats from the same backward pass.
    pub fn step_optimizer(&mut self, grads: &mut Gradients, lr: f32) {
        let g = self
            .params
            .grad_remove(grads)
            .expect("missing sensor gradient");
        self.step += 1;
        self.first = self.first.clone() * 0.9 + g.clone() * 0.1;
        self.second = self.second.clone() * 0.999 + g.square() * 0.001;
        let m = self.first.clone() / (1. - 0.9_f32.powi(self.step));
        let v = self.second.clone() / (1. - 0.999_f32.powi(self.step));
        self.params = (self.params.clone().without_autodiff() - m * lr / (v.sqrt() + 1e-8))
            .autodiff()
            .require_grad();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photometric_huber_penalizes_only_exposure_means() {
        let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
        let mut model = PhotometricModel::<burn::backend::Dispatch>::new(2, &device);
        assert_eq!(model.regularization_loss().into_scalar::<f32>(), 0.);
        model.params = Tensor::from_floats(
            [0., 0., 0., 0., 0., 0.3, 0.1, -0.15, 0.05],
            &device.autodiff(),
        )
        .require_grad();
        // mean a = 0.2 (linear), mean b = -0.05 (quadratic).
        assert!((model.regularization_loss().into_scalar::<f32>() - 0.01625).abs() < 1e-6);
    }
}
