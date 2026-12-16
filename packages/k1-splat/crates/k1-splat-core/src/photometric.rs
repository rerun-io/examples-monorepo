//! Stipple v2 online radial vignette and per-image affine exposure calibration.

use burn::{
    Tensor,
    backend::{AutodiffBackend, Dispatch},
    tensor::{Device, Gradients, Int},
};
use std::marker::PhantomData;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum PhotometricMode {
    #[default]
    Off,
    /// Shared 5-parameter radial vignette V(x) only (a_i = b_i = 0, Stipple §4.2 EV/EMH/MI).
    Vignette,
    /// Shared radial vignette V(x) + per-image affine exposure (a_i, b_i) (Stipple §4.2 MG/MO/TR).
    Full,
}

/// One sensor with a dense table indexed only by training view. Burn 0.22
/// dispatches Tensor<D> on the supplied device at runtime; B names the intended
/// autodiff backend. All optimizer state stays on the inner device.
pub struct PhotometricModel<B: AutodiffBackend = Dispatch> {
    params: Tensor<1>,
    views: usize,
    mode: PhotometricMode,
    /// Pre-cached normalized sensor coordinate grids `[1, w, 1]` and `[h, 1, 1]` for fast training.
    cached_grid: Option<(usize, usize, Tensor<3>, Tensor<3>)>,
    /// Detached cached radial vignette image `[h, w, 1]` reused on non-update steps.
    cached_vignette: Option<(usize, usize, Tensor<3>)>,
    first: Tensor<1>,
    second: Tensor<1>,
    step: i32,
    backend: PhantomData<B>,
}

impl<B: AutodiffBackend> PhotometricModel<B> {
    pub fn new(views: usize, device: &Device) -> Self {
        Self::with_mode(views, PhotometricMode::Full, None, device)
    }

    pub fn with_mode(
        views: usize,
        mode: PhotometricMode,
        image_hw: Option<(usize, usize)>,
        device: &Device,
    ) -> Self {
        assert!(views > 0);
        let inner = device.clone().without_autodiff();
        let zeros = Tensor::zeros([5 + 2 * views], &inner);
        let cached_grid = image_hw.map(|(h, w)| {
            let (xg, yg) = Self::build_coords(h, w, &inner);
            (h, w, xg, yg)
        });
        Self {
            params: zeros.clone().autodiff().require_grad(),
            views,
            mode,
            cached_grid,
            cached_vignette: None,
            first: zeros.clone(),
            second: zeros,
            step: 0,
            backend: PhantomData,
        }
    }

    fn build_coords(h: usize, w: usize, device: &Device) -> (Tensor<3>, Tensor<3>) {
        let radius = 0.5 * (w as f32).hypot(h as f32);
        let x = ((Tensor::<1, Int>::arange(0..w as i64, device).float() - (w as f32 - 1.) * 0.5)
            / radius)
            .reshape([1, w, 1]);
        let y = ((Tensor::<1, Int>::arange(0..h as i64, device).float() - (h as f32 - 1.) * 0.5)
            / radius)
            .reshape([h, 1, 1]);
        (x, y)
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

    fn vignette(&self, params: Tensor<1>, [h, w, c]: [usize; 3]) -> Tensor<3> {
        assert_eq!(c, 3);
        let device = params.device();
        let (x_base, y_base) = if let Some((ch, cw, ref xg, ref yg)) = self.cached_grid
            && ch == h
            && cw == w
        {
            if device.is_autodiff() {
                (xg.clone().autodiff(), yg.clone().autodiff())
            } else {
                (xg.clone(), yg.clone())
            }
        } else {
            Self::build_coords(h, w, &device)
        };
        let v = |i: usize| params.clone().slice([i..i + 1]).reshape([1, 1, 1]);
        let x = x_base - v(3);
        let y = y_base - v(4);
        let r2 = x.square() + y.square();
        let [a, b, c] = Self::radial_coefficients(&params).map(|t| t.reshape([1, 1, 1]));
        (((r2.clone() * c + b) * r2.clone() + a) * r2 + 1.).clamp(0.15, 1.5)
    }

    /// HWC RGB, with gradients through the render and the sensor parameters.
    pub fn apply_to_render(&self, render_rgb: Tensor<3>, view_idx: usize) -> Tensor<3> {
        assert!(view_idx < self.views);
        let v = self.vignette(self.params.clone(), render_rgb.dims());
        match self.mode {
            PhotometricMode::Off => render_rgb.autodiff().clamp(0., 1.),
            PhotometricMode::Vignette => (render_rgb.autodiff() * v).clamp(0., 1.),
            PhotometricMode::Full => {
                let scalar = |i: usize| self.params.clone().slice([i..i + 1]).reshape([1, 1, 1]);
                let a = scalar(5 + view_idx);
                let b = scalar(5 + self.views + view_idx);
                (render_rgb.autodiff() * v * a.exp() + b).clamp(0., 1.)
            }
        }
    }

    /// Fast training path: when `update_vignette` is false in `Vignette` mode, reuses a
    /// detached cached `[h, w, 1]` vignette map instead of rebuilding the polynomial on the
    /// autodiff tape every step.
    pub fn apply_to_render_cached(
        &mut self,
        render_rgb: Tensor<3>,
        view_idx: usize,
        update_vignette: bool,
    ) -> Tensor<3> {
        if self.mode == PhotometricMode::Vignette && !update_vignette {
            let [h, w, _] = render_rgb.dims();
            let v_det = match &self.cached_vignette {
                Some((ch, cw, v)) if *ch == h && *cw == w => v.clone(),
                _ => {
                    let v = self.vignette(self.params.clone().without_autodiff(), [h, w, 3]);
                    self.cached_vignette = Some((h, w, v.clone()));
                    v
                }
            };
            return (render_rgb.autodiff() * v_det.autodiff()).clamp(0., 1.);
        }
        self.apply_to_render(render_rgb, view_idx)
    }

    pub fn mode(&self) -> PhotometricMode {
        self.mode
    }

    /// No exposure lookup or fitting on a held-out image.
    pub fn eval_render_aligned(&self, render_rgb: Tensor<3>) -> Tensor<3> {
        let v = self.vignette(self.params.clone().without_autodiff(), render_rgb.dims());
        (render_rgb.without_autodiff() * v).clamp(0., 1.)
    }

    /// Detached snapshot copy for frozen live-stream evaluation.
    pub fn clone_detached(&self) -> Self {
        Self {
            params: self.params.clone().without_autodiff(),
            views: self.views,
            mode: self.mode,
            cached_grid: self.cached_grid.clone(),
            cached_vignette: self.cached_vignette.clone(),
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
        if self.mode != PhotometricMode::Full {
            return Tensor::zeros([1], &self.params.device());
        }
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
        let Some(g) = self.params.grad_remove(grads) else {
            return;
        };
        self.step += 1;
        self.first = self.first.clone() * 0.9 + g.clone() * 0.1;
        self.second = self.second.clone() * 0.999 + g.square() * 0.001;
        let m = self.first.clone() / (1. - 0.9_f32.powi(self.step));
        let v = self.second.clone() / (1. - 0.999_f32.powi(self.step));
        let updated = self.params.clone().without_autodiff() - m * lr / (v.sqrt() + 1e-8);
        let vig = updated.clone().slice([0..3]).clamp(-1.0, 0.5);
        let ctr = updated.clone().slice([3..5]).clamp(-0.25, 0.25);
        let next = match self.mode {
            PhotometricMode::Full => {
                let a = updated.clone().slice([5..5 + self.views]).clamp(-0.7, 0.7);
                let b = updated
                    .slice([5 + self.views..5 + 2 * self.views])
                    .clamp(-0.25, 0.25);
                Tensor::cat(vec![vig, ctr, a, b], 0)
            }
            PhotometricMode::Vignette | PhotometricMode::Off => {
                let zeros = Tensor::zeros([2 * self.views], &updated.device());
                Tensor::cat(vec![vig, ctr, zeros], 0)
            }
        };
        self.params = next.autodiff().require_grad();
        self.cached_vignette = None;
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

    #[test]
    fn vignette_only_keeps_exposures_zero() {
        let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
        let mut model = PhotometricModel::<burn::backend::Dispatch>::with_mode(
            2,
            PhotometricMode::Vignette,
            Some((16, 16)),
            &device,
        );
        let ad = device.clone().autodiff();
        let img = Tensor::<3>::full([16, 16, 3], 0.5, &ad);
        let out = model.apply_to_render(img, 0);
        let target = Tensor::<3>::full([16, 16, 3], 0.3, &ad);
        let mut grads = (out - target).square().mean().backward();
        model.step_optimizer(&mut grads, 1e-2);
        let p: Vec<f32> = model.parameters().into_data().try_into_vec().unwrap();
        assert!(p[5..].iter().all(|&x| x == 0.0));
        assert!(p[0..3].iter().any(|&x| x.abs() > 1e-6));
    }
}
