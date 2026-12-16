//! Shared small-tensor Adam optimizer state on the inner (non-autodiff) device.

use burn::tensor::{Device, Tensor};

pub(crate) struct AdamBuf<const D: usize> {
    m: Tensor<D>,
    v: Tensor<D>,
    step: i32,
}

impl<const D: usize> AdamBuf<D> {
    pub(crate) fn zeros(shape: [usize; D], device: &Device) -> Self {
        Self {
            m: Tensor::zeros(shape, device),
            v: Tensor::zeros(shape, device),
            step: 0,
        }
    }

    pub(crate) fn device(&self) -> Device {
        self.m.device()
    }

    pub(crate) fn update(&mut self, param: Tensor<D>, grad: Tensor<D>, lr: f32) -> Tensor<D> {
        self.step += 1;
        self.m = self.m.clone() * 0.9 + grad.clone() * 0.1;
        self.v = self.v.clone() * 0.999 + grad.square() * 0.001;
        let m_hat = self.m.clone() / (1.0 - 0.9_f32.powi(self.step));
        let v_hat = self.v.clone() / (1.0 - 0.999_f32.powi(self.step));
        param - m_hat * lr / (v_hat.sqrt() + 1e-8)
    }

    pub(crate) fn mask_moments(&mut self, mask: Tensor<D>) {
        self.m = self.m.clone() * mask.clone();
        self.v = self.v.clone() * mask;
    }

    pub(crate) fn clone_detached(&self) -> Self {
        Self {
            m: self.m.clone(),
            v: self.v.clone(),
            step: self.step,
        }
    }
}
