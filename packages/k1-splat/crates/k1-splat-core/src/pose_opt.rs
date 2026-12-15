//! Zero-kernel per-view photometric camera pose refinement ("Approach B" autodiff).
//!
//! Applies a learnable per-view SE(3) delta (SO(3) axis-angle + translation)
//! differentiably to splat means and quaternions about the camera center before
//! calling Brush's rasterizer, so gradients flow back into per-view poses via
//! Burn autodiff without modifying any WGSL/CubeCL kernel.

use brush_render::camera::Camera;
use burn::tensor::{Device, Gradients, Tensor, s};
use glam::{Quat, Vec3};

/// Per-view learnable SE(3) camera corrections `[max_views, 6]`:
/// columns `0..3` = SO(3) axis-angle rotation `w`, columns `3..6` = translation `t`.
pub struct PoseRefiner {
    deltas: Tensor<2>,
    first: Tensor<2>,
    second: Tensor<2>,
    views: usize,
    step: i32,
    max_rot_rad: f32,
    max_trans_m: f32,
}

/// Numerically-safe axis-angle `[1, 3]` -> unit quaternion `[1, 4]` (`wxyz`).
fn axisangle_to_quat(w: Tensor<2>) -> Tensor<2> {
    let theta = w.clone().powi_scalar(2).sum_dim(1).add_scalar(1e-12).sqrt();
    let half = theta.clone().mul_scalar(0.5);
    let qw = half.clone().cos();
    let scale = half.sin().div(theta);
    let xyz = w.mul(scale);
    Tensor::cat(vec![qw, xyz], 1)
}

/// Rotate `[N, 3]` vectors `v` by broadcast `[1, 4]` unit quaternion `q` (`wxyz`).
fn rotate_vecs_by_quat(q: Tensor<2>, v: Tensor<2>) -> Tensor<2> {
    let qw = q.clone().slice(s![.., 0..1]);
    let qx = q.clone().slice(s![.., 1..2]);
    let qy = q.clone().slice(s![.., 2..3]);
    let qz = q.slice(s![.., 3..4]);

    let vx = v.clone().slice(s![.., 0..1]);
    let vy = v.clone().slice(s![.., 1..2]);
    let vz = v.clone().slice(s![.., 2..3]);

    // t = 2 * (q_xyz x v), v' = v + qw * t + (q_xyz x t)
    let tx = (qy.clone() * vz.clone() - qz.clone() * vy.clone()) * 2.0;
    let ty = (qz.clone() * vx.clone() - qx.clone() * vz.clone()) * 2.0;
    let tz = (qx.clone() * vy.clone() - qy.clone() * vx.clone()) * 2.0;

    let rx = vx + qw.clone() * tx.clone() + (qy.clone() * tz.clone() - qz.clone() * ty.clone());
    let ry = vy + qw.clone() * ty.clone() + (qz * tx.clone() - qx.clone() * tz.clone());
    let rz = vz + qw * tz + (qx * ty - qy * tx);
    Tensor::cat(vec![rx, ry, rz], 1)
}

/// Hamilton product `a * b` (both `wxyz`), broadcasting `[1, 4]` `a` over `[N, 4]` `b`.
fn quat_mul_wxyz(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    let aw = a.clone().slice(s![.., 0..1]);
    let ax = a.clone().slice(s![.., 1..2]);
    let ay = a.clone().slice(s![.., 2..3]);
    let az = a.slice(s![.., 3..4]);

    let bw = b.clone().slice(s![.., 0..1]);
    let bx = b.clone().slice(s![.., 1..2]);
    let by = b.clone().slice(s![.., 2..3]);
    let bz = b.slice(s![.., 3..4]);

    let w = aw.clone() * bw.clone()
        - ax.clone() * bx.clone()
        - ay.clone() * by.clone()
        - az.clone() * bz.clone();
    let x = aw.clone() * bx.clone() + ax.clone() * bw.clone() + ay.clone() * bz.clone()
        - az.clone() * by.clone();
    let y = aw.clone() * by.clone() - ax.clone() * bz.clone()
        + ay.clone() * bw.clone()
        + az.clone() * bx.clone();
    let z = aw * bz + ax * by - ay * bx + az * bw;
    Tensor::cat(vec![w, x, y, z], 1)
}

impl PoseRefiner {
    pub fn new(views: usize, device: &Device) -> Self {
        assert!(views > 0);
        let inner = device.clone().without_autodiff();
        let zeros = Tensor::<2>::zeros([views, 6], &inner);
        Self {
            deltas: zeros.clone().autodiff().require_grad(),
            first: zeros.clone(),
            second: zeros,
            views,
            step: 0,
            max_rot_rad: 0.08,
            max_trans_m: 0.10,
        }
    }

    /// Differentiably apply view `view_idx`'s SE(3) correction to packed `[N, 10]`
    /// transforms (`means(3), quat_wxyz(4), log_scales(3)`) rotated about `cam_pos`.
    pub fn apply(&self, transforms: Tensor<2>, view_idx: usize, cam_pos: Vec3) -> Tensor<2> {
        assert!(view_idx < self.views);
        let device = transforms.device();
        let delta = self.deltas.clone().slice(s![view_idx..view_idx + 1, 0..6]);
        let w = delta.clone().slice(s![.., 0..3]);
        let t = delta.slice(s![.., 3..6]);
        let qd = axisangle_to_quat(w);

        let means = transforms.clone().slice(s![.., 0..3]);
        let quats = transforms.clone().slice(s![.., 3..7]);
        let scales = transforms.slice(s![.., 7..10]);

        let cam =
            Tensor::<1>::from_floats([cam_pos.x, cam_pos.y, cam_pos.z], &device).reshape([1, 3]);
        let means_rot = rotate_vecs_by_quat(qd.clone(), means - cam.clone());
        let means_new = means_rot + cam + t;
        let quats_new = quat_mul_wxyz(qd, quats);
        Tensor::cat(vec![means_new, quats_new, scales], 1)
    }

    /// Mild L2 prior anchoring active pose deltas to the Sim(3) tracker frame.
    pub fn prior_loss(&self, active_views: usize, weight: f32) -> Tensor<1> {
        let n = active_views.clamp(1, self.views);
        self.deltas
            .clone()
            .slice(s![0..n, 0..6])
            .square()
            .mean()
            * weight
    }

    /// Update per-view pose deltas via Adam on detached tensors with trust-region clamping.
    pub fn step_optimizer(&mut self, grads: &mut Gradients, lr: f32) {
        let Some(g) = self.deltas.grad_remove(grads) else {
            return;
        };
        self.step += 1;
        self.first = self.first.clone() * 0.9 + g.clone() * 0.1;
        self.second = self.second.clone() * 0.999 + g.square() * 0.001;
        let m = self.first.clone() / (1.0 - 0.9_f32.powi(self.step));
        let v = self.second.clone() / (1.0 - 0.999_f32.powi(self.step));
        let updated = self.deltas.clone().without_autodiff() - m * lr / (v.sqrt() + 1e-8);
        let rot = updated
            .clone()
            .slice(s![.., 0..3])
            .clamp(-self.max_rot_rad, self.max_rot_rad);
        let trans = updated
            .slice(s![.., 3..6])
            .clamp(-self.max_trans_m, self.max_trans_m);
        self.deltas = Tensor::cat(vec![rot, trans], 1).autodiff().require_grad();
    }

    /// Zero out deltas and Adam moments for frames whose poses were revised by causal PGO/GBA.
    pub fn reset_views(&mut self, indices: &[usize]) {
        if indices.is_empty() {
            return;
        }
        let inner = self.first.device();
        let mut mask = vec![1.0_f32; self.views];
        for &idx in indices {
            if idx < self.views {
                mask[idx] = 0.0;
            }
        }
        let m = Tensor::<1>::from_floats(mask.as_slice(), &inner).reshape([self.views, 1]);
        self.first = self.first.clone() * m.clone();
        self.second = self.second.clone() * m.clone();
        self.deltas = (self.deltas.clone().without_autodiff() * m)
            .autodiff()
            .require_grad();
    }

    /// Return the equivalent corrected camera for `view_idx` (for inspection / tests).
    pub async fn corrected_camera(&self, base: &Camera, view_idx: usize) -> Camera {
        let data: Vec<f32> = self
            .deltas
            .clone()
            .without_autodiff()
            .slice(s![view_idx..view_idx + 1, 0..6])
            .into_data_async()
            .await
            .expect("read pose delta")
            .try_into_vec()
            .expect("f32");
        let w = Vec3::new(data[0], data[1], data[2]);
        let t = Vec3::new(data[3], data[4], data[5]);
        let qd_inv = Quat::from_scaled_axis(w).conjugate();
        let mut cam = *base;
        cam.position = base.position - qd_inv * t;
        cam.rotation = (qd_inv * base.rotation).normalize();
        cam
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::wgpu::WgpuDevice;

    #[test]
    fn zero_delta_is_exact_identity() {
        let dev: Device = WgpuDevice::default().into();
        let ad = dev.clone().autodiff();
        let refiner = PoseRefiner::new(3, &dev);
        let transforms = Tensor::<2>::from_floats(
            [
                [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0],
                [-0.5, 0.25, 1.5, 0.70710677, 0.0, 0.70710677, 0.0, -2.0, -1.5, -1.0],
            ],
            &ad,
        );
        let out = refiner.apply(transforms.clone(), 1, Vec3::new(0.4, -0.2, 0.8));
        let diff: f32 = (out - transforms)
            .abs()
            .max()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap()[0];
        assert!(diff < 1e-5, "max diff {diff}");
    }

    #[test]
    fn gradients_flow_to_view_delta_only() {
        let dev: Device = WgpuDevice::default().into();
        let ad = dev.clone().autodiff();
        let mut refiner = PoseRefiner::new(3, &dev);
        let transforms = Tensor::<2>::from_floats(
            [[1.0, -0.5, 2.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0]],
            &ad,
        );
        let out = refiner.apply(transforms, 1, Vec3::new(0.2, 0.3, -0.1));
        let loss = out.slice(s![.., 0..3]).square().sum();
        let mut grads = loss.backward();
        refiner.step_optimizer(&mut grads, 1e-3);
        let d: Vec<f32> = refiner
            .deltas
            .clone()
            .without_autodiff()
            .into_data()
            .try_into_vec()
            .unwrap();
        assert!(d[0..6].iter().all(|&x| x == 0.0), "view 0 should stay zero");
        assert!(
            d[6..12].iter().any(|&x| x.abs() > 1e-6),
            "view 1 should update"
        );
        assert!(d[12..18].iter().all(|&x| x == 0.0), "view 2 should stay zero");
        refiner.reset_views(&[1]);
        let after: Vec<f32> = refiner
            .deltas
            .clone()
            .without_autodiff()
            .into_data()
            .try_into_vec()
            .unwrap();
        assert!(after.iter().all(|&x| x == 0.0));
    }
}
