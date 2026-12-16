//! Precomputed spatial coordinate and separable interpolation grids for PPISP + GOFish.

use burn::{
    Tensor,
    tensor::{Device, Int, TensorData},
};

use super::{CTRL_GRID, FLAT_GRID, RIM_KNOTS};

/// Precomputed spatial coordinate and separable interpolation grids for `[h, w]`.
#[derive(Clone)]
pub(super) struct SpatialCache {
    pub(super) h: usize,
    pub(super) w: usize,
    /// `[1, w, 1]` and `[h, 1, 1]` normalized by `max(w, h)` (PPISP convention).
    pub(super) u_grid: Tensor<3>,
    pub(super) v_grid: Tensor<3>,
    /// ReLU(t - k/K) depends only on the camera and resolution.
    pub(super) rim_hinges: [Tensor<3>; RIM_KNOTS],
    /// Binary outer-half mask `(rho > 0.5)` of shape `[h, w, 1]`.
    pub(super) outer_mask: Tensor<3>,
    /// Separable bilinear upsampling matrices `[h, FLAT_GRID]` and `[FLAT_GRID, w]`.
    pub(super) flat_wy: Tensor<2>,
    pub(super) flat_wx: Tensor<2>,
    /// Separable box-average pooling matrices `[CTRL_GRID, h]` and `[w, CTRL_GRID]` for controller.
    pub(super) pool_y: Tensor<2>,
    pub(super) pool_x: Tensor<2>,
}

impl SpatialCache {
    pub(super) fn build(h: usize, w: usize, cx_px: f32, cy_px: f32, device: &Device) -> Self {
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
            rim_hinges: std::array::from_fn(|k| {
                (t_outer.clone() - k as f32 / RIM_KNOTS as f32).clamp_min(0.0)
            }),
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
