//! Differentiable tangent planes for rectified RDF cameras.

use crate::{pose_opt::rotate_vecs_by_quat, render_budget::RenderBudgetCache};
use brush_render::{
    bwd::render_splats_with_pass,
    camera::Camera,
    gaussian_splats::{RasterPass, Splats},
    shaders::SH_C0,
};
use burn::{
    module::{Param, ParamId},
    tensor::{Bool, Device, Int, Tensor, s},
};
use glam::{Mat4, UVec2};

pub(crate) fn normalized<const D: usize>(v: Tensor<D>, eps: f32) -> Tensor<D> {
    // Clamp before sqrt so a masked zero cannot produce an infinite derivative.
    let norm = v
        .clone()
        .powi_scalar(2)
        .sum_dim(D - 1)
        .clamp_min(eps * eps)
        .sqrt();
    v / norm
}

pub fn smallest_axis_world_normals(log_scales: Tensor<2>, quats_wxyz: Tensor<2>) -> Tensor<2> {
    let axes = Tensor::<1, Int>::arange(0..3, &log_scales.device()).reshape([1, 3]);
    let axis = log_scales.argmin(1).equal(axes).float();
    normalized(
        rotate_vecs_by_quat(normalized(quats_wxyz, 1e-12), axis),
        1e-12,
    )
}

pub fn gaussian_plane_features(
    means_world: Tensor<2>,
    log_scales: Tensor<2>,
    quats_wxyz: Tensor<2>,
    world_t_cam: Mat4,
) -> (Tensor<2>, Tensor<2>) {
    let device = means_world.device();
    let (_, rotation, center) = world_t_cam.to_scale_rotation_translation();
    let rays = means_world - Tensor::<2>::from_floats([center.to_array()], &device);
    let n = smallest_axis_world_normals(log_scales, quats_wxyz);
    // The offset is invariant under the camera rotation.
    let signed = (n.clone() * rays).sum_dim(1);
    let sign = signed.clone().lower_elem(0.).float() * (-2.) + 1.;
    let [x, y, z, w] = rotation.inverse().to_array();
    let q = Tensor::from_floats([[w, x, y, z]], &device);
    (
        normalized(rotate_vecs_by_quat(q, n * sign.clone()), 1e-12),
        signed * sign,
    )
}

pub struct SurfaceRender {
    pub depth_hw1: Tensor<3>,
    pub direct_normal_hw3: Tensor<3>,
    pub valid_hw1: Tensor<3, Bool>,
}

fn rays([h, w, _]: [usize; 3], fx: f32, fy: f32, cx: f32, cy: f32, device: &Device) -> Tensor<3> {
    let x = (Tensor::<1, Int>::arange(0..w as i64, device).float() + (0.5 - cx)) / fx;
    let y = (Tensor::<1, Int>::arange(0..h as i64, device).float() + (0.5 - cy)) / fy;
    Tensor::cat(
        vec![
            x.reshape([1, w, 1]).expand([h, w, 1]),
            y.reshape([h, 1, 1]).expand([h, w, 1]),
            Tensor::ones([h, w, 1], device),
        ],
        2,
    )
}

pub fn plane_depth_from_rendered(
    normal_sum_hw3: Tensor<3>,
    offset_sum_hw1: Tensor<3>,
    alpha_hw1: Tensor<3>,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
) -> SurfaceRender {
    let ray = rays(
        normal_sum_hw3.dims(),
        fx,
        fy,
        cx,
        cy,
        &normal_sum_hw3.device(),
    );
    let denom = (normal_sum_hw3.clone() * ray).sum_dim(2);
    let ok = denom.clone().abs().greater_equal_elem(1e-4);
    let depth = offset_sum_hw1 / denom.mask_fill(ok.clone().bool_not(), 1.);
    let valid = ok
        .bool_and(alpha_hw1.greater_equal_elem(0.01))
        .bool_and(
            normal_sum_hw3
                .clone()
                .square()
                .sum_dim(2)
                .sqrt()
                .greater_equal_elem(1e-4),
        )
        .bool_and(depth.clone().is_finite())
        .bool_and(depth.clone().greater_equal_elem(0.01))
        .bool_and(depth.clone().lower_equal_elem(1e4));
    let invalid = valid.clone().bool_not();
    SurfaceRender {
        depth_hw1: depth.mask_fill(invalid.clone(), 0.),
        direct_normal_hw3: normalized(normal_sum_hw3, 1e-12).mask_fill(invalid, 0.),
        valid_hw1: valid,
    }
}

pub fn normal_from_depth(
    depth_hw1: Tensor<3>,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    valid_hw1: Tensor<3, Bool>,
) -> Tensor<3> {
    let points = rays(depth_hw1.dims(), fx, fy, cx, cy, &depth_hw1.device()) * depth_hw1;
    let pad = |p: Tensor<3>, axis: usize| {
        let len = p.dims()[axis];
        Tensor::cat(
            vec![
                p.clone().narrow(axis, 0, 1),
                p.clone(),
                p.narrow(axis, len - 1, 1),
            ],
            axis,
        )
    };
    let [h, w, _] = points.dims();
    let padded = pad(pad(points, 0), 1);
    let pixel = |y, x| padded.clone().narrow(0, y, h).narrow(1, x, w);
    let a = pixel(2, 2) - pixel(0, 0);
    let b = pixel(0, 2) - pixel(2, 0);
    let dx = a.clone() + b.clone() + (pixel(1, 2) - pixel(1, 0)) * 2.;
    let dy = a - b + (pixel(2, 1) - pixel(0, 1)) * 2.;
    normalized(dx.cross(dy, 2), 1e-6).mask_fill(valid_hw1.bool_not(), 0.)
}

/// Fast interior central-difference depth normals (avoids 2x border padding and 10 Sobel narrows).
pub fn normal_from_depth_fast(
    depth_hw1: Tensor<3>,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    valid_hw1: Tensor<3, Bool>,
) -> Tensor<3> {
    let [h, w, _] = depth_hw1.dims();
    if h < 3 || w < 3 {
        return normal_from_depth(depth_hw1, fx, fy, cx, cy, valid_hw1);
    }
    let points = rays([h, w, 1], fx, fy, cx, cy, &depth_hw1.device()) * depth_hw1;
    let dx = points.clone().slice(s![1..h - 1, 2..w, ..])
        - points.clone().slice(s![1..h - 1, 0..w - 2, ..]);
    let dy =
        points.clone().slice(s![2..h, 1..w - 1, ..]) - points.slice(s![0..h - 2, 1..w - 1, ..]);
    let inner_valid = valid_hw1.slice(s![1..h - 1, 1..w - 1, ..]);
    let inner = normalized(dx.cross(dy, 2), 1e-6).mask_fill(inner_valid.bool_not(), 0.);
    // Zero 1-px border so dimensions match [h, w, 3]; normal loss masks invalid/zero normals.
    let dev = &inner.device();
    let pad_lr = Tensor::zeros([h - 2, 1, 3], dev);
    let mid = Tensor::cat(vec![pad_lr.clone(), inner, pad_lr], 1);
    let pad_tb = Tensor::zeros([1, w, 3], dev);
    Tensor::cat(vec![pad_tb.clone(), mid, pad_tb], 0)
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct SurfaceLossConfig {
    pub depth_weight: f32,
    pub prior_weight: f32,
    pub consistency_weight: f32,
    pub final_consistency_weight: f32,
    pub consistency_boost_start: usize,
    pub consistency_boost_ramp: usize,
    pub flat_weight: f32,
    pub ratio_weight: f32,
    pub max_ratio: f32,
    pub start_step: usize,
    pub ramp_steps: usize,
    pub gate_start: Option<usize>,
    pub gate_degrees: f32,
    /// Optional cap on the longest edge of surface supervision renders and targets.
    pub max_dim: Option<u32>,
}

impl Default for SurfaceLossConfig {
    fn default() -> Self {
        Self {
            depth_weight: 3.2,
            prior_weight: 1.,
            consistency_weight: 0.5,
            final_consistency_weight: 0.55,
            consistency_boost_start: 5500,
            consistency_boost_ramp: 500,
            flat_weight: 1.,
            ratio_weight: 0.1,
            max_ratio: 2.,
            start_step: 1400,
            ramp_steps: 875,
            gate_start: Some(2625),
            gate_degrees: 30.,
            max_dim: None,
        }
    }
}

pub fn capped_size(size: UVec2, max_dim: Option<u32>) -> UVec2 {
    let Some(cap) = max_dim else {
        return size;
    };
    let longest = size.max_element();
    if longest <= cap || cap == 0 {
        return size;
    }
    UVec2::new(
        ((u64::from(size.x) * u64::from(cap)) / u64::from(longest)).max(1) as u32,
        ((u64::from(size.y) * u64::from(cap)) / u64::from(longest)).max(1) as u32,
    )
}

pub fn linear_ramp_weight(step: usize, start_step: usize, ramp_steps: usize) -> f32 {
    assert!(ramp_steps > 0);
    step.saturating_add(1)
        .saturating_sub(start_step)
        .min(ramp_steps) as f32
        / ramp_steps as f32
}

fn cosine(a: Tensor<3>, b: Tensor<3>) -> Tensor<3> {
    (normalized(a, 1e-6) * normalized(b, 1e-6))
        .sum_dim(2)
        .clamp(-1., 1.)
}

pub fn normal_contradiction_gate(
    rendered: Tensor<3>,
    prior: Tensor<3>,
    valid: Tensor<3, Bool>,
    degrees: f32,
) -> Tensor<3, Bool> {
    valid.bool_and(
        cosine(rendered.detach(), prior.detach()).greater_equal_elem(degrees.to_radians().cos()),
    )
}

pub fn median_scale_regularization(log_scales: Tensor<2>, max_ratio: f32) -> Tensor<1> {
    let scales = log_scales.exp();
    let x = scales.clone().narrow(1, 0, 1);
    let y = scales.clone().narrow(1, 1, 1);
    let z = scales.clone().narrow(1, 2, 1);
    let median = x
        .clone()
        .min_pair(y.clone())
        .max_pair(x.max_pair(y).min_pair(z));
    let max = scales.max_dim(1);
    let safe = median.mask_fill(max.clone().equal_elem(0.), 1.);
    (max / safe - max_ratio).clamp_min(0.).mean()
}

fn masked_mean(x: Tensor<3>, mask: Tensor<3, Bool>) -> Tensor<1> {
    x.mask_fill(mask.clone().bool_not(), 0.).sum() / mask.float().sum().clamp_min(1.)
}

pub fn compute_surface_losses(
    surface: &SurfaceRender,
    target_depth: Option<Tensor<3>>,
    prior_normal: Option<Tensor<3>>,
    depth_normal: Option<Tensor<3>>,
    log_scales: Tensor<2>,
    step: usize,
    cfg: &SurfaceLossConfig,
) -> Tensor<1> {
    let mut loss = if let Some(z) = target_depth {
        let valid = z.clone().greater_elem(0.);
        masked_mean((surface.depth_hw1.clone() - z).abs(), valid) * cfg.depth_weight
    } else {
        Tensor::zeros([1], &log_scales.device())
    };
    if step < cfg.start_step {
        return loss;
    }
    let ramp = linear_ramp_weight(step, cfg.start_step, cfg.ramp_steps);
    let direct = &surface.direct_normal_hw3;
    if let Some(prior) = prior_normal {
        let mut valid = surface
            .valid_hw1
            .clone()
            .bool_and(prior.clone().square().sum_dim(2).greater_elem(0.25));
        if cfg.gate_start.is_some_and(|start| step >= start) {
            valid =
                normal_contradiction_gate(direct.clone(), prior.clone(), valid, cfg.gate_degrees);
        }
        loss = loss
            + masked_mean(cosine(direct.clone(), prior).neg() + 1., valid)
                * (cfg.prior_weight * ramp);
    }
    if let Some(n) = depth_normal {
        let weight = cfg.consistency_weight
            + (cfg.final_consistency_weight - cfg.consistency_weight)
                * linear_ramp_weight(
                    step,
                    cfg.consistency_boost_start,
                    cfg.consistency_boost_ramp,
                );
        loss = loss
            + masked_mean(
                cosine(direct.clone(), n).neg() + 1.,
                surface.valid_hw1.clone(),
            ) * (weight * ramp);
    }
    if cfg.flat_weight > 0. {
        loss = loss + log_scales.clone().exp().min_dim(1).mean() * cfg.flat_weight;
    }
    if cfg.ratio_weight > 0. && step.is_multiple_of(10) {
        loss = loss + median_scale_regularization(log_scales, cfg.max_ratio) * cfg.ratio_weight;
    }
    loss
}

pub async fn render_surface(splats: &Splats, camera: &Camera, size: UVec2) -> SurfaceRender {
    render_surface_inner(splats, camera, size, None).await
}

pub async fn render_surface_with_budget(
    splats: &Splats,
    camera: &Camera,
    size: UVec2,
    budgets: &mut RenderBudgetCache,
) -> SurfaceRender {
    render_surface_inner(splats, camera, size, Some(budgets)).await
}

async fn render_surface_inner(
    splats: &Splats,
    camera: &Camera,
    size: UVec2,
    mut budgets: Option<&mut RenderBudgetCache>,
) -> SurfaceRender {
    let features = crate::surface_kernel::fused_gaussian_plane_features(
        splats.transforms.val(),
        camera.local_to_world().into(),
    );
    let normal = features.clone().slice(s![.., 0..3]);
    let offset = features.slice(s![.., 3..4]);
    let tw = brush_render::shaders::helpers::TILE_WIDTH;
    let num_tiles = size.x.div_ceil(tw) * size.y.div_ceil(tw);
    let num_splats = splats.num_splats();
    // Brush clips negative RGB. Encode (n+1)/2 and remove the bias with live alpha.
    let rgba = {
        let mut planes = splats.clone();
        planes.sh_coeffs = Param::initialized(
            ParamId::new(),
            (normal / (2. * SH_C0)).unsqueeze_dim::<3>(1),
        );
        let budget = budgets
            .as_deref_mut()
            .and_then(|cache| cache.prepare(num_tiles, num_splats));
        let mut pass = RasterPass::backward_image();
        if let Some(handle) = &budget {
            pass = pass.with_budget(handle.clone());
        }
        let img = render_splats_with_pass(planes, camera, size, glam::Vec3::ZERO, pass)
            .await
            .img;
        if let (Some(cache), Some(handle)) = (budgets.as_deref_mut(), &budget) {
            cache.finish(num_tiles, handle);
        }
        img
    };
    let alpha = rgba.clone().slice(s![.., .., 3..4]);
    let normal_sum = rgba.slice(s![.., .., 0..3]) * 2. - alpha.clone();
    // Keep the full metric range below Brush's 100-unit color ceiling.
    let dc = (offset / 128. - 0.5) / SH_C0;
    let offset_sum = {
        let mut planes = splats.clone();
        planes.sh_coeffs =
            Param::initialized(ParamId::new(), dc.repeat_dim(1, 3).unsqueeze_dim::<3>(1));
        let budget = budgets
            .as_deref_mut()
            .and_then(|cache| cache.prepare(num_tiles, num_splats));
        let mut pass = RasterPass::backward_image();
        if let Some(handle) = &budget {
            pass = pass.with_budget(handle.clone());
        }
        let img = render_splats_with_pass(planes, camera, size, glam::Vec3::ZERO, pass)
            .await
            .img;
        if let (Some(cache), Some(handle)) = (budgets, &budget) {
            cache.finish(num_tiles, handle);
        }
        img.slice(s![.., .., 0..1]) * 128.
    };
    let k = camera.build_pinhole_params(size);
    plane_depth_from_rendered(normal_sum, offset_sum, alpha, k.fx, k.fy, k.cx, k.cy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brush_render::gaussian_splats::SplatRenderMode;
    use burn::{backend::wgpu::WgpuDevice, module::Module};
    use glam::Vec3;

    #[test]
    fn capped_size_preserves_aspect_and_skips_smaller_views() {
        assert_eq!(
            capped_size(UVec2::new(1920, 1440), None),
            UVec2::new(1920, 1440)
        );
        assert_eq!(
            capped_size(UVec2::new(1920, 1440), Some(480)),
            UVec2::new(480, 360)
        );
        assert_eq!(
            capped_size(UVec2::new(640, 480), Some(640)),
            UVec2::new(640, 480)
        );
        assert_eq!(
            capped_size(UVec2::new(480, 640), Some(320)),
            UVec2::new(240, 320)
        );
    }

    #[test]
    fn ramp_counts_the_start_step() {
        assert_eq!(
            [9, 10, 11, 13, 20].map(|i| linear_ramp_weight(i, 10, 4)),
            [0., 0.25, 0.5, 1., 1.]
        );
    }

    fn close<const D: usize>(actual: Tensor<D>, expected: &[f32]) {
        let values = actual.into_data().try_into_vec::<f32>().unwrap();
        assert_eq!(values.len(), expected.len());
        for (x, y) in values.iter().zip(expected) {
            assert!((x - y).abs() < 1e-4, "{x} != {y}");
        }
    }
    #[test]
    fn axes_and_offsets_follow_camera_rays() {
        let device = &WgpuDevice::default().into();
        let logs = Tensor::from_floats([[0., -2., 1.], [0., 0., -2.], [-1., 0., 0.]], device);
        let q = Tensor::from_floats(
            [[1., 0., 0., 0.], [0., 2., 0., 0.], [2., 0., -2., 0.]],
            device,
        );
        close(
            smallest_axis_world_normals(logs.clone(), q.clone()),
            &[0., 1., 0., 0., 0., -1., 0., 0., 1.],
        );
        let pose = Mat4::from_rotation_translation(
            glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Vec3::new(1., 2., 3.),
        );
        let means = Tensor::from_floats([[1., 4., 6.], [1., 2., 7.], [1., 2., 8.]], device);
        let (n, d) = gaussian_plane_features(means, logs, q, pose);
        close(n, &[1., 0., 0., 0., 0., 1., 0., 0., 1.]);
        close(d, &[2., 4., 5.]);
    }

    #[test]
    fn rays_intersect_slanted_planes_and_mask_invalid_depth() {
        let dev = &WgpuDevice::default().into();
        let n = Tensor::from_floats([[[0.5, 0., 0.5]; 3]], dev);
        let d = Tensor::ones([1, 3, 1], dev);
        let surface = plane_depth_from_rendered(n, d.clone(), d, 2., 2., 1.5, 0.5);
        close(surface.depth_hw1, &[4., 2., 4. / 3.]);
        let n = Tensor::from_floats(
            [[
                [0., 0., 0.00005],
                [0., 0., 0.0002],
                [0., 0., 1.],
                [0., 0., 1.],
                [0., 0., 1.],
                [0., 0., 1.],
            ]],
            dev,
        );
        let d = Tensor::from_floats([[[0.0001], [0.0004], [1.], [-2.], [0.009], [10001.]]], dev);
        let alpha = Tensor::from_floats([[[1.], [0.01], [0.001], [1.], [1.], [1.]]], dev);
        let surface = plane_depth_from_rendered(n, d, alpha, 1., 1., 0.5, 0.5);
        close(surface.depth_hw1, &[0., 2., 0., 0., 0., 0.]);
        close(surface.valid_hw1.float(), &[0., 1., 0., 0., 0., 0.]);
    }

    #[test]
    fn sobel_normals_include_replicated_borders() {
        let dev = &WgpuDevice::default().into();
        let depth = Tensor::from_floats([[[4.], [2.], [4. / 3.]]; 3], dev);
        let valid = depth.clone().greater_elem(0.);
        let n = normal_from_depth(depth, 2., 2., 1.5, 1.5, valid);
        let a = std::f32::consts::FRAC_1_SQRT_2;
        close(n, &[a, 0., a].repeat(9));
    }

    #[test]
    fn masked_losses_follow_the_metric_schedule() {
        let dev = &WgpuDevice::default().into();
        let n = Tensor::from_floats([[[0., 0., 1.], [0., 0., 1.], [0., 0., 1.]]], dev);
        let p = Tensor::from_floats([[[0., 0., 2.], [1., 0., 0.], [0., 0., 0.]]], dev);
        let z = Tensor::from_floats([[[2.], [1.], [0.]]], dev);
        let valid = z.clone().greater_elem(0.);
        close(
            normal_contradiction_gate(n.clone(), p.clone(), valid.clone(), 30.).float(),
            &[1., 0., 0.],
        );
        let surface = SurfaceRender {
            depth_hw1: z,
            direct_normal_hw3: n,
            valid_hw1: valid,
        };
        let target = Tensor::from_floats([[[3.], [0.], [-1.]]], dev);
        let logs = Tensor::from_floats([[1., 2., 6.], [0., 0., 0.]], dev).log();
        close(median_scale_regularization(logs.clone(), 2.), &[0.5]);
        let cfg = SurfaceLossConfig {
            start_step: 10,
            ramp_steps: 4,
            gate_start: Some(12),
            ..Default::default()
        };
        let loss = |step| {
            compute_surface_losses(
                &surface,
                Some(target.clone()),
                Some(p.clone()),
                Some(p.clone()),
                logs.clone(),
                step,
                &cfg,
            )
        };
        close(loss(9), &[3.2]);
        close(loss(10), &[3.2 + 0.25 * (0.5 + 0.5 * 0.5) + 0.5 + 0.05]);
        close(loss(14), &[3.2 + 0.5 * 0.5 + 0.5]);
    }

    async fn objective(p: [f32; 11], dev: &Device) -> (Tensor<1>, Splats) {
        let splats = Splats::from_raw(
            [p[..3].to_vec(), vec![0.1, 0.04, 2.7]].concat(),
            [p[3..7].to_vec(), vec![1., 0., 0.2, 0.]].concat(),
            [p[7..10].to_vec(), vec![-0.6, -0.7, -2.]].concat(),
            vec![0.; 6],
            vec![p[10], 0.3],
            SplatRenderMode::Default,
            dev,
        )
        .train();
        let camera = Camera {
            fov_x: 0.9,
            fov_y: 0.9,
            center_uv: glam::Vec2::splat(0.5),
            ..Default::default()
        };
        let s = render_surface(&splats, &camera, UVec2::splat(16)).await;
        let center = |x: Tensor<3>| x.narrow(0, 6, 4).narrow(1, 7, 4);
        let z = center(s.depth_hw1);
        let n = center(s.direct_normal_hw3);
        let prior = Tensor::from_floats([[[0.6, 0., 0.8]]], &n.device());
        (
            (z - 1.).abs().mean() + 1. - (n * prior).sum_dim(2).mean(),
            splats,
        )
    }

    #[tokio::test]
    async fn two_pass_gradients_match_centered_differences() {
        let dev = &WgpuDevice::default().into();
        let p = [-0.19, 0.1, 2., 1., 0.12, -0.1, 0.04, -1., -0.8, -1.8, 0.1];
        let (loss, splats) = objective(p, dev).await;
        let grads = loss.backward();
        let transforms = splats
            .transforms
            .val()
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let opacity = splats
            .raw_opacities
            .val()
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap()[0];
        for i in [0, 2, 5, 7, 10] {
            let analytic = if i == 10 { opacity } else { transforms[i] };
            let eps = 0.003;
            let mut plus = p;
            let mut minus = p;
            plus[i] += eps;
            minus[i] -= eps;
            let fd = (objective(plus, dev).await.0.into_scalar::<f32>()
                - objective(minus, dev).await.0.into_scalar::<f32>())
                / (2. * eps);
            eprintln!("parameter {i}: analytic {analytic} finite difference {fd}");
            assert!(fd.abs() > 1e-4 && (analytic - fd).abs() < 0.001 + 0.01 * fd.abs());
        }
    }
}
