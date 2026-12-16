//! Sparse pixel supervision, Gaussian ordering and fast training schedules.

use brush_loss::{ImageLossConfig, image_loss};
use brush_render::Splats;
use burn::tensor::{Int, Tensor, TensorData};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Density {
    Quarter,
    Half,
    Full,
}
impl Density {
    pub fn stride(self) -> usize {
        match self {
            Self::Quarter => 4,
            Self::Half => 2,
            Self::Full => 1,
        }
    }
}

/// Inverse-probability weights, row major. Rank interleaved gradient noise
/// within each 8x8 stratum to balance even small raster tiles. A golden-ratio
/// step (39/64) visits every rank once per cycle, even at cropped edges.
/// This low-discrepancy approximation needs no external texture.
pub fn stbn_weights(height: usize, width: usize, step: usize, density: Density) -> Vec<f32> {
    static RANK: std::sync::OnceLock<[u8; 128 * 128]> = std::sync::OnceLock::new();
    let rank = RANK.get_or_init(|| {
        let mut rank = [0; 128 * 128];
        for y in (0..128).step_by(8) {
            for x in (0..128).step_by(8) {
                let mut pixels: [usize; 64] =
                    std::array::from_fn(|i| (y + i / 8) * 128 + x + i % 8);
                let noise = |i: usize| {
                    (52.9829189
                        * ((i % 128) as f64 * 0.06711056 + (i / 128) as f64 * 0.00583715).fract())
                    .fract()
                };
                pixels.sort_by(|&a, &b| noise(a).total_cmp(&noise(b)));
                for (r, i) in pixels.into_iter().enumerate() {
                    rank[i] = r as u8;
                }
            }
        }
        rank
    });
    let stride = density.stride();
    let phase = (step % 64) * 39;
    (0..height * width)
        .map(|i| {
            let r = rank[(i / width % 128) * 128 + i % width % 128] as usize;
            if (r + phase) % 64 < 64 / stride {
                stride as f32
            } else {
                0.
            }
        })
        .collect()
}

/// Cache one complete 64-step cycle on the training device.
pub struct StbnMask(Vec<Tensor<3>>);

impl StbnMask {
    pub fn new(size: glam::UVec2, density: Density, device: &burn::tensor::Device) -> Self {
        Self::new_with_lens_mask(size, density, None, device)
    }

    pub fn new_with_lens_mask(
        size: glam::UVec2,
        density: Density,
        lens_mask: Option<&[u8]>,
        device: &burn::tensor::Device,
    ) -> Self {
        let (w, h) = (size.x as usize, size.y as usize);
        let valid_scale = lens_mask.map_or(1.0_f32, |m| {
            let valid = m.iter().filter(|&&v| v > 0).count().max(1);
            (w * h) as f32 / valid as f32
        });
        let masks = (0..64)
            .map(|phase| {
                let mut weights = stbn_weights(h, w, phase, density);
                if let Some(m) = lens_mask {
                    for (wt, &mv) in weights.iter_mut().zip(m.iter()) {
                        *wt = if mv > 0 { *wt * valid_scale } else { 0.0 };
                    }
                }
                Tensor::from_data(TensorData::new(weights, [h, w, 1]), device)
            })
            .collect();
        Self(masks)
    }

    pub fn at(&self, step: usize) -> Tensor<3> {
        self.0[step % self.0.len()].clone()
    }
}

/// Stable new-row -> old-row indices. Flat axes quantize to zero.
pub fn morton_sort_permutation(means: &[[f32; 3]]) -> Vec<u32> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in means {
        for a in 0..3 {
            assert!(p[a].is_finite());
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let mut indices: Vec<_> = (0..u32::try_from(means.len()).unwrap()).collect();
    indices.sort_by_cached_key(|&i| {
        let mut code = 0;
        for a in 0..3 {
            if hi[a] > lo[a] {
                let range = hi[a] as f64 - lo[a] as f64;
                let q =
                    (((means[i as usize][a] as f64 - lo[a] as f64) / range) * 1023.).round() as u32;
                for bit in 0..10 {
                    code |= ((q >> bit) & 1) << (3 * bit + a);
                }
            }
        }
        code
    });
    indices
}

/// Apply the same selection to every per-Gaussian field, including the
/// optional frozen mip floor. Select optimizer rows separately if live.
pub fn select_splats(mut splats: Splats, indices: Tensor<1, Int>) -> Splats {
    splats.transforms = splats
        .transforms
        .map(|x| x.select(0, indices.clone()).detach());
    splats.sh_coeffs = splats
        .sh_coeffs
        .map(|x| x.select(0, indices.clone()).detach());
    splats.raw_opacities = splats
        .raw_opacities
        .map(|x| x.select(0, indices.clone()).detach());
    splats.min_scale = splats.min_scale.map(|x| x.select(0, indices));
    splats
}

/// Run on plain splats before initializing (or rebuilding) optimizer state.
/// Equal-depth alpha blends may change order when depths tie.
pub async fn reorder_splats_by_morton(splats: Splats) -> Splats {
    let means = splats
        .means()
        .into_data_async()
        .await
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
    let (points, rest) = means.as_chunks::<3>();
    assert!(rest.is_empty());
    let order = morton_sort_permutation(points);
    let indices = Tensor::from_data(TensorData::new(order, [points.len()]), &splats.device());
    select_splats(splats, indices)
}

/// Brush packed RGB(A) targets, and optional [H,W,1] weights from
/// stbn_weights on the prediction's autodiff device. Brush uses -SSIM.
/// Masking window centers alone leaks gradients to neighboring pixels,
/// so we stop-grad the forward value and gate only the incoming gradient
/// after the full 11x11 SSIM backward pass (single image_loss call).
pub fn masked_image_loss(
    pred_rgba: Tensor<3>,
    target_rgb: Tensor<2, Int>,
    mask: Option<Tensor<3>>,
    ssim_weight: f32,
) -> Tensor<1> {
    masked_image_loss_with_alpha(pred_rgba, target_rgb, mask, ssim_weight, false)
}

pub fn masked_image_loss_with_alpha(
    pred_rgba: Tensor<3>,
    target_rgb: Tensor<2, Int>,
    mask: Option<Tensor<3>>,
    ssim_weight: f32,
    alpha_mask: bool,
) -> Tensor<1> {
    let cfg = ImageLossConfig {
        l1_weight: 1. - ssim_weight,
        ssim_weight: -ssim_weight,
        mask: alpha_mask,
        composite_bg: None,
        alpha_weight: 0.,
    };
    let Some(weights) = mask else {
        return image_loss(pred_rgba, target_rgb, cfg);
    };
    let [h, w, c] = pred_rgba.dims();
    assert_eq!(c, 4);
    assert_eq!(weights.dims(), [h, w, 1]);
    let fixed = pred_rgba.clone().detach();
    let proxy = fixed.clone() + (pred_rgba - fixed) * weights;
    image_loss(proxy, target_rgb, cfg)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum FastTrainPreset {
    Ultrafast,
    Balanced,
    Quality,
    K1Mobile,
}
impl FastTrainPreset {
    pub fn sh_degree(self) -> u32 {
        match self {
            Self::Quality => 3,
            Self::Balanced => 1,
            _ => 0,
        }
    }
    pub fn density(self) -> Density {
        match self {
            Self::Quality => Density::Full,
            Self::Balanced => Density::Half,
            _ => Density::Quarter,
        }
    }
    /// Zero-based step index.
    pub fn half_resolution(self, step: usize, total: usize) -> bool {
        self != Self::Quality && step * 10 < total * 3
    }
    /// Prune after 20% and 40% of updates. Freeze geometry count thereafter.
    pub fn prune_at(self, step: usize, total: usize) -> bool {
        self != Self::Quality && [total / 5, total * 2 / 5].contains(&(step + 1))
    }
    /// Use actual opacity (visibility-masked aux opacity would discard
    /// off-camera splats) and normalized radii from Brush project_forward.
    /// The kernel writes max(extent_x / width, extent_y / height).
    pub async fn survivors(self, splats: &Splats, radii: Tensor<1>) -> Tensor<1, Int> {
        let (alpha, radius): (f32, f32) = match self {
            Self::K1Mobile => (0.02, 0.25),
            Self::Ultrafast => (0.01, 0.5),
            Self::Balanced => (1. / 255., 0.75),
            Self::Quality => (0., f32::INFINITY),
        };
        splats
            .opacities()
            .greater_equal_elem(alpha)
            .bool_and(radii.lower_equal_elem(radius))
            .nonzero_async()
            .await
            .remove(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{backend::wgpu::WgpuDevice, tensor::Device};
    #[tokio::test]
    async fn complementary_masks_recover_dense_raster_gradients() {
        use brush_render::{bwd::render_splats, camera::Camera, gaussian_splats::SplatRenderMode};
        use burn::prelude::Module;
        use glam::{UVec2, Vec2, Vec3};
        let device = Device::from(WgpuDevice::default());
        let camera = Camera {
            fov_x: 1.,
            fov_y: 1.,
            center_uv: Vec2::splat(0.5),
            ..Default::default()
        };
        // Partial edge tiles and enough overlapping splats for two diagonal batches.
        let splats = Splats::from_raw(
            (0..40)
                .flat_map(|i| [0., 0., 1. + i as f32 * 0.01])
                .collect(),
            [1., 0., 0., 0.].repeat(40),
            vec![-1.5; 120],
            vec![0.; 120],
            vec![-3.; 40],
            SplatRenderMode::Default,
            &device,
        );
        let grad = async |step, density| {
            let tracked = splats.clone().train();
            let out = render_splats(tracked.clone(), &camera, UVec2::new(29, 23), Vec3::ZERO).await;
            let weights = Tensor::<3>::from_data(
                TensorData::new(stbn_weights(23, 29, step, density), [23, 29, 1]),
                &out.img.device(),
            );
            let g = (out.img * weights).mean().backward();
            tracked.transforms.val().grad(&g).unwrap()
        };
        let dense = grad(0, Density::Full).await;
        let mut sum = Tensor::zeros_like(&dense);
        for step in [0, 16, 32, 48] {
            sum = sum + grad(step, Density::Quarter).await;
        }
        let scale = dense.clone().abs().max().into_scalar::<f32>();
        assert!(scale > 0.);
        let error = (dense - sum / 4.).abs().max().into_scalar::<f32>();
        assert!(error < scale * 1e-4, "{error} vs {scale}");
    }

    #[tokio::test]
    async fn pruning_keeps_offscreen_but_removes_faint_and_oversized_splats() {
        let device = Device::from(WgpuDevice::default());
        let splats = Splats::from_raw(
            vec![0.; 9],
            [1., 0., 0., 0.].repeat(3),
            vec![-3.; 9],
            vec![0.; 9],
            vec![-10., 0., 0.],
            brush_render::gaussian_splats::SplatRenderMode::Default,
            &device,
        );
        let radii = Tensor::from_floats([0.01, 0., 0.3], &device);
        let indices = FastTrainPreset::K1Mobile.survivors(&splats, radii).await;
        assert_eq!(indices.dims(), [1]);
        assert_eq!(indices.into_scalar::<i32>(), 1);
    }

    #[test]
    fn schedules_switch_at_thirty_percent() {
        use FastTrainPreset::*;
        assert_eq!(Balanced.sh_degree(), 1);
        assert_eq!(Quality.density(), Density::Full);
        for p in [Ultrafast, K1Mobile] {
            assert_eq!(p.sh_degree(), 0);
            assert_eq!(p.density(), Density::Quarter);
            assert!(p.half_resolution(89, 300));
            assert!(!p.half_resolution(90, 300));
            assert!(p.prune_at(59, 300));
            assert!(!p.prune_at(299, 300));
        }
    }

    #[tokio::test]
    async fn morton_render_parity() {
        use brush_render::{
            TextureMode, camera::Camera, gaussian_splats::SplatRenderMode, render_splats,
        };
        use glam::{UVec2, Vec2, Vec3};
        let device = Device::from(WgpuDevice::default());
        let camera = Camera {
            fov_x: 1.,
            fov_y: 1.,
            center_uv: Vec2::splat(0.5),
            ..Default::default()
        };
        let splats = Splats::from_raw(
            vec![0.04, 0., 2., -0.04, 0., 1.5],
            [1., 0., 0., 0.].repeat(2),
            vec![-2.5; 6],
            vec![1., 0., 0., 0., 0., 1.],
            vec![0., 1.],
            SplatRenderMode::Default,
            &device,
        );
        let render = async |s| {
            render_splats(
                s,
                &camera,
                UVec2::new(63, 49),
                Vec3::ZERO,
                None,
                TextureMode::Float,
            )
            .await
            .0
        };
        let a = render(splats.clone()).await;
        let b = render(reorder_splats_by_morton(splats).await).await;
        assert!(a.clone().max().into_scalar::<f32>() > 0.1);
        let error = (a - b).abs().max().into_scalar::<f32>();
        assert!(error < 1e-4, "{error}");
    }

    #[test]
    fn masked_ssim_has_dense_context_and_sparse_gradients() {
        let device = Device::from(WgpuDevice::default());
        let target = Tensor::from_data(
            TensorData::new(vec![0xff608090u32 as i32; 256], [16, 16]),
            &device,
        );
        let pred = Tensor::<3>::full([16, 16, 4], 0.3, &device.autodiff()).require_grad();
        let weights = Tensor::from_data(
            TensorData::new(stbn_weights(16, 16, 2, Density::Quarter), [16, 16, 1]),
            &pred.device(),
        );
        let dense = masked_image_loss(pred.clone(), target.clone(), None, 0.2);
        let expected = pred.grad(&dense.backward()).unwrap() * weights.clone().inner();
        let sparse = masked_image_loss(pred.clone(), target, Some(weights), 0.2);
        let actual = pred.grad(&sparse.backward()).unwrap();
        let error = (actual - expected).abs().max().into_scalar::<f32>();
        assert!(error < 1e-7, "{error}");
    }

    #[test]
    fn morton_order_is_bijective_and_monotone() {
        let means = [
            [0., 0., 1.],
            [0., 1., 0.],
            [1., 0., 0.],
            [0.; 3],
            [1., 0., 0.],
        ];
        assert_eq!(morton_sort_permutation(&means), [3, 2, 4, 1, 0]);
        let line: Vec<_> = (0..1024).rev().map(|x| [x as f32, 0., -1.]).collect();
        assert!(
            morton_sort_permutation(&line)
                .into_iter()
                .eq((0..1024).rev())
        );
    }

    #[test]
    fn stbn_density_and_temporal_expectation() {
        for p in [Density::Quarter, Density::Half, Density::Full] {
            let mut sum = vec![0.0; 128 * 128];
            for step in 0..64 {
                let weights = stbn_weights(128, 128, step, p);
                assert_eq!(
                    weights.iter().filter(|&&w| w > 0.).count(),
                    16384 / p.stride()
                );
                for (total, w) in sum.iter_mut().zip(weights) {
                    *total += w;
                }
            }
            assert!(sum.iter().all(|&s| s / 64.0 == 1.0));
            let tiled = stbn_weights(129, 131, 64, p);
            assert_eq!(tiled[128 * 131 + 128], stbn_weights(1, 1, 0, p)[0]);
        }
    }
}
