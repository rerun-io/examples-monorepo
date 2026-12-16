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

fn ranks() -> &'static [u8; 128 * 128] {
    static RANK: std::sync::OnceLock<[u8; 128 * 128]> = std::sync::OnceLock::new();
    RANK.get_or_init(|| {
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
    })
}

/// Inverse probability weights for the CPU reference. Each 8x8 stratum
/// visits every rank over a 64-step cycle.
pub fn stbn_weights(height: usize, width: usize, step: usize, density: Density) -> Vec<f32> {
    let rank = ranks();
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

/// Keep the rank tile, never a cycle of full-resolution weight maps.
pub struct StbnMask {
    ranks: Tensor<2, Int>,
    stride: usize,
    valid_scale: f32,
    alpha_mask: bool,
}

impl StbnMask {
    pub fn new_with_lens_mask(
        size: glam::UVec2,
        density: Density,
        lens_mask: Option<&[u8]>,
        device: &burn::tensor::Device,
    ) -> Self {
        let valid_scale = lens_mask.map_or(1.0, |m| {
            assert_eq!(m.len(), (size.x * size.y) as usize);
            m.len() as f32 / m.iter().filter(|&&v| v > 0).count().max(1) as f32
        });
        Self {
            ranks: Tensor::from_data(
                TensorData::new(
                    ranks().iter().map(|&v| v as i32).collect::<Vec<_>>(),
                    [128, 128],
                ),
                device,
            ),
            stride: density.stride(),
            valid_scale,
            alpha_mask: lens_mask.is_some(),
        }
    }

    fn sampling(&self, step: usize) -> brush_loss::Sampling {
        brush_loss::Sampling {
            phase: ((step % 64) * 39 % 64) as u32,
            limit: (64 / self.stride) as u32,
            scale: self.stride as f32 * self.valid_scale,
            ..Default::default()
        }
    }

    // On the 5090, 64-lane tiles beat dense at 960² but cost more at 512².
    // Use the smallest measured winning grid as a conservative lower bound.
    pub(crate) fn prefer_sparse_raster(&self, size: glam::UVec2) -> bool {
        self.stride == 4 && size.x.div_ceil(16) * size.y.div_ceil(16) >= 60 * 60
    }

    pub(crate) fn l1_pass(
        &self,
        gt: Tensor<2, Int>,
        step: usize,
    ) -> brush_render::gaussian_splats::RasterPass {
        let sampling = self.sampling(step);
        brush_render::gaussian_splats::RasterPass::sampled_image(
            self.ranks.clone(),
            gt,
            sampling.phase,
            sampling.limit,
            self.alpha_mask,
        )
    }

    pub fn loss(
        &self,
        pred: Tensor<3>,
        gt: Tensor<2, Int>,
        gain: Option<Tensor<3>>,
        step: usize,
        l1_weight: f32,
        ssim_weight: f32,
    ) -> Tensor<1> {
        brush_loss::image_loss_fused_stbn(
            pred,
            gt,
            gain,
            self.ranks.clone(),
            self.sampling(step),
            ImageLossConfig {
                l1_weight,
                ssim_weight: -ssim_weight,
                mask: self.alpha_mask,
                composite_bg: None,
                alpha_weight: 0.,
            },
        )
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
    #[test]
    fn fused_loss_matches_cached_ppisp_and_masked_gradients() {
        use burn::tensor::s;
        let device = Device::from(WgpuDevice::default());
        let (h, w) = (19, 29);
        let lens: Vec<u8> = (0..h * w)
            .map(|i| if i % w < 5 { 0 } else { 255 })
            .collect();
        let target = Tensor::from_data(
            TensorData::new(
                lens.iter()
                    .map(|&a| ((a as i32) << 24) | 0x608090)
                    .collect::<Vec<_>>(),
                [h, w],
            ),
            &device,
        );
        let gain = Tensor::<3>::from_data(
            TensorData::new([0.75f32, 1.1, 1.2].repeat(h * w), [h, w, 3]),
            &device,
        );
        let mask = StbnMask::new_with_lens_mask(
            glam::uvec2(w as u32, h as u32),
            Density::Quarter,
            Some(&lens),
            &device,
        );
        for weight in [0.2, 0.0] {
            let pred = Tensor::<3>::from_data(
                TensorData::new(
                    (0..h * w * 4)
                        .map(|i| (i % 23) as f32 / 23.)
                        .collect::<Vec<_>>(),
                    [h, w, 4],
                ),
                &device.clone().autodiff(),
            )
            .require_grad();
            let rgb =
                (pred.clone().slice(s![.., .., 0..3]) * gain.clone().autodiff()).clamp(0., 1.);
            let proxy = Tensor::cat(vec![rgb, pred.clone().slice(s![.., .., 3..4])], 2);
            let mut weights = stbn_weights(h, w, 37, Density::Quarter);
            for (v, &a) in weights.iter_mut().zip(&lens) {
                *v *= if a == 0 { 0. } else { 29. / 24. };
            }
            let reference = masked_image_loss_with_alpha(
                proxy,
                target.clone(),
                Some(Tensor::from_data(
                    TensorData::new(weights, [h, w, 1]),
                    &pred.device(),
                )),
                weight,
                true,
            );
            let expected = pred.grad(&reference.backward()).unwrap();
            let actual = mask.loss(
                pred.clone(),
                target.clone(),
                Some(gain.clone()),
                37,
                1. - weight,
                weight,
            );
            let grad = pred.grad(&actual.backward()).unwrap();
            assert!(expected.clone().abs().max().into_scalar::<f32>() > 1e-3);
            let error = (grad - expected).abs().max().into_scalar::<f32>();
            eprintln!("ssim={weight} max gradient error={error}");
            assert!(error < 1e-6, "{error}");
        }
    }

    #[test]
    fn sampled_ssim_matches_dense_loss_and_gradient_at_tile_edges() {
        let device = Device::from(WgpuDevice::default());
        let (h, w) = (33, 49);
        let gt = Tensor::from_data(
            TensorData::new(
                (0..h * w)
                    .map(|i| -1i32 - ((i * 9781) & 0xffffff) as i32)
                    .collect::<Vec<_>>(),
                [h, w],
            ),
            &device,
        );
        let pred = Tensor::<3>::from_data(
            TensorData::new(
                (0..h * w * 4)
                    .map(|i| (i % 113) as f32 / 112.)
                    .collect::<Vec<_>>(),
                [h, w, 4],
            ),
            &device.clone().autodiff(),
        )
        .require_grad();
        let mask = StbnMask::new_with_lens_mask(
            glam::uvec2(w as u32, h as u32),
            Density::Quarter,
            None,
            &device,
        );
        let weights = Tensor::from_data(
            TensorData::new(stbn_weights(h, w, 61, Density::Quarter), [h, w, 1]),
            &pred.device(),
        );
        let reference = masked_image_loss(pred.clone(), gt.clone(), Some(weights), 0.8);
        let actual = mask.loss(pred.clone(), gt, None, 61, 1. - 0.8, 0.8);
        assert_eq!(
            actual.clone().into_scalar::<f32>(),
            reference.clone().into_scalar::<f32>()
        );
        let a = pred.grad(&reference.backward()).unwrap();
        let b = pred.grad(&actual.backward()).unwrap();
        assert!(a.clone().abs().max().into_scalar::<f32>() > 1e-4);
        let err = (a - b).abs().max().into_scalar::<f32>();
        eprintln!("SSIM max gradient error={err}");
        assert!(err < 1e-6, "{err}");
    }

    #[test]
    fn depth_sort_resolves_collisions_that_tile_sort_must_keep_stable() {
        use brush_render::burn_glue::resolve_to_cube_float;

        let device = Device::from(WgpuDevice::default());
        let order = |keys: [u32; 4], bits| {
            let upload = |words: [u32; 4]| {
                resolve_to_cube_float(Tensor::<1>::from_data(words.map(f32::from_bits), &device))
            };
            let (_, indices) = brush_sort::radix_argsort(upload(keys), upload([0, 1, 2, 3]), bits);
            let bytes = indices.client.read_one(indices.handle).unwrap();
            bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
        };
        // Two overlapping splats at adjacent depths can have different colors.
        // Truncating to the upper word would composite the farther one first.
        let z = 1.0f32.to_bits();
        let depths = [z + 1, z, z, z - 1];
        assert_eq!(order(depths.map(|d| d >> 16), 16), [3, 0, 1, 2]);
        assert_eq!(order(depths, 32), [3, 1, 2, 0]);
        for (tiles, bits) in [(1024, 10), (3600, 12), (65536, 16)] {
            assert_eq!(order([tiles - 1, 0, tiles - 1, 1], bits), [1, 3, 0, 2]);
        }
    }

    #[test]
    fn gpu_radix_sort_preserves_equal_depth_and_tile_order() {
        use brush_render::burn_glue::resolve_to_cube_float;

        let device = Device::from(WgpuDevice::default());
        // Upload the raw words through Brush's float bridge, just like depth keys.
        let upload = |words: Vec<u32>| {
            let n = words.len();
            resolve_to_cube_float(Tensor::<1>::from_data(
                TensorData::new(
                    words.into_iter().map(f32::from_bits).collect::<Vec<_>>(),
                    [n],
                ),
                &device,
            ))
        };
        for (n, bits) in [
            (31u32, 32),
            (1025, 12),
            (65539, 32),
            (131072, 32),
            (132001, 12),
            (132001, 32),
            (262144, 12),
            (262145, 12),
        ] {
            let keys: Vec<_> = (0..n)
                .map(|i| {
                    let k = (i % 1009).wrapping_mul(0x9e37_79b9);
                    if bits == 12 { k & 4095 } else { k }
                })
                .collect();
            let mut expected: Vec<_> = (0..n).collect();
            expected.sort_by_key(|&i| keys[i as usize]);
            let (sorted, indices) =
                brush_sort::radix_argsort(upload(keys.clone()), upload((0..n).collect()), bits);
            let data = indices.client.read_one(indices.handle).unwrap();
            assert_eq!(&data[..], bytemuck::cast_slice::<u32, u8>(&expected));
            let data = sorted.client.read_one(sorted.handle).unwrap();
            let ordered: Vec<_> = expected.iter().map(|&i| keys[i as usize]).collect();
            assert_eq!(&data[..], bytemuck::cast_slice::<u32, u8>(&ordered));
        }
    }

    #[tokio::test]
    async fn masked_tiles_and_zero_adjoint_stripes_preserve_single_pixel_gradients() {
        check_single_pixel(false).await;
    }

    #[tokio::test]
    async fn cached_render_preserves_image_and_single_pixel_gradients() {
        check_single_pixel(true).await;
    }

    async fn check_single_pixel(cull_first: bool) {
        use brush_render::{
            bwd::render_splats_with_pass,
            camera::Camera,
            gaussian_splats::{RasterPass, SplatRenderMode},
        };
        use burn::prelude::Module;
        use glam::{UVec2, Vec2, Vec3};

        let device = Device::from(WgpuDevice::default());
        let camera = Camera {
            fov_x: 1.,
            fov_y: 1.,
            center_uv: Vec2::splat(0.5),
            ..Default::default()
        };
        // Cross a batch boundary. Only one stripe contributes, so the atomic
        // reduction order cannot affect this comparison.
        let splats = Splats::from_raw(
            (0..35)
                .flat_map(|i| {
                    [
                        if cull_first && i == 0 { 10. } else { 0.02 },
                        0.04,
                        1. + i as f32 * 0.01,
                    ]
                })
                .collect(),
            [1., 0., 0., 0.].repeat(35),
            vec![-1.5; 105],
            vec![0.3; 105],
            vec![-3.; 35],
            SplatRenderMode::Default,
            &device,
        );
        let run = async |pass, weight: f32, expected_rows| {
            let tracked = splats.clone().train();
            let out = render_splats_with_pass(
                tracked.clone(),
                &camera,
                UVec2::new(33, 31),
                Vec3::ZERO,
                pass,
            )
            .await;
            assert_eq!(out.num_visible, expected_rows);
            let mut mask = vec![0.0; 33 * 31];
            mask[15 * 33 + 16] = weight;
            let weights =
                Tensor::<3>::from_data(TensorData::new(mask, [31, 33, 1]), &out.img.device());
            let g = (out.img.clone() * weights).sum().backward();
            let mut values = Vec::new();
            for t in [
                tracked
                    .transforms
                    .val()
                    .grad(&g)
                    .unwrap()
                    .flatten::<1>(0, 1),
                tracked.sh_coeffs.val().grad(&g).unwrap().flatten::<1>(0, 2),
                tracked.raw_opacities.val().grad(&g).unwrap(),
            ] {
                values.extend(t.into_data().try_into_vec::<f32>().unwrap());
            }
            (
                out.img
                    .without_autodiff()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap(),
                values,
            )
        };
        let visible = if cull_first { 34 } else { 35 };
        let reference = run(RasterPass::Backward, 1., visible).await;
        assert!(reference.1.iter().any(|v| *v != 0.));
        assert_eq!(run(RasterPass::BackwardImage, 1., visible).await, reference);
        // Cached dispatches include padding when the first splat is culled.
        assert_eq!(run(RasterPass::BackwardImage, 1., 35).await, reference);
        let (image, grads) = run(RasterPass::BackwardImage, 0., 35).await;
        assert_eq!(image, reference.0);
        assert!(grads.iter().all(|v| *v == 0.));
    }

    #[tokio::test]
    async fn image_only_pass_matches_full_render_and_parameter_gradients() {
        use brush_render::{
            bwd::render_splats_with_pass,
            camera::Camera,
            gaussian_splats::{RasterPass, SplatRenderMode},
        };
        use burn::prelude::Module;
        use glam::{UVec2, Vec2, Vec3};

        let device = Device::from(WgpuDevice::default());
        let camera = Camera {
            fov_x: 1.,
            fov_y: 1.,
            center_uv: Vec2::splat(0.5),
            ..Default::default()
        };
        // Out-of-order depths, partial edge tiles, several splat batches.
        let splats = Splats::from_raw(
            (0..97)
                .flat_map(|i| [0.04, -0.02, 1. + ((i * 31) % 97) as f32 * 0.01])
                .collect(),
            [1., 0., 0., 0.].repeat(97),
            vec![-1.5; 291],
            (0..291).map(|i| (i % 11) as f32 * 0.1).collect(),
            vec![-3.; 97],
            SplatRenderMode::Default,
            &device,
        );
        let run = async |pass, density| {
            let tracked = splats.clone().train();
            let out = render_splats_with_pass(
                tracked.clone(),
                &camera,
                UVec2::new(43, 29),
                Vec3::splat(0.15),
                pass,
            )
            .await;
            let weights = Tensor::<3>::from_data(
                TensorData::new(stbn_weights(29, 43, 13, density), [29, 43, 1]),
                &out.img.device(),
            );
            let g = (out.img.clone() * weights).mean().backward();
            (
                out.img
                    .without_autodiff()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap(),
                [
                    tracked
                        .transforms
                        .val()
                        .grad(&g)
                        .unwrap()
                        .flatten::<1>(0, 1),
                    tracked.sh_coeffs.val().grad(&g).unwrap().flatten::<1>(0, 2),
                    tracked.raw_opacities.val().grad(&g).unwrap(),
                ],
            )
        };
        for density in [Density::Full, Density::Quarter] {
            let (image, grads) = run(RasterPass::Backward, density).await;
            let (actual, optimized) = run(RasterPass::BackwardImage, density).await;
            assert_eq!(image, actual);
            for (reference, candidate) in grads.into_iter().zip(optimized) {
                let scale = reference.clone().abs().max().into_scalar::<f32>();
                assert!(scale > 0.);
                let err = (reference - candidate).abs().max().into_scalar::<f32>();
                assert!(err < scale * 1e-5, "{err} vs {scale}");
            }
        }
    }

    #[tokio::test]
    async fn sparse_l1_matches_dense_raster_gradients() {
        use brush_render::{
            bwd::render_splats_with_pass,
            camera::Camera,
            gaussian_splats::{RasterPass, SplatRenderMode},
        };
        use burn::prelude::Module;
        use glam::{UVec2, Vec2, Vec3};

        let device = Device::from(WgpuDevice::default());
        let camera = Camera {
            fov_x: 1.,
            fov_y: 1.,
            center_uv: Vec2::splat(0.5),
            ..Default::default()
        };
        // Cross the rank tile boundary and leave an entire tile masked.
        let (h, w) = (37, 137);
        let size = UVec2::new(w as u32, h as u32);
        let lens: Vec<u8> = (0..h * w)
            .map(|i| if i % w < 19 { 0 } else { 255 })
            .collect();
        let gt = Tensor::from_data(
            TensorData::new(
                lens.iter()
                    .map(|&a| ((a as i32) << 24) | 0x907020)
                    .collect::<Vec<_>>(),
                [h, w],
            ),
            &device,
        );
        let splats = Splats::from_raw(
            (0..270)
                .flat_map(|i| [0., 0., 1. + i as f32 * 0.001])
                .collect(),
            [1., 0., 0., 0.].repeat(270),
            vec![-1.; 810],
            (0..810).map(|i| (i % 11) as f32 * 0.1).collect(),
            vec![-3.; 270],
            SplatRenderMode::Default,
            &device,
        );
        for (density, step) in [(Density::Quarter, 77), (Density::Half, 63)] {
            let mask = StbnMask::new_with_lens_mask(size, density, Some(&lens), &device);
            assert!(!mask.prefer_sparse_raster(UVec2::splat(512)));
            assert_eq!(
                mask.prefer_sparse_raster(UVec2::splat(960)),
                density == Density::Quarter
            );
            let run = async |pass| {
                let tracked = splats.clone().train();
                let out =
                    render_splats_with_pass(tracked.clone(), &camera, size, Vec3::ZERO, pass).await;
                let g = mask
                    .loss(out.img.clone(), gt.clone(), None, step, 0.8, 0.)
                    .backward();
                (
                    out.img
                        .without_autodiff()
                        .into_data()
                        .try_into_vec::<f32>()
                        .unwrap(),
                    [
                        tracked
                            .transforms
                            .val()
                            .grad(&g)
                            .unwrap()
                            .flatten::<1>(0, 1),
                        tracked.sh_coeffs.val().grad(&g).unwrap().flatten::<1>(0, 2),
                        tracked.raw_opacities.val().grad(&g).unwrap(),
                    ],
                )
            };
            let (image, reference) = run(RasterPass::BackwardImage).await;
            let (sparse, actual) = run(mask.l1_pass(gt.clone(), step)).await;
            assert_ne!(image, sparse);
            for (i, weight) in stbn_weights(h, w, step, density).into_iter().enumerate() {
                let pixel = &sparse[i * 4..i * 4 + 4];
                if weight > 0. && lens[i] > 0 {
                    assert_eq!(pixel, &image[i * 4..i * 4 + 4]);
                } else {
                    assert_eq!(pixel, &[0.; 4]);
                }
            }
            for (a, b) in reference.into_iter().zip(actual) {
                assert!(a.clone().abs().max().into_scalar::<f32>() > 0.);
                let err = (a - b).abs().max().into_scalar::<f32>();
                eprintln!("{density:?} L1 max gradient error={err}");
                assert!(err < 1e-6, "{err}");
            }
        }
    }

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
