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
    pub fn loss_with_l2(
        &self,
        pred: Tensor<3>,
        gt: Tensor<2, Int>,
        gain: Option<Tensor<3>>,
        step: usize,
        l1_weight: f32,
        ssim_weight: f32,
        l2_weight: f32,
    ) -> Tensor<1> {
        use burn::tensor::s;
        if l2_weight == 0. {
            return self.loss(pred, gt, gain, step, l1_weight, ssim_weight);
        }
        let base = self.loss(
            pred.clone(),
            gt.clone(),
            gain.clone(),
            step,
            l1_weight,
            ssim_weight,
        );
        let [h, w, _] = pred.dims();
        let sampling = self.sampling(step);
        // Gate the added term on exactly the same rays as the fused backward pass.
        let selected = (self.ranks.clone() + sampling.phase as i32)
            .remainder_scalar(64)
            .lower_elem(sampling.limit as i32);
        let mut weights = selected
            .float()
            .repeat_dim(0, h.div_ceil(128))
            .repeat_dim(1, w.div_ceil(128))
            .slice(s![0..h, 0..w]);
        if self.alpha_mask {
            let alpha = gt
                .clone()
                .bitwise_right_shift_scalar(24)
                .bitwise_and_scalar(255)
                .float()
                / 255.;
            weights = weights * alpha;
        }
        let mut rgb = pred.slice(s![.., .., 0..3]);
        if let Some(g) = gain {
            rgb = (rgb * g.autodiff()).clamp(0., 1.);
        }
        let target = brush_loss::unpack_gt_rgb(gt, None).autodiff();
        base + ((rgb - target).square() * weights.unsqueeze_dim::<3>(2).autodiff()).mean()
            * (l2_weight * sampling.scale)
    }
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
    #[value(alias = "k1-mobile")]
    #[serde(alias = "k1-mobile")]
    Mobile,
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
}

#[cfg(test)]
mod tests;
