//! Fused single-launch CubeCL forward and backward kernels for detached full-colour PPISP
//! (`exposure * spatial_gain -> 3x3 CCM homography -> toe-shoulder-gamma CRF -> clamp`),
//! operating directly on `[H, W, 4]` renders so splats receive exact analytical gradients
//! without materialising Burn autograd intermediates.

use burn::{
    backend::{
        Autodiff, AutodiffBackend, Backend, Dispatch, TensorMetadata,
        autodiff::{
            checkpoint::{
                base::Checkpointer,
                strategy::{CheckpointStrategy, NoCheckpointing},
            },
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        fusion::custom::TensorSpec,
        ops::FloatTensorOps,
        tensor::FloatTensor,
        wgpu::{CubeBackend, CubeTensor},
    },
    cubecl::{CubeDim, calculate_cube_count_elemwise},
    tensor::{DType, Shape, Tensor},
};

#[derive(Debug, Clone, Copy)]
struct ColorFlags {
    use_gain: bool,
    use_ccm: bool,
    use_crf: bool,
}

mod kernel {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    #[cube]
    fn crf_fwd_chan(x_in: f32, toe: f32, shoulder: f32, gamma: f32, center: f32) -> f32 {
        let x = x_in.clamp(0.0f32, 1.0f32);
        let lerp_val = toe + center * (shoulder - toe);
        let a = (shoulder * center) / lerp_val;
        let b = 1.0f32 - a;
        let y = if x <= center {
            let base = (x / center).max(1e-5f32);
            a * f32::exp(f32::ln(base) * toe)
        } else {
            let base = ((1.0f32 - x) / (1.0f32 - center)).max(1e-5f32);
            1.0f32 - b * f32::exp(f32::ln(base) * shoulder)
        };
        let yc = y.max(1e-5f32);
        f32::exp(f32::ln(yc) * gamma).clamp(0.0f32, 1.0f32)
    }

    #[cube]
    fn crf_bwd_chan(
        x_in: f32,
        g_out: f32,
        toe: f32,
        shoulder: f32,
        gamma: f32,
        center: f32,
    ) -> f32 {
        let in_box = x_in > 0.0f32 && x_in < 1.0f32;
        let x = x_in.clamp(0.0f32, 1.0f32);
        let lerp_val = toe + center * (shoulder - toe);
        let a = (shoulder * center) / lerp_val;
        let b = 1.0f32 - a;

        let y: f32;
        let mut dy_dx = 0.0f32;
        if x <= center {
            let raw_base = x / center;
            let base = raw_base.max(1e-5f32);
            let p = f32::exp(f32::ln(base) * toe);
            y = a * p;
            if raw_base > 1e-5f32 {
                dy_dx = (a * toe * p) / (base * center);
            }
        } else {
            let raw_base = (1.0f32 - x) / (1.0f32 - center);
            let base = raw_base.max(1e-5f32);
            let p = f32::exp(f32::ln(base) * shoulder);
            y = 1.0f32 - b * p;
            if raw_base > 1e-5f32 {
                dy_dx = (b * shoulder * p) / (base * (1.0f32 - center));
            }
        }

        let yc = y.max(1e-5f32);
        let out_raw = f32::exp(f32::ln(yc) * gamma);
        let out_box = out_raw > 0.0f32 && out_raw < 1.0f32 && y > 1e-5f32;
        if in_box && out_box {
            let dout_dy = (gamma * out_raw) / yc;
            g_out * dout_dy * dy_dx
        } else {
            0.0f32
        }
    }

    #[cube(launch)]
    pub fn ppisp_color_fwd(
        img: &Tensor<f32>,
        gain: &Tensor<f32>,
        ccm: &Tensor<f32>,
        crf: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] use_gain: bool,
        #[comptime] use_ccm: bool,
        #[comptime] use_crf: bool,
    ) {
        let pix = ABSOLUTE_POS;
        let total = img.len() / 4usize;
        if pix >= total {
            terminate!();
        }
        let base4 = pix * 4usize;
        let exp_s = ccm[0usize];
        let mut r = img[base4] * exp_s;
        let mut g = img[base4 + 1usize] * exp_s;
        let mut b = img[base4 + 2usize] * exp_s;
        let a = img[base4 + 3usize];

        if comptime![use_gain] {
            let base3 = pix * 3usize;
            r *= gain[base3];
            g *= gain[base3 + 1usize];
            b *= gain[base3 + 2usize];
        }

        if comptime![use_ccm] {
            let intensity = r + g + b;
            let m0 = r * ccm[1usize] + g * ccm[2usize] + intensity * ccm[3usize];
            let m1 = r * ccm[4usize] + g * ccm[5usize] + intensity * ccm[6usize];
            let m2 = r * ccm[7usize] + g * ccm[8usize] + intensity * ccm[9usize];
            let denom = m2.max(1e-5f32);
            let scale = intensity / denom;
            let ro = m0 * scale;
            let go = m1 * scale;
            let bo = m2 * scale - ro - go;
            r = ro;
            g = go;
            b = bo;
        }

        if comptime![use_crf] {
            r = crf_fwd_chan(r, crf[0usize], crf[1usize], crf[2usize], crf[3usize]);
            g = crf_fwd_chan(g, crf[4usize], crf[5usize], crf[6usize], crf[7usize]);
            b = crf_fwd_chan(b, crf[8usize], crf[9usize], crf[10usize], crf[11usize]);
        }

        out[base4] = r.clamp(0.0f32, 1.0f32);
        out[base4 + 1usize] = g.clamp(0.0f32, 1.0f32);
        out[base4 + 2usize] = b.clamp(0.0f32, 1.0f32);
        out[base4 + 3usize] = a;
    }

    #[cube(launch)]
    pub fn ppisp_color_bwd(
        img: &Tensor<f32>,
        gain: &Tensor<f32>,
        ccm: &Tensor<f32>,
        crf: &Tensor<f32>,
        grad_out: &Tensor<f32>,
        grad_img: &mut Tensor<f32>,
        #[comptime] use_gain: bool,
        #[comptime] use_ccm: bool,
        #[comptime] use_crf: bool,
    ) {
        let pix = ABSOLUTE_POS;
        let total = img.len() / 4usize;
        if pix >= total {
            terminate!();
        }
        let base4 = pix * 4usize;
        let exp_s = ccm[0usize];
        let mut r1 = img[base4] * exp_s;
        let mut g1 = img[base4 + 1usize] * exp_s;
        let mut b1 = img[base4 + 2usize] * exp_s;

        let mut gr_s = exp_s;
        let mut gg_s = exp_s;
        let mut gb_s = exp_s;
        if comptime![use_gain] {
            let base3 = pix * 3usize;
            let gv0 = gain[base3];
            let gv1 = gain[base3 + 1usize];
            let gv2 = gain[base3 + 2usize];
            r1 *= gv0;
            g1 *= gv1;
            b1 *= gv2;
            gr_s *= gv0;
            gg_s *= gv1;
            gb_s *= gv2;
        }

        let mut r2 = r1;
        let mut g2 = g1;
        let mut b2 = b1;
        let mut m0 = 0.0f32;
        let mut m1 = 0.0f32;
        let mut m2 = 0.0f32;
        let mut intensity = 0.0f32;
        let mut denom = 1.0f32;
        let mut scale = 1.0f32;
        if comptime![use_ccm] {
            intensity = r1 + g1 + b1;
            m0 = r1 * ccm[1usize] + g1 * ccm[2usize] + intensity * ccm[3usize];
            m1 = r1 * ccm[4usize] + g1 * ccm[5usize] + intensity * ccm[6usize];
            m2 = r1 * ccm[7usize] + g1 * ccm[8usize] + intensity * ccm[9usize];
            denom = m2.max(1e-5f32);
            scale = intensity / denom;
            r2 = m0 * scale;
            g2 = m1 * scale;
            b2 = m2 * scale - r2 - g2;
        }

        let mut dr = grad_out[base4];
        let mut dg = grad_out[base4 + 1usize];
        let mut db = grad_out[base4 + 2usize];
        let da = grad_out[base4 + 3usize];

        if comptime![use_crf] {
            dr = crf_bwd_chan(r2, dr, crf[0usize], crf[1usize], crf[2usize], crf[3usize]);
            dg = crf_bwd_chan(g2, dg, crf[4usize], crf[5usize], crf[6usize], crf[7usize]);
            db = crf_bwd_chan(b2, db, crf[8usize], crf[9usize], crf[10usize], crf[11usize]);
        } else {
            dr = select(r2 > 0.0f32 && r2 < 1.0f32, dr, 0.0f32);
            dg = select(g2 > 0.0f32 && g2 < 1.0f32, dg, 0.0f32);
            db = select(b2 > 0.0f32 && b2 < 1.0f32, db, 0.0f32);
        }

        if comptime![use_ccm] {
            // bo = m2 * scale - ro - go  =>  d(ro) += -db, d(go) += -db, d(m2*scale) += db
            let d_ro = dr - db;
            let d_go = dg - db;
            let d_m0 = d_ro * scale;
            let d_m1 = d_go * scale;
            let d_scale = d_ro * m0 + d_go * m1 + db * m2;
            let d_intensity_from_scale = d_scale / denom;
            let mut d_m2 = db * scale;
            if m2 > 1e-5f32 {
                d_m2 -= (d_scale * intensity) / (denom * denom);
            }
            let d_int = d_intensity_from_scale
                + d_m0 * ccm[3usize]
                + d_m1 * ccm[6usize]
                + d_m2 * ccm[9usize];
            dr = d_int + d_m0 * ccm[1usize] + d_m1 * ccm[4usize] + d_m2 * ccm[7usize];
            dg = d_int + d_m0 * ccm[2usize] + d_m1 * ccm[5usize] + d_m2 * ccm[8usize];
            db = d_int;
        }

        grad_img[base4] = dr * gr_s;
        grad_img[base4 + 1usize] = dg * gg_s;
        grad_img[base4 + 2usize] = db * gb_s;
        grad_img[base4 + 3usize] = da;
    }
}

fn contiguous(t: CubeTensor) -> CubeTensor {
    if t.is_contiguous() { t } else { t.copy() }
}

fn fwd_metadata(
    img: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &ColorFlags,
) -> TensorSpec {
    img.clone()
}

fn bwd_metadata(
    img: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &ColorFlags,
) -> TensorSpec {
    img.clone()
}

#[burn::backend::backend_extension(Cube, Autodiff, Fusion)]
trait PpispColorOps: Backend {
    #[fusion(meta = fwd_metadata)]
    fn ppisp_color_forward(
        img: FloatTensor<Self>,
        gain: FloatTensor<Self>,
        ccm: FloatTensor<Self>,
        crf: FloatTensor<Self>,
        flags: ColorFlags,
    ) -> FloatTensor<Self>;

    #[fusion(meta = bwd_metadata)]
    fn ppisp_color_backward(
        img: FloatTensor<Self>,
        gain: FloatTensor<Self>,
        ccm: FloatTensor<Self>,
        crf: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        flags: ColorFlags,
    ) -> FloatTensor<Self>;
}

impl PpispColorOps for CubeBackend {
    fn ppisp_color_forward(
        img: CubeTensor,
        gain: CubeTensor,
        ccm: CubeTensor,
        crf: CubeTensor,
        flags: ColorFlags,
    ) -> CubeTensor {
        let img = contiguous(img);
        let gain = contiguous(gain);
        let ccm = contiguous(ccm);
        let crf = contiguous(crf);
        let shape = img.shape();
        let pixels = shape.num_elements() / 4;
        let client = img.client.clone();
        let out = CubeBackend::float_empty(
            Shape::from(shape.as_slice().to_vec()),
            &img.device,
            DType::F32.into(),
        );
        let dim = CubeDim::new_1d(256);
        let count = calculate_cube_count_elemwise(&client, pixels, dim);
        kernel::ppisp_color_fwd::launch(
            &client,
            count,
            dim,
            img.into_tensor_arg(),
            gain.into_tensor_arg(),
            ccm.into_tensor_arg(),
            crf.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            flags.use_gain,
            flags.use_ccm,
            flags.use_crf,
        );
        out
    }

    fn ppisp_color_backward(
        img: CubeTensor,
        gain: CubeTensor,
        ccm: CubeTensor,
        crf: CubeTensor,
        grad_out: CubeTensor,
        flags: ColorFlags,
    ) -> CubeTensor {
        let img = contiguous(img);
        let gain = contiguous(gain);
        let ccm = contiguous(ccm);
        let crf = contiguous(crf);
        let grad_out = contiguous(grad_out);
        let shape = img.shape();
        let pixels = shape.num_elements() / 4;
        let client = img.client.clone();
        let grad_img = CubeBackend::float_empty(
            Shape::from(shape.as_slice().to_vec()),
            &img.device,
            DType::F32.into(),
        );
        let dim = CubeDim::new_1d(256);
        let count = calculate_cube_count_elemwise(&client, pixels, dim);
        kernel::ppisp_color_bwd::launch(
            &client,
            count,
            dim,
            img.into_tensor_arg(),
            gain.into_tensor_arg(),
            ccm.into_tensor_arg(),
            crf.into_tensor_arg(),
            grad_out.into_tensor_arg(),
            grad_img.clone().into_tensor_arg(),
            flags.use_gain,
            flags.use_ccm,
            flags.use_crf,
        );
        grad_img
    }
}

#[derive(Debug, Clone)]
struct PpispColorState<B: Backend> {
    img: FloatTensor<B>,
    gain: FloatTensor<B>,
    ccm: FloatTensor<B>,
    crf: FloatTensor<B>,
    flags: ColorFlags,
}

#[derive(Debug)]
struct PpispColorBackward;

impl<B: Backend + PpispColorOps> Backward<B, 1> for PpispColorBackward {
    type State = PpispColorState<B>;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let [node] = ops.parents;
        let grad_out = grads.consume::<B>(&ops.node);
        if let Some(node) = node {
            let st = ops.state;
            let grad_img = <B as PpispColorOps>::ppisp_color_backward(
                st.img, st.gain, st.ccm, st.crf, grad_out, st.flags,
            );
            grads.register::<B>(node.id, grad_img);
        }
    }
}

impl<B: Backend + PpispColorOps, C: CheckpointStrategy> PpispColorOps for Autodiff<B, C> {
    fn ppisp_color_forward(
        img: FloatTensor<Self>,
        gain: FloatTensor<Self>,
        ccm: FloatTensor<Self>,
        crf: FloatTensor<Self>,
        flags: ColorFlags,
    ) -> FloatTensor<Self> {
        let prep = PpispColorBackward
            .prepare::<NoCheckpointing>([img.node()])
            .compute_bound()
            .stateful();
        let img_p = img.into_primitive();
        let gain_p = gain.into_primitive();
        let ccm_p = ccm.into_primitive();
        let crf_p = crf.into_primitive();
        let out = <B as PpispColorOps>::ppisp_color_forward(
            img_p.clone(),
            gain_p.clone(),
            ccm_p.clone(),
            crf_p.clone(),
            flags,
        );
        match prep {
            OpsKind::Tracked(prep) => prep.finish(
                PpispColorState {
                    img: img_p,
                    gain: gain_p,
                    ccm: ccm_p,
                    crf: crf_p,
                    flags,
                },
                out,
            ),
            OpsKind::UnTracked(prep) => prep.finish(out),
        }
    }

    fn ppisp_color_backward(
        img: FloatTensor<Self>,
        gain: FloatTensor<Self>,
        ccm: FloatTensor<Self>,
        crf: FloatTensor<Self>,
        grad_out: FloatTensor<Self>,
        flags: ColorFlags,
    ) -> FloatTensor<Self> {
        <Self as AutodiffBackend>::from_inner(<B as PpispColorOps>::ppisp_color_backward(
            img.into_primitive(),
            gain.into_primitive(),
            ccm.into_primitive(),
            crf.into_primitive(),
            grad_out.into_primitive(),
            flags,
        ))
    }
}

/// Apply detached full-colour PPISP (`exp * gain -> CCM -> CRF -> clamp`) to `[H, W, 4]`
/// in one fused GPU kernel with exact analytical splat gradients.
pub(crate) fn apply_color_detached_fused(
    img: Tensor<3>,
    gain: Tensor<3>,
    ccm: Tensor<1>,
    crf: Tensor<2>,
    use_gain: bool,
    use_ccm: bool,
    use_crf: bool,
) -> Tensor<3> {
    let flags = ColorFlags {
        use_gain,
        use_ccm,
        use_crf,
    };
    let out = <Dispatch as PpispColorOps>::ppisp_color_forward(
        img.into_dispatch(),
        gain.into_dispatch(),
        ccm.into_dispatch(),
        crf.into_dispatch(),
        flags,
    );
    Tensor::<3>::from_dispatch(out)
}
