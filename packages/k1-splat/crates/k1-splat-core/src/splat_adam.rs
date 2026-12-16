//! Elementwise Adam for the three live splat parameter tensors.
use burn::{
    backend::{
        Backend, Dispatch, ExtensionType, TensorMetadata,
        fusion::custom::TensorSpec,
        tensor::FloatTensor,
        wgpu::{CubeBackend, CubeTensor},
    },
    cubecl::{CubeDim, calculate_cube_count_elemwise},
    tensor::Tensor,
};

#[derive(Debug, Clone, ExtensionType)]
#[extension_type(fusion)]
struct Updated<B: Backend> {
    param: FloatTensor<B>,
    first: FloatTensor<B>,
    second: FloatTensor<B>,
}

#[derive(Clone, Copy, Debug)]
struct Rate {
    numerator: f32,
    betas: (f32, f32),
    epsilon: f32,
    scaled: bool,
}

fn metadata(
    p: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &Rate,
) -> UpdatedMetadata {
    UpdatedMetadata {
        param: p.clone(),
        first: p.clone(),
        second: p.clone(),
    }
}

#[burn::backend::backend_extension(Cube, Fusion)]
trait AdamOps: Backend {
    #[fusion(meta = metadata)]
    fn update_splat(
        param: FloatTensor<Self>,
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        rate: Rate,
    ) -> Updated<Self>;
}

mod kernel {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    #[cube]
    fn update_one(
        param: &mut Tensor<f32>,
        first: &mut Tensor<f32>,
        second: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        scale: &Tensor<f32>,
        numerator: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        #[comptime] scaled: bool,
        i: usize,
    ) {
        let g = grad[i];
        let m = first[i] * beta1 + g * (1.0f32 - beta1);
        let v = second[i] * beta2 + (g * g) * (1.0f32 - beta2);
        first[i] = m;
        second[i] = v;
        let mut delta = (m * numerator) / (f32::sqrt(v) + epsilon);
        if comptime![scaled] {
            delta *= scale[i % 10usize];
        }
        param[i] -= delta;
    }

    #[cube(launch)]
    pub fn update_all(
        transform: &mut Tensor<f32>,
        transform_m: &mut Tensor<f32>,
        transform_v: &mut Tensor<f32>,
        transform_grad: &Tensor<f32>,
        sh: &mut Tensor<f32>,
        sh_m: &mut Tensor<f32>,
        sh_v: &mut Tensor<f32>,
        sh_grad: &Tensor<f32>,
        opacity: &mut Tensor<f32>,
        opacity_m: &mut Tensor<f32>,
        opacity_v: &mut Tensor<f32>,
        opacity_grad: &Tensor<f32>,
        scale: &Tensor<f32>,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        transform_rate: f32,
        sh_rate: f32,
        opacity_rate: f32,
        #[comptime] channels: usize,
    ) {
        let row = ABSOLUTE_POS as usize;
        // Stripe the flat arrays across N lanes so adjacent lanes hit adjacent
        // floats. Each element is independent and scale uses its flat index.
        let n = opacity.len();
        if row >= n {
            terminate!();
        }
        #[unroll]
        for k in 0..10usize {
            update_one(
                transform,
                transform_m,
                transform_v,
                transform_grad,
                scale,
                transform_rate,
                beta1,
                beta2,
                epsilon,
                true,
                row + k * n,
            );
        }
        #[unroll]
        for k in 0..channels {
            update_one(
                sh,
                sh_m,
                sh_v,
                sh_grad,
                scale,
                sh_rate,
                beta1,
                beta2,
                epsilon,
                false,
                row + k * n,
            );
        }
        update_one(
            opacity,
            opacity_m,
            opacity_v,
            opacity_grad,
            scale,
            opacity_rate,
            beta1,
            beta2,
            epsilon,
            false,
            row,
        );
    }

    #[cube(launch)]
    pub fn update(
        param: &mut Tensor<f32>,
        first: &mut Tensor<f32>,
        second: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        scale: &Tensor<f32>,
        numerator: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        #[comptime] scaled: bool,
    ) {
        let i = ABSOLUTE_POS as usize;
        if i < param.len() {
            update_one(
                param, first, second, grad, scale, numerator, beta1, beta2, epsilon, scaled, i,
            );
        }
    }
}

// Never overwrite storage still shared with an earlier map snapshot.
fn owned(t: CubeTensor) -> CubeTensor {
    if t.can_mut() && t.is_contiguous() {
        t
    } else {
        t.copy()
    }
}
fn contiguous(t: CubeTensor) -> CubeTensor {
    if t.is_contiguous() { t } else { t.copy() }
}

// Each group carries the parameter, first moment, second moment and gradient.
pub(super) type Input<const D: usize> = (Tensor<D>, Tensor<D>, Tensor<D>, Tensor<D>);
pub(super) type State<const D: usize> = (Tensor<D>, Tensor<D>, Tensor<D>);

#[derive(Debug, Clone, ExtensionType)]
#[extension_type(fusion)]
struct AllUpdated<B: Backend> {
    transform: FloatTensor<B>,
    transform_m: FloatTensor<B>,
    transform_v: FloatTensor<B>,
    sh: FloatTensor<B>,
    sh_m: FloatTensor<B>,
    sh_v: FloatTensor<B>,
    opacity: FloatTensor<B>,
    opacity_m: FloatTensor<B>,
    opacity_v: FloatTensor<B>,
}

#[derive(Debug, Clone, Copy)]
struct Rates {
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    transform: f32,
    sh: f32,
    opacity: f32,
}

fn all_metadata(
    transform: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    sh: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    opacity: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &Rates,
) -> AllUpdatedMetadata {
    AllUpdatedMetadata {
        transform: transform.clone(),
        transform_m: transform.clone(),
        transform_v: transform.clone(),
        sh: sh.clone(),
        sh_m: sh.clone(),
        sh_v: sh.clone(),
        opacity: opacity.clone(),
        opacity_m: opacity.clone(),
        opacity_v: opacity.clone(),
    }
}

#[burn::backend::backend_extension(Cube, Fusion)]
trait AllAdamOps: Backend {
    #[fusion(meta = all_metadata)]
    fn update_all(
        transform: FloatTensor<Self>,
        transform_m: FloatTensor<Self>,
        transform_v: FloatTensor<Self>,
        transform_grad: FloatTensor<Self>,
        sh: FloatTensor<Self>,
        sh_m: FloatTensor<Self>,
        sh_v: FloatTensor<Self>,
        sh_grad: FloatTensor<Self>,
        opacity: FloatTensor<Self>,
        opacity_m: FloatTensor<Self>,
        opacity_v: FloatTensor<Self>,
        opacity_grad: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        rates: Rates,
    ) -> AllUpdated<Self>;
}
impl AllAdamOps for CubeBackend {
    fn update_all(
        transform: CubeTensor,
        transform_m: CubeTensor,
        transform_v: CubeTensor,
        transform_grad: CubeTensor,
        sh: CubeTensor,
        sh_m: CubeTensor,
        sh_v: CubeTensor,
        sh_grad: CubeTensor,
        opacity: CubeTensor,
        opacity_m: CubeTensor,
        opacity_v: CubeTensor,
        opacity_grad: CubeTensor,
        scale: CubeTensor,
        rates: Rates,
    ) -> AllUpdated<Self> {
        let client = transform.client.clone();
        let dim = CubeDim::new_1d(256);
        let count = calculate_cube_count_elemwise(&client, opacity.shape().num_elements(), dim);
        let channels = sh.shape()[1] * 3;
        let transform = owned(transform);
        let transform_m = owned(transform_m);
        let transform_v = owned(transform_v);
        let sh = owned(sh);
        let sh_m = owned(sh_m);
        let sh_v = owned(sh_v);
        let opacity = owned(opacity);
        let opacity_m = owned(opacity_m);
        let opacity_v = owned(opacity_v);
        kernel::update_all::launch(
            &client,
            count,
            dim,
            transform.clone().into_tensor_arg(),
            transform_m.clone().into_tensor_arg(),
            transform_v.clone().into_tensor_arg(),
            contiguous(transform_grad).into_tensor_arg(),
            sh.clone().into_tensor_arg(),
            sh_m.clone().into_tensor_arg(),
            sh_v.clone().into_tensor_arg(),
            contiguous(sh_grad).into_tensor_arg(),
            opacity.clone().into_tensor_arg(),
            opacity_m.clone().into_tensor_arg(),
            opacity_v.clone().into_tensor_arg(),
            contiguous(opacity_grad).into_tensor_arg(),
            contiguous(scale).into_tensor_arg(),
            rates.beta1,
            rates.beta2,
            rates.epsilon,
            rates.transform,
            rates.sh,
            rates.opacity,
            channels,
        );
        AllUpdated {
            transform,
            transform_m,
            transform_v,
            sh,
            sh_m,
            sh_v,
            opacity,
            opacity_m,
            opacity_v,
        }
    }
}

// K1_SPLIT_ADAM selects the three-launch reference for controlled timing runs.
pub(super) fn step_all(
    transform: Input<2>,
    sh: Input<3>,
    opacity: Input<1>,
    scale: Tensor<2>,
    sh_lr: f32,
    opacity_lr: f32,
    time: i32,
    (beta1, beta2): (f32, f32),
) -> (State<2>, State<3>, State<1>) {
    let [n] = opacity.0.dims();
    assert_eq!(transform.0.dims(), [n, 10]);
    assert_eq!(scale.dims(), [1, 10]);
    assert_eq!(sh.0.dims(), [n, sh.0.dims()[1], 3]);
    fn check<const D: usize>(input: &Input<D>) {
        for t in [&input.1, &input.2, &input.3] {
            assert_eq!(input.0.dims(), t.dims());
        }
    }
    check(&transform);
    check(&sh);
    check(&opacity);
    if std::env::var_os("K1_SPLIT_ADAM").is_some() {
        return (
            step(
                transform.0,
                transform.1,
                transform.2,
                transform.3,
                Some(scale),
                1.,
                time,
                (beta1, beta2),
            ),
            step(sh.0, sh.1, sh.2, sh.3, None, sh_lr, time, (beta1, beta2)),
            step(
                opacity.0,
                opacity.1,
                opacity.2,
                opacity.3,
                None,
                opacity_lr,
                time,
                (beta1, beta2),
            ),
        );
    }
    let bias = (1. - beta2.powi(time)).sqrt();
    let numerator = |lr: f32| lr * bias / (1. - beta1.powi(time));
    let rates = Rates {
        beta1,
        beta2,
        epsilon: 1e-10 * bias,
        transform: numerator(1.),
        sh: numerator(sh_lr),
        opacity: numerator(opacity_lr),
    };
    let out = <Dispatch as AllAdamOps>::update_all(
        transform.0.into_dispatch(),
        transform.1.into_dispatch(),
        transform.2.into_dispatch(),
        transform.3.into_dispatch(),
        sh.0.into_dispatch(),
        sh.1.into_dispatch(),
        sh.2.into_dispatch(),
        sh.3.into_dispatch(),
        opacity.0.into_dispatch(),
        opacity.1.into_dispatch(),
        opacity.2.into_dispatch(),
        opacity.3.into_dispatch(),
        scale.into_dispatch(),
        rates,
    );
    (
        (
            Tensor::from_dispatch(out.transform),
            Tensor::from_dispatch(out.transform_m),
            Tensor::from_dispatch(out.transform_v),
        ),
        (
            Tensor::from_dispatch(out.sh),
            Tensor::from_dispatch(out.sh_m),
            Tensor::from_dispatch(out.sh_v),
        ),
        (
            Tensor::from_dispatch(out.opacity),
            Tensor::from_dispatch(out.opacity_m),
            Tensor::from_dispatch(out.opacity_v),
        ),
    )
}

impl AdamOps for CubeBackend {
    fn update_splat(
        param: CubeTensor,
        first: CubeTensor,
        second: CubeTensor,
        grad: CubeTensor,
        scale: CubeTensor,
        rate: Rate,
    ) -> Updated<Self> {
        let client = param.client.clone();
        let dim = CubeDim::new_1d(256);
        let count = calculate_cube_count_elemwise(&client, param.shape().num_elements(), dim);
        let param = owned(param);
        let first = owned(first);
        let second = owned(second);
        kernel::update::launch(
            &client,
            count,
            dim,
            param.clone().into_tensor_arg(),
            first.clone().into_tensor_arg(),
            second.clone().into_tensor_arg(),
            contiguous(grad).into_tensor_arg(),
            contiguous(scale).into_tensor_arg(),
            rate.numerator,
            rate.betas.0,
            rate.betas.1,
            rate.epsilon,
            rate.scaled,
        );
        Updated {
            param,
            first,
            second,
        }
    }
}

pub(super) fn step<const D: usize>(
    param: Tensor<D>,
    first: Tensor<D>,
    second: Tensor<D>,
    grad: Tensor<D>,
    scale: Option<Tensor<D>>,
    lr: f32,
    time: i32,
    (beta1, beta2): (f32, f32),
) -> (Tensor<D>, Tensor<D>, Tensor<D>) {
    assert_eq!(param.dims(), grad.dims());
    assert_eq!(param.dims(), first.dims());
    assert_eq!(param.dims(), second.dims());
    if let Some(s) = &scale {
        assert_eq!(s.dims().as_slice(), &[1, 10]);
        assert_eq!(param.dims()[1], 10);
    }
    let bias = (1. - beta2.powi(time)).sqrt();
    let rate = Rate {
        betas: (beta1, beta2),
        numerator: lr * bias / (1. - beta1.powi(time)),
        epsilon: 1e-10 * bias,
        scaled: scale.is_some(),
    };
    let scale = scale.unwrap_or_else(|| grad.clone());
    let out = <Dispatch as AdamOps>::update_splat(
        param.into_dispatch(),
        first.into_dispatch(),
        second.into_dispatch(),
        grad.into_dispatch(),
        scale.into_dispatch(),
        rate,
    );
    (
        Tensor::from_dispatch(out.param),
        Tensor::from_dispatch(out.first),
        Tensor::from_dispatch(out.second),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::wgpu::WgpuDevice;

    #[test]
    fn adam_matches_dense_updates_and_keeps_shared_inputs() {
        let device = WgpuDevice::default().into();
        let p: Tensor<2> =
            Tensor::from_floats([[1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]], &device)
                .repeat_dim(0, 27);
        let scales = Tensor::from_floats([[0.2, 0.2, 0.2, 1., 1., 1., 1., 2., 2., 2.]], &device);
        for (beta1, beta2) in [(0.9f32, 0.999f32), (0.9, 0.99), (0.85, 0.99)] {
            for scale in [None, Some(scales.clone())] {
                let mut expected = p.clone();
                let mut m = Tensor::zeros_like(&p);
                let mut v = Tensor::zeros_like(&p);
                let mut state = (p.clone(), m.clone(), v.clone());
                for time in 1..=5 {
                    let g = p.clone() - time as f32;
                    state = step(
                        state.0,
                        state.1,
                        state.2,
                        g.clone(),
                        scale.clone(),
                        0.025,
                        time,
                        (beta1, beta2),
                    );
                    m = m * beta1 + g.clone() * (1. - beta1);
                    v = v * beta2 + g.square() * (1. - beta2);
                    let bias = (1. - beta2.powi(time)).sqrt();
                    let mut update = (m.clone() * (0.025 * bias / (1. - beta1.powi(time))))
                        / (v.clone().sqrt() + 1e-10 * bias);
                    if let Some(s) = &scale {
                        update = update * s.clone();
                    }
                    expected = expected - update;
                }
                for (actual, reference) in [(state.0, expected), (state.1, m), (state.2, v)] {
                    let error = (actual - reference).abs().max().into_scalar::<f32>();
                    assert!(error < 2e-6, "{error}");
                }
                assert_eq!(p.clone().max().into_scalar::<f32>(), 10.);
            }
        }
    }

    #[test]
    fn fused_adam_matches_three_dispatches() {
        let device = WgpuDevice::default().into();
        let make = |n| {
            Tensor::<1>::from_data(
                burn::tensor::TensorData::new(
                    (0..n)
                        .map(|i| (i % 47) as f32 * 0.03 - 0.7)
                        .collect::<Vec<_>>(),
                    [n],
                ),
                &device,
            )
        };
        let scale = make(10).reshape([1, 10]);
        fn inputs<const D: usize>(p: Tensor<D>) -> Input<D> {
            (
                p.clone(),
                p.clone() * 0.03,
                p.clone().square() * 0.04,
                p - 0.3,
            )
        }
        fn check<const D: usize>(
            actual: State<D>,
            input: Input<D>,
            scale: Option<Tensor<D>>,
            lr: f32,
        ) {
            let expected = step(
                input.0,
                input.1,
                input.2,
                input.3,
                scale,
                lr,
                17,
                (0.85, 0.99),
            );
            for (a, b) in [
                (actual.0, expected.0),
                (actual.1, expected.1),
                (actual.2, expected.2),
            ] {
                let error = (a - b).abs().max().into_scalar::<f32>();
                assert!(error < 2e-6, "{error}");
            }
        }
        for c in [1, 4, 16] {
            let t = inputs(make(2570).reshape([257, 10]));
            let s = inputs(make(257 * c * 3).reshape([257, c, 3]));
            let o = inputs(make(257));
            let (tn, sn, on) = step_all(
                t.clone(),
                s.clone(),
                o.clone(),
                scale.clone(),
                0.008,
                0.05,
                17,
                (0.85, 0.99),
            );
            check(tn, t, Some(scale.clone()), 1.);
            check(sn, s, None, 0.008);
            check(on, o, None, 0.05);
        }
    }
}
