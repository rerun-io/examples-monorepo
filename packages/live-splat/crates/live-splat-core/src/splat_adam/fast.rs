use super::*;
use burn::{
    backend::tensor::IntTensor,
    tensor::{Int, TensorData},
};

pub(crate) type Parameters = (Tensor<2>, Tensor<3>, Tensor<1>);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Options {
    pub flush_every: u32,
    pub flush: bool,
    pub packed: bool,
    pub active_sh_channels: usize,
    pub max_log_scale: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            flush_every: 0,
            flush: false,
            packed: false,
            active_sh_channels: 0,
            max_log_scale: f32::INFINITY,
        }
    }
}

#[derive(Default)]
pub(crate) struct FastAdam {
    pub state: Option<Tensor<2, Int>>,
    time: u32,
    history: Vec<[f32; 16]>,
}

impl FastAdam {
    // For a gap of length k, sum q^j * rate[t-k+j-1] by prepending
    // one older rate at a time. This handles changing LR and early bias
    // correction without replaying gaps per splat. Only epsilon is averaged.
    fn rate_table(
        &mut self,
        scale: [f32; 10],
        sh_lr: f32,
        sh_rest_lr: f32,
        opacity_lr: f32,
        flush: bool,
        device: &burn::tensor::Device,
    ) -> Tensor<2> {
        let bias = (1. - BETA2.powi(self.time as i32)).sqrt();
        let rate = bias / (1. - BETA1.powi(self.time as i32));
        let mut current = [0.; 16];
        current[..10].copy_from_slice(&scale);
        current[10] = opacity_lr;
        current[11] = sh_lr;
        current[15] = sh_rest_lr;
        for x in &mut current[..12] {
            *x *= rate;
        }
        current[15] *= rate;
        current[12] = bias * 1e-10;
        let mut data = Vec::with_capacity((1 + self.history.len()) * 16);
        data.extend(current);
        let q = BETA1 / BETA2.sqrt();
        let mut gap = [0.; 16];
        gap[13] = 1.;
        gap[14] = 1.;
        let mut eps = 0.;
        let mut weight = 0.;
        for past in self.history.iter().rev() {
            for i in 0..12 {
                gap[i] = q * (gap[i] + past[i]);
            }
            gap[15] = q * (gap[15] + past[15]);
            weight = q * (1. + weight);
            eps = q * (past[12] + eps) / BETA2.sqrt();
            gap[12] = eps / weight;
            gap[13] *= BETA1;
            gap[14] *= BETA2;
            data.extend(gap);
        }
        if flush {
            self.history.clear();
        } else {
            self.history.push(current);
        }
        let rows = data.len() / 16;
        Tensor::from_data(TensorData::new(data, [rows, 16]), device)
    }

    #[cfg(test)]
    pub fn step(
        &mut self,
        params: Parameters,
        grads: Parameters,
        scale: [f32; 10],
        sh_lr: f32,
        opacity_lr: f32,
        options: Options,
    ) -> Parameters {
        self.step_with_sh_rest(params, grads, scale, sh_lr, sh_lr, opacity_lr, options)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_with_sh_rest(
        &mut self,
        params: Parameters,
        grads: Parameters,
        scale: [f32; 10],
        sh_lr: f32,
        sh_rest_lr: f32,
        opacity_lr: f32,
        options: Options,
    ) -> Parameters {
        let (t, s, o) = params;
        let [n] = o.dims();
        let channels = s.dims()[1] * 3;
        assert_eq!(t.dims(), [n, 10]);
        assert_eq!(s.dims(), [n, channels / 3, 3]);
        assert_eq!(grads.0.dims(), t.dims());
        assert_eq!(grads.1.dims(), s.dims());
        assert_eq!(grads.2.dims(), o.dims());
        assert!(options.active_sh_channels <= channels);
        let device = o.device();
        let width = usize::from(options.flush_every != 0)
            + (11 + channels) * if options.packed { 1 } else { 2 };
        let state = self
            .state
            .take()
            .unwrap_or_else(|| Tensor::zeros([n, width], &device));
        assert_eq!(state.dims(), [n, width]);
        self.time += 1;
        let mut options = options;
        options.flush |= options.flush_every == 0 || self.time.is_multiple_of(options.flush_every);
        let table = self.rate_table(scale, sh_lr, sh_rest_lr, opacity_lr, options.flush, &device);
        let out = <Dispatch as FastOps>::fast_step(
            t.into_dispatch(),
            s.into_dispatch(),
            o.into_dispatch(),
            grads.0.into_dispatch(),
            grads.1.into_dispatch(),
            grads.2.into_dispatch(),
            state.into_dispatch(),
            table.into_dispatch(),
            options,
            self.time,
        );
        self.state = Some(Tensor::from_dispatch(out.state));
        (
            Tensor::from_dispatch(out.transform),
            Tensor::from_dispatch(out.sh),
            Tensor::from_dispatch(out.opacity),
        )
    }
}

#[derive(Debug, Clone, ExtensionType)]
#[extension_type(fusion)]
struct Updated<B: Backend> {
    transform: FloatTensor<B>,
    sh: FloatTensor<B>,
    opacity: FloatTensor<B>,
    state: IntTensor<B>,
}

fn metadata(
    t: &TensorSpec,
    s: &TensorSpec,
    o: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    _: &TensorSpec,
    state: &TensorSpec,
    _: &TensorSpec,
    _: &Options,
    _: &u32,
) -> UpdatedMetadata {
    UpdatedMetadata {
        transform: t.clone(),
        sh: s.clone(),
        opacity: o.clone(),
        state: state.clone(),
    }
}

#[burn::backend::backend_extension(Cube, Fusion)]
trait FastOps: Backend {
    #[fusion(meta=metadata)]
    fn fast_step(
        t: FloatTensor<Self>,
        s: FloatTensor<Self>,
        o: FloatTensor<Self>,
        gt: FloatTensor<Self>,
        gs: FloatTensor<Self>,
        go: FloatTensor<Self>,
        state: IntTensor<Self>,
        table: FloatTensor<Self>,
        options: Options,
        time: u32,
    ) -> Updated<Self>;
}

impl FastOps for CubeBackend {
    fn fast_step(
        t: CubeTensor,
        s: CubeTensor,
        o: CubeTensor,
        gt: CubeTensor,
        gs: CubeTensor,
        go: CubeTensor,
        state: CubeTensor,
        table: CubeTensor,
        options: Options,
        time: u32,
    ) -> Updated<Self> {
        let client = t.client.clone();
        let dim = CubeDim::new_1d(256);
        let count = calculate_cube_count_elemwise(&client, o.shape().num_elements(), dim);
        let channels = s.shape()[1] * 3;
        let width = state.shape()[1];
        let result: Updated<Self> = Updated {
            transform: owned(t),
            sh: owned(s),
            opacity: owned(o),
            state: owned(state),
        };
        kernels::update::launch(
            &client,
            count,
            dim,
            result.transform.clone().into_tensor_arg(),
            result.sh.clone().into_tensor_arg(),
            result.opacity.clone().into_tensor_arg(),
            contiguous(gt).into_tensor_arg(),
            contiguous(gs).into_tensor_arg(),
            contiguous(go).into_tensor_arg(),
            result.state.clone().into_tensor_arg(),
            table.into_tensor_arg(),
            time,
            BETA1,
            BETA2,
            u32::from(options.flush),
            options.max_log_scale,
            options.flush_every != 0,
            width,
            channels,
            options.active_sh_channels,
            options.packed,
        );
        result
    }
}

mod kernels {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    #[cube]
    fn pack(m: f32, v: f32, seed: u32) -> u32 {
        // Independent low bits keep the 0.999 decay observable below one BF16 ulp.
        let mut h = (seed ^ 61u32 ^ (seed >> 16u32)) * 9u32;
        h = (h ^ (h >> 4u32)) * 0x27d4eb2du32;
        h ^= h >> 15u32;
        let a = m.to_bits() + (h & 65535u32);
        let b = v.to_bits() + (h >> 16u32);
        (a & 0xffff0000u32) | (b >> 16u32)
    }

    #[cube]
    fn one(
        p: &mut Tensor<f32>,
        g: &Tensor<f32>,
        state: &mut Tensor<u32>,
        i: usize,
        j: usize,
        rates: &Tensor<f32>,
        column: usize,
        gap: usize,
        time: u32,
        b1: f32,
        b2: f32,
        #[comptime] packed: bool,
    ) {
        let bits = state[j];
        let mut m = f32::from_bits(bits);
        let mut v = if comptime![packed] {
            f32::from_bits(bits << 16u32)
        } else {
            f32::from_bits(state[j + 1])
        };
        if comptime![packed] {
            m = f32::from_bits(bits & 0xffff0000u32);
        }
        let mut value = p[i];
        if gap != 0 {
            value -= rates[gap + column] * m / (f32::sqrt(v) + rates[gap + 12]);
            m *= rates[gap + 13];
            v *= rates[gap + 14];
        }
        let grad = g[i];
        m = m * b1 + grad * (1.0f32 - b1);
        v = v * b2 + grad * grad * (1.0f32 - b2);
        p[i] = value - rates[column] * m / (f32::sqrt(v) + rates[12]);
        if comptime![packed] {
            state[j] = pack(m, v, time * 0x9e3779b9u32 + j as u32);
        } else {
            state[j] = m.to_bits();
            state[j + 1] = v.to_bits();
        }
    }

    #[cube(launch)]
    pub fn update(
        t: &mut Tensor<f32>,
        s: &mut Tensor<f32>,
        o: &mut Tensor<f32>,
        gt: &Tensor<f32>,
        gs: &Tensor<f32>,
        go: &Tensor<f32>,
        state: &mut Tensor<u32>,
        rates: &Tensor<f32>,
        time: u32,
        b1: f32,
        b2: f32,
        flush: u32,
        max_log_scale: f32,
        #[comptime] lazy: bool,
        #[comptime] width: usize,
        #[comptime] channels: usize,
        #[comptime] active: usize,
        #[comptime] packed: bool,
    ) {
        let row = ABSOLUTE_POS;
        if row >= o.len() {
            terminate!();
        }
        let stride = comptime![if packed { 1usize } else { 2usize }];
        let base = row * width;
        let mut gap = 0usize;
        if comptime![lazy] {
            let mut hit = go[row] != 0.0f32;
            #[unroll]
            for k in 0..10usize {
                hit = hit || gt[row * 10 + k] != 0.0f32;
            }
            #[unroll]
            for k in 0..active {
                hit = hit || gs[row * channels + k] != 0.0f32;
            }
            if !hit && flush == 0u32 {
                terminate!();
            }
            let clock = base + width - 1;
            let previous = state[clock];
            if previous != 0u32 {
                gap = (time - previous - 1u32) as usize * 16;
            } else if !hit {
                terminate!();
            }
            state[clock] = time;
        }

        #[unroll]
        for k in 0..10usize {
            one(
                t,
                gt,
                state,
                row * 10 + k,
                base + k * stride,
                rates,
                k,
                gap,
                time,
                b1,
                b2,
                packed,
            );
            if comptime![k >= 7usize] {
                let idx = row * 10 + k;
                t[idx] = f32::min(t[idx], max_log_scale);
            }
        }
        one(
            o,
            go,
            state,
            row,
            base + 10 * stride,
            rates,
            10,
            gap,
            time,
            b1,
            b2,
            packed,
        );
        #[unroll]
        for k in 0..active {
            let col = comptime![if k < 3 { 11usize } else { 15usize }];
            one(
                s,
                gs,
                state,
                row * channels + k,
                base + (11 + k) * stride,
                rates,
                col,
                gap,
                time,
                b1,
                b2,
                packed,
            );
        }
    }
}
