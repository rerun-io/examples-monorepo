use super::*;
use burn::{backend::wgpu::WgpuDevice, tensor::Device};

struct Scene {
    params: Parameters,
    dense: Option<(Parameters, Parameters)>,
    adam: FastAdam,
}

impl Scene {
    fn new(device: &Device, n: usize, bands: usize, fast: bool) -> Self {
        let zeros = || {
            (
                Tensor::zeros([n, 10], device),
                Tensor::zeros([n, bands, 3], device),
                Tensor::zeros([n], device),
            )
        };
        Self {
            params: zeros(),
            dense: (!fast).then(|| (zeros(), zeros())),
            adam: FastAdam::default(),
        }
    }

    fn advance(&mut self, time: i32, g: &Parameters, options: Option<Options>, scale: &Tensor<2>) {
        if let Some(options) = options {
            self.params = self.adam.step(
                self.params.clone(),
                g.clone(),
                [0.003; 10],
                0.008,
                0.05,
                options,
            );
        } else {
            let (m, v) = self.dense.take().unwrap();
            let (t, s, o) = step_all(
                (self.params.0.clone(), m.0, v.0, g.0.clone()),
                (self.params.1.clone(), m.1, v.1, g.1.clone()),
                (self.params.2.clone(), m.2, v.2, g.2.clone()),
                scale.clone(),
                0.008,
                0.05,
                time,
            );
            self.params = (t.0, s.0, o.0);
            self.dense = Some(((t.1, s.1, o.1), (t.2, s.2, o.2)));
        }
    }
}
#[test]
fn stochastic_moments_track_fp32_over_100_steps() {
    let device = Device::from(WgpuDevice::default());
    let n = 4096;
    let scale = Tensor::full([1, 10], 0.003, &device);
    let mut dense = Scene::new(&device, n, 1, false);
    let mut packed = Scene::new(&device, n, 1, true);
    let opts = Options {
        packed: true,
        active_sh_channels: 3,
        ..Default::default()
    };
    for time in 1..=100 {
        let v = if time % 10 == 1 { 0.01 } else { -0.0001 };
        let g = (
            Tensor::full([n, 10], v, &device),
            Tensor::full([n, 1, 3], -v, &device),
            Tensor::full([n], v, &device),
        );
        packed.advance(time, &g, Some(opts), &scale);
        dense.advance(time, &g, None, &scale);
    }
    let words = packed
        .adam
        .state
        .unwrap()
        .into_data()
        .try_into_vec::<i32>()
        .unwrap();
    assert_eq!(words.len(), 14 * n);
    let (first, second) = dense.dense.unwrap();
    for (shift, expected) in [(0, first.2), (16, second.2)] {
        let reference = expected.mean().into_scalar::<f32>();
        let estimates = words
            .as_chunks::<14>()
            .0
            .iter()
            .map(|row| f32::from_bits(((row[10] as u32) << shift) & 0xffff0000));
        let mean = estimates.map(f64::from).sum::<f64>() / n as f64;
        let bias = mean / reference as f64 - 1.;
        eprintln!("BF16 moment shift={shift} relative mean bias={bias}");
        assert!(bias.abs() < 0.002);
    }
    for error in [
        (packed.params.2 - dense.params.2),
        (packed.params.1 - dense.params.1).flatten(0, 2),
        (packed.params.0 - dense.params.0).flatten(0, 1),
    ] {
        let bias = error.clone().mean().into_scalar::<f32>();
        let max = error.abs().max().into_scalar::<f32>();
        eprintln!("BF16 signed mean={bias} max={max}");
        assert!(bias.abs() < 0.0005 && max < 0.035);
    }
}

#[test]
fn lazy_coast_matches_50_dense_steps_after_sparse_views() {
    let device = Device::from(WgpuDevice::default());
    let n = 257;
    let scale = Tensor::full([1, 10], 0.003, &device);
    let mut dense = Scene::new(&device, n, 4, false);
    let mut lazy = Scene::new(&device, n, 4, true);
    for time in 1..=50 {
        let gradient = |width: usize, group: usize| {
            let data = (0..n * width)
                .map(|i| {
                    let row = i / width;
                    let visible = if row == 0 {
                        time == 1
                    } else {
                        (row * 137 + time * 31) % 29 < 6
                    };
                    if visible && row % 3 == group {
                        ((i + time) % 17) as f32 * 0.03 - 0.24
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>();
            Tensor::<2>::from_data(burn::tensor::TensorData::new(data, [n, width]), &device)
        };
        let g = (
            gradient(10, 0),
            gradient(12, 1).reshape([n, 4, 3]),
            gradient(1, 2).reshape([n]),
        );
        let opts = Options {
            active_sh_channels: 12,
            flush_every: 25,
            ..Default::default()
        };
        lazy.advance(time as i32, &g, Some(opts), &scale);
        dense.advance(time as i32, &g, None, &scale);
        if time == 2 {
            let first = |scene: &Scene| {
                scene
                    .params
                    .0
                    .clone()
                    .slice([0..1, 0..1])
                    .into_scalar::<f32>()
            };
            assert!((first(&lazy) - first(&dense)).abs() > 0.001);
        }
        if time % 25 == 0 {
            for error in [
                (lazy.params.0.clone() - dense.params.0.clone()).flatten(0, 1),
                (lazy.params.1.clone() - dense.params.1.clone()).flatten(0, 2),
                lazy.params.2.clone() - dense.params.2.clone(),
            ] {
                let max = error.abs().max().into_scalar::<f32>();
                eprintln!("lazy step={time} max={max}");
                assert!(max < 1e-3);
            }
        }
    }
}

#[test]
fn dormant_sh_bands_skip_gradients_until_enabled() {
    let device = Device::from(WgpuDevice::default());
    let mut scene = Scene::new(&device, 2, 16, true);
    let scale = Tensor::full([1, 10], 0.003, &device);
    let g = (
        Tensor::zeros([2, 10], &device),
        Tensor::ones([2, 16, 3], &device),
        Tensor::zeros([2], &device),
    );
    for (i, active) in [3, 12, 27, 48].into_iter().enumerate() {
        scene.advance(
            i as i32 + 1,
            &g,
            Some(Options {
                active_sh_channels: active,
                packed: true,
                ..Default::default()
            }),
            &scale,
        );
        let data = scene.params.1.to_data().try_into_vec::<f32>().unwrap();
        for row in data.as_chunks::<48>().0 {
            assert!(row[..active].iter().all(|&x| x < 0.));
            assert!(row[active..].iter().all(|&x| x == 0.));
        }
    }
}

#[test]
#[ignore = "RTX 5090 microbenchmark, run alone under the GPU lock"]
fn benchmark_sparse_packed_adam() {
    use std::time::Instant;
    let device = Device::from(WgpuDevice::default());
    let scale = Tensor::full([1, 10], 0.003, &device);
    for n in [250_000, 500_000] {
        // Morton-local visibility in five disjoint views, including periodic full flushes.
        let gradients: Vec<_> = (0..5)
            .map(|view| {
                let g = |width: usize| {
                    let mut x = vec![0f32; n * width];
                    x[view * n / 5 * width..(view + 1) * n / 5 * width].fill(0.01);
                    Tensor::<2>::from_data(burn::tensor::TensorData::new(x, [n, width]), &device)
                };
                (g(10), g(12).reshape([n, 4, 3]), g(1).reshape([n]))
            })
            .collect();
        for options in [
            None,
            Some(Options {
                packed: true,
                active_sh_channels: 12,
                flush_every: 100,
                flush: false,
                ..Default::default()
            }),
        ] {
            let mut scene = Scene::new(&device, n, 4, options.is_some());
            let mut batches = Vec::new();
            device.sync().unwrap();
            for batch in 0..=5 {
                let start = Instant::now();
                for step in 0..100 {
                    scene.advance(
                        batch * 100 + step + 1,
                        &gradients[(step % 5) as usize],
                        options,
                        &scale,
                    );
                }
                device.sync().unwrap();
                if batch != 0 {
                    batches.push(start.elapsed().as_secs_f64() * 1e4);
                }
            }
            eprintln!(
                "N={n} SH1 visible=20% fast={} us/step={batches:?}",
                options.is_some()
            );
            assert!(scene.params.2.abs().max().into_scalar::<f32>().is_finite());
        }
    }
}
