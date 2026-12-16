use brush_render::{
    SplatOps,
    camera::{Camera, focal_to_fov},
    gaussian_splats::{RasterPass, SplatRenderMode},
    kernels::camera_model::CameraModel,
};
use burn::{
    backend::{
        Autodiff, AutodiffBackend, Backend,
        ops::FloatTensorOps,
        tensor::FloatTensor,
        wgpu::{CubeBackend as Gpu, WgpuDevice, graphics::Vulkan, init_setup},
    },
    tensor::{Scalar::Float, TensorData},
};
use glam::{Quat, Vec2, Vec3, uvec2};
use std::{fs, path::PathBuf, time::Instant};

fn thermal_stop(temp: Option<f64>, limit: f64, required: bool) -> bool {
    temp.map_or(required, |t| t >= limit)
}

// Defer opening temp until the zone type is known. CPU sensors can idle above 90 C.
fn hottest<T>(
    zones: impl IntoIterator<Item = (String, T)>,
    read: impl Fn(T) -> Result<i32>,
) -> Result<Option<f64>> {
    let mut max_temp = None;
    for (name, source) in zones {
        if name.trim().starts_with("gpu") {
            let temp = read(source)?;
            if temp <= 0 {
                return Err("invalid GPU sensor reading".into());
            }
            max_temp = Some(temp.max(max_temp.unwrap_or(0)));
        }
    }
    Ok(max_temp.map(|v| v as f64 / 1000.))
}

struct Config {
    counts: Vec<usize>,
    width: usize,
    height: usize,
    warmup: usize,
    steps: usize,
    degree: usize,
    ratio: f64,
    limit: f64,
    dir: Option<PathBuf>,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

impl Config {
    fn parse<'a>(args: impl IntoIterator<Item = &'a str>) -> Result<Self> {
        let mut c = Self {
            counts: vec![10000, 15000, 25000],
            width: 544,
            height: 448,
            warmup: 2,
            steps: 5,
            degree: 0,
            ratio: 0.25,
            limit: 89.,
            dir: None,
        };
        let mut args = args.into_iter();
        while let Some(key) = args.next() {
            let value = args.next().ok_or("missing option value")?;
            match key {
                "--gaussians" => {
                    c.counts = value
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<_, _>>()?
                }
                "--width" => c.width = value.parse()?,
                "--height" => c.height = value.parse()?,
                "--warmup" => c.warmup = value.parse()?,
                "--steps" => c.steps = value.parse()?,
                "--sh-degree" => c.degree = value.parse()?,
                "--stbn-ratio" => c.ratio = value.parse()?,
                "--max-gpu-temp-c" => c.limit = value.parse()?,
                "--probe-dir" => c.dir = Some(value.into()),
                _ => return Err(format!("unknown option {key}").into()),
            }
        }
        if c.counts.iter().any(|n| !(1..=1000000).contains(n))
            || !(1..=4096).contains(&c.width)
            || !(1..=4096).contains(&c.height)
            || c.steps == 0
            || c.steps.checked_add(c.warmup).is_none()
            || c.degree > 1
            || !matches!(c.ratio, 0.25 | 1.0)
            || !(c.limit > 0. && c.limit <= 89.)
        {
            return Err("invalid counts, dimensions, degree, ratio or temperature limit".into());
        }
        Ok(c)
    }
}

type Train = Autodiff<Gpu>;
type Buffer = FloatTensor<Gpu>;
type Device = burn::backend::tensor::Device<Gpu>;

struct Adam {
    param: FloatTensor<Train>,
    first: Buffer,
    second: Buffer,
    lr: f64,
}

impl Adam {
    fn new(data: TensorData, device: &Device, lr: f64) -> Self {
        let zeros =
            Gpu::float_from_data(TensorData::zeros::<f32, _>(data.shape().to_vec()), device);
        Self {
            param: Train::float_set_require_grad(Train::float_from_data(data, device), true),
            first: zeros.clone(),
            second: zeros,
            lr,
        }
    }
    fn update(&mut self, grads: &mut <Train as AutodiffBackend>::Gradients, step: usize) {
        let g = Train::grad_remove(&self.param, grads).expect("missing gradient");
        let ema = |old: Buffer, new: Buffer, beta: f64| {
            Gpu::float_add(
                Gpu::float_mul_scalar(old, Float(beta)),
                Gpu::float_mul_scalar(new, Float(1. - beta)),
            )
        };
        self.first = ema(self.first.clone(), g.clone(), 0.9);
        self.second = ema(self.second.clone(), Gpu::float_mul(g.clone(), g), 0.999);
        let corrected =
            |v: Buffer, beta: f64| Gpu::float_div_scalar(v, Float(1. - beta.powf(step as f64)));
        let denom = Gpu::float_add_scalar(
            Gpu::float_sqrt(corrected(self.second.clone(), 0.999)),
            Float(1e-8),
        );
        let delta = Gpu::float_mul_scalar(
            Gpu::float_div(corrected(self.first.clone(), 0.9), denom),
            Float(self.lr),
        );
        let next = Gpu::float_sub(Train::inner(self.param.clone()), delta);
        self.param = Train::float_set_require_grad(Train::from_inner(next), true);
    }
}

// Same 8x8 stratification and 64-phase schedule as k1-splat-core::fast_train.
fn ranks() -> Vec<usize> {
    let mut ranks = vec![0; 128 * 128];
    for y in (0..128).step_by(8) {
        for x in (0..128).step_by(8) {
            let mut pixels: [usize; 64] = std::array::from_fn(|i| (y + i / 8) * 128 + x + i % 8);
            let noise = |i: usize| {
                (52.9829189
                    * ((i % 128) as f64 * 0.06711056 + (i / 128) as f64 * 0.00583715).fract())
                .fract()
            };
            pixels.sort_by(|&a, &b| noise(a).total_cmp(&noise(b)));
            for (r, i) in pixels.into_iter().enumerate() {
                ranks[i] = r;
            }
        }
    }
    ranks
}

struct Scene {
    camera: Camera,
    target: Buffer,
    masks: Vec<Buffer>,
}

impl Config {
    fn scene(&self, device: &Device) -> Result<Scene> {
        let (w, h) = (self.width, self.height);
        let model = CameraModel::Pinhole;
        let camera = Camera::new(
            Vec3::ZERO,
            Quat::IDENTITY,
            focal_to_fov(207.54, 544, &model),
            focal_to_fov(207.54, 448, &model),
            Vec2::new(232.89 / 544., 228.93 / 448.),
            model,
        );
        let mut rgba = Vec::with_capacity(w * h * 4);
        if let Some(dir) = &self.dir {
            let rgb = fs::read(dir.join("target.rgb"))?;
            if rgb.len() != w * h * 3 {
                return Err("wrong target.rgb size".into());
            }
            for p in rgb.as_chunks::<3>().0 {
                rgba.extend([
                    p[0] as f32 / 255.,
                    p[1] as f32 / 255.,
                    p[2] as f32 / 255.,
                    0.,
                ]);
            }
        } else {
            for i in 0..w * h {
                rgba.extend([
                    (i % w) as f32 / w as f32,
                    (i / w) as f32 / h as f32,
                    0.35,
                    0.,
                ]);
            }
        }
        let upload = |v: Vec<f32>| Gpu::float_from_data(TensorData::new(v, [h, w, 4]), device);
        let ranks = ranks();
        let phases = if self.ratio == 1. {
            1
        } else {
            (self.warmup + self.steps).min(64)
        };
        let masks = (0..phases)
            .map(|step| {
                let mut weights = Vec::with_capacity(w * h * 4);
                for i in 0..w * h {
                    let rank = ranks[(i / w % 128) * 128 + i % w % 128];
                    let weight = if self.ratio == 1. {
                        1.
                    } else if (rank + 39 * step) % 64 < 16 {
                        4.
                    } else {
                        0.
                    };
                    weights.extend([weight, weight, weight, 0.]);
                }
                upload(weights)
            })
            .collect();
        Ok(Scene {
            camera,
            target: upload(rgba),
            masks,
        })
    }

    fn splats(&self, n: usize, device: &Device) -> [Adam; 3] {
        let mut transforms = Vec::with_capacity(n * 10);
        let mut state = 17u32;
        let mut unit = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 16777216.
        };
        for _ in 0..n {
            let z = 0.75 + unit() * 3.;
            let x = (544. * unit() - 232.89) * z / 207.54;
            let y = (448. * unit() - 228.93) * z / 207.54;
            let scale = (z * 1.8 / 207.54).ln();
            transforms.extend([x, y, z, 1., 0., 0., 0., scale, scale, scale]);
        }
        let k = (self.degree + 1).pow(2);
        [
            Adam::new(TensorData::new(transforms, [n, 10]), device, 0.0001),
            Adam::new(
                TensorData::new(vec![0f32; n * k * 3], [n, k, 3]),
                device,
                0.008,
            ),
            Adam::new(TensorData::new(vec![0f32; n], [n]), device, 0.05),
        ]
    }

    fn step(&self, scene: &Scene, params: &mut [Adam; 3], i: usize) -> Result<u32> {
        // Brush ignores these untracked holders when mip floors and refinement are off.
        let dummy = Train::from_inner(params[2].first.clone());
        let output = pollster::block_on(Train::render(
            &scene.camera,
            uvec2(self.width as u32, self.height as u32),
            params[0].param.clone(),
            params[1].param.clone(),
            params[2].param.clone(),
            dummy.clone(),
            false,
            0.,
            dummy.clone(),
            dummy,
            SplatRenderMode::Default,
            Vec3::ZERO,
            RasterPass::Backward,
        ));
        let residual = Train::float_sub(output.out_img, Train::from_inner(scene.target.clone()));
        let mask = Train::from_inner(scene.masks[i % scene.masks.len()].clone());
        let loss = Train::float_div_scalar(
            Train::float_sum(Train::float_mul(Train::float_abs(residual), mask)),
            Float((self.width * self.height * 3) as f64),
        );
        let mut grads = Train::backward(loss);
        for p in &mut *params {
            p.update(&mut grads, i + 1);
        }
        // Device sync alone does not surface errors attached to output buffers.
        let outputs = params.iter().map(|p| &p.param.primitive().handle);
        pollster::block_on(params[0].first.client.sync_buffers(outputs))?;
        Ok(output.aux.num_intersections)
    }
}

fn temperature() -> Result<Option<f64>> {
    let mut zones = Vec::new();
    for entry in fs::read_dir("/sys/class/thermal")? {
        let entry = entry?;
        if !entry
            .file_name()
            .to_string_lossy()
            .starts_with("thermal_zone")
        {
            continue;
        }
        let path = entry.path();
        zones.push((fs::read_to_string(path.join("type"))?, path));
    }
    hottest(zones, |path| {
        Ok(fs::read_to_string(path.join("temp"))?.trim().parse()?)
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let c = Config::parse(args.iter().map(String::as_str))?;
    let gpu = WgpuDevice::default();
    let setup = init_setup::<Vulkan>(&gpu, Default::default());
    let info = setup.adapter.get_info();
    if format!("{:?}", info.device_type) == "Cpu" {
        return Err("software Vulkan adapter".into());
    }
    let device = Device::Wgpu(gpu);
    let start = temperature()?;
    // Only the sensorless Spark benchmark may proceed without GPU sysfs data.
    let required = start.is_some() || info.name != "NVIDIA GB10";
    let stop = |t: Option<f64>| thermal_stop(t, c.limit, required);
    let mut aborted = stop(start);
    let mut results = Vec::new();
    if !aborted {
        let scene = c.scene(&device)?;
        'counts: for &n in &c.counts {
            if stop(temperature()?) {
                aborted = true;
                break;
            }
            let mut params = c.splats(n, &device);
            Gpu::sync(&device)?;
            let mut times = Vec::new();
            let mut intersections = 0u64;
            for i in 0..c.warmup + c.steps {
                if stop(temperature()?) {
                    aborted = true;
                    break 'counts;
                }
                let now = Instant::now();
                let hits = c.step(&scene, &mut params, i)?;
                if i >= c.warmup {
                    times.push(now.elapsed().as_secs_f64() * 1000.);
                    intersections += u64::from(hits);
                }
            }
            times.sort_unstable_by(f64::total_cmp);
            let k = c.steps;
            let median = (times[(k - 1) / 2] + times[k / 2]) / 2.;
            let mean = times.iter().sum::<f64>() / k as f64;
            let p95 = times[(95 * k).div_ceil(100) - 1];
            results.push(format!(
                r#"{{"gaussians":{n},"warmup":{},"steps":{k},"median_ms":{median:.3},"mean_ms":{mean:.3},"p95_ms":{p95:.3},"num_intersections":{:.2}}}"#,
                c.warmup,
                intersections as f64 / k as f64
            ));
        }
    }
    let end = temperature()?;
    aborted |= stop(end);
    let temp = |t: Option<f64>| t.map_or_else(|| "null".to_string(), |v| v.to_string());
    let name = info
        .name
        .replace(char::is_control, " ")
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    println!(
        r#"{{"gpu_name":"{name}","gpu_backend":"{:?}","gpu_temp_start_c":{},"gpu_temp_end_c":{},"aborted_thermal":{aborted},"width":{},"height":{},"sh_degree":{},"stbn_ratio":{},"results":[{}]}}"#,
        info.backend,
        temp(start),
        temp(end),
        c.width,
        c.height,
        c.degree,
        c.ratio,
        results.join(",")
    );
    if aborted {
        std::process::exit(2);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cli() {
        let c = Config::parse(
            "--gaussians 10000,15000,25000 --sh-degree 1 --stbn-ratio 1.0".split_whitespace(),
        )
        .unwrap();
        assert_eq!(c.counts, [10000, 15000, 25000]);
        assert_eq!((c.degree, c.ratio, c.steps, c.warmup), (1, 1., 5, 2));
        for s in [
            "--steps 0",
            "--sh-degree 2",
            "--gaussians 0",
            "--stbn-ratio 0.5",
            "--max-gpu-temp-c 90",
            "--max-gpu-temp-c NaN",
            "--width",
        ] {
            assert!(Config::parse(s.split_whitespace()).is_err());
        }
    }

    #[test]
    fn gpu_only() {
        assert!(thermal_stop(None, 89., true));
        assert!(!thermal_stop(None, 89., false));
        assert!(thermal_stop(Some(82.), 80., true));
        for (gpu, expected) in [(82000, false), (89000, true), (89500, true)] {
            let zones = [("cpu0", 94000), ("gpuss-0", gpu), ("gpu1", 71000)];
            let reading = hottest(zones.map(|(s, t)| (s.to_owned(), t)), |t| {
                assert_ne!(t, 94000);
                Ok(t)
            })
            .unwrap();
            assert_eq!(reading, Some(gpu as f64 / 1000.));
            assert_eq!(thermal_stop(reading, 89., true), expected);
        }
    }
}
