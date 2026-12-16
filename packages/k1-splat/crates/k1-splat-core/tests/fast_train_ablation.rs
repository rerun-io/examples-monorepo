//! Run once against stock Brush and once against a private copy with
//! brush-1388f74c-stbn-skip.patch. Compare the same rows across builds.
//! Fixed topology except preset pruning. All rows use the same Brush
//! differentiable renderer, packed RGB loss and Burn Adam update.
use brush_render::{
    Splats, TextureMode, camera::Camera, gaussian_splats::SplatRenderMode, sh::channel_to_sh,
};
use burn::{
    backend::{
        Backend, Dispatch,
        wgpu::{WgpuDevice, graphics::AutoGraphicsApi, init_setup},
    },
    optim::{AdamConfig, AdamState, Optimizer},
    prelude::Module,
    tensor::{Device, Int, Tensor, TensorData, s},
};
use glam::{UVec2, Vec3};
use k1_splat_core::{
    camera::build_brush_camera,
    dataset::{CameraModelKind, DatasetManifest, FrameSplit, LoadedFrame, load_dataset_frames},
    fast_train::{
        Density, FastTrainPreset, masked_image_loss, reorder_splats_by_morton, select_splats,
        stbn_weights,
    },
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::{path::Path, time::Instant};

const STEPS: usize = 300;
const N: usize = 25_000;

fn seed(m: &DatasetManifest, frames: &[LoadedFrame], device: &Device) -> Splats {
    assert_eq!(m.camera_model, CameraModelKind::Pinhole);
    assert!(m.depth_camera.is_none());
    let mut rng = StdRng::seed_from_u64(42);
    let (mut xyz, mut scale, mut dc) = (Vec::new(), Vec::new(), Vec::new());
    for (index, f) in frames.iter().enumerate() {
        assert_eq!(f.record.split, FrameSplit::Train);
        assert_eq!((f.width, f.height), (f.depth_width, f.depth_height));
        let mut valid: Vec<_> = f
            .depth_m
            .iter()
            .enumerate()
            .filter(|(_, z)| (0.2..15.).contains(*z))
            .collect();
        let take = N / frames.len() + usize::from(index < N % frames.len());
        let _ = valid.partial_shuffle(&mut rng, take);
        for &(i, &z) in &valid[valid.len() - take..] {
            let x = (i % f.width as usize) as f32 + 0.5;
            let y = (i / f.width as usize) as f32 + 0.5;
            let ray = Vec3::new(
                (x - m.cx as f32) / m.fx as f32,
                (y - m.cy as f32) / m.fy as f32,
                1.,
            );
            xyz.extend((f.position + f.rotation * (ray * z)).to_array());
            scale.extend([(2.5 * z / m.fx as f32).ln(); 3]);
            dc.extend(
                f.rgb[3 * i..3 * i + 3]
                    .iter()
                    .map(|&c| channel_to_sh(c as f32 / 255.)),
            );
        }
    }
    Splats::from_raw(
        xyz,
        [1., 0., 0., 0.].repeat(N),
        scale,
        dc,
        vec![0.; N],
        SplatRenderMode::Default,
        device,
    )
}

struct View {
    split: FrameSplit,
    camera: Camera,
    size: UVec2,
    target: Tensor<2, Int>,
}
fn views(m: &DatasetManifest, frames: &[LoadedFrame], half: bool, device: &Device) -> Vec<View> {
    frames
        .iter()
        .map(|f| {
            assert_eq!((f.width, f.height), (m.width, m.height));
            let mut img = image::RgbImage::from_raw(m.width, m.height, f.rgb.clone()).unwrap();
            if half {
                img = image::imageops::resize(
                    &img,
                    m.width / 2,
                    m.height / 2,
                    image::imageops::FilterType::Triangle,
                );
            }
            let size = UVec2::new(img.width(), img.height());
            let pixels = img
                .pixels()
                .map(|p| i32::from_le_bytes([p[0], p[1], p[2], 255]))
                .collect();
            View {
                split: f.record.split,
                camera: build_brush_camera(m, f.position, f.rotation),
                size,
                target: Tensor::from_data(
                    TensorData::new(pixels, [size.y as usize, size.x as usize]),
                    device,
                ),
            }
        })
        .collect()
}

async fn evaluate(splats: &Splats, holdout: &[View]) -> (f32, f32, u64) {
    assert_eq!(holdout.len(), 20);
    let mut psnr = 0.;
    let mut ssim = 0.;
    let mut intersections = 0u64;
    for v in holdout {
        assert_eq!(v.split, FrameSplit::Holdout);
        let (rgba, aux) = brush_render::render_splats(
            splats.clone(),
            &v.camera,
            v.size,
            Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        intersections += u64::from(aux.num_intersections);
        let rgb = rgba.slice(s![.., .., 0..3]).clamp(0., 1.);
        let gt = brush_loss::unpack_gt_rgb(v.target.clone(), None);
        psnr += brush_loss::psnr(rgb.clone(), gt).into_scalar::<f32>();
        let cfg = brush_loss::ImageLossConfig {
            l1_weight: 0.,
            ssim_weight: 1.,
            mask: false,
            alpha_weight: 0.,
            composite_bg: None,
        };
        ssim += brush_loss::image_loss_eval(rgb, v.target.clone(), cfg)
            .mean()
            .into_scalar::<f32>();
    }
    assert!(psnr.is_finite() && ssim.is_finite());
    (psnr / 20., ssim / 20., intersections / 20)
}

#[derive(Default)]
struct Moments {
    geometry: Option<AdamState<2>>,
    color: Option<AdamState<3>>,
    opacity: Option<AdamState<1>>,
}

fn select_moments<const D: usize>(state: &mut Option<AdamState<D>>, indices: &Tensor<1, Int>) {
    let m = &mut state.as_mut().unwrap().momentum;
    m.moment_1 = m.moment_1.clone().select(0, indices.clone());
    m.moment_2 = m.moment_2.clone().select(0, indices.clone());
}

async fn update(
    splats: Splats,
    moments: &mut Moments,
    v: &View,
    mask: Option<Tensor<3>>,
    prune: Option<FastTrainPreset>,
) -> Splats {
    assert_eq!(v.split, FrameSplit::Train);
    let tracked = splats.clone().train();
    let out =
        brush_render::bwd::render_splats(tracked.clone(), &v.camera, v.size, Vec3::ZERO).await;
    let mut grads = masked_image_loss(out.img, v.target.clone(), mask, 0.2).backward();
    let adam = AdamConfig::new().with_epsilon(1e-8).build();
    let mut next = splats;
    next.transforms = next.transforms.map(|x| {
        let (value, state) = adam.step(
            0.001,
            x,
            tracked.transforms.val().grad_remove(&mut grads).unwrap(),
            moments.geometry.take(),
        );
        moments.geometry = state;
        value
    });
    next.sh_coeffs = next.sh_coeffs.map(|x| {
        let (value, state) = adam.step(
            0.0025,
            x,
            tracked.sh_coeffs.val().grad_remove(&mut grads).unwrap(),
            moments.color.take(),
        );
        moments.color = state;
        value
    });
    next.raw_opacities = next.raw_opacities.map(|x| {
        let (value, state) = adam.step(
            0.03,
            x,
            tracked.raw_opacities.val().grad_remove(&mut grads).unwrap(),
            moments.opacity.take(),
        );
        moments.opacity = state;
        value
    });
    if let Some(preset) = prune {
        let keep = preset.survivors(&next, out.max_radius).await;
        assert!(keep.dims()[0] > 0);
        if keep.dims()[0] < next.num_splats() as usize {
            select_moments(&mut moments.geometry, &keep);
            select_moments(&mut moments.color, &keep);
            select_moments(&mut moments.opacity, &keep);
            next = select_splats(next, keep);
        }
    }
    next
}

fn masks(size: UVec2, density: Density, device: &Device) -> Vec<Tensor<3>> {
    let [w, h] = [size.x as usize, size.y as usize];
    (0..64)
        .map(|step| {
            Tensor::from_data(
                TensorData::new(stbn_weights(h, w, step, density), [h, w, 1]),
                device,
            )
        })
        .collect()
}

#[tokio::test]
async fn fast_train_ablation() {
    let gpu = WgpuDevice::default();
    let setup = init_setup::<AutoGraphicsApi>(&gpu, Default::default());
    let adapter = setup.adapter.get_info();
    assert_ne!(adapter.device_type, wgpu::DeviceType::Cpu);
    println!("{} {:?}", adapter.name, adapter.backend);
    let device = Device::from(gpu);
    let root = Path::new("/home/pablo/work/k1-splat-data/k1_daytime");
    let (manifest, train, test) = load_dataset_frames(root, false).unwrap();
    assert_eq!((train.len(), test.len()), (139, 20));
    let initial = seed(&manifest, &train, &device);
    let full = views(&manifest, &train, false, &device);
    let half = views(&manifest, &train, true, &device);
    let holdout = views(&manifest, &test, false, &device);
    let mut order: Vec<_> = (0..train.len()).collect();
    order.shuffle(&mut StdRng::seed_from_u64(43));
    let diff = device.clone().autodiff();
    let full_masks = masks(full[0].size, Density::Quarter, &diff);
    let half_masks = masks(half[0].size, Density::Quarter, &diff);

    use FastTrainPreset::*;
    println!(
        "| variant | ms/step | total_s | num_intersections | holdout_psnr_db | holdout_ssim | splats |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    // Isolate each intervention against the SH3 baseline.
    for (name, degree, sort, pyramid, sparse, preset) in [
        ("Brush SH3", 3, false, false, false, None),
        ("SH0", 0, false, false, false, None),
        ("SH1", 1, false, false, false, None),
        ("Morton", 3, true, false, false, None),
        ("Pyramid", 3, false, true, false, None),
        ("STBN 25%", 3, false, false, true, None),
        (
            "Ultrafast",
            Ultrafast.sh_degree(),
            true,
            true,
            true,
            Some(Ultrafast),
        ),
        (
            "K1Mobile",
            K1Mobile.sh_degree(),
            true,
            true,
            true,
            Some(K1Mobile),
        ),
    ] {
        let mut splats = initial.clone().with_sh_degree(degree);
        if sort {
            splats = reorder_splats_by_morton(splats).await;
        }
        let schedule = preset.unwrap_or(Ultrafast);
        if let Some(p) = preset {
            assert_eq!(p.density(), Density::Quarter);
        }
        let inputs = |step: usize, coarse: bool| {
            let (views, bank) = if coarse {
                (&half, &half_masks)
            } else {
                (&full, &full_masks)
            };
            (
                &views[order[step % order.len()]],
                sparse.then(|| bank[step % 64].clone()),
            )
        };
        // Compile kernels and allocate buffers using disposable optimizer state.
        for coarse in [false, true] {
            if coarse && !pyramid {
                continue;
            }
            let mut warm = splats.clone();
            let mut moments = Moments::default();
            for i in 0..3 {
                let (v, mask) = inputs(i, coarse);
                warm = update(warm, &mut moments, v, mask, None).await;
            }
        }
        let mut moments = Moments::default();
        Dispatch::sync(device.as_dispatch()).unwrap();
        let start = Instant::now();
        for step in 0..STEPS {
            let (v, mask) = inputs(step, pyramid && schedule.half_resolution(step, STEPS));
            splats = update(
                splats,
                &mut moments,
                v,
                mask,
                preset.filter(|p| p.prune_at(step, STEPS)),
            )
            .await;
        }
        Dispatch::sync(device.as_dispatch()).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let (psnr, ssim, isects) = evaluate(&splats, &holdout).await;
        println!(
            "| {name} | {:.3} | {seconds:.3} | {isects} | {psnr:.4} | {ssim:.6} | {} |",
            seconds * 1000. / STEPS as f64,
            splats.num_splats()
        );
    }
}
