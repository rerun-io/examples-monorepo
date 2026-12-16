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
        let rgb = (pred.clone().slice(s![.., .., 0..3]) * gain.clone().autodiff()).clamp(0., 1.);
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
        let weights = Tensor::<3>::from_data(TensorData::new(mask, [31, 33, 1]), &out.img.device());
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
    let tile_bounds = brush_render::render::calc_tile_bounds(glam::uvec2(33, 31));
    let num_tiles = tile_bounds.x * tile_bounds.y;
    let mut budgets = crate::render_budget::RenderBudgetCache::with_exact_counts(false);
    // Cold budgeted dispatch performs an exact readback and populates the cache.
    let cold_budget = budgets.prepare(num_tiles, 35).unwrap();
    assert_eq!(
        run(RasterPass::backward_image().with_budget(cold_budget.clone()), 1., visible).await,
        reference
    );
    budgets.finish(num_tiles, &cold_budget);
    // Warm cached dispatches include padding when the first splat is culled.
    let warm_budget = budgets.prepare(num_tiles, 35).unwrap();
    assert_eq!(
        run(RasterPass::backward_image().with_budget(warm_budget.clone()), 1., 35).await,
        reference
    );
    budgets.finish(num_tiles, &warm_budget);
    let zero_budget = budgets.prepare(num_tiles, 35).unwrap();
    let (image, grads) =
        run(RasterPass::backward_image().with_budget(zero_budget.clone()), 0., 35).await;
    budgets.finish(num_tiles, &zero_budget);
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
        let (actual, optimized) = run(RasterPass::backward_image(), density).await;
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
        let (image, reference) = run(RasterPass::backward_image()).await;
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
