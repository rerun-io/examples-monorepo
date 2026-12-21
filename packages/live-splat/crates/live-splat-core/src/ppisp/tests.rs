use super::*;
use burn::tensor::TensorData;

#[test]
fn ppisp_full_init_is_near_identity() {
    let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
    let mut model = PpispModel::new(
        4,
        PpispConfig::full(true),
        Some((32, 32)),
        Some((16.0, 16.0)),
        &device,
    );
    let mut data = Vec::with_capacity(32 * 32 * 3);
    for y in 0..32 {
        for x in 0..32 {
            data.push(0.15 + 0.7 * (x as f32 / 31.0));
            data.push(0.2 + 0.6 * (y as f32 / 31.0));
            data.push(0.35);
        }
    }
    let img = Tensor::<3>::from_data(TensorData::new(data.clone(), [32, 32, 3]), &device);
    let out_train = model
        .apply_to_render_cached(img.clone(), 0, true)
        .without_autodiff()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let out_eval = model
        .eval_render_aligned(img)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let max_err_train = data
        .iter()
        .zip(out_train.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_err_eval = data
        .iter()
        .zip(out_eval.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err_train < 2e-3, "train identity err={max_err_train}");
    assert!(max_err_eval < 2e-3, "eval identity err={max_err_eval}");
}

#[test]
fn gofish_rim_is_unit_inside_inner_half_and_monotone_outside() {
    let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
    let cfg = PpispConfig {
        rim_falloff: true,
        ..PpispConfig::default()
    };
    let mut model = PpispModel::new(2, cfg, Some((64, 64)), Some((32.0, 32.0)), &device);
    // Set strong positive rim decrements so outer half darkens monotonically.
    model.rim_knots =
        Tensor::<1>::full([RIM_KNOTS], 0.5, &device.clone().autodiff()).require_grad();
    let white = Tensor::<3>::ones([64, 64, 3], &device);
    let out = model
        .eval_render_aligned(white)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    // Center pixel (32, 32) is strictly inside rho <= 0.5 -> must be ~1.0.
    let center = out[(32 * 64 + 32) * 3];
    // Mid-rim pixel (32, 58) is outside rho > 0.5 -> strictly < center.
    let mid = out[(32 * 64 + 58) * 3];
    // Corner pixel (0, 0) is at rho = 1.0 -> strictly < mid.
    let corner = out[0];
    assert!(center > 0.999, "inner half must stay unit, got {center}");
    assert!(
        mid < center - 0.05,
        "outer rim should darken: mid={mid}, center={center}"
    );
    assert!(
        corner < mid - 0.05,
        "corner should be darker than mid: corner={corner}, mid={mid}"
    );
}

#[test]
fn ppisp_all_stages_receive_gradients_and_controller_distills() {
    let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
    let mut model = PpispModel::new(
        2,
        PpispConfig::full(true),
        Some((32, 32)),
        Some((16.0, 16.0)),
        &device,
    );
    let mut inp = Vec::with_capacity(32 * 32 * 3);
    let mut tgt = Vec::with_capacity(32 * 32 * 3);
    for y in 0..32 {
        for x in 0..32 {
            let r = 0.2 + 0.5 * (x as f32 / 31.0);
            let g = 0.25 + 0.4 * (y as f32 / 31.0);
            let b = 0.3;
            inp.extend_from_slice(&[r, g, b]);
            // Synthetic target with warmer white balance, +0.3 EV, and darker rim
            let rho = ((x as f32 - 16.0).hypot(y as f32 - 16.0)) / 22.63;
            let vig = (1.0 - 0.4 * rho * rho).clamp(0.1, 1.0);
            tgt.extend_from_slice(&[
                (r * 1.25 * vig).powf(0.85).clamp(0.0, 1.0),
                (g * 1.08 * vig).powf(0.90).clamp(0.0, 1.0),
                (b * 0.85 * vig).powf(0.95).clamp(0.0, 1.0),
            ]);
        }
    }
    let img = Tensor::<3>::from_data(TensorData::new(inp, [32, 32, 3]), &device);
    let target = Tensor::<3>::from_data(TensorData::new(tgt, [32, 32, 3]), &device).autodiff();
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..40 {
        let pred = model.apply_to_render_cached(img.clone(), 0, true);
        let mut loss = (pred - target.clone()).square().mean();
        if let Some(reg) = model.regularization_for_step(1, true) {
            loss = loss + reg * 1e-3;
        }
        let val = loss.clone().without_autodiff().into_scalar::<f32>();
        if step == 0 {
            first_loss = val;
        }
        last_loss = val;
        let mut grads = loss.backward();
        model.step_optimizer(&mut grads, 10.0);
        if step >= 15 {
            model.distill_controller(&img, 0);
        }
    }
    assert!(
        last_loss < first_loss * 0.25,
        "PPISP should reduce synthetic colour loss: {first_loss} -> {last_loss}"
    );
    // Verify controller learned non-zero exposure prediction after distillation.
    let ctrl = model.controller.as_ref().unwrap();
    assert!(ctrl.trained_steps >= 20);
    let cache = model.spatial.as_ref().unwrap();
    let (e_pred, _) = ctrl.predict_detached(&img, cache);
    let e_val = e_pred.into_data().try_into_vec::<f32>().unwrap()[0];
    assert!(
        e_val.abs() > 1e-3,
        "distilled controller should predict non-zero exposure, got {e_val}"
    );
}

#[test]
fn fused_color_kernel_matches_burn_autograd_forward_and_backward() {
    let device = Device::default();
    let inner = device.clone().without_autodiff();
    let cfg = PpispConfig::full(false);
    let mut model = PpispModel::new(4, cfg, Some((16, 16)), Some((8.0, 8.0)), &device);
    // Perturb all 4 PPISP stages away from identity so every Jacobian term is exercised.
    model.exposure = Tensor::<1>::from_floats([0.25, -0.1, 0.0, 0.0], &inner)
        .autodiff()
        .require_grad();
    model.vignetting = Tensor::<2>::from_floats(
        [
            [0.02, -0.01, -0.35, -0.1, 0.0],
            [-0.01, 0.02, -0.25, -0.05, 0.0],
            [0.01, 0.01, -0.45, -0.15, 0.0],
        ],
        &inner,
    )
    .autodiff()
    .require_grad();
    model.color = Tensor::<2>::from_floats(
        [
            [0.4, -0.3, -0.2, 0.5, 0.1, -0.4, 0.3, -0.2],
            [0.0; 8],
            [0.0; 8],
            [0.0; 8],
        ],
        &inner,
    )
    .autodiff()
    .require_grad();
    model.crf = Tensor::<2>::from_floats(
        [
            [0.2, 0.8, 0.4, -0.3],
            [0.6, 0.3, 0.9, 0.25],
            [0.1, 0.5, 0.2, -0.1],
        ],
        &inner,
    )
    .autodiff()
    .require_grad();

    let mut rgba = Vec::with_capacity(16 * 16 * 4);
    let mut weights = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16 {
        for x in 0..16 {
            let fx = (x as f32 + 0.5) / 16.0;
            let fy = (y as f32 + 0.5) / 16.0;
            rgba.extend_from_slice(&[0.1 + 0.7 * fx, 0.15 + 0.6 * fy, 0.2 + 0.5 * (1.0 - fx), 0.9]);
            weights.extend_from_slice(&[0.5 + fx, 0.3 + fy, 0.7 - 0.4 * fx, 0.2]);
        }
    }
    let w_t = Tensor::<3>::from_data(TensorData::new(weights, [16, 16, 4]), &inner).autodiff();

    let x_ref = Tensor::<3>::from_data(TensorData::new(rgba.clone(), [16, 16, 4]), &inner)
        .autodiff()
        .require_grad();
    let ref_rgb = model.apply_to_render_cached(x_ref.clone().slice(s![.., .., 0..3]), 0, false);
    let ref_out = Tensor::cat(vec![ref_rgb, x_ref.clone().slice(s![.., .., 3..4])], 2);
    let ref_loss = (ref_out.clone() * w_t.clone()).sum();
    let ref_grads = ref_loss.backward();
    let g_ref = x_ref
        .grad(&ref_grads)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let y_ref = ref_out
        .without_autodiff()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();

    let x_fused = Tensor::<3>::from_data(TensorData::new(rgba, [16, 16, 4]), &inner)
        .autodiff()
        .require_grad();
    let fused_out = model.apply_to_render_fused_detached(x_fused.clone(), 0);
    let fused_loss = (fused_out.clone() * w_t).sum();
    let fused_grads = fused_loss.backward();
    let g_fused = x_fused
        .grad(&fused_grads)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let y_fused = fused_out
        .without_autodiff()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();

    let max_fwd = y_ref
        .iter()
        .zip(&y_fused)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_bwd = g_ref
        .iter()
        .zip(&g_fused)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_fwd < 1e-5, "fused PPISP forward mismatch: {max_fwd}");
    assert!(max_bwd < 1e-4, "fused PPISP backward mismatch: {max_bwd}");
}

#[test]
fn eval_render_at_uses_the_requested_principal_point() {
    let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
    let cfg = PpispConfig {
        rim_falloff: true,
        ..Default::default()
    };
    let shifted = glam::vec2(8., 12.);
    let mut ref_model = PpispModel::new(2, cfg, Some((24, 32)), Some((shifted.x, shifted.y)), &device);
    ref_model.rim_knots =
        Tensor::<1>::full([RIM_KNOTS], 0.5, &device.clone().autodiff()).require_grad();
    let expected = ref_model.cached_gain(24, 32, &device);

    // Same (h, w) cached grid at a different principal point must not be reused for `shifted`.
    let mut model = PpispModel::new(2, cfg, Some((24, 32)), Some((20., 16.)), &device);
    model.rim_knots =
        Tensor::<1>::full([RIM_KNOTS], 0.5, &device.clone().autodiff()).require_grad();
    let _ = model.cached_gain(24, 32, &device);
    let white = Tensor::<3>::ones([24, 32, 3], &device);
    let eval = model.eval_render_at(white, shifted);
    assert!((eval - expected).abs().max().into_scalar::<f32>() < 1e-5);
}
