use glam::{Quat, UVec2, Vec3};
use k1_splat_core::{camera::*, dataset::*};

fn calibration(kind: CameraModelKind) -> DatasetManifest {
    use CameraModelKind::*;
    let (width, height, fx, fy, cx, cy, dist) = match kind {
        Kb4 => (
            512,
            512,
            190.97847,
            190.97331,
            254.9317,
            256.8974,
            vec![0.0034823895, 0.0007150348, -0.0020532361, 0.0002029367],
        ),
        Rt8 => (
            1280,
            1088,
            657.61861421,
            657.63771213,
            621.08818933,
            558.18166768,
            vec![
                3.8564833,
                1.4918849,
                -0.00021969,
                -0.00016307,
                0.03016509,
                4.21940139,
                2.76145293,
                0.26377124,
            ],
        ),
        Pinhole => (512, 512, 180., 180., 256., 256., vec![]),
    };
    DatasetManifest {
        dataset: "synthetic".into(),
        camera_model: kind,
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        dist,
        hfov_deg: None,
        baseline_m: 0.,
        depth_camera: None,
        depth_source: String::new(),
        pose_source: String::new(),
        num_train: 0,
        num_holdout: 0,
        frames: vec![],
    }
}

#[test]
fn intrinsics_and_rays_round_trip() {
    for kind in [
        CameraModelKind::Pinhole,
        CameraModelKind::Kb4,
        CameraModelKind::Rt8,
    ] {
        let m = calibration(kind);
        let cam = build_brush_camera(&m, Vec3::ZERO, Quat::IDENTITY);
        let size = UVec2::new(m.width, m.height);
        let f = cam.focal(size).as_dvec2();
        let err = f - glam::dvec2(m.fx, m.fy);
        println!(
            "{kind:?} focal error {err}, HFOV {:.8}",
            cam.fov_x.to_degrees()
        );
        assert!(err.abs().max_element() < 1e-3);
        assert!((cam.center(size).as_dvec2() - glam::dvec2(m.cx, m.cy)).length() < 1e-3);
        for (u, v) in [(m.cx, m.cy), (1., m.cy), (m.cx, m.height as f64 - 1.)] {
            let ray = unproject_pixel(cam.camera_model, m.fx, m.fy, m.cx, m.cy, u, v).unwrap();
            let uv = project_point(cam.camera_model, m.fx, m.fy, m.cx, m.cy, ray).unwrap();
            assert!(uv.distance(glam::dvec2(u, v)) < 1e-7);
        }
    }
}

#[test]
fn depth_alignment_samples_native_color_and_world_pose() {
    let identity = glam::DMat4::IDENTITY.to_cols_array();
    for kind in [
        CameraModelKind::Pinhole,
        CameraModelKind::Kb4,
        CameraModelKind::Rt8,
    ] {
        let mut m = calibration(kind);
        let mut pose = identity;
        pose[7] = 3.;
        let mut frame = LoadedFrame {
            record: FrameRecord {
                frame_id: 0,
                seq_index: 0,
                timestamp_ns: 0,
                split: FrameSplit::Holdout,
                image_path: String::new(),
                depth_path: String::new(),
                htp_depth_path: None,
                world_t_cam: pose,
                pose_source: String::new(),
            },
            width: m.width,
            height: m.height,
            rgb: vec![0; (m.width * m.height * 3) as usize],
            depth_width: m.width,
            depth_height: m.height,
            depth_m: vec![0.; (m.width * m.height) as usize],
            position: 3. * Vec3::Y,
            rotation: Quat::IDENTITY,
        };
        let i = (m.cy.round() as usize) * m.width as usize + m.cx.round() as usize;
        frame.rgb[3 * i..3 * i + 3].copy_from_slice(&[22, 67, 181]);
        frame.depth_m[i] = 2.;
        let points = backproject_depth_to_world(&frame, &m).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].rgb, [22, 67, 181]);
        assert_eq!(points[0].position.z, 2.);
        let mut extrinsics = identity;
        extrinsics[3] = -1.;
        m.depth_camera = Some(DepthCameraSpec {
            width: 5,
            height: 1,
            fx: 2.,
            fy: 2.,
            cx: 0.,
            cy: 0.,
            camera_model: CameraModelKind::Pinhole,
            cam_T_depth_cam: extrinsics,
        });
        frame.depth_width = 5;
        frame.depth_height = 1;
        frame.depth_m = vec![0., 2., f32::NAN, -1., 0.01];
        let points = backproject_depth_to_world(&frame, &m).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].rgb, [22, 67, 181]);
        assert_eq!(points[0].position, Vec3::new(0., 3., 2.));
        // At Z=2 the next depth column maps to (1,0,2) in the RGB frame.
        // These OpenCV pixels distinguish the native lens from a pinhole.
        let (u, v) = match kind {
            CameraModelKind::Pinhole => (346, 256),
            CameraModelKind::Kb4 => (344, 257),
            CameraModelKind::Rt8 => (924, 558),
        };
        let j = 3 * (v * m.width as usize + u);
        frame.rgb[j..j + 3].copy_from_slice(&[44, 88, 132]);
        frame.depth_m[2] = 2.;
        let points = backproject_depth_to_world(&frame, &m).unwrap();
        assert_eq!(points.len(), 2);
        assert_eq!(points[1].position, Vec3::new(1., 3., 2.));
        assert_eq!(points[1].rgb, [44, 88, 132]);
    }
}

#[test]
fn calibrated_sensor_and_circular_coverage() {
    for (kind, native, rect) in [
        (CameraModelKind::Kb4, 153.8, 109.8),
        (CameraModelKind::Rt8, 113.2, 104.6),
    ] {
        let m = calibration(kind);
        let mut pin = m.clone();
        pin.camera_model = CameraModelKind::Pinhole;
        pin.dist.clear();
        pin.fx = 0.5 * m.width as f64 / (0.5 * f64::to_radians(rect)).tan();
        pin.fy = pin.fx;
        pin.cx = (m.width as f64 - 1.) / 2.;
        pin.cy = (m.height as f64 - 1.) / 2.;
        assert!((compute_fov_coverage_deg(&pin).unwrap().0 - rect).abs() < 1e-9);
        println!(
            "{kind:?} axis spans (degrees) {:?}",
            compute_fov_coverage_deg(&m).unwrap()
        );
        let stats = compare_fov_coverage(&m, &pin);
        let (a, b) = ((pin.cx + 0.5) / pin.fx, (pin.cy + 0.5) / pin.fy);
        let exact = 4. * (a * b / (1. + a * a + b * b).sqrt()).atan();
        assert!((stats.rectified_sr - exact).abs() < 1e-9);
        assert!(stats.solid_angle_ratio() > 1.);
        println!(
            "{kind:?}: {:?}, sensor ratio {:.9}, pixel ratio {:.9}, circular {native}/{rect} ratio {:.9}",
            stats,
            stats.solid_angle_ratio(),
            stats.pixel_ratio(),
            circular_solid_angle(native) / circular_solid_angle(rect)
        );
    }
}

use brush_render::{Splats, bwd::render_splats, gaussian_splats::SplatRenderMode};
use burn::{
    Tensor,
    backend::wgpu::{WgpuDevice, graphics::Vulkan, init_setup},
    prelude::Module,
    tensor::Device,
};

fn gpu() -> Device {
    static INIT: std::sync::Once = std::sync::Once::new();
    let gpu = WgpuDevice::default();
    INIT.call_once(|| {
        let setup = init_setup::<Vulkan>(&gpu, Default::default());
        let info = setup.adapter.get_info();
        println!("GPU {} {:?}", info.name, info.backend);
        assert_ne!(info.device_type, wgpu::DeviceType::Cpu);
    });
    gpu.into()
}

fn scene(params: &[[f32; 7]], device: &Device) -> Splats {
    let n = params.len();
    Splats::from_raw(
        params.iter().flat_map(|p| p[..3].iter().copied()).collect(),
        [1., 0., 0., 0.].repeat(n),
        params
            .iter()
            .flat_map(|p| p[3..6].iter().copied())
            .collect(),
        vec![0.; n * 3],
        params.iter().map(|p| p[6]).collect(),
        SplatRenderMode::Default,
        device,
    )
    .train()
}

#[tokio::test]
async fn brush_projection_and_backward() {
    let device = gpu();
    for kind in [
        CameraModelKind::Pinhole,
        CameraModelKind::Kb4,
        CameraModelKind::Rt8,
    ] {
        let m = calibration(kind);
        let cam = build_brush_camera(&m, Vec3::ZERO, Quat::IDENTITY);
        let size = UVec2::new(m.width, m.height);
        let mut params = vec![];
        let mut expected = vec![];
        for i in 0..5 {
            for j in 0..5 {
                let u = 7.2 + (m.width as f64 - 14.4) * i as f64 / 4.;
                let v = 7.7 + (m.height as f64 - 15.4) * j as f64 / 4.;
                let p = unproject_pixel(cam.camera_model, m.fx, m.fy, m.cx, m.cy, u, v)
                    .unwrap()
                    .as_vec3()
                    * 3.;
                let s = (2.5 / m.fx as f32).ln();
                params.push([p.x, p.y, p.z, s, s, s, 0.3]);
                expected.push(
                    project_point(cam.camera_model, m.fx, m.fy, m.cx, m.cy, p.as_dvec3()).unwrap(),
                );
            }
        }
        let raw = render_splats(scene(&params, &device), &cam, size, Vec3::ZERO).await;
        println!(
            "{kind:?} native {}x{} visible {}/25",
            size.x, size.y, raw.num_visible
        );
        // Diagnose the exact legacy diagonal cull. Check every native pixel
        // location again with a guard band on builds missing the two patches.
        let (cam, size, top, out) = if kind == CameraModelKind::Rt8 && raw.num_visible != 25 {
            let limit = 0.525 * cam.fov_x.hypot(cam.fov_y);
            let visible = raw.visible.into_data();
            let flags = visible.as_slice::<f32>().unwrap();
            assert_eq!(flags.len(), params.len());
            assert_eq!(raw.num_visible, 23);
            for (p, flag) in params.iter().zip(flags) {
                assert_eq!(*flag > 0., (p[2] as f64 / 3.).acos() <= limit);
            }
            let (padded, viewport, top) = k1_rt8_guard_band(cam, size);
            assert!(padded.focal(viewport).distance(cam.focal(size)) < 1e-3);
            println!("RT8 legacy Brush guard band {top} rows per side");
            let full = render_splats(scene(&params, &device), &padded, viewport, Vec3::ZERO).await;
            (padded, viewport, top as usize, full)
        } else {
            (cam, size, 0, raw)
        };
        assert_eq!(out.num_visible, 25, "{kind:?}");
        let data = out
            .img
            .slice([top..top + m.height as usize, 0..m.width as usize, 0..4])
            .into_data();
        let rgba = data.as_slice::<f32>().unwrap();
        let mut max_px = 0_f64;
        for uv in expected {
            let mut centroid = glam::DVec2::ZERO;
            let mut mass = 0.;
            for y in uv.y as usize - 7..=uv.y as usize + 7 {
                for x in uv.x as usize - 7..=uv.x as usize + 7 {
                    let a = rgba[4 * (y * m.width as usize + x) + 3] as f64;
                    centroid += glam::dvec2(x as f64 + 0.5, y as f64 + 0.5) * a;
                    mass += a;
                }
            }
            let error = (centroid / mass).distance(uv);
            assert!(error < 1., "{kind:?} at {uv}: error {error}");
            max_px = max_px.max(error);
        }
        println!("{kind:?} max centroid error {max_px:.9} px");

        // Sample the sloping flank, away from the discontinuous alpha cutoff.
        let corner = unproject_pixel(
            cam.camera_model,
            m.fx,
            m.fy,
            m.cx,
            m.cy,
            m.width as f64 - 8.8,
            9.7,
        )
        .unwrap()
            * 3.;
        for (region, p) in [
            ("interior", glam::dvec3(1.26, 0.83, 2.)),
            ("corner", corner),
        ] {
            let uv = project_point(cam.camera_model, m.fx, m.fy, m.cx, m.cy, p).unwrap();
            let (x, y) = (uv.x as usize + 2, uv.y as usize + 1 + top);
            let s = (6. / m.fx as f32).ln();
            let base = [
                p.x as f32,
                p.y as f32,
                p.z as f32,
                s,
                s - 0.15,
                s + 0.2,
                0.3,
            ];
            let probe = |img: Tensor<3>| img.slice([y..y + 1, x..x + 1, 0..1]).sum();
            let splats = scene(&[base], &device);
            let img = render_splats(splats.clone(), &cam, size, Vec3::ZERO)
                .await
                .img;
            let grads = probe(img).backward();
            let t = splats.transforms.val().grad(&grads).unwrap().into_data();
            let t = t.as_slice::<f32>().unwrap();
            let op = splats
                .raw_opacities
                .val()
                .grad(&grads)
                .unwrap()
                .into_scalar::<f32>();
            let mut errors = [0_f32; 3];
            for (i, g) in [t[0], t[1], t[2], t[7], t[8], t[9], op]
                .into_iter()
                .enumerate()
            {
                let h = if i < 3 { 0.15 / m.fx as f32 } else { 0.005 };
                let mut values = [0.; 2];
                for (index, delta) in [-h, h].into_iter().enumerate() {
                    let mut trial = base;
                    trial[i] += delta;
                    values[index] = probe(
                        render_splats(scene(&[trial], &device), &cam, size, Vec3::ZERO)
                            .await
                            .img,
                    )
                    .into_scalar::<f32>();
                }
                let fd = (values[1] - values[0]) / (2. * h);
                let relative = (fd - g).abs() / fd.abs().max(g.abs());
                assert!(
                    g.is_finite() && g != 0. && relative < 0.03,
                    "{kind:?} component {i}: grad={g} fd={fd} rel={relative}"
                );
                errors[i / 3] = errors[i / 3].max(relative);
            }
            println!(
                "{kind:?} {region} max relative error [means, log scales, raw opacity] {errors:?}"
            );
        }
    }
}

use burn::backend::{Autodiff, Wgpu};
use k1_splat_core::photometric::PhotometricModel;

#[test]
fn synthetic_vignette_and_affine_recovery() {
    const N: usize = 20;
    let device = gpu();
    let mut model = PhotometricModel::<Autodiff<Wgpu>>::new(2, &device);
    let image = |rgb: [f32; 3], a: f32, b: f32| {
        let mut data = Vec::new();
        for y in 0..N {
            for x in 0..N {
                let dx = (x as f32 + 0.5 - 10.) / 200_f32.sqrt() - 0.08;
                let dy = (y as f32 + 0.5 - 10.) / 200_f32.sqrt() + 0.06;
                let s = dx * dx + dy * dy;
                data.extend(
                    rgb.map(|c| (a.exp() * (1. - 0.25 * s + 0.05 * s * s) * c + b).clamp(0., 1.)),
                );
            }
        }
        Tensor::<3>::from_data(burn::tensor::TensorData::new(data, [N, N, 3]), &device)
    };
    let flat = |rgb: [f32; 3]| {
        Tensor::<1>::from_floats(rgb, &device)
            .reshape([1, 1, 3])
            .repeat_dim(0, N)
            .repeat_dim(1, N)
    };
    let rgb = [0.05, 0.41, 0.83];
    let input = flat(rgb).autodiff();
    // Opposite shifts make the true mean log exposure and offset both zero.
    let targets = [
        image(rgb, 0.15, -0.03).autodiff(),
        image(rgb, -0.15, 0.03).autodiff(),
    ];
    for step in 0..220 {
        let mut loss = model.regularization_loss();
        for (i, target) in targets.iter().enumerate() {
            loss = loss
                + (model.apply_to_render(input.clone(), i) - target.clone())
                    .square()
                    .mean();
        }
        model.step_optimizer(&mut loss.backward(), if step < 150 { 0.025 } else { 0.003 });
    }
    let params = model.parameters().into_data();
    let values = params.as_slice::<f32>().unwrap();
    println!("photometric [v1,v2,v3,vx,vy,a0,a1,b0,b1] {values:?}");
    for (&value, expected) in values
        .iter()
        .zip([-0.25, 0.05, 0., 0.08, -0.06, 0.15, -0.15, -0.03, 0.03])
    {
        assert!((value - expected).abs() < 0.001);
    }
    let holdout = (FrameSplit::Holdout, [0.2, 0.53, 0.74]);
    assert_eq!(holdout.0, FrameSplit::Holdout);
    let error = (model.eval_render_aligned(flat(holdout.1)) - image(holdout.1, 0., 0.))
        .abs()
        .max()
        .into_scalar::<f32>();
    println!("holdout max channel error {error}");
    assert!(error < 0.0001);
}

#[test]
fn sensor_mask_excludes_folded_corners() {
    let mut m = calibration(CameraModelKind::Kb4);
    m.width = 9;
    m.height = 9;
    m.cx = 4.;
    m.cy = 4.;
    m.fx = 13.;
    m.fy = 13.;
    m.dist = vec![-1., 0., 0., 0.];
    let mask = compute_valid_fisheye_mask(&m);
    assert_eq!(mask.len(), 81);
    assert!(mask[40] && mask[4]);
    assert!(!mask[0] && !mask[80]);
}
