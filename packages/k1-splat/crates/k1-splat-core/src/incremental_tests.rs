use super::*;
use crate::map::{Map, Slots};
use burn::optim::{AdamConfig, Optimizer};

#[test]
fn anchors_span_batch() {
    let positions = [Vec3::ZERO, Vec3::X, Vec3::X * 5., Vec3::X * 9.];
    assert_eq!(anchors(&positions, 3), [0, 3, 2]);
    assert_eq!(anchors(&positions[..1], 4), [0]);
}

#[test]
fn short_live_replay_spans_the_trajectory() {
    // At 15 Hz there may be only a handful of idle steps between arrivals.
    for start in [0, 37, 110, 1500] {
        let mut quarters = [false; 4];
        for step in start..start + 8 {
            let index = live_replay_index(step, 120);
            quarters[index / 30] = true;
        }
        assert_eq!(quarters, [true; 4]);
    }
}

#[test]
fn preset_defaults() {
    use crate::fast_train::FastTrainPreset::*;
    for (preset, degree, density, pyramid, morton) in [
        (Quality, 3, 1., false, false),
        (Balanced, 1, 0.5, true, true),
        (Ultrafast, 0, 0.25, true, true),
        (K1Mobile, 0, 0.25, true, true),
    ] {
        let cfg = IncrementalConfig::for_preset(Some(preset));
        assert_eq!(cfg.preset, Some(preset));
        assert_eq!(
            (cfg.sh_degree, cfg.pixel_density, cfg.ssim_weight),
            (degree, density, 0.2)
        );
        assert_eq!((cfg.use_pyramid, cfg.use_morton), (pyramid, morton));
    }
}

#[tokio::test]
async fn morton_keeps_splats_moments_and_anchors_aligned() {
    fn slots<const D: usize>(value: Tensor<D>) -> Slots<D> {
        let adam = AdamConfig::new().build();
        Slots(adam.step(0., value.clone(), value, None).1)
    }
    fn rows<const D: usize>(value: Tensor<D>, slots: &Slots<D>) -> [Vec<f32>; 3] {
        let m = &slots.0.as_ref().unwrap().momentum;
        [value, m.moment_1.clone(), m.moment_2.clone()]
            .map(|t| t.into_data().try_into_vec::<f32>().unwrap())
    }
    let device = burn::backend::wgpu::WgpuDevice::default().into();
    let seeds = [3, 1, 2].map(|id| Seed {
        mean: Vec3::X * id as f32,
        dc: Vec3::splat(id as f32 * 0.1),
        log_scale: -(id as f32),
        anchor_id: id,
    });
    let mut map = None;
    Map::append(&mut map, seeds.into(), 0, 1, &device);
    let mut map = map.unwrap();
    map.splats.raw_opacities = map
        .splats
        .raw_opacities
        .map(|_| Tensor::from_floats([0.3, 0.1, 0.2], &device));
    map.transforms = slots(map.splats.transforms.val());
    map.sh = slots(map.splats.sh_coeffs.val());
    map.opacity = slots(map.splats.raw_opacities.val());
    let snapshot = |m: &Map| {
        [
            rows(m.splats.transforms.val(), &m.transforms),
            rows(m.splats.sh_coeffs.val(), &m.sh),
            rows(m.splats.raw_opacities.val(), &m.opacity),
        ]
    };
    let before = snapshot(&map);
    map.prune(3, true, true, None).await.unwrap();
    assert_eq!(map.ids, [1, 2, 3]);
    for (mut expected, actual) in before
        .into_iter()
        .flatten()
        .zip(snapshot(&map).into_iter().flatten())
    {
        let width = expected.len() / 3;
        expected.rotate_left(width);
        assert_eq!(expected, actual);
    }
}

#[test]
fn targets_record_only_the_first_crossing() {
    let mut targets = targets(&[30., 32.]);
    for (step, psnr) in [(100, 29.), (200, 30.), (300, 31.)] {
        record_targets(&mut targets, step, step as f64 / 100., psnr);
    }
    assert_eq!(targets[0].step, Some(200));
    assert_eq!(targets[0].train_elapsed_s, Some(2.));
    assert!(targets[0].reached);
    assert!(!targets[1].reached);
    assert_eq!(targets[1].step, None);
}

mod revision_tests {
    use super::*;

    fn scene() -> (DatasetManifest, IncrementalTrainer) {
        let m: DatasetManifest = serde_json::from_value(serde_json::json!({
            "dataset":"synthetic","camera_model":"pinhole","width":64,"height":64,
            "fx":52,"fy":52,"cx":32,"cy":32,"baseline_m":0.1,
            "depth_source":"","pose_source":"","num_train":0,"num_holdout":0,"frames":[]
        }))
        .unwrap();
        let device: Device = burn::backend::wgpu::WgpuDevice::default().into();
        let mut t = IncrementalTrainer::new(IncrementalConfig::default(), device.clone()).unwrap();
        t.views.push(View {
            frame_id: 7,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            camera: build_brush_camera(&m, Vec3::ZERO, Quat::IDENTITY),
            size: uvec2(64, 64),
            gt: Tensor::full([64, 64], -16777216, &device),
            half: None,
            inv_depth: None,
        });
        let splats = Splats::from_raw(
            vec![0.12, -0.1, 2.],
            vec![0.8, 0., 0., 0.6],
            vec![-1.8, -3., -2.3],
            vec![0.4, -0.2, 0.1],
            vec![1.],
            SplatRenderMode::Default,
            &device,
        );
        t.map = Some(Map {
            splats,
            ids: vec![7],
            born_batch: vec![0],
            transforms: Slots::default(),
            sh: Slots::default(),
            opacity: Slots::default(),
        });
        (m, t)
    }

    async fn revise(m: &DatasetManifest, t: &mut IncrementalTrainer) {
        let mut run = Run::new(m, Path::new("."));
        let q = Quat::from_rotation_y(0.41) * Quat::from_rotation_x(-0.32);
        let stats = t
            .apply_pose_revisions(
                m,
                &[
                    (7, Vec3::new(0.4, 0.1, -0.2), q),
                    (42, Vec3::ZERO, Quat::IDENTITY),
                ],
                true,
                0,
                &mut run,
            )
            .await
            .unwrap();
        assert_eq!((stats.frames_revised, stats.gaussians_reanchored), (1, 1));
    }

    #[tokio::test]
    async fn rigid_revision_preserves_render() {
        async fn pixels(t: &IncrementalTrainer) -> Vec<f32> {
            let v = &t.views[0];
            let (img, _) = render_splats(
                t.splats().unwrap().clone(),
                &v.camera,
                v.size,
                Vec3::ZERO,
                None,
                TextureMode::Float,
            )
            .await;
            img.into_data_async().await.unwrap().try_into_vec().unwrap()
        }
        let (m, mut t) = scene();
        let a = pixels(&t).await;
        assert!(a.iter().any(|&v| v > 0.2));
        revise(&m, &mut t).await;
        let b = pixels(&t).await;
        assert_eq!(a.len(), b.len());
        let mut max_diff = 0f32;
        for (x, y) in a.into_iter().zip(b) {
            assert!(x.is_finite() && y.is_finite());
            max_diff = max_diff.max((x - y).abs());
        }
        println!("max_abs_pixel_diff={max_diff}");
        assert!(max_diff < 1e-4, "{max_diff}");
    }

    #[tokio::test]
    async fn revision_keeps_adam_moments() {
        fn moments<const D: usize>(slots: &Slots<D>, param: &Param<Tensor<D>>) -> [Vec<f32>; 2] {
            let m = &slots.0.as_ref().unwrap().momentum;
            [m.moment_1.clone(), m.moment_2.clone()].map(|x| {
                assert_eq!(x.dims(), param.val().dims());
                let data = x.into_data().try_into_vec::<f32>().unwrap();
                assert!(data.iter().all(|v| v.is_finite()));
                data
            })
        }
        let (m, mut t) = scene();
        t.step(0, false, None).await.unwrap();
        let snapshot = |map: &Map| {
            [
                moments(&map.transforms, &map.splats.transforms),
                moments(&map.sh, &map.splats.sh_coeffs),
                moments(&map.opacity, &map.splats.raw_opacities),
            ]
        };
        let before = snapshot(t.map.as_ref().unwrap());
        revise(&m, &mut t).await;
        assert_eq!(before, snapshot(t.map.as_ref().unwrap()));
        t.step(0, false, None).await.unwrap();
    }
}
