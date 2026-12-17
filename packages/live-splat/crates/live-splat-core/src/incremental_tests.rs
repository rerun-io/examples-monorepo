use super::*;
use crate::fast_train::FastTrainPreset;

#[test]
fn anchors_span_batch() {
    let points: Vec<_> = (0..8).map(|i| Vec3::new(i as f32, 0., 0.)).collect();
    assert_eq!(anchors(&points, 4), vec![0, 7, 4, 2]);
}

#[test]
fn live_replay_covers_trajectory_quarters() {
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
    let balanced = IncrementalConfig::for_preset(Some(FastTrainPreset::Balanced));
    assert_eq!(
        (
            balanced.sh_degree,
            balanced.pixel_density,
            balanced.use_morton,
            balanced.use_pyramid
        ),
        (1, 0.5, true, true)
    );
    let mobile = IncrementalConfig::for_preset(Some(FastTrainPreset::Mobile));
    assert_eq!(
        (
            mobile.sh_degree,
            mobile.pixel_density,
            mobile.use_morton,
            mobile.use_pyramid
        ),
        (0, 0.25, true, true)
    );
}

#[test]
fn targets_record_only_the_first_crossing() {
    let mut progress = Progress {
        time_to_target_psnr: targets(&[20.0, 25.0]),
        ..Default::default()
    };
    let eval = |psnr| crate::metrics::Evaluation {
        mean_psnr_db: psnr,
        mean_ssim: 0.8,
        mean_lpips: None,
        frames: vec![],
    };
    progress.record(10, 1.0, 100, &eval(21.0));
    progress.record(20, 2.0, 200, &eval(26.0));
    assert_eq!(progress.time_to_target_psnr[0].step, Some(10));
    assert_eq!(progress.time_to_target_psnr[1].step, Some(20));
}
#[tokio::test]
async fn offline_multicam_improves_tilted_plane() -> Result<()> {
    use crate::{
        frame::{DepthObservation, NormalObservation},
        map::MeshSeed,
        ppisp::PpispConfig,
        surface::{SurfaceLossConfig, render_surface},
    };
    use burn::backend::wgpu::WgpuDevice;
    use glam::Quat;
    let dev = Device::from(WgpuDevice::default());
    let normal = Vec3::new(0.2, 0., 1.).normalize();
    let mut frames = Vec::new();
    for (w, h, tx) in [(32, 24, 0.), (48, 32, 0.04)] {
        let camera = FrameCamera::pinhole(w, h, w as f64, w as f64, w as f64 / 2., h as f64 / 2.)?;
        let depth_m = (0..w * h)
            .map(|i| {
                let x = ((i % w) as f32 + 0.5) / w as f32 - 0.5;
                (2. - 0.2 * tx) / (1. + 0.2 * x)
            })
            .collect();
        frames.push(PosedFrame {
            frame_id: frames.len() as u32,
            seq_index: frames.len(),
            timestamp_ns: 0,
            split: FrameSplit::Train,
            rgb: vec![50; (w * h * 3) as usize],
            camera,
            source_camera: None,
            position: Vec3::X * tx,
            rotation: Quat::IDENTITY,
            depth: Some(DepthObservation {
                depth_m,
                camera,
                rgb_t_depth: Mat4::IDENTITY,
                confidence: None,
                min_confidence: 0,
                min_depth_m: 0.,
                max_depth_m: 5.,
            }),
            normal: Some(NormalObservation {
                width: w / 2,
                height: h / 2,
                normal_f32: vec![normal.to_array(); (w * h / 4) as usize],
            }),
            sparse_points: None,
            pose_source: "synthetic".into(),
        });
    }
    let mesh = MeshSeed {
        positions: vec![Vec3::Z * 2.05],
        colors: vec![[180; 3]],
        scales: Some(vec![Vec3::new(1., 1., 0.05)]),
        ..Default::default()
    };
    let errors = async |splats: &Splats| -> Result<(f32, f32)> {
        let mut dz = 0.;
        let mut dn = 0.;
        for f in &frames {
            let camera = f.camera.to_brush_camera(f.position, f.rotation)?;
            let surface = render_surface(&splats.clone().train(), &camera, f.camera.size()).await;
            let depths = surface
                .depth_hw1
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?;
            let normals = surface
                .direct_normal_hw3
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?;
            for ((z, t), n) in depths
                .iter()
                .zip(&f.depth.as_ref().unwrap().depth_m)
                .zip(normals.as_chunks::<3>().0)
            {
                dz += (z - t).abs();
                dn += 1. - Vec3::from_slice(n).dot(normal);
            }
        }
        let count = frames.iter().map(|f| f.width() * f.height()).sum::<u32>() as f32;
        Ok((dz / count, dn / count))
    };
    let initial = Map::from_mesh_seeds(
        mesh.positions.clone(),
        mesh.colors.clone(),
        mesh.scales.clone(),
        0,
        &dev,
    )?;
    let before = errors(initial.splats()).await?;
    let cfg = IncrementalConfig {
        sh_degree: 0,
        ssim_weight: 0.,
        surface_loss_every: 2,
        downscale_every: Some(12),
        surface_loss: Some(SurfaceLossConfig {
            start_step: 0,
            ramp_steps: 1,
            ..Default::default()
        }),
        ppisp: PpispConfig {
            exposure: true,
            vignette: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = IncrementalTrainer::new(cfg, dev)?
        .train_offline(&frames, Some(mesh), 96)
        .await?;
    assert_eq!(result.stats.train_steps, 96);
    assert!(result.ppisp.is_some());
    let after = errors(&result.splats).await?;
    eprintln!("plane (depth MAE, normal cosine error) {before:?} -> {after:?}");
    assert!(after.0 < before.0 * 0.6 && after.1 < before.1 * 0.6);
    Ok(())
}

#[test]
fn progressive_resolution_overrides_legacy_prep() {
    let mut cfg = IncrementalConfig::default();
    assert_eq!(cfg.downscale_factor(0), 1);
    cfg.downscale_every = Some(3000);
    assert_eq!(
        [0, 2999, 3000, 5999, 6000].map(|i| cfg.downscale_factor(i)),
        [4, 4, 2, 2, 1]
    );
}

#[tokio::test]
async fn offline_depth_seed_needs_no_surface_observations() -> Result<()> {
    use crate::frame::DepthObservation;
    use burn::backend::wgpu::WgpuDevice;
    let camera = FrameCamera::pinhole(16, 16, 16., 16., 8., 8.)?;
    let frame = PosedFrame {
        frame_id: 1,
        seq_index: 0,
        timestamp_ns: 0,
        split: FrameSplit::Train,
        rgb: vec![128; 16 * 16 * 3],
        camera,
        source_camera: None,
        position: Vec3::ZERO,
        rotation: glam::Quat::IDENTITY,
        depth: Some(DepthObservation {
            depth_m: vec![2.; 16 * 16],
            camera,
            rgb_t_depth: Mat4::IDENTITY,
            confidence: None,
            min_confidence: 0,
            min_depth_m: 0.,
            max_depth_m: 5.,
        }),
        normal: None,
        sparse_points: None,
        pose_source: "synthetic".into(),
    };
    let config = IncrementalConfig {
        max_gaussians: 32,
        ssim_weight: 0.,
        ..Default::default()
    };
    let output = IncrementalTrainer::new(config, WgpuDevice::default().into())?
        .train_offline(&[frame], None, 2)
        .await?;
    assert_eq!(output.stats.final_gaussians, 32);
    assert_eq!(output.stats.train_steps, 2);
    Ok(())
}

#[tokio::test]
async fn progressive_training_runs_through_all_levels() -> Result<()> {
    let device = Device::from(burn::backend::wgpu::WgpuDevice::default());
    let source = FrameSource::from_frames(vec![PosedFrame {
        camera: FrameCamera::pinhole(64, 64, 45., 45., 32., 32.)?,
        source_camera: None,
        position: Vec3::ZERO,
        rotation: glam::Quat::IDENTITY,
        frame_id: 0,
        seq_index: 0,
        timestamp_ns: 0,
        split: FrameSplit::Train,
        depth: None,
        normal: None,
        sparse_points: Some(vec![Vec3::new(0., 0., 1.), Vec3::new(0.3, 0., 1.)]),
        rgb: vec![150; 64 * 64 * 3],
        pose_source: String::new(),
    }])?;
    let cfg = IncrementalConfig {
        schedule: crate::fast_schedule::FastSchedule {
            packed_adam: true,
            relocate_every: 2,
            flush_every: 4,
            short_loss: true,
            progressive_resolution: true,
            progressive_sh: true,
            ..Default::default()
        },
        sh_degree: 3,
        max_steps: Some(6),
        max_gaussians: 16,
        pixel_density: 0.25,
        ..Default::default()
    };
    let out =
        Box::pin(IncrementalTrainer::new(cfg, device)?.train(source, &[], None, None)).await?;
    assert_eq!(out.stats.train_steps, 6);
    assert_eq!(out.splats.sh_degree(), 3);
    let sh = out
        .splats
        .sh_coeffs
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    assert!(sh.iter().all(|v| v.is_finite()));
    assert!(
        sh.as_chunks::<48>()
            .0
            .iter()
            .any(|row| row[27..].iter().any(|v| *v != 0.))
    );
    Ok(())
}
