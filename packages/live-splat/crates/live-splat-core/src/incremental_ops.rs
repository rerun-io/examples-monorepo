//! Pipeline warmup, causal pose-revision re-anchoring, and PLY map I/O for [`IncrementalTrainer`].

use crate::{
    camera::FrameCamera,
    incremental::IncrementalTrainer,
    incremental_types::{PoseRevisionStats, StageAccum, View, pack_pixels},
    map::Map,
    pose_opt::PoseRefiner,
    ppisp::PpispModel,
    seeding::Seed,
};
use anyhow::{Result, ensure};
use brush_render::{
    TextureMode,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, Splats},
    render_splats,
};
use burn::tensor::{Device, Tensor, TensorData};
use glam::{Mat4, Quat, UVec2, Vec3, uvec2};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

impl IncrementalTrainer {
    /// Compile forward/backward pipelines on an isolated synthetic scene (no captured data carried over).
    pub(crate) async fn warmup(&mut self, base_cam: FrameCamera) -> Result<f64> {
        if self.pacer.is_some() {
            return Ok(0.0);
        }
        let start = Instant::now();
        let (w, h) = (base_cam.width, base_cam.height);
        let (_, _, cx, cy) = base_cam.intrinsics_xy();
        let size = uvec2(w, h);
        let gt = Tensor::from_data(
            pack_pixels(
                &vec![128u8; (w * h * 3) as usize],
                w,
                h,
                self.lens_mask.as_deref(),
            ),
            &self.device,
        );
        let level = |div: u32| {
            Tensor::from_data(
                pack_pixels(
                    &vec![128u8; ((w / div) * (h / div) * 3) as usize],
                    w / div,
                    h / div,
                    None,
                ),
                &self.device,
            )
        };
        let progressive =
            self.config.schedule.progressive_resolution || self.config.downscale_every.is_some();
        let half = ((self.config.use_pyramid || progressive) && w.min(h) >= 2).then(|| level(2));
        let quarter = (progressive && w.min(h) >= 4).then(|| level(4));
        let camera = base_cam.to_brush_camera(Vec3::ZERO, Quat::IDENTITY)?;
        self.views.push(View {
            frame_id: u32::MAX,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            frame_camera: base_cam,
            camera,
            size,
            gt,
            half,
            quarter,
            surface: Default::default(),
            depth_target: None,
        });
        let make_seed = |i: usize| {
            let angle = i as f32 * 0.618034;
            let radius = 0.05 + (i % 97) as f32 * 0.015;
            Seed {
                mean: Vec3::new(
                    angle.cos() * radius,
                    angle.sin() * radius,
                    1.5 + (i % 19) as f32 * 0.15,
                ),
                dc: Vec3::ZERO,
                log_scale: 0.02_f32.ln(),
                anchor_id: 0,
            }
        };
        let warmup_n = if self.config.schedule.relocate_every > 0 {
            self.config.max_gaussians.min(100_000)
        } else {
            self.config.max_gaussians.clamp(512, 100_000)
        };
        let mut seeded = warmup_n.min(4_096);
        Map::append(
            &mut self.map,
            (0..seeded).map(make_seed).collect(),
            self.config.sh_degree,
            &self.device,
        );
        self.step(0, false, None).await?;
        if warmup_n > 65_536 {
            let mid_n = (warmup_n / 2).max(seeded);
            if mid_n > seeded {
                Map::append(
                    &mut self.map,
                    (seeded..mid_n).map(make_seed).collect(),
                    self.config.sh_degree,
                    &self.device,
                );
                seeded = mid_n;
                self.step(0, false, None).await?;
            }
        }
        if warmup_n > seeded {
            Map::append(
                &mut self.map,
                (seeded..warmup_n).map(make_seed).collect(),
                self.config.sh_degree,
                &self.device,
            );
        }
        self.steps = 1;
        self.step(0, false, None).await?;
        self.step(0, false, None).await?;
        if self.config.use_pyramid {
            self.step(0, true, None).await?;
        }
        if self.ppisp.is_some() {
            let spatial_every = self.config.ppisp.spatial_update_every.max(1);
            let ssim_every = self
                .config
                .schedule
                .ssim_interval(
                    self.config.ssim_every,
                    u64::from(size.x) * u64::from(size.y),
                    0.0,
                )
                .max(1);
            let active_step = 40usize.div_ceil(ssim_every) * ssim_every;
            self.steps = active_step;
            self.step(0, false, None).await?;
            if ssim_every > 1 {
                self.steps = active_step + 1;
                self.step(0, false, None).await?;
            }
            let post_spatial = 160usize.div_ceil(spatial_every) * spatial_every;
            self.steps = post_spatial;
            self.step(0, false, None).await?;
            self.steps = post_spatial + 1;
            self.step(0, false, None).await?;
            if ssim_every > 1 && spatial_every > ssim_every {
                self.steps = post_spatial + ssim_every;
                self.step(0, false, None).await?;
            }
        } else {
            self.step(0, false, None).await?;
        }
        if (self.config.prune || self.config.use_morton)
            && let Some(map) = &mut self.map
        {
            let keep_budget = map.ids.len().saturating_sub(1).max(1);
            map.prune(keep_budget, self.config.use_morton, self.config.prune)
                .await?;
        }
        let (error_map, _) = render_splats(
            self.splats()?.clone(),
            &self.views[0].camera,
            (size / 4).max(UVec2::ONE),
            Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        error_map.into_data_async().await?;
        self.views.clear();
        self.map = None;
        self.steps = 0;
        self.stage_accum = StageAccum::default();
        let resolved_ppisp = self
            .config
            .ppisp
            .resolved_for(&base_cam, self.config.force_rim_falloff);
        if resolved_ppisp.any_enabled() {
            self.ppisp = Some(PpispModel::new(
                self.train_count,
                resolved_ppisp,
                Some((h as usize, w as usize)),
                Some((cx as f32, cy as f32)),
                &self.device,
            ));
        }
        if self.config.pose_opt {
            self.pose_refiner = Some(PoseRefiner::new(self.train_count, &self.device));
        }
        self.device.sync()?;
        Ok(start.elapsed().as_secs_f64())
    }

    pub(crate) async fn apply_pose_revisions(
        &mut self,
        revisions: &[(u32, Mat4)],
        reanchor: bool,
    ) -> Result<PoseRevisionStats> {
        self.device.sync()?;
        let start = Instant::now();
        let revised: HashMap<u32, Mat4> = revisions.iter().copied().collect();
        let mut deltas = HashMap::new();
        let mut revised_indices = Vec::new();
        for (index, view) in self.views.iter_mut().enumerate() {
            let Some(&new_pose) = revised.get(&view.frame_id) else {
                continue;
            };
            let old_pose = Mat4::from_rotation_translation(view.rotation, view.position);
            let (_, rotation, position) = new_pose.to_scale_rotation_translation();
            ensure!(
                position.is_finite() && rotation.is_finite(),
                "non-finite revised pose on frame {}",
                view.frame_id
            );
            let rotation = rotation.normalize();
            let clean = Mat4::from_rotation_translation(rotation, position);
            let delta = clean * old_pose.inverse();
            deltas.insert(view.frame_id, (delta, Quat::from_mat4(&delta)));
            revised_indices.push(index);
            view.position = position;
            view.rotation = rotation;
            view.camera = view.frame_camera.to_brush_camera(position, rotation)?;
            if let Some(dt) = &mut view.depth_target {
                dt.camera = Camera::new(
                    position,
                    rotation,
                    dt.camera.fov_x,
                    dt.camera.fov_y,
                    dt.camera.center_uv,
                    dt.camera.camera_model,
                );
            }
        }
        let mut gaussians_reanchored = 0;
        if reanchor
            && !deltas.is_empty()
            && let Some(map) = self.map.as_mut()
        {
            self.occupancy = None;
            let param = &mut map.splats.transforms;
            let mut data = param.val().into_data_async().await?.try_into_vec::<f32>()?;
            for (row, id) in data.as_chunks_mut::<10>().0.iter_mut().zip(&map.ids) {
                let Some(&(delta, r)) = deltas.get(id) else {
                    continue;
                };
                let mean = delta.transform_point3(Vec3::from_slice(row));
                let q = (r * Quat::from_xyzw(row[4], row[5], row[6], row[3])).normalize();
                row[..3].copy_from_slice(&mean.to_array());
                row[3..7].copy_from_slice(&[q.w, q.x, q.y, q.z]);
                gaussians_reanchored += 1;
            }
            let data = TensorData::new(data, [map.ids.len(), 10]);
            *param = param
                .clone()
                .map(|_| Tensor::from_data(data, &self.device))
                .set_require_grad(true);
        }
        if let Some(refiner) = &mut self.pose_refiner {
            refiner.reset_views(&revised_indices);
        }
        self.device.sync()?;
        Ok(PoseRevisionStats {
            frames_revised: revised_indices.len(),
            gaussians_reanchored,
            apply_ms: start.elapsed().as_secs_f64() * 1000.,
        })
    }
}

pub async fn save_map(path: &Path, splats: Splats) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = brush_serde::splat_to_ply(splats, None).await?;
    std::fs::write(path, bytes)?;
    Ok(())
}

pub async fn load_map(path: &Path, device: &Device) -> Result<Splats> {
    let msg =
        brush_serde::import::load_splat_from_ply(tokio::fs::File::open(path).await?, None).await?;
    ensure!(msg.data.num_splats() > 0, "empty map");
    Ok(msg.data.into_splats(device, SplatRenderMode::Default))
}
