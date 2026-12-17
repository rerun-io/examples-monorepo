//! Local dataforge layers. Registration belongs to the caller.
mod gpu;
mod grid;
mod ingest;
pub use gpu::{PackedPixels, PlaneRenderer};
pub use grid::*;
pub use ingest::{
    MeshSeed, TrainingData, load_bundle, load_bundle_for_training, load_posed_frames,
    scene_scale_from_cameras,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
pub mod metrics;
#[cfg(test)]
mod tests;
use crate::{
    rerun_log::{log_raw_entity, log_sog_entity},
    sog::Scene,
};
use anyhow::{Context, Result, ensure};
use brush_serde::SplatData;
use rerun::{RecordingStream, RecordingStreamBuilder};
use std::path::Path;

const SPLATS: &str = "world/pred/gauss_surf/splats";

struct Layer<'a> {
    rec: RecordingStream,
    temp: tempfile::TempPath,
    path: &'a Path,
}

impl<'a> Layer<'a> {
    fn new(path: &'a Path, video_id: &str) -> Result<Self> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let temp = tempfile::Builder::new()
            .suffix(".rrd")
            .tempfile_in(parent)?
            .into_temp_path();
        let rec = RecordingStreamBuilder::new("dataforge")
            .recording_id(video_id.to_owned())
            .send_properties(false)
            .save(&temp)?;
        ensure!(rec.is_enabled(), "Rerun recording disabled");
        Ok(Self { rec, temp, path })
    }
    fn finish(self) -> Result<()> {
        self.rec.flush_blocking()?;
        drop(self.rec);
        self.temp.persist(self.path)?;
        Ok(())
    }
}

pub fn write_splat_layer(
    path: &Path,
    video_id: &str,
    data: &SplatData,
    raw: bool,
) -> Result<usize> {
    let scene = Scene::new(data)?;
    let threshold = -254_f32.ln();
    let filtered;
    let scene = if scene.logits.iter().any(|&x| x < threshold) {
        let rows = (0..scene.num_splats()).filter(|&i| scene.logits[i] >= threshold);
        filtered = SplatData {
            means: rows.clone().flat_map(|i| scene.means[i]).collect(),
            rotations: Some(rows.clone().flat_map(|i| scene.rotations[i]).collect()),
            log_scales: Some(rows.clone().flat_map(|i| scene.scales[i]).collect()),
            raw_opacities: Some(rows.clone().map(|i| scene.logits[i]).collect()),
            sh_coeffs: Some(
                rows.flat_map(|i| {
                    scene.sh[i * scene.stride..(i + 1) * scene.stride]
                        .as_flattened()
                        .iter()
                        .copied()
                })
                .collect(),
            ),
        };
        Scene::new(&filtered).context("empty opacity-filtered export")?
    } else {
        scene
    };
    let layer = Layer::new(path, video_id)?;
    layer
        .rec
        .log_static("world", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())?;
    if raw {
        log_raw_entity(&layer.rec, &scene, true, SPLATS)?;
    } else {
        log_sog_entity(&layer.rec, &scene, true, SPLATS)?;
    }
    layer.finish()?;
    Ok(scene.num_splats())
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CameraTag {
    Wide,
    Uw,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RenderCamera {
    pub stem: String,
    pub camera: CameraTag,
    pub timestamp_ns: i64,
    pub w: u32,
    pub h: u32,
    pub fl_x: f64,
    pub fl_y: f64,
    pub cx: f64,
    pub cy: f64,
    pub transform_matrix: [[f32; 4]; 4],
}

impl RenderCamera {
    pub fn rdf(&self) -> gsplat_core::Camera {
        use gsplat_core::glam::{Affine3A, Mat4, UVec2, Vec2};
        let pose = Mat4::from_cols_array_2d(&self.transform_matrix).transpose();
        let fov = |pixels: u32, f: f64| 2. * (pixels as f64 / (2. * f)).atan();
        let mut cam = gsplat_core::Camera::from_view(
            Affine3A::from_mat4(pose),
            fov(self.h, self.fl_y),
            UVec2::new(self.w, self.h),
        );
        cam.fov_x = fov(self.w, self.fl_x);
        cam.center_uv = Vec2::new(self.cx as f32, self.cy as f32) / cam.size.as_vec2();
        cam
    }
}

pub fn load_render_cameras(path: &Path) -> Result<Vec<RenderCamera>> {
    #[derive(Deserialize)]
    struct Counts {
        wide: usize,
        uw: usize,
        total: usize,
    }
    #[derive(Deserialize)]
    struct Manifest {
        schema_version: u32,
        camera_model: String,
        frames: Vec<RenderCamera>,
        counts: Counts,
    }
    let m: Manifest = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        m.schema_version == 1 && m.camera_model == "OPENCV",
        "unsupported camera manifest"
    );
    let wide = m
        .frames
        .iter()
        .filter(|c| c.camera == CameraTag::Wide)
        .count();
    ensure!(
        m.counts.total == m.frames.len()
            && m.counts.wide == wide
            && m.counts.uw == m.frames.len() - wide,
        "wrong manifest counts"
    );
    let mut stems = HashSet::new();
    let mut keys = HashSet::new();
    for c in &m.frames {
        ensure!(
            stems.insert(&c.stem) && keys.insert((c.camera, c.timestamp_ns)),
            "duplicate frame {}",
            c.stem
        );
        ensure!(
            c.w > 0
                && c.h > 0
                && c.fl_x > 0.
                && c.fl_y > 0.
                && c.transform_matrix.iter().flatten().all(|x| x.is_finite()),
            "invalid camera {}",
            c.stem
        );
    }
    Ok(m.frames)
}

#[derive(Serialize)]
pub struct PublishStats {
    pub gaussian_count: usize,
    pub wall_seconds: f64,
    pub splat_seconds: f64,
    pub grid_seconds: f64,
    pub render_readback_seconds: f64,
    pub grid: GridStats,
}

pub async fn publish_splats(
    root: &Path,
    video_id: &str,
    splats: &brush_render::gaussian_splats::Splats,
    cameras: &[RenderCamera],
    references: References,
    raw: bool,
) -> Result<PublishStats> {
    let data = crate::rerun_log::read_snapshot(splats).await?.into_data();
    publish(root, video_id, &data, cameras, references, raw).await
}

pub async fn publish(
    root: &Path,
    video_id: &str,
    data: &SplatData,
    cameras: &[RenderCamera],
    references: References,
    raw: bool,
) -> Result<PublishStats> {
    let start = std::time::Instant::now();
    ensure!(
        Path::new(video_id)
            .file_name()
            .is_some_and(|s| s == video_id),
        "invalid video id"
    );
    std::fs::create_dir_all(root)?;
    let staging = tempfile::tempdir_in(root)?;
    let name = format!("{video_id}.rrd");
    let mut gpu = PlaneRenderer::new(data).await?;
    let timer = std::time::Instant::now();
    let mut render_time = std::time::Duration::ZERO;
    let (grid, grid_seconds, gaussian_count, splat_seconds) =
        std::thread::scope(|scope| -> Result<_> {
            let splat = scope.spawn(|| -> Result<_> {
                let count = write_splat_layer(
                    &staging.path().join("splat").join(&name),
                    video_id,
                    data,
                    raw,
                )?;
                Ok((count, timer.elapsed().as_secs_f64()))
            });
            let grid = write_grid(staging.path(), video_id, cameras, references, |c| {
                let start = std::time::Instant::now();
                let pixels = gpu.render(c)?;
                render_time += start.elapsed();
                Ok(pixels)
            })?;
            let grid_seconds = timer.elapsed().as_secs_f64();
            let (count, splat_seconds) = splat
                .join()
                .map_err(|_| anyhow::anyhow!("splat writer panicked"))??;
            Ok((grid, grid_seconds, count, splat_seconds))
        })?;
    for layer in ["splat", "splat_depth", "splat_triage"] {
        std::fs::create_dir_all(root.join(layer))?;
        std::fs::rename(
            staging.path().join(layer).join(&name),
            root.join(layer).join(&name),
        )?;
    }
    Ok(PublishStats {
        gaussian_count,
        wall_seconds: start.elapsed().as_secs_f64(),
        splat_seconds,
        grid_seconds,
        render_readback_seconds: render_time.as_secs_f64(),
        grid,
    })
}
