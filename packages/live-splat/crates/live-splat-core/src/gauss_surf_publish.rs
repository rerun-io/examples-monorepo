//! Local dataforge layers. Registration belongs to the caller.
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
    let mut filtered = SplatData {
        means: vec![],
        rotations: Some(vec![]),
        log_scales: Some(vec![]),
        raw_opacities: Some(vec![]),
        sh_coeffs: Some(vec![]),
    };
    let scene = if scene.logits.iter().any(|&x| x < threshold) {
        for (i, &x) in scene.logits.iter().enumerate() {
            if x >= threshold {
                filtered.means.extend(scene.means[i]);
                filtered
                    .rotations
                    .as_mut()
                    .unwrap()
                    .extend(scene.rotations[i]);
                filtered
                    .log_scales
                    .as_mut()
                    .unwrap()
                    .extend(scene.scales[i]);
                filtered.raw_opacities.as_mut().unwrap().push(x);
                filtered.sh_coeffs.as_mut().unwrap().extend_from_slice(
                    scene.sh[i * scene.stride..(i + 1) * scene.stride].as_flattened(),
                );
            }
        }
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
