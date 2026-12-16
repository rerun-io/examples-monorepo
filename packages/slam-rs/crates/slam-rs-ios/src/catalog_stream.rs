//! Direct `rerun+http` catalog loading for iOS over a plain HTTP/2 channel with streaming decode.

use crate::defaults;
use slam_rs::catalog::decode::{DecoderPref, spawn_streaming_decoder};
use slam_rs::catalog::reader::{self, CatalogRequest};
use slam_rs::replay::{PixelSource, ReplayInput};
use std::time::Instant;

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogStreamRequest {
    pub url: String,
    pub dataset: String,
    pub segment: String,
    #[serde(default)]
    pub cameras: Option<Vec<String>>,
    #[serde(default = "defaults::one_u32")]
    pub downscale: u32,
    #[serde(default)]
    pub imu_noise: Option<[f64; 4]>,
    #[serde(default)]
    pub imu_time_shift_ns: Option<i64>,
    #[serde(default)]
    pub decoder: DecoderPref,
}

pub fn load_catalog(
    request: &CatalogStreamRequest,
    max_frames: Option<usize>,
) -> Result<(ReplayInput, f64), String> {
    let started = Instant::now();
    let req = CatalogRequest {
        url: request.url.clone(),
        dataset: request.dataset.clone(),
        segment: request.segment.clone(),
        cameras: request.cameras.clone(),
        downscale: request.downscale.max(1),
        rig: None,
        imu: None,
        imu_noise: request.imu_noise,
        imu_time_shift_ns: request.imu_time_shift_ns,
        limit: max_frames,
    };
    let parts = reader::read(&req)
        .map_err(|e| format!("catalog read: {e:#}"))?
        .into_parts(request.segment.clone());
    let fetch_s = started.elapsed().as_secs_f64();
    let frameset_bytes = parts.clip.frameset_bytes();
    let camera_names: Vec<&str> = parts
        .cameras
        .iter()
        .map(|c| c.rsplit('/').next().unwrap_or(c))
        .collect();
    eprintln!(
        "SLAMIOS catalog fetched={}/{} cameras={:?} framesets={} imu={} fetch_s={:.2}",
        request.dataset,
        request.segment,
        camera_names,
        parts.framesets.len(),
        parts.imu.len(),
        fetch_s
    );
    let decoder = spawn_streaming_decoder(
        parts.videos,
        parts.framesets,
        parts.codecs,
        parts.clip.resolution_wh.clone(),
        req.downscale,
        request.decoder,
    )?;
    let input = ReplayInput {
        clip: parts.clip,
        calibration: parts.calibration,
        imu: parts.imu,
        pixels: PixelSource::from_reader(decoder, frameset_bytes),
        frame_extrinsics: None,
    };
    Ok((input, fetch_s))
}
