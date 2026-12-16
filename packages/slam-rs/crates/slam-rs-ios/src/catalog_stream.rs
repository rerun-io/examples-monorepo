//! Direct `rerun+http` catalog loading for iOS (PR #1034 plain channel + streaming hardware decode).

use crate::catalog_decode::spawn_streaming_decoder;
use slam_rs::catalog::reader::{self, CatalogRequest};
use slam_rs::replay::{Clip, PixelSource, ReplayInput};
use std::time::Instant;

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogStreamRequest {
    pub url: String,
    pub dataset: String,
    pub segment: String,
    #[serde(default)]
    pub cameras: Option<Vec<String>>,
    #[serde(default = "one_u32")]
    pub downscale: u32,
    #[serde(default)]
    pub imu_noise: Option<[f64; 4]>,
    #[serde(default)]
    pub imu_time_shift_ns: Option<i64>,
    #[serde(default)]
    pub limit: Option<usize>,
    /// Video decoder preference: `"auto"` (VideoToolbox HW with `re_rav1d` SW fallback), `"hw"`, or `"sw"`.
    #[serde(default)]
    pub decoder: Option<String>,
}

fn one_u32() -> u32 {
    1
}

pub struct CatalogLoaded {
    pub input: ReplayInput,
    pub fetch_s: f64,
    pub calibration_json: String,
    pub camera_names: Vec<String>,
}

pub fn load_catalog(request: &CatalogStreamRequest) -> Result<CatalogLoaded, String> {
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
        limit: request.limit,
    };
    let read = reader::read(&req).map_err(|e| format!("catalog read: {e:#}"))?;
    let fetch_s = started.elapsed().as_secs_f64();
    let resolution_wh: Vec<(usize, usize)> = read
        .calibration
        .resolution
        .iter()
        .map(|&[w, h]| (w as usize, h as usize))
        .collect();
    let frameset_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();
    let calibration_json = read
        .calibration
        .to_json_string()
        .map_err(|e| format!("calib json: {e:?}"))?;
    let camera_names: Vec<String> = read
        .cameras
        .iter()
        .map(|c| c.rsplit('/').next().unwrap_or(c).to_owned())
        .collect();
    eprintln!(
        "SLAMIOS catalog fetched={}/{} cameras={:?} framesets={} imu={} fetch_s={:.2}",
        request.dataset,
        request.segment,
        camera_names,
        read.framesets.len(),
        read.imu.len(),
        fetch_s
    );
    let decoder = spawn_streaming_decoder(
        read.videos,
        read.framesets,
        read.codecs,
        resolution_wh.clone(),
        req.downscale,
        request.decoder.as_deref().unwrap_or("auto"),
    )?;
    let input = ReplayInput {
        clip: Clip {
            segment_id: request.segment.clone(),
            num_cameras: read.cameras.len(),
            framesets: read.frame_t_ns.len(),
            frame_t_ns: read.frame_t_ns,
            resolution_wh,
        },
        calibration: read.calibration,
        imu: read.imu,
        pixels: PixelSource::from_reader(decoder, frameset_bytes),
    };
    Ok(CatalogLoaded {
        input,
        fetch_s,
        calibration_json,
        camera_names,
    })
}
