//! Direct `rerun+http` catalog and local `.rrd` loading for iOS with unified streaming decode
//! and automatic articulated-rig extrinsics resolution.

use crate::defaults;
use slam_rs::catalog::decode::DecoderPref;
use slam_rs::catalog::reader::{self, CatalogRequest, ReadOptions, RrdRequest};
use slam_rs::replay::ReplayInput;
use std::path::PathBuf;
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

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RrdStreamRequest {
    pub paths: Vec<PathBuf>,
    #[serde(default)]
    pub cameras: Option<Vec<String>>,
    #[serde(default = "defaults::one_u32")]
    pub downscale: u32,
    #[serde(default)]
    pub rig: Option<String>,
    #[serde(default)]
    pub imu: Option<String>,
    #[serde(default)]
    pub timeline: Option<String>,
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
    let options = ReadOptions {
        cameras: request.cameras.clone(),
        downscale: request.downscale.max(1),
        imu_noise: request.imu_noise,
        imu_time_shift_ns: request.imu_time_shift_ns,
        limit: max_frames,
        ..ReadOptions::default()
    };
    let downscale = options.downscale;
    let read = reader::read(&CatalogRequest {
        url: request.url.clone(),
        dataset: request.dataset.clone(),
        segment: request.segment.clone(),
        options,
    })
    .map_err(|e| format!("catalog read: {e:#}"))?;
    finish_stream(read, downscale, request.decoder, started)
}

pub fn load_rrd(
    request: &RrdStreamRequest,
    max_frames: Option<usize>,
) -> Result<(ReplayInput, f64), String> {
    let started = Instant::now();
    let options = ReadOptions {
        cameras: request.cameras.clone(),
        downscale: request.downscale.max(1),
        rig: request.rig.clone(),
        imu: request.imu.clone(),
        timeline: request.timeline.clone(),
        imu_noise: request.imu_noise,
        imu_time_shift_ns: request.imu_time_shift_ns,
        limit: max_frames,
    };
    let downscale = options.downscale;
    let read = reader::read_rrd(&RrdRequest {
        paths: request.paths.clone(),
        options,
    })
    .map_err(|e| format!("rrd read: {e:#}"))?;
    finish_stream(read, downscale, request.decoder, started)
}

fn finish_stream(
    read: reader::SegmentRead,
    downscale: u32,
    decoder: DecoderPref,
    started: Instant,
) -> Result<(ReplayInput, f64), String> {
    let fetch_s = started.elapsed().as_secs_f64();
    let parts = read.into_parts();
    let label = &parts.clip.segment_id;
    let camera_names: Vec<&str> = parts
        .cameras
        .iter()
        .map(|c| c.rsplit('/').next().unwrap_or(c))
        .collect();
    eprintln!(
        "SLAMIOS fetched={label} cameras={camera_names:?} framesets={} imu={} dyn_ext={} fetch_s={fetch_s:.2}",
        parts.framesets.len(),
        parts.imu.len(),
        parts.frame_extrinsics.is_some(),
    );
    let input = parts.into_replay_input(downscale, decoder, true)?;
    Ok((input, fetch_s))
}
