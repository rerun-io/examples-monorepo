//! A catalog segment or local `.rrd` recording as a replay input: `slam_rs::catalog::reader` reads it,
//! `SegmentParts::into_replay_input` decodes video or packs raw luma and attaches any per-frame extrinsics.
use anyhow::Result;
pub(super) use slam_rs::catalog::reader::{CatalogRequest, ReadOptions, RrdRequest};
use slam_rs::catalog::{decode::DecoderPref, reader};

use crate::ReplayInput;

pub(super) fn load(request: &CatalogRequest) -> Result<ReplayInput> {
    finish(reader::read(request)?.into_parts(), request.options.downscale)
}

pub(super) fn load_rrd(request: &RrdRequest) -> Result<ReplayInput> {
    finish(reader::read_rrd(request)?.into_parts(), request.options.downscale)
}

fn finish(parts: reader::SegmentParts, downscale: u32) -> Result<ReplayInput> {
    let label = parts.clip.segment_id.clone();
    let camera_names = parts
        .cameras
        .iter()
        .map(|c| c.rsplit('/').next().unwrap_or(c))
        .collect::<Vec<_>>()
        .join(" ");
    let rig_cameras = parts.rig_cameras;
    let framesets = parts.framesets.len();
    let imu_len = parts.imu.len();
    let has_dyn_ext = parts.frame_extrinsics.is_some();
    let input = parts
        .into_replay_input(downscale, DecoderPref::Auto, false)
        .map_err(|e| anyhow::anyhow!("decode {label}: {e}"))?;
    eprintln!(
        "catalog: {label}: cameras {camera_names} of {rig_cameras}, {framesets} framesets, {imu_len} IMU samples, dynamic_extrinsics={has_dyn_ext}"
    );
    Ok(input)
}
