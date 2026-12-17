//! A catalog segment as a replay input: `slam_rs::catalog::reader` reads it, `slam_rs::catalog::decode` decodes its frames to gray8.
use anyhow::Result;
pub(super) use slam_rs::catalog::reader::CatalogRequest;
use slam_rs::catalog::{
    decode::{DecoderPref, decode_to_memory},
    reader,
};

use crate::{PixelSource, ReplayInput};

pub(super) fn load(request: &CatalogRequest) -> Result<ReplayInput> {
    let parts = reader::read(request)?.into_parts(request.segment.clone());
    let pixels = decode_to_memory(
        &parts.videos,
        &parts.framesets,
        &parts.codecs,
        &parts.clip.resolution_wh,
        request.downscale,
        DecoderPref::Auto,
    )
    .map_err(|e| anyhow::anyhow!("decode {}: {e}", request.segment))?;
    eprintln!(
        "catalog: {}: cameras {} of {}, {} framesets, {} IMU samples, {} MiB gray8 ready",
        request.segment,
        parts
            .cameras
            .iter()
            .map(|c| c.rsplit('/').next().unwrap_or(c))
            .collect::<Vec<_>>()
            .join(" "),
        parts.rig_cameras,
        parts.framesets.len(),
        parts.imu.len(),
        pixels.len() / (1024 * 1024)
    );
    Ok(ReplayInput {
        clip: parts.clip,
        calibration: parts.calibration,
        imu: parts.imu,
        pixels: PixelSource::Memory(pixels),
        frame_extrinsics: None,
    })
}
