//! A catalog segment as a replay input: `slam_rs::catalog::reader` reads it, this decodes its frames to gray8.
use anyhow::{Context, Result, ensure};
pub(super) use slam_rs::catalog::reader::{CatalogRequest, Packet};
use slam_rs::catalog::{Frameset, VideoCodec, reader};

use crate::{PixelSource, ReplayInput};

pub(super) fn load(request: &CatalogRequest) -> Result<ReplayInput> {
    let parts = reader::read(request)?.into_parts(request.segment.clone());
    let video_paths: Vec<String> = parts
        .cameras
        .iter()
        .map(|c| slam_rs::catalog::RigLayout::video(c))
        .collect();
    let pixels = decode_videos(
        &parts.videos,
        &parts.framesets,
        &video_paths,
        &parts.codecs,
        &parts.clip.resolution_wh,
        request.downscale,
    )?;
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

fn decode_videos(
    videos: &[Vec<Packet>],
    sets: &[Frameset],
    video_paths: &[String],
    codecs: &[VideoCodec],
    resolution_wh: &[(usize, usize)],
    downscale: u32,
) -> Result<Vec<u8>> {
    let frame_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();
    let mut pixels = vec![
        0;
        frame_bytes
            .checked_mul(sets.len())
            .context("clip size overflow")?
    ];
    let mut camera_offset = 0;
    for (camera, video) in videos.iter().enumerate() {
        let (width, height) = resolution_wh[camera];
        let mut next = 0;
        let mut destinations = pixels
            .chunks_exact_mut(frame_bytes)
            .map(|frame| &mut frame[camera_offset..camera_offset + width * height]);
        crate::decode::decode(video, codecs[camera], downscale, width, height, |index| {
            if next < sets.len() && sets[next].1[camera] == index {
                next += 1;
                destinations.next()
            } else {
                None
            }
        })
        .with_context(|| format!("decode {}", video_paths[camera]))?;
        ensure!(
            next == sets.len(),
            "camera {camera}: decoded {next}/{} selected images",
            sets.len()
        );
        camera_offset += width * height;
    }
    Ok(pixels)
}
