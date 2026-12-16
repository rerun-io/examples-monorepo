//! Non-Apple CPU catalog decoder (`catalog-cpu-decode` feature).

use super::stream::ChannelReader;
use kornia_staging_io::video::{ColorRange, PacketCodec, decode_packets};
use slam_rs::catalog::luma::LumaConverter;
use slam_rs::catalog::reader::Packet;
use slam_rs::catalog::{Frameset, VideoCodec};
use std::sync::mpsc::sync_channel;

fn dav1d_library() -> String {
    std::env::var("SLAM_RS_DAV1D_LIB").unwrap_or_else(|_| "libdav1d.so.6".into())
}

pub(crate) fn spawn_cpu_decoder(
    videos: Vec<Vec<Packet>>,
    framesets: Vec<Frameset>,
    codecs: Vec<VideoCodec>,
    resolution_wh: Vec<(usize, usize)>,
    converters: Vec<LumaConverter>,
    frame_bytes: usize,
) -> Result<ChannelReader, String> {
    let (tx, rx) = sync_channel::<Result<Vec<u8>, String>>(4);
    let worker = std::thread::Builder::new()
        .name("slam-cpu-decode".into())
        .spawn(move || {
            let library = dav1d_library();
            let mut per_cam: Vec<Vec<Vec<u8>>> = Vec::with_capacity(videos.len());
            for (cam, video) in videos.iter().enumerate() {
                let (w, h) = resolution_wh[cam];
                let codec = match codecs[cam] {
                    VideoCodec::H264 => PacketCodec::H264,
                    VideoCodec::Av1 => PacketCodec::Av1 { library: &library },
                    VideoCodec::H265 => {
                        let _ = tx.send(Err("H.265 has no CPU decoder".into()));
                        return;
                    }
                };
                let mut selected: Vec<Vec<u8>> = Vec::with_capacity(framesets.len());
                let mut next = 0usize;
                let res: Result<usize, Box<dyn std::error::Error>> = decode_packets(
                    video.iter().map(|p| p.data.as_ref()),
                    codec,
                    |index, y, size, stride, range| {
                        if next < framesets.len() && framesets[next].1[cam] == index {
                            next += 1;
                            let mut dst = vec![0u8; w * h];
                            let bypass = codec == PacketCodec::H264 || range == ColorRange::Full;
                            converters[cam]
                                .convert(y, size, stride, bypass, Some(&mut dst))
                                .map_err(|e| std::io::Error::other(e.to_string()))?;
                            selected.push(dst);
                        }
                        Ok::<(), Box<dyn std::error::Error>>(())
                    },
                );
                if let Err(err) = res {
                    let _ = tx.send(Err(format!("cam {cam} cpu decode: {err}")));
                    return;
                }
                if selected.len() != framesets.len() {
                    let _ = tx.send(Err(format!(
                        "cam {cam}: decoded {}/{} frames",
                        selected.len(),
                        framesets.len()
                    )));
                    return;
                }
                per_cam.push(selected);
            }
            for i in 0..framesets.len() {
                let mut buf = vec![0u8; frame_bytes];
                let mut off = 0usize;
                for cam in 0..videos.len() {
                    let plane = &per_cam[cam][i];
                    buf[off..off + plane.len()].copy_from_slice(plane);
                    off += plane.len();
                }
                if tx.send(Ok(buf)).is_err() {
                    return;
                }
            }
        })
        .map_err(|e| format!("spawn cpu decoder: {e}"))?;
    Ok(ChannelReader::new(rx, None, Some(worker)))
}
