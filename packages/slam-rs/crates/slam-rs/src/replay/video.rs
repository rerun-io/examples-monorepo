//! Source compressed `VideoStream` tracks that replay carries next to the decoded SLAM pixels, so a
//! viewer can forward the original video instead of logging raw images.

use bytes::Bytes;

/// Compressed video codec carried on [`ReplayVideoTrack`] without coupling `slam-rs` core to `rerun`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayVideoCodec {
    H264,
    H265,
    Av1,
}

/// One compressed video sample in decode/timestamp order from an `exoego:v2` `VideoStream`.
#[derive(Debug, Clone)]
pub struct ReplayVideoPacket {
    /// Sample timestamp on the replay timeline (nanoseconds, matching [`super::Clip::frame_t_ns`]).
    pub t_ns: i64,
    /// Compressed Annex B (H.264/H.265) or low-overhead OBU (AV1) access unit bytes (zero-copy `Bytes`).
    pub data: Bytes,
}

/// Original compressed `VideoStream` track for one camera alongside decoded SLAM luma pixels.
#[derive(Debug, Clone)]
pub struct ReplayVideoTrack {
    pub codec: ReplayVideoCodec,
    /// Native encoded video resolution `[width, height]` before any SLAM `downscale`.
    pub resolution_wh: [u32; 2],
    /// Downscale factor applied between this track and [`super::Clip::resolution_wh`].
    pub downscale: u32,
    /// Compressed packets in decode/timestamp order covering the replay window.
    pub packets: Vec<ReplayVideoPacket>,
}
