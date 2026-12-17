//! Packet video decoding (H.264, H.265, AV1) to RGB24 and native-bit-depth luma `u16` codes.
//!
//! Uses `kornia-staging-io`'s in-process `PacketDecoder` backends (`OpenH264Decoder` for H.264,
//! `Rav1dDecoder` for 8/10/12-bit AV1). For H.265 on non-Apple hosts (where no CPU HEVC decoder
//! exists in `kornia-staging-io`), decodes via FFmpeg `yuv4mpegpipe` (Y4M) so the exact stream
//! bit depth (`mono`/`mono10`/`mono12`/`420`/`420p10`/`420p12`) is read directly from the stream.

use anyhow::{Context, Result, bail, ensure};
use kornia_staging_io::video::{
    DecodedLuma16Frame, DecodedRgbFrame, Luma16PacketDecoder, OpenH264Decoder, Rav1dDecoder,
    RgbPacketDecoder,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};

pub use kornia_staging_io::video::{
    DecodedLuma16Frame as DepthLumaFrame, DecodedRgbFrame as RgbFrame,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    H265,
    Av1,
}

impl VideoCodec {
    /// The codec of a `VideoStream:codec` value (`rerun::components::VideoCodec`, a FourCC).
    pub fn from_fourcc(value: u32) -> Result<Self> {
        match &value.to_be_bytes() {
            b"avc1" => Ok(Self::H264),
            b"hev1" | b"hvc1" => Ok(Self::H265),
            b"av01" => Ok(Self::Av1),
            other => bail!(
                "unsupported video codec {:?}",
                String::from_utf8_lossy(other)
            ),
        }
    }

    pub fn from_rerun_codec(codec: re_sdk_types::components::VideoCodec) -> Result<Self> {
        match codec {
            re_sdk_types::components::VideoCodec::H264 => Ok(Self::H264),
            re_sdk_types::components::VideoCodec::H265 => Ok(Self::H265),
            re_sdk_types::components::VideoCodec::AV1 => Ok(Self::Av1),
            other => bail!("unsupported video codec {other:?}"),
        }
    }
}

fn decode_rgb_with_backend(
    mut decoder: Box<dyn RgbPacketDecoder>,
    packets: &[Vec<u8>],
) -> Result<Vec<DecodedRgbFrame>> {
    let mut frames = Vec::with_capacity(packets.len());
    for (idx, pkt) in packets.iter().enumerate() {
        decoder
            .decode_rgb_packet(pkt, idx as i64, &mut |frame| {
                frames.push(frame);
                Ok(())
            })
            .map_err(|e| anyhow::anyhow!("video RGB decode failed: {e}"))?;
    }
    decoder
        .flush_rgb(&mut |frame| {
            frames.push(frame);
            Ok(())
        })
        .map_err(|e| anyhow::anyhow!("video RGB flush failed: {e}"))?;
    Ok(frames)
}

fn decode_luma16_with_backend(
    mut decoder: Box<dyn Luma16PacketDecoder>,
    packets: &[Vec<u8>],
) -> Result<Vec<DecodedLuma16Frame>> {
    let mut frames = Vec::with_capacity(packets.len());
    for (idx, pkt) in packets.iter().enumerate() {
        decoder
            .decode_luma16_packet(pkt, idx as i64, &mut |frame| {
                frames.push(frame);
                Ok(())
            })
            .map_err(|e| anyhow::anyhow!("depth video decode failed: {e}"))?;
    }
    decoder
        .flush_luma16(&mut |frame| {
            frames.push(frame);
            Ok(())
        })
        .map_err(|e| anyhow::anyhow!("depth video flush failed: {e}"))?;
    Ok(frames)
}

/// Decode H.265 RGB24 frames via FFmpeg (only used for HEVC on hosts without VideoToolbox).
fn decode_h265_rgb24(width: u32, height: u32, packets: &[Vec<u8>]) -> Result<Vec<DecodedRgbFrame>> {
    let frame_bytes = (width as usize) * (height as usize) * 3;
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "hevc",
            "-i",
            "pipe:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg for H.265 RGB decode")?;

    let mut stdin = child.stdin.take().context("missing ffmpeg stdin")?;
    let owned: Vec<Vec<u8>> = packets.to_vec();
    let writer = std::thread::spawn(move || -> Result<()> {
        for pkt in &owned {
            stdin.write_all(pkt)?;
        }
        stdin.flush()?;
        Ok(())
    });

    let mut stdout = child.stdout.take().context("missing ffmpeg stdout")?;
    let mut frames = Vec::with_capacity(packets.len());
    let mut buf = vec![0u8; frame_bytes];
    loop {
        let mut read = 0usize;
        while read < frame_bytes {
            let n = stdout.read(&mut buf[read..])?;
            if n == 0 {
                break;
            }
            read += n;
        }
        if read == 0 {
            break;
        }
        ensure!(
            read == frame_bytes,
            "truncated H.265 RGB frame ({read} != {frame_bytes} bytes)"
        );
        frames.push(DecodedRgbFrame {
            width,
            height,
            rgb: buf.clone(),
        });
    }
    let write_res = writer
        .join()
        .map_err(|_| anyhow::anyhow!("H.265 stdin writer panicked"))?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        bail!(
            "H.265 RGB decode failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    write_res?;
    Ok(frames)
}

/// Decode H.265 depth luma via FFmpeg Y4M (`yuv4mpegpipe`), reading exact native bit depth
/// (`8`, `10`, or `12`) and unshifted native codes directly from the Y4M stream header.
fn decode_h265_luma16_y4m(packets: &[Vec<u8>]) -> Result<Vec<DecodedLuma16Frame>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-noauto_conversion_filters",
            "-f",
            "hevc",
            "-i",
            "pipe:0",
            "-fps_mode",
            "passthrough",
            "-strict",
            "-1",
            "-f",
            "yuv4mpegpipe",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg for H.265 Y4M depth decode")?;

    let mut stdin = child.stdin.take().context("missing ffmpeg stdin")?;
    let owned: Vec<Vec<u8>> = packets.to_vec();
    let writer = std::thread::spawn(move || -> Result<()> {
        for pkt in &owned {
            stdin.write_all(pkt)?;
        }
        stdin.flush()?;
        Ok(())
    });

    let mut reader = BufReader::new(child.stdout.take().context("missing ffmpeg stdout")?);
    let mut header = String::new();
    reader
        .read_line(&mut header)
        .context("read Y4M stream header")?;
    let mut fields = header.split_whitespace();
    ensure!(fields.next() == Some("YUV4MPEG2"), "invalid Y4M header");
    let tag = |prefix: char| fields.clone().find_map(|s| s.strip_prefix(prefix));
    let width: u32 = tag('W')
        .and_then(|s| s.parse().ok())
        .context("missing Y4M width")?;
    let height: u32 = tag('H')
        .and_then(|s| s.parse().ok())
        .context("missing Y4M height")?;
    let (bit_depth, chroma): (u8, bool) = match tag('C').unwrap_or("420") {
        "mono" => (8, false),
        "mono10" => (10, false),
        "mono12" => (12, false),
        "420" | "420jpeg" | "420mpeg2" | "420paldv" => (8, true),
        "420p10" => (10, true),
        "420p12" => (12, true),
        other => bail!("unsupported Y4M chroma/bit-depth format {other:?}"),
    };
    let (w, h) = (width as usize, height as usize);
    let bpp = if bit_depth == 8 { 1usize } else { 2usize };
    let luma_bytes = w * h * bpp;
    let uv_bytes = usize::from(chroma) * w.div_ceil(2) * h.div_ceil(2) * 2 * bpp;

    let mut frames = Vec::with_capacity(packets.len());
    let mut luma_buf = vec![0u8; luma_bytes];
    let mut uv_buf = vec![0u8; uv_bytes];
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        ensure!(
            line.starts_with("FRAME"),
            "unexpected Y4M frame marker {line:?}"
        );
        reader.read_exact(&mut luma_buf)?;
        if uv_bytes > 0 {
            reader.read_exact(&mut uv_buf)?;
        }
        let codes: Vec<u16> = if bit_depth == 8 {
            luma_buf.iter().map(|&b| u16::from(b)).collect()
        } else {
            luma_buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()
        };
        frames.push(DecodedLuma16Frame {
            width,
            height,
            bit_depth,
            codes,
        });
    }

    let write_res = writer
        .join()
        .map_err(|_| anyhow::anyhow!("H.265 Y4M stdin writer panicked"))?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        bail!(
            "H.265 Y4M depth decode failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    write_res?;
    Ok(frames)
}

/// Decode encoded video packets (H.264 / H.265 / AV1) into contiguous RGB24 frames.
pub fn decode_video_rgb24(
    codec: VideoCodec,
    width: u32,
    height: u32,
    packets: &[Vec<u8>],
) -> Result<Vec<DecodedRgbFrame>> {
    if packets.is_empty() {
        return Ok(Vec::new());
    }
    match codec {
        VideoCodec::H264 => {
            let dec = OpenH264Decoder::open().map_err(|e| anyhow::anyhow!("{e}"))?;
            decode_rgb_with_backend(Box::new(dec), packets)
        }
        VideoCodec::Av1 => {
            let dec = Rav1dDecoder::open().map_err(|e| anyhow::anyhow!("{e}"))?;
            decode_rgb_with_backend(Box::new(dec), packets)
        }
        VideoCodec::H265 => decode_h265_rgb24(width, height, packets),
    }
}

/// Decode depth video packets (AV1 / H.265 / H.264) into native-bit-depth `u16` luma frames
/// with exact `bit_depth` read directly from the decoded bitstream.
pub fn decode_depth_video_luma(
    codec: VideoCodec,
    packets: &[Vec<u8>],
) -> Result<Vec<DecodedLuma16Frame>> {
    if packets.is_empty() {
        return Ok(Vec::new());
    }
    match codec {
        VideoCodec::Av1 => {
            let dec = Rav1dDecoder::open().map_err(|e| anyhow::anyhow!("{e}"))?;
            decode_luma16_with_backend(Box::new(dec), packets)
        }
        VideoCodec::H264 => {
            let dec = OpenH264Decoder::open().map_err(|e| anyhow::anyhow!("{e}"))?;
            decode_luma16_with_backend(Box::new(dec), packets)
        }
        VideoCodec::H265 => decode_h265_luma16_y4m(packets),
    }
}
