//! Unified catalog video decoding (both bounded-memory streaming and preloaded in-memory)
//! over `kornia-staging-io`'s pluggable [`PacketDecoder`] backends and [`LumaConverter`].

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::io;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use kornia_image::ImageSize;
use kornia_staging_io::video::{ColorRange, DecodeError, PacketDecoder};

use super::luma::LumaConverter;
use super::reader::Packet;
use super::{Frameset, VideoCodec};

/// Video decoder selection for catalog replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoderPref {
    /// Platform default: on Apple targets, VideoToolbox hardware decode first with compiled CPU
    /// fallbacks (`dav1d` -> `re_rav1d` for AV1, `openh264` for H.264); on non-Apple targets,
    /// compiled CPU decoders in priority order (`dav1d` -> `re_rav1d` for AV1, `openh264` for H.264).
    #[default]
    Auto,
    /// Require hardware decode (Apple VideoToolbox); error if unavailable.
    Hw,
    /// Require software decode (`dav1d` / `re_rav1d` / `openh264`).
    Sw,
}

/// A decoder backend compiled into this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    #[cfg(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox"))]
    VideoToolbox,
    #[cfg(all(unix, feature = "catalog-decode-dav1d"))]
    Dav1d,
    #[cfg(feature = "catalog-decode-rav1d")]
    Rav1d,
    #[cfg(feature = "catalog-decode-openh264")]
    OpenH264,
    #[cfg(all(unix, feature = "catalog-decode-ffmpeg"))]
    Ffmpeg,
}

#[cfg(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox"))]
const VIDEOTOOLBOX: Option<Backend> = Some(Backend::VideoToolbox);
#[cfg(not(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox")))]
const VIDEOTOOLBOX: Option<Backend> = None;

/// Backends to try for `codec` under `pref`, in explicit platform/preference order:
/// - `Hw`: Apple VideoToolbox only (no software fallback).
/// - `Sw`: compiled software decoders (`dav1d` then `re_rav1d` for AV1, `openh264` for H.264).
/// - `Auto`: on Apple targets, VideoToolbox first then compiled software fallbacks; on non-Apple
///   targets, compiled software decoders in priority order.
fn backends(codec: VideoCodec, pref: DecoderPref) -> Result<Vec<Backend>, String> {
    let mut sw = Vec::new();
    let name = match codec {
        VideoCodec::Av1 => {
            #[cfg(all(unix, feature = "catalog-decode-dav1d"))]
            sw.push(Backend::Dav1d);
            #[cfg(feature = "catalog-decode-rav1d")]
            sw.push(Backend::Rav1d);
            "AV1"
        }
        VideoCodec::H264 => {
            #[cfg(feature = "catalog-decode-openh264")]
            sw.push(Backend::OpenH264);
            "H.264"
        }
        VideoCodec::H265 => {
            #[cfg(all(unix, feature = "catalog-decode-ffmpeg"))]
            sw.push(Backend::Ffmpeg);
            "H.265"
        }
    };
    let mut list = Vec::new();
    match pref {
        DecoderPref::Hw => {
            list.extend(VIDEOTOOLBOX);
        }
        DecoderPref::Auto => {
            if cfg!(target_vendor = "apple") {
                list.extend(VIDEOTOOLBOX);
            }
            list.append(&mut sw);
        }
        DecoderPref::Sw => {
            list.append(&mut sw);
        }
    }
    if !list.is_empty() {
        Ok(list)
    } else if pref == DecoderPref::Hw {
        Err(format!(
            "hardware {name} decode requires Apple VideoToolbox"
        ))
    } else if codec == VideoCodec::H265 {
        Err("H.265 video has no CPU decoder in this build".into())
    } else {
        Err(format!("{name} video has no decoder enabled in this build"))
    }
}

#[cfg_attr(
    not(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox")),
    allow(unused_variables)
)]
fn open_backend(
    backend: Backend,
    codec: VideoCodec,
    first_packet: &[u8],
) -> Result<Box<dyn PacketDecoder>, DecodeError> {
    match backend {
        #[cfg(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox"))]
        Backend::VideoToolbox => {
            let vt_codec = match codec {
                VideoCodec::H264 => kornia_staging_io::video::VtCodec::H264,
                VideoCodec::H265 => kornia_staging_io::video::VtCodec::H265,
                VideoCodec::Av1 => kornia_staging_io::video::VtCodec::Av1,
            };
            Ok(Box::new(
                kornia_staging_io::video::VideoToolboxDecoder::open(vt_codec, first_packet)?,
            ))
        }
        #[cfg(all(unix, feature = "catalog-decode-dav1d"))]
        Backend::Dav1d => Ok(Box::new(kornia_staging_io::video::Dav1dDecoder::open(
            &std::env::var("SLAM_RS_DAV1D_LIB")
                .unwrap_or_else(|_| kornia_staging_io::video::Dav1dDecoder::default_library()),
        )?)),
        #[cfg(feature = "catalog-decode-rav1d")]
        Backend::Rav1d => Ok(Box::new(kornia_staging_io::video::Rav1dDecoder::open()?)),
        #[cfg(feature = "catalog-decode-openh264")]
        Backend::OpenH264 => Ok(Box::new(kornia_staging_io::video::OpenH264Decoder::open()?)),
        #[cfg(all(unix, feature = "catalog-decode-ffmpeg"))]
        Backend::Ffmpeg => Ok(Box::new(kornia_staging_io::video::FfmpegDecoder::open(
            kornia_staging_io::video::FfmpegCodec::H265,
        )?)),
    }
}

/// Open the first of [`backends`] that accepts the stream; if every one fails, return the last error.
fn open_decoder(
    cam: usize,
    codec: VideoCodec,
    first_packet: &[u8],
    pref: DecoderPref,
) -> Result<Box<dyn PacketDecoder>, String> {
    let mut last_err = String::new();
    for backend in backends(codec, pref)? {
        match open_backend(backend, codec, first_packet) {
            Ok(decoder) => {
                log::info!(
                    "catalog decoder cam={cam} codec={codec:?} backend={backend:?} hw={}",
                    decoder.is_hardware()
                );
                return Ok(decoder);
            }
            Err(err) => {
                log::info!(
                    "catalog decoder cam={cam} codec={codec:?} backend={backend:?} failed: {err}"
                );
                last_err = err.to_string();
            }
        }
    }
    Err(last_err)
}

/// Bounded-memory streaming reader that feeds decoded framesets (`cam_0 || cam_1 || ...`) to `PixelSource::Stream`.
pub struct ChannelReader {
    rx: Receiver<Result<Vec<u8>, String>>,
    recycle: SyncSender<Vec<u8>>,
    current: Vec<u8>,
    offset: usize,
}

impl io::Read for ChannelReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while self.offset >= self.current.len() {
            if !self.current.is_empty() {
                let _ = self.recycle.try_send(std::mem::take(&mut self.current));
            }
            match self.rx.recv() {
                Ok(Ok(next)) => {
                    self.current = next;
                    self.offset = 0;
                }
                Ok(Err(err)) => return Err(io::Error::other(err)),
                Err(_) => return Ok(0),
            }
        }
        let n = (self.current.len() - self.offset).min(buf.len());
        buf[..n].copy_from_slice(&self.current[self.offset..self.offset + n]);
        self.offset += n;
        Ok(n)
    }
}

pub(super) fn build_converters(
    resolution_wh: &[(usize, usize)],
    downscale: u32,
) -> Result<Vec<LumaConverter>, String> {
    resolution_wh
        .iter()
        .map(|&(width, height)| {
            LumaConverter::new(ImageSize { width, height }, downscale as usize)
                .map_err(|e| e.to_string())
        })
        .collect()
}

/// One camera's decoder and its packets (`P` owns or borrows them).
struct CameraStream<P> {
    decoder: Box<dyn PacketDecoder>,
    codec: VideoCodec,
    converter: LumaConverter,
    packets: P,
    sent: usize,
    decoded: usize,
    flushed: bool,
    overflow: VecDeque<(usize, Vec<u8>)>,
}

impl<P: AsRef<[Packet]>> CameraStream<P> {
    fn decode_target(&mut self, target_idx: usize, dst: &mut [u8]) -> Result<(), String> {
        while let Some((idx, buf)) = self.overflow.pop_front() {
            if idx == target_idx {
                dst.copy_from_slice(&buf);
                return Ok(());
            }
            if idx > target_idx {
                self.overflow.push_front((idx, buf));
                return Err(format!(
                    "decoder skipped past target frame {target_idx} (at {idx})"
                ));
            }
        }
        if self.decode_until(target_idx, dst)? {
            return Ok(());
        }
        Err(format!(
            "decoded {} frames from {} packets, missing target frame {target_idx}",
            self.decoded,
            self.packets.as_ref().len()
        ))
    }

    /// Decode and validate the rest of the stream, which must yield one frame per packet.
    fn drain(&mut self) -> Result<(), String> {
        self.decode_until(usize::MAX, &mut [])?;
        let packets = self.packets.as_ref().len();
        if self.decoded != packets {
            return Err(format!(
                "decoded {} frames from {packets} packets",
                self.decoded
            ));
        }
        Ok(())
    }

    /// Feed packets (then flush) until frame `target_idx` is in `dst` (`Ok(true)`) or the stream ends
    /// (`Ok(false)`). Earlier frames are only validated; later ones wait in `overflow`.
    fn decode_until(&mut self, target_idx: usize, dst: &mut [u8]) -> Result<bool, String> {
        let mut wrote = false;
        while !wrote {
            let converter = self.converter;
            let codec = self.codec;
            let decoded = &mut self.decoded;
            let overflow = &mut self.overflow;
            let mut on_plane = |y: &[u8],
                                size: ImageSize,
                                stride: usize,
                                range: ColorRange|
             -> Result<(), DecodeError> {
                let idx = *decoded;
                *decoded += 1;
                // Legacy replay copies H.264 luma without range expansion, regardless of metadata.
                let bypass_range = codec == VideoCodec::H264 || range == ColorRange::Full;
                let mut extra = Vec::new();
                let out = match idx.cmp(&target_idx) {
                    Ordering::Less => None,
                    Ordering::Equal => {
                        wrote = true;
                        Some(&mut *dst)
                    }
                    Ordering::Greater => {
                        extra.resize(converter.output.width * converter.output.height, 0);
                        Some(extra.as_mut_slice())
                    }
                };
                converter
                    .convert(y, size, stride, bypass_range, out)
                    .map_err(|e| DecodeError::Other(e.to_string()))?;
                if idx > target_idx {
                    overflow.push_back((idx, extra));
                }
                Ok(())
            };
            let result = if let Some(pkt) = self.packets.as_ref().get(self.sent) {
                self.sent += 1;
                self.decoder
                    .decode_packet(pkt.data.as_ref(), pkt.t, &mut on_plane)
            } else if !self.flushed {
                self.flushed = true;
                self.decoder.flush(&mut on_plane)
            } else {
                return Ok(false);
            };
            result.map_err(|e| e.to_string())?;
        }
        Ok(true)
    }
}

fn open_streams<P: AsRef<[Packet]>>(
    videos: Vec<P>,
    codecs: &[VideoCodec],
    resolution_wh: &[(usize, usize)],
    downscale: u32,
    pref: DecoderPref,
) -> Result<Vec<CameraStream<P>>, String> {
    if videos.len() != codecs.len() || videos.len() != resolution_wh.len() {
        return Err("camera metadata length mismatch".into());
    }
    let converters = build_converters(resolution_wh, downscale)?;
    videos
        .into_iter()
        .zip(codecs)
        .zip(converters)
        .enumerate()
        .map(|(cam, ((packets, &codec), converter))| {
            let first = packets
                .as_ref()
                .first()
                .ok_or_else(|| format!("camera {cam} has no video packets"))?;
            let decoder = open_decoder(cam, codec, first.data.as_ref(), pref)?;
            Ok(CameraStream {
                decoder,
                codec,
                converter,
                packets,
                sent: 0,
                decoded: 0,
                flushed: false,
                overflow: VecDeque::new(),
            })
        })
        .collect()
}

/// Decode the frameset's target frame of every camera into `buf` (`cam_0 || cam_1 || ...`).
fn decode_frameset<P: AsRef<[Packet]>>(
    streams: &mut [CameraStream<P>],
    set: &Frameset,
    buf: &mut [u8],
) -> Result<(), String> {
    let mut cam_off = 0usize;
    for (cam, stream) in streams.iter_mut().enumerate() {
        let plane_bytes = stream.converter.output.width * stream.converter.output.height;
        let target_idx = set.1[cam];
        stream
            .decode_target(target_idx, &mut buf[cam_off..cam_off + plane_bytes])
            .map_err(|err| format!("cam {cam} pkt {target_idx}: {err}"))?;
        cam_off += plane_bytes;
    }
    Ok(())
}

/// Spawn a bounded-memory streaming decoder thread for all cameras of a catalog segment.
/// Keeps at most 4 decoded framesets in flight so stereo/multi-camera sequences stay bounded in RAM.
pub fn spawn_streaming_decoder(
    videos: Vec<Vec<Packet>>,
    framesets: Vec<Frameset>,
    codecs: Vec<VideoCodec>,
    resolution_wh: Vec<(usize, usize)>,
    downscale: u32,
    pref: DecoderPref,
) -> Result<ChannelReader, String> {
    let mut streams = open_streams(videos, &codecs, &resolution_wh, downscale, pref)?;
    let frame_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();
    let (tx, rx) = sync_channel::<Result<Vec<u8>, String>>(4);
    let (recycle_tx, recycle_rx) = sync_channel::<Vec<u8>>(5);
    std::thread::Builder::new()
        .name("slam-catalog-decode".into())
        .spawn(move || {
            for set in &framesets {
                let mut buf = recycle_rx
                    .try_recv()
                    .ok()
                    .filter(|v| v.len() == frame_bytes)
                    .unwrap_or_else(|| vec![0u8; frame_bytes]);
                let result = decode_frameset(&mut streams, set, &mut buf).map(|()| buf);
                let failed = result.is_err();
                if tx.send(result).is_err() || failed {
                    return;
                }
            }
        })
        .map_err(|e| format!("spawn catalog decoder: {e}"))?;
    Ok(ChannelReader {
        rx,
        recycle: recycle_tx,
        current: Vec::new(),
        offset: 0,
    })
}

/// Decode all selected framesets of a catalog segment into one contiguous gray8 buffer (`framesets * sum(w*h)`).
pub fn decode_to_memory(
    videos: &[Vec<Packet>],
    framesets: &[Frameset],
    codecs: &[VideoCodec],
    resolution_wh: &[(usize, usize)],
    downscale: u32,
    pref: DecoderPref,
) -> Result<Vec<u8>, String> {
    let mut streams = open_streams(
        videos.iter().collect(),
        codecs,
        resolution_wh,
        downscale,
        pref,
    )?;
    let frame_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();
    let total_bytes = frame_bytes
        .checked_mul(framesets.len())
        .ok_or_else(|| "clip size overflow".to_owned())?;
    let mut pixels = vec![0u8; total_bytes];
    // `max(1)`: with no cameras the buffer is empty and there is nothing to decode.
    for (set, frame) in framesets
        .iter()
        .zip(pixels.chunks_exact_mut(frame_bytes.max(1)))
    {
        decode_frameset(&mut streams, set, frame)?;
    }
    for (cam, stream) in streams.iter_mut().enumerate() {
        stream.drain().map_err(|e| format!("camera {cam}: {e}"))?;
    }
    Ok(pixels)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Read as _;

    #[test]
    fn channel_reader_recycles_buffers_across_reads() {
        let (tx, rx) = sync_channel(2);
        let (recycle_tx, recycle_rx) = sync_channel(2);
        tx.send(Ok(vec![1, 2, 3, 4])).unwrap();
        tx.send(Ok(vec![5, 6, 7, 8])).unwrap();
        drop(tx);
        let mut reader = ChannelReader {
            rx,
            recycle: recycle_tx,
            current: Vec::new(),
            offset: 0,
        };
        let mut out = [0u8; 8];
        reader.read_exact(&mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(recycle_rx.try_recv().unwrap().len(), 4);
    }

    #[cfg(feature = "catalog-decode-openh264")]
    #[test]
    fn h264_streaming_and_memory_decode_match_and_preserve_native_luma() {
        let pkt = || Packet {
            t: 0,
            data: include_bytes!(
                "../../../../../kornia-staging/crates/kornia-staging-io/tests/data/black-16.h264"
            )
            .to_vec()
            .into(),
        };
        for downscale in [1u32, 2] {
            let side = 16 / downscale as usize;
            let mem = decode_to_memory(
                &[vec![pkt()]],
                &[(0, vec![0])],
                &[VideoCodec::H264],
                &[(side, side)],
                downscale,
                DecoderPref::Sw,
            )
            .unwrap();
            assert_eq!(mem, vec![16; side * side]);

            let mut reader = spawn_streaming_decoder(
                vec![vec![pkt()]],
                vec![(0, vec![0])],
                vec![VideoCodec::H264],
                vec![(side, side)],
                downscale,
                DecoderPref::Sw,
            )
            .unwrap();
            let mut streamed = vec![0u8; side * side];
            reader.read_exact(&mut streamed).unwrap();
            assert_eq!(streamed, mem);
        }
        // Three packets, two selected frames: the memory path drains the unselected tail frame.
        let picks = [(0, vec![0]), (1, vec![2])];
        let mem = decode_to_memory(
            &[(0..3).map(|_| pkt()).collect()],
            &picks,
            &[VideoCodec::H264],
            &[(16, 16)],
            1,
            DecoderPref::Sw,
        )
        .unwrap();
        assert_eq!(mem, vec![16; 2 * 256]);
        let truncated = [(0, vec![0]), (1, vec![3])];
        assert!(
            decode_to_memory(
                &[(0..3).map(|_| pkt()).collect()],
                &truncated,
                &[VideoCodec::H264],
                &[(16, 16)],
                1,
                DecoderPref::Sw,
            )
            .is_err()
        );
    }

    #[test]
    fn backends_order_is_explicit_by_platform_and_preference() {
        for codec in [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265] {
            let hw = backends(codec, DecoderPref::Hw);
            #[cfg(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox"))]
            assert_eq!(hw.unwrap(), vec![Backend::VideoToolbox]);
            #[cfg(not(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox")))]
            assert!(hw.unwrap_err().contains("Apple VideoToolbox"));
        }

        // Sw never selects VideoToolbox and preserves explicit CPU priority (Dav1d -> Rav1d, OpenH264, Ffmpeg).
        let sw_h265 = backends(VideoCodec::H265, DecoderPref::Sw);
        #[cfg(all(unix, feature = "catalog-decode-ffmpeg"))]
        assert_eq!(sw_h265.unwrap(), vec![Backend::Ffmpeg]);
        #[cfg(not(all(unix, feature = "catalog-decode-ffmpeg")))]
        assert!(sw_h265.unwrap_err().contains("H.265"));

        #[cfg(all(target_vendor = "apple", feature = "catalog-decode-videotoolbox"))]
        for codec in [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265] {
            assert_eq!(
                backends(codec, DecoderPref::Auto).unwrap()[0],
                Backend::VideoToolbox,
                "Apple Auto must prefer VideoToolbox first regardless of compiled CPU features"
            );
        }

        #[cfg(all(
            not(target_vendor = "apple"),
            unix,
            feature = "catalog-decode-dav1d",
            feature = "catalog-decode-rav1d"
        ))]
        assert_eq!(
            backends(VideoCodec::Av1, DecoderPref::Auto).unwrap(),
            vec![Backend::Dav1d, Backend::Rav1d]
        );

        #[cfg(all(not(target_vendor = "apple"), feature = "catalog-decode-openh264"))]
        assert_eq!(
            backends(VideoCodec::H264, DecoderPref::Auto).unwrap(),
            vec![Backend::OpenH264]
        );
    }

    #[cfg(feature = "catalog-decode-rav1d")]
    #[test]
    fn av1_streaming_and_memory_decode_match_across_limited_and_full_range() {
        for (bytes, expected_luma) in [
            (
                include_bytes!(
                    "../../../../../kornia-staging/crates/kornia-staging-io/tests/data/black-16.obu"
                )
                .as_slice(),
                0u8, // limited-range 16 expands to 0
            ),
            (
                include_bytes!(
                    "../../../../../kornia-staging/crates/kornia-staging-io/tests/data/black-16-full.obu"
                )
                .as_slice(),
                16u8, // full-range 16 passes through untouched
            ),
        ] {
            let pkt = || Packet {
                t: 0,
                data: bytes.to_vec().into(),
            };
            let mem = decode_to_memory(
                &[vec![pkt()]],
                &[(0, vec![0])],
                &[VideoCodec::Av1],
                &[(16, 16)],
                1,
                DecoderPref::Sw,
            )
            .unwrap();
            assert_eq!(mem, vec![expected_luma; 256]);
            let mut reader = spawn_streaming_decoder(
                vec![vec![pkt()]],
                vec![(0, vec![0])],
                vec![VideoCodec::Av1],
                vec![(16, 16)],
                1,
                DecoderPref::Sw,
            )
            .unwrap();
            let mut streamed = vec![0u8; 256];
            reader.read_exact(&mut streamed).unwrap();
            assert_eq!(streamed, mem);
        }
    }
}
