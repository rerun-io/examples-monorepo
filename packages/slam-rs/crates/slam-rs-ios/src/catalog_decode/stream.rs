//! Bounded-memory streaming channel reader and pipelined decoder worker.

#[cfg(target_vendor = "apple")]
use super::CameraDecoder;
#[cfg(target_vendor = "apple")]
use super::rav1d::Rav1dCameraDecoder;
#[cfg(target_vendor = "apple")]
use super::vt::VtCameraDecoder;
use kornia_image::ImageSize;
use slam_rs::catalog::luma::LumaConverter;
use slam_rs::catalog::reader::Packet;
use slam_rs::catalog::{Frameset, VideoCodec};
use std::io;
#[cfg(target_vendor = "apple")]
use std::sync::mpsc::sync_channel;
use std::sync::mpsc::{Receiver, SyncSender};

/// Video decoder selection for catalog streaming.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoderPref {
    /// Apple VideoToolbox hardware decode with automatic `re_rav1d` AV1 fallback.
    #[default]
    Auto,
    /// Require Apple VideoToolbox hardware decode (error if unavailable).
    Hw,
    /// Use pure-Rust `re_rav1d` software decode for AV1 streams.
    Sw,
}

/// Bounded-memory streaming reader that feeds decoded framesets (`cam_0 || cam_1 || ...`) to `PixelSource::Stream`.
pub struct ChannelReader {
    rx: Receiver<Result<Vec<u8>, String>>,
    recycle: Option<SyncSender<Vec<u8>>>,
    current: Vec<u8>,
    offset: usize,
    _worker: Option<std::thread::JoinHandle<()>>,
}

impl ChannelReader {
    #[cfg_attr(
        all(not(target_vendor = "apple"), not(feature = "catalog-cpu-decode")),
        allow(dead_code)
    )]
    pub(crate) fn new(
        rx: Receiver<Result<Vec<u8>, String>>,
        recycle: Option<SyncSender<Vec<u8>>>,
        worker: Option<std::thread::JoinHandle<()>>,
    ) -> Self {
        Self {
            rx,
            recycle,
            current: Vec::new(),
            offset: 0,
            _worker: worker,
        }
    }
}

impl io::Read for ChannelReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while self.offset >= self.current.len() {
            if !self.current.is_empty()
                && let Some(recycle) = &self.recycle
            {
                let old = std::mem::take(&mut self.current);
                let _ = recycle.try_send(old);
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

#[cfg(target_vendor = "apple")]
fn open_apple_decoders(
    videos: &[Vec<Packet>],
    codecs: &[VideoCodec],
    converters: &[LumaConverter],
    pref: DecoderPref,
) -> Result<Vec<Box<dyn CameraDecoder>>, String> {
    let mut decoders: Vec<Box<dyn CameraDecoder>> = Vec::with_capacity(videos.len());
    for (cam, video) in videos.iter().enumerate() {
        let first = video
            .first()
            .ok_or_else(|| format!("camera {cam} has no video packets"))?;
        let dec: Box<dyn CameraDecoder> = if codecs[cam] == VideoCodec::Av1
            && pref == DecoderPref::Sw
        {
            eprintln!("SLAMIOS catalog decoder cam={cam} codec=Av1 backend=re_rav1d");
            Box::new(Rav1dCameraDecoder::new(converters[cam])?)
        } else {
            match VtCameraDecoder::new(codecs[cam], first.data.as_ref(), converters[cam]) {
                Ok(vt) => {
                    eprintln!(
                        "SLAMIOS catalog decoder cam={cam} codec={:?} vt_hw={}",
                        codecs[cam],
                        vt.using_hw()
                    );
                    Box::new(vt)
                }
                Err(err) if codecs[cam] == VideoCodec::Av1 && pref != DecoderPref::Hw => {
                    eprintln!(
                        "SLAMIOS catalog decoder cam={cam} codec=Av1 vt_failed=({err}) fallback=re_rav1d"
                    );
                    Box::new(Rav1dCameraDecoder::new(converters[cam])?)
                }
                Err(err) => return Err(err),
            }
        };
        decoders.push(dec);
    }
    Ok(decoders)
}

#[cfg(target_vendor = "apple")]
fn spawn_decoder_worker(
    mut decoders: Vec<Box<dyn CameraDecoder>>,
    videos: Vec<Vec<Packet>>,
    framesets: Vec<Frameset>,
    resolution_wh: Vec<(usize, usize)>,
    frame_bytes: usize,
) -> Result<ChannelReader, String> {
    let (tx, rx) = sync_channel::<Result<Vec<u8>, String>>(4);
    let (recycle_tx, recycle_rx) = sync_channel::<Vec<u8>>(5);
    let worker = std::thread::Builder::new()
        .name("slam-vt-decode".into())
        .spawn(move || {
            let mut pkt_cursors = vec![0usize; videos.len()];
            for set in &framesets {
                let mut buf = recycle_rx
                    .try_recv()
                    .ok()
                    .filter(|v| v.len() == frame_bytes)
                    .unwrap_or_else(|| vec![0u8; frame_bytes]);
                let mut cam_off = 0usize;
                let mut failed = None;
                for (cam, &(w, h)) in resolution_wh.iter().enumerate() {
                    let target_idx = set.1[cam];
                    while pkt_cursors[cam] < target_idx {
                        let idx = pkt_cursors[cam];
                        if let Err(err) = decoders[cam].decode_one(&videos[cam][idx], None) {
                            failed = Some(format!("cam {cam} skip pkt {idx}: {err}"));
                            break;
                        }
                        pkt_cursors[cam] += 1;
                    }
                    if failed.is_some() {
                        break;
                    }
                    let plane = &mut buf[cam_off..cam_off + w * h];
                    if let Err(err) =
                        decoders[cam].decode_one(&videos[cam][target_idx], Some(plane))
                    {
                        failed = Some(format!("cam {cam} pkt {target_idx}: {err}"));
                        break;
                    }
                    pkt_cursors[cam] = target_idx + 1;
                    cam_off += w * h;
                }
                if let Some(err) = failed {
                    let _ = tx.send(Err(err));
                    return;
                }
                if tx.send(Ok(buf)).is_err() {
                    return;
                }
            }
        })
        .map_err(|e| format!("spawn vt decoder: {e}"))?;
    Ok(ChannelReader::new(rx, Some(recycle_tx), Some(worker)))
}

/// Spawn a bounded-memory streaming decoder thread for all cameras of a catalog segment.
/// Keeps at most 4 decoded framesets in flight so stereo sequences stay well under iOS jetsam limits.
pub fn spawn_streaming_decoder(
    videos: Vec<Vec<Packet>>,
    framesets: Vec<Frameset>,
    codecs: Vec<VideoCodec>,
    resolution_wh: Vec<(usize, usize)>,
    downscale: u32,
    decoder_pref: DecoderPref,
) -> Result<ChannelReader, String> {
    if videos.len() != codecs.len() || videos.len() != resolution_wh.len() {
        return Err("camera metadata length mismatch".into());
    }
    let converters: Vec<LumaConverter> = resolution_wh
        .iter()
        .map(|&(w, h)| {
            LumaConverter::new(
                ImageSize {
                    width: w,
                    height: h,
                },
                downscale as usize,
            )
            .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    let frame_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();

    #[cfg(target_vendor = "apple")]
    {
        let decoders = open_apple_decoders(&videos, &codecs, &converters, decoder_pref)?;
        spawn_decoder_worker(decoders, videos, framesets, resolution_wh, frame_bytes)
    }

    #[cfg(all(not(target_vendor = "apple"), feature = "catalog-cpu-decode"))]
    {
        let _ = decoder_pref;
        super::cpu::spawn_cpu_decoder(
            videos,
            framesets,
            codecs,
            resolution_wh,
            converters,
            frame_bytes,
        )
    }

    #[cfg(all(not(target_vendor = "apple"), not(feature = "catalog-cpu-decode")))]
    {
        let _ = (
            videos,
            framesets,
            codecs,
            converters,
            frame_bytes,
            decoder_pref,
        );
        Err(
            "catalog video decoding requires Apple VideoToolbox or feature `catalog-cpu-decode`"
                .into(),
        )
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Read as _;
    use std::sync::mpsc::sync_channel;

    #[test]
    fn channel_reader_recycles_buffers_across_reads() {
        let (tx, rx) = sync_channel(2);
        let (recycle_tx, recycle_rx) = sync_channel(2);
        tx.send(Ok(vec![1, 2, 3, 4])).unwrap();
        tx.send(Ok(vec![5, 6, 7, 8])).unwrap();
        drop(tx);
        let mut reader = ChannelReader::new(rx, Some(recycle_tx), None);
        let mut out = [0u8; 8];
        reader.read_exact(&mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(recycle_rx.try_recv().unwrap().len(), 4);
    }
}
