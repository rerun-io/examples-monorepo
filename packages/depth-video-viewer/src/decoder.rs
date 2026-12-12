//! AV1 and native H.265 → full-bit-depth luma, and seeking within a stream of samples.
//!
//! Out-of-tree scaffolding: deleted once `DepthVideoStream` ships in Rerun, where `re_video` would gain a raw-luma
//! decode output instead.
//!
//! rav1d decodes 10-bit streams in every build; stock `re_video` then right-shifts the samples to 8 bits
//! (`decode/av1.rs:295-297`, TODO #7594). Here the Y plane is copied as is, so every 10-bit code comes back exact.
//! Decoding is synchronous: a seek decodes from the nearest keyframe, and playing forward continues from the last
//! decoded sample. The canonical web viewer runs the same decoder in wasm32 (one thread, no asm), so depth codes are
//! exact there too.

use re_rav1d::dav1d;
use re_viewer::external::re_sdk_types::encodings::Blob;
use std::sync::Arc;

// rav1d's 16-bit planes are native-endian and `L16` textures are little-endian, so the rows are copied unchanged.
const _: () = assert!(
    cfg!(target_endian = "little"),
    "needs a little-endian target"
);

#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("AV1 decoder: {0}")]
    Dav1d(#[from] dav1d::Error),
    #[error("the AV1 sample produced no picture")]
    NoPicture,
    #[error("an AV1 sample of zero bytes")]
    EmptySample,
    #[error("unsupported luma bit depth {0}")]
    BitDepth(usize),
    #[error("no keyframe within {0} samples before this one")]
    NoKeyframe(usize),
    #[error("{0}")]
    Mapping(String),
    #[cfg(target_arch = "wasm32")]
    #[error("H.265 is native-only: the web viewer cannot decode raw H.265 luma")]
    NativeOnly,
    #[error("unsupported luma codec {0:?}")]
    Unsupported(Codec),
    #[cfg(not(target_arch = "wasm32"))]
    #[error("H.265 decoder: {0}")]
    Ffmpeg(String),
    #[cfg(not(target_arch = "wasm32"))]
    #[error("H.265 decoder: cannot run ffmpeg: {0}")]
    Io(#[from] std::io::Error),
}

/// One decoded depth frame: the coded luma values as packed bytes for 8 bits, little-endian `u16` otherwise.
pub struct LumaFrame {
    pub width: u32,
    pub height: u32,
    /// Coded bits per sample (8, 10 or 12).
    pub bit_depth: u8,
    pub data: Blob,
}

/// rav1d with 16-bit pixels, handing back the Y plane of each picture.
pub struct LumaDecoder {
    decoder: dav1d::Decoder,
}

impl LumaDecoder {
    pub fn new() -> Result<Self, DecodeError> {
        let mut settings = dav1d::Settings::new();
        // Like re_video: prefer frames over error messages, and output each picture right away.
        settings.set_strict_std_compliance(false);
        settings.set_max_frame_delay(1);
        // wasm32 has no threads (spawning one panics); natively rav1d picks its own count.
        #[cfg(target_arch = "wasm32")]
        settings.set_n_threads(1);
        Ok(Self {
            decoder: dav1d::Decoder::with_settings(&settings)?,
        })
    }

    /// Drop all decoder state; the next sample must be a keyframe.
    pub fn reset(&mut self) {
        self.decoder.flush();
    }

    /// Decode one temporal unit and return the picture it shows.
    pub fn decode<D: AsRef<[u8]> + Send + Sync + 'static>(
        &mut self,
        sample: D,
    ) -> Result<dav1d::Picture, DecodeError> {
        re_tracing::profile_function!();
        // rav1d aborts the process on an empty buffer.
        if sample.as_ref().is_empty() {
            return Err(DecodeError::EmptySample);
        }
        let mut shown = None;
        match self.decoder.send_data(sample, None, None, None) {
            Ok(()) => {}
            Err(dav1d::Error::Again) => loop {
                // The decoder is full: drain pictures until it takes the rest of the data.
                self.drain(&mut shown)?;
                match self.decoder.send_pending_data() {
                    Ok(()) => break,
                    Err(dav1d::Error::Again) => {}
                    Err(err) => return Err(err.into()),
                }
            },
            Err(err) => return Err(err.into()),
        }
        self.drain(&mut shown)?;
        shown.ok_or(DecodeError::NoPicture)
    }

    fn drain(&mut self, shown: &mut Option<dav1d::Picture>) -> Result<(), DecodeError> {
        loop {
            match self.decoder.get_picture() {
                Ok(picture) => *shown = Some(picture),
                Err(dav1d::Error::Again) => return Ok(()),
                Err(err) => return Err(err.into()),
            }
        }
    }
}

/// Copy the Y plane without its row padding at its native width.
pub fn luma_frame(picture: &dav1d::Picture) -> Result<LumaFrame, DecodeError> {
    let bits = picture
        .bits_per_component()
        .map_or_else(|| picture.bit_depth(), |bpc| bpc.0);
    if !(8..=16).contains(&bits) {
        return Err(DecodeError::BitDepth(bits));
    }
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let stride = picture.stride(dav1d::PlanarImageComponent::Y) as usize;
    let plane = picture.plane(dav1d::PlanarImageComponent::Y);
    let row_bytes = width * if bits == 8 { 1 } else { 2 };
    let mut data = Vec::with_capacity(row_bytes * height);
    for row in plane.chunks(stride).take(height) {
        data.extend_from_slice(&row[..row_bytes]);
    }
    Ok(LumaFrame {
        width: picture.width(),
        height: picture.height(),
        bit_depth: bits as u8,
        data: data.into(),
    })
}

pub use re_viewer::external::re_sdk_types::components::VideoCodec as Codec;

pub fn is_keyframe(codec: Codec, sample: &[u8]) -> bool {
    match codec {
        Codec::AV1 => re_video::is_start_of_gop(sample, re_video::VideoCodec::AV1).unwrap_or(false),
        // Rerun 0.44 misses x265 random access points. Both lengths of Annex B start code end in 00 00 01.
        Codec::H265 => sample
            .windows(5)
            .any(|nal| nal[..3] == [0, 0, 1] && (16..=21).contains(&(nal[3] >> 1))),
        _ => false,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn ffmpeg_luma<K, D: AsRef<[u8]>>(samples: &[Sample<K, D>]) -> Result<LumaFrame, DecodeError> {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    // Y4M carries the native plane layout in a header, so we never parse diagnostics or ask for a pixel conversion.
    // Drop preroll inside FFmpeg to bound memory even for a long GOP. Extra frames must still fail the size check.
    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-noauto_conversion_filters",
            "-threads",
            "2",
            "-f",
            "hevc",
            "-i",
            "pipe:0",
            "-vf",
            &format!("select=gte(n\\,{})", samples.len() - 1),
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
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| DecodeError::Ffmpeg("missing stdin".into()))?;
    // The child may fill its output pipe while we are still sending input.
    let input: Vec<_> = samples.iter().map(|s| s.data.as_ref()).collect();
    let (result, written) = std::thread::scope(|scope| -> Result<_, DecodeError> {
        let writer = std::thread::Builder::new()
            .name("hevc-input".into())
            .spawn_scoped(scope, move || {
                input.into_iter().try_for_each(|unit| stdin.write_all(unit))
            })?;
        let result = child.wait_with_output();
        let written = writer
            .join()
            .map_err(|_err| DecodeError::Ffmpeg("input thread failed".into()))?;
        Ok((result, written))
    })?;
    let output = result?;
    if !output.status.success() {
        return Err(DecodeError::Ffmpeg(format!(
            "{}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    written?;
    y4m_luma(&output.stdout)
}

#[cfg(not(target_arch = "wasm32"))]
fn y4m_luma(output: &[u8]) -> Result<LumaFrame, DecodeError> {
    let invalid = || DecodeError::Ffmpeg("expected one complete Y4M frame".into());
    let end = output
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(invalid)?;
    let header = std::str::from_utf8(&output[..end]).map_err(|_err| invalid())?;
    let field = |tag| {
        header
            .split_whitespace()
            .find_map(|s| s.strip_prefix(tag))
            .ok_or_else(invalid)
    };
    let width = field('W')?.parse::<u32>().map_err(|_err| invalid())?;
    let height = field('H')?.parse::<u32>().map_err(|_err| invalid())?;
    let (bits, chroma) = match field('C')? {
        "mono" => (8, false),
        "mono10" => (10, false),
        "mono12" => (12, false),
        "420" | "420jpeg" | "420mpeg2" | "420paldv" => (8, true),
        "420p10" => (10, true),
        "420p12" => (12, true),
        fmt => return Err(DecodeError::Ffmpeg(format!("unsupported Y4M format {fmt}"))),
    };
    let data = output[end + 1..]
        .strip_prefix(b"FRAME\n")
        .ok_or_else(invalid)?;
    let (w, h) = (width as usize, height as usize);
    let bytes = if bits == 8 { 1 } else { 2 };
    let luma = w * h * bytes;
    let uv = if chroma {
        2 * w.div_ceil(2) * h.div_ceil(2) * bytes
    } else {
        0
    };
    if luma == 0 || data.len() != luma + uv {
        return Err(invalid());
    }
    Ok(LumaFrame {
        width,
        height,
        bit_depth: bits,
        data: data[..luma].to_vec().into(),
    })
}

/// One encoded sample of a stream. A stream is a slice of these in decode order: sorted by time, then row id.
pub struct Sample<K, D> {
    pub key: K,
    pub data: D,
}

/// The sample that shows at `time`: the last one at or before it. Several samples may share a time point.
pub fn latest_at<T: Ord + Copy, R, D>(samples: &[Sample<(T, R), D>], time: T) -> Option<usize> {
    samples
        .partition_point(|sample| sample.key.0 <= time)
        .checked_sub(1)
}

/// The longest run of samples a seek may decode before it gives up looking for a keyframe.
pub const MAX_GOP: usize = 1000;

/// A decoder that shows any sample of one stream: it remembers the last decoded sample, so playing
/// forward decodes one sample per frame, and a seek decodes from the keyframe at or before the target.
pub struct StreamDecoder<K> {
    av1: Option<LumaDecoder>,
    last: Option<(K, Arc<LumaFrame>)>,
}

impl<K: Copy + Eq> StreamDecoder<K> {
    pub fn new(codec: Codec) -> Result<Self, DecodeError> {
        let av1 = match codec {
            Codec::AV1 => Some(LumaDecoder::new()?),
            #[cfg(not(target_arch = "wasm32"))]
            Codec::H265 => None,
            #[cfg(target_arch = "wasm32")]
            Codec::H265 => return Err(DecodeError::NativeOnly),
            _ => return Err(DecodeError::Unsupported(codec)),
        };
        Ok(Self { av1, last: None })
    }

    pub fn codec(&self) -> Codec {
        if self.av1.is_some() {
            Codec::AV1
        } else {
            Codec::H265
        }
    }

    /// The last decoded frame, the one `frame` returns again for the same sample.
    pub fn last(&self) -> Option<&LumaFrame> {
        self.last.as_ref().map(|(_, frame)| frame.as_ref())
    }

    /// Forget the last decoded sample, so the next `frame` decodes from a keyframe: its history may have changed.
    pub fn forget(&mut self) {
        self.last = None;
    }

    /// The frame that `samples[target]` shows.
    pub fn frame<D: AsRef<[u8]> + Clone + Send + Sync + 'static>(
        &mut self,
        samples: &[Sample<K, D>],
        target: usize,
    ) -> Result<Arc<LumaFrame>, DecodeError> {
        if let Some((key, frame)) = &self.last
            && *key == samples[target].key
        {
            return Ok(frame.clone());
        }
        let last_key = self.last.take().map(|(key, _)| key);

        // Walk back to the first sample that can start the decode: a keyframe (restart there),
        // or the sample after the one decoded last (continue from the decoder's state).
        let mut start = target;
        let restart = loop {
            if is_keyframe(self.codec(), samples[start].data.as_ref()) {
                break true;
            }
            if start == 0 || target - start + 1 >= MAX_GOP {
                return Err(DecodeError::NoKeyframe(target - start + 1));
            }
            if self.av1.is_some() && Some(samples[start - 1].key) == last_key {
                break false;
            }
            start -= 1;
        };

        let Some(decoder) = &mut self.av1 else {
            #[cfg(target_arch = "wasm32")]
            return Err(DecodeError::NativeOnly);
            #[cfg(not(target_arch = "wasm32"))]
            {
                let frame = Arc::new(ffmpeg_luma(&samples[start..=target])?);
                self.last = Some((samples[target].key, frame.clone()));
                return Ok(frame);
            }
        };
        if restart {
            decoder.reset();
        }
        // Only the target's picture is copied out; the samples before it only build the reference state.
        let mut picture = None;
        for sample in &samples[start..=target] {
            match decoder.decode(sample.data.clone()) {
                Ok(decoded) => picture = Some(decoded),
                Err(err) => {
                    // Unknown reference state: the next request restarts at a keyframe.
                    decoder.reset();
                    return Err(err);
                }
            }
        }
        let frame = Arc::new(luma_frame(&picture.ok_or(DecodeError::NoPicture)?)?);
        self.last = Some((samples[target].key, frame.clone()));
        Ok(frame)
    }
}

/// The test stream: 24 frames of 32x16 AV1 Main 10-bit monochrome lossless, keyframes at 0, 10 and 20, made with
/// `depth_video_viewer.encode.encode_av1` (libaom); the codes are `(37 x + 101 y + 53 f) % 1024`.
#[cfg(test)]
pub mod testdata {
    use super::LumaFrame;

    const STREAM: &[u8] = include_bytes!("testdata/ramp_32x16_24f_gop10.ivf");
    pub const FRAMES: usize = 24;

    pub fn expected(f: usize) -> Vec<u16> {
        (0..16)
            .flat_map(|y| (0..32).map(move |x| ((37 * x + 101 * y + 53 * f) % 1024) as u16))
            .collect()
    }

    pub fn codes(frame: &LumaFrame) -> Vec<u16> {
        frame
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .collect()
    }

    /// The temporal units of the IVF file, in order.
    pub fn units() -> Vec<Vec<u8>> {
        let mut pos = usize::from(u16::from_le_bytes([STREAM[6], STREAM[7]]));
        let mut out = Vec::new();
        while pos < STREAM.len() {
            let size = u32::from_le_bytes(STREAM[pos..pos + 4].try_into().unwrap()) as usize;
            out.push(STREAM[pos + 12..pos + 12 + size].to_vec());
            pos += 12 + size;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testdata::{FRAMES, codes, expected, units};
    use super::*;

    /// The fixture's samples with `key(frame index)` as keys.
    fn samples<K>(key: impl Fn(usize) -> K) -> Vec<Sample<K, Vec<u8>>> {
        units()
            .into_iter()
            .enumerate()
            .map(|(f, data)| Sample { key: key(f), data })
            .collect()
    }

    /// An eight-bit decode would truncate the high bits of these codes.
    #[test]
    fn decodes_the_exact_10_bit_codes() {
        let samples = samples(|f| f);
        assert_eq!(samples.len(), FRAMES);
        let mut decoder = LumaDecoder::new().unwrap();
        for (f, sample) in samples.iter().enumerate() {
            let frame = luma_frame(&decoder.decode(sample.data.clone()).unwrap()).unwrap();
            assert_eq!((frame.width, frame.height, frame.bit_depth), (32, 16, 10));
            assert_eq!(codes(&frame), expected(f), "frame {f}");
        }
    }

    /// Forward steps, a jump into another GOP, a backward seek and a repeat all show the right frame.
    #[test]
    fn seeks_show_the_requested_frame() {
        let samples = samples(|f| f);
        let mut decoder = StreamDecoder::new(Codec::AV1).unwrap();
        for target in [15, 16, 19, 23, 3, 3, 12, 0, 9] {
            let frame = decoder.frame(&samples, target).unwrap();
            assert_eq!(codes(&frame), expected(target), "frame {target}");
        }
    }

    /// Two samples per time point, keyframes sharing their time with the next frame: the time cursor
    /// shows the later row, and decoding it still starts at the keyframe of the same time.
    #[test]
    fn samples_sharing_a_time_point() {
        let samples = samples(|f| (f / 2, f));
        let mut decoder = StreamDecoder::new(Codec::AV1).unwrap();
        for (time, frame) in [(5, 11), (0, 1), (10, 21), (6, 13)] {
            let target = latest_at(&samples, time).unwrap();
            assert_eq!(target, frame);
            let decoded = decoder.frame(&samples, target).unwrap();
            assert_eq!(codes(&decoded), expected(frame), "time {time}");
        }
        assert_eq!(latest_at(&samples[1..], 0), Some(0));
        assert!(latest_at(&samples[2..], 0).is_none());
    }

    /// Seeking before the first keyframe must not use uninitialized reference pictures.
    #[test]
    fn a_stream_without_keyframe_is_an_error() {
        let samples = samples(|f| f);
        let mut decoder = StreamDecoder::new(Codec::AV1).unwrap();
        let result = decoder.frame(&samples[1..], 4);
        assert!(matches!(result, Err(DecodeError::NoKeyframe(5))));
    }

    /// A decoder that scales limited-range values or strips high bits corrupts lossless class IDs and depth.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn hevc_returns_native_luma() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};
        for (format, bits) in [
            ("gray", 8),
            ("gray10le", 10),
            ("gray12le", 12),
            ("yuv420p", 8),
            ("yuvj420p", 8),
            ("yuv420p10le", 10),
            ("yuv420p12le", 12),
        ] {
            let mut child = Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    format,
                    "-s",
                    "64x64",
                    "-i",
                    "-",
                    "-c:v",
                    "libx265",
                    "-x265-params",
                    "lossless=1:bframes=0:aud=1:pools=1:log-level=error",
                    "-f",
                    "hevc",
                    "-",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut input = Vec::new();
            for i in 0..4096_u16 {
                if bits == 8 {
                    input.push(i as u8);
                } else {
                    input.extend_from_slice(&(i % (1 << bits)).to_le_bytes());
                }
            }
            let expected = input.clone();
            if format.starts_with("yuv") {
                input.resize(input.len() * 3 / 2, 0);
            }
            // A second picture forces a seek to decode a reference frame before the requested luma.
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(&input).unwrap();
            input[0] = 77;
            stdin.write_all(&input).unwrap();
            drop(stdin);
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success());
            let mut decoder = StreamDecoder::new(Codec::H265).unwrap();
            let split = output
                .stdout
                .windows(6)
                .rposition(|w| w == [0, 0, 0, 1, 70, 1])
                .unwrap();
            let samples = [
                Sample {
                    key: 0,
                    data: output.stdout[..split].to_vec(),
                },
                Sample {
                    key: 1,
                    data: output.stdout[split..].to_vec(),
                },
            ];
            let mut second = expected.clone();
            second[0] = 77;
            for (target, pixels) in [(1, &second), (0, &expected), (1, &second)] {
                let frame = decoder.frame(&samples, target).unwrap();
                assert_eq!(frame.bit_depth, bits);
                assert_eq!(frame.data.as_ref() as &[u8], pixels, "{format}");
            }
        }
    }

    /// Truncating chroma or accepting two frames as one would silently select the wrong luma.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rejects_partial_and_extra_frames() {
        let mut output = b"YUV4MPEG2 W2 H2 C420jpeg\nFRAME\n12345".to_vec();
        assert!(y4m_luma(&output).is_err());
        output.push(6);
        assert_eq!(y4m_luma(&output).unwrap().data.as_ref() as &[u8], b"1234");
        output.extend_from_slice(b"FRAME\n654321");
        assert!(y4m_luma(&output).is_err());
    }
}
