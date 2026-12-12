//! Stock video decoding shifts samples to 8 bits, losing depth codes.
use re_rav1d::dav1d;
use re_viewer::external::re_sdk_types::encodings::Blob;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// rav1d's 16-bit planes are native-endian and `L16` textures are little-endian, so the rows are copied unchanged.
const _: () = assert!(cfg!(target_endian = "little"));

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

pub struct LumaFrame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub data: Blob,
}

struct LumaDecoder(dav1d::Decoder);

impl LumaDecoder {
    pub fn new() -> Result<Self, DecodeError> {
        let mut settings = dav1d::Settings::new();
        // Like re_video: prefer frames over error messages, and output each picture right away.
        settings.set_strict_std_compliance(false);
        settings.set_max_frame_delay(1);
        settings.set_apply_grain(false);
        settings.set_frame_size_limit(128 * 1024 * 1024);
        // wasm32 has no threads; cap native threads so multi-stream sessions stay bounded.
        #[cfg(target_arch = "wasm32")]
        settings.set_n_threads(1);
        #[cfg(not(target_arch = "wasm32"))]
        settings.set_n_threads(4);
        Ok(Self(dav1d::Decoder::with_settings(&settings)?))
    }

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
        let mut result = self.0.send_data(sample, None, None, None);
        loop {
            let pending = match result {
                Ok(()) => false,
                Err(dav1d::Error::Again) => true,
                Err(err) => return Err(err.into()),
            };
            loop {
                match self.0.get_picture() {
                    Ok(picture) => {
                        if shown.replace(picture).is_some() {
                            return Err(DecodeError::Mapping(
                                "AV1 sample produced multiple pictures".into(),
                            ));
                        }
                    }
                    Err(dav1d::Error::Again) => break,
                    Err(err) => return Err(err.into()),
                }
            }
            if !pending {
                break;
            }
            result = self.0.send_pending_data();
        }
        shown.ok_or(DecodeError::NoPicture)
    }
}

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

pub struct Sample<K, D> {
    pub key: K,
    pub data: D,
}

pub const MAX_GOP: usize = 1000;

pub struct StreamDecoder<K> {
    pub codec: Codec,
    av1: Option<LumaDecoder>,
    pub generation: u64,
    last: Option<(K, Arc<LumaFrame>)>,
    failed: Option<(K, String)>,
    #[cfg(not(target_arch = "wasm32"))]
    checked_sps: Vec<u8>,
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
        Ok(Self {
            codec,
            av1,
            last: None,
            failed: None,
            generation: 0,
            #[cfg(not(target_arch = "wasm32"))]
            checked_sps: Vec::new(),
        })
    }

    pub fn last(&self) -> Option<&LumaFrame> {
        self.last.as_ref().map(|(_, frame)| frame.as_ref())
    }

    pub fn frame<D: AsRef<[u8]> + Clone + Send + Sync + 'static>(
        &mut self,
        samples: &[Sample<K, D>],
        target: usize,
    ) -> Result<Arc<LumaFrame>, DecodeError> {
        let target_key = samples[target].key;
        if let Some((key, frame)) = &self.last
            && *key == target_key
        {
            return Ok(frame.clone());
        }
        if let Some((key, msg)) = &self.failed
            && *key == target_key
        {
            return Err(DecodeError::Mapping(msg.clone()));
        }
        self.failed = None;
        static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
        self.generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
        let last_key = self.last.take().map(|(key, _)| key);

        // Walk back to the first sample that can start the decode: a keyframe (restart there),
        // or the sample after the one decoded last (continue from the decoder's state).
        let mut start = target;
        let restart = loop {
            if is_keyframe(self.codec, samples[start].data.as_ref()) {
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

        let prefix = &samples[start..=target];
        let decoded = if let Some(decoder) = &mut self.av1 {
            if restart {
                decoder.0.flush();
            }
            // Preroll builds references. Only copy the target's plane.
            let mut pictures = prefix.iter().map(|s| decoder.decode(s.data.clone()));
            pictures
                .try_fold(None, |_, picture| picture.map(Some))
                .inspect_err(|_| decoder.0.flush())
                .and_then(|p| luma_frame(&p.ok_or(DecodeError::NoPicture)?))
        } else {
            #[cfg(target_arch = "wasm32")]
            {
                Err(DecodeError::NativeOnly)
            }
            #[cfg(not(target_arch = "wasm32"))]
            crate::hevc::decode(prefix, &mut self.checked_sps)
        };
        let frame = Arc::new(decoded.inspect_err(|err| {
            self.failed = Some((target_key, err.to_string()));
        })?);
        self.last = Some((target_key, frame.clone()));
        Ok(frame)
    }
}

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
    #[cfg(not(target_arch = "wasm32"))]
    use crate::hevc::y4m_luma;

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

    /// Seeking before the first keyframe must not use uninitialized reference pictures.
    #[test]
    fn a_stream_without_keyframe_is_an_error() {
        let samples = samples(|f| f);
        let mut decoder = StreamDecoder::new(Codec::AV1).unwrap();
        let result = decoder.frame(&samples[1..], 4);
        assert!(matches!(result, Err(DecodeError::NoKeyframe(5))));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn hevc_samples(bframes: u8) -> Vec<Sample<usize, Vec<u8>>> {
        use std::io::Write as _;
        use std::process::{Command, Stdio};
        let mut encoder = Command::new("ffmpeg")
            .args(["-v","error","-f","rawvideo","-pix_fmt","gray","-s","64x64","-i","-",
                "-c:v","libx265","-x265-params",
                &format!("lossless=1:bframes={bframes}:b-adapt=0:scenecut=0:aud=1:pools=1:log-level=error"),
                "-f","hevc","-"])
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        for n in 0..8 {
            encoder
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&[n; 4096])
                .unwrap();
        }
        let output = encoder.wait_with_output().unwrap();
        assert!(output.status.success());
        let bytes = output.stdout;
        let boundaries: Vec<_> = bytes
            .windows(6)
            .enumerate()
            .filter_map(|(i, w)| (w == [0, 0, 0, 1, 70, 1]).then_some(i))
            .chain([bytes.len()])
            .collect();
        assert_eq!(boundaries.len(), 9);
        boundaries
            .windows(2)
            .enumerate()
            .map(|(key, pair)| Sample {
                key,
                data: bytes[pair[0]..pair[1]].to_vec(),
            })
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rejects_reordering_even_after_an_ordered_sequence() {
        let mut decoder = StreamDecoder::new(Codec::H265).unwrap();
        let ordered = hevc_samples(0);
        let frame = decoder.frame(&ordered, 4).unwrap();
        assert_eq!(&frame.data[..], &[4; 4096]);
        let reordered = hevc_samples(3);
        let err = decoder.frame(&reordered, 1).err().unwrap().to_string();
        assert!(
            err.contains("reordering") && err.contains("bframes=0"),
            "{err}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rejects_many_pictures_in_one_row() {
        let data: Vec<_> = hevc_samples(0).into_iter().flat_map(|s| s.data).collect();
        let mut decoder = StreamDecoder::new(Codec::H265).unwrap();
        let err = decoder
            .frame(&[Sample { key: 0, data }], 0)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("one complete Y4M"), "{err}");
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
        assert!(y4m_luma(b"junk W1 H1 Cmono\nFRAME\nx").is_err());
        assert!(y4m_luma(b"YUV4MPEG2 W4294967295 H4294967295 Cmono12\nFRAME\n").is_err());
        let mut output = b"YUV4MPEG2 W2 H2 C420jpeg\nFRAME\n12345".to_vec();
        assert!(y4m_luma(&output).is_err());
        output.push(6);
        assert_eq!(y4m_luma(&output).unwrap().data.as_ref() as &[u8], b"1234");
        output.extend_from_slice(b"FRAME\n654321");
        assert!(y4m_luma(&output).is_err());
    }
}
