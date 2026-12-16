//! Stock video decoding shifts samples to 8 bits, losing depth codes.
use re_rav1d::dav1d;
use re_viewer::external::re_sdk_types::encodings::Blob;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// rav1d's 16-bit planes are native-endian and `L16` textures are little-endian.
const _: () = assert!(cfg!(target_endian = "little"));

pub use re_viewer::external::re_sdk_types::components::VideoCodec as Codec;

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

fn decode_av1_sample<D: AsRef<[u8]> + Send + Sync + 'static>(
    dec: &mut dav1d::Decoder,
    sample: D,
) -> Result<dav1d::Picture, DecodeError> {
    re_tracing::profile_function!();
    if sample.as_ref().is_empty() {
        return Err(DecodeError::EmptySample); // rav1d aborts on an empty buffer
    }
    let (mut shown, mut res) = (None, dec.send_data(sample, None, None, None));
    loop {
        let pending = match res {
            Ok(()) => false,
            Err(dav1d::Error::Again) => true,
            Err(e) => return Err(e.into()),
        };
        loop {
            match dec.get_picture() {
                Ok(pic) => {
                    if shown.replace(pic).is_some() {
                        return Err(DecodeError::Mapping(
                            "AV1 sample produced multiple pictures".into(),
                        ));
                    }
                }
                Err(dav1d::Error::Again) => break,
                Err(e) => return Err(e.into()),
            }
        }
        if !pending {
            return shown.ok_or(DecodeError::NoPicture);
        }
        res = dec.send_pending_data();
    }
}

fn luma_frame(pic: &dav1d::Picture) -> Result<LumaFrame, DecodeError> {
    let bits = pic
        .bits_per_component()
        .map_or_else(|| pic.bit_depth(), |b| b.0);
    if !(8..=16).contains(&bits) {
        return Err(DecodeError::BitDepth(bits));
    }
    let (w, h) = (pic.width() as usize, pic.height() as usize);
    let stride = pic.stride(dav1d::PlanarImageComponent::Y) as usize;
    let plane = pic.plane(dav1d::PlanarImageComponent::Y);
    let row_bytes = w * if bits == 8 { 1 } else { 2 };
    let mut data = Vec::with_capacity(row_bytes * h);
    for row in plane.chunks(stride).take(h) {
        data.extend_from_slice(&row[..row_bytes]);
    }
    Ok(LumaFrame {
        width: pic.width(),
        height: pic.height(),
        bit_depth: bits as u8,
        data: data.into(),
    })
}

pub fn is_keyframe(codec: Codec, sample: &[u8]) -> bool {
    match codec {
        Codec::AV1 => re_video::is_start_of_gop(sample, re_video::VideoCodec::AV1).unwrap_or(false),
        // Rerun 0.46 misses x265 random access points. Both lengths of Annex B start code end in 00 00 01.
        Codec::H265 => sample
            .windows(5)
            .any(|n| n[..3] == [0, 0, 1] && (16..=21).contains(&(n[3] >> 1))),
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
    av1: Option<dav1d::Decoder>,
    pub generation: u64,
    last: Option<(K, Arc<LumaFrame>)>,
    failed: Option<(K, String)>,
    #[cfg(not(target_arch = "wasm32"))]
    hevc: Option<crate::hevc::HevcDecoder>,
}

impl<K: Copy + Eq> StreamDecoder<K> {
    pub fn new(codec: Codec) -> Result<Self, DecodeError> {
        let av1 = match codec {
            Codec::AV1 => {
                let mut s = dav1d::Settings::new();
                s.set_strict_std_compliance(false);
                s.set_max_frame_delay(1);
                s.set_apply_grain(false);
                s.set_frame_size_limit(128 * 1024 * 1024);
                s.set_n_threads(if cfg!(target_arch = "wasm32") { 1 } else { 4 });
                Some(dav1d::Decoder::with_settings(&s)?)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Codec::H265 => None,
            #[cfg(target_arch = "wasm32")]
            Codec::H265 => return Err(DecodeError::NativeOnly),
            _ => return Err(DecodeError::Unsupported(codec)),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let hevc = (codec == Codec::H265).then(crate::hevc::HevcDecoder::new);
        Ok(Self {
            codec,
            av1,
            last: None,
            failed: None,
            generation: 0,
            #[cfg(not(target_arch = "wasm32"))]
            hevc,
        })
    }

    fn can_continue(&self) -> bool {
        if self.av1.is_some() {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self
            .hevc
            .as_ref()
            .is_some_and(crate::hevc::HevcDecoder::is_active)
        {
            return true;
        }
        false
    }

    pub fn last(&self) -> Option<&LumaFrame> {
        self.last.as_ref().map(|(_, f)| f.as_ref())
    }

    pub fn frame<D: AsRef<[u8]> + Clone + Send + Sync + 'static>(
        &mut self,
        samples: &[Sample<K, D>],
        target: usize,
    ) -> Result<Arc<LumaFrame>, DecodeError> {
        let target_key = samples[target].key;
        if let Some((k, f)) = &self.last
            && *k == target_key
        {
            return Ok(f.clone());
        }
        if let Some((k, msg)) = &self.failed
            && *k == target_key
        {
            return Err(DecodeError::Mapping(msg.clone()));
        }
        self.failed = None;
        static NEXT_GEN: AtomicU64 = AtomicU64::new(1);
        self.generation = NEXT_GEN.fetch_add(1, Ordering::Relaxed);
        let last_key = self.last.take().map(|(k, _)| k);

        let mut start = target;
        let restart = loop {
            if is_keyframe(self.codec, samples[start].data.as_ref()) {
                break true;
            }
            if start == 0 || target - start + 1 >= MAX_GOP {
                return Err(DecodeError::NoKeyframe(target - start + 1));
            }
            if self.can_continue() && Some(samples[start - 1].key) == last_key {
                break false;
            }
            start -= 1;
        };

        let prefix = &samples[start..=target];
        let decoded = if let Some(dec) = &mut self.av1 {
            if restart {
                dec.flush();
            }
            // Preroll builds references; copy only the target's plane.
            prefix
                .iter()
                .map(|s| decode_av1_sample(dec, s.data.clone()))
                .try_fold(None, |_, pic| pic.map(Some))
                .inspect_err(|_| dec.flush())
                .and_then(|p| luma_frame(&p.ok_or(DecodeError::NoPicture)?))
        } else {
            #[cfg(target_arch = "wasm32")]
            {
                Err(DecodeError::NativeOnly)
            }
            #[cfg(not(target_arch = "wasm32"))]
            self.hevc
                .as_mut()
                .expect("H.265 stream owns an HEVC decoder")
                .decode(prefix, restart)
        };
        let frame =
            Arc::new(decoded.inspect_err(|e| self.failed = Some((target_key, e.to_string())))?);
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

    pub fn units() -> Vec<Vec<u8>> {
        let (mut pos, mut out) = (
            usize::from(u16::from_le_bytes([STREAM[6], STREAM[7]])),
            Vec::new(),
        );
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

    #[test]
    fn av1_exact_codes_seeks_and_missing_keyframe() {
        let samples: Vec<_> = units()
            .into_iter()
            .enumerate()
            .map(|(key, data)| Sample { key, data })
            .collect();
        assert_eq!(samples.len(), FRAMES);
        let mut dec = StreamDecoder::new(Codec::AV1).unwrap();
        for f in 0..FRAMES {
            let frame = dec.frame(&samples, f).unwrap();
            assert_eq!((frame.width, frame.height, frame.bit_depth), (32, 16, 10));
            assert_eq!(codes(&frame), expected(f), "frame {f}");
        }
        for t in [15, 16, 19, 23, 3, 3, 12, 0, 9] {
            assert_eq!(
                codes(&dec.frame(&samples, t).unwrap()),
                expected(t),
                "frame {t}"
            );
        }
        assert!(matches!(
            StreamDecoder::new(Codec::AV1)
                .unwrap()
                .frame(&samples[1..], 4),
            Err(DecodeError::NoKeyframe(5))
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn encode_hevc_with(
        pix_fmt: &str,
        size: &str,
        extra_params: &str,
        frames: &[&[u8]],
    ) -> Vec<Sample<usize, Vec<u8>>> {
        use std::io::Write as _;
        use std::process::{Command, Stdio};
        let args = format!(
            "-v error -f rawvideo -pix_fmt {pix_fmt} -s {size} -i - -c:v libx265 \
             -x265-params lossless=1:b-adapt=0:scenecut=0:aud=1:pools=1:log-level=error:{extra_params} -f hevc -"
        );
        let mut child = Command::new("ffmpeg")
            .args(args.split_whitespace())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        for f in frames {
            stdin.write_all(f).unwrap();
        }
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        let bytes = out.stdout;
        let bounds: Vec<_> = bytes
            .windows(6)
            .enumerate()
            .filter_map(|(i, w)| (w == [0, 0, 0, 1, 70, 1]).then_some(i))
            .chain([bytes.len()])
            .collect();
        assert_eq!(bounds.len(), frames.len() + 1);
        bounds
            .windows(2)
            .enumerate()
            .map(|(key, p)| Sample {
                key,
                data: bytes[p[0]..p[1]].to_vec(),
            })
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn encode_hevc(pix_fmt: &str, bframes: u8, frames: &[&[u8]]) -> Vec<Sample<usize, Vec<u8>>> {
        encode_hevc_with(pix_fmt, "64x64", &format!("bframes={bframes}"), frames)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn hevc_rejects_reordering_and_multi_picture_rows() {
        let raw: Vec<_> = (0_u8..8).map(|n| vec![n; 4096]).collect();
        let refs: Vec<&[u8]> = raw.iter().map(Vec::as_slice).collect();
        let mut dec = StreamDecoder::new(Codec::H265).unwrap();
        let ordered = encode_hevc("gray", 0, &refs);
        assert_eq!(&dec.frame(&ordered, 4).unwrap().data[..], &[4; 4096]);
        let err = dec
            .frame(&encode_hevc("gray", 3, &refs), 1)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("reordering") && err.contains("bframes=0"),
            "{err}"
        );
        let packed: Vec<_> = ordered.into_iter().flat_map(|s| s.data).collect();
        let err = StreamDecoder::new(Codec::H265)
            .unwrap()
            .frame(
                &[Sample {
                    key: 0,
                    data: packed,
                }],
                0,
            )
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("one complete Y4M"), "{err}");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn hevc_decodes_fixed_12bit_fixture() {
        // Fixed 2-frame lossless gray12le 64x64 Annex B fixture: runs on every native arch,
        // including ARM64 where conda-forge libx265 only encodes 8-bit.
        const FIXTURE: &[u8] = include_bytes!("testdata/ramp_64x64_2f_12bit.hevc");
        const FRAME0_LEN: usize = 4372;
        let samples = [
            Sample {
                key: 0_u32,
                data: FIXTURE[..FRAME0_LEN].to_vec(),
            },
            Sample {
                key: 1_u32,
                data: FIXTURE[FRAME0_LEN..].to_vec(),
            },
        ];
        let exp0: Vec<u8> = (0_u16..4096).flat_map(u16::to_le_bytes).collect();
        let mut exp1 = exp0.clone();
        exp1[0..2].copy_from_slice(&77_u16.to_le_bytes());
        exp1[4095 * 2..4096 * 2].copy_from_slice(&1234_u16.to_le_bytes());

        let mut dec = StreamDecoder::new(Codec::H265).unwrap();
        let f0 = dec.frame(&samples, 0).unwrap();
        assert_eq!((f0.width, f0.height, f0.bit_depth), (64, 64, 12));
        assert_eq!(&f0.data[..], &exp0[..]);
        let f1 = dec.frame(&samples, 1).unwrap();
        assert_eq!((f1.width, f1.height, f1.bit_depth), (64, 64, 12));
        assert_eq!(&f1.data[..], &exp1[..]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn hevc_returns_native_luma_and_rejects_bad_y4m() {
        // conda-forge's linux-aarch64 x265 is 8-bit only; test only supported pixel formats.
        let out = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-h", "encoder=libx265"])
            .output()
            .unwrap();
        let help = String::from_utf8_lossy(&out.stdout);
        let supported: Vec<_> = help
            .lines()
            .find_map(|l| l.trim().strip_prefix("Supported pixel formats:"))
            .unwrap()
            .split_whitespace()
            .collect();
        assert!(supported.contains(&"gray"), "{supported:?}");
        for (fmt, bits) in [
            ("gray", 8),
            ("gray10le", 10),
            ("gray12le", 12),
            ("yuv420p", 8),
            ("yuvj420p", 8),
            ("yuv420p10le", 10),
            ("yuv420p12le", 12),
        ] {
            if !supported.contains(&fmt) {
                continue;
            }
            let mut input: Vec<u8> = if bits == 8 {
                (0..4096_u16).map(|i| i as u8).collect()
            } else {
                (0..4096_u16)
                    .flat_map(|i| (i % (1 << bits)).to_le_bytes())
                    .collect()
            };
            let exp0 = input.clone();
            if fmt.starts_with("yuv") {
                input.resize(input.len() * 3 / 2, 0);
            }
            let (mut in1, mut exp1) = (input.clone(), exp0.clone());
            (in1[0], exp1[0]) = (77, 77);
            let samples = encode_hevc(fmt, 0, &[&input, &in1]);
            let mut dec = StreamDecoder::new(Codec::H265).unwrap();
            for (t, px) in [(1, &exp1), (0, &exp0), (1, &exp1)] {
                let f = dec.frame(&samples, t).unwrap();
                assert_eq!((f.bit_depth, &f.data[..]), (bits, px.as_slice()), "{fmt}");
            }
        }
        assert!(y4m_luma(b"junk W1 H1 Cmono\nFRAME\nx").is_err());
        assert!(y4m_luma(b"YUV4MPEG2 W4294967295 H4294967295 Cmono12\nFRAME\n").is_err());
        let mut out = b"YUV4MPEG2 W2 H2 C420jpeg\nFRAME\n12345".to_vec();
        assert!(y4m_luma(&out).is_err());
        out.push(6);
        assert_eq!(&y4m_luma(&out).unwrap().data[..], b"1234");
        out.extend_from_slice(b"FRAME\n654321");
        assert!(y4m_luma(&out).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn hevc_persistent_sequential_zero_lag_seeks_and_restarts() {
        let raw: Vec<Vec<u8>> = (0_u8..24)
            .map(|f| {
                (0..4096_usize)
                    .map(|p| ((p.wrapping_mul(17) + usize::from(f).wrapping_mul(31)) & 0xff) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = raw.iter().map(Vec::as_slice).collect();
        let samples = encode_hevc_with(
            "gray",
            "64x64",
            "bframes=0:keyint=8:open-gop=0:repeat-headers=1",
            &refs,
        );

        let mut dec = StreamDecoder::new(Codec::H265).unwrap();
        // Sequential playback across 3 GOPs must reuse one persistent ffmpeg process and return
        // each frame immediately (never one frame late).
        let mut first_pid = None;
        for (f, exp) in raw.iter().enumerate() {
            let frame = dec.frame(&samples, f).unwrap();
            assert_eq!((frame.width, frame.height, frame.bit_depth), (64, 64, 8));
            assert_eq!(&frame.data[..], exp.as_slice(), "sequential frame {f}");
            let hevc = dec.hevc.as_ref().unwrap();
            assert_eq!(hevc.spawns(), 1, "respawned at frame {f}");
            let pid = hevc.pid().unwrap();
            assert_eq!(*first_pid.get_or_insert(pid), pid);
        }

        // Forward seeks, repeated frames, and backwards scrubs across GOPs stay bit-exact with no lag.
        for t in [15, 16, 19, 23, 3, 3, 12, 0, 9, 8, 7, 23, 1] {
            let frame = dec.frame(&samples, t).unwrap();
            assert_eq!(&frame.data[..], raw[t].as_slice(), "seek frame {t}");
        }

        // Non-IDR IRAPs (open-gop CRA) restart cleanly on keyframe boundaries and backwards scrubs.
        let open_gop = encode_hevc_with(
            "gray",
            "64x64",
            "bframes=0:keyint=5:open-gop=1:repeat-headers=1",
            &refs[..12],
        );
        let mut open_dec = StreamDecoder::new(Codec::H265).unwrap();
        for t in [0, 1, 4, 5, 6, 10, 11, 2, 7, 0] {
            let frame = open_dec.frame(&open_gop, t).unwrap();
            assert_eq!(&frame.data[..], raw[t].as_slice(), "open-gop frame {t}");
        }
        assert!(open_dec.hevc.as_ref().unwrap().spawns() > 1);

        // Changing SPS dimensions restarts ffmpeg so the new Y4M header is parsed.
        let spawns_before = dec.hevc.as_ref().unwrap().spawns();
        let small_raw = [vec![42_u8; 32 * 32], vec![99_u8; 32 * 32]];
        let small_refs: Vec<&[u8]> = small_raw.iter().map(Vec::as_slice).collect();
        let small = encode_hevc_with(
            "gray",
            "32x32",
            "bframes=0:keyint=2:open-gop=0:repeat-headers=1",
            &small_refs,
        );
        let s0 = dec.frame(&small, 0).unwrap();
        assert_eq!(
            (s0.width, s0.height, &s0.data[..]),
            (32, 32, &small_raw[0][..])
        );
        assert_eq!(dec.hevc.as_ref().unwrap().spawns(), spawns_before + 1);
        let s1 = dec.frame(&small, 1).unwrap();
        assert_eq!(
            (s1.width, s1.height, &s1.data[..]),
            (32, 32, &small_raw[1][..])
        );
        assert_eq!(dec.hevc.as_ref().unwrap().spawns(), spawns_before + 1);

        // A corrupt sample fails without leaving a broken process behind; the next valid seek recovers.
        let corrupt = [
            Sample {
                key: 100,
                data: samples[0].data.clone(),
            },
            Sample {
                key: 101,
                data: vec![0, 0, 0, 1, 0x02, 0x01, 0x80, 0xff, 0xff, 0xff],
            },
        ];
        assert!(dec.frame(&corrupt, 1).is_err());
        let recovered = dec.frame(&samples, 10).unwrap();
        assert_eq!(&recovered.data[..], raw[10].as_slice());

        #[cfg(target_os = "linux")]
        {
            let pid = dec.hevc.as_ref().unwrap().pid().unwrap();
            drop(dec);
            let proc_dir = format!("/proc/{pid}");
            assert!(!std::path::Path::new(&proc_dir).exists());
        }
    }
}
