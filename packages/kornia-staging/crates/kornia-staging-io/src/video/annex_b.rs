//! Annex-B access unit boundary heuristic.
/// The video coding standard of an Annex-B stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Codec {
    /// H.264 / AVC.
    #[default]
    H264,
    /// H.265 / HEVC.
    H265,
}

/// What an access unit splitter needs from one NAL unit header.
struct NalHeader {
    is_slice: bool,
    starts_unit: bool,
    keyframe: bool,
}

impl Codec {
    /// Bytes of the NAL unit header.
    fn header_len(self) -> usize {
        match self {
            Self::H264 => 1,
            Self::H265 => 2,
        }
    }

    /// `nal` starts at the NAL header and holds at least `header_len() + 1` bytes.
    fn parse(self, nal: &[u8]) -> NalHeader {
        // The first bit after the header is first_mb_in_slice == 0 (ue(v) "1") in H.264 and
        // first_slice_segment_in_pic_flag in H.265.
        let first_bit = nal[self.header_len()] & 0x80 != 0;
        match self {
            Self::H264 => {
                let nal_type = nal[0] & 0x1f;
                let is_slice = nal_type == 1 || nal_type == 5;
                let first_slice = is_slice && first_bit;
                NalHeader {
                    is_slice,
                    // H.264 section 7.4.1.2.3: SEI, AUD, SPS, PPS, end of sequence, prefix and subset SPS.
                    starts_unit: matches!(nal_type, 6..=9 | 14..=18) || first_slice,
                    keyframe: nal_type == 5,
                }
            }
            Self::H265 => {
                let nal_type = (nal[0] >> 1) & 0x3f;
                let is_slice = nal_type <= 31;
                let first_slice = is_slice && first_bit;
                NalHeader {
                    is_slice,
                    // H.265 section 7.4.2.4.4: VPS, SPS, PPS, AUD, prefix SEI and the reserved prefix types.
                    starts_unit: matches!(nal_type, 32..=35 | 39 | 41..=44 | 48..=55)
                        || first_slice,
                    // IRAP pictures: BLA, IDR and CRA.
                    keyframe: (16..=21).contains(&nal_type),
                }
            }
        }
    }
}

/// One access unit (one frame) in Annex-B form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessUnit {
    /// The access unit's bytes, start codes included, owned by the access unit.
    pub data: Vec<u8>,
    /// Whether it holds an H.264 IDR slice or an H.265 IRAP picture (with headers repeated at each one, also the
    /// parameter sets).
    pub keyframe: bool,
}

/// Splits an H.264 or H.265 Annex-B byte stream into access units as bytes arrive.
///
/// An access unit ends where the next begins: at a parameter set, delimiter or prefix SEI NAL, or at the first slice
/// of a picture, once the current unit holds a slice (H.264 section 7.4.1.2.3, H.265 section 7.4.2.4.4). The last unit
/// of a stream is complete only at its end ([`AccessUnitSplitter::finish`]), so a live stream is one frame behind.
/// This is a NAL-boundary heuristic for encoder output with ordered pictures, not a full picture parser: it does not
/// resolve arbitrary slice groups, field pictures or reordered timestamps.
///
/// ```
/// use kornia_staging_io::video::{AccessUnitSplitter, Codec};
/// let mut splitter = AccessUnitSplitter::new();
/// splitter.push(&[0, 0, 1, 0x65, 0x80], &mut Vec::new());
/// assert!(splitter.finish().unwrap().keyframe);
/// let mut hevc = AccessUnitSplitter::with_codec(Codec::H265);
/// hevc.push(&[0, 0, 1, 19 << 1, 1, 0x80], &mut Vec::new());
/// assert!(hevc.finish().unwrap().keyframe);
/// ```
#[derive(Debug, Default)]
pub struct AccessUnitSplitter {
    codec: Codec,
    buf: Vec<u8>,
    scan_from: usize,
    has_slice: bool,
    keyframe: bool,
}

impl AccessUnitSplitter {
    /// An H.264 splitter with an empty buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// A splitter for `codec` with an empty buffer.
    pub fn with_codec(codec: Codec) -> Self {
        Self {
            codec,
            ..Self::default()
        }
    }

    /// Feed bytes of the stream.
    ///
    /// # Arguments
    ///
    /// * `bytes` - The next bytes of the Annex-B stream, any length.
    /// * `out` - Receives every access unit these bytes complete, in stream order.
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<AccessUnit>) {
        self.buf.extend_from_slice(bytes);
        let mut i = self.scan_from;
        let header_len = self.codec.header_len();
        // A start code is 00 00 01; the NAL header and the first slice-header byte follow it.
        while i + 3 + header_len < self.buf.len() {
            if !(self.buf[i] == 0 && self.buf[i + 1] == 0 && self.buf[i + 2] == 1) {
                i += 1;
                continue;
            }
            let nal = self.codec.parse(&self.buf[i + 3..]);
            if nal.starts_unit && self.has_slice {
                // A four-byte start code's leading zero belongs to the new unit.
                let start = if i > 0 && self.buf[i - 1] == 0 {
                    i - 1
                } else {
                    i
                };
                let data: Vec<u8> = self.buf.drain(..start).collect();
                out.push(AccessUnit {
                    data,
                    keyframe: self.keyframe,
                });
                self.has_slice = false;
                self.keyframe = false;
                i -= start;
            }
            if nal.is_slice {
                self.has_slice = true;
                self.keyframe |= nal.keyframe;
            }
            i += 3;
        }
        self.scan_from = i;
    }

    /// End of stream: the last access unit, if the buffer holds a slice.
    pub fn finish(&mut self) -> Option<AccessUnit> {
        self.scan_from = 0;
        let has_slice = std::mem::take(&mut self.has_slice);
        let keyframe = std::mem::take(&mut self.keyframe);
        let data = std::mem::take(&mut self.buf);
        (has_slice && !data.is_empty()).then_some(AccessUnit { data, keyframe })
    }
}

/// Whether an H.264 Annex-B buffer contains a NAL unit of `kind` (5 = IDR slice, 7 = SPS, 8 = PPS).
// A four-byte start code includes the three-byte suffix. Emulation prevention
// keeps this delimiter out of an encoded NAL payload.
pub fn has_nal(bytes: &[u8], kind: u8) -> bool {
    bytes
        .windows(4)
        .any(|w| w[0] == 0 && w[1] == 0 && w[2] == 1 && w[3] & 0x1f == kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nal(kind: u8, first_slice: bool, payload: &[u8], four_byte: bool) -> Vec<u8> {
        let mut out = if four_byte {
            vec![0, 0, 0, 1]
        } else {
            vec![0, 0, 1]
        };
        out.push(0x60 | kind);
        if kind == 1 || kind == 5 {
            out.push(if first_slice { 0x88 } else { 0x08 });
        }
        out.extend_from_slice(payload);
        out
    }

    fn stream() -> (Vec<u8>, Vec<AccessUnit>) {
        let idr = [
            nal(9, false, &[0x10], true),
            nal(7, false, &[1, 2, 3], true),
            nal(8, false, &[4, 5], true),
            nal(5, true, &[9; 40], true),
        ]
        .concat();
        let p1 = [nal(1, true, &[7; 20], true), nal(1, false, &[7; 10], false)].concat();
        let p2 = [
            nal(1, true, &[8; 25], true),
            nal(12, false, &[0xff; 5], false),
        ]
        .concat();
        let all = [idr.clone(), p1.clone(), p2.clone()].concat();
        let expected = vec![
            AccessUnit {
                data: idr,
                keyframe: true,
            },
            AccessUnit {
                data: p1,
                keyframe: false,
            },
            AccessUnit {
                data: p2,
                keyframe: false,
            },
        ];
        (all, expected)
    }

    #[test]
    fn the_splitter_cuts_access_units_at_aud_sps_and_first_slices_for_any_chunking() {
        let (all, expected) = stream();
        for chunk in [1, 2, 3, 5, 7, 64, all.len()] {
            let mut splitter = AccessUnitSplitter::new();
            let mut units = Vec::new();
            for piece in all.chunks(chunk) {
                splitter.push(piece, &mut units);
            }
            units.extend(splitter.finish());
            assert_eq!(units, expected, "chunk size {chunk}");
        }
    }

    #[test]
    fn a_second_slice_of_the_same_picture_and_filler_stay_in_their_unit() {
        let (all, expected) = stream();
        let mut splitter = AccessUnitSplitter::new();
        let mut units = Vec::new();
        splitter.push(&all, &mut units);
        // The last unit is held until the stream ends.
        assert_eq!(units.len(), 2);
        assert_eq!(splitter.finish(), Some(expected[2].clone()));
        assert!(
            has_nal(&expected[0].data, 7)
                && has_nal(&expected[0].data, 8)
                && has_nal(&expected[0].data, 5)
        );
        assert!(!has_nal(&expected[1].data, 5));
    }

    /// One H.265 NAL: a two-byte header, then for a slice its first header byte.
    fn hevc_nal(kind: u8, first_slice: bool, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 0, 1, kind << 1, 1];
        if kind <= 31 {
            out.push(if first_slice { 0x80 } else { 0x00 });
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn hevc_units_start_at_parameter_sets_and_first_slices_and_keyframes_are_irap() {
        let irap = [
            hevc_nal(32, false, &[0xaa]),
            hevc_nal(33, false, &[0xbb]),
            hevc_nal(34, false, &[0xcc]),
            hevc_nal(19, true, &[0x11; 9]),
        ]
        .concat();
        let p1 = [
            hevc_nal(1, true, &[0x22; 6]),
            hevc_nal(1, false, &[0x33; 6]),
            hevc_nal(40, false, &[0x44]),
        ]
        .concat();
        let p2 = [hevc_nal(39, false, &[0x55]), hevc_nal(1, true, &[0x66; 3])].concat();
        let cra = hevc_nal(21, true, &[0x77; 4]);
        let all = [irap.clone(), p1.clone(), p2.clone(), cra.clone()].concat();
        let expected = [(irap, true), (p1, false), (p2, false), (cra, true)]
            .map(|(data, keyframe)| AccessUnit { data, keyframe });
        for chunk in [1, 2, 3, 5, 7, 64, all.len()] {
            let mut splitter = AccessUnitSplitter::with_codec(Codec::H265);
            let mut units = Vec::new();
            for piece in all.chunks(chunk) {
                splitter.push(piece, &mut units);
            }
            units.extend(splitter.finish());
            assert_eq!(units, expected, "chunk size {chunk}");
        }
    }

    #[test]
    fn an_empty_or_slice_less_stream_yields_nothing() {
        let mut splitter = AccessUnitSplitter::new();
        let mut units = Vec::new();
        splitter.push(&nal(7, false, &[1, 2, 3], true), &mut units);
        assert!(units.is_empty());
        assert_eq!(splitter.finish(), None);
    }
}
