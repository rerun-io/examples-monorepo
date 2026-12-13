//! Annex-B access unit boundary heuristic.

use crate::container::nal::nal_type;

/// The video coding standard of an Annex-B stream.
pub use crate::container::mp4::VideoCodec as Codec;

fn header_len(codec: Codec) -> usize {
    match codec {
        Codec::H264 => 1,
        Codec::H265 => 2,
    }
}

/// Returns `(is_slice, starts_unit, keyframe)` for a NAL holding at least `header_len + 1` bytes.
fn parse_nal(codec: Codec, nal: &[u8]) -> (bool, bool, bool) {
    // First bit after header is first_mb_in_slice == 0 (ue(v) "1") in H.264 / first_slice_segment_in_pic_flag in H.265.
    let first_bit = nal[header_len(codec)] & 0x80 != 0;
    let t = nal_type(codec, nal);
    match codec {
        Codec::H264 => {
            let is_slice = t == 1 || t == 5;
            // H.264 §7.4.1.2.3: SEI, AUD, SPS, PPS, end of sequence, prefix, subset SPS.
            (
                is_slice,
                matches!(t, 6..=9 | 14..=18) || (is_slice && first_bit),
                t == 5,
            )
        }
        Codec::H265 => {
            let is_slice = t <= 31;
            // H.265 §7.4.2.4.4: VPS, SPS, PPS, AUD, prefix SEI, reserved prefix types; IRAP = 16..=21.
            (
                is_slice,
                matches!(t, 32..=35 | 39 | 41..=44 | 48..=55) || (is_slice && first_bit),
                (16..=21).contains(&t),
            )
        }
    }
}

/// One access unit (one frame) in Annex-B form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessUnit {
    /// Access unit bytes, start codes included.
    pub data: Vec<u8>,
    /// Whether this unit holds an H.264 IDR slice or H.265 IRAP picture.
    pub keyframe: bool,
}

/// Splits an ordered H.264 or H.265 Annex-B byte stream into access units (last unit completes on [`Self::finish`]).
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

    /// Feed Annex-B bytes and append any completed access units to `out`.
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<AccessUnit>) {
        self.buf.extend_from_slice(bytes);
        let (mut i, hlen) = (self.scan_from, header_len(self.codec));
        while i + 3 + hlen < self.buf.len() {
            if self.buf[i..i + 3] != [0, 0, 1] {
                i += 1;
                continue;
            }
            let (is_slice, starts_unit, keyframe) = parse_nal(self.codec, &self.buf[i + 3..]);
            if starts_unit && self.has_slice {
                // A four-byte start code's leading zero belongs to the new unit.
                let start = if i > 0 && self.buf[i - 1] == 0 {
                    i - 1
                } else {
                    i
                };
                out.push(AccessUnit {
                    data: self.buf.drain(..start).collect(),
                    keyframe: std::mem::take(&mut self.keyframe),
                });
                self.has_slice = false;
                i -= start;
            }
            if is_slice {
                self.has_slice = true;
                self.keyframe |= keyframe;
            }
            i += 3;
        }
        self.scan_from = i;
    }

    /// End of stream: returns the final access unit if the buffer holds a slice.
    pub fn finish(&mut self) -> Option<AccessUnit> {
        self.scan_from = 0;
        let has_slice = std::mem::take(&mut self.has_slice);
        let keyframe = std::mem::take(&mut self.keyframe);
        let data = std::mem::take(&mut self.buf);
        (has_slice && !data.is_empty()).then_some(AccessUnit { data, keyframe })
    }
}

/// Whether an H.264 Annex-B buffer contains a NAL unit of `kind` (5 = IDR slice, 7 = SPS, 8 = PPS).
// A four-byte start code includes the three-byte suffix; emulation prevention keeps [0, 0, 1] out of NAL payloads.
pub fn has_nal(bytes: &[u8], kind: u8) -> bool {
    bytes
        .windows(4)
        .any(|w| w[..3] == [0, 0, 1] && nal_type(Codec::H264, &w[3..]) == kind)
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

    fn hevc_nal(kind: u8, first_slice: bool, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 0, 1, kind << 1, 1];
        if kind <= 31 {
            out.push(if first_slice { 0x80 } else { 0x00 });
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
        let expected = [(idr, true), (p1, false), (p2, false)]
            .into_iter()
            .map(|(data, keyframe)| AccessUnit { data, keyframe })
            .collect();
        (all, expected)
    }

    fn assert_splits(codec: Codec, all: &[u8], expected: &[AccessUnit]) {
        for chunk in [1, 2, 3, 5, 7, 64, all.len()] {
            let (mut splitter, mut units) = (AccessUnitSplitter::with_codec(codec), Vec::new());
            for piece in all.chunks(chunk) {
                splitter.push(piece, &mut units);
            }
            units.extend(splitter.finish());
            assert_eq!(units, expected, "chunk size {chunk}");
        }
    }

    #[test]
    fn the_splitter_cuts_access_units_at_aud_sps_and_first_slices_for_any_chunking() {
        let (all, expected) = stream();
        assert_splits(Codec::H264, &all, &expected);
    }

    #[test]
    fn a_second_slice_of_the_same_picture_and_filler_stay_in_their_unit() {
        let (all, expected) = stream();
        let (mut splitter, mut units) = (AccessUnitSplitter::new(), Vec::new());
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
        assert_splits(Codec::H265, &all, &expected);
    }

    #[test]
    fn an_empty_or_slice_less_stream_yields_nothing() {
        let (mut splitter, mut units) = (AccessUnitSplitter::new(), Vec::new());
        splitter.push(&nal(7, false, &[1, 2, 3], true), &mut units);
        assert!(units.is_empty() && splitter.finish().is_none());
    }
}
