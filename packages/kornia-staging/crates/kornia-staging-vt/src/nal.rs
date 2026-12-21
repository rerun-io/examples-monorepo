//! Annex-B NAL unit splitting, parameter-set extraction, and AVCC/HVCC length-prefix framing.

use crate::NalCodec;

/// The `nal_unit_type` of a NAL: 5 bits for H.264, 6 bits for H.265.
pub fn nal_type(codec: NalCodec, nal: &[u8]) -> u8 {
    let first = nal.first().copied().unwrap_or(0);
    match codec {
        NalCodec::H264 => first & 0x1f,
        NalCodec::H265 => (first >> 1) & 0x3f,
    }
}

/// Whether a NAL type is an out-of-band parameter set (H.264 SPS/PPS, H.265 VPS/SPS/PPS).
pub const fn is_parameter_set(codec: NalCodec, nal_unit_type: u8) -> bool {
    match codec {
        NalCodec::H264 => matches!(nal_unit_type, 7 | 8),
        NalCodec::H265 => matches!(nal_unit_type, 32..=34),
    }
}

/// Access-unit delimiter NAL type for `codec`.
pub const fn aud_type(codec: NalCodec) -> u8 {
    match codec {
        NalCodec::H264 => 9,
        NalCodec::H265 => 35,
    }
}

/// Split an Annex-B bitstream (`00 00 01` or `00 00 00 01` start codes) into non-empty NAL slices.
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut prev_payload: Option<usize> = None;
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let sc_len = if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                Some(3)
            } else if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                Some(4)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(len) = sc_len {
            if let Some(start) = prev_payload {
                if start < i {
                    nals.push(&data[start..i]);
                }
            }
            prev_payload = Some(i + len);
            i += len;
        } else {
            i += 1;
        }
    }
    if let Some(start) = prev_payload {
        if start < data.len() {
            nals.push(&data[start..]);
        }
    }
    nals
}

fn trim_trailing_zeros(mut nal: &[u8]) -> &[u8] {
    while let [rest @ .., 0x00] = nal {
        nal = rest;
    }
    nal
}

/// Extract H.264 SPS/PPS or H.265 VPS/SPS/PPS parameter sets from an Annex-B access unit,
/// stripping trailing zero padding bytes so `CoreMedia` accepts them cleanly.
pub fn extract_param_sets(codec: NalCodec, data: &[u8]) -> Vec<&[u8]> {
    split_annex_b(data)
        .into_iter()
        .filter(|nal| is_parameter_set(codec, nal_type(codec, nal)))
        .map(trim_trailing_zeros)
        .filter(|nal| !nal.is_empty())
        .collect()
}

/// Returns `true` when `sets` contains every required parameter-set type for `codec`
/// (SPS + PPS for H.264; VPS + SPS + PPS for H.265).
pub fn has_complete_param_sets(codec: NalCodec, sets: &[&[u8]]) -> bool {
    let has = |target: u8| sets.iter().any(|s| nal_type(codec, s) == target);
    match codec {
        NalCodec::H264 => has(7) && has(8),
        NalCodec::H265 => has(32) && has(33) && has(34),
    }
}

/// Convert an Annex-B access unit into 4-byte big-endian length-prefixed AVCC/HVCC framing,
/// writing into `out` and dropping parameter sets and access-unit delimiters.
pub fn annex_b_to_length_prefixed_into(codec: NalCodec, data: &[u8], out: &mut Vec<u8>) {
    let aud = aud_type(codec);
    out.clear();
    out.reserve(data.len());
    for nal in split_annex_b(data) {
        let t = nal_type(codec, nal);
        if is_parameter_set(codec, t) || t == aud {
            continue;
        }
        let Ok(len) = u32::try_from(nal.len()) else {
            continue;
        };
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nal);
    }
}

/// Allocating variant of [`annex_b_to_length_prefixed_into`].
pub fn annex_b_to_length_prefixed(codec: NalCodec, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    annex_b_to_length_prefixed_into(codec, data, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mixed_3_and_4_byte_start_codes_and_trims_param_set_padding() {
        let stream = [
            0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E, 0x00, // SPS + trailing 0
            0x00, 0x00, 0x01, 0x68, 0xCE, 0x38, 0x80, // PPS (3-byte start code)
            0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, // IDR slice
        ];

        let sets = extract_param_sets(NalCodec::H264, &stream);
        assert!(has_complete_param_sets(NalCodec::H264, &sets));
        assert_eq!(
            sets,
            vec![&[0x67, 0x42, 0x00, 0x1E][..], &[0x68, 0xCE, 0x38, 0x80][..]]
        );

        let avcc = annex_b_to_length_prefixed(NalCodec::H264, &stream);
        assert_eq!(avcc, vec![0x00, 0x00, 0x00, 0x03, 0x65, 0x88, 0x84]);
    }
}
