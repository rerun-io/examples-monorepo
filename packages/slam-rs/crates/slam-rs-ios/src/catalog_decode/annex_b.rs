//! H.264 / H.265 Annex-B splitting, parameter-set extraction, and AVCC/HVCC length-prefix framing.

/// Split an Annex-B bitstream (`00 00 01` or `00 00 00 01` start codes) into individual NAL slices.
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut nals = Vec::with_capacity(starts.len());
    for (idx, &(_, payload_start)) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).map_or(data.len(), |&(s, _)| s);
        if payload_start < end {
            nals.push(&data[payload_start..end]);
        }
    }
    nals
}

fn nal_type(nal: &[u8], is_h265: bool) -> Option<u8> {
    let first = *nal.first()?;
    Some(if is_h265 {
        (first >> 1) & 0x3f
    } else {
        first & 0x1f
    })
}

/// Convert Annex-B NAL units to 4-byte length-prefixed AVCC/HVCC, dropping parameter sets and AUDs.
pub fn annex_b_to_length_prefixed(data: &[u8], is_h265: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    for nal in split_annex_b(data) {
        let Some(t) = nal_type(nal, is_h265) else {
            continue;
        };
        let skip = if is_h265 {
            matches!(t, 32..=35)
        } else {
            matches!(t, 7..=9)
        };
        if skip {
            continue;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

/// Extract H.264 SPS/PPS or H.265 VPS/SPS/PPS parameter sets from the first keyframe.
pub fn extract_param_sets(data: &[u8], is_h265: bool) -> Vec<&[u8]> {
    split_annex_b(data)
        .into_iter()
        .filter(|nal| {
            nal_type(nal, is_h265).is_some_and(|t| {
                if is_h265 {
                    matches!(t, 32..=34)
                } else {
                    matches!(t, 7 | 8)
                }
            })
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn splits_annex_b_and_converts_to_avcc() {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e]);
        pkt.extend_from_slice(&[0, 0, 1, 0x68, 0xce, 0x38, 0x80]);
        pkt.extend_from_slice(&[0, 0, 0, 1, 0x65, 0xaa, 0xbb]);
        let params = extract_param_sets(&pkt, false);
        assert_eq!(params.len(), 2);
        assert_eq!(params[0][0] & 0x1f, 7);
        assert_eq!(params[1][0] & 0x1f, 8);
        let avcc = annex_b_to_length_prefixed(&pkt, false);
        assert_eq!(avcc, vec![0, 0, 0, 3, 0x65, 0xaa, 0xbb]);
    }
}
