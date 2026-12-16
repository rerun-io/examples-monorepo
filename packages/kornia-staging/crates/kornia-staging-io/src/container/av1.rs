//! Pure-Rust AV1 Sequence Header OBU parser building the ISO-BMFF `av1C` box VideoToolbox expects.

/// Parsed AV1 Sequence Header metadata plus the ISO-BMFF `av1C` configuration box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Av1Config {
    /// Maximum frame width declared by the sequence header, in pixels.
    pub width: u32,
    /// Maximum frame height declared by the sequence header, in pixels.
    pub height: u32,
    /// Whether the sequence header declares full-range luma (0–255).
    pub full_range: bool,
    /// Four-byte `av1C` header followed by the raw Sequence Header OBU.
    pub av1c: Vec<u8>,
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n > 32 || self.bit_pos + n > self.data.len() * 8 {
            return None;
        }
        let mut val = 0u32;
        for _ in 0..n {
            let byte = self.data[self.bit_pos / 8];
            let shift = 7 - (self.bit_pos % 8);
            val = (val << 1) | u32::from((byte >> shift) & 1);
            self.bit_pos += 1;
        }
        Some(val)
    }

    fn read_bit(&mut self) -> Option<u8> {
        self.read_bits(1).map(|v| v as u8)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        if self.bit_pos + n > self.data.len() * 8 {
            return None;
        }
        self.bit_pos += n;
        Some(())
    }

    fn read_uvlc(&mut self) -> Option<u32> {
        let mut leading_zeros = 0usize;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Some(u32::MAX);
            }
        }
        let value = self.read_bits(leading_zeros)?;
        Some(value.saturating_add((1u32 << leading_zeros) - 1))
    }
}

fn read_leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut value = 0usize;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= usize::from(byte & 0x7f) << (i * 7);
        if (byte & 0x80) == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

/// Extract the Sequence Header OBU from an AV1 temporal unit and build an ISO/IEC 14496-12 `av1C` box.
///
/// # Errors
/// Returns an error string when no Sequence Header OBU is present or the header is truncated.
pub fn parse_av1_config(packet: &[u8]) -> Result<Av1Config, String> {
    let mut pos = 0usize;
    let mut seq_obu: Option<(&[u8], &[u8])> = None;
    while pos < packet.len() {
        let start = pos;
        let header = packet[pos];
        pos += 1;
        let obu_type = (header >> 3) & 0x0f;
        let has_extension = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        if has_extension {
            if pos >= packet.len() {
                return Err("truncated AV1 OBU extension".into());
            }
            pos += 1;
        }
        let payload_len = if has_size {
            let (sz, consumed) = read_leb128(&packet[pos..])
                .ok_or_else(|| "invalid AV1 OBU LEB128 size".to_owned())?;
            pos += consumed;
            sz
        } else {
            packet.len() - pos
        };
        let end = pos
            .checked_add(payload_len)
            .filter(|&e| e <= packet.len())
            .ok_or_else(|| "truncated AV1 OBU payload".to_owned())?;
        if obu_type == 1 {
            seq_obu = Some((&packet[start..end], &packet[pos..end]));
            break;
        }
        pos = end;
    }
    let (full_obu, payload) =
        seq_obu.ok_or_else(|| "AV1 keyframe lacks a Sequence Header OBU".to_owned())?;
    let mut r = BitReader::new(payload);
    let seq_profile = r.read_bits(3).ok_or("AV1 seq_profile")? as u8;
    let _still_picture = r.read_bit().ok_or("AV1 still_picture")?;
    let reduced = r.read_bit().ok_or("AV1 reduced_still_picture_header")? != 0;

    let (seq_level_idx_0, seq_tier_0) = if reduced {
        (r.read_bits(5).ok_or("AV1 level")? as u8, 0u8)
    } else {
        let timing_info = r.read_bit().ok_or("AV1 timing_info")? != 0;
        let mut decoder_model = false;
        let mut buffer_delay_len = 0usize;
        if timing_info {
            r.skip(64).ok_or("AV1 timing units/scale")?;
            let equal_pic = r.read_bit().ok_or("AV1 equal_pic")? != 0;
            if equal_pic {
                let _ = r.read_uvlc().ok_or("AV1 uvlc")?;
            }
            decoder_model = r.read_bit().ok_or("AV1 decoder_model")? != 0;
            if decoder_model {
                buffer_delay_len = r.read_bits(5).ok_or("AV1 buf_delay")? as usize + 1;
                r.skip(32 + 5 + 5).ok_or("AV1 decoder_model_info")?;
            }
        }
        let initial_delay = r.read_bit().ok_or("AV1 initial_delay")? != 0;
        let op_cnt = r.read_bits(5).ok_or("AV1 op_cnt")? as usize + 1;
        let (mut lvl0, mut tier0) = (0u8, 0u8);
        for i in 0..op_cnt {
            r.skip(12).ok_or("AV1 op_idc")?;
            let lvl = r.read_bits(5).ok_or("AV1 op_level")? as u8;
            let tier = if lvl > 7 {
                r.read_bit().ok_or("AV1 op_tier")?
            } else {
                0
            };
            if i == 0 {
                lvl0 = lvl;
                tier0 = tier;
            }
            if decoder_model && r.read_bit().ok_or("AV1 dm_op")? != 0 {
                r.skip(2 * buffer_delay_len + 1).ok_or("AV1 dm_op_bits")?;
            }
            if initial_delay && r.read_bit().ok_or("AV1 id_op")? != 0 {
                r.skip(4).ok_or("AV1 id_op_bits")?;
            }
        }
        (lvl0, tier0)
    };

    let w_bits = r.read_bits(4).ok_or("AV1 w_bits")? as usize + 1;
    let h_bits = r.read_bits(4).ok_or("AV1 h_bits")? as usize + 1;
    let width = r.read_bits(w_bits).ok_or("AV1 max_w")? + 1;
    let height = r.read_bits(h_bits).ok_or("AV1 max_h")? + 1;
    if !reduced && r.read_bit().ok_or("AV1 frame_id_present")? != 0 {
        r.skip(7).ok_or("AV1 frame_id_lens")?;
    }
    r.skip(3).ok_or("AV1 sb/filter/edge")?;
    if !reduced {
        r.skip(4).ok_or("AV1 compound/warped/dual")?;
        let order_hint = r.read_bit().ok_or("AV1 order_hint")? != 0;
        if order_hint {
            r.skip(2).ok_or("AV1 jnt/ref_mvs")?;
        }
        let choose_sc = r.read_bit().ok_or("AV1 choose_sc")? != 0;
        let force_sc = if choose_sc {
            2
        } else {
            r.read_bit().ok_or("AV1 force_sc")?
        };
        if force_sc > 0 && r.read_bit().ok_or("AV1 choose_int_mv")? == 0 {
            r.skip(1).ok_or("AV1 force_int_mv")?;
        }
        if order_hint {
            r.skip(3).ok_or("AV1 order_hint_bits")?;
        }
    }
    r.skip(3).ok_or("AV1 superres/cdef/restoration")?;

    // color_config()
    let high_bitdepth = r.read_bit().ok_or("AV1 high_bitdepth")?;
    let twelve_bit = if seq_profile == 2 && high_bitdepth != 0 {
        r.read_bit().ok_or("AV1 twelve_bit")?
    } else {
        0
    };
    let mono_chrome = if seq_profile == 1 {
        0
    } else {
        r.read_bit().ok_or("AV1 mono_chrome")?
    };
    let (cp, tc, mc) = if r.read_bit().ok_or("AV1 color_desc")? != 0 {
        (
            r.read_bits(8).ok_or("AV1 cp")?,
            r.read_bits(8).ok_or("AV1 tc")?,
            r.read_bits(8).ok_or("AV1 mc")?,
        )
    } else {
        (2, 2, 2)
    };
    let (full_range, subsampling_x, subsampling_y, chroma_pos) = if mono_chrome != 0 {
        let cr = r.read_bit().ok_or("AV1 mono range")? != 0;
        (cr, 1u8, 1u8, 0u8)
    } else if cp == 1 && tc == 13 && mc == 0 {
        (true, 0u8, 0u8, 0u8)
    } else {
        let cr = r.read_bit().ok_or("AV1 color_range")? != 0;
        let (sx, sy) = match seq_profile {
            0 => (1u8, 1u8),
            1 => (0u8, 0u8),
            _ => {
                if high_bitdepth != 0 && twelve_bit != 0 {
                    let sx = r.read_bit().ok_or("AV1 sx")?;
                    let sy = if sx != 0 {
                        r.read_bit().ok_or("AV1 sy")?
                    } else {
                        0
                    };
                    (sx, sy)
                } else {
                    (1u8, 0u8)
                }
            }
        };
        let pos = if sx != 0 && sy != 0 {
            r.read_bits(2).ok_or("AV1 chroma_pos")? as u8
        } else {
            0
        };
        (cr, sx, sy, pos)
    };

    let mut av1c = Vec::with_capacity(4 + full_obu.len());
    av1c.push(0x81);
    av1c.push((seq_profile << 5) | (seq_level_idx_0 & 0x1f));
    av1c.push(
        (seq_tier_0 << 7)
            | (high_bitdepth << 6)
            | (twelve_bit << 5)
            | (mono_chrome << 4)
            | (subsampling_x << 3)
            | (subsampling_y << 2)
            | (chroma_pos & 0x03),
    );
    av1c.push(0x00);
    av1c.extend_from_slice(full_obu);
    Ok(Av1Config {
        width,
        height,
        full_range,
        av1c,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_euroc_and_arkitscenes_av1_sequence_headers() {
        let euroc: [u8; 13] = [
            0x0a, 0x0b, 0x00, 0x00, 0x00, 0x24, 0xc5, 0xdf, 0xdf, 0x00, 0x86, 0x60, 0x10,
        ];
        let cfg = parse_av1_config(&euroc).unwrap();
        assert_eq!((cfg.width, cfg.height), (752, 480));
        assert_eq!(cfg.av1c[0], 0x81);
        assert_eq!(&cfg.av1c[4..], &euroc);

        let arkit: [u8; 16] = [
            0x0a, 0x0e, 0x00, 0x00, 0x00, 0x62, 0xab, 0xbf, 0xd9, 0xf0, 0x08, 0x66, 0x40, 0x40,
            0x41, 0xa1,
        ];
        let cfg = parse_av1_config(&arkit).unwrap();
        assert_eq!((cfg.width, cfg.height), (1920, 1440));
        assert_eq!(cfg.av1c[0], 0x81);
        assert_eq!(&cfg.av1c[4..], &arkit);
    }
}
