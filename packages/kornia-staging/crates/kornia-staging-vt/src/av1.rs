//! AV1 Sequence Header OBU parsing and ISO-BMFF `av1C` construction via `scuffle-av1`.

use std::io::Cursor;

use bytes::Bytes;
use scuffle_av1::seq::SequenceHeaderObu;
use scuffle_av1::{AV1CodecConfigurationRecord, ObuHeader, ObuType};

use crate::VtError;

/// Parsed AV1 Sequence Header metadata plus the ISO-BMFF `av1C` configuration record bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Av1Config {
    /// Maximum frame width declared by the sequence header, in pixels.
    pub width: u32,
    /// Maximum frame height declared by the sequence header, in pixels.
    pub height: u32,
    /// Whether the sequence header declares full-range luma (`0..=255`).
    pub full_range: bool,
    /// ISO/IEC 14496-12 `av1C` payload (4-byte header + raw Sequence Header OBU).
    pub av1c: Vec<u8>,
}

/// Extract the first Sequence Header OBU from an AV1 sample and mux an ISO-BMFF `av1C` record.
///
/// # Errors
/// Returns [`VtError::WaitingForConfig`] if no Sequence Header OBU is present, or
/// [`VtError::InvalidBitstream`] if the OBU stream is truncated or malformed.
pub fn parse_av1_config(packet: &[u8]) -> Result<Av1Config, VtError> {
    let mut cursor = Cursor::new(packet);
    while (cursor.position() as usize) < packet.len() {
        let obu_start = cursor.position() as usize;
        let header = ObuHeader::parse(&mut cursor)
            .map_err(|err| VtError::InvalidBitstream(format!("AV1 OBU header: {err}")))?;
        let payload_start = cursor.position() as usize;
        let obu_end = match header.size {
            Some(sz) => usize::try_from(sz)
                .ok()
                .and_then(|n| payload_start.checked_add(n))
                .ok_or_else(|| VtError::InvalidBitstream("AV1 OBU size overflow".to_owned()))?,
            None => packet.len(),
        };
        if obu_end > packet.len() {
            return Err(VtError::InvalidBitstream(
                "truncated AV1 OBU payload".to_owned(),
            ));
        }

        if header.obu_type == ObuType::SequenceHeader {
            let seq = SequenceHeaderObu::parse(header, &mut cursor)
                .map_err(|err| VtError::InvalidBitstream(format!("AV1 sequence header: {err}")))?;
            let (seq_level_idx_0, seq_tier_0) = seq
                .operating_points
                .first()
                .map_or((0, false), |op| (op.seq_level_idx, op.seq_tier));
            let cc = &seq.color_config;
            let raw_obu = &packet[obu_start..obu_end];

            let record = AV1CodecConfigurationRecord {
                seq_profile: seq.seq_profile,
                seq_level_idx_0,
                seq_tier_0,
                high_bitdepth: cc.bit_depth > 8,
                twelve_bit: cc.bit_depth == 12,
                monochrome: cc.mono_chrome,
                chroma_subsampling_x: cc.subsampling_x,
                chroma_subsampling_y: cc.subsampling_y,
                chroma_sample_position: cc.chroma_sample_position,
                hdr_wcg_idc: 0,
                initial_presentation_delay_minus_one: None,
                config_obu: Bytes::copy_from_slice(raw_obu),
            };
            let mut av1c = Vec::with_capacity(4 + raw_obu.len());
            record
                .mux(&mut av1c)
                .map_err(|err| VtError::InvalidBitstream(format!("av1C mux: {err}")))?;

            let width = u32::try_from(seq.max_frame_width)
                .map_err(|_| VtError::InvalidBitstream("AV1 width overflow".to_owned()))?;
            let height = u32::try_from(seq.max_frame_height)
                .map_err(|_| VtError::InvalidBitstream("AV1 height overflow".to_owned()))?;

            return Ok(Av1Config {
                width,
                height,
                full_range: cc.full_color_range,
                av1c,
            });
        }

        if header.size.is_none() {
            break;
        }
        cursor.set_position(obu_end as u64);
    }

    Err(VtError::WaitingForConfig)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64x64 AV1 keyframe (Temporal Delimiter + Sequence Header + Frame OBU).
    const AV1_TEST_KEYFRAME: &[u8] = &[
        0x12, 0x00, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x02, 0xAF, 0xFF, 0x9F, 0xFF, 0x30, 0x08, 0x32,
        0x14, 0x10, 0x00, 0xC0, 0x00, 0x00, 0x02, 0x80, 0x00, 0x00, 0x0A, 0x05, 0x76, 0xA4, 0xD6,
        0x2F, 0x1F, 0xFA, 0x1E, 0x3C, 0xD8,
    ];

    /// AV1 inter-frame without a Sequence Header OBU.
    const AV1_TEST_INTER_FRAME: &[u8] = &[
        0x12, 0x00, 0x32, 0x12, 0x30, 0x03, 0xC0, 0x80, 0x00, 0x00, 0x06, 0xC0, 0x00, 0x00, 0x02,
        0x80, 0x00, 0x00, 0x80, 0x00, 0x99, 0x10,
    ];

    #[test]
    fn parses_keyframe_euroc_and_arkitscenes_av1_headers_and_roundtrips_av1c() {
        let cfg = parse_av1_config(AV1_TEST_KEYFRAME).expect("test keyframe");
        assert_eq!((cfg.width, cfg.height), (64, 64));
        assert_eq!(cfg.av1c[0], 0x81);
        assert_eq!(&cfg.av1c[4..], &AV1_TEST_KEYFRAME[2..14]);
        let decoded =
            AV1CodecConfigurationRecord::demux(&mut Cursor::new(Bytes::from(cfg.av1c.clone())))
                .expect("demux av1C");
        assert_eq!(decoded.config_obu.as_ref(), &AV1_TEST_KEYFRAME[2..14]);

        assert!(matches!(
            parse_av1_config(AV1_TEST_INTER_FRAME),
            Err(VtError::WaitingForConfig)
        ));

        let euroc: [u8; 13] = [
            0x0a, 0x0b, 0x00, 0x00, 0x00, 0x24, 0xc5, 0xdf, 0xdf, 0x00, 0x86, 0x60, 0x10,
        ];
        let euroc_cfg = parse_av1_config(&euroc).expect("EuRoC sequence header");
        assert_eq!((euroc_cfg.width, euroc_cfg.height), (752, 480));
        assert_eq!(euroc_cfg.av1c[0], 0x81);
        assert_eq!(&euroc_cfg.av1c[4..], &euroc);

        let arkit: [u8; 16] = [
            0x0a, 0x0e, 0x00, 0x00, 0x00, 0x62, 0xab, 0xbf, 0xd9, 0xf0, 0x08, 0x66, 0x40, 0x40,
            0x41, 0xa1,
        ];
        let arkit_cfg = parse_av1_config(&arkit).expect("ARKitScenes sequence header");
        assert_eq!((arkit_cfg.width, arkit_cfg.height), (1920, 1440));
        assert_eq!(arkit_cfg.av1c[0], 0x81);
        assert_eq!(&arkit_cfg.av1c[4..], &arkit);
    }
}
