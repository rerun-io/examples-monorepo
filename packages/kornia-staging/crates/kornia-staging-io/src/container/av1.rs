//! AV1 Sequence Header OBU parsing and ISO-BMFF `av1C` construction (delegated to `kornia-staging-vt`).

pub use kornia_staging_vt::av1::Av1Config;

/// Extract the Sequence Header OBU from an AV1 temporal unit and build an ISO/IEC 14496-12 `av1C` box.
///
/// # Errors
/// Returns an error string when no Sequence Header OBU is present or the header is truncated.
pub fn parse_av1_config(packet: &[u8]) -> Result<Av1Config, String> {
    kornia_staging_vt::av1::parse_av1_config(packet).map_err(|err| err.to_string())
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
