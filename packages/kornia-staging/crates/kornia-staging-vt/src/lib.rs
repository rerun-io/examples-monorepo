//! Shared AV1/H.264/H.265 bitstream configuration and Apple `VideoToolbox` hardware decoder.
//!
//! Format parsing (`av1`, `nal`) and hardware-policy decisions compile and test on every platform;
//! the `session` module wraps Apple `CoreMedia`/`CoreVideo`/`VideoToolbox` via `objc2-*` on
//! `target_vendor = "apple"` (iOS and macOS).

#![deny(unsafe_code)]

pub mod av1;
pub mod nal;
#[cfg(target_vendor = "apple")]
pub mod session;

use thiserror::Error;

/// Annex-B NAL video codecs supported by `VideoToolbox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NalCodec {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    H265,
}

/// Video codecs supported by the shared `VideoToolbox` stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    H265,
    /// AV1.
    Av1,
}

impl Codec {
    /// Returns the Annex-B NAL codec for H.264/H.265, or `None` for AV1.
    pub const fn as_nal(self) -> Option<NalCodec> {
        match self {
            Self::H264 => Some(NalCodec::H264),
            Self::H265 => Some(NalCodec::H265),
            Self::Av1 => None,
        }
    }
}

/// Hardware-acceleration policy for `VideoToolbox` session creation and decoder selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HwMode {
    /// Use hardware acceleration when available, falling back cleanly to software.
    #[default]
    Auto,
    /// Prefer hardware acceleration, still allowing software fallback (e.g. Simulator, older chips).
    PreferHardware,
    /// Require hardware acceleration; fail if no hardware decoder exists for the stream.
    RequireHardware,
    /// Decline `VideoToolbox` so the caller uses its software decoder instead.
    PreferSoftware,
}

/// Errors produced by bitstream parsing or `VideoToolbox` decompression.
#[derive(Debug, Error)]
pub enum VtError {
    /// Stream has not yet provided parameter sets or an AV1 Sequence Header OBU.
    #[error("waiting for codec configuration (SPS/PPS/VPS or AV1 sequence header)")]
    WaitingForConfig,
    /// Malformed or unsupported bitstream header.
    #[error("invalid bitstream: {0}")]
    InvalidBitstream(String),
    /// CoreMedia / CoreVideo / VideoToolbox returned a non-zero `OSStatus` / `CVReturn`.
    #[error("VideoToolbox error ({status}): {context}")]
    OsStatus {
        /// Apple `OSStatus` / `CVReturn` code.
        status: i32,
        /// Short description of the failing call.
        context: &'static str,
    },
    /// Invalid pixel buffer layout or null plane pointer.
    #[error("invalid pixel buffer: {0}")]
    InvalidPixelBuffer(&'static str),
}

/// Whether `VideoToolbox` should set `kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder`.
///
/// Only [`HwMode::RequireHardware`] requires hardware; [`HwMode::PreferHardware`] and [`HwMode::Auto`]
/// allow Apple's software fallback (or the caller's software AV1 decoder) when hardware is absent.
pub const fn decoder_spec_requires_hw(mode: HwMode) -> bool {
    matches!(mode, HwMode::RequireHardware)
}

/// Decides whether `VideoToolbox` should be selected for a stream given its hardware mode and
/// known codec properties.
///
/// - [`HwMode::PreferSoftware`] always declines `VideoToolbox`.
/// - `H264`/`H265` accept unless `PreferSoftware` (and on `RequireHardware`, `hw_codec_supported`
///   must be `true`).
/// - `Av1` requires hardware AV1 support (`VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1)`)
///   and an 8-bit 4:2:0 or monochrome stream so unsupported devices, 10/12-bit, or 4:2:2/4:4:4
///   streams fall back to `re_rav1d`.
pub const fn should_accept(
    codec: Codec,
    mode: HwMode,
    hw_codec_supported: bool,
    bit_depth: Option<u8>,
    is_420_or_mono: bool,
) -> bool {
    if matches!(mode, HwMode::PreferSoftware) {
        return false;
    }
    match codec {
        Codec::H264 | Codec::H265 => {
            if matches!(mode, HwMode::RequireHardware) {
                hw_codec_supported
            } else {
                true
            }
        }
        Codec::Av1 => {
            if !hw_codec_supported {
                return false;
            }
            if let Some(depth) = bit_depth {
                if depth != 8 {
                    return false;
                }
            }
            is_420_or_mono
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_mode_prefer_hardware_allows_fallback_only_require_hw_enforces() {
        assert!(!decoder_spec_requires_hw(HwMode::Auto));
        assert!(!decoder_spec_requires_hw(HwMode::PreferHardware));
        assert!(!decoder_spec_requires_hw(HwMode::PreferSoftware));
        assert!(decoder_spec_requires_hw(HwMode::RequireHardware));

        // On Simulator / older chips (`hw_codec_supported = false`), PreferHardware still allows
        // H.264/H.265 via VideoToolbox's software path, and lets AV1 fall back to rav1d.
        assert!(should_accept(
            Codec::H264,
            HwMode::PreferHardware,
            false,
            Some(8),
            true
        ));
        assert!(!should_accept(
            Codec::H264,
            HwMode::RequireHardware,
            false,
            Some(8),
            true
        ));
        assert!(should_accept(
            Codec::H264,
            HwMode::RequireHardware,
            true,
            Some(8),
            true
        ));

        // AV1 requires hardware support + 8-bit + 4:2:0/monochrome.
        assert!(should_accept(Codec::Av1, HwMode::Auto, true, Some(8), true));
        assert!(should_accept(
            Codec::Av1,
            HwMode::PreferHardware,
            true,
            None,
            true
        ));
        assert!(!should_accept(
            Codec::Av1,
            HwMode::PreferHardware,
            false,
            Some(8),
            true
        ));
        assert!(!should_accept(
            Codec::Av1,
            HwMode::PreferSoftware,
            true,
            Some(8),
            true
        ));
        assert!(!should_accept(
            Codec::Av1,
            HwMode::Auto,
            true,
            Some(10),
            true
        ));
        assert!(!should_accept(
            Codec::Av1,
            HwMode::Auto,
            true,
            Some(8),
            false
        ));
    }
}
