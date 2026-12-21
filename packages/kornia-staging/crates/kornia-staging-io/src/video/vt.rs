//! Apple VideoToolbox hardware packet decoder for H.264, H.265, and AV1 (CPU luma output).
//!
//! Built on the shared pure-Rust `kornia-staging-vt` session and format-description stack.

use kornia_image::ImageSize;
use kornia_staging_vt::session::{FormatDescription, VtSession};
use kornia_staging_vt::{Codec, HwMode};

use super::decoder::{validate_y_plane, ColorRange, DecodeError, PacketDecoder, PlaneCallback};

/// Codecs supported by [`VideoToolboxDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VtCodec {
    /// Annex-B H.264 / AVC.
    H264,
    /// Annex-B H.265 / HEVC.
    H265,
    /// Raw AV1 OBU temporal units.
    Av1,
}

impl VtCodec {
    const fn to_vt(self) -> Codec {
        match self {
            Self::H264 => Codec::H264,
            Self::H265 => Codec::H265,
            Self::Av1 => Codec::Av1,
        }
    }
}

/// Synchronous Apple VideoToolbox packet decoder delivering borrowed 8-bit luma planes.
pub struct VideoToolboxDecoder {
    session: VtSession,
}

impl VideoToolboxDecoder {
    /// Open a VideoToolbox decompression session configured from the stream's first keyframe packet.
    ///
    /// # Errors
    /// Returns [`DecodeError::Other`] when parameter sets/sequence header are missing or VideoToolbox refuses the stream.
    pub fn open(codec: VtCodec, first_packet: &[u8]) -> Result<Self, DecodeError> {
        let vt_codec = codec.to_vt();
        let (fmt, full_range) = FormatDescription::from_sample(vt_codec, first_packet)
            .map_err(|err| DecodeError::Other(err.to_string()))?
            .ok_or_else(|| {
                DecodeError::Other(
                    "first packet lacks codec parameter sets / sequence header".into(),
                )
            })?;
        // Default to full-range luma for H.264/H.265 when the container does not specify range,
        // matching legacy replay behavior; AV1 carries its explicit color_range flag.
        let range = full_range.or(Some(true));
        let mut session = VtSession::new(vt_codec, HwMode::Auto, false);
        session.set_format(fmt, range);
        session
            .ensure_session()
            .map_err(|err| DecodeError::Other(err.to_string()))?;
        Ok(Self { session })
    }
}

impl PacketDecoder for VideoToolboxDecoder {
    fn decode_packet(
        &mut self,
        packet: &[u8],
        pts_ns: i64,
        on_plane: PlaneCallback<'_>,
    ) -> Result<(), DecodeError> {
        let pts_us = pts_ns / 1_000;
        let frame = self
            .session
            .decode_sample(packet, true, pts_us, pts_us, 0)
            .map_err(|err| DecodeError::Other(err.to_string()))?
            .ok_or_else(|| DecodeError::Other("VideoToolbox produced no output frame".into()))?;
        frame
            .with_locked_y_plane(|y, width, height, stride, full_range| {
                let size = ImageSize { width, height };
                validate_y_plane(y, size, stride)?;
                let range = if full_range {
                    ColorRange::Full
                } else {
                    ColorRange::Limited
                };
                on_plane(y, size, stride, range)
            })
            .map_err(|err| DecodeError::Other(err.to_string()))?
    }

    fn is_hardware(&self) -> bool {
        self.session.is_hardware()
    }
}
