//! Packet video input and output.
mod annex_b;
pub use annex_b::{has_nal, AccessUnit, AccessUnitSplitter, Codec};

#[cfg(all(unix, feature = "encoder"))]
mod process_encoder;
#[cfg(all(unix, feature = "encoder"))]
pub use process_encoder::{EncodedSample, EncoderConfig, EncoderStats, ProcessEncoder, VideoError};

#[cfg(all(target_os = "linux", feature = "encoder"))]
mod mpp;
#[cfg(all(target_os = "linux", feature = "encoder"))]
pub use mpp::{is_available as mpp_is_available, MppDirectEncoder};

#[cfg(all(unix, feature = "encoder"))]
mod h264;
#[cfg(all(unix, feature = "encoder"))]
pub use h264::H264Encoder;

mod decoder;
pub use decoder::{
    validate_y_plane, ColorRange, DecodeError, DecodedLuma16Frame, DecodedRgbFrame,
    Luma16PacketDecoder, PacketDecoder, PlaneCallback, RgbPacketDecoder,
};

#[cfg(feature = "decoder-openh264")]
pub use decoder::OpenH264Decoder;

#[cfg(all(unix, feature = "decoder-dav1d"))]
pub use decoder::Dav1dDecoder;

#[cfg(feature = "decoder-rav1d")]
pub use decoder::Rav1dDecoder;

#[cfg(all(unix, feature = "decoder-ffmpeg"))]
mod ffmpeg_decoder;
#[cfg(all(unix, feature = "decoder-ffmpeg"))]
pub use ffmpeg_decoder::{FfmpegCodec, FfmpegDecoder};

#[cfg(all(target_vendor = "apple", feature = "decoder-videotoolbox"))]
mod vt;
#[cfg(all(target_vendor = "apple", feature = "decoder-videotoolbox"))]
pub use vt::{VideoToolboxDecoder, VtCodec};
