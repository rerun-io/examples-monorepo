//! Bitstream framing (AV1 `av1C`, H.264/H.265 Annex B <-> AVCC/HVCC) and bounded-memory streaming decode
//! of catalog video packets.

pub mod annex_b;
pub mod av1_config;
#[cfg(all(not(target_vendor = "apple"), feature = "catalog-cpu-decode"))]
mod cpu;
mod rav1d;
pub mod stream;
#[cfg(target_vendor = "apple")]
mod vt;

pub use annex_b::{annex_b_to_length_prefixed, extract_param_sets, split_annex_b};
pub use av1_config::{Av1Config, parse_av1_config};
pub use stream::{ChannelReader, DecoderPref, spawn_streaming_decoder};

use slam_rs::catalog::reader::Packet;

/// Uniform single-packet decoder implemented by Apple VideoToolbox and pure-Rust `re_rav1d`.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub(crate) trait CameraDecoder: Send {
    fn decode_one(&mut self, packet: &Packet, dst: Option<&mut [u8]>) -> Result<(), String>;
}
