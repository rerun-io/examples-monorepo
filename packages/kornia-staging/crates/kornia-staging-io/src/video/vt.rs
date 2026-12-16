#![allow(unsafe_code)] // FFI calls into Apple VideoToolbox (`src/video/vt_decode.m`).
//! Apple VideoToolbox hardware packet decoder for H.264, H.265, and AV1.

use std::ffi::c_void;

use kornia_image::ImageSize;

use super::decoder::{validate_y_plane, ColorRange, DecodeError, PacketDecoder, PlaneCallback};
use crate::container::av1::parse_av1_config;
use crate::container::mp4::VideoCodec as NalCodec;
use crate::container::nal::{annex_b_to_length_prefixed, extract_param_sets};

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
    /// The Annex-B NAL codec, or `None` for AV1.
    fn nal(self) -> Option<NalCodec> {
        match self {
            Self::H264 => Some(NalCodec::H264),
            Self::H265 => Some(NalCodec::H265),
            Self::Av1 => None,
        }
    }
}

#[repr(C)]
struct SlamVtDecoder {
    _private: [u8; 0],
}

type SlamVtFrameCb = unsafe extern "C" fn(
    ctx: *mut c_void,
    y_plane: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    full_range: i32,
) -> i32;

unsafe extern "C" {
    fn slam_vt_create_av1(
        width: i32,
        height: i32,
        av1c_ptr: *const u8,
        av1c_len: usize,
        color_range_hint: i32,
        out_status: *mut i32,
    ) -> *mut SlamVtDecoder;
    fn slam_vt_create_h264(
        param_ptrs: *const *const u8,
        param_lens: *const usize,
        param_count: usize,
        color_range_hint: i32,
        out_status: *mut i32,
    ) -> *mut SlamVtDecoder;
    fn slam_vt_create_h265(
        param_ptrs: *const *const u8,
        param_lens: *const usize,
        param_count: usize,
        color_range_hint: i32,
        out_status: *mut i32,
    ) -> *mut SlamVtDecoder;
    fn slam_vt_is_hw(dec: *const SlamVtDecoder) -> i32;
    fn slam_vt_decode_packet(
        dec: *mut SlamVtDecoder,
        data: *const u8,
        len: usize,
        pts_ns: i64,
        cb: SlamVtFrameCb,
        ctx: *mut c_void,
        out_status: *mut i32,
    ) -> i32;
    fn slam_vt_destroy(dec: *mut SlamVtDecoder);
}

/// Synchronous Apple VideoToolbox packet decoder delivering borrowed 8-bit luma planes.
pub struct VideoToolboxDecoder {
    raw: *mut SlamVtDecoder,
    codec: VtCodec,
    using_hw: bool,
}

// SAFETY: `SlamVtDecoder` is owned exclusively by one decoder thread and never shared concurrently.
unsafe impl Send for VideoToolboxDecoder {}

impl Drop for VideoToolboxDecoder {
    fn drop(&mut self) {
        // SAFETY: `open` returns only a non-null `raw` from a successful `slam_vt_create_*` call, owned solely here.
        unsafe { slam_vt_destroy(self.raw) };
    }
}

struct CallbackCtx<'a> {
    on_plane: PlaneCallback<'a>,
    error: Option<DecodeError>,
}

unsafe extern "C" fn frame_trampoline(
    ctx: *mut c_void,
    y_plane: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    full_range: i32,
) -> i32 {
    // SAFETY: `ctx` points to a live `CallbackCtx` on the caller's stack for the duration of the synchronous decode call.
    let state = unsafe { &mut *(ctx as *mut CallbackCtx<'_>) };
    if y_plane.is_null() {
        state.error = Some(DecodeError::InvalidPlane);
        return -9;
    }
    let Some(plane_len) = height.checked_mul(stride) else {
        state.error = Some(DecodeError::PlaneOverflow);
        return -10;
    };
    // SAFETY: VideoToolbox locked the CVPixelBuffer read-only for the duration of this callback.
    let y = unsafe { std::slice::from_raw_parts(y_plane, plane_len) };
    let size = ImageSize { width, height };
    if let Err(err) = validate_y_plane(y, size, stride) {
        state.error = Some(err);
        return -11;
    }
    let range = if full_range != 0 {
        ColorRange::Full
    } else {
        ColorRange::Limited
    };
    if let Err(err) = (state.on_plane)(y, size, stride, range) {
        state.error = Some(err);
        return -12;
    }
    0
}

impl VideoToolboxDecoder {
    /// Open a VideoToolbox decompression session configured from the stream's first keyframe packet.
    ///
    /// # Errors
    /// Returns [`DecodeError::Other`] when parameter sets/sequence header are missing or VideoToolbox refuses the stream.
    pub fn open(codec: VtCodec, first_packet: &[u8]) -> Result<Self, DecodeError> {
        let mut status: i32 = 0;
        let raw = match codec.nal() {
            None => {
                let cfg = parse_av1_config(first_packet).map_err(DecodeError::Other)?;
                // SAFETY: `av1c` pointer/length are valid for this synchronous session-creation call.
                unsafe {
                    slam_vt_create_av1(
                        cfg.width as i32,
                        cfg.height as i32,
                        cfg.av1c.as_ptr(),
                        cfg.av1c.len(),
                        i32::from(cfg.full_range),
                        &mut status,
                    )
                }
            }
            Some(nal) => {
                let params = extract_param_sets(nal, first_packet);
                if params.is_empty() {
                    return Err(DecodeError::Other(
                        "first packet lacks SPS/PPS parameter sets".into(),
                    ));
                }
                let ptrs: Vec<*const u8> = params.iter().map(|p| p.as_ptr()).collect();
                let lens: Vec<usize> = params.iter().map(|p| p.len()).collect();
                let create: unsafe extern "C" fn(
                    *const *const u8,
                    *const usize,
                    usize,
                    i32,
                    *mut i32,
                ) -> *mut SlamVtDecoder = match nal {
                    NalCodec::H264 => slam_vt_create_h264,
                    NalCodec::H265 => slam_vt_create_h265,
                };
                // SAFETY: parameter set pointers and lengths remain valid for this call.
                unsafe { create(ptrs.as_ptr(), lens.as_ptr(), params.len(), 1, &mut status) }
            }
        };
        if raw.is_null() {
            return Err(DecodeError::Other(format!(
                "VideoToolbox {codec:?} session creation failed (OSStatus {status})"
            )));
        }
        // SAFETY: `raw` is non-null and live.
        let using_hw = unsafe { slam_vt_is_hw(raw) } != 0;
        Ok(Self {
            raw,
            codec,
            using_hw,
        })
    }
}

impl PacketDecoder for VideoToolboxDecoder {
    fn decode_packet(
        &mut self,
        packet: &[u8],
        pts_ns: i64,
        on_plane: PlaneCallback<'_>,
    ) -> Result<(), DecodeError> {
        let converted: Vec<u8>;
        let payload: &[u8] = match self.codec.nal() {
            None => packet,
            Some(nal) => {
                converted = annex_b_to_length_prefixed(nal, packet);
                &converted
            }
        };
        if payload.is_empty() {
            return Err(DecodeError::Other(
                "empty video payload after framing".into(),
            ));
        }
        let mut ctx = CallbackCtx {
            on_plane,
            error: None,
        };
        let mut status: i32 = 0;
        // SAFETY: `raw`, `payload`, and `ctx` remain valid for the synchronous decode call.
        let rc = unsafe {
            slam_vt_decode_packet(
                self.raw,
                payload.as_ptr(),
                payload.len(),
                pts_ns,
                frame_trampoline,
                (&mut ctx as *mut CallbackCtx<'_>).cast(),
                &mut status,
            )
        };
        if let Some(err) = ctx.error {
            return Err(err);
        }
        if rc <= 0 {
            return Err(DecodeError::Other(format!(
                "VideoToolbox {:?} decode failed (rc={rc}, OSStatus={status})",
                self.codec
            )));
        }
        Ok(())
    }

    fn is_hardware(&self) -> bool {
        self.using_hw
    }
}
