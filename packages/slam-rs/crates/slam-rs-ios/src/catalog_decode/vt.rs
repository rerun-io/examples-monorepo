//! Apple VideoToolbox hardware decoder FFI (`src/vt_decode.m`).

use super::CameraDecoder;
use super::av1_config::parse_av1_config;
use kornia_image::ImageSize;
use kornia_staging_io::container::mp4::VideoCodec as NalCodec;
use kornia_staging_io::container::nal::{annex_b_to_length_prefixed, extract_param_sets};
use slam_rs::catalog::VideoCodec;
use slam_rs::catalog::luma::LumaConverter;
use slam_rs::catalog::reader::Packet;
use std::ffi::c_void;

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

pub(crate) struct VtCameraDecoder {
    raw: *mut SlamVtDecoder,
    codec: VideoCodec,
    converter: LumaConverter,
    using_hw: bool,
}

// SAFETY: `SlamVtDecoder` is owned exclusively by one decoder thread and never shared concurrently.
unsafe impl Send for VtCameraDecoder {}

impl Drop for VtCameraDecoder {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { slam_vt_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

struct CallbackCtx<'a> {
    converter: LumaConverter,
    codec: VideoCodec,
    dst: Option<&'a mut [u8]>,
    error: Option<String>,
}

unsafe extern "C" fn frame_trampoline(
    ctx: *mut c_void,
    y_plane: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    full_range: i32,
) -> i32 {
    let state = unsafe { &mut *(ctx as *mut CallbackCtx<'_>) };
    let Some(dst) = state.dst.as_deref_mut() else {
        return 0;
    };
    if y_plane.is_null() {
        state.error = Some("VideoToolbox delivered null Y plane".into());
        return -9;
    }
    let Some(plane_len) = height.checked_mul(stride) else {
        state.error = Some("VideoToolbox plane extent overflow".into());
        return -10;
    };
    let y = unsafe { std::slice::from_raw_parts(y_plane, plane_len) };
    let bypass_range = state.codec == VideoCodec::H264 || full_range != 0;
    if let Err(err) = state.converter.convert(
        y,
        ImageSize { width, height },
        stride,
        bypass_range,
        Some(dst),
    ) {
        state.error = Some(err.to_string());
        return -11;
    }
    0
}

impl VtCameraDecoder {
    pub(crate) fn new(
        codec: VideoCodec,
        first_packet: &[u8],
        converter: LumaConverter,
    ) -> Result<Self, String> {
        let mut status: i32 = 0;
        let raw = match codec {
            VideoCodec::Av1 => {
                let cfg = parse_av1_config(first_packet)?;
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
            VideoCodec::H264 | VideoCodec::H265 => {
                let nal_codec = if codec == VideoCodec::H265 {
                    NalCodec::H265
                } else {
                    NalCodec::H264
                };
                let params = extract_param_sets(nal_codec, first_packet);
                if params.is_empty() {
                    return Err("first packet lacks SPS/PPS parameter sets".into());
                }
                let ptrs: Vec<*const u8> = params.iter().map(|p| p.as_ptr()).collect();
                let lens: Vec<usize> = params.iter().map(|p| p.len()).collect();
                if nal_codec == NalCodec::H265 {
                    unsafe {
                        slam_vt_create_h265(
                            ptrs.as_ptr(),
                            lens.as_ptr(),
                            params.len(),
                            1,
                            &mut status,
                        )
                    }
                } else {
                    unsafe {
                        slam_vt_create_h264(
                            ptrs.as_ptr(),
                            lens.as_ptr(),
                            params.len(),
                            1,
                            &mut status,
                        )
                    }
                }
            }
        };
        if raw.is_null() {
            return Err(format!(
                "VideoToolbox {codec:?} session creation failed (OSStatus {status})"
            ));
        }
        let using_hw = unsafe { slam_vt_is_hw(raw) } != 0;
        Ok(Self {
            raw,
            codec,
            converter,
            using_hw,
        })
    }

    pub(crate) fn using_hw(&self) -> bool {
        self.using_hw
    }
}

impl CameraDecoder for VtCameraDecoder {
    fn decode_one(&mut self, packet: &Packet, dst: Option<&mut [u8]>) -> Result<(), String> {
        let converted: Vec<u8>;
        let payload: &[u8] = match self.codec {
            VideoCodec::Av1 => packet.data.as_ref(),
            VideoCodec::H264 => {
                converted = annex_b_to_length_prefixed(NalCodec::H264, packet.data.as_ref());
                &converted
            }
            VideoCodec::H265 => {
                converted = annex_b_to_length_prefixed(NalCodec::H265, packet.data.as_ref());
                &converted
            }
        };
        if payload.is_empty() {
            return Err("empty video payload after framing".into());
        }
        let mut ctx = CallbackCtx {
            converter: self.converter,
            codec: self.codec,
            dst,
            error: None,
        };
        let mut status: i32 = 0;
        let rc = unsafe {
            slam_vt_decode_packet(
                self.raw,
                payload.as_ptr(),
                payload.len(),
                packet.t,
                frame_trampoline,
                (&mut ctx as *mut CallbackCtx<'_>).cast(),
                &mut status,
            )
        };
        if let Some(err) = ctx.error {
            return Err(err);
        }
        if rc <= 0 {
            return Err(format!(
                "VideoToolbox {:?} decode failed (rc={rc}, OSStatus={status})",
                self.codec
            ));
        }
        Ok(())
    }
}
