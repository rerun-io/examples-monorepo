//! Zero-copy in-process Rockchip MPP hardware H.264 encoder (`librockchip_mpp.so.1`).
//!
//! Imports V4L2 `VIDIOC_EXPBUF` DMA-BUF file descriptors directly into the RK3588 VPU
//! (`MPP_BUFFER_TYPE_EXT_DMA`) with zero CPU pixel copies and zero `gst-launch-1.0`
//! subprocesses. Dynamically loaded via `dlopen` so host builds and non-Rockchip targets
//! compile without linking `librockchip_mpp` and transparently fall back to subprocess encoders.
#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::os::fd::AsRawFd;
use std::ptr;
use std::sync::OnceLock;

const MPP_CTX_ENC: i32 = 1;
const MPP_VIDEO_CODING_AVC: i32 = 7;
const MPP_FMT_YUV420SP: i32 = 0;
const MPP_BUFFER_TYPE_EXT_DMA: i32 = 2;

const MPP_SET_INPUT_TIMEOUT: i32 = 0x0020_0006;
const MPP_SET_OUTPUT_TIMEOUT: i32 = 0x0020_0007;
const MPP_ENC_SET_CFG: i32 = 0x0032_0001;
const MPP_ENC_GET_CFG: i32 = 0x0032_0002;
const MPP_ENC_SET_SEI_CFG: i32 = 0x0032_000f;
const MPP_ENC_SET_HEADER_MODE: i32 = 0x0032_8001;

const MPP_ENC_HEADER_MODE_EACH_IDR: i32 = 1;
const MPP_ENC_SEI_MODE_DISABLE: i32 = 0;
const MPP_ENC_RC_MODE_CBR: i32 = 1;
const MPP_POLL_BLOCK: i64 = -1;

type MppCtx = *mut c_void;
type MppEncCfg = *mut c_void;
type MppBuffer = *mut c_void;
type MppFrame = *mut c_void;
type MppPacket = *mut c_void;
type MppRet = i32;

#[repr(C)]
struct MppBufferInfo {
    kind: i32,
    size: usize,
    ptr: *mut c_void,
    hnd: *mut c_void,
    fd: c_int,
    index: c_int,
}

#[repr(C)]
struct MppApi {
    size: u32,
    version: u32,
    decode: *const c_void,
    decode_put_packet: *const c_void,
    decode_get_frame: *const c_void,
    encode: *const c_void,
    encode_put_frame: unsafe extern "C" fn(ctx: MppCtx, frame: MppFrame) -> MppRet,
    encode_get_packet: unsafe extern "C" fn(ctx: MppCtx, packet: *mut MppPacket) -> MppRet,
    isp: *const c_void,
    isp_put_frame: *const c_void,
    isp_get_frame: *const c_void,
    poll: *const c_void,
    dequeue: *const c_void,
    enqueue: *const c_void,
    reset: *const c_void,
    control: unsafe extern "C" fn(ctx: MppCtx, cmd: i32, param: *mut c_void) -> MppRet,
    reserv: [u32; 16],
}

struct MppLib {
    mpp_create: unsafe extern "C" fn(*mut MppCtx, *mut *const MppApi) -> MppRet,
    mpp_init: unsafe extern "C" fn(MppCtx, i32, i32) -> MppRet,
    mpp_destroy: unsafe extern "C" fn(MppCtx) -> MppRet,
    mpp_enc_cfg_init: unsafe extern "C" fn(*mut MppEncCfg) -> MppRet,
    mpp_enc_cfg_deinit: unsafe extern "C" fn(MppEncCfg) -> MppRet,
    mpp_enc_cfg_set_s32: unsafe extern "C" fn(MppEncCfg, *const c_char, i32) -> MppRet,
    mpp_buffer_import_with_tag: unsafe extern "C" fn(
        *mut c_void,
        *mut MppBufferInfo,
        *mut MppBuffer,
        *const c_char,
        *const c_char,
    ) -> MppRet,
    mpp_buffer_put_with_caller: unsafe extern "C" fn(MppBuffer, *const c_char) -> MppRet,
    mpp_frame_init: unsafe extern "C" fn(*mut MppFrame) -> MppRet,
    mpp_frame_deinit: unsafe extern "C" fn(*mut MppFrame) -> MppRet,
    mpp_frame_set_width: unsafe extern "C" fn(MppFrame, u32),
    mpp_frame_set_height: unsafe extern "C" fn(MppFrame, u32),
    mpp_frame_set_hor_stride: unsafe extern "C" fn(MppFrame, u32),
    mpp_frame_set_ver_stride: unsafe extern "C" fn(MppFrame, u32),
    mpp_frame_set_fmt: unsafe extern "C" fn(MppFrame, i32),
    mpp_frame_set_buffer: unsafe extern "C" fn(MppFrame, MppBuffer),
    mpp_frame_set_pts: unsafe extern "C" fn(MppFrame, i64),
    mpp_frame_set_eos: unsafe extern "C" fn(MppFrame, u32),
    mpp_packet_get_data: unsafe extern "C" fn(MppPacket) -> *const c_void,
    mpp_packet_get_length: unsafe extern "C" fn(MppPacket) -> usize,
    mpp_packet_deinit: unsafe extern "C" fn(*mut MppPacket) -> MppRet,
}

// SAFETY: MppLib holds function pointers from a process-lifetime dlopen handle.
unsafe impl Send for MppLib {}
unsafe impl Sync for MppLib {}

static MPP_LIB: OnceLock<Option<MppLib>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

fn mpp_lib() -> Option<&'static MppLib> {
    MPP_LIB
        .get_or_init(|| {
            for libname in [
                c"librockchip_mpp.so.1",
                c"librockchip_mpp.so.0",
                c"librockchip_mpp.so",
            ] {
                // SAFETY: NUL-terminated static CStr, standard dlopen flags.
                let handle =
                    unsafe { libc::dlopen(libname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
                if handle.is_null() {
                    continue;
                }
                // SAFETY: Every resolved symbol matches the rockchip-mpp-develop C ABI verified against headers.
                unsafe {
                    let lib = (|| -> Option<MppLib> {
                        Some(MppLib {
                            mpp_create: load_sym(handle, b"mpp_create\0")?,
                            mpp_init: load_sym(handle, b"mpp_init\0")?,
                            mpp_destroy: load_sym(handle, b"mpp_destroy\0")?,
                            mpp_enc_cfg_init: load_sym(handle, b"mpp_enc_cfg_init\0")?,
                            mpp_enc_cfg_deinit: load_sym(handle, b"mpp_enc_cfg_deinit\0")?,
                            mpp_enc_cfg_set_s32: load_sym(handle, b"mpp_enc_cfg_set_s32\0")?,
                            mpp_buffer_import_with_tag: load_sym(
                                handle,
                                b"mpp_buffer_import_with_tag\0",
                            )?,
                            mpp_buffer_put_with_caller: load_sym(
                                handle,
                                b"mpp_buffer_put_with_caller\0",
                            )?,
                            mpp_frame_init: load_sym(handle, b"mpp_frame_init\0")?,
                            mpp_frame_deinit: load_sym(handle, b"mpp_frame_deinit\0")?,
                            mpp_frame_set_width: load_sym(handle, b"mpp_frame_set_width\0")?,
                            mpp_frame_set_height: load_sym(handle, b"mpp_frame_set_height\0")?,
                            mpp_frame_set_hor_stride: load_sym(
                                handle,
                                b"mpp_frame_set_hor_stride\0",
                            )?,
                            mpp_frame_set_ver_stride: load_sym(
                                handle,
                                b"mpp_frame_set_ver_stride\0",
                            )?,
                            mpp_frame_set_fmt: load_sym(handle, b"mpp_frame_set_fmt\0")?,
                            mpp_frame_set_buffer: load_sym(handle, b"mpp_frame_set_buffer\0")?,
                            mpp_frame_set_pts: load_sym(handle, b"mpp_frame_set_pts\0")?,
                            mpp_frame_set_eos: load_sym(handle, b"mpp_frame_set_eos\0")?,
                            mpp_packet_get_data: load_sym(handle, b"mpp_packet_get_data\0")?,
                            mpp_packet_get_length: load_sym(handle, b"mpp_packet_get_length\0")?,
                            mpp_packet_deinit: load_sym(handle, b"mpp_packet_deinit\0")?,
                        })
                    })();
                    if lib.is_some() {
                        return lib;
                    }
                    libc::dlclose(handle);
                }
            }
            None
        })
        .as_ref()
}

/// Returns true if `librockchip_mpp` is available on this host (i.e. on an RK3588 cap).
pub fn is_available() -> bool {
    mpp_lib().is_some()
}

/// One hardware H.264 encoder channel backed directly by Rockchip MPP.
pub struct MppDirectEncoder {
    lib: &'static MppLib,
    ctx: MppCtx,
    mpi: *const MppApi,
    width: u32,
    height: u32,
    frame_bytes: usize,
}

// SAFETY: Each MppDirectEncoder is owned exclusively behind its camera's Mutex and has no thread affinity.
unsafe impl Send for MppDirectEncoder {}

/// `MppEncRotationCfg::MPP_ENC_ROT_180` (rk_venc_cfg.h): the VPU turns the frame while it reads it.
const MPP_ENC_ROT_180: i32 = 2;

/// The encoder's `mpp_enc_cfg` settings: NV12 input, CBR at `bps`, H.264 High 4.1. `rotate_180` turns a camera the vendor
/// mounts upside down (robot.json `rotate`) back while encoding, as the vendor recorder's `mpph264enc rotation` does: the
/// factory calibration and DataForge's recordings see those cameras turned (Cap B epipolar check, 2026-12-10).
fn encoder_settings(
    width: u32,
    height: u32,
    fps: u32,
    bps: u32,
    gop: u32,
    rotate_180: bool,
) -> Vec<(&'static str, i32)> {
    let bps_i32 = bps.min(i32::MAX as u32) as i32;
    let bps_max = ((bps as i64 * 17) / 16).min(i32::MAX as i64) as i32;
    let bps_min = ((bps as i64 * 15) / 16).max(64_000) as i32;
    let mut settings = vec![
        ("prep:width", width as i32),
        ("prep:height", height as i32),
        ("prep:hor_stride", width as i32),
        ("prep:ver_stride", height as i32),
        ("prep:format", MPP_FMT_YUV420SP),
        ("rc:mode", MPP_ENC_RC_MODE_CBR),
        ("rc:fps_in_flex", 0),
        ("rc:fps_in_num", fps as i32),
        ("rc:fps_in_denom", 1),
        ("rc:fps_out_flex", 0),
        ("rc:fps_out_num", fps as i32),
        ("rc:fps_out_denom", 1),
        ("rc:gop", gop as i32),
        ("rc:bps_target", bps_i32),
        ("rc:bps_max", bps_max),
        ("rc:bps_min", bps_min),
        ("rc:stats_time", 1),
        ("rc:qp_init", 26),
        ("rc:qp_max", 51),
        ("rc:qp_min", 10),
        ("rc:qp_max_i", 51),
        ("rc:qp_min_i", 10),
        ("codec:type", MPP_VIDEO_CODING_AVC),
        ("h264:profile", 100),
        ("h264:level", 41),
        ("h264:cabac_en", 1),
        ("h264:cabac_idc", 0),
        ("h264:trans8x8", 1),
    ];
    if rotate_180 {
        settings.push(("prep:rotation", MPP_ENC_ROT_180));
    }
    settings
}

impl MppDirectEncoder {
    /// Open and configure a zero-copy NV12 -> H.264 CBR hardware encoder channel.
    pub fn new(
        width: u32,
        height: u32,
        fps: u32,
        bps: u32,
        gop: u32,
        rotate_180: bool,
    ) -> Result<Self, String> {
        let lib = mpp_lib().ok_or_else(|| "librockchip_mpp.so not available".to_string())?;
        let mut ctx: MppCtx = ptr::null_mut();
        let mut mpi: *const MppApi = ptr::null();
        // SAFETY: Valid out-pointers for mpp_create / mpp_init.
        unsafe {
            let ret = (lib.mpp_create)(&mut ctx, &mut mpi);
            if ret != 0 || ctx.is_null() || mpi.is_null() {
                return Err(format!("mpp_create failed: {ret}"));
            }
            let mut timeout: i64 = MPP_POLL_BLOCK;
            let _ = ((*mpi).control)(
                ctx,
                MPP_SET_INPUT_TIMEOUT,
                ptr::from_mut(&mut timeout).cast::<c_void>(),
            );
            let _ = ((*mpi).control)(
                ctx,
                MPP_SET_OUTPUT_TIMEOUT,
                ptr::from_mut(&mut timeout).cast::<c_void>(),
            );
            let ret = (lib.mpp_init)(ctx, MPP_CTX_ENC, MPP_VIDEO_CODING_AVC);
            if ret != 0 {
                (lib.mpp_destroy)(ctx);
                return Err(format!("mpp_init failed: {ret}"));
            }

            let mut cfg: MppEncCfg = ptr::null_mut();
            let ret = (lib.mpp_enc_cfg_init)(&mut cfg);
            if ret != 0 || cfg.is_null() {
                (lib.mpp_destroy)(ctx);
                return Err(format!("mpp_enc_cfg_init failed: {ret}"));
            }
            let ret = ((*mpi).control)(ctx, MPP_ENC_GET_CFG, cfg);
            if ret != 0 {
                (lib.mpp_enc_cfg_deinit)(cfg);
                (lib.mpp_destroy)(ctx);
                return Err(format!("MPP_ENC_GET_CFG failed: {ret}"));
            }

            let settings = encoder_settings(width, height, fps, bps, gop, rotate_180);
            for (k, v) in &settings {
                let ck = CString::new(*k).expect("static key");
                let r = (lib.mpp_enc_cfg_set_s32)(cfg, ck.as_ptr(), *v);
                if r != 0 {
                    (lib.mpp_enc_cfg_deinit)(cfg);
                    (lib.mpp_destroy)(ctx);
                    return Err(format!("mpp_enc_cfg_set_s32({k}={v}) failed: {r}"));
                }
            }
            let ret = ((*mpi).control)(ctx, MPP_ENC_SET_CFG, cfg);
            (lib.mpp_enc_cfg_deinit)(cfg);
            if ret != 0 {
                (lib.mpp_destroy)(ctx);
                return Err(format!("MPP_ENC_SET_CFG failed: {ret}"));
            }

            // SPS/PPS before every IDR: a viewer that joins mid-run can decode from the next keyframe.
            let mut hdr_mode = MPP_ENC_HEADER_MODE_EACH_IDR;
            let ret = ((*mpi).control)(
                ctx,
                MPP_ENC_SET_HEADER_MODE,
                ptr::from_mut(&mut hdr_mode).cast::<c_void>(),
            );
            if ret != 0 {
                (lib.mpp_destroy)(ctx);
                return Err(format!("MPP_ENC_SET_HEADER_MODE failed: {ret}"));
            }
            let mut sei_mode = MPP_ENC_SEI_MODE_DISABLE;
            let _ = ((*mpi).control)(
                ctx,
                MPP_ENC_SET_SEI_CFG,
                ptr::from_mut(&mut sei_mode).cast::<c_void>(),
            );
        }
        Ok(Self {
            lib,
            ctx,
            mpi,
            width,
            height,
            frame_bytes: (width as usize) * (height as usize) * 3 / 2,
        })
    }

    /// Encode one V4L2 NV12 DMA-BUF with zero CPU pixel copies.
    ///
    /// Returns `(annex_b_bytes, is_keyframe)`. Blocks until the RK3588 VPU finishes reading
    /// the DMA-BUF (~1.5 ms for 1080p) and releases the imported `MppBuffer` before returning.
    pub fn encode_dmabuf(
        &mut self,
        dmabuf: std::os::fd::BorrowedFd<'_>,
        pts_ns: i64,
    ) -> Result<(Vec<u8>, bool), String> {
        const TAG: &CStr = c"robocap";
        const CALLER: &CStr = c"encode_dmabuf";

        let mut info = MppBufferInfo {
            kind: MPP_BUFFER_TYPE_EXT_DMA,
            size: self.frame_bytes,
            ptr: ptr::null_mut(),
            hnd: ptr::null_mut(),
            fd: dmabuf.as_raw_fd(),
            index: 0,
        };
        let mut mpp_buf: MppBuffer = ptr::null_mut();
        let mut frame: MppFrame = ptr::null_mut();
        let mut packet: MppPacket = ptr::null_mut();

        // SAFETY: Valid MPP context, imported external DMA-BUF stays live while this call runs.
        unsafe {
            let ret = (self.lib.mpp_buffer_import_with_tag)(
                ptr::null_mut(),
                &mut info,
                &mut mpp_buf,
                TAG.as_ptr(),
                CALLER.as_ptr(),
            );
            if ret != 0 || mpp_buf.is_null() {
                return Err(format!("mpp_buffer_import({dmabuf:?}) failed: {ret}"));
            }

            let ret = (self.lib.mpp_frame_init)(&mut frame);
            if ret != 0 || frame.is_null() {
                (self.lib.mpp_buffer_put_with_caller)(mpp_buf, CALLER.as_ptr());
                return Err(format!("mpp_frame_init failed: {ret}"));
            }

            (self.lib.mpp_frame_set_width)(frame, self.width);
            (self.lib.mpp_frame_set_height)(frame, self.height);
            (self.lib.mpp_frame_set_hor_stride)(frame, self.width);
            (self.lib.mpp_frame_set_ver_stride)(frame, self.height);
            (self.lib.mpp_frame_set_fmt)(frame, MPP_FMT_YUV420SP);
            (self.lib.mpp_frame_set_buffer)(frame, mpp_buf);
            (self.lib.mpp_frame_set_pts)(frame, pts_ns);
            (self.lib.mpp_frame_set_eos)(frame, 0);

            let put_ret = ((*self.mpi).encode_put_frame)(self.ctx, frame);
            let get_ret = if put_ret == 0 {
                ((*self.mpi).encode_get_packet)(self.ctx, &mut packet)
            } else {
                put_ret
            };

            // Release frame + imported DMA-BUF reference immediately now that VPU encoding completed.
            (self.lib.mpp_frame_deinit)(&mut frame);
            (self.lib.mpp_buffer_put_with_caller)(mpp_buf, CALLER.as_ptr());

            if put_ret != 0 {
                return Err(format!("encode_put_frame failed: {put_ret}"));
            }
            if get_ret != 0 || packet.is_null() {
                return Err(format!("encode_get_packet failed: {get_ret}"));
            }

            let data_ptr = (self.lib.mpp_packet_get_data)(packet).cast::<u8>();
            let len = (self.lib.mpp_packet_get_length)(packet);
            let bytes = if !data_ptr.is_null() && len > 0 {
                std::slice::from_raw_parts(data_ptr, len).to_vec()
            } else {
                Vec::new()
            };
            (self.lib.mpp_packet_deinit)(&mut packet);

            let keyframe = super::has_nal(&bytes, 5);
            Ok((bytes, keyframe))
        }
    }
}

impl Drop for MppDirectEncoder {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: ctx was returned by mpp_create and owned exclusively by self.
            unsafe {
                (self.lib.mpp_destroy)(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turned_camera_is_encoded_turned_back_by_the_vpu() {
        // Cap B, 2026-12-10: the factory calibration fits the vendor's eye frames (epipolar 7.5 / 8.3 px) and the raw DMA-BUF
        // frames only after a 180 degree turn (4.9 / 0.98 px; as read 138 / 216 px). MPP turns them back while encoding.
        let turned = encoder_settings(1920, 1080, 30, 2_500_000, 30, true);
        assert!(
            turned.contains(&("prep:rotation", MPP_ENC_ROT_180)),
            "{turned:?}"
        );
        let upright = encoder_settings(1920, 1080, 30, 2_500_000, 30, false);
        assert!(
            !upright.iter().any(|(key, _)| *key == "prep:rotation"),
            "{upright:?}"
        );
        assert!(
            upright.contains(&("prep:width", 1920))
                && upright.contains(&("rc:bps_target", 2_500_000))
        );
    }
}
