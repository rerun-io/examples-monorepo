//! Bitstream framing (AV1 `av1C`, H.264/H.265 Annex B <-> AVCC/HVCC), luma conversion matching
//! `slam-rs-cli/src/decode.rs`, and bounded-memory streaming decode of catalog video packets.

use kornia_image::ImageSize;
use slam_rs::catalog::reader::Packet;
use slam_rs::catalog::{Frameset, VideoCodec};
use std::io;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

/// Studio-range (16..235) -> full-range (0..255) LUT matching `slam-rs-cli/src/decode.rs`.
const STUDIO_RANGE: [u8; 256] = {
    let mut values = [0; 256];
    let mut i = 0;
    while i < 256 {
        let value = ((i as i32 - 16) * 255 + 109).div_euclid(219);
        values[i] = if value < 0 {
            0
        } else if value > 255 {
            255
        } else {
            value as u8
        };
        i += 1;
    }
    values
};

/// Validates decoded luma geometry and writes into the destination gray8 buffer with optional area downscale.
#[derive(Clone, Copy)]
pub struct LumaConverter {
    pub output: ImageSize,
    pub input: ImageSize,
    pub downscale: usize,
}

impl LumaConverter {
    pub fn new(output: ImageSize, downscale: usize) -> Result<Self, String> {
        let Some((width, height)) = output
            .width
            .checked_mul(downscale)
            .zip(output.height.checked_mul(downscale))
        else {
            return Err("geometry overflow".into());
        };
        if width == 0 || height == 0 || output.width.checked_mul(output.height).is_none() {
            return Err("zero or overflowing geometry".into());
        }
        Ok(Self {
            output,
            input: ImageSize { width, height },
            downscale,
        })
    }

    pub fn convert_into(
        &self,
        y: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        bypass_range: bool,
        out: &mut [u8],
    ) -> Result<(), String> {
        let size = ImageSize { width, height };
        if size != self.input {
            return Err(format!(
                "decoded geometry {}x{} disagrees with expected {}x{}",
                width, height, self.input.width, self.input.height
            ));
        }
        let extent = height
            .checked_sub(1)
            .and_then(|n| n.checked_mul(stride))
            .and_then(|n| n.checked_add(width));
        if width == 0 || stride < width || !extent.is_some_and(|n| n <= y.len()) {
            return Err("invalid decoded Y plane extent".into());
        }
        if out.len() != self.output.width * self.output.height {
            return Err("output buffer size mismatch".into());
        }
        if self.downscale > 1 {
            kornia_staging_imgproc::resize::resize_area_u8_into::<1>(
                y,
                (self.input.width, self.input.height),
                stride,
                out,
                (self.output.width, self.output.height),
            )
            .map_err(|e| format!("resize: {e}"))?;
        } else {
            for (source, row) in y
                .chunks(stride)
                .take(self.input.height)
                .zip(out.chunks_exact_mut(self.output.width))
            {
                if bypass_range {
                    row.copy_from_slice(&source[..self.input.width]);
                } else {
                    for (target, &pixel) in row.iter_mut().zip(source) {
                        *target = STUDIO_RANGE[usize::from(pixel)];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Parsed AV1 Sequence Header metadata plus the ISO-BMFF `av1C` configuration box VideoToolbox expects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Av1Config {
    pub width: u32,
    pub height: u32,
    pub full_range: bool,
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

/// Split an Annex-B bitstream (`00 00 01` or `00 00 00 01` start codes) into individual NAL slices.
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut nals = Vec::with_capacity(starts.len());
    for (idx, &(_, payload_start)) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).map_or(data.len(), |&(s, _)| s);
        if payload_start < end {
            nals.push(&data[payload_start..end]);
        }
    }
    nals
}

fn nal_type(nal: &[u8], is_h265: bool) -> Option<u8> {
    let first = *nal.first()?;
    Some(if is_h265 {
        (first >> 1) & 0x3f
    } else {
        first & 0x1f
    })
}

/// Convert Annex-B NAL units to 4-byte length-prefixed AVCC/HVCC, dropping parameter sets and AUDs.
pub fn annex_b_to_length_prefixed(data: &[u8], is_h265: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    for nal in split_annex_b(data) {
        let Some(t) = nal_type(nal, is_h265) else {
            continue;
        };
        let skip = if is_h265 {
            matches!(t, 32..=35)
        } else {
            matches!(t, 7..=9)
        };
        if skip {
            continue;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

/// Extract H.264 SPS/PPS or H.265 VPS/SPS/PPS parameter sets from the first keyframe.
pub fn extract_param_sets(data: &[u8], is_h265: bool) -> Vec<&[u8]> {
    split_annex_b(data)
        .into_iter()
        .filter(|nal| {
            nal_type(nal, is_h265).is_some_and(|t| {
                if is_h265 {
                    matches!(t, 32..=34)
                } else {
                    matches!(t, 7 | 8)
                }
            })
        })
        .collect()
}

#[cfg(target_vendor = "apple")]
mod apple_vt {
    use super::*;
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

    pub struct VtCameraDecoder {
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
        let Some(plane_len) = height.checked_mul(stride) else {
            state.error = Some("VideoToolbox plane extent overflow".into());
            return -10;
        };
        let y = unsafe { std::slice::from_raw_parts(y_plane, plane_len) };
        let bypass_range = state.codec == VideoCodec::H264 || full_range != 0;
        if let Err(err) = state
            .converter
            .convert_into(y, width, height, stride, bypass_range, dst)
        {
            state.error = Some(err);
            return -11;
        }
        0
    }

    impl VtCameraDecoder {
        pub fn new(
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
                    let is_h265 = codec == VideoCodec::H265;
                    let params = extract_param_sets(first_packet, is_h265);
                    if params.is_empty() {
                        return Err("first packet lacks SPS/PPS parameter sets".into());
                    }
                    let ptrs: Vec<*const u8> = params.iter().map(|p| p.as_ptr()).collect();
                    let lens: Vec<usize> = params.iter().map(|p| p.len()).collect();
                    if is_h265 {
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

        pub fn using_hw(&self) -> bool {
            self.using_hw
        }

        pub fn decode_one(
            &mut self,
            packet: &Packet,
            dst: Option<&mut [u8]>,
        ) -> Result<(), String> {
            let converted: Vec<u8>;
            let payload: &[u8] = match self.codec {
                VideoCodec::Av1 => packet.data.as_ref(),
                VideoCodec::H264 => {
                    converted = annex_b_to_length_prefixed(packet.data.as_ref(), false);
                    &converted
                }
                VideoCodec::H265 => {
                    converted = annex_b_to_length_prefixed(packet.data.as_ref(), true);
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
}

/// Pure-Rust `re_rav1d` AV1 software decoder (used as automatic fallback when VideoToolbox lacks AV1,
/// e.g. on iOS Simulator, or when `decoder = "sw"` is requested for bit-exact parity checks).
#[allow(dead_code)]
struct Rav1dCameraDecoder {
    decoder: re_rav1d::Decoder,
    converter: LumaConverter,
}

#[allow(dead_code)]
impl Rav1dCameraDecoder {
    fn new(converter: LumaConverter) -> Result<Self, String> {
        let mut settings = re_rav1d::Settings::new();
        settings.set_n_threads(2);
        settings.set_max_frame_delay(1);
        let decoder = re_rav1d::Decoder::with_settings(&settings)
            .map_err(|e| format!("re_rav1d open: {e:?}"))?;
        Ok(Self { decoder, converter })
    }

    fn decode_one(&mut self, packet: &Packet, mut dst: Option<&mut [u8]>) -> Result<(), String> {
        let mut pending = Some(packet.data.as_ref().to_vec());
        let mut got_picture = false;
        while !got_picture {
            if let Some(data) = pending.take() {
                match self.decoder.send_data(data, None, Some(packet.t), None) {
                    Ok(()) | Err(re_rav1d::Error::Again) => {}
                    Err(e) => return Err(format!("re_rav1d send_data: {e:?}")),
                }
            } else {
                match self.decoder.send_pending_data() {
                    Ok(()) | Err(re_rav1d::Error::Again) => {}
                    Err(e) => return Err(format!("re_rav1d send_pending_data: {e:?}")),
                }
            }
            match self.decoder.get_picture() {
                Ok(pic) => {
                    if let Some(out) = dst.as_deref_mut() {
                        let plane = pic.plane(re_rav1d::PlanarImageComponent::Y);
                        let stride = pic.stride(re_rav1d::PlanarImageComponent::Y) as usize;
                        let full_range =
                            matches!(pic.color_range(), re_rav1d::pixel::YUVRange::Full);
                        self.converter.convert_into(
                            plane.as_ref(),
                            pic.width() as usize,
                            pic.height() as usize,
                            stride,
                            full_range,
                            out,
                        )?;
                    }
                    got_picture = true;
                }
                Err(re_rav1d::Error::Again) => {
                    if pending.is_none() {
                        // A temporal unit with no visible output frame should not occur in Rerun VideoStream,
                        // but avoid spinning indefinitely if one does.
                        return Err("re_rav1d returned Again after full packet".into());
                    }
                }
                Err(e) => return Err(format!("re_rav1d get_picture: {e:?}")),
            }
        }
        Ok(())
    }
}

/// Bounded-memory streaming reader that feeds decoded framesets (`cam_0 || cam_1 || ...`) to `PixelSource::Stream`.
pub struct ChannelReader {
    rx: Receiver<Result<Vec<u8>, String>>,
    recycle: Option<SyncSender<Vec<u8>>>,
    current: Vec<u8>,
    offset: usize,
    _worker: Option<std::thread::JoinHandle<()>>,
}

impl io::Read for ChannelReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while self.offset >= self.current.len() {
            if !self.current.is_empty()
                && let Some(recycle) = &self.recycle
            {
                let old = std::mem::take(&mut self.current);
                let _ = recycle.try_send(old);
            }
            match self.rx.recv() {
                Ok(Ok(next)) => {
                    self.current = next;
                    self.offset = 0;
                }
                Ok(Err(err)) => return Err(io::Error::other(err)),
                Err(_) => return Ok(0),
            }
        }
        let n = (self.current.len() - self.offset).min(buf.len());
        buf[..n].copy_from_slice(&self.current[self.offset..self.offset + n]);
        self.offset += n;
        Ok(n)
    }
}

/// Spawn a bounded-memory streaming decoder thread for all cameras of a catalog segment.
/// Keeps at most 4 decoded framesets in flight so stereo sequences stay well under iOS jetsam limits.
pub fn spawn_streaming_decoder(
    videos: Vec<Vec<Packet>>,
    framesets: Vec<Frameset>,
    codecs: Vec<VideoCodec>,
    resolution_wh: Vec<(usize, usize)>,
    downscale: u32,
    decoder_pref: &str,
) -> Result<ChannelReader, String> {
    if videos.len() != codecs.len() || videos.len() != resolution_wh.len() {
        return Err("camera metadata length mismatch".into());
    }
    let converters: Vec<LumaConverter> = resolution_wh
        .iter()
        .map(|&(w, h)| {
            LumaConverter::new(
                ImageSize {
                    width: w,
                    height: h,
                },
                downscale as usize,
            )
        })
        .collect::<Result<_, _>>()?;
    let frame_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();

    #[cfg(target_vendor = "apple")]
    {
        enum AppleCameraDecoder {
            Vt(apple_vt::VtCameraDecoder),
            SwAv1(Rav1dCameraDecoder),
        }
        impl AppleCameraDecoder {
            fn decode_one(
                &mut self,
                packet: &Packet,
                dst: Option<&mut [u8]>,
            ) -> Result<(), String> {
                match self {
                    Self::Vt(d) => d.decode_one(packet, dst),
                    Self::SwAv1(d) => d.decode_one(packet, dst),
                }
            }
        }

        let mut decoders: Vec<AppleCameraDecoder> = Vec::with_capacity(videos.len());
        for (cam, video) in videos.iter().enumerate() {
            let first = video
                .first()
                .ok_or_else(|| format!("camera {cam} has no video packets"))?;
            let dec = if codecs[cam] == VideoCodec::Av1 && decoder_pref == "sw" {
                eprintln!("SLAMIOS catalog decoder cam={cam} codec=Av1 backend=re_rav1d");
                AppleCameraDecoder::SwAv1(Rav1dCameraDecoder::new(converters[cam])?)
            } else {
                match apple_vt::VtCameraDecoder::new(
                    codecs[cam],
                    first.data.as_ref(),
                    converters[cam],
                ) {
                    Ok(vt) => {
                        eprintln!(
                            "SLAMIOS catalog decoder cam={cam} codec={:?} vt_hw={}",
                            codecs[cam],
                            vt.using_hw()
                        );
                        AppleCameraDecoder::Vt(vt)
                    }
                    Err(err) if codecs[cam] == VideoCodec::Av1 && decoder_pref != "hw" => {
                        eprintln!(
                            "SLAMIOS catalog decoder cam={cam} codec=Av1 vt_failed=({err}) fallback=re_rav1d"
                        );
                        AppleCameraDecoder::SwAv1(Rav1dCameraDecoder::new(converters[cam])?)
                    }
                    Err(err) => return Err(err),
                }
            };
            decoders.push(dec);
        }
        let (tx, rx) = sync_channel::<Result<Vec<u8>, String>>(4);
        let (recycle_tx, recycle_rx) = sync_channel::<Vec<u8>>(5);
        let worker = std::thread::Builder::new()
            .name("slam-vt-decode".into())
            .spawn(move || {
                let mut pkt_cursors = vec![0usize; videos.len()];
                for set in &framesets {
                    let mut buf = recycle_rx
                        .try_recv()
                        .ok()
                        .filter(|v| v.len() == frame_bytes)
                        .unwrap_or_else(|| vec![0u8; frame_bytes]);
                    let mut cam_off = 0usize;
                    let mut failed = None;
                    for (cam, &(w, h)) in resolution_wh.iter().enumerate() {
                        let target_idx = set.1[cam];
                        while pkt_cursors[cam] < target_idx {
                            let idx = pkt_cursors[cam];
                            if let Err(err) = decoders[cam].decode_one(&videos[cam][idx], None) {
                                failed = Some(format!("cam {cam} skip pkt {idx}: {err}"));
                                break;
                            }
                            pkt_cursors[cam] += 1;
                        }
                        if failed.is_some() {
                            break;
                        }
                        let plane = &mut buf[cam_off..cam_off + w * h];
                        if let Err(err) =
                            decoders[cam].decode_one(&videos[cam][target_idx], Some(plane))
                        {
                            failed = Some(format!("cam {cam} pkt {target_idx}: {err}"));
                            break;
                        }
                        pkt_cursors[cam] = target_idx + 1;
                        cam_off += w * h;
                    }
                    if let Some(err) = failed {
                        let _ = tx.send(Err(err));
                        return;
                    }
                    if tx.send(Ok(buf)).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| format!("spawn vt decoder: {e}"))?;
        Ok(ChannelReader {
            rx,
            recycle: Some(recycle_tx),
            current: Vec::new(),
            offset: 0,
            _worker: Some(worker),
        })
    }

    #[cfg(all(not(target_vendor = "apple"), feature = "catalog-cpu-decode"))]
    {
        let _ = decoder_pref;
        spawn_cpu_decoder(
            videos,
            framesets,
            codecs,
            resolution_wh,
            converters,
            frame_bytes,
        )
    }

    #[cfg(all(not(target_vendor = "apple"), not(feature = "catalog-cpu-decode")))]
    {
        let _ = (
            videos,
            framesets,
            codecs,
            converters,
            frame_bytes,
            decoder_pref,
        );
        Err(
            "catalog video decoding requires Apple VideoToolbox or feature `catalog-cpu-decode`"
                .into(),
        )
    }
}

#[cfg(all(not(target_vendor = "apple"), feature = "catalog-cpu-decode"))]
fn dav1d_library() -> String {
    std::env::var("SLAM_RS_DAV1D_LIB").unwrap_or_else(|_| "libdav1d.so.6".into())
}

#[cfg(all(not(target_vendor = "apple"), feature = "catalog-cpu-decode"))]
fn spawn_cpu_decoder(
    videos: Vec<Vec<Packet>>,
    framesets: Vec<Frameset>,
    codecs: Vec<VideoCodec>,
    resolution_wh: Vec<(usize, usize)>,
    converters: Vec<LumaConverter>,
    frame_bytes: usize,
) -> Result<ChannelReader, String> {
    use kornia_staging_io::video::{ColorRange, PacketCodec, decode_packets};
    let (tx, rx) = sync_channel::<Result<Vec<u8>, String>>(4);
    let worker = std::thread::Builder::new()
        .name("slam-cpu-decode".into())
        .spawn(move || {
            let library = dav1d_library();
            let mut per_cam: Vec<Vec<Vec<u8>>> = Vec::with_capacity(videos.len());
            for (cam, video) in videos.iter().enumerate() {
                let (w, h) = resolution_wh[cam];
                let codec = match codecs[cam] {
                    VideoCodec::H264 => PacketCodec::H264,
                    VideoCodec::Av1 => PacketCodec::Av1 { library: &library },
                    VideoCodec::H265 => {
                        let _ = tx.send(Err("H.265 has no CPU decoder".into()));
                        return;
                    }
                };
                let mut selected: Vec<Vec<u8>> = Vec::with_capacity(framesets.len());
                let mut next = 0usize;
                let res: Result<usize, Box<dyn std::error::Error>> = decode_packets(
                    video.iter().map(|p| p.data.as_ref()),
                    codec,
                    |index, y, size, stride, range| {
                        if next < framesets.len() && framesets[next].1[cam] == index {
                            next += 1;
                            let mut dst = vec![0u8; w * h];
                            let bypass = codec == PacketCodec::H264 || range == ColorRange::Full;
                            converters[cam]
                                .convert_into(y, size.width, size.height, stride, bypass, &mut dst)
                                .map_err(std::io::Error::other)?;
                            selected.push(dst);
                        }
                        Ok::<(), Box<dyn std::error::Error>>(())
                    },
                );
                if let Err(err) = res {
                    let _ = tx.send(Err(format!("cam {cam} cpu decode: {err}")));
                    return;
                }
                if selected.len() != framesets.len() {
                    let _ = tx.send(Err(format!(
                        "cam {cam}: decoded {}/{} frames",
                        selected.len(),
                        framesets.len()
                    )));
                    return;
                }
                per_cam.push(selected);
            }
            for i in 0..framesets.len() {
                let mut buf = vec![0u8; frame_bytes];
                let mut off = 0usize;
                for cam in 0..videos.len() {
                    let plane = &per_cam[cam][i];
                    buf[off..off + plane.len()].copy_from_slice(plane);
                    off += plane.len();
                }
                if tx.send(Ok(buf)).is_err() {
                    return;
                }
            }
        })
        .map_err(|e| format!("spawn cpu decoder: {e}"))?;
    Ok(ChannelReader {
        rx,
        recycle: None,
        current: Vec::new(),
        offset: 0,
        _worker: Some(worker),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_euroc_and_arkitscenes_av1_sequence_headers() {
        // Real first-keyframe OBU prefixes dumped from dataforge-euroc-small and dataforge-arkitscenes-small.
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

    #[test]
    fn splits_annex_b_and_converts_to_avcc() {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e]); // SPS
        pkt.extend_from_slice(&[0, 0, 1, 0x68, 0xce, 0x38, 0x80]); // PPS
        pkt.extend_from_slice(&[0, 0, 0, 1, 0x65, 0xaa, 0xbb]); // IDR
        let params = extract_param_sets(&pkt, false);
        assert_eq!(params.len(), 2);
        assert_eq!(params[0][0] & 0x1f, 7);
        assert_eq!(params[1][0] & 0x1f, 8);
        let avcc = annex_b_to_length_prefixed(&pkt, false);
        assert_eq!(avcc, vec![0, 0, 0, 3, 0x65, 0xaa, 0xbb]);
    }

    #[test]
    fn channel_reader_recycles_buffers_across_reads() {
        use std::io::Read as _;
        let (tx, rx) = sync_channel(2);
        let (recycle_tx, recycle_rx) = sync_channel(2);
        tx.send(Ok(vec![1, 2, 3, 4])).unwrap();
        tx.send(Ok(vec![5, 6, 7, 8])).unwrap();
        drop(tx);
        let mut reader = ChannelReader {
            rx,
            recycle: Some(recycle_tx),
            current: Vec::new(),
            offset: 0,
            _worker: None,
        };
        let mut out = [0u8; 8];
        reader.read_exact(&mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(recycle_rx.try_recv().unwrap().len(), 4);
    }
}
