//! Apple `CoreMedia`/`CoreVideo`/`VideoToolbox` session, format descriptions, and `CVPixelBuffer` wrapper.

#![allow(unsafe_code)]

use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

use objc2_core_foundation::{
    kCFAllocatorNull, CFBoolean, CFData, CFDictionary, CFEqual, CFNumber, CFRetained, CFString,
    CFType,
};
use objc2_core_media::{
    kCMFormatDescriptionExtension_FullRangeVideo,
    kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms, kCMVideoCodecType_AV1,
    kCMVideoCodecType_H264, kCMVideoCodecType_HEVC, CMBlockBuffer, CMFormatDescription,
    CMSampleBuffer, CMSampleTimingInfo, CMTime, CMTimeFlags, CMVideoFormatDescriptionCreate,
    CMVideoFormatDescriptionCreateFromH264ParameterSets,
    CMVideoFormatDescriptionCreateFromHEVCParameterSets,
};
use objc2_core_video::{
    kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_601_4,
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
    kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, CVBuffer, CVImageBuffer, CVPixelBuffer,
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRow,
    CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferGetHeight, CVPixelBufferGetHeightOfPlane,
    CVPixelBufferGetPixelFormatType, CVPixelBufferGetPlaneCount, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
    CVPixelBufferUnlockBaseAddress,
};
use objc2_video_toolbox::{
    kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder, kVTInvalidSessionErr,
    kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder, VTDecodeFrameFlags,
    VTDecodeInfoFlags, VTDecompressionOutputCallbackRecord, VTDecompressionSession,
    VTIsHardwareDecodeSupported, VTSessionCopyProperty,
};

use crate::av1::parse_av1_config;
use crate::nal::{annex_b_to_length_prefixed_into, extract_param_sets, has_complete_param_sets};
use crate::{decoder_spec_requires_hw, Codec, HwMode, NalCodec, VtError};

/// Query whether this Apple device provides hardware decompression for `codec`.
pub fn is_hardware_decode_supported(codec: Codec) -> bool {
    let fourcc = match codec {
        Codec::H264 => kCMVideoCodecType_H264,
        Codec::H265 => kCMVideoCodecType_HEVC,
        Codec::Av1 => kCMVideoCodecType_AV1,
    };
    // SAFETY: `VTIsHardwareDecodeSupported` is a pure capability query taking a FourCC constant.
    unsafe { VTIsHardwareDecodeSupported(fourcc) }
}

/// Retained `CMFormatDescription` for H.264, H.265, or AV1.
pub struct FormatDescription {
    inner: CFRetained<CMFormatDescription>,
}

// SAFETY: `CMFormatDescription` is an immutable, reference-counted CoreFoundation object.
unsafe impl Send for FormatDescription {}
// SAFETY: Read-only access to an immutable `CMFormatDescription` is safe across threads.
unsafe impl Sync for FormatDescription {}

impl FormatDescription {
    /// Builds a `CMVideoFormatDescription` from borrowed H.264 (SPS/PPS) or H.265 (VPS/SPS/PPS)
    /// parameter sets with zero intermediate allocation copies.
    pub fn from_param_sets(
        codec: NalCodec,
        sets: &[&[u8]],
        nal_length_size: u8,
    ) -> Result<Self, VtError> {
        if !has_complete_param_sets(codec, sets) {
            return Err(VtError::WaitingForConfig);
        }

        let mut ptrs: Vec<NonNull<u8>> = Vec::with_capacity(sets.len());
        let mut sizes: Vec<usize> = Vec::with_capacity(sets.len());
        for ps in sets {
            if let Some(ptr) = NonNull::new(ps.as_ptr().cast_mut()) {
                if !ps.is_empty() {
                    ptrs.push(ptr);
                    sizes.push(ps.len());
                }
            }
        }
        if ptrs.is_empty() {
            return Err(VtError::WaitingForConfig);
        }

        let ptrs_nn = NonNull::new(ptrs.as_mut_ptr()).ok_or(VtError::WaitingForConfig)?;
        let sizes_nn = NonNull::new(sizes.as_mut_ptr()).ok_or(VtError::WaitingForConfig)?;
        let mut fmt_out: *const CMFormatDescription = std::ptr::null();

        // SAFETY: `ptrs` and `sizes` have identical length and point to live parameter-set slices
        // for the duration of this synchronous call; `fmt_out` is a valid out-pointer.
        let (status, context) = unsafe {
            match codec {
                NalCodec::H264 => (
                    CMVideoFormatDescriptionCreateFromH264ParameterSets(
                        None,
                        ptrs.len(),
                        ptrs_nn,
                        sizes_nn,
                        c_int::from(nal_length_size),
                        NonNull::from(&mut fmt_out),
                    ),
                    "CMVideoFormatDescriptionCreateFromH264ParameterSets",
                ),
                NalCodec::H265 => (
                    CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                        None,
                        ptrs.len(),
                        ptrs_nn,
                        sizes_nn,
                        c_int::from(nal_length_size),
                        None,
                        NonNull::from(&mut fmt_out),
                    ),
                    "CMVideoFormatDescriptionCreateFromHEVCParameterSets",
                ),
            }
        };

        if status != 0 || fmt_out.is_null() {
            return Err(VtError::OsStatus { status, context });
        }
        // SAFETY: CoreMedia follows the Create Rule (+1 retained).
        let inner = unsafe { CFRetained::from_raw(NonNull::new_unchecked(fmt_out.cast_mut())) };
        Ok(Self { inner })
    }

    /// Builds an AV1 `CMVideoFormatDescription` from coded dimensions and an ISO-BMFF `av1C` atom.
    pub fn from_av1c(
        width: i32,
        height: i32,
        av1c: &[u8],
        full_range: Option<bool>,
    ) -> Result<Self, VtError> {
        if width <= 0 || height <= 0 || av1c.len() < 4 {
            return Err(VtError::WaitingForConfig);
        }

        let av1c_key = CFString::from_static_str("av1C");
        let av1c_data = CFData::from_bytes(av1c);
        let atoms =
            CFDictionary::<CFString, CFType>::from_slices(&[&*av1c_key], &[av1c_data.as_ref()]);

        let extensions = if let Some(is_full_range) = full_range {
            // SAFETY: Both `kCMFormatDescriptionExtension_*` keys are static CoreMedia CFStrings.
            unsafe {
                CFDictionary::<CFString, CFType>::from_slices(
                    &[
                        kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms,
                        kCMFormatDescriptionExtension_FullRangeVideo,
                    ],
                    &[atoms.as_ref(), CFBoolean::new(is_full_range).as_ref()],
                )
            }
        } else {
            // SAFETY: `kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms` is static.
            unsafe {
                CFDictionary::<CFString, CFType>::from_slices(
                    &[kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms],
                    &[atoms.as_ref()],
                )
            }
        };

        let mut fmt_out: *const CMFormatDescription = std::ptr::null();
        // SAFETY: `extensions` is a valid CoreFoundation dictionary and `fmt_out` is a valid out-pointer.
        let status = unsafe {
            CMVideoFormatDescriptionCreate(
                None,
                kCMVideoCodecType_AV1,
                width,
                height,
                Some(extensions.as_opaque()),
                NonNull::from(&mut fmt_out),
            )
        };
        if status != 0 || fmt_out.is_null() {
            return Err(VtError::OsStatus {
                status,
                context: "CMVideoFormatDescriptionCreate(AV1)",
            });
        }
        // SAFETY: CoreMedia follows the Create Rule (+1 retained).
        let inner = unsafe { CFRetained::from_raw(NonNull::new_unchecked(fmt_out.cast_mut())) };
        Ok(Self { inner })
    }

    /// Extracts in-band codec configuration from a raw sample (Annex-B keyframe for H.264/H.265,
    /// Sequence Header OBU for AV1). Returns `Ok(None)` when the sample carries no complete config.
    pub fn from_sample(
        codec: Codec,
        sample: &[u8],
    ) -> Result<Option<(Self, Option<bool>)>, VtError> {
        match codec {
            Codec::Av1 => match parse_av1_config(sample) {
                Ok(cfg) => {
                    let width = i32::try_from(cfg.width).unwrap_or(0);
                    let height = i32::try_from(cfg.height).unwrap_or(0);
                    let fmt = Self::from_av1c(width, height, &cfg.av1c, Some(cfg.full_range))?;
                    Ok(Some((fmt, Some(cfg.full_range))))
                }
                Err(VtError::WaitingForConfig) => Ok(None),
                Err(err) => Err(err),
            },
            Codec::H264 | Codec::H265 => {
                let nal_codec = codec.as_nal().expect("H264/H265 is a NalCodec");
                let sets = extract_param_sets(nal_codec, sample);
                if !has_complete_param_sets(nal_codec, &sets) {
                    return Ok(None);
                }
                let fmt = Self::from_param_sets(nal_codec, &sets, 4)?;
                Ok(Some((fmt, None)))
            }
        }
    }

    fn as_cf(&self) -> &CMFormatDescription {
        &self.inner
    }
}

/// Retained bi-planar NV12 `CVPixelBuffer` output from `VideoToolbox`.
pub struct DecodedPixelBuffer {
    pixel_buffer: CFRetained<CVPixelBuffer>,
    width: u32,
    height: u32,
    full_range: bool,
    bt601: bool,
}

// SAFETY: `CVPixelBuffer` is an immutable, reference-counted CoreFoundation object once output by
// `VTDecompressionSession`. Read-only access (Metal import or read-only lock) is thread-safe.
unsafe impl Send for DecodedPixelBuffer {}
// SAFETY: Concurrent read-only access to an immutable `CVPixelBuffer` is safe across threads.
unsafe impl Sync for DecodedPixelBuffer {}

impl DecodedPixelBuffer {
    fn new(pixel_buffer: CFRetained<CVPixelBuffer>) -> Self {
        let width = CVPixelBufferGetWidth(&pixel_buffer) as u32;
        let height = CVPixelBufferGetHeight(&pixel_buffer) as u32;
        let pixel_format = CVPixelBufferGetPixelFormatType(&pixel_buffer);
        let full_range = pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;

        // SAFETY: `pixel_buffer` is a valid `CVPixelBuffer` and the attachment key is static.
        let matrix: Option<CFRetained<CFType>> = unsafe {
            CVBuffer::attachment(
                &pixel_buffer,
                kCVImageBufferYCbCrMatrixKey,
                std::ptr::null_mut(),
            )
        };
        let bt601 = matrix.is_some_and(|m| {
            // SAFETY: Both `m` and the static ITU-R 601 CFString are valid CF objects.
            unsafe { CFEqual(Some(&*m), Some(kCVImageBufferYCbCrMatrix_ITU_R_601_4)) }
        });

        Self {
            pixel_buffer,
            width,
            height,
            full_range,
            bt601,
        }
    }

    /// Coded width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Coded height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Whether the decoded pixel buffer uses full-range luma (`0..=255`).
    pub const fn is_full_range(&self) -> bool {
        self.full_range
    }

    /// Whether the decoded pixel buffer carries the BT.601 YCbCr matrix attachment.
    pub const fn is_bt601(&self) -> bool {
        self.bt601
    }

    /// Borrow the underlying `CVPixelBuffer` (for zero-copy `CVMetalTextureCache` import).
    pub fn cv_pixel_buffer(&self) -> &CVPixelBuffer {
        &self.pixel_buffer
    }

    /// Clone a strong reference to the underlying `CVPixelBuffer`.
    pub fn retained_cv_pixel_buffer(&self) -> CFRetained<CVPixelBuffer> {
        self.pixel_buffer.clone()
    }

    /// Lock the pixel buffer read-only and pass the borrowed 8-bit luma (Y) plane to `f`.
    ///
    /// Arguments passed to `f`: `(y_plane, width, height, stride, is_full_range)`.
    pub fn with_locked_y_plane<R>(
        &self,
        f: impl FnOnce(&[u8], usize, usize, usize, bool) -> R,
    ) -> Result<R, VtError> {
        let pb = &self.pixel_buffer;
        // SAFETY: `pb` is a valid retained `CVPixelBuffer`; unlocked unconditionally below.
        let lock_status =
            unsafe { CVPixelBufferLockBaseAddress(pb, CVPixelBufferLockFlags::ReadOnly) };
        if lock_status != 0 {
            return Err(VtError::OsStatus {
                status: lock_status,
                context: "CVPixelBufferLockBaseAddress",
            });
        }

        let res = (|| {
            let planes = CVPixelBufferGetPlaneCount(pb);
            let (ptr, width, height, stride) = if planes > 0 {
                (
                    CVPixelBufferGetBaseAddressOfPlane(pb, 0).cast::<u8>(),
                    CVPixelBufferGetWidthOfPlane(pb, 0),
                    CVPixelBufferGetHeightOfPlane(pb, 0),
                    CVPixelBufferGetBytesPerRowOfPlane(pb, 0),
                )
            } else {
                (
                    CVPixelBufferGetBaseAddress(pb).cast::<u8>(),
                    CVPixelBufferGetWidth(pb),
                    CVPixelBufferGetHeight(pb),
                    CVPixelBufferGetBytesPerRow(pb),
                )
            };
            if ptr.is_null() {
                return Err(VtError::InvalidPixelBuffer("null Y plane base address"));
            }
            let len = height
                .checked_mul(stride)
                .ok_or(VtError::InvalidPixelBuffer("Y plane size overflow"))?;
            // SAFETY: Pixel buffer is locked read-only and `len == height * stride` is within plane 0.
            let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
            Ok(f(slice, width, height, stride, self.full_range))
        })();

        // SAFETY: Matches the successful `CVPixelBufferLockBaseAddress` call above.
        unsafe {
            CVPixelBufferUnlockBaseAddress(pb, CVPixelBufferLockFlags::ReadOnly);
        }
        res
    }
}

struct CallbackSlot {
    result: Option<Result<DecodedPixelBuffer, VtError>>,
}

unsafe extern "C-unwind" fn decompression_output_callback(
    _decompression_output_ref_con: *mut c_void,
    source_frame_ref_con: *mut c_void,
    status: i32,
    info_flags: VTDecodeInfoFlags,
    image_buffer: *mut CVImageBuffer,
    _presentation_time_stamp: CMTime,
    _presentation_duration: CMTime,
) {
    if source_frame_ref_con.is_null() {
        return;
    }
    // SAFETY: Points to stack-allocated `CallbackSlot` live for the synchronous `decode_frame` call.
    let slot = unsafe { &mut *source_frame_ref_con.cast::<CallbackSlot>() };

    if info_flags.contains(VTDecodeInfoFlags::FrameDropped) {
        return;
    }
    if status != 0 {
        slot.result = Some(Err(VtError::OsStatus {
            status,
            context: "VideoToolbox decode callback",
        }));
        return;
    }
    let Some(pb_ptr) = NonNull::new(image_buffer.cast::<CVPixelBuffer>()) else {
        return;
    };
    // SAFETY: Retain the borrowed `CVPixelBuffer` to take ownership beyond the callback.
    let retained = unsafe { CFRetained::retain(pb_ptr) };
    slot.result = Some(Ok(DecodedPixelBuffer::new(retained)));
}

const fn cm_time_us(value_us: i64) -> CMTime {
    CMTime {
        value: value_us,
        timescale: 1_000_000,
        flags: CMTimeFlags::Valid,
        epoch: 0,
    }
}

/// Synchronous `VTDecompressionSession` wrapper supporting H.264, H.265, and AV1.
pub struct VtSession {
    codec: Codec,
    hw_mode: HwMode,
    metal_compatible: bool,
    session: Option<CFRetained<VTDecompressionSession>>,
    using_hardware: bool,
    full_range: bool,
    format_desc: Option<FormatDescription>,
    avcc_scratch: Vec<u8>,
}

// SAFETY: `VtSession` is owned and driven exclusively by one decoder thread.
unsafe impl Send for VtSession {}

impl Drop for VtSession {
    fn drop(&mut self) {
        self.destroy_session();
    }
}

impl VtSession {
    /// Creates a new unconfigured session for `codec`.
    ///
    /// Pass `metal_compatible = true` for zero-copy `CVMetalTextureCache` consumers (viewer), or
    /// `false` for CPU luma-plane consumers (`kornia-staging-io`).
    pub const fn new(codec: Codec, hw_mode: HwMode, metal_compatible: bool) -> Self {
        Self {
            codec,
            hw_mode,
            metal_compatible,
            session: None,
            using_hardware: false,
            full_range: false,
            format_desc: None,
            avcc_scratch: Vec::new(),
        }
    }

    /// Whether the active decompression session is hardware-accelerated.
    pub const fn is_hardware(&self) -> bool {
        self.using_hardware
    }

    /// Whether a format description has been installed.
    pub const fn has_format(&self) -> bool {
        self.format_desc.is_some()
    }

    /// Invalidates and drops the underlying `VTDecompressionSession`, keeping `format_desc`.
    pub fn destroy_session(&mut self) {
        if let Some(session) = self.session.take() {
            // SAFETY: `session` is exclusively owned by this decoder thread.
            unsafe {
                session.invalidate();
            }
        }
        self.using_hardware = false;
    }

    /// Installs or updates the stream's `CMFormatDescription` and optional full-range flag.
    ///
    /// Existing sessions are kept warm whenever the format description and range are unchanged.
    pub fn set_format(&mut self, fmt: FormatDescription, full_range: Option<bool>) {
        if let Some(fr) = full_range {
            if self.full_range != fr {
                self.full_range = fr;
                self.destroy_session();
            }
        }
        if self
            .format_desc
            .as_ref()
            .is_some_and(|old| CFEqual(Some(old.as_cf()), Some(fmt.as_cf())))
        {
            return;
        }
        let needs_new_session = self.session.as_ref().is_some_and(|session| {
            // SAFETY: Both `session` and `fmt` are valid retained CoreFoundation objects.
            !unsafe { session.can_accept_format_description(fmt.as_cf()) }
        });
        self.format_desc = Some(fmt);
        if needs_new_session {
            self.destroy_session();
        }
    }

    /// Clears the stored format description and destroys any active session.
    pub fn clear_format(&mut self) {
        self.format_desc = None;
        self.destroy_session();
    }

    /// Flushes any delayed frames in the current session without destroying it.
    pub fn flush(&self) {
        if let Some(session) = self.session.as_ref() {
            // SAFETY: `session` is valid and owned by this thread.
            unsafe {
                let _ = session.finish_delayed_frames();
            }
        }
    }

    /// Ensures the `VTDecompressionSession` is created for the current format description.
    pub fn ensure_session(&mut self) -> Result<(), VtError> {
        if self.session.is_some() {
            return Ok(());
        }
        let fmt = self.format_desc.as_ref().ok_or(VtError::WaitingForConfig)?;

        let pixel_format = if self.full_range {
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        } else {
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        };
        let pixel_format_num = CFNumber::new_i32(i32::from_ne_bytes(pixel_format.to_ne_bytes()));
        let empty_dict: CFRetained<CFDictionary<CFString, CFType>> =
            CFDictionary::from_slices(&[], &[]);

        let dest_attrs = if self.metal_compatible {
            // SAFETY: Static CoreVideo CFString constants.
            unsafe {
                CFDictionary::<CFString, CFType>::from_slices(
                    &[
                        kCVPixelBufferPixelFormatTypeKey,
                        kCVPixelBufferMetalCompatibilityKey,
                        kCVPixelBufferIOSurfacePropertiesKey,
                    ],
                    &[
                        pixel_format_num.as_ref(),
                        CFBoolean::new(true).as_ref(),
                        empty_dict.as_ref(),
                    ],
                )
            }
        } else {
            // SAFETY: Static CoreVideo CFString constants.
            unsafe {
                CFDictionary::<CFString, CFType>::from_slices(
                    &[
                        kCVPixelBufferPixelFormatTypeKey,
                        kCVPixelBufferIOSurfacePropertiesKey,
                    ],
                    &[pixel_format_num.as_ref(), empty_dict.as_ref()],
                )
            }
        };

        let decoder_spec = build_decoder_spec(self.hw_mode);

        let callback_record = VTDecompressionOutputCallbackRecord {
            decompressionOutputCallback: Some(decompression_output_callback),
            decompressionOutputRefCon: std::ptr::null_mut(),
        };

        let mut session_ptr: *mut VTDecompressionSession = std::ptr::null_mut();
        // SAFETY: All pointers/dictionaries remain valid for `VTDecompressionSession::create`.
        let status = unsafe {
            VTDecompressionSession::create(
                None,
                fmt.as_cf(),
                decoder_spec.as_deref().map(|d| d.as_opaque()),
                Some(dest_attrs.as_opaque()),
                &raw const callback_record,
                NonNull::from(&mut session_ptr),
            )
        };
        if status != 0 || session_ptr.is_null() {
            return Err(VtError::OsStatus {
                status,
                context: "VTDecompressionSessionCreate",
            });
        }
        // SAFETY: `VTDecompressionSession::create` follows the Create Rule (+1 retained).
        let session = unsafe { CFRetained::from_raw(NonNull::new_unchecked(session_ptr)) };
        self.using_hardware = query_using_hardware_decoder(&session);
        self.session = Some(session);
        Ok(())
    }

    /// Decodes one sample synchronously.
    ///
    /// When `params_in_band` is `true`, Annex-B H.264/H.265 payloads are converted to 4-byte
    /// length-prefixed AVCC/HVCC into the internal scratch buffer; AV1 OBUs pass through verbatim.
    pub fn decode_sample(
        &mut self,
        data: &[u8],
        params_in_band: bool,
        pts_us: i64,
        dts_us: i64,
        dur_us: i64,
    ) -> Result<Option<DecodedPixelBuffer>, VtError> {
        self.ensure_session()?;

        let result = if params_in_band {
            if let Some(nal_codec) = self.codec.as_nal() {
                let mut avcc = std::mem::take(&mut self.avcc_scratch);
                annex_b_to_length_prefixed_into(nal_codec, data, &mut avcc);
                let res = self.decode_payload(&avcc, pts_us, dts_us, dur_us);
                self.avcc_scratch = avcc;
                res
            } else {
                self.decode_payload(data, pts_us, dts_us, dur_us)
            }
        } else {
            self.decode_payload(data, pts_us, dts_us, dur_us)
        };

        if let Err(VtError::OsStatus { status, .. }) = &result {
            if *status == kVTInvalidSessionErr {
                self.destroy_session();
            }
        }
        result
    }

    fn decode_payload(
        &self,
        payload: &[u8],
        pts_us: i64,
        dts_us: i64,
        dur_us: i64,
    ) -> Result<Option<DecodedPixelBuffer>, VtError> {
        let session = self.session.as_ref().ok_or(VtError::WaitingForConfig)?;
        let fmt = self.format_desc.as_ref().ok_or(VtError::WaitingForConfig)?;
        if payload.is_empty() {
            return Ok(None);
        }

        let mut block_ptr: *mut CMBlockBuffer = std::ptr::null_mut();
        // SAFETY: `payload` outlives `block_buf` and `sample_buf` during this synchronous call,
        // and `kCFAllocatorNull` prevents CoreMedia from freeing `payload`.
        let block_status = unsafe {
            CMBlockBuffer::create_with_memory_block(
                None,
                payload.as_ptr().cast_mut().cast::<c_void>(),
                payload.len(),
                kCFAllocatorNull,
                std::ptr::null(),
                0,
                payload.len(),
                0,
                NonNull::from(&mut block_ptr),
            )
        };
        if block_status != 0 || block_ptr.is_null() {
            return Err(VtError::OsStatus {
                status: block_status,
                context: "CMBlockBufferCreateWithMemoryBlock",
            });
        }
        // SAFETY: Create Rule (+1 retained).
        let block_buf = unsafe { CFRetained::from_raw(NonNull::new_unchecked(block_ptr)) };

        let timing = CMSampleTimingInfo {
            duration: cm_time_us(dur_us),
            presentationTimeStamp: cm_time_us(pts_us),
            decodeTimeStamp: cm_time_us(dts_us),
        };
        let sample_size = payload.len();
        let mut sb_ptr: *mut CMSampleBuffer = std::ptr::null_mut();
        // SAFETY: `block_buf`, `fmt`, `timing`, and `sample_size` remain live for this call.
        let sb_status = unsafe {
            CMSampleBuffer::create_ready(
                None,
                Some(&block_buf),
                Some(fmt.as_cf()),
                1,
                1,
                &raw const timing,
                1,
                &raw const sample_size,
                NonNull::from(&mut sb_ptr),
            )
        };
        if sb_status != 0 || sb_ptr.is_null() {
            return Err(VtError::OsStatus {
                status: sb_status,
                context: "CMSampleBufferCreateReady",
            });
        }
        // SAFETY: Create Rule (+1 retained).
        let sample_buf = unsafe { CFRetained::from_raw(NonNull::new_unchecked(sb_ptr)) };

        let mut slot = CallbackSlot { result: None };
        let mut info_flags = VTDecodeInfoFlags::empty();

        // SAFETY: `VTDecodeFrameFlags::empty()` executes `decompression_output_callback`
        // synchronously before returning, so `&raw mut slot` stays valid for the whole callback.
        let decode_status = unsafe {
            session.decode_frame(
                &sample_buf,
                VTDecodeFrameFlags::empty(),
                (&raw mut slot).cast::<c_void>(),
                &raw mut info_flags,
            )
        };
        if decode_status != 0 {
            return Err(VtError::OsStatus {
                status: decode_status,
                context: "VTDecompressionSessionDecodeFrame",
            });
        }
        slot.result.transpose()
    }
}

fn build_decoder_spec(mode: HwMode) -> Option<CFRetained<CFDictionary<CFString, CFType>>> {
    if decoder_spec_requires_hw(mode) {
        // SAFETY: Static VideoToolbox CFString constant.
        return Some(unsafe {
            CFDictionary::<CFString, CFType>::from_slices(
                &[kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder],
                &[CFBoolean::new(true).as_ref()],
            )
        });
    }
    #[cfg(target_os = "macos")]
    {
        if matches!(mode, HwMode::Auto | HwMode::PreferHardware) {
            // SAFETY: Static VideoToolbox CFString constant (macOS requires opting in to HW decode).
            return Some(unsafe {
                CFDictionary::<CFString, CFType>::from_slices(
                    &[objc2_video_toolbox::kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder],
                    &[CFBoolean::new(true).as_ref()],
                )
            });
        }
    }
    None
}

fn query_using_hardware_decoder(session: &VTDecompressionSession) -> bool {
    let mut val_ptr: *const CFType = std::ptr::null();
    // SAFETY: `session` is valid, key is a static CFString, and `val_ptr` is a valid out-pointer.
    let status = unsafe {
        VTSessionCopyProperty(
            session,
            kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
            None,
            (&raw mut val_ptr).cast::<c_void>(),
        )
    };
    if status != 0 || val_ptr.is_null() {
        return false;
    }
    // SAFETY: Copy Rule (+1 retained).
    let val = unsafe { CFRetained::from_raw(NonNull::new_unchecked(val_ptr.cast_mut())) };
    CFEqual(Some(&*val), Some(CFBoolean::new(true)))
}
