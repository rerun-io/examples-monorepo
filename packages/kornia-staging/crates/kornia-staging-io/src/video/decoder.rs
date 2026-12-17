#![allow(unsafe_code)] // FFI calls uphold the documented buffer and ownership contracts.
//! Packet decoding to borrowed native luma planes.

use kornia_image::ImageSize;

/// Colour range reported by the decoder without changing the native luma bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRange {
    /// Studio range (nominal 8-bit luma values 16–235).
    Limited,
    /// Full range (8-bit luma values 0–255).
    Full,
    /// The backend does not expose range metadata; the caller chooses its policy.
    Unknown,
}

/// Decoder, native-plane or destination-buffer failure.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    /// Empty, overflowing, or truncated native luma geometry.
    #[error("invalid Y plane")]
    InvalidPlane,
    /// Library paths cannot contain a NUL byte.
    #[error("library path contains NUL")]
    InvalidLibraryPath,
    /// The requested native library could not be opened.
    #[error("cannot open dav1d library {path}")]
    LibraryOpen {
        /// Requested shared-library path.
        path: String,
    },
    /// The native decoder returned invalid picture metadata.
    #[error("invalid dav1d picture")]
    InvalidPicture,
    /// The visible native luma extent does not fit the address space.
    #[error("Y plane overflow")]
    PlaneOverflow,
    /// OpenH264 failure.
    #[cfg(feature = "decoder-openh264")]
    #[error(transparent)]
    H264(#[from] openh264::Error),
    /// dav1d operation failure.
    #[error("dav1d {operation}: {status}")]
    Av1 {
        /// Operation name.
        operation: &'static str,
        /// Native status.
        status: i32,
    },
    /// Caller image conversion failed.
    #[error(transparent)]
    Image(#[from] kornia_image::ImageError),
    /// Backend-specific or callback failure.
    #[error("{0}")]
    Other(String),
}

/// Validate the visible extent of a strided borrowed luma plane.
///
/// # Errors
/// Rejects empty geometry, rows wider than the stride, arithmetic overflow, or short storage.
pub fn validate_y_plane(y: &[u8], size: ImageSize, stride: usize) -> Result<(), DecodeError> {
    let extent = size
        .height
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(size.width));
    if size.width == 0 || stride < size.width || !extent.is_some_and(|n| n <= y.len()) {
        return Err(DecodeError::InvalidPlane);
    }
    Ok(())
}

/// Callback invoked with each decoded 8-bit luma plane `(bytes, visible_size, stride, color_range)`.
pub type PlaneCallback<'a> =
    &'a mut dyn FnMut(&[u8], ImageSize, usize, ColorRange) -> Result<(), DecodeError>;

/// Decoded 8-bit RGB24 frame emitted by an [`RgbPacketDecoder`].
#[derive(Debug, Clone)]
pub struct DecodedRgbFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Tightly packed RGB24 pixels (`height * width * 3`).
    pub rgb: Vec<u8>,
}

/// Decoded native-bit-depth luma frame (`u16` codes in `0..(1 << bit_depth)`).
#[derive(Debug, Clone)]
pub struct DecodedLuma16Frame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Native bits per sample reported by the bitstream (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// Tightly packed little-endian native luma codes (`height * width`).
    pub codes: Vec<u16>,
}

/// Streaming single-packet video decoder emitting RGB24 frames.
pub trait RgbPacketDecoder: Send {
    /// Feed one encoded packet and invoke `on_frame` for each emitted RGB24 picture.
    ///
    /// # Errors
    /// Decoder failure or a failure returned by `on_frame`.
    fn decode_rgb_packet(
        &mut self,
        packet: &[u8],
        pts_ns: i64,
        on_frame: &mut dyn FnMut(DecodedRgbFrame) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError>;

    /// Drain any buffered pictures at end of stream.
    ///
    /// # Errors
    /// Decoder failure or a failure returned by `on_frame`.
    fn flush_rgb(
        &mut self,
        _on_frame: &mut dyn FnMut(DecodedRgbFrame) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError> {
        Ok(())
    }
}

/// Streaming single-packet video decoder emitting native-bit-depth `u16` luma planes (e.g. 10/12-bit depth).
pub trait Luma16PacketDecoder: Send {
    /// Feed one encoded packet and invoke `on_frame` for each emitted luma picture.
    ///
    /// # Errors
    /// Decoder failure or a failure returned by `on_frame`.
    fn decode_luma16_packet(
        &mut self,
        packet: &[u8],
        pts_ns: i64,
        on_frame: &mut dyn FnMut(DecodedLuma16Frame) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError>;

    /// Drain any buffered pictures at end of stream.
    ///
    /// # Errors
    /// Decoder failure or a failure returned by `on_frame`.
    fn flush_luma16(
        &mut self,
        _on_frame: &mut dyn FnMut(DecodedLuma16Frame) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError> {
        Ok(())
    }
}

/// Streaming single-packet video decoder yielding borrowed 8-bit luma planes synchronously.
pub trait PacketDecoder: Send {
    /// Feed one encoded packet and invoke `on_plane` for each emitted picture.
    ///
    /// # Errors
    /// Decoder failure, malformed native plane, or a failure returned by `on_plane`.
    fn decode_packet(
        &mut self,
        packet: &[u8],
        pts_ns: i64,
        on_plane: PlaneCallback<'_>,
    ) -> Result<(), DecodeError>;

    /// Drain any buffered pictures at end of stream.
    ///
    /// # Errors
    /// Decoder failure or a failure returned by `on_plane`.
    fn flush(&mut self, _on_plane: PlaneCallback<'_>) -> Result<(), DecodeError> {
        Ok(())
    }

    /// Whether this decoder uses hardware acceleration.
    fn is_hardware(&self) -> bool {
        false
    }
}

#[cfg(any(feature = "decoder-openh264", feature = "decoder-rav1d"))]
#[allow(clippy::too_many_arguments)]
fn yuv_to_rgb24(
    y_bytes: &[u8],
    y_stride: usize,
    u_bytes: &[u8],
    u_stride: usize,
    v_bytes: &[u8],
    v_stride: usize,
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
    full_range: bool,
    bt709: bool,
) -> Vec<u8> {
    let (kr, kb) = if bt709 {
        (0.2126f32, 0.0722f32)
    } else {
        (0.299f32, 0.114f32)
    };
    let kg = 1.0 - kr - kb;
    let rv_c = 2.0 * (1.0 - kr);
    let bu_c = 2.0 * (1.0 - kb);
    let gu_c = -2.0 * kb * (1.0 - kb) / kg;
    let gv_c = -2.0 * kr * (1.0 - kr) / kg;
    let mut rgb = vec![0u8; w * h * 3];
    for r in 0..h {
        let y_row = &y_bytes[r * y_stride..];
        let u_row = &u_bytes[(r >> sy) * u_stride..];
        let v_row = &v_bytes[(r >> sy) * v_stride..];
        for c in 0..w {
            let yv = f32::from(y_row[c]);
            let uv = f32::from(u_row[c >> sx]);
            let vv = f32::from(v_row[c >> sx]);
            let (yn, un, vn) = if full_range {
                (yv / 255.0, (uv - 128.0) / 255.0, (vv - 128.0) / 255.0)
            } else {
                (
                    (yv - 16.0) / 219.0,
                    (uv - 128.0) / 224.0,
                    (vv - 128.0) / 224.0,
                )
            };
            let o = (r * w + c) * 3;
            rgb[o] = ((yn + rv_c * vn) * 255.0).round().clamp(0.0, 255.0) as u8;
            rgb[o + 1] = ((yn + gu_c * un + gv_c * vn) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            rgb[o + 2] = ((yn + bu_c * un) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

#[cfg(feature = "decoder-openh264")]
mod h264_backend {
    use super::{
        validate_y_plane, yuv_to_rgb24, ColorRange, DecodeError, DecodedLuma16Frame,
        DecodedRgbFrame, Luma16PacketDecoder, PacketDecoder, PlaneCallback, RgbPacketDecoder,
    };
    use kornia_image::ImageSize;
    use openh264::formats::YUVSource;

    /// OpenH264 software decoder for Annex-B H.264 streams.
    pub struct OpenH264Decoder {
        decoder: openh264::decoder::Decoder,
    }

    impl OpenH264Decoder {
        /// # Errors
        /// Returns [`DecodeError::H264`] if OpenH264 initialization fails.
        pub fn open() -> Result<Self, DecodeError> {
            let decoder = openh264::decoder::Decoder::with_api_config(
                openh264::OpenH264API::from_source(),
                openh264::decoder::DecoderConfig::new()
                    .flush_after_decode(openh264::decoder::Flush::NoFlush),
            )?;
            Ok(Self { decoder })
        }
    }

    impl PacketDecoder for OpenH264Decoder {
        fn decode_packet(
            &mut self,
            packet: &[u8],
            _pts_ns: i64,
            on_plane: PlaneCallback<'_>,
        ) -> Result<(), DecodeError> {
            match self.decoder.decode(packet)? {
                Some(picture) => emit(&picture, on_plane),
                None => Ok(()),
            }
        }

        fn flush(&mut self, on_plane: PlaneCallback<'_>) -> Result<(), DecodeError> {
            for picture in self.decoder.flush_remaining()? {
                emit(&picture, on_plane)?;
            }
            Ok(())
        }
    }

    fn emit(picture: &impl YUVSource, on_plane: PlaneCallback<'_>) -> Result<(), DecodeError> {
        let (width, height) = picture.dimensions();
        let size = ImageSize { width, height };
        let stride = picture.strides().0;
        validate_y_plane(picture.y(), size, stride)?;
        on_plane(picture.y(), size, stride, ColorRange::Unknown)
    }

    fn emit_rgb(
        picture: &impl YUVSource,
        on_frame: &mut dyn FnMut(DecodedRgbFrame) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError> {
        let (width, height) = picture.dimensions();
        let (y_stride, u_stride, v_stride) = picture.strides();
        let size = ImageSize { width, height };
        validate_y_plane(picture.y(), size, y_stride)?;
        let rgb = yuv_to_rgb24(
            picture.y(),
            y_stride,
            picture.u(),
            u_stride,
            picture.v(),
            v_stride,
            width,
            height,
            1,
            1,
            false,
            true,
        );
        on_frame(DecodedRgbFrame {
            width: width as u32,
            height: height as u32,
            rgb,
        })
    }

    fn emit_luma16(
        picture: &impl YUVSource,
        on_frame: &mut dyn FnMut(DecodedLuma16Frame) -> Result<(), DecodeError>,
    ) -> Result<(), DecodeError> {
        let (width, height) = picture.dimensions();
        let size = ImageSize { width, height };
        let stride = picture.strides().0;
        validate_y_plane(picture.y(), size, stride)?;
        let mut codes = Vec::with_capacity(width * height);
        for row in picture.y().chunks(stride).take(height) {
            codes.extend(row[..width].iter().map(|&b| u16::from(b)));
        }
        on_frame(DecodedLuma16Frame {
            width: width as u32,
            height: height as u32,
            bit_depth: 8,
            codes,
        })
    }

    impl RgbPacketDecoder for OpenH264Decoder {
        fn decode_rgb_packet(
            &mut self,
            packet: &[u8],
            _pts_ns: i64,
            on_frame: &mut dyn FnMut(DecodedRgbFrame) -> Result<(), DecodeError>,
        ) -> Result<(), DecodeError> {
            match self.decoder.decode(packet)? {
                Some(picture) => emit_rgb(&picture, on_frame),
                None => Ok(()),
            }
        }

        fn flush_rgb(
            &mut self,
            on_frame: &mut dyn FnMut(DecodedRgbFrame) -> Result<(), DecodeError>,
        ) -> Result<(), DecodeError> {
            for picture in self.decoder.flush_remaining()? {
                emit_rgb(&picture, on_frame)?;
            }
            Ok(())
        }
    }

    impl Luma16PacketDecoder for OpenH264Decoder {
        fn decode_luma16_packet(
            &mut self,
            packet: &[u8],
            _pts_ns: i64,
            on_frame: &mut dyn FnMut(DecodedLuma16Frame) -> Result<(), DecodeError>,
        ) -> Result<(), DecodeError> {
            match self.decoder.decode(packet)? {
                Some(picture) => emit_luma16(&picture, on_frame),
                None => Ok(()),
            }
        }

        fn flush_luma16(
            &mut self,
            on_frame: &mut dyn FnMut(DecodedLuma16Frame) -> Result<(), DecodeError>,
        ) -> Result<(), DecodeError> {
            for picture in self.decoder.flush_remaining()? {
                emit_luma16(&picture, on_frame)?;
            }
            Ok(())
        }
    }
}

#[cfg(feature = "decoder-openh264")]
pub use h264_backend::OpenH264Decoder;

#[cfg(all(unix, feature = "decoder-dav1d"))]
mod dav1d_backend {
    use super::{ColorRange, DecodeError, PacketDecoder, PlaneCallback};
    use kornia_image::ImageSize;
    use std::ffi::{c_void, CString};

    unsafe extern "C" {
        fn ks_av1_open(path: *const libc::c_char) -> *mut c_void;
        fn ks_av1_send(decoder: *mut c_void, bytes: *const u8, length: usize) -> i32;
        fn ks_av1_get(
            decoder: *mut c_void,
            bytes: *mut *const u8,
            width: *mut i32,
            height: *mut i32,
            stride: *mut isize,
            full_range: *mut i32,
        ) -> i32;
        fn ks_av1_close(decoder: *mut c_void);
    }

    /// Dynamically loaded `libdav1d` ABI-6 AV1 software decoder.
    pub struct Dav1dDecoder(*mut c_void);

    // SAFETY: `Dav1dDecoder` owns its opaque C context exclusively and is never shared across threads concurrently.
    unsafe impl Send for Dav1dDecoder {}

    impl Drop for Dav1dDecoder {
        fn drop(&mut self) {
            // SAFETY: unique decoder created by a successful native open.
            unsafe {
                ks_av1_close(self.0);
            }
        }
    }

    impl Dav1dDecoder {
        /// Load `library` (a dav1d ABI-major-6 shared library) and open a decoder context.
        ///
        /// # Errors
        /// Returns [`DecodeError::InvalidLibraryPath`] or [`DecodeError::LibraryOpen`].
        pub fn open(library: &str) -> Result<Self, DecodeError> {
            let path = CString::new(library).map_err(|_| DecodeError::InvalidLibraryPath)?;
            // SAFETY: the native open only borrows the path for this call.
            let pointer = unsafe { ks_av1_open(path.as_ptr()) };
            if pointer.is_null() {
                return Err(DecodeError::LibraryOpen {
                    path: library.into(),
                });
            }
            Ok(Self(pointer))
        }

        /// The ABI-6 library name for this platform; on macOS, the active conda env's copy
        /// (the conda toolchain gives macOS binaries no rpath; elsewhere it writes the env's RUNPATH).
        pub fn default_library() -> String {
            if cfg!(target_os = "macos") {
                std::env::var("CONDA_PREFIX").map_or("libdav1d.6.dylib".into(), |prefix| {
                    format!("{prefix}/lib/libdav1d.6.dylib")
                })
            } else {
                "libdav1d.so.6".into()
            }
        }

        fn drain(&mut self, on_plane: PlaneCallback<'_>) -> Result<(), DecodeError> {
            loop {
                let (mut bytes, mut width, mut height, mut stride, mut full_range) =
                    (std::ptr::null(), 0, 0, 0, 0);
                // SAFETY: output pointers are writable; the picture remains owned by the decoder until the next get/close.
                let status = unsafe {
                    ks_av1_get(
                        self.0,
                        &mut bytes,
                        &mut width,
                        &mut height,
                        &mut stride,
                        &mut full_range,
                    )
                };
                if status == -libc::EAGAIN {
                    break;
                }
                if status != 0 {
                    return Err(DecodeError::Av1 {
                        operation: "get",
                        status,
                    });
                }
                if bytes.is_null() || width <= 0 || height <= 0 || stride < width as isize {
                    return Err(DecodeError::InvalidPicture);
                }
                let length = (stride as usize)
                    .checked_mul(height as usize - 1)
                    .and_then(|n| n.checked_add(width as usize))
                    .filter(|n| *n <= isize::MAX as usize)
                    .ok_or(DecodeError::PlaneOverflow)?;
                // SAFETY: the bridge rejects non-8-bit pictures; dav1d owns this validated extent until the next native call.
                let y = unsafe { std::slice::from_raw_parts(bytes, length) };
                let size = ImageSize {
                    width: width as usize,
                    height: height as usize,
                };
                let range = if full_range != 0 {
                    ColorRange::Full
                } else {
                    ColorRange::Limited
                };
                on_plane(y, size, stride as usize, range)?;
            }
            Ok(())
        }
    }

    impl PacketDecoder for Dav1dDecoder {
        fn decode_packet(
            &mut self,
            packet: &[u8],
            _pts_ns: i64,
            on_plane: PlaneCallback<'_>,
        ) -> Result<(), DecodeError> {
            // SAFETY: live decoder; packet storage lives through the synchronous native copy.
            let status = unsafe { ks_av1_send(self.0, packet.as_ptr(), packet.len()) };
            if status != 0 {
                return Err(DecodeError::Av1 {
                    operation: "send",
                    status,
                });
            }
            self.drain(on_plane)
        }

        fn flush(&mut self, on_plane: PlaneCallback<'_>) -> Result<(), DecodeError> {
            self.drain(on_plane)
        }
    }
}

#[cfg(all(unix, feature = "decoder-dav1d"))]
pub use dav1d_backend::Dav1dDecoder;

#[cfg(feature = "decoder-rav1d")]
mod rav1d_backend {
    use super::{
        validate_y_plane, yuv_to_rgb24, ColorRange, DecodeError, DecodedLuma16Frame,
        DecodedRgbFrame, Luma16PacketDecoder, PacketDecoder, PlaneCallback, RgbPacketDecoder,
    };
    use kornia_image::ImageSize;

    /// Pure-Rust `re_rav1d` AV1 software decoder (no external shared library needed).
    pub struct Rav1dDecoder {
        decoder: re_rav1d::Decoder,
    }

    impl Rav1dDecoder {
        /// # Errors
        /// Returns [`DecodeError::Other`] if `re_rav1d` initialization fails.
        pub fn open() -> Result<Self, DecodeError> {
            let mut settings = re_rav1d::Settings::new();
            let threads =
                std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 4)) as u32;
            settings.set_n_threads(threads);
            settings.set_max_frame_delay(1);
            let decoder = re_rav1d::Decoder::with_settings(&settings)
                .map_err(|e| DecodeError::Other(format!("re_rav1d open: {e:?}")))?;
            Ok(Self { decoder })
        }
    }

    impl PacketDecoder for Rav1dDecoder {
        fn decode_packet(
            &mut self,
            packet: &[u8],
            pts_ns: i64,
            on_plane: PlaneCallback<'_>,
        ) -> Result<(), DecodeError> {
            let mut pending = Some(packet.to_vec());
            let mut got_picture = false;
            while !got_picture {
                if let Some(data) = pending.take() {
                    match self.decoder.send_data(data, None, Some(pts_ns), None) {
                        Ok(()) | Err(re_rav1d::Error::Again) => {}
                        Err(e) => {
                            return Err(DecodeError::Other(format!("re_rav1d send_data: {e:?}")))
                        }
                    }
                } else {
                    match self.decoder.send_pending_data() {
                        Ok(()) | Err(re_rav1d::Error::Again) => {}
                        Err(e) => {
                            return Err(DecodeError::Other(format!(
                                "re_rav1d send_pending_data: {e:?}"
                            )))
                        }
                    }
                }
                match self.decoder.get_picture() {
                    Ok(pic) => {
                        let plane = pic.plane(re_rav1d::PlanarImageComponent::Y);
                        let stride = pic.stride(re_rav1d::PlanarImageComponent::Y) as usize;
                        let size = ImageSize {
                            width: pic.width() as usize,
                            height: pic.height() as usize,
                        };
                        let range = if matches!(pic.color_range(), re_rav1d::pixel::YUVRange::Full)
                        {
                            ColorRange::Full
                        } else {
                            ColorRange::Limited
                        };
                        validate_y_plane(plane.as_ref(), size, stride)?;
                        on_plane(plane.as_ref(), size, stride, range)?;
                        got_picture = true;
                    }
                    Err(re_rav1d::Error::Again) => {
                        if pending.is_none() {
                            return Err(DecodeError::Other(
                                "re_rav1d returned Again after full packet".into(),
                            ));
                        }
                    }
                    Err(e) => {
                        return Err(DecodeError::Other(format!("re_rav1d get_picture: {e:?}")))
                    }
                }
            }
            Ok(())
        }
    }

    impl Rav1dDecoder {
        fn send_and_get(
            &mut self,
            packet: &[u8],
            pts_ns: i64,
            mut on_pic: impl FnMut(re_rav1d::Picture) -> Result<(), DecodeError>,
        ) -> Result<(), DecodeError> {
            let mut pending = Some(packet.to_vec());
            let mut got_picture = false;
            while !got_picture {
                if let Some(data) = pending.take() {
                    match self.decoder.send_data(data, None, Some(pts_ns), None) {
                        Ok(()) | Err(re_rav1d::Error::Again) => {}
                        Err(e) => {
                            return Err(DecodeError::Other(format!("re_rav1d send_data: {e:?}")))
                        }
                    }
                } else {
                    match self.decoder.send_pending_data() {
                        Ok(()) | Err(re_rav1d::Error::Again) => {}
                        Err(e) => {
                            return Err(DecodeError::Other(format!(
                                "re_rav1d send_pending_data: {e:?}"
                            )))
                        }
                    }
                }
                match self.decoder.get_picture() {
                    Ok(pic) => {
                        on_pic(pic)?;
                        got_picture = true;
                    }
                    Err(re_rav1d::Error::Again) => {
                        if pending.is_none() {
                            return Err(DecodeError::Other(
                                "re_rav1d returned Again after full packet".into(),
                            ));
                        }
                    }
                    Err(e) => {
                        return Err(DecodeError::Other(format!("re_rav1d get_picture: {e:?}")))
                    }
                }
            }
            Ok(())
        }
    }

    fn rav1d_bit_depth(pic: &re_rav1d::Picture) -> u8 {
        pic.bits_per_component()
            .map_or_else(|| pic.bit_depth(), |b| b.0) as u8
    }

    fn rav1d_picture_to_rgb(pic: &re_rav1d::Picture) -> Result<DecodedRgbFrame, DecodeError> {
        let bits = rav1d_bit_depth(pic);
        if bits != 8 {
            return Err(DecodeError::Other(format!(
                "AV1 RGB decode expects 8-bit samples, got {bits}-bit"
            )));
        }
        let w = pic.width() as usize;
        let h = pic.height() as usize;
        let y_plane = pic.plane(re_rav1d::PlanarImageComponent::Y);
        let y_stride = pic.stride(re_rav1d::PlanarImageComponent::Y) as usize;
        let full_range = matches!(pic.color_range(), re_rav1d::pixel::YUVRange::Full);
        let mut rgb = vec![0u8; w * h * 3];
        if matches!(pic.pixel_layout(), re_rav1d::PixelLayout::I400) {
            for r in 0..h {
                let row = &y_plane.as_ref()[r * y_stride..r * y_stride + w];
                for (c, &sample) in row.iter().enumerate() {
                    let v = if full_range {
                        sample
                    } else {
                        ((f32::from(sample) - 16.0) * (255.0 / 219.0)).clamp(0.0, 255.0) as u8
                    };
                    let o = (r * w + c) * 3;
                    rgb[o] = v;
                    rgb[o + 1] = v;
                    rgb[o + 2] = v;
                }
            }
            return Ok(DecodedRgbFrame {
                width: w as u32,
                height: h as u32,
                rgb,
            });
        }
        let u_plane = pic.plane(re_rav1d::PlanarImageComponent::U);
        let v_plane = pic.plane(re_rav1d::PlanarImageComponent::V);
        let u_stride = pic.stride(re_rav1d::PlanarImageComponent::U) as usize;
        let v_stride = pic.stride(re_rav1d::PlanarImageComponent::V) as usize;
        let (sx, sy) = match pic.pixel_layout() {
            re_rav1d::PixelLayout::I420 => (1usize, 1usize),
            re_rav1d::PixelLayout::I422 => (1usize, 0usize),
            re_rav1d::PixelLayout::I444 => (0usize, 0usize),
            re_rav1d::PixelLayout::I400 => unreachable!(),
        };
        let bt709 = matches!(
            pic.matrix_coefficients(),
            re_rav1d::pixel::MatrixCoefficients::BT709
        );
        let rgb = yuv_to_rgb24(
            y_plane.as_ref(),
            y_stride,
            u_plane.as_ref(),
            u_stride,
            v_plane.as_ref(),
            v_stride,
            w,
            h,
            sx,
            sy,
            full_range,
            bt709,
        );
        Ok(DecodedRgbFrame {
            width: w as u32,
            height: h as u32,
            rgb,
        })
    }

    fn rav1d_picture_to_luma16(pic: &re_rav1d::Picture) -> Result<DecodedLuma16Frame, DecodeError> {
        let bits = rav1d_bit_depth(pic);
        if !(8..=16).contains(&bits) {
            return Err(DecodeError::Other(format!(
                "unsupported AV1 luma bit depth {bits}"
            )));
        }
        let w = pic.width() as usize;
        let h = pic.height() as usize;
        let stride = pic.stride(re_rav1d::PlanarImageComponent::Y) as usize;
        let plane = pic.plane(re_rav1d::PlanarImageComponent::Y);
        let bytes = plane.as_ref();
        let mut codes = Vec::with_capacity(w * h);
        if bits == 8 {
            for row in bytes.chunks(stride).take(h) {
                codes.extend(row[..w].iter().map(|&b| u16::from(b)));
            }
        } else {
            let row_bytes = w * 2;
            for row in bytes.chunks(stride).take(h) {
                for &px in row[..row_bytes].as_chunks::<2>().0 {
                    codes.push(u16::from_le_bytes(px));
                }
            }
        }
        Ok(DecodedLuma16Frame {
            width: pic.width(),
            height: pic.height(),
            bit_depth: bits,
            codes,
        })
    }

    impl RgbPacketDecoder for Rav1dDecoder {
        fn decode_rgb_packet(
            &mut self,
            packet: &[u8],
            pts_ns: i64,
            on_frame: &mut dyn FnMut(DecodedRgbFrame) -> Result<(), DecodeError>,
        ) -> Result<(), DecodeError> {
            self.send_and_get(packet, pts_ns, |pic| on_frame(rav1d_picture_to_rgb(&pic)?))
        }
    }

    impl Luma16PacketDecoder for Rav1dDecoder {
        fn decode_luma16_packet(
            &mut self,
            packet: &[u8],
            pts_ns: i64,
            on_frame: &mut dyn FnMut(DecodedLuma16Frame) -> Result<(), DecodeError>,
        ) -> Result<(), DecodeError> {
            self.send_and_get(packet, pts_ns, |pic| {
                on_frame(rav1d_picture_to_luma16(&pic)?)
            })
        }
    }
}

#[cfg(feature = "decoder-rav1d")]
pub use rav1d_backend::Rav1dDecoder;

#[cfg(all(
    test,
    any(
        feature = "decoder-openh264",
        all(unix, feature = "decoder-dav1d"),
        feature = "decoder-rav1d"
    )
))]
mod tests {
    use super::*;

    fn decode_one(
        decoder: &mut dyn PacketDecoder,
        packet: &[u8],
        expected_range: ColorRange,
    ) -> Result<(), DecodeError> {
        let mut frames = 0usize;
        let mut on_plane = |y: &[u8], size: ImageSize, stride: usize, range: ColorRange| {
            frames += 1;
            assert_eq!(
                size,
                ImageSize {
                    width: 16,
                    height: 16
                }
            );
            assert_eq!(range, expected_range);
            for row in y.chunks(stride).take(size.height) {
                assert_eq!(&row[..size.width], &[16; 16]);
            }
            Ok(())
        };
        decoder.decode_packet(packet, 0, &mut on_plane)?;
        decoder.flush(&mut on_plane)?;
        assert_eq!(frames, 1);
        Ok(())
    }

    #[cfg(feature = "decoder-openh264")]
    #[test]
    fn openh264_exposes_native_luma_with_unknown_range() -> Result<(), DecodeError> {
        decode_one(
            &mut OpenH264Decoder::open()?,
            include_bytes!("../../tests/data/black-16.h264"),
            ColorRange::Unknown,
        )
    }

    #[cfg(all(unix, feature = "decoder-dav1d"))]
    #[test]
    fn dav1d_exposes_native_luma_and_range() -> Result<(), DecodeError> {
        for (packet, expected_range) in [
            (
                include_bytes!("../../tests/data/black-16.obu").as_slice(),
                ColorRange::Limited,
            ),
            (
                include_bytes!("../../tests/data/black-16-full.obu").as_slice(),
                ColorRange::Full,
            ),
        ] {
            let mut dec = Dav1dDecoder::open(&Dav1dDecoder::default_library())?;
            decode_one(&mut dec, packet, expected_range)?;
        }
        Ok(())
    }

    #[cfg(feature = "decoder-rav1d")]
    #[test]
    fn rav1d_exposes_native_luma_and_range() -> Result<(), DecodeError> {
        for (packet, expected_range) in [
            (
                include_bytes!("../../tests/data/black-16.obu").as_slice(),
                ColorRange::Limited,
            ),
            (
                include_bytes!("../../tests/data/black-16-full.obu").as_slice(),
                ColorRange::Full,
            ),
        ] {
            decode_one(&mut Rav1dDecoder::open()?, packet, expected_range)?;
        }
        Ok(())
    }
}
