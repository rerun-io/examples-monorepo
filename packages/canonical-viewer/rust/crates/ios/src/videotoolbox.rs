//! `re_video` external decoder adapter over the shared `kornia-staging-vt` Apple `VideoToolbox` stack.

use std::sync::atomic::{AtomicBool, Ordering};

use kornia_staging_vt::session::{
    DecodedPixelBuffer, FormatDescription, VtSession, is_hardware_decode_supported,
};
use kornia_staging_vt::{Codec, HwMode, NalCodec, VtError, should_accept};
use re_video::{
    ApplePixelBuffer, AsyncDecoder, ChromaSubsamplingModes, Chunk, DecodeError,
    DecodeHardwareAcceleration, DecodeResult, DecodeSettings, Frame, FrameContent, FrameResult,
    Sender, SyncDecoder, SyncDecoderWrapper, VideoCodec, VideoDataDescription,
    YuvMatrixCoefficients, YuvRange,
};

static REQUIRE_HW: AtomicBool = AtomicBool::new(false);

/// Registers the iOS `VideoToolbox` external decoder with `re_video`.
pub fn register(require_hw: bool) {
    REQUIRE_HW.store(require_hw, Ordering::Relaxed);
    re_video::register_external_decoder(try_new_decoder);
}

fn effective_hw_mode(accel: DecodeHardwareAcceleration) -> HwMode {
    if REQUIRE_HW.load(Ordering::Relaxed) {
        return HwMode::RequireHardware;
    }
    match accel {
        DecodeHardwareAcceleration::Auto => HwMode::Auto,
        DecodeHardwareAcceleration::PreferHardware => HwMode::PreferHardware,
        DecodeHardwareAcceleration::PreferSoftware => HwMode::PreferSoftware,
    }
}

fn try_new_decoder(
    debug_name: &str,
    video: &VideoDataDescription,
    decode_settings: &DecodeSettings,
    output_sender: Sender<FrameResult>,
) -> Option<DecodeResult<Box<dyn AsyncDecoder>>> {
    let codec = match &video.codec {
        VideoCodec::H264 => Codec::H264,
        VideoCodec::H265 => Codec::H265,
        VideoCodec::AV1 => Codec::Av1,
        // iOS has no FFmpeg subprocess: explicitly reject VP8/VP9 instead of hitting FFmpegCliDecoder.
        VideoCodec::VP8 | VideoCodec::VP9 => {
            return Some(Err(DecodeError::UnsupportedCodec(
                video.human_readable_codec_string(),
            )));
        }
        VideoCodec::ImageSequence(_) => return None,
    };

    let mode = effective_hw_mode(decode_settings.hw_acceleration);
    let details = video.encoding_details.as_ref();
    let bit_depth = details.and_then(|d| d.bit_depth);
    let is_420_or_mono = details.and_then(|d| d.chroma_subsampling).is_none_or(|c| {
        matches!(
            c,
            ChromaSubsamplingModes::Yuv420 | ChromaSubsamplingModes::Monochrome
        )
    });
    let hw_supported = is_hardware_decode_supported(codec);

    if !should_accept(codec, mode, hw_supported, bit_depth, is_420_or_mono) {
        return match codec {
            // Fall through to `re_video`'s built-in `re_rav1d` software AV1 decoder.
            Codec::Av1 => None,
            // H.264/H.265 have no CPU decoder on iOS (no FFmpeg subprocess).
            Codec::H264 | Codec::H265 => Some(Err(DecodeError::UnsupportedCodec(
                video.human_readable_codec_string(),
            ))),
        };
    }

    re_log::debug!(
        "[videotoolbox] selecting VideoToolbox for {:?} (codec={codec:?}, hw_mode={mode:?}, hw_supported={hw_supported})",
        debug_name,
    );
    let decoder = SyncVideoToolboxDecoder::new(debug_name.to_owned(), codec, mode, video);
    Some(Ok(Box::new(SyncDecoderWrapper::new(
        debug_name.to_owned(),
        Box::new(decoder),
        output_sender,
    ))))
}

fn format_from_stsd(codec: Codec, stsd: &re_mp4::StsdBox) -> Result<FormatDescription, VtError> {
    match (&stsd.contents, codec) {
        (re_mp4::StsdBoxContent::Avc1(avc1), Codec::H264) => {
            let avcc = &avc1.avcc;
            let sets: Vec<&[u8]> = avcc
                .sequence_parameter_sets
                .iter()
                .map(|s| s.bytes.as_slice())
                .chain(
                    avcc.picture_parameter_sets
                        .iter()
                        .map(|p| p.bytes.as_slice()),
                )
                .collect();
            FormatDescription::from_param_sets(
                NalCodec::H264,
                &sets,
                avcc.length_size_minus_one + 1,
            )
        }
        (re_mp4::StsdBoxContent::Hvc1(hevc) | re_mp4::StsdBoxContent::Hev1(hevc), Codec::H265) => {
            let hvcc = &hevc.hvcc;
            let sets: Vec<&[u8]> = hvcc
                .arrays
                .iter()
                .filter(|arr| matches!(arr.nal_unit_type, 32..=34))
                .flat_map(|arr| arr.nalus.iter().map(|n| n.data.as_slice()))
                .collect();
            FormatDescription::from_param_sets(
                NalCodec::H265,
                &sets,
                hvcc.length_size_minus_one + 1,
            )
        }
        (re_mp4::StsdBoxContent::Av01(av01), Codec::Av1) => FormatDescription::from_av1c(
            i32::from(av01.width),
            i32::from(av01.height),
            &av01.av1c.raw,
            None,
        ),
        _ => Err(VtError::InvalidBitstream(format!(
            "stsd box does not match codec {codec:?}"
        ))),
    }
}

fn map_error(err: VtError) -> DecodeError {
    match err {
        VtError::WaitingForConfig => DecodeError::WaitingForCodecDetails,
        other => DecodeError::External(other.to_string()),
    }
}

fn to_apple_pixel_buffer(pb: &DecodedPixelBuffer) -> ApplePixelBuffer {
    let range = if pb.is_full_range() {
        YuvRange::Full
    } else {
        YuvRange::Limited
    };
    let coefficients = if pb.is_bt601() {
        YuvMatrixCoefficients::Bt601
    } else {
        YuvMatrixCoefficients::Bt709
    };
    ApplePixelBuffer::new(
        pb.retained_cv_pixel_buffer(),
        pb.width(),
        pb.height(),
        range,
        coefficients,
    )
}

struct SyncVideoToolboxDecoder {
    debug_name: String,
    codec: Codec,
    session: VtSession,
    params_in_band: bool,
    needs_keyframe: bool,
    logged_session: bool,
}

impl SyncVideoToolboxDecoder {
    fn new(debug_name: String, codec: Codec, mode: HwMode, video: &VideoDataDescription) -> Self {
        let mut decoder = Self {
            debug_name,
            codec,
            session: VtSession::new(codec, mode, true),
            params_in_band: true,
            needs_keyframe: true,
            logged_session: false,
        };
        decoder.configure_from_description(video);
        decoder
    }

    fn configure_from_description(&mut self, video: &VideoDataDescription) {
        if let Some(stsd) = video
            .encoding_details
            .as_ref()
            .and_then(|d| d.stsd.as_ref())
        {
            self.params_in_band = false;
            match format_from_stsd(self.codec, stsd) {
                Ok(fmt) => self.session.set_format(fmt, None),
                Err(err) => {
                    re_log::warn!(
                        "{}: failed building VideoToolbox format description from stsd: {err}",
                        self.debug_name
                    );
                    self.session.clear_format();
                }
            }
        } else {
            self.params_in_band = true;
        }
    }
}

impl SyncDecoder for SyncVideoToolboxDecoder {
    fn submit_chunk(
        &mut self,
        should_stop: &AtomicBool,
        chunk: Chunk,
        output_sender: &Sender<FrameResult>,
    ) {
        if should_stop.load(Ordering::Relaxed) {
            return;
        }
        if self.needs_keyframe && !chunk.is_sync {
            return;
        }

        let frame_info = chunk.frame_info();

        if self.params_in_band && (chunk.is_sync || !self.session.has_format()) {
            match FormatDescription::from_sample(self.codec, &chunk.data) {
                Ok(Some((fmt, full_range))) => self.session.set_format(fmt, full_range),
                Ok(None) => {
                    if !self.session.has_format() {
                        return;
                    }
                }
                Err(err) => {
                    output_sender.send(Err(map_error(err))).ok();
                    return;
                }
            }
        }

        let pts_us = frame_info.presentation_timestamp.0;
        let dts_us = frame_info
            .latest_decode_timestamp
            .unwrap_or(frame_info.presentation_timestamp)
            .0;
        let dur_us = frame_info.duration.map_or(0, |d| d.0);

        match self
            .session
            .decode_sample(&chunk.data, self.params_in_band, pts_us, dts_us, dur_us)
        {
            Ok(Some(pb)) => {
                if !self.logged_session {
                    self.logged_session = true;
                    re_log::info!(
                        "[videotoolbox] stream={:?} codec={:?} dims={}x{} using_hw={} mode=zero_copy_metal",
                        self.debug_name,
                        self.codec,
                        pb.width(),
                        pb.height(),
                        self.session.is_hardware(),
                    );
                }
                self.needs_keyframe = false;
                let frame = Frame {
                    content: FrameContent::ApplePixelBuffer(to_apple_pixel_buffer(&pb)),
                    info: frame_info,
                };
                output_sender.send(Ok(frame)).ok();
            }
            Ok(None) => {}
            Err(err) => {
                if !self.session.has_format() || matches!(err, VtError::OsStatus { .. }) {
                    self.needs_keyframe = true;
                }
                output_sender.send(Err(map_error(err))).ok();
            }
        }
    }

    fn reset(&mut self, video_data_description: &VideoDataDescription) {
        self.session.flush();
        self.needs_keyframe = true;
        self.configure_from_description(video_data_description);
    }
}
