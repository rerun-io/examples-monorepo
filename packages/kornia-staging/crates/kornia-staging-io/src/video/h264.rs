//! Unified H.264 encoder facade selecting between direct Rockchip MPP DMA-BUF encoding on Linux
//! and subprocess [`ProcessEncoder`] everywhere else.

use std::os::fd::BorrowedFd;
use std::time::Instant;

#[cfg(target_os = "linux")]
use super::mpp;
use super::process_encoder::{
    EncodedSample, EncoderConfig, EncoderStats, ProcessEncoder, VideoError,
};

/// An H.264 encoder backed either by in-process Rockchip MPP (zero-copy DMA-BUF on Linux) or by a
/// subprocess [`ProcessEncoder`].
pub enum H264Encoder {
    /// Direct Rockchip MPP hardware encoder (`librockchip_mpp.so.1`, zero-copy V4L2 DMA-BUF).
    #[cfg(target_os = "linux")]
    Mpp(mpp::MppDirectEncoder),
    /// Subprocess encoder reading NV12 bytes over a pipe.
    Process(ProcessEncoder),
}

impl H264Encoder {
    /// Open an [`H264Encoder`]: on Linux, tries in-process Rockchip MPP when `prefer_mpp` is true
    /// and `librockchip_mpp.so.1` is loadable; otherwise falls back to [`ProcessEncoder::spawn`].
    ///
    /// Returns `(encoder, mpp_fallback_reason)` where `mpp_fallback_reason` is `Some(err)` if MPP
    /// was attempted and failed before falling back to [`ProcessEncoder`].
    ///
    /// # Errors
    /// [`VideoError`] if the fallback subprocess encoder fails to start.
    #[allow(clippy::too_many_arguments)]
    pub fn open_or_fallback(
        prefer_mpp: bool,
        width: u32,
        height: u32,
        fps: u32,
        bps: u32,
        gop: u32,
        rotate_180: bool,
        process_cfg: &EncoderConfig,
        sink: impl FnMut(EncodedSample) + Send + 'static,
    ) -> Result<(Self, Option<String>), VideoError> {
        let mut fallback_err: Option<String> = None;
        #[cfg(target_os = "linux")]
        if prefer_mpp && mpp::is_available() {
            match mpp::MppDirectEncoder::new(width, height, fps, bps, gop, rotate_180) {
                Ok(enc) => return Ok((Self::Mpp(enc), None)),
                Err(err) => fallback_err = Some(err),
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (prefer_mpp, width, height, fps, bps, gop, rotate_180);
        let enc = ProcessEncoder::spawn(process_cfg, sink)?;
        Ok((Self::Process(enc), fallback_err))
    }

    /// Whether this encoder is running on the in-process Rockchip MPP backend.
    pub const fn is_mpp(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(self, Self::Mpp(_))
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Encode one V4L2 DMA-BUF directly when backed by MPP; returns `Ok(None)` when backed by
    /// [`ProcessEncoder`] (caller should push host NV12 bytes via [`Self::push_nv12`]).
    ///
    /// # Errors
    /// Returns an error string if MPP fails to import or encode the DMA-BUF.
    pub fn encode_dmabuf(
        &mut self,
        fd: BorrowedFd<'_>,
        timestamp_ns: i64,
    ) -> Result<Option<(Vec<u8>, bool)>, String> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Mpp(mpp) => mpp.encode_dmabuf(fd, timestamp_ns).map(Some),
            Self::Process(_) => {
                let _ = (fd, timestamp_ns);
                Ok(None)
            }
        }
    }

    /// Push one host-memory NV12 frame into the subprocess encoder (no-op for MPP).
    ///
    /// # Errors
    /// [`VideoError`] if the NV12 byte length is invalid or the subprocess pipe fails.
    pub fn push_nv12(&mut self, timestamp_ns: i64, nv12: &[u8]) -> Result<(), VideoError> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Mpp(_) => Ok(()),
            Self::Process(enc) => enc.push_nv12(timestamp_ns, nv12),
        }
    }

    /// Signal end-of-stream on a subprocess encoder's input pipe (no-op for MPP).
    pub fn close_input(&mut self) {
        if let Self::Process(enc) = self {
            enc.close_input();
        }
    }

    /// Flush and tear down the encoder, returning subprocess stats when applicable.
    ///
    /// # Errors
    /// [`VideoError`] if the subprocess encoder exited with an error or timed out.
    pub fn finish(
        self,
        deadline: Instant,
        observe: impl FnMut(u32),
    ) -> Result<Option<EncoderStats>, VideoError> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Mpp(mpp) => {
                drop(mpp);
                Ok(None)
            }
            Self::Process(enc) => enc.finish(deadline, observe).map(Some),
        }
    }
}
