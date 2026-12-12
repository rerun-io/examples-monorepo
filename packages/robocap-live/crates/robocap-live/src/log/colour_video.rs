//! The 1080p colour video of a live run: one hardware H.264 encoder per camera, fed from the capture threads, logging each
//! access unit as a `VideoStream` sample into the save stream (the `FileSink` and the cap-local gRPC server).
//!
//! On RK3588 caps the encoders read the V4L2 DMA-BUFs directly ([`super::mpp_direct`], no pixel copies, no `gst-launch-1.0`);
//! elsewhere, or when the direct encoder fails to open, a subprocess [`H264Encoder`] reads the NV12 bytes.

use std::os::fd::BorrowedFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kornia_staging_io::video::H264Encoder;

use super::scene;
use super::{LogError, TimeOrigin};
use super::video::{EncoderKind, encoder_config};
use super::worker::SaveSlot;
use crate::frame::{FULL_SIZE, NUM_CAMERAS};

enum Backend {
    Subprocess(H264Encoder),
    #[cfg(target_os = "linux")]
    MppDirect(super::mpp_direct::MppDirectEncoder),
}

/// Print an encode or log error of the colour video: the first five, then every power of two (the capture threads run 180
/// times a second, so a broken VPU or stream must not flood the run log).
fn report(errors: &AtomicU64, what: std::fmt::Arguments<'_>) {
    let n = errors.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 5 || n.is_power_of_two() {
        eprintln!("robocap-live: colour video error #{n}: {what}");
    }
}

fn log_access_unit(save: &SaveSlot, errors: &AtomicU64, camera: usize, t_ns: i64, keyframe: bool, data: Vec<u8>) {
    if data.is_empty() {
        return;
    }
    // A clone, so the six capture threads and the log worker do not wait on each other while they log.
    if let Some(rec) = save.lock().ok().and_then(|guard| guard.clone()) {
        rec.set_time(scene::TIMELINE, rerun::TimeCell::from_duration_nanos(t_ns));
        if let Err(err) = rec.log(scene::video_path(camera), &rerun::VideoStream::update_fields().with_sample(data).with_is_keyframe(keyframe)) {
            report(errors, format_args!("cam {camera} sample not logged: {err}"));
        }
    }
}

/// One 1920x1080 H.264 encoder per selected camera, writing into the save stream.
pub struct ColourEncoders {
    encoders: Vec<Option<Mutex<Option<Backend>>>>,
    time_origin: Arc<TimeOrigin>,
    save: SaveSlot,
    errors: Arc<AtomicU64>,
}

impl ColourEncoders {
    /// Start the encoders of `cameras` at `bps` each. `save` is empty until the logger opens its stream; samples encoded
    /// before that are dropped. A camera marked in `turned_180` is encoded turned back (direct MPP only), as the vendor's
    /// own recordings are.
    ///
    /// # Errors
    /// [`LogError`] if a subprocess encoder fails to start.
    pub fn spawn(
        kind: EncoderKind,
        bps: u32,
        cameras: &[usize],
        save: SaveSlot,
        time_origin: Arc<TimeOrigin>,
        turned_180: [bool; NUM_CAMERAS],
    ) -> Result<Arc<Self>, LogError> {
        let cfg = encoder_config(kind, FULL_SIZE, 30, bps, 30)?;
        #[cfg(target_os = "linux")]
        let try_direct_mpp = kind == EncoderKind::Mpp && super::mpp_direct::is_available();
        let mut encoders: Vec<Option<Mutex<Option<Backend>>>> = (0..NUM_CAMERAS).map(|_| None).collect();
        let mut direct = 0;
        let errors = Arc::new(AtomicU64::new(0));
        for &camera in cameras.iter().filter(|&&camera| camera < NUM_CAMERAS) {
            #[cfg(target_os = "linux")]
            if try_direct_mpp {
                let (width, height) = (FULL_SIZE.width as u32, FULL_SIZE.height as u32);
                match super::mpp_direct::MppDirectEncoder::new(width, height, 30, bps, 30, turned_180[camera]) {
                    Ok(mpp) => {
                        encoders[camera] = Some(Mutex::new(Some(Backend::MppDirect(mpp))));
                        direct += 1;
                        continue;
                    }
                    Err(err) => eprintln!("robocap-live: direct MPP init cam {camera} failed ({err}); falling back to subprocess"),
                }
            }
            if turned_180[camera] {
                eprintln!("robocap-live: cam {camera} is turned 180 degrees but the subprocess encoder does not turn it back");
            }
            let (save, errors) = (save.clone(), errors.clone());
            let enc = H264Encoder::spawn(&cfg, move |sample| {
                log_access_unit(&save, &errors, camera, sample.timestamp_ns, sample.unit.keyframe, sample.unit.data);
            })?;
            encoders[camera] = Some(Mutex::new(Some(Backend::Subprocess(enc))));
        }
        let opened = encoders.iter().flatten().count();
        eprintln!("robocap-live: {opened} x 1080p30 colour H.264 encoders ({bps} bps/cam, direct MPP {direct})");
        Ok(Arc::new(Self { encoders, time_origin, save, errors }))
    }

    /// Encode one dequeued 1920x1080 NV12 frame of `camera`: the direct encoder reads `dmabuf`, the subprocess `nv12`.
    pub fn push(&self, camera: usize, raw_t_ns: i64, nv12: &[u8], dmabuf: BorrowedFd<'_>) {
        let Some(slot) = self.encoders.get(camera).and_then(Option::as_ref) else {
            return;
        };
        let t_ns = self.time_origin.relative_ns(raw_t_ns);
        let Ok(mut guard) = slot.lock() else {
            return;
        };
        match guard.as_mut() {
            Some(Backend::Subprocess(enc)) => {
                if let Err(err) = enc.push_nv12(t_ns, nv12) {
                    eprintln!("robocap-live: 1080p encoder cam {camera} stopped: {err}");
                    *guard = None;
                }
            }
            #[cfg(target_os = "linux")]
            Some(Backend::MppDirect(mpp)) => match mpp.encode_dmabuf(dmabuf, t_ns) {
                Ok((bytes, keyframe)) => log_access_unit(&self.save, &self.errors, camera, t_ns, keyframe, bytes),
                Err(err) => report(&self.errors, format_args!("direct MPP cam {camera}: {err}")),
            },
            None => {}
        }
    }

    /// Close every encoder; the subprocess ones get 3 s to flush their last access units into the save stream.
    pub fn finish(&self) {
        let deadline = Instant::now() + Duration::from_secs(3);
        let backends: Vec<Backend> = self.encoders.iter().flatten().filter_map(|slot| slot.lock().ok()?.take()).collect();
        let mut subprocesses: Vec<H264Encoder> = Vec::new();
        for backend in backends {
            if let Backend::Subprocess(mut enc) = backend {
                enc.close_input();
                subprocesses.push(enc);
            }
        }
        for enc in subprocesses {
            let _ = enc.finish(deadline, |_| {});
        }
    }
}
