//! The 1080p colour video of a live run: one hardware H.264 encoder per camera ([`H264Encoder`]),
//! fed from the capture threads, logging each access unit as a `VideoStream` sample into the shared
//! save stream (the `FileSink` and the cap-local gRPC server).

use std::os::fd::BorrowedFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kornia_staging_io::video::H264Encoder;
use rerun::RecordingStream;

use super::scene;
use super::video::{EncoderKind, encoder_config};
use super::{LogError, TimeOrigin};
use crate::frame::{FULL_SIZE, NUM_CAMERAS};

/// Print an encode or log error of the colour video: the first five, then every power of two (the capture threads run 180
/// times a second, so a broken VPU or stream must not flood the run log).
fn report(errors: &AtomicU64, what: std::fmt::Arguments<'_>) {
    let n = errors.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 5 || n.is_power_of_two() {
        eprintln!("robocap-live: colour video error #{n}: {what}");
    }
}

fn log_access_unit(
    save: Option<&RecordingStream>,
    errors: &AtomicU64,
    camera: usize,
    t_ns: i64,
    keyframe: bool,
    data: Vec<u8>,
) {
    if data.is_empty() {
        return;
    }
    if let Some(rec) = save {
        rec.set_time(scene::TIMELINE, rerun::TimeCell::from_duration_nanos(t_ns));
        // Rerun 0.46 treats `is_keyframe` as a sparse marker: log `true` on keyframes only so `rrd optimize` GoP-rebatches.
        let mut video = rerun::VideoStream::update_fields().with_sample(data);
        if keyframe {
            video = video.with_is_keyframe(true);
        }
        if let Err(err) = rec.log(scene::video_path(camera), &video) {
            report(errors, format_args!("cam {camera} sample not logged: {err}"));
        }
    }
}

/// One 1920x1080 H.264 encoder per selected camera, writing into the shared save stream.
pub struct ColourEncoders {
    encoders: Vec<Option<Mutex<Option<H264Encoder>>>>,
    time_origin: Arc<TimeOrigin>,
    save: Option<RecordingStream>,
    errors: Arc<AtomicU64>,
}

impl ColourEncoders {
    /// Start the encoders of `cameras` at `bps` each, logging directly into `save`. A camera marked
    /// in `turned_180` is encoded turned back (direct MPP only), as the vendor's own recordings are.
    ///
    /// # Errors
    /// [`LogError`] if an encoder fails to start.
    pub fn spawn(
        kind: EncoderKind,
        bps: u32,
        cameras: &[usize],
        save: Option<RecordingStream>,
        time_origin: Arc<TimeOrigin>,
        turned_180: [bool; NUM_CAMERAS],
    ) -> Result<Arc<Self>, LogError> {
        let cfg = encoder_config(kind, FULL_SIZE, 30, bps, 30)?;
        let (width, height) = (FULL_SIZE.width as u32, FULL_SIZE.height as u32);
        let prefer_mpp = kind == EncoderKind::Mpp;
        let mut encoders: Vec<Option<Mutex<Option<H264Encoder>>>> =
            (0..NUM_CAMERAS).map(|_| None).collect();
        let mut direct = 0usize;
        let errors = Arc::new(AtomicU64::new(0));
        for &camera in cameras.iter().filter(|&&camera| camera < NUM_CAMERAS) {
            let (save_cb, errors_cb) = (save.clone(), errors.clone());
            let (enc, fallback_err) = H264Encoder::open_or_fallback(
                prefer_mpp,
                width,
                height,
                30,
                bps,
                30,
                turned_180[camera],
                &cfg,
                move |sample| {
                    log_access_unit(
                        save_cb.as_ref(),
                        &errors_cb,
                        camera,
                        sample.timestamp_ns,
                        sample.unit.keyframe,
                        sample.unit.data,
                    );
                },
            )?;
            if let Some(err) = fallback_err {
                eprintln!(
                    "robocap-live: direct MPP init cam {camera} failed ({err}); falling back to subprocess"
                );
            }
            if enc.is_mpp() {
                direct += 1;
            } else if turned_180[camera] {
                eprintln!(
                    "robocap-live: cam {camera} is turned 180 degrees but the subprocess encoder does not turn it back"
                );
            }
            encoders[camera] = Some(Mutex::new(Some(enc)));
        }
        let opened = encoders.iter().flatten().count();
        eprintln!(
            "robocap-live: {opened} x 1080p30 colour H.264 encoders ({bps} bps/cam, direct MPP {direct})"
        );
        Ok(Arc::new(Self {
            encoders,
            time_origin,
            save,
            errors,
        }))
    }

    /// Encode one 1080p NV12 frame from `camera` at monotonic timestamp `raw_t_ns` (nanoseconds).
    pub fn push(&self, camera: usize, raw_t_ns: i64, nv12: &[u8], dmabuf_fd: BorrowedFd<'_>) {
        let Some(Some(slot)) = self.encoders.get(camera) else {
            return;
        };
        let t_ns = self.time_origin.relative_ns(raw_t_ns);
        let Ok(mut guard) = slot.lock() else { return };
        let Some(enc) = guard.as_mut() else { return };
        if enc.is_mpp() {
            match enc.encode_dmabuf(dmabuf_fd, t_ns) {
                Ok(Some((bytes, keyframe))) => {
                    drop(guard);
                    log_access_unit(self.save.as_ref(), &self.errors, camera, t_ns, keyframe, bytes);
                }
                Ok(None) => {}
                Err(err) => report(&self.errors, format_args!("cam {camera} MPP encode: {err}")),
            }
        } else if let Err(err) = enc.push_nv12(t_ns, nv12) {
            report(&self.errors, format_args!("cam {camera} subprocess encode: {err}"));
            *guard = None;
        }
    }

    /// Close every encoder; subprocess encoders get 3 s to flush their last access units into the save stream.
    pub fn finish(&self) {
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut active: Vec<H264Encoder> = self
            .encoders
            .iter()
            .flatten()
            .filter_map(|slot| slot.lock().ok()?.take())
            .collect();
        for enc in &mut active {
            enc.close_input();
        }
        for enc in active {
            let _ = enc.finish(deadline, |_| {});
        }
    }
}
