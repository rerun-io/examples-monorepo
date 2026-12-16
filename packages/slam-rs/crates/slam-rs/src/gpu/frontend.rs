//! GPU frame resources and the current/next-frame submission schedule.

pub(super) mod onewait;

use super::{
    GpuCornerScan, GpuPatchSources, GpuPatchTracker, GpuPyramid, GpuPyramidBuilder, submission,
};
use crate::frontend::detect::FrameCornerScan;
use crate::frontend::flow::{FlowTimings, FrontendError};
use crate::frontend::input::{FrameImages, PackedImages};
use crate::frontend::parallel::WorkPool;
use crate::frontend::stages::{FrameStages, StereoContext};
use crate::pyramid::ensure_pyramid_sizes;
use crate::{VioError, duration_ns};
use cubecl::prelude::*;
use kornia_staging_gpu::runtime::GpuError;
use kornia_staging_gpu::runtime::guarded;
use kornia_staging_imgproc::features::{CellSelect, DetectorScratch};
use kornia_staging_imgproc::optical_flow::patch_se2::Pattern;
use kornia_staging_slam::tracking::optical_flow::{PatchTracker, TrackInput, TrackPhase};

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameInput {
    Queued(i64),
    Ready(i64),
}

struct GpuFrame<R: Runtime> {
    builder: GpuPyramidBuilder<R>,
    pyramids: Vec<GpuPyramid<R>>,
    detector: DetectorScratch<GpuCornerScan<R>>,
    selects: Vec<Option<CellSelect>>,
    input: Option<FrameInput>,
    images: PackedImages,
}

impl<R: Runtime> GpuFrame<R> {
    fn new(
        client: ComputeClient<R>,
        launches: &submission::LaunchList,
    ) -> Result<Self, FrontendError> {
        let builder = GpuPyramidBuilder::new(client.clone(), launches.clone());
        let scanner = GpuCornerScan::new(client, launches.clone())?;
        Ok(Self {
            builder,
            pyramids: Vec::new(),
            detector: DetectorScratch::with_scanner(Box::new(scanner)),
            selects: Vec::new(),
            input: None,
            images: PackedImages::default(),
        })
    }

    fn build(&mut self, images: FrameImages<'_>, levels: usize) -> Result<(), FrontendError> {
        // Occupied cells can leave unused selections; they belong to the previous frame.
        self.detector.scanner_mut().inner.abort_selection();
        ensure_pyramid_sizes(
            &self.builder,
            &mut self.pyramids,
            images.iter().map(|image| image.size()),
            levels,
        )?;
        match images {
            FrameImages::Dense(images) => self.builder.build_images(images, &mut self.pyramids)?,
            FrameImages::Packed(images) => self.builder.build_packed(images, &mut self.pyramids)?,
        }
        self.detector
            .scanner_mut()
            .inner
            .use_level0(&mut self.builder.inner);
        Ok(())
    }
}

struct PreSubmitted {
    prediction: crate::frontend::flow::PosePrediction,
    read: super::track::PendingRead,
    depth: f32,
}

enum SpeculativeRead {
    Idle,
    Submitting(std::sync::mpsc::Receiver<Result<PreSubmitted, FrontendError>>),
    Ready(PreSubmitted),
}

/// Exclusive-access wrapper restoring `Sync` on [`GpuStages`] for PyO3 `#[pyclass]` hosts
/// (`mpsc::Receiver` and `Pin<Box<dyn Future + Send>>` are `Send` but not `Sync`).
/// Every access goes through `&mut self` via `Mutex::get_mut`, so no lock is ever taken.
struct SpeculativeSlot(std::sync::Mutex<SpeculativeRead>);

impl SpeculativeSlot {
    fn idle() -> Self {
        Self(std::sync::Mutex::new(SpeculativeRead::Idle))
    }

    fn get_mut(&mut self) -> &mut SpeculativeRead {
        self.0
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn is_ready(&mut self) -> bool {
        matches!(self.get_mut(), SpeculativeRead::Ready(_))
    }

    fn take_ready(&mut self) -> Option<PreSubmitted> {
        let slot = self.get_mut();
        match std::mem::replace(slot, SpeculativeRead::Idle) {
            SpeculativeRead::Ready(seed) => Some(seed),
            other => {
                *slot = other;
                None
            }
        }
    }
}

/// Whether the current frame consumes a presubmitted speculative KLT batch or runs fresh.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum FrameMode {
    #[default]
    Fresh,
    Presubmitted,
}

/// Frame storage and scheduling stay here; the KLT tracker owns only point work.
pub struct GpuStages<P: Pattern, R: Runtime> {
    client: ComputeClient<R>,
    current: GpuFrame<R>,
    next: Option<GpuFrame<R>>,
    previous: Vec<GpuPyramid<R>>,
    tracker: GpuPatchTracker<P, R>,
    patches: GpuPatchSources<P, R>,
    one_wait: Option<onewait::OneWait<P, R>>,
    speculative: SpeculativeSlot,
    frame_mode: FrameMode,
    guard: Option<submission::FrameBatch>,
    launches: submission::LaunchList,
}

impl<P: Pattern, R: Runtime> Drop for GpuStages<P, R> {
    fn drop(&mut self) {
        self.abort_speculation();
    }
}

impl<P: Pattern, R: Runtime> GpuStages<P, R> {
    pub(super) fn new(
        client: ComputeClient<R>,
        tracker: GpuPatchTracker<P, R>,
        launches: submission::LaunchList,
    ) -> Result<Self, FrontendError> {
        // CubeCL's server thread hosts `execute_exclusive` frame dispatches; tune it once
        // on the same big-core/uclamp policy as other SLAM workers.
        let _ = kornia_staging_gpu::transfer::execute_exclusive::<_, _, FrontendError>(
            &client,
            "worker thread tuning",
            || {
                crate::sched::tune_worker_thread();
                Ok(())
            },
        );
        let patches = tracker.make_patches()?;
        Ok(Self {
            current: GpuFrame::new(client.clone(), &launches)?,
            client,
            tracker,
            patches,
            previous: Vec::new(),
            next: None,
            one_wait: None,
            speculative: SpeculativeSlot::idle(),
            frame_mode: FrameMode::Fresh,
            guard: None,
            launches,
        })
    }

    pub(crate) fn queue_lookahead(
        &mut self,
        t_ns: i64,
        images: &mut PackedImages,
        selects: &[Option<CellSelect>],
    ) -> Result<(), VioError> {
        let next = match &mut self.next {
            Some(next) => next,
            slot => slot.insert(kornia_staging_gpu::transfer::execute_exclusive(
                &self.client,
                "lookahead construction",
                || GpuFrame::new(self.client.clone(), &self.launches),
            )?),
        };
        std::mem::swap(&mut next.images, images);
        next.selects.clear();
        next.selects.extend_from_slice(selects);
        next.input = Some(FrameInput::Queued(t_ns));
        Ok(())
    }

    // Join outside the CubeCL server and never from the overlap worker itself
    // (receiving on a job queued behind the caller on a 1-thread pool would deadlock).
    fn join_submission(&mut self) {
        debug_assert!(
            std::thread::current().name() != Some(crate::pipeline::OVERLAP_THREAD_NAME),
            "join_submission must not run on the overlap worker thread"
        );
        if let SpeculativeRead::Submitting(rx) =
            std::mem::replace(self.speculative.get_mut(), SpeculativeRead::Idle)
        {
            match rx.recv().unwrap_or_else(|_| {
                Err(GpuError::DeviceReadFailed {
                    what: "KLT submission",
                }
                .into())
            }) {
                Ok(seed) => *self.speculative.get_mut() = SpeculativeRead::Ready(seed),
                Err(error) => {
                    self.tracker.discard();
                    self.current.input = None;
                    log::warn!("discarding failed GPU submission: {error}");
                }
            }
        }
    }

    fn abort_speculation(&mut self) {
        self.join_submission();
        self.cancel_read();
        self.frame_mode = FrameMode::Fresh;
    }

    #[cfg(feature = "gpu-wgpu")]
    pub(crate) fn validate_prediction(
        &mut self,
        depth: f32,
        prediction: &crate::frontend::flow::PosePrediction,
        temporal_matches: impl FnOnce() -> bool,
    ) {
        self.join_submission();
        // Identical poses and depth reproduce every projected seed. Even
        // tiny depth changes can flip stereo recovery, so always reject them.
        if let SpeculativeRead::Ready(seed) = self.speculative.get_mut()
            && (seed.depth != depth || (seed.prediction != *prediction && !temporal_matches()))
        {
            self.cancel_read();
        }
    }

    pub(crate) fn presubmit(
        &mut self,
        context: StereoContext<'_>,
        prediction: crate::frontend::flow::PosePrediction,
        worker: &rayon::ThreadPool,
        selects: &[Option<CellSelect>],
        inputs: &[TrackInput],
        slots: &mut [usize],
    ) -> Result<(), FrontendError> {
        self.abort_speculation();
        let depth = context.depth;
        if !matches!(self.current.input, Some(FrameInput::Ready(_)))
            || !self.prepare_one_wait(context, selects)?
        {
            return Ok(());
        }
        let guard = self.launches.begin()?;
        self.submit_tracks(inputs, slots)?;
        let Some(state) = self
            .one_wait
            .as_ref()
            .filter(|s| matches!(s.phase, onewait::Phase::Submitted))
        else {
            self.tracker.discard();
            return Ok(());
        };
        let mut reads = vec![state.io.clone()];
        // Keep the selection staged until validation so a masked retry can reuse its keys.
        if let Some(keys) = self.current.detector.scanner_mut().inner.staged_handles() {
            reads.extend_from_slice(keys);
        }
        let read = self.tracker.prepare_read(reads, guard)?;
        let (tx, rx) = std::sync::mpsc::channel();
        let client = self.client.clone();
        worker.spawn(move || {
            let result =
                kornia_staging_gpu::transfer::execute_exclusive(&client, "KLT submission", read);
            let _ = tx.send(result.map(|read| PreSubmitted {
                read,
                depth,
                prediction,
            }));
        });
        *self.speculative.get_mut() = SpeculativeRead::Submitting(rx);
        Ok(())
    }

    fn cancel_read(&mut self) {
        if self.speculative.take_ready().is_some() {
            self.tracker.discard();
        }
    }

    pub(crate) fn discard_lookahead(&mut self) {
        self.abort_speculation();
        self.current.input = None;
        if let Some(next) = &mut self.next {
            next.input = None;
        }
    }

    /// Reuse the already-packed lookahead buffer in O(1) when incoming views match it.
    pub(crate) fn ready_lookahead_if_matches(
        &self,
        t_ns: i64,
        views: &[crate::ImageView<'_>],
        half: bool,
    ) -> Option<PackedImages> {
        if self.current.input == Some(FrameInput::Ready(t_ns))
            && self.current.images.matches_views(views, half)
        {
            Some(self.current.images.clone_packed())
        } else {
            None
        }
    }

    pub(crate) fn promote_lookahead(&mut self) -> Result<(), FrontendError> {
        Self::submit_lookahead(
            &mut self.next,
            self.tracker.num_levels() - 1,
            &self.client,
            &self.launches,
        )?;
        self.activate_next();
        Ok(())
    }

    fn activate_next(&mut self) {
        // Keep the completed hint in current while the next call queues its successor.
        if let Some(next) = &mut self.next
            && matches!(next.input, Some(FrameInput::Ready(_)))
        {
            std::mem::swap(&mut self.current, next);
        }
    }

    fn submit_lookahead(
        next: &mut Option<GpuFrame<R>>,
        levels: usize,
        client: &ComputeClient<R>,
        launches: &submission::LaunchList,
    ) -> Result<(), FrontendError> {
        let Some(next) = next else {
            return Ok(());
        };
        let Some(FrameInput::Queued(t_ns)) = next.input else {
            return Ok(());
        };
        next.input = None;
        // Move the owned input aside while building through the same frame method.
        let images = std::mem::take(&mut next.images);
        let outcome = next.build(FrameImages::Packed(&images), levels);
        next.images = images;
        outcome?;
        next.detector
            .scanner_mut()
            .submit_cells(FrameImages::Packed(&next.images), &next.selects)?;
        launches.flush(client)?;
        guarded(
            GpuError::DeviceLost {
                what: "lookahead submission",
            },
            || {
                client.flush().map_err(|e| {
                    FrontendError::from(submission::read_failed("lookahead submission", &e))
                })
            },
        )?;
        next.input = Some(FrameInput::Ready(t_ns));
        Ok(())
    }

    fn submit_tracks(
        &mut self,
        inputs: &[TrackInput],
        slots: &mut [usize],
    ) -> Result<(), FrontendError> {
        self.tracker.submit_batch(
            &self.previous,
            &self.current.pyramids,
            TrackPhase::Temporal(inputs),
            &mut self.patches,
            slots,
        )?;
        self.submit_stereo()
    }

    fn collect(
        &mut self,
        timings: &mut FlowTimings,
        overlap_lookahead: bool,
    ) -> Result<(), FrontendError> {
        let stereo = self
            .one_wait
            .as_ref()
            .filter(|s| matches!(s.phase, onewait::Phase::Submitted));
        let stereo_read = stereo.is_some();
        let mut staged = self.current.detector.scanner_mut().inner.take_staged();
        let levels = self.tracker.num_levels() - 1;
        let mut bytes = if let Some(pending) = self.speculative.take_ready() {
            Self::submit_lookahead(&mut self.next, levels, &self.client, &self.launches)?;
            self.tracker.finish_read(pending.read)?
        } else {
            // A presubmitted read already includes stereo and the cell keys.
            let mut reads = Vec::new();
            if let Some(state) = stereo {
                reads.push(state.io.clone());
            }
            if let Some(selection) = &mut staged {
                reads.extend(selection.take_handles());
            }
            self.tracker.collect_with(reads, || {
                if stereo_read || overlap_lookahead {
                    Self::submit_lookahead(&mut self.next, levels, &self.client, &self.launches)
                        .map_err(|error| {
                            log::warn!("lookahead preparation failed: {error}");
                            GpuError::DeviceLost {
                                what: "lookahead preparation",
                            }
                        })?;
                }
                Ok(())
            })?
        };
        let outputs = usize::from(stereo_read);
        if let Some(selection) = staged.filter(|_| bytes.len() >= outputs) {
            self.current
                .detector
                .scanner_mut()
                .inner
                .deliver(selection, bytes.split_off(outputs))?;
        }
        if stereo_read && bytes.len() == outputs {
            timings.gpu_one_wait = true;
            if let Some(state) = &mut self.one_wait
                && let Some(bytes) = bytes.pop()
            {
                state.phase = onewait::Phase::Ready(bytes);
            }
        }
        Ok(())
    }
}

impl<P: Pattern, R: Runtime> FrameStages for GpuStages<P, R> {
    type Tracker = GpuPatchTracker<P, R>;
    type Scanner = GpuCornerScan<R>;
    fn tracker(&self) -> &Self::Tracker {
        &self.tracker
    }
    fn tracker_mut(&mut self) -> &mut Self::Tracker {
        &mut self.tracker
    }
    fn detector(&mut self) -> &mut DetectorScratch<Self::Scanner> {
        &mut self.current.detector
    }
    fn side_detectors(&self, _cameras: usize) -> Option<Vec<DetectorScratch<Self::Scanner>>> {
        None
    }
    fn executor(&self) -> Option<impl crate::frontend::stages::FrameExecutor + use<P, R>> {
        Some(submission::FrameExecutor {
            client: self.client.clone(),
        })
    }
    fn prepare(
        &mut self,
        t_ns: i64,
        images: FrameImages<'_>,
        levels: usize,
        _pool: &WorkPool,
        timings: &mut FlowTimings,
    ) -> Result<(), FrontendError> {
        self.guard = Some(self.launches.begin()?);
        let mark = std::time::Instant::now();
        self.frame_mode = FrameMode::Fresh;
        // A hint is reusable only for the exact retained byte input.
        if self.current.input == Some(FrameInput::Ready(t_ns))
            && matches!(images, FrameImages::Packed(images) if self.current.images.same_pixels(images))
        {
            timings.gpu_lookahead = true;
        } else {
            self.cancel_read();
            self.current.input = None;
            if let Err(error) = self.current.build(images, levels) {
                self.guard.take();
                return Err(error);
            }
        }
        timings.pyramid_ns = duration_ns(mark);
        Ok(())
    }
    fn prepare_detection(
        &mut self,
        images: FrameImages<'_>,
        selects: &[Option<CellSelect>],
        context: StereoContext<'_>,
        timings: &mut FlowTimings,
    ) -> Result<(), FrontendError> {
        // Decide once per frame whether the presubmitted KLT+stereo batch is usable.
        if self.speculative.is_ready() && context.eligible && selects == self.current.selects {
            self.current.input = None;
            self.frame_mode = FrameMode::Presubmitted;
            timings.gpu_presubmitted = true;
            return Ok(());
        }
        self.frame_mode = FrameMode::Fresh;
        self.cancel_read();
        let one_wait = self.prepare_one_wait(context, selects)?;
        let mark = std::time::Instant::now();
        self.current.selects.clear();
        self.current
            .selects
            .extend(selects.iter().enumerate().map(|(camera, select)| {
                if one_wait || camera == 0 {
                    *select
                } else {
                    None
                }
            }));
        if self.current.input.take().is_none() {
            self.current
                .detector
                .scanner_mut()
                .submit_cells(images, &self.current.selects)?;
        }
        timings.detect_ns += duration_ns(mark);
        Ok(())
    }
    fn temporal(
        &mut self,
        inputs: &[TrackInput],
        slots: &mut [usize],
        timings: &mut FlowTimings,
    ) -> Result<(), FrontendError> {
        if self.frame_mode != FrameMode::Presubmitted {
            self.submit_tracks(inputs, slots)?;
        }
        self.collect(timings, false)
    }
    fn stereo_ready(&self) -> bool {
        self.one_wait
            .as_ref()
            .is_some_and(|state| matches!(state.phase, onewait::Phase::Ready(_)))
    }
    fn stereo(
        &mut self,
        phase: TrackPhase<'_>,
        slots: &mut [usize],
        images: FrameImages<'_>,
        selects: &[Option<CellSelect>],
        nonoverlap: bool,
        timings: &mut FlowTimings,
    ) -> Result<(), FrontendError> {
        let mark = std::time::Instant::now();
        if self.take_stereo(phase, slots)? {
            timings.stereo_ns += duration_ns(mark);
            return Ok(());
        }
        if !slots.is_empty() {
            self.tracker.submit_batch(
                &self.current.pyramids,
                &self.current.pyramids,
                phase,
                &mut self.patches,
                slots,
            )?;
        }
        timings.stereo_ns += duration_ns(mark);
        if !slots.is_empty() && nonoverlap {
            let mark = std::time::Instant::now();
            self.current.selects.copy_from_slice(selects);
            self.current.selects[0] = None;
            // The primary-camera pass is complete; unused results must not block side cameras.
            self.current.detector.scanner_mut().inner.abort_selection();
            self.current
                .detector
                .scanner_mut()
                .submit_cells(images, &self.current.selects)?;
            timings.detect_ns += duration_ns(mark);
        }
        let mark = std::time::Instant::now();
        if !slots.is_empty() {
            self.collect(timings, true)?;
        }
        timings.stereo_ns += duration_ns(mark);
        let mark = std::time::Instant::now();
        self.current.detector.scanner_mut().take_cells()?;
        timings.detect_ns += duration_ns(mark);
        Ok(())
    }
    fn finish(&mut self) -> Result<(), FrontendError> {
        self.frame_mode = FrameMode::Fresh;
        if let Some(guard) = self.guard.take() {
            guard.finish(&self.client)?;
        }
        Self::submit_lookahead(
            &mut self.next,
            self.tracker.num_levels() - 1,
            &self.client,
            &self.launches,
        )?;
        std::mem::swap(&mut self.previous, &mut self.current.pyramids);
        self.activate_next();
        Ok(())
    }
    fn discard(&mut self) {
        self.abort_speculation();
        self.guard.take();
        self.tracker.discard();
        if let Some(state) = &mut self.one_wait {
            state.phase = onewait::Phase::Off;
        }
    }
}

impl<P: Pattern, R: Runtime> std::fmt::Debug for GpuStages<P, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuStages")
            .field("tracker", &self.tracker)
            .finish_non_exhaustive()
    }
}

#[cfg(all(test, feature = "gpu-wgpu"))]
#[test]
#[ignore = "requires a GPU; run explicitly on the validation host"]
#[allow(clippy::unwrap_used)]
fn rebuilding_a_frame_discards_unused_detector_results() {
    use kornia_image::{Image, ImageSize};
    use kornia_staging_imgproc::features::CellGrid;

    let client = kornia_staging_gpu::runtime::gpu_client().unwrap();
    let launches = submission::LaunchList::default();
    let mut frame = GpuFrame::new(client, &launches).unwrap();
    let images = [Image::from_size_val(
        ImageSize {
            width: 64,
            height: 64,
        },
        0u16,
    )
    .unwrap()];
    let selects = [Some(CellSelect {
        grid: CellGrid::new(64, 64, 16).unwrap(),
        threshold: 5,
        safe_radius: 0.0,
    })];
    for _ in 0..2 {
        frame.build(FrameImages::Dense(&images), 3).unwrap();
        frame
            .detector
            .scanner_mut()
            .submit_cells(FrameImages::Dense(&images), &selects)
            .unwrap();
        frame.detector.scanner_mut().take_cells().unwrap();
        // A full occupancy grid can leave these results unused until this frame slot is rebuilt.
    }
}
