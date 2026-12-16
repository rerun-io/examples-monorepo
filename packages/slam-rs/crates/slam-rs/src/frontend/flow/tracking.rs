//! Tracking pass submission, collection, and camera geometry.

use super::{FrameToFrameOpticalFlow, NO_RESPONSE, PosePrediction};
use crate::camera::RigCamera;
use crate::config::MatchingGuessType;
use crate::frontend::stages::FrameStages;
use crate::lie::{Se3, So3};
use kornia_staging_imgproc::optical_flow::patch_se2::AffineCompact2f;
use kornia_staging_slam::tracking::optical_flow::{PatchTracker, TrackInput};
use nalgebra::{Matrix4, Vector2, Vector3, Vector4};

/// The guess for a keypoint that cannot be tracked into a camera (its
/// projection is invalid, or the pair has no epipolar geometry): far off every
/// image, so the tracker never finds it.
const UNTRACKABLE: [f32; 2] = [-1.0e6; 2];

fn temporal_transform(
    prediction: &PosePrediction,
    t_i_c_prev: Se3<f32>,
    t_i_c_curr: Se3<f32>,
) -> Se3<f32> {
    let previous = prediction.t_w_i_previous * t_i_c_prev;
    let current = prediction.t_w_i_current * t_i_c_curr;
    (previous.inverse() * current).inverse()
}

#[cfg(feature = "gpu-wgpu")]
impl<P: crate::frontend::patterns::ConfiguredPattern>
    FrameToFrameOpticalFlow<P, crate::gpu::GpuStages<P, kornia_staging_gpu::GpuRuntime>>
{
    pub(crate) fn validate_prediction(&mut self, prediction: &PosePrediction) {
        // If poses changed, validate each projected seed. A motion norm
        // cannot bound projection error near a fisheye image boundary.
        let passes = &self.passes;
        let cameras = &self.cameras;
        let calib = &self.calib;
        let prev_t_i_c = &self.prev_t_i_c;
        let curr_t_i_c = &self.curr_t_i_c;
        let rays = &self.hint_rays;
        let depth = self.depth_guess;
        self.stages.validate_prediction(depth, prediction, || {
            passes.iter().enumerate().all(|(camera, pass)| {
                let t_prev = prev_t_i_c.as_ref().map_or(calib.t_i_c[camera], |v| v[camera]);
                let t_curr = curr_t_i_c.as_ref().map_or(calib.t_i_c[camera], |v| v[camera]);
                let pose_inv = temporal_transform(prediction, t_prev, t_curr);
                (0..pass.positions.len()).all(|i| {
                    let expected =
                        temporal_seed(&cameras[camera], rays[camera][i], depth, &pose_inv);
                    pass.guesses.translation(i) == expected
                })
            })
        });
    }

    pub(crate) fn prepare_lookahead(&mut self) {
        use crate::frontend::stages::FrameExecutor;
        if let Some(executor) = self.stages.executor()
            && let Err(error) = executor.run(|| self.stages.promote_lookahead())
        {
            self.discard_lookahead();
            log::warn!("discarding GPU lookahead: {error}");
        }
        // Side detection appended camera-overlap masks. The caller has
        // checked that the next temporal pass has no external masks.
        for mask in &mut self.masks {
            mask.masks.clear();
        }
        if !self.stereo_eligible() {
            return;
        }
        // Undistortion depends only on the source frame. Do it while the
        // estimator computes the new depth and IMU state, once for both the
        // speculative projection and its validation.
        self.hint_rays.resize_with(self.passes.len(), Vec::new);
        for (camera, pass) in self.passes.iter_mut().enumerate() {
            let rays = &mut self.hint_rays[camera];
            rays.clear();
            pass.ids.clear();
            pass.positions.clear();
            let source = &self.frame.cameras[camera];
            pass.guesses.clone_from(&source.transforms);
            for (i, id) in source.ids.iter().enumerate() {
                let position = source.transforms.translation(i);
                pass.ids.push(id.0);
                pass.positions.push(position);
                let mut ray = Vector4::zeros();
                rays.push(
                    self.cameras[camera]
                        .model
                        .unproject(&Vector2::from(position), &mut ray)
                        .then_some(ray),
                );
            }
        }
    }

    pub(crate) fn presubmit(&mut self, prediction: &PosePrediction, worker: &rayon::ThreadPool) {
        use crate::frontend::stages::FrameExecutor;
        if !self.stereo_eligible() {
            return;
        }
        let Some(executor) = self.stages.executor() else {
            return;
        };
        let outcome = executor.run(|| {
            for (camera, pass) in self.passes.iter_mut().enumerate() {
                let t_prev = self
                    .prev_t_i_c
                    .as_ref()
                    .map_or(self.calib.t_i_c[camera], |v| v[camera]);
                let t_curr = self
                    .curr_t_i_c
                    .as_ref()
                    .map_or(self.calib.t_i_c[camera], |v| v[camera]);
                let pose_inv = temporal_transform(prediction, t_prev, t_curr);
                for (i, ray) in self.hint_rays[camera].iter().enumerate() {
                    let mut guess = pass.guesses.get(i);
                    guess.translation =
                        temporal_seed(&self.cameras[camera], *ray, self.depth_guess, &pose_inv);
                    pass.guesses.set(i, &guess);
                }
            }
            self.stages.presubmit(
                crate::frontend::stages::StereoContext {
                    cameras: &self.cameras,
                    calib: &self.calib,
                    config: &self.config,
                    depth: self.depth_guess,
                    last_detect_count: self.last_detect_count,
                    eligible: true,
                },
                *prediction,
                worker,
                &self.cell_selects,
                &self.passes,
                &mut self.result_slots,
            )
        });
        if let Err(error) = outcome {
            self.stages.discard();
            self.discard_lookahead();
            log::warn!("discarding GPU hint: {error}");
        }
    }
}

impl<
    P: crate::frontend::patterns::ConfiguredPattern,
    F: FrameStages<Tracker: PatchTracker<Pattern = P>>,
> FrameToFrameOpticalFlow<P, F>
{
    /// Mask and predict every camera's inputs independently, then submit them
    /// together. `None` selects camera-zero stereo matches of new detections.
    pub(super) fn prepare_tracks(&mut self, prediction: Option<&PosePrediction>) {
        if prediction.is_some() && self.timings.gpu_presubmitted {
            return;
        }
        self.build_tracks(prediction);
    }

    fn build_tracks(&mut self, prediction: Option<&PosePrediction>) {
        let Self {
            passes,
            matching_guesses,
            config,
            cameras,
            calib,
            frame,
            new_cam0,
            masks,
            depth_guess,
            host_pool,
            matched,
            stages,
            ..
        } = self;
        let predict = |camera: usize,
                       source_camera: usize,
                       position: Vector2<f32>,
                       transform: AffineCompact2f,
                       pose_inv: &Se3<f32>,
                       use_depth: bool| {
            let translation = if use_depth {
                let (valid, pixel) = project_between_cams_inv(
                    cameras,
                    &position,
                    *depth_guess,
                    pose_inv,
                    source_camera,
                    camera,
                );
                if valid {
                    pixel
                } else {
                    Vector2::from(UNTRACKABLE)
                }
            } else {
                position
            };
            AffineCompact2f {
                linear: transform.linear,
                translation: translation.into(),
            }
        };
        if let Some(prediction) = prediction {
            let prev_t_i_c = &self.prev_t_i_c;
            let curr_t_i_c = &self.curr_t_i_c;
            let prepare = |(camera, pass): (usize, &mut TrackInput)| {
                let t_prev = prev_t_i_c.as_ref().map_or(calib.t_i_c[camera], |v| v[camera]);
                let t_curr = curr_t_i_c.as_ref().map_or(calib.t_i_c[camera], |v| v[camera]);
                let pose_inv = temporal_transform(prediction, t_prev, t_curr);
                pass.ids.clear();
                pass.positions.clear();
                pass.guesses.clear();
                for (index, id) in frame.cameras[camera].ids.iter().enumerate() {
                    let transform = frame.cameras[camera].transforms.get(index);
                    let position = Vector2::from(transform.translation);
                    if masks[camera].in_bounds(position.x, position.y) {
                        continue;
                    }
                    pass.ids.push(id.0);
                    pass.positions.push(position);
                    pass.guesses.push(&predict(
                        camera, camera, position, transform, &pose_inv, true,
                    ));
                }
            };
            if host_pool
                .install(|| {
                    use rayon::prelude::*;
                    passes.par_iter_mut().enumerate().for_each(prepare);
                })
                .is_none()
            {
                passes.iter_mut().enumerate().for_each(prepare);
            }
        } else {
            // Mask camera zero once. Every destination borrows these same slots.
            // With no camera matched nothing is offered for matching at all.
            let source = &mut passes[0];
            source.ids.clear();
            source.positions.clear();
            source.guesses.clear();
            let offered: usize = if matched.iter().any(|&matched| matched) {
                new_cam0.ids.len()
            } else {
                0
            };
            for (index, id) in new_cam0.ids.iter().enumerate().take(offered) {
                let transform = new_cam0.transforms.get(index);
                let position = Vector2::from(transform.translation);
                if masks[0].in_bounds(position.x, position.y) {
                    continue;
                }
                source.ids.push(id.0);
                source.positions.push(position);
                source.guesses.push(&transform);
            }
            if stages.stereo_ready() {
                // One-wait device stereo already computed and downloaded the matches;
                // `take_stereo` only validates guess vector lengths, never their coordinates.
                for guesses in matching_guesses.iter_mut() {
                    guesses.clone_from(&source.guesses);
                }
                return;
            }
            let use_depth = config.optical_flow_matching_guess_type != MatchingGuessType::SamePixel;
            let prepare = |(lane, guesses): (
                usize,
                &mut kornia_staging_imgproc::optical_flow::patch_tracker::FlowTransforms,
            )| {
                let camera = lane + 1;
                let pose_inv = (calib.t_i_c[0].inverse() * calib.t_i_c[camera]).inverse();
                guesses.clear();
                // A camera that is not matched (a shared centre) gets the
                // untrackable guess for every keypoint.
                if !matched[camera] {
                    for index in 0..source.ids.len() {
                        guesses.push(&AffineCompact2f {
                            linear: source.guesses.get(index).linear,
                            translation: UNTRACKABLE,
                        });
                    }
                    return;
                }
                for index in 0..source.ids.len() {
                    guesses.push(&predict(
                        camera,
                        0,
                        Vector2::from(source.positions.get(index)),
                        source.guesses.get(index),
                        &pose_inv,
                        use_depth,
                    ));
                }
            };
            if host_pool
                .install(|| {
                    use rayon::prelude::*;
                    matching_guesses
                        .par_iter_mut()
                        .enumerate()
                        .for_each(prepare);
                })
                .is_none()
            {
                matching_guesses.iter_mut().enumerate().for_each(prepare);
            }
        }
    }

    /// The tail of `trackPoints` for one camera, once its lane has arrived.
    pub(super) fn finish_camera(&mut self, camera: usize) {
        self.finish_track_points(camera, camera);
        self.frame.cameras[camera].clear();
        let kill: Option<&super::TrackKillMask> = self.track_kill_masks[camera].as_deref();
        for (slot, id) in self.tracked_ids.iter().enumerate() {
            if let Some(kill) = kill {
                let position: Vector2<f32> = self.tracked.get(slot).translation.into();
                if kill.kills(position.x, position.y) {
                    continue;
                }
            }
            // `keypoint_map_2.insert(result.begin(), result.end())`; the
            // cell counts are rebuilt afterwards by `updateCellCounts`.
            self.frame.cameras[camera].set(*id, &self.tracked.get(slot), NO_RESPONSE);
        }
    }

    /// The reading half of `trackPoints`: `masks2` over one collected lane,
    /// leaving the survivors in `tracked_ids` and `tracked`.
    pub(super) fn finish_track_points(&mut self, source: usize, lane: usize) {
        self.tracked_ids.clear();
        self.tracked.clear();
        let pass = &self.passes[source];
        let cam2 = lane;
        let result = self.stages.tracker().result(self.result_slots[lane]);
        for slot in result.tracked() {
            let slot: usize = *slot as usize;
            let transform: AffineCompact2f = result.transform(slot);
            // `if (masks2.inBounds(t2.x(), t2.y())) continue;`.
            if self.masks[cam2].in_bounds(transform.translation[0], transform.translation[1]) {
                continue;
            }
            self.tracked_ids
                .push(crate::types::KeypointId(pass.ids[slot]));
            self.tracked.push(&transform);
        }
    }
}

/// Below this baseline, metres, two camera centres count as one.
const MIN_EPIPOLAR_BASELINE_M: f64 = 1e-9;

/// `computeEssential`.
///
/// `E.topLeftCorner<3,3>() = hat(t.normalized()) * R`, computed in `double`
/// because that is what casts to before calling it, and
/// cast back to the estimator's scalar afterwards. Coincident centres have no
/// epipolar geometry, and normalizing their zero baseline would give a NaN
/// matrix that every match passes (`NaN > threshold` is false): `None`.
pub(super) fn compute_essential(t_0_1: &Se3<f64>) -> Option<Matrix4<f64>> {
    let translation: Vector3<f64> = t_0_1.translation;
    let baseline: f64 = translation.norm();
    if !baseline.is_finite() || baseline <= MIN_EPIPOLAR_BASELINE_M {
        return None;
    }
    let rotation = t_0_1.rotation.matrix();
    let mut essential: Matrix4<f64> = Matrix4::zeros();
    let normalized: Vector3<f64> = translation / baseline;
    essential
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(So3::hat(&normalized) * rotation));
    Some(essential)
}

/// `Ed.cast<Scalar>()`.
pub(super) fn cast_matrix4(matrix: &Matrix4<f64>) -> Matrix4<f32> {
    Matrix4::from_iterator(matrix.iter().map(|value| *value as f32))
}

/// Project between cameras, returning both validity and the written pixel.
/// Both tracking and overlap masking must check validity before using the pixel.
///
/// # Panics
/// If either camera index is outside the rig.
pub fn project_between_cams(
    cameras: &[RigCamera<f32>],
    ci_uv: &Vector2<f32>,
    ci_depth: f32,
    t_ci_cj: &Se3<f32>,
    i: usize,
    j: usize,
) -> (bool, Vector2<f32>) {
    let inverse: Se3<f32> = t_ci_cj.inverse();
    project_between_cams_inv(cameras, ci_uv, ci_depth, &inverse, i, j)
}

#[inline]
fn project_between_cams_inv(
    cameras: &[RigCamera<f32>],
    ci_uv: &Vector2<f32>,
    ci_depth: f32,
    t_cj_ci: &Se3<f32>,
    i: usize,
    j: usize,
) -> (bool, Vector2<f32>) {
    let mut ci_xyzw: Vector4<f32> = Vector4::zeros();
    let valid = cameras[i].model.unproject(ci_uv, &mut ci_xyzw);
    let (projected, pixel) = project_ray(&cameras[j], ci_xyzw, ci_depth, t_cj_ci);
    (valid && projected, pixel)
}

#[cfg(feature = "gpu-wgpu")]
fn temporal_seed(
    camera: &RigCamera<f32>,
    ray: Option<Vector4<f32>>,
    depth: f32,
    pose_inv: &Se3<f32>,
) -> [f32; 2] {
    let Some(ray) = ray else {
        return UNTRACKABLE;
    };
    let (valid, pixel) = project_ray(camera, ray, depth, pose_inv);
    if valid { pixel.into() } else { UNTRACKABLE }
}

fn project_ray(
    camera: &RigCamera<f32>,
    mut ci_xyzw: Vector4<f32>,
    ci_depth: f32,
    t_cj_ci: &Se3<f32>,
) -> (bool, Vector2<f32>) {
    ci_xyzw *= ci_depth;
    ci_xyzw.w = 1.0;

    // `T_ci_cj.inverse() * ci_xyzw`: Sophus rotates and translates the first
    // three components and carries the fourth through unchanged.
    let point: Vector3<f32> = *t_cj_ci * Vector3::new(ci_xyzw.x, ci_xyzw.y, ci_xyzw.z);
    let cj_xyzw: Vector4<f32> = Vector4::new(point.x, point.y, point.z, ci_xyzw.w);

    let mut cj_uv: Vector2<f32> = Vector2::zeros();
    let valid = camera.model.project_point(&cj_xyzw, &mut cj_uv, None);
    (valid, cj_uv)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::calib::Calibration;
    use crate::camera::SlamCamera;
    use crate::config::VioConfig;
    use crate::frontend::flow::FrontendOptions;
    use crate::types::KeypointId;
    use kornia_staging_3d::camera::{CameraModelKind, KannalaBrandt4};
    use kornia_staging_imgproc::optical_flow::patch_se2::Pattern51;
    use nalgebra::Matrix2;

    #[test]
    fn a_shared_centre_has_no_essential_matrix_and_a_baseline_has_a_finite_one() {
        assert!(compute_essential(&Se3::identity()).is_none());
        let turned: Se3<f64> = Se3::new(So3::exp(&Vector3::new(0.0, 3.0, 0.0)), Vector3::zeros());
        assert!(compute_essential(&turned).is_none());
        let stereo: Se3<f64> = Se3::new(So3::identity(), Vector3::new(0.1, 0.0, 0.0));
        let essential: Matrix4<f64> = compute_essential(&stereo).unwrap();
        assert!(essential.iter().all(|value| value.is_finite()));
        assert_eq!(essential[(1, 2)], -1.0);
    }

    #[test]
    fn tracking_rejects_kb4_guesses_without_changing_source_slots() {
        let calibration =
            Calibration::from_json_str(include_str!("../../../tests/fixtures/msdmg_calib.json"))
                .unwrap();
        let mut flow = FrameToFrameOpticalFlow::<Pattern51>::new(
            VioConfig::default(),
            &calibration,
            FrontendOptions::default(),
        )
        .unwrap();
        flow.cameras[0].model = SlamCamera {
            inner: CameraModelKind::Kb4(
                KannalaBrandt4::new([100.0, 100.0, 480.0, 480.0, -1.0, 0.0, 0.0, 0.0]).unwrap(),
            ),
        };
        for (id, x) in [(1, 480.0), (2, 800.0)] {
            flow.frame.cameras[0].set(
                KeypointId(id),
                &AffineCompact2f {
                    linear: Matrix2::identity().into(),
                    translation: Vector2::new(x, 480.0).into(),
                },
                NO_RESPONSE,
            );
        }
        flow.prepare_tracks(Some(&PosePrediction::default()));
        assert_eq!(flow.passes[0].ids, vec![1, 2]);
        assert_eq!(
            flow.passes[0].guesses.get(1).translation,
            super::UNTRACKABLE
        );
        assert_eq!(flow.passes[0].guesses.get(0).translation, [480.0, 480.0]);
    }
}
