//! Initialize landmarks from unconnected observations in the window.

use kornia_staging_algebra::Scalar;
use super::{EstimatorError, FlowObservations, SqrtKeypointVio, cast_pixel};
use crate::camera::SlamCamera;
use kornia_staging_3d::pose::triangulate_bearing as triangulate;
use crate::landmark::{Landmark, StereographicParam};
use crate::lie::{Se3};
use crate::types::{KeypointId, LandmarkId, TimeCamId};
use nalgebra::{Vector2, Vector3, Vector4};
use std::collections::{BTreeMap, BTreeSet};

impl<S: Scalar> SqrtKeypointVio<S> {
    /// Triangulate unconnected observations into landmarks hosted by this frameset.
    ///
    /// Gather all observations of each id in the live window and try second views
    /// in `TimeCamId` order. Unproject both pixels, form
    /// `T_0_1 = T_i_c[host]⁻¹ · T_i0_i1 · T_i_c[other]`, reject short baselines,
    /// and accept finite DLT results only when `0 < inv_dist < 3`.
    /// On acceptance, file all gathered observations, not just the successful pair.
    /// Each camera may host landmarks.
    ///
    /// All camera ids have been validated against the rig. Host pose and calibration
    /// stay constant throughout the loop, so their inverses are computed once.
    pub(super) fn triangulate_unconnected(
        &mut self,
        frame: &FlowObservations,
        unconnected_obs: &[BTreeSet<KeypointId>],
    ) -> Result<usize, EstimatorError> {
        self.triangulate(frame, unconnected_obs, None)
    }

    /// Count first-frame stereo landmarks before creating any window state.
    /// Use the same pair ordering and arithmetic as committed triangulation.
    pub(super) fn count_initial_landmarks(
        &mut self,
        frame: &FlowObservations,
        pose: Se3<S>,
    ) -> Result<usize, EstimatorError> {
        let unconnected: Vec<_> = frame
            .cameras
            .iter()
            .map(|pixels| pixels.keys().copied().collect())
            .collect();
        self.triangulate(frame, &unconnected, Some(pose))
    }

    fn triangulate(
        &mut self,
        frame: &FlowObservations,
        unconnected_obs: &[BTreeSet<KeypointId>],
        initial_pose: Option<Se3<S>>,
    ) -> Result<usize, EstimatorError> {
        debug_assert_eq!(unconnected_obs.len(), self.ba.calib.t_i_c.len());
        let mut initial_ids = BTreeSet::new();
        // the squared threshold is formed in `double` and cast, so the
        // `f32` instantiation compares against `(float)(0.05 * 0.05)`.
        let min_triang_distance2: S = S::from_literal(
            self.config.vio_min_triangulation_dist * self.config.vio_min_triangulation_dist,
        );
        let mut num_points_added: usize = 0;
        // 's `T_i0_inv`: the host is this frameset, for every landmark
        // and every pair.
        let host_pose = match initial_pose {
            Some(pose) => pose,
            None => *self.ba.get_pose_state_with_lin(frame.t_ns)?.pose(),
        };
        let t_i0_inv = host_pose.inverse();
        let num_cams = self.ba.calib.t_i_c.len();

        // Collect the live flow frames once (already in ascending `FrameId` order) along with
        // their body-to-host relative pose `t_i0_i1` so per-observation triangulation avoids
        // repeated `BTreeMap` lookups and `Se3` multiplies.
        let flow_frames: Vec<(&FlowObservations, Option<Se3<S>>)> = self
            .prev_opt_flow_res
            .values()
            .map(|other| &**other)
            .chain(initial_pose.map(|_| frame))
            .map(|other| {
                let rel = match initial_pose {
                    Some(pose) => Some(t_i0_inv * pose),
                    None => self
                        .ba
                        .get_pose_state_with_lin(other.t_ns)
                        .ok()
                        .map(|s| t_i0_inv * *s.pose()),
                };
                (other, rel)
            })
            .collect();
        let mut kp_obs: Vec<(TimeCamId, usize, Vector2<S>)> = Vec::with_capacity(flow_frames.len() * num_cams);
        let mut t_0_1_cache: Vec<Option<(Se3<S>, bool)>> = Vec::with_capacity(flow_frames.len() * num_cams);

        for (cam_id, ids) in unconnected_obs.iter().enumerate() {
            let tcidl: TimeCamId = TimeCamId::new(frame.t_ns, cam_id);
            let host_keypoints: &BTreeMap<KeypointId, Vector2<f32>> = &frame.cameras[cam_id];
            let cam0: SlamCamera<S> = self.ba.cameras()[cam_id];
            let t_i_c0_inv: Se3<S> = self.ba.calib.t_i_c[cam_id].inverse();
            t_0_1_cache.clear();
            for &(_, rel_body) in &flow_frames {
                for c1 in 0..num_cams {
                    t_0_1_cache.push(rel_body.map(|t_i0_i1| {
                        let t_0_1: Se3<S> = t_i_c0_inv * t_i0_i1 * self.ba.calib.t_i_c[c1];
                        let t: Vector3<S> = t_0_1.translation;
                        let baseline2: S = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
                        (t_0_1, baseline2 >= min_triang_distance2)
                    }));
                }
            }
            for kpt_id in ids {
                let lm_id: LandmarkId = LandmarkId::from(*kpt_id);
                // another camera of this frameset may have hosted it
                // already.
                if self.ba.lmdb.landmark_exists(lm_id) || initial_ids.contains(&lm_id) {
                    continue;
                }
                // 's `.at(lm_id)`: `measure` took this id out of
                // `host_keypoints` itself, so a miss is an invariant break, not
                // a landmark to skip (D32).
                let Some(p0_pixel) = host_keypoints.get(kpt_id) else {
                    return Err(EstimatorError::UnconnectedKeypointMissing {
                        cam_id,
                        kpt_id: *kpt_id,
                    });
                };
                let p0: Vector2<S> = cast_pixel::<S>(p0_pixel);
                let mut p0_3d: Vector4<S> = Vector4::zeros();
                if !cam0.unproject(&p0, &mut p0_3d) {
                    continue;
                }
                let p0_bearing = Vector3::new(p0_3d[0], p0_3d[1], p0_3d[2]);

                // Visit every image of this id in the live window in exact `TimeCamId` order.
                kp_obs.clear();
                for (f_idx, &(other, _)) in flow_frames.iter().enumerate() {
                    for (other_cam, keypoints) in other.cameras.iter().enumerate() {
                        if let Some(pixel) = keypoints.get(kpt_id) {
                            kp_obs.push((
                                TimeCamId::new(other.t_ns, other_cam),
                                f_idx * num_cams + other_cam,
                                cast_pixel::<S>(pixel),
                            ));
                        }
                    }
                }

                let mut accepted: Option<Landmark<S>> = None;
                for &(tcido, cache_idx, ref p1) in &kp_obs {
                    let t_0_1: Se3<S> = match t_0_1_cache[cache_idx] {
                        Some((_, false)) => continue,
                        Some((t_0_1, true)) => t_0_1,
                        None => {
                            let mut p1_3d: Vector4<S> = Vector4::zeros();
                            let cam1: SlamCamera<S> = self.ba.cameras()[tcido.cam_id];
                            if !cam1.unproject(p1, &mut p1_3d) {
                                continue;
                            }
                            let other_pose = *self.ba.get_pose_state_with_lin(tcido.frame_id)?.pose();
                            let t_0_1: Se3<S> =
                                t_i_c0_inv * (t_i0_inv * other_pose) * self.ba.calib.t_i_c[tcido.cam_id];
                            let t: Vector3<S> = t_0_1.translation;
                            if t[0] * t[0] + t[1] * t[1] + t[2] * t[2] < min_triang_distance2 {
                                continue;
                            }
                            t_0_1
                        }
                    };

                    let mut p1_3d: Vector4<S> = Vector4::zeros();
                    let cam1: SlamCamera<S> = self.ba.cameras()[tcido.cam_id];
                    if !cam1.unproject(p1, &mut p1_3d) {
                        continue;
                    }

                    // A refused DLT skips this observation pair.
                    let Some(triangulated): Option<Vector4<S>> = triangulate(
                        &p0_bearing,
                        &Vector3::new(p1_3d[0], p1_3d[1], p1_3d[2]),
                        &t_0_1,
                    ) else {
                        continue;
                    };
                    let finite: bool = triangulated.iter().all(|v| v.is_finite());
                    // What decides this gate is the triangulated value's own
                    // reduction order (D47), not the comparison.
                    let inv_dist: S = triangulated[3];
                    // `3.0` is a `double` literal, so the `f32` instantiation
                    // promotes and compares in `double`.
                    if finite && inv_dist > S::zero() && inv_dist.to_f64() < 3.0 {
                        accepted = Some(Landmark::new(
                            lm_id,
                            tcidl,
                            StereographicParam::project(&triangulated),
                            inv_dist,
                        ));
                        break;
                    }
                }

                if let Some(landmark) = accepted {
                    num_points_added += 1;
                    if initial_pose.is_some() {
                        if num_points_added >= super::MIN_LANDMARK_SUPPORT {
                            return Ok(num_points_added);
                        }
                        initial_ids.insert(lm_id);
                        continue;
                    }
                    self.ba.lmdb.add_landmark(lm_id, &landmark);
                    for &(tcido, _, pixel) in &kp_obs {
                        self.ba.lmdb.add_observation(tcido, lm_id, pixel)?;
                    }
                }
            }
        }
        Ok(num_points_added)
    }
}
