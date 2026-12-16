//! Camera-to-IMU extrinsics resolved through Rerun's `re_tf` with latest-at semantics, for rigs with named
//! frames or articulated (temporal) transforms.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use re_chunk::{ComponentIdentifier, EntityPath, TimeInt, TimelineName};
use re_chunk_store::LatestAtQuery;
use re_entity_db::EntityDb;
use re_sdk_types::archetypes::{CoordinateFrame, Transform3D};
use re_sdk_types::components::TransformFrameId;
use re_tf::{TransformForest, TransformFrameIdHash, TransformResolutionCache};

use super::RigLayout;
use super::source::Segment;
use super::statics::Statics;
use crate::lie::{Se3, So3};

/// The components that place an entity in the transform tree: `re_tf`'s atomic `Transform3D` set (topology, then
/// geometry) and `CoordinateFrame:frame`.
pub(super) fn tf_components() -> [ComponentIdentifier; 9] {
    [
        Transform3D::descriptor_parent_frame().component,
        Transform3D::descriptor_child_frame().component,
        Transform3D::descriptor_relation().component,
        Transform3D::descriptor_translation().component,
        Transform3D::descriptor_rotation_axis_angle().component,
        Transform3D::descriptor_quaternion().component,
        Transform3D::descriptor_scale().component,
        Transform3D::descriptor_mat3x3().component,
        CoordinateFrame::descriptor_frame().component,
    ]
}

fn affine_to_se3(cols: [f64; 9], translation: [f64; 3]) -> Result<Se3<f64>> {
    let rot = Matrix3::from_column_slice(&cols);
    let ortho = (rot.transpose() * rot - Matrix3::identity()).norm();
    ensure!(
        rot.determinant() > 0.0 && ortho < 1e-3,
        "resolved transform is not a rigid SE(3) rotation (det={:.4}, ortho={:.4})",
        rot.determinant(),
        ortho
    );
    Ok(Se3::new(
        So3::from_unit_quaternion(UnitQuaternion::from_matrix(&rot)),
        Vector3::from(translation),
    ))
}

pub(super) fn se3_to_row_major(se3: &Se3<f64>) -> [f64; 16] {
    let r = se3.rotation.matrix();
    let t = se3.translation;
    [
        r[(0, 0)], r[(0, 1)], r[(0, 2)], t.x,
        r[(1, 0)], r[(1, 1)], r[(1, 2)], t.y,
        r[(2, 0)], r[(2, 1)], r[(2, 2)], t.z,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn frame_id_for_entity(db: &EntityDb, entity: &EntityPath, query: &LatestAtQuery) -> TransformFrameIdHash {
    db.latest_at_component_quiet::<TransformFrameId>(
        entity,
        query,
        CoordinateFrame::descriptor_frame().component,
    )
    .map_or_else(
        || TransformFrameIdHash::from_entity_path(entity),
        |(_, id)| TransformFrameIdHash::new(&id),
    )
}

/// Camera-to-IMU extrinsics (`imu_T_cam`) resolved by [`resolve_rig_extrinsics`].
#[derive(Debug, Clone)]
pub(super) struct ResolvedExtrinsics {
    pub(super) static_t_i_c: Vec<Se3<f64>>,
    pub(super) per_frame_t_i_c: Option<Vec<Vec<Se3<f64>>>>,
}

/// Resolve camera-to-IMU extrinsics (`imu_T_cam`) via Rerun's [`re_tf`] using exact Rerun latest-at semantics.
///
/// When `temporal` is `false`, resolves once against the static transform graph (`per_frame_t_i_c` is `None`).
/// When `temporal` is `true`, resolves per frame timestamp on `timeline` with `LatestAtQuery`.
fn resolve_rig_extrinsics(
    db: &EntityDb,
    imu_entity: &str,
    camera_entities: &[String],
    timeline: TimelineName,
    frame_t_ns: &[i64],
    temporal: bool,
) -> Result<ResolvedExtrinsics> {
    let mut cache = TransformResolutionCache::new(db);
    if temporal {
        cache.ensure_timeline_is_initialized(db.storage_engine().store(), timeline);
    }
    let imu_path = EntityPath::from(imu_entity);
    let cam_paths: Vec<EntityPath> = camera_entities
        .iter()
        .map(|c| EntityPath::from(c.as_str()))
        .collect();
    let resolve_at = |query: &LatestAtQuery| -> Result<Vec<Se3<f64>>> {
        let forest = TransformForest::new(db, &cache, query);
        let target = frame_id_for_entity(db, &imu_path, query);
        let sources: Vec<TransformFrameIdHash> = cam_paths
            .iter()
            .map(|p| frame_id_for_entity(db, p, query))
            .collect();
        forest
            .transform_from_to(target, sources.into_iter(), &|_| 1.0)
            .zip(camera_entities)
            .map(|((_, res), cam)| {
                let tf = res.map_err(|e| {
                    anyhow::anyhow!(
                        "re_tf: no transform path from {cam} to {imu_entity} at {:?}: {e:?}",
                        query.at()
                    )
                })?;
                affine_to_se3(
                    tf.target_from_source.matrix3.to_cols_array(),
                    tf.target_from_source.translation.to_array(),
                )
            })
            .collect()
    };
    if !temporal {
        let static_t_i_c = resolve_at(&LatestAtQuery::new(timeline, TimeInt::MAX))?;
        return Ok(ResolvedExtrinsics {
            static_t_i_c,
            per_frame_t_i_c: None,
        });
    }
    ensure!(!frame_t_ns.is_empty(), "cannot resolve temporal extrinsics without frames");
    let per_frame: Vec<Vec<Se3<f64>>> = frame_t_ns
        .iter()
        .map(|&t_ns| resolve_at(&LatestAtQuery::new(timeline, TimeInt::new_temporal(t_ns))))
        .collect::<Result<_>>()?;
    Ok(ResolvedExtrinsics {
        static_t_i_c: per_frame[0].clone(),
        per_frame_t_i_c: Some(per_frame),
    })
}

/// Resolve extrinsics via `re_tf` when any camera uses named frames or the rig has temporal `Transform3D`s.
/// Returns `None` for standard static rig-parented recordings so their existing path stays bit-exact.
pub(super) async fn load_extrinsics(
    segment: &mut Segment,
    statics: &Statics,
    tf_db: &mut EntityDb,
    layout: &RigLayout,
    cameras: &[String],
    timeline: &str,
    frame_t_ns: &[i64],
) -> Result<Option<ResolvedExtrinsics>> {
    let parent_frame = Transform3D::descriptor_parent_frame().component;
    let frame = CoordinateFrame::descriptor_frame().component;
    let has_named_frame = cameras.iter().any(|c| {
        statics.contains_key(&format!("{c}:{parent_frame}"))
            || statics.contains_key(&format!("{c}:{frame}"))
    }) || statics.contains_key(&format!("{}:{frame}", layout.imu));
    let tf_components = tf_components();
    // Exclude `layout.rig` itself: temporal Transform3D on the rig root is `world_T_rig` (the rig trajectory),
    // which moves the whole rig rigidly and never changes intra-rig `imu_T_cam`.
    let mut temporal_tf_entities = segment.entities_under(&layout.rig, Some(timeline), &tf_components);
    temporal_tf_entities.retain(|e| e != &layout.rig);
    if !has_named_frame && temporal_tf_entities.is_empty() {
        return Ok(None);
    }
    if !temporal_tf_entities.is_empty() {
        let max_t = frame_t_ns.last().copied().unwrap_or(i64::MAX);
        let queries: Vec<(&str, ComponentIdentifier)> = temporal_tf_entities
            .iter()
            .flat_map(|e| tf_components.iter().map(move |&c| (e.as_str(), c)))
            .collect();
        // Fetch from i64::MIN..=max_t so latest-at at frame 0 sees any prior transform logged before frame 0.
        let ids = segment.temporal_ids_in(&queries, timeline, (i64::MIN, max_t));
        segment
            .fetch(&ids, |chunk| {
                tf_db
                    .add_chunk(&Arc::new(chunk))
                    .context("insert temporal transform chunk into re_tf EntityDb")?;
                Ok(())
            })
            .await?;
    }
    Ok(Some(resolve_rig_extrinsics(
        tf_db,
        &layout.imu,
        cameras,
        TimelineName::try_new(timeline).context("empty timeline name")?,
        frame_t_ns,
        !temporal_tf_entities.is_empty(),
    )?))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use re_chunk::Chunk;
    use re_log_types::{StoreId, StoreKind};

    use super::*;

    #[test]
    fn resolve_rig_extrinsics_handles_direct_temporal_camera_transforms() -> Result<()> {
        use re_chunk::{TimePoint, Timeline};
        use re_sdk_types::archetypes::Transform3D;

        let timeline = Timeline::new_duration("robot_time");
        let tp = |t_ns: i64| TimePoint::from([(timeline, TimeInt::new_temporal(t_ns))]);
        let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "direct_cam_tf"));
        // Rig root moves in world (`world_T_rig`), IMU is static identity under rig,
        // camera logs temporal `T_imu_cam(t)` directly on `cam_00` (no static Transform3D to shadow it).
        db.add_chunk(&Arc::new(
            Chunk::builder("/world/rig_00")
                .with_archetype_auto_row(tp(0), &Transform3D::from_translation([10.0, 20.0, 30.0]))
                .build()?,
        ))?;
        db.add_chunk(&Arc::new(
            Chunk::builder("/world/rig_00/imu_00")
                .with_archetype_auto_row(TimePoint::STATIC, &Transform3D::from_translation([0.0, 0.0, 0.0]))
                .build()?,
        ))?;
        db.add_chunk(&Arc::new(
            Chunk::builder("/world/rig_00/cam_00")
                .with_archetype_auto_row(tp(0), &Transform3D::from_translation([0.05, 0.03, 0.20]))
                .with_archetype_auto_row(tp(100), &Transform3D::from_translation([0.06, 0.04, 0.21]))
                .build()?,
        ))?;

        let resolved = resolve_rig_extrinsics(
            &db,
            "/world/rig_00/imu_00",
            &["/world/rig_00/cam_00".to_owned()],
            *timeline.name(),
            &[0, 50, 100],
            true,
        )?;
        let Some(per_frame) = resolved.per_frame_t_i_c.as_ref() else {
            panic!("expected per-frame extrinsics");
        };
        assert!((per_frame[0][0].translation - Vector3::new(0.05, 0.03, 0.20)).norm() < 1e-6);
        assert!((per_frame[1][0].translation - Vector3::new(0.05, 0.03, 0.20)).norm() < 1e-6);
        assert!((per_frame[2][0].translation - Vector3::new(0.06, 0.04, 0.21)).norm() < 1e-6);
        Ok(())
    }
}
