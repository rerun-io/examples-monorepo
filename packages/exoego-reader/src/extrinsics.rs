//! Transform resolution through Rerun's `re_tf` with exact latest-at semantics, for rigs with
//! named frames, static transforms, or articulated (temporal) transforms. No custom interpolation.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use nalgebra::{Isometry3, Matrix3, Translation3, UnitQuaternion, Vector3};
use re_chunk::{ComponentIdentifier, EntityPath, TimeInt, TimelineName};
use re_chunk_store::LatestAtQuery;
use re_entity_db::EntityDb;
use re_sdk_types::archetypes::{CoordinateFrame, Transform3D};
use re_sdk_types::components::TransformFrameId;
use re_tf::{TransformForest, TransformFrameIdHash, TransformResolutionCache};

use crate::source::Segment;

/// The components that place an entity in the transform tree: `re_tf`'s atomic `Transform3D` set
/// (topology, then geometry) and `CoordinateFrame:frame`.
pub fn tf_components() -> [ComponentIdentifier; 9] {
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

fn affine_to_isometry(cols: [f64; 9], translation: [f64; 3]) -> Result<Isometry3<f64>> {
    let rot = Matrix3::from_column_slice(&cols);
    let ortho = (rot.transpose() * rot - Matrix3::identity()).norm();
    ensure!(
        rot.determinant() > 0.0 && ortho < 1e-3,
        "resolved transform is not a rigid SE(3) rotation (det={:.4}, ortho={:.4})",
        rot.determinant(),
        ortho
    );
    Ok(Isometry3::from_parts(
        Translation3::from(Vector3::from(translation)),
        UnitQuaternion::from_matrix(&rot),
    ))
}

fn frame_id_for_entity(
    db: &EntityDb,
    entity: &EntityPath,
    query: &LatestAtQuery,
) -> TransformFrameIdHash {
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

/// Add the temporal transform chunks of `entities` up to `max_t_ns` to `db`.
/// Starts at `i64::MIN` so latest-at at the first frame sees transforms logged before it.
pub async fn fetch_temporal_transforms(
    segment: &mut Segment,
    db: &mut EntityDb,
    entities: &[String],
    timeline: &str,
    max_t_ns: i64,
) -> Result<()> {
    let components = tf_components();
    let queries: Vec<(&str, ComponentIdentifier)> = entities
        .iter()
        .flat_map(|e| components.iter().map(move |&c| (e.as_str(), c)))
        .collect();
    let ids = segment.temporal_ids_in(&queries, timeline, (i64::MIN, max_t_ns));
    segment
        .fetch(&ids, |chunk| {
            db.add_chunk(&Arc::new(chunk))
                .context("insert temporal transform chunk into re_tf EntityDb")?;
            Ok(())
        })
        .await
}

/// Rigid `target_T_source` transforms resolved by [`resolve_transforms_at`].
#[derive(Debug, Clone)]
pub struct ResolvedTransforms {
    pub static_target_t_source: Vec<Isometry3<f64>>,
    pub per_frame_target_t_source: Option<Vec<Vec<Isometry3<f64>>>>,
}

/// Resolve `target_T_source` transforms via Rerun's [`re_tf`] using exact Rerun latest-at semantics.
///
/// When `temporal` is `false`, resolves once against the static transform graph (`per_frame_target_t_source` is `None`).
/// When `temporal` is `true`, resolves per frame timestamp on `timeline` with `LatestAtQuery`.
pub fn resolve_transforms_at(
    db: &EntityDb,
    target_entity: &str,
    source_entities: &[String],
    timeline: TimelineName,
    frame_t_ns: &[i64],
    temporal: bool,
) -> Result<ResolvedTransforms> {
    let mut cache = TransformResolutionCache::new(db);
    if temporal {
        cache.ensure_timeline_is_initialized(db.storage_engine().store(), timeline);
    }
    let target_path = EntityPath::from(target_entity);
    let source_paths: Vec<EntityPath> = source_entities
        .iter()
        .map(|s| EntityPath::from(s.as_str()))
        .collect();
    let resolve_at = |query: &LatestAtQuery| -> Result<Vec<Isometry3<f64>>> {
        let forest = TransformForest::new(db, &cache, query);
        let target = frame_id_for_entity(db, &target_path, query);
        let sources: Vec<TransformFrameIdHash> = source_paths
            .iter()
            .map(|p| frame_id_for_entity(db, p, query))
            .collect();
        forest
            .transform_from_to(target, sources.into_iter(), &|_| 1.0)
            .zip(source_entities)
            .map(|((_, res), src)| {
                let tf = res.map_err(|e| {
                    anyhow::anyhow!(
                        "re_tf: no transform path from {src} to {target_entity} at {:?}: {e:?}",
                        query.at()
                    )
                })?;
                affine_to_isometry(
                    tf.target_from_source.matrix3.to_cols_array(),
                    tf.target_from_source.translation.to_array(),
                )
            })
            .collect()
    };
    if !temporal {
        let static_target_t_source = resolve_at(&LatestAtQuery::new(timeline, TimeInt::MAX))?;
        return Ok(ResolvedTransforms {
            static_target_t_source,
            per_frame_target_t_source: None,
        });
    }
    ensure!(
        !frame_t_ns.is_empty(),
        "cannot resolve temporal transforms without frames"
    );
    let per_frame: Vec<Vec<Isometry3<f64>>> = frame_t_ns
        .iter()
        .map(|&t_ns| resolve_at(&LatestAtQuery::new(timeline, TimeInt::new_temporal(t_ns))))
        .collect::<Result<_>>()?;
    Ok(ResolvedTransforms {
        static_target_t_source: per_frame[0].clone(),
        per_frame_target_t_source: Some(per_frame),
    })
}

#[cfg(test)]
mod tests {
    use re_chunk::{Chunk, TimePoint, Timeline};
    use re_log_types::{StoreId, StoreKind};

    use super::*;

    #[test]
    fn resolve_transforms_at_handles_direct_temporal_camera_transforms() -> Result<()> {
        let timeline = Timeline::new_duration("robot_time");
        let tp = |t_ns: i64| TimePoint::from([(timeline, TimeInt::new_temporal(t_ns))]);
        let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "direct_cam_tf"));
        db.add_chunk(&Arc::new(
            Chunk::builder("/world/rig_00")
                .with_archetype_auto_row(tp(0), &Transform3D::from_translation([10.0, 20.0, 30.0]))
                .build()?,
        ))?;
        db.add_chunk(&Arc::new(
            Chunk::builder("/world/rig_00/imu_00")
                .with_archetype_auto_row(
                    TimePoint::STATIC,
                    &Transform3D::from_translation([0.0, 0.0, 0.0]),
                )
                .build()?,
        ))?;
        db.add_chunk(&Arc::new(
            Chunk::builder("/world/rig_00/cam_00")
                .with_archetype_auto_row(tp(0), &Transform3D::from_translation([0.05, 0.03, 0.20]))
                .with_archetype_auto_row(
                    tp(100),
                    &Transform3D::from_translation([0.06, 0.04, 0.21]),
                )
                .build()?,
        ))?;

        let resolved = resolve_transforms_at(
            &db,
            "/world/rig_00/imu_00",
            &["/world/rig_00/cam_00".to_owned()],
            *timeline.name(),
            &[0, 50, 100],
            true,
        )?;
        let Some(per_frame) = resolved.per_frame_target_t_source.as_ref() else {
            panic!("expected per-frame transforms");
        };
        assert!(
            (per_frame[0][0].translation.vector - Vector3::new(0.05, 0.03, 0.20)).norm() < 1e-6
        );
        assert!(
            (per_frame[1][0].translation.vector - Vector3::new(0.05, 0.03, 0.20)).norm() < 1e-6
        );
        assert!(
            (per_frame[2][0].translation.vector - Vector3::new(0.06, 0.04, 0.21)).norm() < 1e-6
        );
        Ok(())
    }
}
