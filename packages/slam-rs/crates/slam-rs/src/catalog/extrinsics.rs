//! Camera-to-IMU extrinsics resolved through Rerun's `re_tf` (via `exoego_reader::extrinsics`)
//! with exact latest-at semantics, for rigs with named frames or articulated (temporal) transforms.

use anyhow::{Context, Result};
use nalgebra::Isometry3;
use re_chunk::TimelineName;
use re_entity_db::EntityDb;
use re_sdk_types::archetypes::{CoordinateFrame, Transform3D};

use exoego_reader::extrinsics::fetch_temporal_transforms;
pub(super) use exoego_reader::extrinsics::tf_components;

use super::RigLayout;
use super::source::Segment;
use super::statics::Statics;
use crate::lie::{Se3, So3};

fn iso_to_se3(iso: Isometry3<f64>) -> Se3<f64> {
    Se3::new(
        So3::from_unit_quaternion(iso.rotation),
        iso.translation.vector,
    )
}

pub(super) fn se3_to_row_major(se3: &Se3<f64>) -> [f64; 16] {
    let r = se3.rotation.matrix();
    let t = se3.translation;
    [
        r[(0, 0)],
        r[(0, 1)],
        r[(0, 2)],
        t.x,
        r[(1, 0)],
        r[(1, 1)],
        r[(1, 2)],
        t.y,
        r[(2, 0)],
        r[(2, 1)],
        r[(2, 2)],
        t.z,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

/// Camera-to-IMU extrinsics (`imu_T_cam`) resolved by [`resolve_rig_extrinsics`].
#[derive(Debug, Clone)]
pub(super) struct ResolvedExtrinsics {
    pub(super) static_t_i_c: Vec<Se3<f64>>,
    pub(super) per_frame_t_i_c: Option<Vec<Vec<Se3<f64>>>>,
}

fn resolve_rig_extrinsics(
    db: &EntityDb,
    imu_entity: &str,
    camera_entities: &[String],
    timeline: TimelineName,
    frame_t_ns: &[i64],
    temporal: bool,
) -> Result<ResolvedExtrinsics> {
    let resolved = exoego_reader::extrinsics::resolve_transforms_at(
        db,
        imu_entity,
        camera_entities,
        timeline,
        frame_t_ns,
        temporal,
    )?;
    Ok(ResolvedExtrinsics {
        static_t_i_c: resolved
            .static_target_t_source
            .into_iter()
            .map(iso_to_se3)
            .collect(),
        per_frame_t_i_c: resolved.per_frame_target_t_source.map(|pf| {
            pf.into_iter()
                .map(|row| row.into_iter().map(iso_to_se3).collect())
                .collect()
        }),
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
    let mut temporal_tf_entities =
        segment.entities_under(&layout.rig, Some(timeline), &tf_components);
    temporal_tf_entities.retain(|e| e != &layout.rig);
    if !has_named_frame && temporal_tf_entities.is_empty() {
        return Ok(None);
    }
    let max_t = frame_t_ns.last().copied().unwrap_or(i64::MAX);
    fetch_temporal_transforms(segment, tf_db, &temporal_tf_entities, timeline, max_t).await?;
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

    use nalgebra::Vector3;
    use re_chunk::{Chunk, TimeInt, TimePoint, Timeline};
    use re_log_types::{StoreId, StoreKind};

    use super::*;

    #[test]
    fn resolve_rig_extrinsics_handles_direct_temporal_camera_transforms() -> Result<()> {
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
