//! Read only the K1 depth stream, calibration and transforms from one local recording.
use anyhow::{Context, ensure};
use exoego_reader::{
    DepthRangeMapping, Segment, VideoCodec, decode_depth_video_luma,
    intrinsics::load_camera_series,
    resolve_transforms_at,
    statics::{WORLD, load_statics, numbers},
    tf_components,
};
use kornia_staging_3d::camera::CameraModelKind;
use nalgebra::Isometry3;
use nav_rs::Pose2;
use re_chunk::{ComponentIdentifier, EntityPath, TimeInt, TimelineName};
use re_chunk_store::LatestAtQuery;
use re_entity_db::EntityDb;
use re_log_types::StoreId;
use re_sdk_types::{
    archetypes::Transform3D,
    components::{VideoCodec as RrCodec, VideoSample},
};
use std::{path::PathBuf, sync::Arc};

const RIG: &str = "/world/rig_00";
const CAM: &str = "/world/rig_00/cam_00";
const DEPTH: &str = "/world/rig_00/cam_00/pinhole/depth";
const TIME: &str = "video_time";

#[derive(Clone, Copy)]
pub struct Stamp {
    pub time_ns: i64,
    pub frame_index: i64,
}

pub struct Frame {
    pub robot: Pose2,
    pub world_t_cam: Pose,
    pub intrinsics: [f64; 4],
    pub width: usize,
    pub codes: Vec<u16>,
}

pub struct Recording {
    pub id: StoreId,
    pub metres: Vec<f32>,
    pub frames: Vec<(Stamp, Result<Frame, Rejection>)>,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rejection {
    Unbracketed,
    Gap,
    Jump,
    Speed,
    OutsideMap,
    NoGround,
}

type Pose = Isometry3<f64>;

fn check_interval((t0, a): (i64, Pose), (t1, b): (i64, Pose)) -> Result<(), Rejection> {
    let dt = t1.abs_diff(t0);
    if dt > 120_000_000 {
        return Err(Rejection::Gap);
    }
    let distance = (b.translation.vector - a.translation.vector).norm();
    if distance > 0.40 {
        return Err(Rejection::Jump);
    }
    if distance > 4.0 * dt as f64 * 1e-9 {
        return Err(Rejection::Speed);
    }
    Ok(())
}

/// At an exact match, still check the incoming step for a reset.
fn rig_at(poses: &[(i64, Pose)], t: i64) -> Result<Pose, Rejection> {
    let hi = poses.partition_point(|&(time, _)| time < t).max(1);
    let &(t1, b) = poses.get(hi).ok_or(Rejection::Unbracketed)?;
    let (t0, a) = poses[hi - 1];
    if t < t0 {
        return Err(Rejection::Unbracketed);
    }
    check_interval((t0, a), (t1, b))?;
    let alpha = (t - t0) as f64 / (t1 - t0) as f64;
    Ok(a.lerp_slerp(&b, alpha))
}

/// Pose samples can be faster than depth. Check every crossed interval too.
fn synchronize(poses: &[(i64, Pose)], times: &[i64]) -> Vec<Result<Pose, Rejection>> {
    let mut prev = poses.partition_point(|&(ts, _)| ts < times[0]);
    times
        .iter()
        .map(|&t| {
            let end = poses.partition_point(|&(ts, _)| ts < t);
            let crossed = poses[prev..end]
                .windows(2)
                .try_for_each(|p| check_interval(p[0], p[1]));
            // The bracket ending at or after t was already checked for this frame.
            prev = end;
            rig_at(poses, t).and_then(|pose| crossed.map(|_| pose))
        })
        .collect()
}

async fn poses(
    segment: &mut Segment,
    db: &mut EntityDb,
    timeline: TimelineName,
) -> anyhow::Result<Vec<(i64, Pose)>> {
    let queries: Vec<_> = [RIG, CAM]
        .into_iter()
        .flat_map(|path| tf_components().map(|c| (path, c)))
        .collect();
    let ids = segment.temporal_ids_in(&queries, TIME, (i64::MIN, i64::MAX));
    let mut times = Vec::new();
    segment
        .fetch(&ids, |chunk| {
            if chunk.entity_path() == &EntityPath::from(RIG) {
                times.extend(
                    chunk
                        .iter_component_indices(
                            timeline,
                            Transform3D::descriptor_translation().component,
                        )
                        .map(|(t, _)| t.as_i64()),
                );
            }
            db.add_chunk(&Arc::new(chunk))?;
            Ok(())
        })
        .await?;
    times.sort_unstable();
    times.dedup();
    ensure!(times.len() >= 2, "need at least two {RIG} poses");
    let transforms = resolve_transforms_at(db, WORLD, &[RIG.into()], timeline, &times, true)?
        .per_frame_target_t_source
        .context("missing temporal rig transforms")?;
    Ok(times
        .into_iter()
        .zip(transforms.into_iter().map(|row| row[0]))
        .collect())
}

pub async fn load(input: PathBuf, limit: Option<usize>) -> anyhow::Result<Recording> {
    let mut segment = Segment::open_local(&[input]).await?;
    let id = segment.manifest().store_id().clone();
    let mut db = EntityDb::new(id.clone());
    let entities = [
        WORLD.into(),
        RIG.into(),
        CAM.into(),
        format!("{CAM}/pinhole"),
        DEPTH.into(),
    ];
    let statics = load_statics(&mut segment, &entities, &mut db).await?;
    let timeline = TimelineName::try_new(TIME)?;
    let sequence = TimelineName::try_new("frame_index")?;
    let query = LatestAtQuery::new(timeline, TimeInt::MAX);
    let (_, codec) = db
        .latest_at_component_quiet::<RrCodec>(
            &EntityPath::from(DEPTH),
            &query,
            ComponentIdentifier::from_static_str("DepthVideoStream:codec"),
        )
        .context("missing depth codec")?;
    let codec = VideoCodec::from_rerun_codec(codec)?;
    ensure!(codec == VideoCodec::H265, "expected K1 H.265 depth");
    let [meter] = numbers(&statics, &format!("{DEPTH}:DepthVideoStream:meter"))?;
    let [lo, hi] = numbers(&statics, &format!("{DEPTH}:DepthVideoStream:depth_range"))?;
    ensure!(
        0.0 <= lo && lo < hi && hi <= 1023.,
        "invalid K1 depth code range"
    );
    let mut metres = DepthRangeMapping::LinearCodes {
        bits: 10,
        meter: meter as f32,
    }
    .metres_table()?;
    for (i, z) in metres.iter_mut().enumerate() {
        if !(lo..=hi).contains(&(i as f64)) {
            *z = 0.;
        }
    }
    let cameras = load_camera_series(
        &mut segment,
        &statics,
        CAM,
        TIME,
        (i64::MIN, i64::MAX),
        true,
    )
    .await?;
    let trajectory = poses(&mut segment, &mut db, timeline).await?;

    // Keep the capture's frame indices: depth is subsampled relative to RGB.
    let sample = ComponentIdentifier::from_static_str("DepthVideoStream:sample");
    let ids = segment.temporal_ids_in(&[(DEPTH, sample)], TIME, (i64::MIN, i64::MAX));
    let mut rows = Vec::new();
    segment
        .fetch(&ids, |chunk| {
            ensure!(
                chunk.timelines().contains_key(&sequence),
                "depth missing frame_index"
            );
            for (((time, _), (index, _)), samples) in chunk
                .iter_component_indices(timeline, sample)
                .zip(chunk.iter_component_indices(sequence, sample))
                .zip(chunk.iter_component::<VideoSample>(sample))
            {
                let packet = samples.as_slice().first().context("empty depth packet")?;
                rows.push((time.as_i64(), index.as_i64(), packet.0.as_ref().to_vec()));
            }
            Ok(())
        })
        .await?;
    rows.sort_unstable_by_key(|r| (r.0, r.1));
    if let Some(n) = limit {
        rows.truncate(n)
    }
    ensure!(!rows.is_empty(), "no depth frames at {DEPTH}");
    let times: Vec<_> = rows.iter().map(|r| r.0).collect();
    let extrinsics = resolve_transforms_at(&db, RIG, &[CAM.into()], timeline, &times, true)?
        .per_frame_target_t_source
        .context("missing rig_T_cam")?;
    let (indices, packets): (Vec<_>, Vec<_>) = rows.into_iter().map(|(_, i, p)| (i, p)).unzip();
    let decoded = decode_depth_video_luma(codec, &packets)?;
    ensure!(
        decoded.len() == times.len(),
        "decoded {} of {} depth packets",
        decoded.len(),
        times.len()
    );
    let synced = synchronize(&trajectory, &times);
    let mut frames = Vec::with_capacity(times.len());
    for (i, (world_t_rig, image)) in synced.into_iter().zip(decoded).enumerate() {
        let time_ns = times[i];
        let camera = cameras.latest_at(time_ns)?;
        ensure!(
            image.bit_depth == 10
                && (image.width, image.height) == (camera.width, camera.height)
                && image.codes.len() == camera.width as usize * camera.height as usize,
            "invalid K1 depth at {time_ns}"
        );
        let CameraModelKind::Pinhole(model) = camera.model else {
            anyhow::bail!("expected pinhole calibration")
        };
        let stamp = Stamp {
            time_ns,
            frame_index: indices[i],
        };
        frames.push((
            stamp,
            world_t_rig.map(|rig| {
                let forward = rig.rotation * nalgebra::Vector3::x();
                Frame {
                    robot: Pose2 {
                        x_m: rig.translation.x,
                        y_m: rig.translation.y,
                        theta_rad: forward.y.atan2(forward.x),
                    },
                    world_t_cam: rig * extrinsics[i][0],
                    intrinsics: model.params(),
                    width: image.width as usize,
                    codes: image.codes,
                }
            }),
        ));
    }
    Ok(Recording { id, metres, frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resumes_on_the_first_clean_bracket_after_reset() {
        let after = Pose::translation(5., 0., 0.);
        let poses = [
            (0, Pose::identity()),
            (100_000_000, after),
            (133_000_000, after),
        ];
        assert_eq!(
            synchronize(&poses, &[66_000_000, 133_000_000]),
            [Err(Rejection::Jump), Ok(after)]
        );
    }
    #[test]
    fn rejects_a_reset_between_exact_depth_matches() {
        let after = Pose::translation(103., 0., 0.);
        let poses = [
            (0, Pose::identity()),
            (33_000_000, after),
            (66_000_000, after),
        ];
        assert_eq!(
            synchronize(&poses, &[0, 66_000_000])[1],
            Err(Rejection::Jump)
        );
    }

    #[test]
    fn interpolates_trunk_and_rejects_discontinuities() {
        let at = |dt, x| {
            [
                (0, Isometry3::identity()),
                (dt, Isometry3::translation(x, 0., 0.)),
            ]
        };
        let valid = at(100_000_000, 0.2);
        assert_eq!(rig_at(&valid, 50_000_000).unwrap().translation.x, 0.1);
        assert_eq!(rig_at(&valid, -1), Err(Rejection::Unbracketed));
        assert_eq!(rig_at(&at(121_000_000, 0.), 1), Err(Rejection::Gap));
        assert_eq!(rig_at(&at(120_000_000, 0.41), 1), Err(Rejection::Jump));
        assert_eq!(rig_at(&at(50_000_000, 0.25), 1), Err(Rejection::Speed));
    }
}
