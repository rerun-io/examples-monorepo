//! High-level `exoego:v2` recording reader returning time-aligned RGB, camera calibration
//! (static or moving-K with Rerun latest-at semantics), `re_tf` poses, depth
//! (`DepthVideoStream`), and optional per-pixel confidence masks (`EncodedSegmentationImage`).

use crate::{
    depth::{DepthRangeMapping, DepthStreamMeta},
    extrinsics::{fetch_temporal_transforms, resolve_transforms_at, tf_components},
    intrinsics::{CameraSeries, CameraTrack, load_camera_series},
    source::Segment,
    statics::{Statics, WORLD, load_statics},
    video::{VideoCodec, decode_depth_video_luma, decode_video_rgb24},
};
use anyhow::{Context, Result, ensure};
use nalgebra::Isometry3;
use re_chunk::{ComponentIdentifier, EntityPath, TimelineName};
use re_entity_db::EntityDb;
use re_log_types::{StoreId, StoreKind};
use re_sdk_types::{
    archetypes::{Transform3D, VideoStream},
    components::{
        Blob, Bool as RerunBool, DepthMeter, Scalar, ValueRange, VideoCodec as RerunVideoCodec,
        VideoSample,
    },
};
use std::path::PathBuf;
use std::sync::Arc;

/// Maximum timestamp gap when matching a depth or confidence frame to an RGB frame.
const DEPTH_MATCH_TOLERANCE_NS: i64 = 60_000_000;

/// Configuration for reading an `exoego:v2` recording from local `.rrd` layer(s).
#[derive(Debug, Clone)]
pub struct ExoEgoReadOptions {
    /// Rig entity prefix (default `"/world/rig_00"`).
    pub rig_path: String,
    /// RGB camera child name under the rig (default `"cam_00"`).
    pub camera_name: String,
    /// Optional depth camera child name under the rig (`None` auto-detects `<camera>/pinhole/depth`
    /// first, then the first sibling `cam_NN/pinhole/depth`).
    pub depth_camera_name: Option<String>,
    /// Preferred timeline name (default `"video_time"`, falling back to `"robot_time"`).
    pub timeline: Option<String>,
    /// Optional frame cap (for fast smokes).
    pub max_frames: Option<usize>,
    /// Subsampling stride over RGB frames (default `1`).
    pub frame_stride: usize,
    /// Whether to decode depth frames when present.
    pub decode_depth: bool,
    /// Ignore camera distortion coefficients and construct pure `Pinhole` models.
    pub force_pinhole: bool,
}

impl Default for ExoEgoReadOptions {
    fn default() -> Self {
        Self {
            rig_path: "/world/rig_00".into(),
            camera_name: "cam_00".into(),
            depth_camera_name: None,
            timeline: None,
            max_frames: None,
            frame_stride: 1,
            decode_depth: true,
            force_pinhole: false,
        }
    }
}

/// Decoded depth observation attached to one `ExoEgoFrame`.
#[derive(Debug, Clone)]
pub struct ExoEgoDepth {
    pub timestamp_ns: i64,
    pub camera: CameraTrack,
    /// Relative rigid transform from depth camera to RGB camera (`rgb_T_depth`), via `re_tf`.
    pub rgb_t_depth: Isometry3<f64>,
    pub mapping: DepthRangeMapping,
    /// Decoded depth in metres (`0.0` = invalid / missing).
    pub depth_m: Vec<f32>,
    /// Optional per-pixel confidence mask (`0..=255`, e.g. ARKit LiDAR `0=low, 1=med, 2=high`).
    pub confidence: Option<Vec<u8>>,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
}

/// One aligned RGB (+ optional depth/confidence) frame with `re_tf` world pose and intrinsics.
#[derive(Debug, Clone)]
pub struct ExoEgoFrame {
    pub frame_id: u32,
    pub timestamp_ns: i64,
    pub world_t_cam: Isometry3<f64>,
    pub camera: CameraTrack,
    /// Contiguous RGB24 bytes (`height * width * 3`).
    pub rgb: Vec<u8>,
    pub depth: Option<ExoEgoDepth>,
}

/// Complete decoded `exoego:v2` segment ready for SLAM or Gaussian splatting.
pub struct ExoEgoSegment {
    pub timeline: String,
    pub rig_path: String,
    pub camera_path: String,
    pub rgb_codec: VideoCodec,
    pub depth_camera_path: Option<String>,
    pub depth_meta: Option<DepthStreamMeta>,
    pub frames: Vec<ExoEgoFrame>,
}

async fn load_video_samples(
    segment: &mut Segment,
    entity: &str,
    timeline: &str,
    tl: TimelineName,
    comp: ComponentIdentifier,
) -> Result<Vec<(i64, Vec<u8>)>> {
    let ids = segment.temporal_ids_in(&[(entity, comp)], timeline, (i64::MIN, i64::MAX));
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut rows = Vec::new();
    segment
        .fetch(&ids, |chunk| {
            for ((time, _), samples) in chunk
                .iter_component_indices(tl, comp)
                .zip(chunk.iter_component::<VideoSample>(comp))
            {
                if let Some(sample) = samples.as_slice().first() {
                    rows.push((time.as_i64(), sample.0.as_ref().to_vec()));
                }
            }
            Ok(())
        })
        .await?;
    rows.sort_by_key(|&(t, _)| t);
    Ok(rows)
}

async fn load_blobs(
    segment: &mut Segment,
    entity: &str,
    timeline: &str,
    tl: TimelineName,
    comp: ComponentIdentifier,
) -> Result<Vec<(i64, Vec<u8>)>> {
    let ids = segment.temporal_ids_in(&[(entity, comp)], timeline, (i64::MIN, i64::MAX));
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut rows = Vec::new();
    segment
        .fetch(&ids, |chunk| {
            for ((time, _), blobs) in chunk
                .iter_component_indices(tl, comp)
                .zip(chunk.iter_component::<Blob>(comp))
            {
                if let Some(blob) = blobs.as_slice().first() {
                    rows.push((time.as_i64(), blob.as_ref().to_vec()));
                }
            }
            Ok(())
        })
        .await?;
    rows.sort_by_key(|&(t, _)| t);
    Ok(rows)
}

/// Fetch static chunks for `entities` into a typed `EntityDb` AND a raw `Statics` map.
async fn load_static_db_and_map(
    segment: &mut Segment,
    entities: &[String],
) -> Result<(EntityDb, Statics)> {
    let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "exoego_static"));
    let statics = load_statics(segment, entities, &mut db).await?;
    Ok((db, statics))
}

fn static_component<C: re_sdk_types::Component>(
    db: &EntityDb,
    entity: &str,
    comp: ComponentIdentifier,
) -> Option<C> {
    let query =
        re_chunk_store::LatestAtQuery::new(TimelineName::log_time(), re_chunk::TimeInt::MAX);
    db.latest_at_component_quiet::<C>(&EntityPath::from(entity), &query, comp)
        .map(|(_, v)| v)
}

fn detect_codec(db: &EntityDb, entity: &str, comp: ComponentIdentifier) -> Result<VideoCodec> {
    let codec = static_component::<RerunVideoCodec>(db, entity, comp)
        .with_context(|| format!("missing static {entity}:{comp}"))?;
    VideoCodec::from_rerun_codec(codec)
}

fn build_depth_meta(db: &EntityDb, depth_entity: &str, bit_depth: u8) -> Result<DepthStreamMeta> {
    let use_log = static_component::<RerunBool>(
        db,
        depth_entity,
        ComponentIdentifier::from_static_str("DepthVideoStream:use_log"),
    )
    .map(|b| *b.0);
    let depth_min = static_component::<Scalar>(
        db,
        depth_entity,
        ComponentIdentifier::from_static_str("DepthVideoStream:depth_min"),
    )
    .map(|s| *s.0);
    let depth_max = static_component::<Scalar>(
        db,
        depth_entity,
        ComponentIdentifier::from_static_str("DepthVideoStream:depth_max"),
    )
    .map(|s| *s.0);
    let shift = static_component::<Scalar>(
        db,
        depth_entity,
        ComponentIdentifier::from_static_str("DepthVideoStream:shift"),
    )
    .map(|s| *s.0);
    let depth_range = static_component::<ValueRange>(
        db,
        depth_entity,
        ComponentIdentifier::from_static_str("DepthVideoStream:depth_range"),
    )
    .map(|r| (r.0.0[0], r.0.0[1]));
    let meter = static_component::<DepthMeter>(
        db,
        depth_entity,
        ComponentIdentifier::from_static_str("DepthVideoStream:meter"),
    )
    .map(|m| m.0.0);

    let mapping = if let (Some(dmin), Some(dmax)) = (depth_min, depth_max) {
        if let Some(sh) = shift {
            DepthRangeMapping::LeRobotCodes {
                bits: bit_depth,
                depth_min: dmin,
                depth_max: dmax,
                shift: sh,
                use_log: use_log.unwrap_or(true),
            }
        } else if use_log.unwrap_or(false) {
            DepthRangeMapping::LogCodes {
                bits: bit_depth,
                depth_min: dmin,
                depth_max: dmax,
            }
        } else {
            DepthRangeMapping::LinearCodes {
                bits: bit_depth,
                meter: meter.unwrap_or(1000.0),
            }
        }
    } else {
        DepthRangeMapping::LinearCodes {
            bits: bit_depth,
            meter: meter.unwrap_or(1000.0),
        }
    };
    Ok(DepthStreamMeta {
        mapping,
        depth_range,
    })
}

fn timelines_for(segment: &Segment, entity: &str, comp: ComponentIdentifier) -> Vec<String> {
    let Some(ts) = segment
        .manifest()
        .temporal_map()
        .get(&EntityPath::from(entity))
    else {
        return Vec::new();
    };
    let mut out: Vec<String> = ts
        .iter()
        .filter(|(_, cs)| cs.contains_key(&comp))
        .map(|(tl, _)| tl.name().to_string())
        .collect();
    out.sort();
    out.dedup();
    out
}

fn find_nearest_index(times: &[i64], target: i64, tolerance_ns: i64) -> Option<usize> {
    if times.is_empty() {
        return None;
    }
    let pos = times.partition_point(|&t| t < target);
    let cand = if pos == 0 {
        0
    } else if pos >= times.len() {
        times.len() - 1
    } else if target.abs_diff(times[pos - 1]) <= target.abs_diff(times[pos]) {
        pos - 1
    } else {
        pos
    };
    (target.abs_diff(times[cand]) <= tolerance_ns as u64).then_some(cand)
}

/// Async entry point reading an `exoego:v2` recording from stacked local `.rrd` files via
/// `Segment::open_local` (`RrdChunkProvider` + `RrdManifest::merge`) and `re_tf` latest-at.
pub async fn read_rrd_segment_async(
    paths: &[PathBuf],
    opts: &ExoEgoReadOptions,
) -> Result<ExoEgoSegment> {
    ensure!(!paths.is_empty(), "at least one .rrd path is required");
    let mut segment = Segment::open_local(paths).await?;
    let columns = segment.columns();
    let has_column =
        |entity: &str, component: &str| columns.iter().any(|(e, c)| e == entity && c == component);

    let cam_path = format!("{}/{}", opts.rig_path, opts.camera_name);
    let video_entity = format!("{cam_path}/pinhole/video");
    let video_sample_comp = VideoStream::descriptor_sample().component;
    let video_codec_comp = VideoStream::descriptor_codec().component;
    ensure!(
        has_column(&video_entity, video_sample_comp.as_str()),
        "missing VideoStream:sample at {video_entity}"
    );
    let timelines = timelines_for(&segment, &video_entity, video_sample_comp);
    let timeline = if let Some(tl) = &opts.timeline {
        tl.clone()
    } else if timelines.iter().any(|t| t == "video_time") {
        "video_time".into()
    } else if timelines.iter().any(|t| t == "robot_time") {
        "robot_time".into()
    } else {
        timelines
            .first()
            .cloned()
            .context("no timeline found on VideoStream:sample")?
    };
    let tl_name = TimelineName::try_new(&timeline).context("empty timeline name")?;

    let depth_cam_path: Option<String> = if !opts.decode_depth {
        None
    } else if let Some(name) = &opts.depth_camera_name {
        Some(format!("{}/{name}", opts.rig_path))
    } else {
        let same = format!("{cam_path}/pinhole/depth");
        if has_column(&same, "DepthVideoStream:sample") || has_column(&same, "DepthImage:buffer") {
            Some(cam_path.clone())
        } else {
            let prefix = format!("{}/", opts.rig_path);
            columns.iter().find_map(|(e, c)| {
                if (c == "DepthVideoStream:sample" || c == "DepthImage:buffer")
                    && e.starts_with(&prefix)
                    && e.ends_with("/pinhole/depth")
                {
                    Some(e.trim_end_matches("/pinhole/depth").to_owned())
                } else {
                    None
                }
            })
        }
    };

    let mut static_entities = vec![
        cam_path.clone(),
        format!("{cam_path}/pinhole"),
        video_entity.clone(),
    ];
    if let Some(dcam) = &depth_cam_path {
        static_entities.push(dcam.clone());
        static_entities.push(format!("{dcam}/pinhole"));
        static_entities.push(format!("{dcam}/pinhole/depth"));
    }
    let (static_db, statics) = load_static_db_and_map(&mut segment, &static_entities).await?;

    let rgb_cams = load_camera_series(
        &mut segment,
        &statics,
        &cam_path,
        &timeline,
        (i64::MIN, i64::MAX),
        opts.force_pinhole,
    )
    .await?;
    let first_rgb_cam = rgb_cams.first()?;
    let rgb_codec = detect_codec(&static_db, &video_entity, video_codec_comp)?;

    // Determine valid rig pose window on `timeline` so unposed leading frames are skipped.
    let tf_comps = tf_components();
    let rig_tf_chunks: Vec<_> = [
        Transform3D::descriptor_translation().component,
        Transform3D::descriptor_quaternion().component,
        Transform3D::descriptor_mat3x3().component,
    ]
    .into_iter()
    .flat_map(|c| segment.temporal_chunks(&opts.rig_path, &timeline, c))
    .collect();
    let pose_min_t = rig_tf_chunks.iter().map(|c| c.0).min().with_context(|| {
        format!(
            "missing temporal Transform3D poses on {}@{timeline}",
            opts.rig_path
        )
    })?;
    let pose_max_t = rig_tf_chunks
        .iter()
        .map(|c| c.1)
        .max()
        .context("empty pose window")?;

    let rgb_track = load_video_samples(
        &mut segment,
        &video_entity,
        &timeline,
        tl_name,
        video_sample_comp,
    )
    .await?;
    ensure!(
        !rgb_track.is_empty(),
        "empty RGB VideoStream at {video_entity}"
    );

    let stride = opts.frame_stride.max(1);
    let mut selected_indices: Vec<(usize, i64)> = Vec::new();
    for (idx, (t_ns, _)) in rgb_track.iter().enumerate().step_by(stride) {
        if opts
            .max_frames
            .is_some_and(|lim| selected_indices.len() >= lim)
        {
            break;
        }
        if *t_ns < pose_min_t || *t_ns > pose_max_t {
            continue;
        }
        selected_indices.push((idx, *t_ns));
    }
    ensure!(
        !selected_indices.is_empty(),
        "no RGB frames overlap the rig pose timeline window [{pose_min_t}, {pose_max_t}]"
    );
    let rgb_decode_count = selected_indices
        .last()
        .map_or(0, |(idx, _)| idx + 1)
        .min(rgb_track.len());
    let rgb_packets: Vec<Vec<u8>> = rgb_track[..rgb_decode_count]
        .iter()
        .map(|(_, p)| p.clone())
        .collect();
    let mut decoded_rgb = decode_video_rgb24(
        rgb_codec,
        first_rgb_cam.width,
        first_rgb_cam.height,
        &rgb_packets,
    )?;
    ensure!(
        decoded_rgb.len() == rgb_decode_count,
        "decoded {} RGB frames != {} VideoStream packets",
        decoded_rgb.len(),
        rgb_decode_count
    );
    let selected: Vec<(usize, i64, Vec<u8>)> = selected_indices
        .into_iter()
        .map(|(idx, t_ns)| (idx, t_ns, std::mem::take(&mut decoded_rgb[idx].rgb)))
        .collect();

    let mut tf_db = EntityDb::new(StoreId::random(StoreKind::Recording, "exoego_tf"));
    let static_tf_entities = segment.entities_under(WORLD, None, &tf_comps);
    let static_tf_ids = segment.static_chunks(&static_tf_entities);
    segment
        .fetch(&static_tf_ids, |chunk| {
            tf_db
                .add_chunk(&Arc::new(chunk))
                .context("insert static transform chunk into re_tf EntityDb")?;
            Ok(())
        })
        .await?;
    let temporal_tf_entities = segment.entities_under(WORLD, Some(&timeline), &tf_comps);
    let max_t = selected.last().map_or(i64::MAX, |x| x.1);
    fetch_temporal_transforms(
        &mut segment,
        &mut tf_db,
        &temporal_tf_entities,
        &timeline,
        max_t,
    )
    .await?;

    let selected_t_ns: Vec<i64> = selected.iter().map(|x| x.1).collect();
    let resolved_world_t_cam = resolve_transforms_at(
        &tf_db,
        WORLD,
        std::slice::from_ref(&cam_path),
        tl_name,
        &selected_t_ns,
        true,
    )?;
    let world_t_cam_per_frame = resolved_world_t_cam
        .per_frame_target_t_source
        .context("expected per-frame world_T_cam from re_tf")?;

    let mut depth_meta = None;
    let mut depth_times: Vec<i64> = Vec::new();
    let mut depth_frames_m: Vec<Vec<f32>> = Vec::new();
    let mut depth_cams: Option<CameraSeries> = None;
    let mut rgb_t_depth_per_frame: Vec<Isometry3<f64>> = Vec::new();
    let mut depth_bounds = (0.1f32, 10.0f32);
    let mut conf_times: Vec<i64> = Vec::new();
    let mut conf_blobs: Vec<Vec<u8>> = Vec::new();

    if let Some(dcam_path) = &depth_cam_path {
        let depth_entity = format!("{dcam_path}/pinhole/depth");
        let dcams = load_camera_series(
            &mut segment,
            &statics,
            dcam_path,
            &timeline,
            (i64::MIN, i64::MAX),
            opts.force_pinhole,
        )
        .await?;

        let has_temporal_intra_rig = temporal_tf_entities
            .iter()
            .any(|e| e != &opts.rig_path && e.starts_with(&format!("{}/", opts.rig_path)));
        if dcam_path == &cam_path {
            rgb_t_depth_per_frame = vec![Isometry3::identity(); selected.len()];
        } else {
            let resolved_r_d = resolve_transforms_at(
                &tf_db,
                &cam_path,
                std::slice::from_ref(dcam_path),
                tl_name,
                &selected_t_ns,
                has_temporal_intra_rig,
            )?;
            rgb_t_depth_per_frame = match resolved_r_d.per_frame_target_t_source {
                Some(pf) => pf.into_iter().map(|v| v[0]).collect(),
                None => vec![resolved_r_d.static_target_t_source[0]; selected.len()],
            };
        }

        let depth_sample_comp = ComponentIdentifier::from_static_str("DepthVideoStream:sample");
        let depth_codec_comp = ComponentIdentifier::from_static_str("DepthVideoStream:codec");
        if has_column(&depth_entity, depth_sample_comp.as_str()) {
            let dcodec = detect_codec(&static_db, &depth_entity, depth_codec_comp)?;
            let dtrack = load_video_samples(
                &mut segment,
                &depth_entity,
                &timeline,
                tl_name,
                depth_sample_comp,
            )
            .await?;
            let depth_cutoff_t = max_t.saturating_add(DEPTH_MATCH_TOLERANCE_NS);
            let depth_decode_count = dtrack
                .iter()
                .rposition(|&(t, _)| t <= depth_cutoff_t)
                .map_or(0, |i| (i + 2).min(dtrack.len()));
            let dpackets: Vec<Vec<u8>> = dtrack[..depth_decode_count]
                .iter()
                .map(|(_, p)| p.clone())
                .collect();
            let decoded_depth = decode_depth_video_luma(dcodec, &dpackets)?;
            ensure!(
                decoded_depth.len() == depth_decode_count,
                "decoded {} depth frames != {} DepthVideoStream packets",
                decoded_depth.len(),
                depth_decode_count
            );
            let stream_bit_depth = decoded_depth
                .first()
                .map(|f| f.bit_depth)
                .context("empty decoded depth stream")?;
            let meta = build_depth_meta(&static_db, &depth_entity, stream_bit_depth)?;
            depth_times = dtrack[..depth_decode_count]
                .iter()
                .map(|&(t, _)| t)
                .collect();
            depth_frames_m = Vec::with_capacity(decoded_depth.len());
            for frame in &decoded_depth {
                ensure!(
                    frame.bit_depth == stream_bit_depth,
                    "depth stream bit depth changed mid-recording ({} -> {})",
                    stream_bit_depth,
                    frame.bit_depth
                );
                depth_frames_m.push(meta.mapping.codes_to_metres(&frame.codes)?);
            }
            if let Some((lo, hi)) = meta.depth_range {
                match meta.mapping {
                    DepthRangeMapping::LinearCodes { meter, .. } if hi > 20.0 => {
                        depth_bounds =
                            ((lo as f32 / meter).max(0.05), (hi as f32 / meter).max(1.0));
                    }
                    _ => {
                        depth_bounds = ((lo as f32).max(0.05), (hi as f32).max(1.0));
                    }
                }
            }
            depth_meta = Some(meta);
        }

        let conf_entity = format!("{dcam_path}/pinhole/confidence");
        let conf_comp = ComponentIdentifier::from_static_str("EncodedSegmentationImage:blob");
        if has_column(&conf_entity, conf_comp.as_str()) {
            let ctrack =
                load_blobs(&mut segment, &conf_entity, &timeline, tl_name, conf_comp).await?;
            conf_times = ctrack.iter().map(|&(t, _)| t).collect();
            conf_blobs = ctrack.into_iter().map(|(_, b)| b).collect();
        }
        depth_cams = Some(dcams);
    }

    let mut frames = Vec::with_capacity(selected.len());
    for (frame_pos, (idx, t_ns, rgb)) in selected.into_iter().enumerate() {
        let world_t_cam = world_t_cam_per_frame[frame_pos][0];
        let camera = rgb_cams.latest_at(t_ns)?;

        let depth = if let (Some(dcams), Some(meta)) = (&depth_cams, depth_meta) {
            find_nearest_index(&depth_times, t_ns, DEPTH_MATCH_TOLERANCE_NS).map(|di| {
                let dt_ns = depth_times[di];
                let dcam = dcams
                    .latest_at(dt_ns)
                    .unwrap_or_else(|_| dcams.first().unwrap());
                let confidence = find_nearest_index(&conf_times, dt_ns, DEPTH_MATCH_TOLERANCE_NS)
                    .and_then(|ci| {
                        image::load_from_memory(&conf_blobs[ci])
                            .ok()
                            .map(|im| im.to_luma8().into_raw())
                    });
                ExoEgoDepth {
                    timestamp_ns: dt_ns,
                    camera: dcam,
                    rgb_t_depth: rgb_t_depth_per_frame[frame_pos],
                    mapping: meta.mapping,
                    depth_m: depth_frames_m[di].clone(),
                    confidence,
                    min_depth_m: depth_bounds.0,
                    max_depth_m: depth_bounds.1,
                }
            })
        } else {
            None
        };

        frames.push(ExoEgoFrame {
            frame_id: idx as u32,
            timestamp_ns: t_ns,
            world_t_cam,
            camera,
            rgb,
            depth,
        });
    }

    Ok(ExoEgoSegment {
        timeline,
        rig_path: opts.rig_path.clone(),
        camera_path: cam_path,
        rgb_codec,
        depth_camera_path: depth_cam_path,
        depth_meta,
        frames,
    })
}

/// Synchronous wrapper around [`read_rrd_segment_async`] for non-async callers and tests.
pub fn read_rrd_segment(paths: &[PathBuf], opts: &ExoEgoReadOptions) -> Result<ExoEgoSegment> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build tokio runtime for exoego-reader")?
        .block_on(read_rrd_segment_async(paths, opts))
}
