//! Camera-agnostic, depth-agnostic Rerun logging with canonical `SogSplats3D` snapshots
//! and `exoego:v2` entity paths.

use crate::{frame::PosedFrame, sog::Scene};
use anyhow::Result;
use brush_render::gaussian_splats::Splats;
use glam::Mat4;
use rerun::{Pinhole, Quaternion, RecordingStream, Scalars, Transform3D};
use std::path::Path;

pub const RIG_CAM_ENTITY: &str = "/world/rig_00/cam_00";
pub const PINHOLE_ENTITY: &str = "/world/rig_00/cam_00/pinhole";
pub const VIDEO_ENTITY: &str = "/world/rig_00/cam_00/pinhole/video";
pub const DEPTH_SENSOR_ENTITY: &str = "/world/rig_00/cam_02";
pub const DEPTH_PINHOLE_ENTITY: &str = "/world/rig_00/cam_02/pinhole";
pub const MAP_ENTITY: &str = "/world/runs/live_splat/splats";
pub const TRAJECTORY_ENTITY: &str = "/world/runs/live_splat/trajectory";
pub const STATS_PREFIX: &str = "/world/runs/live_splat/stats";
/// Run timeline: nanoseconds since the first frame (wall clock for frames without a later timestamp).
pub const VIDEO_TIMELINE: &str = "video_time";
/// Run timeline: the input frame's sequence index (`PosedFrame::seq_index`).
pub const FRAME_TIMELINE: &str = "frame_index";

pub fn open_rrd(path: &Path) -> Result<RecordingStream> {
    Ok(rerun::RecordingStreamBuilder::new("live-splat").save(path)?)
}

/// Open a Rerun recording stream to a local `.rrd`, a gRPC viewer URL, or both.
pub fn open_live_stream(
    out_rrd: Option<&Path>,
    connect_url: Option<&str>,
    z_up: bool,
) -> Result<Option<RecordingStream>> {
    if out_rrd.is_none() && connect_url.is_none() {
        return Ok(None);
    }
    let mut sinks: Vec<Box<dyn rerun::sink::LogSink>> = Vec::new();
    if let Some(path) = out_rrd {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        sinks.push(Box::new(rerun::sink::FileSink::new(path)?));
    }
    if let Some(url) = connect_url {
        sinks.push(Box::new(rerun::sink::GrpcSink::new(url.parse()?)));
    }
    let rec = rerun::RecordingStreamBuilder::new("live-splat").set_sinks(sinks)?;
    if z_up {
        rec.log_static("/", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())?;
    }
    rec.log_static(
        TRAJECTORY_ENTITY,
        &rerun::LineStrips3D::update_fields()
            .with_colors([rerun::Color::from_rgb(255, 200, 40)])
            .with_radii([0.003f32]),
    )?;
    Ok(Some(rec))
}

/// Log moving camera frustum, an incremental 2-point trajectory edge (`[prev_pos, cur_pos]`),
/// and optional depth image on `video_time` and `frame_index` timelines using `exoego:v2` paths.
///
/// RGB frames are NOT re-encoded as JPEG here; viewers read `/world/rig_00/cam_00/pinhole/video`
/// directly from the source recording's `VideoStream` layer.
pub fn log_frame_stream(
    rec: &RecordingStream,
    f: &PosedFrame,
    elapsed_ns: i64,
    prev_pos: Option<[f32; 3]>,
    log_depth: bool,
) -> Result<()> {
    rec.set_time(
        VIDEO_TIMELINE,
        rerun::TimeCell::from_duration_nanos(elapsed_ns),
    );
    rec.set_time_sequence(FRAME_TIMELINE, f.seq_index as i64);
    let log_cam = f.log_camera();
    let (fx, fy, cx, cy) = log_cam.intrinsics_xy();
    let cur_pos = f.position.to_array();
    rec.log(
        RIG_CAM_ENTITY,
        &Transform3D::from_translation_rotation(
            cur_pos,
            Quaternion::from_xyzw(f.rotation.to_array()),
        ),
    )?;
    rec.log(
        PINHOLE_ENTITY,
        &Pinhole::from_focal_length_and_resolution(
            [fx as f32, fy as f32],
            [log_cam.width as f32, log_cam.height as f32],
        )
        .with_principal_point([cx as f32, cy as f32])
        .with_image_plane_distance(0.35),
    )?;
    if let Some(prev) = prev_pos {
        rec.log(
            TRAJECTORY_ENTITY,
            &rerun::LineStrips3D::new([[prev, cur_pos]]),
        )?;
    }
    if log_depth && let Some(obs) = &f.depth {
        let (dfx, dfy, dcx, dcy) = obs.camera.intrinsics_xy();
        let same_cam = obs.rgb_t_depth.abs_diff_eq(Mat4::IDENTITY, 1e-6)
            && obs.camera.width == log_cam.width
            && obs.camera.height == log_cam.height;
        let depth_pinhole = if same_cam {
            PINHOLE_ENTITY
        } else {
            let world_t_depth =
                Mat4::from_rotation_translation(f.rotation, f.position) * obs.rgb_t_depth;
            let (_, q, t) = world_t_depth.to_scale_rotation_translation();
            rec.log(
                DEPTH_SENSOR_ENTITY,
                &Transform3D::from_translation_rotation(
                    t.to_array(),
                    Quaternion::from_xyzw(q.to_array()),
                ),
            )?;
            rec.log(
                DEPTH_PINHOLE_ENTITY,
                &Pinhole::from_focal_length_and_resolution(
                    [dfx as f32, dfy as f32],
                    [obs.camera.width as f32, obs.camera.height as f32],
                )
                .with_principal_point([dcx as f32, dcy as f32]),
            )?;
            DEPTH_PINHOLE_ENTITY
        };
        let depth_ent = format!("{depth_pinhole}/depth");
        let bytes: Vec<u8> = obs
            .depth_m
            .iter()
            .flat_map(|v| ((v * 1000.).clamp(0., 65535.).round() as u16).to_le_bytes())
            .collect();
        rec.log(
            depth_ent,
            &rerun::DepthImage::from_gray16(bytes, [obs.camera.width, obs.camera.height])
                .with_meter(1000.),
        )?;
    }
    Ok(())
}

pub(crate) struct SnapshotData {
    transforms: Vec<f32>,
    sh: Vec<f32>,
    raw_opacities: Vec<f32>,
}

pub async fn log_splat_snapshot(
    rec: &RecordingStream,
    map: &Splats,
    step_ms: f64,
    steps: usize,
    sog: bool,
) -> Result<()> {
    read_snapshot(map).await?.log(rec, step_ms, steps, sog)
}

pub(crate) async fn read_snapshot(map: &Splats) -> Result<SnapshotData> {
    let baked = map.clone().bake_min_scale();
    let transforms = baked
        .transforms
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let sh = baked
        .sh_coeffs
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let raw_opacities = baked
        .raw_opacities
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    Ok(SnapshotData {
        transforms,
        sh,
        raw_opacities,
    })
}

impl SnapshotData {
    pub(crate) fn into_data(self) -> brush_serde::SplatData {
        let Self {
            transforms,
            sh,
            raw_opacities,
        } = self;
        let n = raw_opacities.len();
        let mut means = Vec::with_capacity(3 * n);
        let mut rotations = Vec::with_capacity(4 * n);
        let mut log_scales = Vec::with_capacity(3 * n);
        for t in transforms.as_chunks::<10>().0 {
            means.extend_from_slice(&t[0..3]);
            rotations.extend_from_slice(&t[3..7]);
            log_scales.extend_from_slice(&t[7..10]);
        }
        brush_serde::SplatData {
            means,
            rotations: Some(rotations),
            log_scales: Some(log_scales),
            sh_coeffs: Some(sh),
            raw_opacities: Some(raw_opacities),
        }
    }

    pub(crate) fn log(
        self,
        rec: &RecordingStream,
        step_ms: f64,
        steps: usize,
        sog: bool,
    ) -> Result<()> {
        let data = self.into_data();
        let n = data.num_splats();
        let scene = Scene::new(&data)?;
        if sog {
            log_splats_sog_at(rec, &scene, false)?;
        } else {
            log_splats_raw_gaussian_at(rec, &scene, false)?;
        }
        rec.log(format!("{STATS_PREFIX}/splats"), &Scalars::single(n as f64))?;
        rec.log(format!("{STATS_PREFIX}/step_ms"), &Scalars::single(step_ms))?;
        rec.log(
            format!("{STATS_PREFIX}/steps"),
            &Scalars::single(steps as f64),
        )?;
        Ok(())
    }
}

#[derive(serde::Serialize)]
pub struct SogCompressionStats {
    pub splats: usize,
    pub raw_bytes: u64,
    pub sog_bytes: u64,
    pub compression_ratio: f64,
}

fn gaussian_rows(
    scene: &Scene<'_>,
    rows: impl Iterator<Item = usize> + Clone,
) -> rerun::GaussianSplats3D {
    rerun::GaussianSplats3D::new(rows.clone().map(|i| scene.means[i]))
        .with_scales(rows.clone().map(|i| scene.scales[i].map(f32::exp)))
        .with_quaternions(rows.clone().map(|i| {
            let [w, x, y, z] = scene.rotation(i);
            Quaternion::from_xyzw([x, y, z, w])
        }))
        .with_colors(rows.map(|i| {
            let [r, g, b] = scene.sh[i * scene.stride]
                .map(|x| ((0.5 + 0.2820948 * x).clamp(0., 1.) * 255.).round() as u8);
            rerun::Color::from_unmultiplied_rgba(r, g, b, scene.alpha(i))
        }))
}

pub fn log_splats_raw_gaussian(rec: &RecordingStream, scene: &Scene<'_>) -> Result<()> {
    log_splats_raw_gaussian_at(rec, scene, true)
}

pub fn log_splats_raw_gaussian_at(
    rec: &RecordingStream,
    scene: &Scene<'_>,
    is_static: bool,
) -> Result<()> {
    log_raw_entity(rec, scene, is_static, MAP_ENTITY)
}

pub(crate) fn log_raw_entity(
    rec: &RecordingStream,
    scene: &Scene<'_>,
    is_static: bool,
    entity: &str,
) -> Result<()> {
    let mut rows = gaussian_rows(scene, 0..scene.means.len());
    if scene.degree > 0 {
        rows = rows
            .with_spherical_harmonics_degree(scene.degree)
            .with_sh_coefficients(scene.sh.chunks_exact(scene.stride).map(|sh| {
                let mut coefficients = [[0.; 3]; 15];
                coefficients[..sh.len() - 1].copy_from_slice(&sh[1..]);
                coefficients
            }));
    }
    if is_static {
        rec.log_static(entity, &rows)?;
    } else {
        rec.log(entity, &rows)?;
    }
    Ok(())
}

pub fn log_splats_sog(rec: &RecordingStream, scene: &Scene<'_>) -> Result<()> {
    log_splats_sog_at(rec, scene, true)
}

pub fn log_splats_sog_at(rec: &RecordingStream, scene: &Scene<'_>, is_static: bool) -> Result<()> {
    log_sog_entity(rec, scene, is_static, MAP_ENTITY)
}

pub(crate) fn log_sog_entity(
    rec: &RecordingStream,
    scene: &Scene<'_>,
    is_static: bool,
    entity: &str,
) -> Result<()> {
    use rerun::external::arrow::array::{StringArray, UInt8Array};
    use rerun::{AsComponents, ComponentDescriptor, ComponentIdentifier, SerializedComponentBatch};
    use std::sync::Arc;

    let encoded = scene.encode()?;
    let n = encoded.order.len();
    let step = n.div_ceil(16_384).max((n / 128).min(48));
    let preview = gaussian_rows(
        scene,
        encoded.order.iter().step_by(step).map(|&i| i as usize),
    );
    let mut batches = preview.as_serialized_batches();
    let descriptor = |field| {
        let archetype = "SogSplats3D".into();
        ComponentDescriptor::partial(ComponentIdentifier::from_archetype_field(archetype, field))
            .with_archetype(archetype)
    };
    for (field, value) in [("format", "sog/2"), ("meta", encoded.meta.as_str())] {
        batches.push(SerializedComponentBatch {
            descriptor: descriptor(field),
            array: Arc::new(StringArray::from(vec![value])),
        });
    }
    for (field, bytes) in encoded.planes {
        batches.push(SerializedComponentBatch {
            descriptor: descriptor(field),
            array: Arc::new(UInt8Array::from(bytes)),
        });
    }
    rec.log_serialized_batches(entity, is_static, batches)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        camera::FrameCamera,
        frame::{DepthObservation, FrameSplit},
    };
    use exoego_reader::Segment;
    use glam::{Quat, Vec3};
    use rerun::{ComponentIdentifier, TimelineName};

    #[tokio::test]
    async fn log_frame_stream_uses_source_pinhole_and_separates_mismatched_depth() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("live-splat-pinhole-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("downscaled.rrd");
        let source_cam = FrameCamera::pinhole(1440, 1920, 1600.0, 1600.0, 720.0, 960.0)?;
        let train_cam = FrameCamera::pinhole(720, 960, 800.0, 800.0, 360.0, 480.0)?;
        let depth_cam = FrameCamera::pinhole(192, 256, 214.0, 214.0, 96.0, 128.0)?;
        let frame = PosedFrame {
            frame_id: 0,
            seq_index: 0,
            timestamp_ns: 0,
            split: FrameSplit::Train,
            rgb: vec![0u8; 720 * 960 * 3],
            camera: train_cam,
            source_camera: Some(source_cam),
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            depth: Some(DepthObservation {
                depth_m: vec![1.0; 192 * 256],
                camera: depth_cam,
                rgb_t_depth: Mat4::IDENTITY,
                confidence: None,
                min_confidence: 0,
                min_depth_m: 0.1,
                max_depth_m: 10.0,
            }),
            normal: None,
            sparse_points: None,
            pose_source: "test".into(),
        };
        {
            let rec = open_rrd(&path)?;
            log_frame_stream(&rec, &frame, 0, None, true)?;
            rec.flush_blocking()?;
        }

        let mut seg = Segment::open_local(std::slice::from_ref(&path)).await?;
        let res_comp = ComponentIdentifier::from_static_str("Pinhole:resolution");
        let k_comp = ComponentIdentifier::from_static_str("Pinhole:image_from_camera");
        let tl = TimelineName::from(VIDEO_TIMELINE);
        let mut rgb_res = None;
        let mut rgb_k = None;
        let ids = seg.temporal_ids_in(
            &[(PINHOLE_ENTITY, res_comp), (PINHOLE_ENTITY, k_comp)],
            VIDEO_TIMELINE,
            (i64::MIN, i64::MAX),
        );
        seg.fetch(&ids, |chunk| {
            for (_, v) in chunk
                .iter_component_indices(tl, res_comp)
                .zip(chunk.iter_slices::<[f32; 2]>(res_comp))
            {
                if let Some(&r) = v.first() {
                    rgb_res = Some(r);
                }
            }
            for (_, v) in chunk
                .iter_component_indices(tl, k_comp)
                .zip(chunk.iter_slices::<[f32; 9]>(k_comp))
            {
                if let Some(&k) = v.first() {
                    rgb_k = Some(k);
                }
            }
            Ok(())
        })
        .await?;
        assert_eq!(rgb_res, Some([1440.0, 1920.0]));
        let k = rgb_k.expect("expected Pinhole:image_from_camera");
        assert!((k[0] - 1600.0).abs() < 1e-4 && (k[6] - 720.0).abs() < 1e-4);

        // Coincident-extrinsic depth with different resolution must use DEPTH_PINHOLE_ENTITY, not PINHOLE_ENTITY.
        let cols = seg.columns();
        assert!(
            cols.iter()
                .any(|(e, c)| e == &format!("{DEPTH_PINHOLE_ENTITY}/depth") && c == "DepthImage:buffer"),
            "mismatched-resolution depth should log under {DEPTH_PINHOLE_ENTITY}/depth"
        );
        assert!(
            !cols
                .iter()
                .any(|(e, _)| e == &format!("{PINHOLE_ENTITY}/depth")),
            "mismatched-resolution depth must not share {PINHOLE_ENTITY}"
        );
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
