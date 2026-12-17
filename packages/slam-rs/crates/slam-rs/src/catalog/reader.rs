//! Read any `exoego:v2` segment from a Rerun catalog (`GetRrdManifest` + `FetchChunks`) or local
//! `.rrd` recording(s), resolving static and articulated named-frame camera-to-IMU extrinsics.

use std::path::PathBuf;

use super::extrinsics::{load_extrinsics, se3_to_row_major, tf_components};
use super::source::{LocalRrd, Segment, chunk_span};
use super::statics::{
    Statics, WORLD, applied_imu_shift_ns, gravity_ms2, imu_t_rig, numbers, optional_number,
    optional_string, stored_transform,
};
use super::{
    Frameset, ImuRow, LayoutColumn, RigLayout, VideoCodec, frameset_tolerance_ns, imu_t_cam,
    match_framesets, pair_imu, rig_layout, select_cameras,
};
use crate::calib::{
    Calibration, CameraParts, ImuParts,
    catalog::{CameraStatics, ImuStatics, row_major_pose},
};
use crate::lie::Se3;
use anyhow::{Context, Result, bail, ensure};
use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, ListArray, UInt8Array};
use exoego_reader::intrinsics::{
    StaticIntrinsics as Intrinsics, load_static_intrinsics as load_intrinsics,
};
use re_chunk::{Chunk, ChunkId, ComponentIdentifier, EntityPath};
use re_entity_db::EntityDb;
use re_log_types::{StoreId, StoreKind};

const DEFAULT_TIMELINE: &str = "video_time";
const FALLBACK_TIMELINE: &str = "robot_time";

/// Reading options shared by catalog segments and local `.rrd` recordings.
#[derive(Debug, Clone)]
pub struct ReadOptions {
    pub cameras: Option<Vec<String>>,
    pub downscale: u32,
    pub rig: Option<String>,
    pub imu: Option<String>,
    /// Timeline of a local `.rrd` (defaults to `video_time`, falling back to `robot_time`). A catalog segment is
    /// always read on `video_time`.
    pub timeline: Option<String>,
    /// Noise model override: gyro/accel noise densities, then gyro/accel bias random walks.
    pub imu_noise: Option<[f64; 4]>,
    pub imu_time_shift_ns: Option<i64>,
    pub limit: Option<usize>,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            cameras: None,
            downscale: 1,
            rig: None,
            imu: None,
            timeline: None,
            imu_noise: None,
            imu_time_shift_ns: None,
            limit: None,
        }
    }
}

/// Read one `exoego:v2` segment of a Rerun catalog dataset.
#[derive(Debug, Clone)]
pub struct CatalogRequest {
    pub url: String,
    pub dataset: String,
    pub segment: String,
    pub options: ReadOptions,
}

/// Read an `exoego:v2` recording from one or more local `.rrd` files (stacked layers).
#[derive(Debug, Clone)]
pub struct RrdRequest {
    pub paths: Vec<PathBuf>,
    pub options: ReadOptions,
}

pub struct Packet {
    pub t: i64,
    pub data: arrow::buffer::ScalarBuffer<u8>,
    /// Explicit `VideoStream:is_keyframe` flag from the recording when present.
    pub is_keyframe: Option<bool>,
}

pub struct SegmentRead {
    /// The catalog segment id, or the first `.rrd` file's stem.
    pub segment_id: String,
    pub cameras: Vec<String>,
    pub rig_cameras: usize,
    pub calibration: Calibration<f64>,
    pub imu: Vec<ImuRow>,
    pub framesets: Vec<Frameset>,
    pub frame_t_ns: Vec<i64>,
    /// Encoded video packets per camera (empty when [`Self::raw_luma`] is `Some`).
    pub videos: Vec<Vec<Packet>>,
    pub codecs: Vec<VideoCodec>,
    /// Native un-downscaled camera resolutions `[width, height]` matching [`Self::videos`].
    pub source_resolution_wh: Vec<[u32; 2]>,
    /// Lossless raw 8-bit luma frames per camera (`cam_NN/pinhole/luma`), when present.
    pub raw_luma: Option<Vec<Vec<Packet>>>,
    /// Per-frameset `T_imu_cam` (`framesets x cameras`) when the rig has articulated/temporal extrinsics.
    pub frame_extrinsics: Option<Vec<Vec<Se3<f64>>>>,
}

/// Decomposed [`SegmentRead`] ready for callers to attach a decoded [`crate::replay::PixelSource`].
pub struct SegmentParts {
    pub clip: crate::replay::Clip,
    pub calibration: Calibration<f64>,
    pub imu: Vec<ImuRow>,
    pub videos: Vec<Vec<Packet>>,
    pub raw_luma: Option<Vec<Vec<Packet>>>,
    pub framesets: Vec<Frameset>,
    pub codecs: Vec<VideoCodec>,
    pub source_resolution_wh: Vec<[u32; 2]>,
    pub cameras: Vec<String>,
    pub rig_cameras: usize,
    pub frame_extrinsics: Option<Vec<Vec<Se3<f64>>>>,
}

impl SegmentRead {
    /// Convert into a replay [`crate::replay::Clip`] plus raw tracks, calibration, and any per-frame extrinsics.
    pub fn into_parts(self) -> SegmentParts {
        let resolution_wh: Vec<(usize, usize)> = self
            .calibration
            .resolution
            .iter()
            .map(|&[w, h]| (w as usize, h as usize))
            .collect();
        let clip = crate::replay::Clip {
            segment_id: self.segment_id,
            num_cameras: self.cameras.len(),
            framesets: self.frame_t_ns.len(),
            frame_t_ns: self.frame_t_ns,
            resolution_wh,
        };
        SegmentParts {
            clip,
            calibration: self.calibration,
            imu: self.imu,
            videos: self.videos,
            raw_luma: self.raw_luma,
            framesets: self.framesets,
            codecs: self.codecs,
            source_resolution_wh: self.source_resolution_wh,
            cameras: self.cameras,
            rig_cameras: self.rig_cameras,
            frame_extrinsics: self.frame_extrinsics,
        }
    }
}

/// Infer whether a compressed Annex B (H.264/H.265) or low-overhead OBU (AV1) sample is a keyframe
/// when `VideoStream:is_keyframe` is absent from the source recording.
pub fn infer_is_keyframe(codec: VideoCodec, data: &[u8]) -> bool {
    match codec {
        VideoCodec::H264 => iter_annex_b_nals(data).any(|nal| (nal[0] & 0x1F) == 5),
        VideoCodec::H265 => {
            iter_annex_b_nals(data).any(|nal| (16..=21).contains(&((nal[0] >> 1) & 0x3F)))
        }
        VideoCodec::Av1 => av1_has_sequence_header(data),
    }
}

fn iter_annex_b_nals(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut nals = Vec::new();
    let mut i = 0usize;
    let mut start: Option<usize> = None;
    while i + 2 < data.len() {
        let sc_len = if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            3
        } else if i + 3 < data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            4
        } else {
            0
        };
        if sc_len > 0 {
            if let Some(s) = start
                && i > s
            {
                nals.push(&data[s..i]);
            }
            i += sc_len;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start
        && data.len() > s
    {
        nals.push(&data[s..]);
    }
    nals.into_iter()
}

fn av1_has_sequence_header(data: &[u8]) -> bool {
    let mut i = 0usize;
    while i < data.len() {
        let header = data[i];
        i += 1;
        let obu_type = (header >> 3) & 0x0F;
        if obu_type == 1 {
            return true;
        }
        let has_ext = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        if has_ext {
            if i >= data.len() {
                break;
            }
            i += 1;
        }
        if !has_size {
            break;
        }
        let mut size: usize = 0;
        let mut shift = 0u32;
        let mut valid = false;
        while i < data.len() && shift < 56 {
            let b = data[i];
            i += 1;
            size |= usize::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                valid = true;
                break;
            }
            shift += 7;
        }
        if !valid || i + size > data.len() {
            break;
        }
        i += size;
    }
    false
}

fn to_replay_codec(codec: VideoCodec) -> crate::replay::ReplayVideoCodec {
    match codec {
        VideoCodec::H264 => crate::replay::ReplayVideoCodec::H264,
        VideoCodec::H265 => crate::replay::ReplayVideoCodec::H265,
        VideoCodec::Av1 => crate::replay::ReplayVideoCodec::Av1,
    }
}

impl SegmentParts {
    /// Build a [`crate::replay::ReplayInput`] from raw luma or encoded video packets, preserving the
    /// original compressed `VideoStream` packets zero-copy on `video_tracks` when present.
    #[cfg(feature = "catalog-decode")]
    pub fn into_replay_input(
        self,
        downscale: u32,
        pref: super::decode::DecoderPref,
        streaming: bool,
    ) -> std::result::Result<crate::replay::ReplayInput, String> {
        let frameset_bytes = self.clip.frameset_bytes();
        let downscale = downscale.max(1);
        let cam_offset = self.calibration.cam_time_offset_ns;
        let video_tracks = if self.raw_luma.is_none() && !self.videos.is_empty() {
            self.videos
                .iter()
                .enumerate()
                .map(|(cam, packets)| {
                    let codec = self.codecs[cam];
                    let resolution_wh = self.source_resolution_wh.get(cam).copied().unwrap_or_else(
                        || {
                            let (w, h) = self.clip.resolution_wh[cam];
                            [(w as u32) * downscale, (h as u32) * downscale]
                        },
                    );
                    let out_packets = packets
                        .iter()
                        .map(|pkt| crate::replay::ReplayVideoPacket {
                            t_ns: pkt.t.saturating_add(cam_offset),
                            data: bytes::Bytes::from_owner(pkt.data.clone()),
                            is_keyframe: pkt
                                .is_keyframe
                                .unwrap_or_else(|| infer_is_keyframe(codec, pkt.data.as_ref())),
                        })
                        .collect();
                    crate::replay::ReplayVideoTrack {
                        codec: to_replay_codec(codec),
                        resolution_wh,
                        downscale,
                        packets: out_packets,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let pixels = if let Some(luma) = self.raw_luma {
            super::raw_luma::pack_raw_luma(
                &luma,
                &self.framesets,
                &self.clip.resolution_wh,
                downscale,
            )?
        } else if streaming {
            let reader = super::decode::spawn_streaming_decoder(
                self.videos,
                self.framesets,
                self.codecs,
                self.clip.resolution_wh.clone(),
                downscale,
                pref,
            )?;
            crate::replay::PixelSource::from_reader(reader, frameset_bytes)
        } else {
            let bytes = super::decode::decode_to_memory(
                &self.videos,
                &self.framesets,
                &self.codecs,
                &self.clip.resolution_wh,
                downscale,
                pref,
            )?;
            crate::replay::PixelSource::Memory(bytes)
        };
        Ok(crate::replay::ReplayInput {
            clip: self.clip,
            calibration: self.calibration,
            imu: self.imu,
            pixels,
            frame_extrinsics: self.frame_extrinsics,
            video_tracks,
        })
    }
}

pub fn read(request: &CatalogRequest) -> Result<SegmentRead> {
    read_from(Location::Catalog(request), &request.options)
}

/// Read an `exoego:v2` recording from one or more local `.rrd` files (stacked layers).
pub fn read_rrd(request: &RrdRequest) -> Result<SegmentRead> {
    ensure!(
        !request.paths.is_empty(),
        "at least one .rrd path is required"
    );
    read_from(Location::Rrd(&request.paths), &request.options)
}

enum Location<'a> {
    Catalog(&'a CatalogRequest),
    Rrd(&'a [PathBuf]),
}

fn read_from(location: Location<'_>, options: &ReadOptions) -> Result<SegmentRead> {
    ensure!(options.limit != Some(0), "--max-framesets must be positive");
    ensure!(options.downscale >= 1, "--downscale must be at least 1");
    let mut runtime = match location {
        Location::Catalog(_) => {
            let mut builder = tokio::runtime::Builder::new_multi_thread();
            builder.worker_threads(2);
            builder
        }
        Location::Rrd(_) => tokio::runtime::Builder::new_current_thread(),
    };
    runtime.enable_all().build()?.block_on(async {
        let (mut segment, context, segment_id) = match location {
            Location::Catalog(request) => (
                Segment::open_remote(&request.url, &request.dataset, &request.segment).await?,
                format!("{}/{}", request.dataset, request.segment),
                request.segment.clone(),
            ),
            Location::Rrd(paths) => (
                Segment::Local(LocalRrd::open(paths).await?),
                paths[0].display().to_string(),
                paths[0]
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("rrd")
                    .to_owned(),
            ),
        };
        read_segment(&mut segment, options, &context, segment_id).await
    })
}

fn choose_timeline(
    segment: &Segment,
    entity: &str,
    component: &'static str,
    requested: Option<&str>,
) -> Result<String> {
    if let Some(tl) = requested {
        return Ok(tl.to_owned());
    }
    if !segment
        .temporal_chunks(entity, DEFAULT_TIMELINE, component)
        .is_empty()
    {
        return Ok(DEFAULT_TIMELINE.to_owned());
    }
    if !segment
        .temporal_chunks(entity, FALLBACK_TIMELINE, component)
        .is_empty()
    {
        return Ok(FALLBACK_TIMELINE.to_owned());
    }
    bail!("{entity}: no {component} samples on {DEFAULT_TIMELINE} or {FALLBACK_TIMELINE}");
}

async fn read_segment(
    segment: &mut Segment,
    options: &ReadOptions,
    context: &str,
    segment_id: String,
) -> Result<SegmentRead> {
    let columns = segment.columns();
    let layout = rig_layout(
        &columns
            .iter()
            .map(|(entity, component)| LayoutColumn { entity, component })
            .collect::<Vec<_>>(),
        options.rig.as_deref(),
        options.imu.as_deref(),
    )?;
    let (statics, mut tf_db) = load_statics(segment, &layout).await?;
    let names: Vec<Option<String>> = layout
        .cameras
        .iter()
        .map(|camera| optional_string(&statics, &format!("{camera}:name")))
        .collect::<Result<_>>()?;
    let fed: Vec<String> = select_cameras(&layout.cameras, &names, options.cameras.as_deref())?
        .into_iter()
        .map(|i| layout.cameras[i].clone())
        .collect();

    let luma_paths: Vec<String> = fed.iter().map(|c| RigLayout::luma(c)).collect();
    let video_paths: Vec<String> = fed.iter().map(|c| RigLayout::video(c)).collect();
    let use_luma = luma_paths
        .iter()
        .all(|p| columns.iter().any(|(e, c)| e == p && c == "Image:buffer"));
    let (track_paths, track_component) = if use_luma {
        (&luma_paths, "Image:buffer")
    } else {
        (&video_paths, "VideoStream:sample")
    };
    let requested_timeline = match segment {
        Segment::Remote { .. } => Some(DEFAULT_TIMELINE),
        Segment::Local(_) => options.timeline.as_deref(),
    };
    let timeline = choose_timeline(
        segment,
        &track_paths[0],
        track_component,
        requested_timeline,
    )?;
    let codecs = if use_luma {
        Vec::new()
    } else {
        video_paths
            .iter()
            .map(|path| {
                let fourcc =
                    numbers::<1>(&statics, &format!("{path}:VideoStream:codec"))?[0] as u32;
                VideoCodec::from_fourcc(fourcc).with_context(|| path.clone())
            })
            .collect::<Result<Vec<_>>>()?
    };

    let (mut tracks, sets) = load_packet_tracks(
        segment,
        track_paths,
        track_component,
        &timeline,
        options.limit,
    )
    .await?;
    let window = (sets[0].0, sets[sets.len() - 1].0);
    let intrinsics = load_intrinsics(segment, &statics, &fed, &timeline, window).await?;
    let imu_rate_hz = imu_rate_hz(segment, &statics, &layout.imu, &timeline)?;

    let raw_frame_t_ns: Vec<i64> = sets.iter().map(|s| s.0).collect();
    let resolved = load_extrinsics(
        segment,
        &statics,
        &mut tf_db,
        &layout,
        &fed,
        &timeline,
        &raw_frame_t_ns,
    )
    .await?;
    let (resolved_static_t_i_c, frame_extrinsics) = match resolved {
        Some(r) => (Some(r.static_t_i_c), r.per_frame_t_i_c),
        None => (None, None),
    };

    let calibration = calibration(
        &statics,
        &layout,
        &intrinsics,
        resolved_static_t_i_c.as_deref(),
        imu_rate_hz,
        options,
    )
    .with_context(|| format!("{context}: catalog calibration"))?;
    let imu = load_imu(
        segment,
        &layout.imu,
        &sets,
        &calibration,
        track_paths,
        track_component,
        &timeline,
    )
    .await?;
    let frame_t_ns = sets
        .iter()
        .map(|s| {
            s.0.checked_add(calibration.cam_time_offset_ns)
                .context("camera timestamp overflow")
        })
        .collect::<Result<Vec<_>>>()?;
    for (camera, track) in tracks.iter_mut().enumerate() {
        track.truncate(sets[sets.len() - 1].1[camera] + 1);
    }
    let source_resolution_wh: Vec<[u32; 2]> = intrinsics
        .iter()
        .map(|i| i.resolution_wh.map(|v| v as u32))
        .collect();
    let (videos, raw_luma) = if use_luma {
        (Vec::new(), Some(tracks))
    } else {
        (tracks, None)
    };
    Ok(SegmentRead {
        segment_id,
        cameras: fed,
        rig_cameras: layout.cameras.len(),
        calibration,
        imu,
        framesets: sets,
        frame_t_ns,
        videos,
        codecs,
        source_resolution_wh,
        raw_luma,
        frame_extrinsics,
    })
}

async fn load_statics(segment: &mut Segment, layout: &RigLayout) -> Result<(Statics, EntityDb)> {
    let mut entities = vec![WORLD.to_owned(), layout.rig.clone(), layout.imu.clone()];
    for camera in &layout.cameras {
        entities.extend([
            camera.clone(),
            format!("{camera}/pinhole"),
            RigLayout::video(camera),
        ]);
    }
    entities.extend(segment.entities_under(&layout.rig, None, &tf_components()));
    entities.sort();
    entities.dedup();
    let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "slam_rs_tf"));
    let statics = exoego_reader::statics::load_statics(segment, &entities, &mut db).await?;
    Ok((statics, db))
}

async fn load_packet_tracks(
    segment: &mut Segment,
    track_paths: &[String],
    component: &'static str,
    timeline: &str,
    limit: Option<usize>,
) -> Result<(Vec<Vec<Packet>>, Vec<Frameset>)> {
    let mut index: Vec<(i64, ChunkId)> = Vec::new();
    for path in track_paths {
        let chunks = segment.temporal_chunks(path, timeline, component);
        ensure!(
            !chunks.is_empty(),
            "{path}: no {component} samples on {timeline}"
        );
        index.extend(chunks.into_iter().map(|(start, _, _, id)| (start, id)));
    }
    index.sort();
    let track_entities: Vec<EntityPath> = track_paths
        .iter()
        .map(|p| EntityPath::from(p.as_str()))
        .collect();
    let mut tracks: Vec<Vec<Packet>> = track_paths.iter().map(|_| Vec::new()).collect();
    let mut sets = Vec::new();
    for start in (0..index.len()).step_by(64) {
        let end = (start + 64).min(index.len());
        let ids: Vec<ChunkId> = index[start..end].iter().map(|(_, id)| *id).collect();
        segment
            .fetch(&ids, |chunk| {
                let camera = track_entities
                    .iter()
                    .position(|p| p == chunk.entity_path())
                    .context("unexpected camera track entity")?;
                let keyframe_col = (component == "VideoStream:sample").then(|| {
                    chunk
                        .components()
                        .get(ComponentIdentifier::from("VideoStream:is_keyframe"))
                });
                let keyframe_col = keyframe_col.flatten();
                for (row_idx, t, samples) in rows_indexed(&chunk, timeline, component)? {
                    let bytes = extract_bytes(&samples)?;
                    let is_keyframe = keyframe_col
                        .filter(|col| col.list_array.is_valid(row_idx))
                        .and_then(|col| {
                            let val = col.list_array.value(row_idx);
                            val.as_any()
                                .downcast_ref::<BooleanArray>()
                                .filter(|arr| !arr.is_empty() && arr.is_valid(0))
                                .map(|arr| arr.value(0))
                        });
                    tracks[camera].push(Packet {
                        t,
                        data: bytes,
                        is_keyframe,
                    });
                }
                Ok(())
            })
            .await?;
        if let Some(n) = limit {
            let tolerance;
            (sets, tolerance) = sorted_framesets(&mut tracks)?;
            let horizon = sets.get(n - 1).map(|set| set.0 + 2 * tolerance);
            if horizon.is_some_and(|h| end == index.len() || index[end].0 > h) {
                break;
            }
        }
    }
    if let Some(n) = limit {
        sets.truncate(n);
    } else {
        (sets, _) = sorted_framesets(&mut tracks)?;
    }
    ensure!(!sets.is_empty(), "no complete framesets");
    Ok((tracks, sets))
}

fn extract_bytes(value: &ArrayRef) -> Result<arrow::buffer::ScalarBuffer<u8>> {
    if let Some(bytes) = value.as_any().downcast_ref::<UInt8Array>() {
        return Ok(bytes.values().clone());
    }
    if let Some(list) = value.as_any().downcast_ref::<ListArray>() {
        ensure!(list.len() == 1, "expected one byte buffer per row");
        let inner = list.value(0);
        let bytes = inner
            .as_any()
            .downcast_ref::<UInt8Array>()
            .context("sample must contain uint8 bytes")?;
        return Ok(bytes.values().clone());
    }
    bail!(
        "expected uint8 buffer or list of uint8 buffers, got {:?}",
        value.data_type()
    );
}

fn imu_rate_hz(segment: &Segment, statics: &Statics, imu: &str, timeline: &str) -> Result<f64> {
    if let Some(rate) = optional_number(statics, &format!("{imu}:simplecv.ImuCalibration:rate_hz"))?
    {
        return Ok(rate);
    }
    let (span, rows) =
        chunk_span(&segment.temporal_chunks(&format!("{imu}/gyro"), timeline, "Scalars:scalars"))
            .context("IMU has no gyro samples")?;
    ensure!(
        rows > 1 && span > 0,
        "{imu}: too few gyro samples to tell their rate"
    );
    Ok((rows - 1) as f64 * 1e9 / span as f64)
}

async fn load_imu(
    segment: &mut Segment,
    imu: &str,
    sets: &[Frameset],
    calibration: &Calibration<f64>,
    track_paths: &[String],
    track_component: &'static str,
    timeline: &str,
) -> Result<Vec<ImuRow>> {
    let (first, last) = (sets[0].0, sets[sets.len() - 1].0);
    // The Python feed reads two frame periods and two IMU periods either side.
    let period_ns = if sets.len() > 1 {
        1_000_000_000
            / (((sets.len() - 1) as f64 * 1e9 / (last - first) as f64).round() as i64).max(1)
    } else {
        let (span, rows) =
            chunk_span(&segment.temporal_chunks(&track_paths[0], timeline, track_component))
                .unwrap_or((0, 0));
        ensure!(
            rows > 1 && span > 0,
            "one frame gives no frame period for the IMU window"
        );
        span / (rows - 1) as i64
    };
    let margin = (2 * period_ns + 2 * (1e9 / calibration.imu_update_rate) as i64).max(2_000_000);
    let (low, high) = (first - margin, last + margin);
    let (gyro_path, accel_path) = (format!("{imu}/gyro"), format!("{imu}/accel"));
    let gyro_entity = EntityPath::from(gyro_path.as_str());
    let ids = segment.temporal_ids_in(
        &[
            (&gyro_path, ComponentIdentifier::from("Scalars:scalars")),
            (&accel_path, ComponentIdentifier::from("Scalars:scalars")),
        ],
        timeline,
        (low, high),
    );
    let (mut gyro, mut accel) = (Vec::new(), Vec::new());
    segment
        .fetch(&ids, |chunk| {
            let target = if chunk.entity_path() == &gyro_entity {
                &mut gyro
            } else {
                &mut accel
            };
            for (t, values) in rows(&chunk, timeline, "Scalars:scalars")? {
                if !(low..=high).contains(&t) {
                    continue;
                }
                let values = values
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .context("IMU must be float64")?;
                ensure!(
                    values.len() == 3 && values.values().iter().all(|x| x.is_finite()),
                    "invalid IMU vector"
                );
                target.push((t, [values.value(0), values.value(1), values.value(2)]));
            }
            Ok(())
        })
        .await?;
    let mut imu = pair_imu(gyro, accel)?;
    ensure!(!imu.is_empty(), "no IMU samples");
    for row in &mut imu {
        row.t_ns = row
            .t_ns
            .checked_add(calibration.cam_time_offset_ns)
            .context("IMU timestamp overflow")?;
    }
    Ok(imu)
}

fn rows_indexed<'a>(
    chunk: &'a Chunk,
    timeline: &str,
    component: &'static str,
) -> Result<impl Iterator<Item = (usize, i64, ArrayRef)> + 'a> {
    let times = chunk
        .timelines()
        .iter()
        .find(|(t, _)| t.as_str() == timeline)
        .map(|(_, col)| col)
        .with_context(|| format!("chunk missing {timeline}"))?
        .times_raw();
    let comp = ComponentIdentifier::from(component);
    Ok(chunk
        .components()
        .get(comp)
        .into_iter()
        .flat_map(move |column| {
            times
                .iter()
                .enumerate()
                .filter(|(index, _)| column.list_array.is_valid(*index))
                .map(move |(index, &t)| (index, t, column.list_array.value(index)))
        }))
}

fn rows<'a>(
    chunk: &'a Chunk,
    timeline: &str,
    component: &'static str,
) -> Result<impl Iterator<Item = (i64, ArrayRef)> + 'a> {
    Ok(rows_indexed(chunk, timeline, component)?.map(|(_, t, arr)| (t, arr)))
}

/// Sort each camera's packets, then match framesets with the tolerance their stamps imply.
fn sorted_framesets(videos: &mut [Vec<Packet>]) -> Result<(Vec<Frameset>, i64)> {
    for video in &mut *videos {
        video.sort_by_key(|p| p.t);
        ensure!(
            video.windows(2).all(|p| p[0].t < p[1].t),
            "duplicate video timestamps"
        );
    }
    if videos.iter().any(Vec::is_empty) {
        return Ok((Vec::new(), 0));
    }
    let times: Vec<Vec<i64>> = videos
        .iter()
        .map(|v| v.iter().map(|p| p.t).collect())
        .collect();
    let cameras: Vec<&[i64]> = times.iter().map(Vec::as_slice).collect();
    let tolerance = frameset_tolerance_ns(&cameras)?;
    Ok((match_framesets(&cameras, tolerance)?, tolerance))
}

fn calibration(
    statics: &Statics,
    layout: &RigLayout,
    intrinsics: &[Intrinsics],
    resolved_t_i_c: Option<&[Se3<f64>]>,
    imu_rate_hz: f64,
    options: &ReadOptions,
) -> Result<Calibration<f64>> {
    let static_imu_t_rig = match resolved_t_i_c {
        None => imu_t_rig(statics, layout)?,
        Some(_) => super::IDENTITY,
    };
    let mut parts = Vec::new();
    for (index, intrinsics) in intrinsics.iter().enumerate() {
        let entity = &intrinsics.camera;
        let camera_imu_t_cam = match resolved_t_i_c {
            Some(resolved) => se3_to_row_major(&resolved[index]),
            None => {
                let (r, t) = stored_transform(statics, entity)?
                    .with_context(|| format!("{entity} has no Transform3D (rig_T_cam)"))?
                    .child_from_parent()?;
                imu_t_cam(&static_imu_t_rig, &row_major_pose(&r, &t))
            }
        };
        let radius = optional_number(statics, &format!("{entity}:distortion_valid_radius"))?;
        let readout = optional_number(statics, &format!("{entity}:rolling_shutter_readout_s"))?;
        // The pose is `camera_imu_t_cam`, set below; the statics carry an identity in its place.
        let mut camera = CameraParts::from_catalog_statics(
            index,
            &CameraStatics {
                resolution_wh: intrinsics.resolution_wh,
                image_from_camera: intrinsics.image_from_camera,
                transform_mat3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                transform_translation: [0.0; 3],
                transform_relation: 2,
                distortion_model: intrinsics.distortion_model.clone(),
                distortion_coefficients: intrinsics.coefficients.clone(),
                distortion_valid_radius: radius,
                rolling_shutter_readout_s: readout,
            },
            i64::from(options.downscale),
        )?;
        camera.imu_t_cam_row_major = camera_imu_t_cam;
        parts.push(camera);
    }
    let imu = &layout.imu;
    let noise_fields = [
        "gyro_noise_density",
        "accel_noise_density",
        "gyro_bias_random_walk",
        "accel_bias_random_walk",
    ];
    let (mut noise, mut missing) = ([0.0; 4], Vec::new());
    for (i, name) in noise_fields.iter().enumerate() {
        let key = format!("{imu}:simplecv.ImuCalibration:{name}");
        match optional_number(statics, &key)?.or_else(|| options.imu_noise.map(|g| g[i])) {
            Some(v) => noise[i] = v,
            None => missing.push(*name),
        }
    }
    ensure!(
        missing.is_empty(),
        "{imu} states no {}: the segment has no complete noise model; state one with --imu-noise <gyro_noise_density>,<accel_noise_density>,<gyro_bias_random_walk>,<accel_bias_random_walk>",
        missing.join(", ")
    );
    let shift = match applied_imu_shift_ns(statics, imu)?.or(options.imu_time_shift_ns) {
        Some(shift) => shift,
        None => bail!(
            "{imu} states no applied time shift ({imu}:simplecv.ImuTimeShift:applied_ns); state the one its conversion applied with --imu-time-shift-ns (0 when none was)"
        ),
    };
    let imu_parts = ImuParts::from_catalog_statics(&ImuStatics {
        rate_hz: Some(imu_rate_hz),
        gyro_noise_density: Some(noise[0]),
        accel_noise_density: Some(noise[1]),
        gyro_bias_random_walk: Some(noise[2]),
        accel_bias_random_walk: Some(noise[3]),
        applied_time_shift_ns: shift,
        gravity_ms2: gravity_ms2(statics, imu)?,
    })?;
    Ok(Calibration::from_catalog_parts(&parts, &imu_parts)?)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use arrow::array::{Int64Array, StringArray};
    use nalgebra::Vector3;
    use re_chunk::TimeInt;
    use re_log_msg::LogMsg;

    use super::*;
    use crate::lie::So3;

    fn write_synthetic_rrd(path: &Path, include_imu_shift: bool) -> Result<()> {
        use re_chunk::{RowId, TimePoint, Timeline};
        use re_log_encoding::Encoder;
        use re_log_types::external::re_types_core::ComponentDescriptor;
        use re_sdk_types::archetypes::{Image, Pinhole, Scalars, Transform3D};
        use re_sdk_types::encodings::Quaternion as RrQuat;

        let desc = ComponentDescriptor::partial;
        let f64_arr = |v: &[f64]| -> ArrayRef { Arc::new(Float64Array::from(v.to_vec())) };
        let str_arr = |v: &[&str]| -> ArrayRef { Arc::new(StringArray::from(v.to_vec())) };
        let i64_arr = |v: &[i64]| -> ArrayRef { Arc::new(Int64Array::from(v.to_vec())) };
        let timeline = Timeline::new_duration("robot_time");
        let tp = |t_ns: i64| TimePoint::from([(timeline, TimeInt::new_temporal(t_ns))]);

        let mut imu_cols: Vec<(ComponentDescriptor, ArrayRef)> = vec![
            (desc("simplecv.ImuCalibration:gyro_noise_density"), f64_arr(&[5e-4])),
            (desc("simplecv.ImuCalibration:accel_noise_density"), f64_arr(&[1.5e-2])),
            (desc("simplecv.ImuCalibration:gyro_bias_random_walk"), f64_arr(&[2.5e-4])),
            (desc("simplecv.ImuCalibration:accel_bias_random_walk"), f64_arr(&[2e-3])),
        ];
        if include_imu_shift {
            imu_cols.push((desc("simplecv.ImuTimeShift:applied_ns"), i64_arr(&[0])));
        }

        let mut chunks: Vec<Chunk> = vec![
            Chunk::builder("/world")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [(desc("simplecv.Gravity:magnitude_ms2"), f64_arr(&[9.794]))],
                )
                .build()?,
            Chunk::builder("/world/rig_00")
                .with_row(
                    RowId::new(),
                    TimePoint::STATIC,
                    [(desc("reference"), str_arr(&["imu_00"]))],
                )
                .build()?,
            Chunk::builder("/world/rig_00/imu_00")
                .with_row(RowId::new(), TimePoint::STATIC, imu_cols)
                .build()?,
            Chunk::builder("/world/rig_00/urdf")
                .with_archetype_auto_row(
                    TimePoint::STATIC,
                    &Transform3D::from_translation([0.0, 0.0, 0.0])
                        .with_parent_frame("tf#/world/rig_00")
                        .with_child_frame("Trunk"),
                )
                .build()?,
        ];
        for (idx, tx) in [(0usize, 0.03_f32), (1usize, -0.03_f32)] {
            let cam = format!("/world/rig_00/cam_{idx:02}");
            chunks.push(
                Chunk::builder(cam.as_str())
                    .with_archetype_auto_row(
                        TimePoint::STATIC,
                        &Transform3D::from_translation([tx, 0.0, 0.1])
                            .with_parent_frame("Head_2")
                            .with_child_frame(format!("tf#{cam}")),
                    )
                    .build()?,
            );
            chunks.push(
                Chunk::builder(cam.as_str())
                    .with_row(
                        RowId::new(),
                        TimePoint::STATIC,
                        [(desc("camera_model"), str_arr(&["pinhole"]))],
                    )
                    .build()?,
            );
            chunks.push(
                Chunk::builder(format!("{cam}/pinhole"))
                    .with_archetype_auto_row(
                        TimePoint::STATIC,
                        &Pinhole::from_focal_length_and_resolution([16.0, 16.0], [16.0, 12.0]),
                    )
                    .build()?,
            );
        }
        let mut joint_b = Chunk::builder("/world/rig_00/urdf/joints");
        for &(t_ns, yaw) in &[(0_i64, 0.0_f64), (100_000_000_i64, 0.4_f64)] {
            let (s, c) = (yaw * 0.5).sin_cos();
            joint_b = joint_b.with_archetype_auto_row(
                tp(t_ns),
                &Transform3D::from_translation_rotation(
                    [0.0, 0.0, 0.25],
                    RrQuat::from_xyzw([0.0, 0.0, s as f32, c as f32]),
                )
                .with_parent_frame("Trunk")
                .with_child_frame("Head_2"),
            );
        }
        chunks.push(joint_b.build()?);

        let (mut gyro_b, mut accel_b) = (
            Chunk::builder("/world/rig_00/imu_00/gyro"),
            Chunk::builder("/world/rig_00/imu_00/accel"),
        );
        for step in 0..=30_i64 {
            let t = tp(step * 5_000_000);
            gyro_b = gyro_b.with_archetype_auto_row(t.clone(), &Scalars::new([0.0, 0.0, 0.01]));
            accel_b = accel_b.with_archetype_auto_row(t, &Scalars::new([0.0, 0.0, 9.794]));
        }
        chunks.extend([gyro_b.build()?, accel_b.build()?]);

        for cam_idx in 0..2_usize {
            let mut img_b = Chunk::builder(format!("/world/rig_00/cam_{cam_idx:02}/pinhole/luma"));
            for (fi, &t_ns) in [0_i64, 50_000_000, 100_000_000].iter().enumerate() {
                let px = (fi * 30 + cam_idx * 7 + 10) as u8;
                img_b = img_b.with_archetype_auto_row(
                    tp(t_ns),
                    &Image::from_l8([px; 16 * 12].as_slice(), [16, 12]),
                );
            }
            chunks.push(img_b.build()?);
        }

        let store_id = StoreId::recording("slam_rs_test", "synthetic_rrd");
        let mut encoder = Encoder::local()?;
        for chunk in &chunks {
            encoder.append(&LogMsg::ArrowMsg(store_id.clone(), chunk.to_arrow_msg()?))?;
        }
        encoder.finish()?;
        std::fs::write(path, encoder.into_inner()?)?;
        Ok(())
    }

    #[test]
    fn read_rrd_round_trips_pinhole_luma_and_re_tf_latest_at_extrinsics() -> Result<()> {
        let path = std::env::temp_dir().join(format!("slam_rs_rrd_roundtrip_{}.rrd", std::process::id()));
        write_synthetic_rrd(&path, true)?;
        let result = read_rrd(&RrdRequest {
            paths: vec![path.clone()],
            options: ReadOptions::default(),
        });
        let _ = std::fs::remove_file(&path);

        let read = result?;
        assert_eq!(read.frame_t_ns, vec![0, 50_000_000, 100_000_000]);
        assert_eq!(read.cameras.len(), 2);
        assert_eq!(read.raw_luma.as_ref().map(Vec::len), Some(2));
        assert!((read.calibration.gravity_ms2 - 9.794).abs() < 1e-12);
        let Some(per_frame) = read.frame_extrinsics.as_ref() else {
            panic!("expected per-frame extrinsics for articulated RRD");
        };
        assert_eq!(per_frame.len(), 3);
        // Rerun latest-at semantics: at t = 50 ms (between 0 and 100 ms), holds t = 0 (yaw = 0.0);
        // at t = 100 ms, reflects yaw = 0.4 rad.
        let t0 = Vector3::new(0.03, 0.0, 0.35);
        assert!((per_frame[0][0].translation - t0).norm() < 1e-6);
        assert!((per_frame[1][0].translation - t0).norm() < 1e-6);
        let t100 = So3::exp(&Vector3::new(0.0, 0.0, 0.4)) * Vector3::new(0.03, 0.0, 0.1)
            + Vector3::new(0.0, 0.0, 0.25);
        assert!((per_frame[2][0].translation - t100).norm() < 1e-6);

        #[cfg(feature = "catalog-decode")]
        {
            let input = read
                .into_parts()
                .into_replay_input(1, crate::catalog::decode::DecoderPref::Auto, false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(input.clip.framesets, 3);
            assert!(input.frame_extrinsics.is_some());
        }
        Ok(())
    }

    #[test]
    fn read_rrd_refuses_missing_imu_time_shift_unless_explicitly_stated() -> Result<()> {
        let path = std::env::temp_dir().join(format!("slam_rs_rrd_no_shift_{}.rrd", std::process::id()));
        write_synthetic_rrd(&path, false)?;
        let err = match read_rrd(&RrdRequest {
            paths: vec![path.clone()],
            options: ReadOptions::default(),
        }) {
            Ok(_) => panic!("local .rrd without ImuTimeShift must be refused"),
            Err(err) => format!("{err:#}"),
        };
        assert!(
            err.contains("simplecv.ImuTimeShift:applied_ns") && err.contains("--imu-time-shift-ns"),
            "unexpected error: {err}"
        );

        let ok = read_rrd(&RrdRequest {
            paths: vec![path.clone()],
            options: ReadOptions {
                imu_time_shift_ns: Some(0),
                ..ReadOptions::default()
            },
        });
        let _ = std::fs::remove_file(&path);
        assert_eq!(ok?.frame_t_ns.len(), 3);
        Ok(())
    }

    #[test]
    fn infer_is_keyframe_detects_h264_h265_and_av1() {
        // H.264: SPS (7) + IDR (5) vs non-IDR P-slice (1).
        assert!(infer_is_keyframe(
            VideoCodec::H264,
            &[0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x65, 0x88]
        ));
        assert!(!infer_is_keyframe(
            VideoCodec::H264,
            &[0, 0, 0, 1, 0x41, 0x9A]
        ));
        // H.265: IDR_W_RADL (type 19 -> byte 0x26) vs TRAIL_R (type 1 -> byte 0x02).
        assert!(infer_is_keyframe(
            VideoCodec::H265,
            &[0, 0, 0, 1, 0x26, 0x01, 0xAF]
        ));
        assert!(!infer_is_keyframe(
            VideoCodec::H265,
            &[0, 0, 0, 1, 0x02, 0x01, 0xD0]
        ));
        // AV1: TD OBU (type 2, size 0 -> 0x12, 0x00) + Sequence Header OBU (type 1 -> 0x0A, 0x01, 0x00) vs Frame OBU (type 6 -> 0x32, 0x01, 0x00).
        assert!(infer_is_keyframe(
            VideoCodec::Av1,
            &[0x12, 0x00, 0x0A, 0x01, 0x00]
        ));
        assert!(!infer_is_keyframe(
            VideoCodec::Av1,
            &[0x12, 0x00, 0x32, 0x01, 0x00]
        ));
    }
}
