//! Read any `exoego:v2` segment from a Rerun catalog via `GetRrdManifest` + `FetchChunks`.
use std::collections::BTreeMap;
use std::str::FromStr as _;

use super::{
    Frameset, ImuRow, LayoutColumn, RigLayout, StoredTransform, VideoCodec, frameset_tolerance_ns,
    imu_t_cam, match_framesets, median_rows, pair_imu, rig_layout, select_cameras,
};
use crate::calib::{
    Calibration, CameraParts, ImuParts,
    catalog::{CameraStatics, ImuStatics},
};
use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, Float64Array, Int64Array, ListArray, RecordBatch,
    StringArray, UInt8Array, UInt32Array,
};
use arrow::compute::{cast, take_record_batch};
use arrow::datatypes::DataType;
use re_chunk::{Chunk, ChunkId, ComponentIdentifier, EntityPath, TimelineName};
use re_chunk_index::RrdManifest;
use re_redap_client::{ConnectionClient, ConnectionRegistry, FetchedPayloads, RedapClient};
use tokio_stream::StreamExt as _;

const WORLD: &str = "/world";
const TIMELINE: &str = "video_time";
type Statics = BTreeMap<String, ArrayRef>;
type IndexedChunk = (i64, i64, u64, ChunkId);

#[derive(Debug, Clone)]
pub struct CatalogRequest {
    pub url: String,
    pub dataset: String,
    pub segment: String,
    pub cameras: Option<Vec<String>>,
    pub downscale: u32,
    pub rig: Option<String>,
    pub imu: Option<String>,
    /// Noise model override: gyro/accel noise densities, then gyro/accel bias random walks.
    pub imu_noise: Option<[f64; 4]>,
    pub imu_time_shift_ns: Option<i64>,
    pub limit: Option<usize>,
}

pub struct Packet {
    pub t: i64,
    pub data: arrow::buffer::ScalarBuffer<u8>,
}

pub struct SegmentRead {
    pub cameras: Vec<String>,
    pub rig_cameras: usize,
    pub calibration: Calibration<f64>,
    pub imu: Vec<ImuRow>,
    pub framesets: Vec<Frameset>,
    pub frame_t_ns: Vec<i64>,
    pub videos: Vec<Vec<Packet>>,
    pub codecs: Vec<VideoCodec>,
}

/// Decomposed [`SegmentRead`] ready for callers to attach a decoded [`crate::replay::PixelSource`].
pub struct SegmentParts {
    pub clip: crate::replay::Clip,
    pub calibration: Calibration<f64>,
    pub imu: Vec<ImuRow>,
    pub videos: Vec<Vec<Packet>>,
    pub framesets: Vec<Frameset>,
    pub codecs: Vec<VideoCodec>,
    pub cameras: Vec<String>,
    pub rig_cameras: usize,
}

impl SegmentRead {
    /// Convert into a replay [`crate::replay::Clip`] plus raw videos and calibration so callers only attach pixel decoding.
    pub fn into_parts(self, segment_id: String) -> SegmentParts {
        let resolution_wh: Vec<(usize, usize)> = self
            .calibration
            .resolution
            .iter()
            .map(|&[w, h]| (w as usize, h as usize))
            .collect();
        let clip = crate::replay::Clip {
            segment_id,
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
            framesets: self.framesets,
            codecs: self.codecs,
            cameras: self.cameras,
            rig_cameras: self.rig_cameras,
        }
    }
}

pub fn read(request: &CatalogRequest) -> Result<SegmentRead> {
    ensure!(request.limit != Some(0), "--max-framesets must be positive");
    ensure!(request.downscale >= 1, "--downscale must be at least 1");
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(read_async(request))
}

enum Client {
    Registry(ConnectionClient),
    // 0.46's registry channel always loads the system's TLS roots, even for plain HTTP, and iOS exposes none.
    Plain(RedapClient<tonic::transport::Channel>),
}

macro_rules! on_client {
    ($client:expr, |$c:ident| $body:expr) => {
        match $client {
            Client::Registry($c) => $body,
            Client::Plain($c) => $body,
        }
    };
}

struct Segment {
    client: Client,
    manifest: RrdManifest,
}

impl Segment {
    async fn open(request: &CatalogRequest) -> Result<Self> {
        let origin = re_uri::Origin::from_str(&request.url)
            .with_context(|| format!("{}: expected rerun+http(s)://host:port", request.url))?;
        let mut client = if origin.scheme == re_uri::Scheme::RerunHttp {
            let channel = tonic::transport::Endpoint::new(origin.as_url())?
                .connect_timeout(std::time::Duration::from_secs(10))
                .connect()
                .await?;
            let service =
                re_protos::cloud::v1alpha1::rerun_cloud_service_client::RerunCloudServiceClient::new(
                    channel,
                )
                .max_decoding_message_size(re_redap_client::MAX_DECODING_MESSAGE_SIZE);
            Client::Plain(RedapClient::new(origin, service, None))
        } else {
            Client::Registry(
                ConnectionRegistry::new_without_stored_credentials()
                    .connection_handle(origin)
                    .client()
                    .await?,
            )
        };
        let raw = on_client!(&mut client, |c| {
            let entries = c
                .find_entries(re_protos::cloud::v1alpha1::EntryFilter {
                    name: Some(request.dataset.clone()),
                    ..Default::default()
                })
                .await?;
            let [entry] = entries.as_slice() else {
                bail!(
                    "{}: {} catalog entries have this name",
                    request.dataset,
                    entries.len()
                );
            };
            c.get_rrd_manifest(entry.id, request.segment.as_str().into())
                .await
                .with_context(|| {
                    format!("{}/{}: segment index", request.dataset, request.segment)
                })?
        });
        Ok(Self {
            client,
            manifest: RrdManifest::try_new(&raw)?,
        })
    }

    fn columns(&self) -> Vec<(String, String)> {
        let mut columns: Vec<(String, String)> = self
            .manifest
            .static_map()
            .iter()
            .flat_map(|(e, cs)| cs.keys().map(move |c| (e.to_string(), c.to_string())))
            .chain(self.manifest.temporal_map().iter().flat_map(|(e, ts)| {
                ts.values()
                    .flat_map(move |cs| cs.keys().map(move |c| (e.to_string(), c.to_string())))
            }))
            .collect();
        columns.sort();
        columns.dedup();
        columns
    }

    fn static_chunks(&self, entities: &[String]) -> Vec<ChunkId> {
        let mut ids: Vec<ChunkId> = entities
            .iter()
            .filter_map(|e| {
                self.manifest
                    .static_map()
                    .get(&EntityPath::from(e.as_str()))
            })
            .flat_map(|components| components.values().copied())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    fn temporal_chunks(&self, entity: &str, component: &'static str) -> Vec<IndexedChunk> {
        let Some(entries) = self
            .manifest
            .temporal_map()
            .get(&EntityPath::from(entity))
            .and_then(|ts| ts.iter().find(|(t, _)| t.name().as_str() == TIMELINE))
            .and_then(|(_, cs)| cs.get(&ComponentIdentifier::from(component)))
        else {
            return Vec::new();
        };
        let mut chunks: Vec<IndexedChunk> = entries
            .iter()
            .map(|(id, e)| {
                (
                    e.time_range.min.as_i64(),
                    e.time_range.max.as_i64(),
                    e.num_rows,
                    *id,
                )
            })
            .collect();
        chunks.sort();
        chunks
    }

    fn temporal_ids_in(
        &self,
        queries: &[(&str, &'static str)],
        (low, high): (i64, i64),
    ) -> Vec<ChunkId> {
        let mut ids: Vec<ChunkId> = queries
            .iter()
            .flat_map(|&(entity, comp)| self.temporal_chunks(entity, comp))
            .filter(|(start, end, _, _)| *end >= low && *start <= high)
            .map(|(_, _, _, id)| id)
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    async fn fetch(
        &mut self,
        ids: &[ChunkId],
        mut consume: impl FnMut(Chunk) -> Result<()>,
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let rows: Vec<u32> = ids
            .iter()
            .map(|id| {
                self.manifest
                    .chunk_row(*id)
                    .and_then(|row| u32::try_from(row).ok())
                    .context("chunk missing from the segment index")
            })
            .collect::<Result<_>>()?;
        let batch: RecordBatch =
            take_record_batch(self.manifest.chunk_fetcher_rb(), &UInt32Array::from(rows))?;
        let response = on_client!(&mut self.client, |c| {
            c.fetch_segment_chunks_by_id(&batch).await?
        });
        let mut chunks = re_redap_client::fetch_chunks_response_to_chunks(
            response,
            FetchedPayloads::Shared,
            None,
        );
        while let Some(part) = chunks.next().await {
            for chunk in part? {
                consume(chunk)?;
            }
        }
        Ok(())
    }
}

async fn read_async(request: &CatalogRequest) -> Result<SegmentRead> {
    let segment_id = &request.segment;
    let mut segment = Segment::open(request).await?;
    let columns = segment.columns();
    let layout = rig_layout(
        &columns
            .iter()
            .map(|(entity, component)| LayoutColumn { entity, component })
            .collect::<Vec<_>>(),
        request.rig.as_deref(),
        request.imu.as_deref(),
    )?;
    let statics = load_statics(&mut segment, &layout).await?;
    let names: Vec<Option<String>> = layout
        .cameras
        .iter()
        .map(|camera| optional_string(&statics, &format!("{camera}:name")))
        .collect::<Result<_>>()?;
    let fed: Vec<String> = select_cameras(&layout.cameras, &names, request.cameras.as_deref())?
        .into_iter()
        .map(|i| layout.cameras[i].clone())
        .collect();
    let video_paths: Vec<String> = fed.iter().map(|c| RigLayout::video(c)).collect();
    let codecs = video_paths
        .iter()
        .map(|path| {
            let fourcc = numbers::<1>(&statics, &format!("{path}:VideoStream:codec"))?[0] as u32;
            VideoCodec::from_fourcc(fourcc).with_context(|| path.clone())
        })
        .collect::<Result<Vec<_>>>()?;
    let (videos, sets) = load_videos(&mut segment, &video_paths, request.limit).await?;
    let window = (sets[0].0, sets[sets.len() - 1].0);
    let intrinsics = load_intrinsics(&mut segment, &statics, &fed, window).await?;
    let imu_rate_hz = imu_rate_hz(&segment, &statics, &layout.imu)?;
    let calibration = calibration(&statics, &layout, &fed, &intrinsics, imu_rate_hz, request)
        .with_context(|| format!("{}/{segment_id}: catalog calibration", request.dataset))?;
    let imu = load_imu(&mut segment, &layout.imu, &sets, &calibration, &video_paths).await?;
    let frame_t_ns = sets
        .iter()
        .map(|s| {
            s.0.checked_add(calibration.cam_time_offset_ns)
                .context("camera timestamp overflow")
        })
        .collect::<Result<Vec<_>>>()?;
    let mut videos = videos;
    for (camera, video) in videos.iter_mut().enumerate() {
        // Decoding always starts at the first sample (a keyframe); only the unused tail goes.
        video.truncate(sets[sets.len() - 1].1[camera] + 1);
    }
    Ok(SegmentRead {
        cameras: fed,
        rig_cameras: layout.cameras.len(),
        calibration,
        imu,
        framesets: sets,
        frame_t_ns,
        videos,
        codecs,
    })
}

async fn load_statics(segment: &mut Segment, layout: &RigLayout) -> Result<Statics> {
    let mut entities = vec![WORLD.to_owned(), layout.rig.clone(), layout.imu.clone()];
    for camera in &layout.cameras {
        entities.extend([
            camera.clone(),
            format!("{camera}/pinhole"),
            RigLayout::video(camera),
        ]);
    }
    let ids = segment.static_chunks(&entities);
    let mut statics = Statics::new();
    segment
        .fetch(&ids, |chunk| {
            for column in chunk.components().values() {
                let key = format!("{}:{}", chunk.entity_path(), column.descriptor.component);
                // A static written more than once keeps its last write, as in the viewer.
                let Some(row) = (0..column.list_array.len())
                    .rev()
                    .find(|&row| column.list_array.is_valid(row))
                else {
                    continue;
                };
                let value = column.list_array.value(row);
                if let Some(previous) = statics.insert(key.clone(), value.clone()) {
                    ensure!(previous == value, "conflicting static {key}");
                }
            }
            Ok(())
        })
        .await?;
    Ok(statics)
}

async fn load_videos(
    segment: &mut Segment,
    video_paths: &[String],
    limit: Option<usize>,
) -> Result<(Vec<Vec<Packet>>, Vec<Frameset>)> {
    let mut index: Vec<(i64, ChunkId)> = Vec::new();
    for path in video_paths {
        let chunks = segment.temporal_chunks(path, "VideoStream:sample");
        ensure!(!chunks.is_empty(), "{path}: no video samples on {TIMELINE}");
        index.extend(chunks.into_iter().map(|(start, _, _, id)| (start, id)));
    }
    index.sort();
    // Fetch chunks in start order and stop once the prefix is final (no sample precedes its chunk's start,
    // and the last requested frameset only depends on samples within two tolerances of its time).
    let video_entities: Vec<EntityPath> = video_paths
        .iter()
        .map(|p| EntityPath::from(p.as_str()))
        .collect();
    let mut videos: Vec<Vec<Packet>> = video_paths.iter().map(|_| Vec::new()).collect();
    let mut sets = Vec::new();
    for start in (0..index.len()).step_by(64) {
        let end = (start + 64).min(index.len());
        let ids: Vec<ChunkId> = index[start..end].iter().map(|(_, id)| *id).collect();
        segment
            .fetch(&ids, |chunk| {
                let camera = video_entities
                    .iter()
                    .position(|p| p == chunk.entity_path())
                    .context("unexpected video entity")?;
                for (t, samples) in rows(&chunk, "VideoStream:sample")? {
                    let samples = samples
                        .as_any()
                        .downcast_ref::<ListArray>()
                        .context("video samples must be a list")?;
                    ensure!(samples.len() == 1, "expected one video sample per row");
                    let bytes = samples.value(0);
                    let bytes = bytes
                        .as_any()
                        .downcast_ref::<UInt8Array>()
                        .context("video sample must contain bytes")?;
                    videos[camera].push(Packet {
                        t,
                        data: bytes.values().clone(),
                    });
                }
                Ok(())
            })
            .await?;
        if let Some(n) = limit {
            let tolerance;
            (sets, tolerance) = sorted_framesets(&mut videos)?;
            let horizon = sets.get(n - 1).map(|set| set.0 + 2 * tolerance);
            if horizon.is_some_and(|h| end == index.len() || index[end].0 > h) {
                break;
            }
        }
    }
    if let Some(n) = limit {
        sets.truncate(n);
    } else {
        (sets, _) = sorted_framesets(&mut videos)?;
    }
    ensure!(!sets.is_empty(), "no complete framesets");
    Ok((videos, sets))
}

/// Per camera: `Pinhole:image_from_camera`, `Pinhole:resolution` and `DistortionCoefficients`, static or, for a
/// camera that ships them per frame, the median over the replayed frames (`slam_rs::catalog::median_rows`).
struct Intrinsics {
    image_from_camera: [f64; 9],
    resolution_wh: [f64; 2],
    coefficients: Vec<f64>,
}

async fn load_intrinsics(
    segment: &mut Segment,
    statics: &Statics,
    cameras: &[String],
    window: (i64, i64),
) -> Result<Vec<Intrinsics>> {
    const K: &str = "Pinhole:image_from_camera";
    const RESOLUTION: &str = "Pinhole:resolution";
    const COEFFICIENTS: &str = "simplecv.components.DistortionCoefficients";
    let mut result = Vec::with_capacity(cameras.len());
    for camera in cameras {
        let pinhole = format!("{camera}/pinhole");
        let static_of = |c: &str| statics.contains_key(&format!("{pinhole}:{c}"));
        let temporal: Vec<&str> = [K, RESOLUTION, COEFFICIENTS]
            .into_iter()
            .filter(|c| !static_of(c))
            .collect();
        let queries: Vec<_> = temporal.iter().map(|&c| (pinhole.as_str(), c)).collect();
        let ids = segment.temporal_ids_in(&queries, window);
        let mut per_frame: BTreeMap<&str, Vec<Vec<f64>>> = BTreeMap::new();
        segment
            .fetch(&ids, |chunk| {
                for &component in &temporal {
                    for (t, value) in rows(&chunk, component)? {
                        if (window.0..=window.1).contains(&t) {
                            per_frame
                                .entry(component)
                                .or_default()
                                .push(flat_values(&value)?);
                        }
                    }
                }
                Ok(())
            })
            .await?;
        let value = |component: &str| -> Result<Vec<f64>> {
            if static_of(component) {
                return flat_values(&statics[&format!("{pinhole}:{component}")]);
            }
            let rows = per_frame.get(component).with_context(|| {
                format!("{pinhole}: no {component}, neither static nor in the replayed frames")
            })?;
            let (median, deviation) = median_rows(rows)?;
            if deviation > 0.0 {
                eprintln!(
                    "catalog: {pinhole}: {component} changes per frame; the median of {} frames is used (largest deviation {deviation:.3e})",
                    rows.len()
                );
            }
            Ok(median)
        };
        let (k, resolution) = (value(K)?, value(RESOLUTION)?);
        ensure!(
            k.len() == 9 && resolution.len() == 2,
            "{pinhole}: malformed intrinsics"
        );
        result.push(Intrinsics {
            image_from_camera: std::array::from_fn(|i| k[i]),
            resolution_wh: [resolution[0], resolution[1]],
            coefficients: value(COEFFICIENTS)?,
        });
    }
    Ok(result)
}

fn chunk_span(chunks: &[IndexedChunk]) -> Option<(i64, u64)> {
    let rows: u64 = chunks.iter().map(|c| c.2).sum();
    Some((
        chunks.iter().map(|c| c.1).max()? - chunks.iter().map(|c| c.0).min()?,
        rows,
    ))
}

fn imu_rate_hz(segment: &Segment, statics: &Statics, imu: &str) -> Result<f64> {
    if let Some(rate) = optional_number(statics, &format!("{imu}:simplecv.ImuCalibration:rate_hz"))?
    {
        return Ok(rate);
    }
    let (span, rows) =
        chunk_span(&segment.temporal_chunks(&format!("{imu}/gyro"), "Scalars:scalars"))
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
    video_paths: &[String],
) -> Result<Vec<ImuRow>> {
    let (first, last) = (sets[0].0, sets[sets.len() - 1].0);
    // The Python feed reads two frame periods and two IMU periods either side.
    let period_ns = if sets.len() > 1 {
        1_000_000_000
            / (((sets.len() - 1) as f64 * 1e9 / (last - first) as f64).round() as i64).max(1)
    } else {
        let (span, rows) =
            chunk_span(&segment.temporal_chunks(&video_paths[0], "VideoStream:sample"))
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
            (&gyro_path, "Scalars:scalars"),
            (&accel_path, "Scalars:scalars"),
        ],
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
            for (t, values) in rows(&chunk, "Scalars:scalars")? {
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

fn rows<'a>(
    chunk: &'a Chunk,
    component: &'static str,
) -> Result<impl Iterator<Item = (i64, ArrayRef)> + 'a> {
    let times = chunk
        .timelines()
        .get(&TimelineName::from_static_str(TIMELINE))
        .with_context(|| format!("chunk missing {TIMELINE}"))?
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
                .map(move |(index, &t)| (t, column.list_array.value(index)))
        }))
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

fn unwrap_lists(mut array: ArrayRef) -> ArrayRef {
    loop {
        if let Some(list) = array.as_any().downcast_ref::<FixedSizeListArray>() {
            array = list.values().clone();
        } else if let Some(list) = array.as_any().downcast_ref::<ListArray>() {
            // `values()` is the whole child buffer; one row's list is only its offsets' span of it.
            let offsets = list.value_offsets();
            let (start, end) = (offsets[0] as usize, offsets[list.len()] as usize);
            array = list.values().slice(start, end - start);
        } else {
            return array;
        }
    }
}
fn flat(statics: &Statics, key: &str) -> Result<ArrayRef> {
    let array = unwrap_lists(
        statics
            .get(key)
            .with_context(|| format!("missing static {key}"))?
            .clone(),
    );
    ensure!(array.null_count() == 0, "null static {key}");
    Ok(array)
}
fn flat_values(value: &ArrayRef) -> Result<Vec<f64>> {
    let array = cast(&unwrap_lists(value.clone()), &DataType::Float64)?;
    let values = array
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("expected numbers")?;
    ensure!(
        values.null_count() == 0 && values.values().iter().all(|v| v.is_finite()),
        "expected finite numbers"
    );
    Ok(values.values().to_vec())
}
fn numbers<const N: usize>(statics: &Statics, key: &str) -> Result<[f64; N]> {
    let value = statics
        .get(key)
        .with_context(|| format!("missing static {key}"))?;
    flat_values(value)?
        .try_into()
        .map_err(|_| anyhow::anyhow!("{key}: expected {N} finite values"))
}
fn optional_number(statics: &Statics, key: &str) -> Result<Option<f64>> {
    statics
        .contains_key(key)
        .then(|| numbers::<1>(statics, key).map(|v| v[0]))
        .transpose()
}
fn typed_scalar<A: Array + 'static, T>(
    statics: &Statics,
    key: &str,
    expected: &str,
    extract: impl FnOnce(&A) -> Result<T>,
) -> Result<T> {
    let array = flat(statics, key)?;
    let typed = array
        .as_any()
        .downcast_ref::<A>()
        .with_context(|| format!("{key}: expected {expected}"))?;
    ensure!(typed.len() == 1, "{key}: expected one {expected}");
    extract(typed)
}
fn string(statics: &Statics, key: &str) -> Result<String> {
    typed_scalar::<StringArray, _>(statics, key, "string", |a| Ok(a.value(0).into()))
}
fn optional_string(statics: &Statics, key: &str) -> Result<Option<String>> {
    statics
        .contains_key(key)
        .then(|| string(statics, key))
        .transpose()
}
fn refuse_untyped(statics: &Statics, typed: &str, untyped: &[String]) -> Result<bool> {
    if statics.contains_key(typed) {
        return Ok(true);
    }
    if let Some(column) = untyped.iter().find(|c| statics.contains_key(*c)) {
        bail!(
            "{column} is an untyped column from before {}; rewrite this segment's sensor_metadata layer (or reconvert it) to carry the typed record",
            typed.rsplit_once(':').map_or(typed, |(a, _)| a)
        );
    }
    Ok(false)
}
fn gravity_ms2(statics: &Statics, imu: &str) -> Result<Option<f64>> {
    let key = format!("{WORLD}:simplecv.Gravity:magnitude_ms2");
    if !refuse_untyped(statics, &key, &[format!("{imu}:gravity_ms2")])? {
        return Ok(None);
    }
    // float64 m/s², as Python reads it; a cast would accept an integer column.
    typed_scalar::<Float64Array, _>(statics, &key, "float64 m/s²", |a| {
        let v = a.value(0);
        ensure!(
            v.is_finite() && v > 0.0,
            "{key}: expected one finite, positive gravity magnitude"
        );
        Ok(Some(v))
    })
}
fn applied_imu_shift_ns(statics: &Statics, imu: &str) -> Result<Option<i64>> {
    let key = format!("{imu}:simplecv.ImuTimeShift:applied_ns");
    let legacy = [
        "applied_time_shift_ns",
        "time_shift_source",
        "time_shift_spread_ns",
    ]
    .map(|c| format!("{imu}:{c}"));
    if !refuse_untyped(statics, &key, &legacy)? {
        return Ok(None);
    }
    // int64 nanoseconds; a cast would round a float or turn a bad value into null.
    typed_scalar::<Int64Array, _>(statics, &key, "int64 nanoseconds", |a| Ok(Some(a.value(0))))
}
/// A node's static `Transform3D` as stored, or None when it states none.
fn stored_transform(statics: &Statics, entity: &str) -> Result<Option<StoredTransform>> {
    let field = |name: &str, n: usize| -> Result<Option<Vec<f64>>> {
        let key = format!("{entity}:Transform3D:{name}");
        let Some(value) = statics.get(&key) else {
            return Ok(None);
        };
        let values = flat_values(value)?;
        ensure!(values.len() == n, "{key}: expected {n} values");
        Ok(Some(values))
    };
    let mat3x3 = field("mat3x3", 9)?;
    let quaternion = field("quaternion", 4)?;
    let translation = field("translation", 3)?;
    if mat3x3.is_none() && quaternion.is_none() && translation.is_none() {
        return Ok(None);
    }
    let translation = translation.unwrap_or_else(|| vec![0.0; 3]);
    Ok(Some(StoredTransform {
        // A transform that states no rotation has none.
        mat3x3: match (&mat3x3, &quaternion) {
            (Some(m), _) => Some(std::array::from_fn(|i| m[i])),
            (None, Some(_)) => None,
            (None, None) => Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        },
        quaternion_xyzw: quaternion.map(|q| std::array::from_fn(|i| q[i])),
        translation: std::array::from_fn(|i| translation[i]),
        relation: field("relation", 1)?.map(|r| r[0] as i64),
    }))
}
fn imu_t_rig(statics: &Statics, layout: &RigLayout) -> Result<[f64; 16]> {
    let imu = &layout.imu;
    let Some(stored) = stored_transform(statics, imu)? else {
        let reference = optional_string(statics, &format!("{}:reference", layout.rig))?;
        let id = imu.rsplit('/').next().unwrap_or(imu);
        ensure!(
            reference.as_deref() == Some(id),
            "{imu} has no Transform3D and the rig's reference is {reference:?}, so the IMU cannot be placed"
        );
        return Ok(super::IDENTITY);
    };
    Ok(stored.sensor_t_rig()?)
}
fn calibration(
    statics: &Statics,
    layout: &RigLayout,
    cameras: &[String],
    intrinsics: &[Intrinsics],
    imu_rate_hz: f64,
    request: &CatalogRequest,
) -> Result<Calibration<f64>> {
    let imu_t_rig = imu_t_rig(statics, layout)?;
    let mut parts = Vec::new();
    for (index, (entity, intrinsics)) in cameras.iter().zip(intrinsics).enumerate() {
        let pinhole = format!("{entity}/pinhole");
        let (r, t) = stored_transform(statics, entity)?
            .with_context(|| format!("{entity} has no Transform3D (rig_T_cam)"))?
            .child_from_parent()?;
        let model = string(
            statics,
            &format!("{pinhole}:simplecv.components.DistortionModel"),
        )?;
        let radius = optional_number(statics, &format!("{entity}:distortion_valid_radius"))?;
        let readout = optional_number(statics, &format!("{entity}:rolling_shutter_readout_s"))?;
        let mut camera = CameraParts::from_catalog_statics(
            index,
            &CameraStatics {
                resolution_wh: intrinsics.resolution_wh,
                image_from_camera: intrinsics.image_from_camera,
                transform_mat3x3: r,
                transform_translation: t,
                transform_relation: 2,
                distortion_model: model,
                distortion_coefficients: intrinsics.coefficients.clone(),
                distortion_valid_radius: radius,
                rolling_shutter_readout_s: readout,
            },
            i64::from(request.downscale),
        )?;
        camera.imu_t_cam_row_major = imu_t_cam(&imu_t_rig, &camera.imu_t_cam_row_major);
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
        match optional_number(statics, &key)?.or_else(|| request.imu_noise.map(|g| g[i])) {
            Some(v) => noise[i] = v,
            None => missing.push(*name),
        }
    }
    ensure!(
        missing.is_empty(),
        "{imu} states no {}: the segment has no complete noise model; state one with --imu-noise <gyro_noise_density>,<accel_noise_density>,<gyro_bias_random_walk>,<accel_bias_random_walk>",
        missing.join(", ")
    );
    let shift = applied_imu_shift_ns(statics, imu)?
        .or(request.imu_time_shift_ns)
        .with_context(|| {
            format!(
                "{imu} states no applied time shift ({imu}:simplecv.ImuTimeShift:applied_ns); state the one its conversion applied with --imu-time-shift-ns (0 when none was)"
            )
        })?;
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
    use std::sync::Arc;

    use super::*;

    const IMU: &str = "/world/rig_00/imu_00";

    /// The message of an error the reader must return.
    fn refusal<T: std::fmt::Debug>(result: Result<T>) -> String {
        match result {
            Ok(value) => panic!("accepted {value:?}"),
            Err(error) => error.to_string(),
        }
    }

    fn statics_with(column: &str, value: i64) -> Statics {
        let shift: ArrayRef = Arc::new(Int64Array::from(vec![value]));
        BTreeMap::from([(format!("{IMU}:{column}"), shift)])
    }

    #[test]
    fn the_typed_shift_is_read() -> Result<()> {
        let statics = statics_with("simplecv.ImuTimeShift:applied_ns", -1_221_003);
        assert_eq!(applied_imu_shift_ns(&statics, IMU)?, Some(-1_221_003));
        Ok(())
    }

    #[test]
    fn the_untyped_shift_of_an_unmigrated_layer_is_refused_with_the_fix() -> Result<()> {
        let statics = statics_with("applied_time_shift_ns", -14_902_432);
        let error = refusal(applied_imu_shift_ns(&statics, IMU));
        assert!(
            error.contains("applied_time_shift_ns") && error.contains("rewrite"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn a_typed_shift_wins_over_the_untyped_column_a_base_keeps() -> Result<()> {
        let mut statics = statics_with("simplecv.ImuTimeShift:applied_ns", 0);
        statics.extend(statics_with("applied_time_shift_ns", -14_902_432));
        assert_eq!(applied_imu_shift_ns(&statics, IMU)?, Some(0));
        Ok(())
    }

    #[test]
    fn gravity_is_read_from_the_world_and_an_untyped_imu_column_is_refused() -> Result<()> {
        let number = |value: f64| -> ArrayRef { Arc::new(Float64Array::from(vec![value])) };
        let typed = BTreeMap::from([(
            format!("{WORLD}:simplecv.Gravity:magnitude_ms2"),
            number(9.8),
        )]);
        let untyped = BTreeMap::from([(format!("{IMU}:gravity_ms2"), number(9.79))]);
        assert_eq!(gravity_ms2(&typed, IMU)?, Some(9.8));
        for invalid in [0.0, -9.8] {
            let stated = BTreeMap::from([(
                format!("{WORLD}:simplecv.Gravity:magnitude_ms2"),
                number(invalid),
            )]);
            assert!(
                gravity_ms2(&stated, IMU).is_err(),
                "accepted gravity {invalid}"
            );
        }
        assert!(refusal(gravity_ms2(&untyped, IMU)).contains("rewrite"));
        assert_eq!(gravity_ms2(&Statics::new(), IMU)?, None);
        Ok(())
    }

    #[test]
    fn a_shift_that_is_not_one_valid_int64_is_refused() -> Result<()> {
        let float: ArrayRef = Arc::new(Float64Array::from(vec![1.5]));
        let null: ArrayRef = Arc::new(Int64Array::from(vec![None::<i64>]));
        for value in [float, null] {
            let statics =
                BTreeMap::from([(format!("{IMU}:simplecv.ImuTimeShift:applied_ns"), value)]);
            assert!(applied_imu_shift_ns(&statics, IMU).is_err());
        }
        Ok(())
    }

    #[test]
    fn any_untyped_shift_column_is_refused_with_the_fix() -> Result<()> {
        let source: ArrayRef = Arc::new(StringArray::from(vec!["legacy"]));
        let statics = BTreeMap::from([(format!("{IMU}:time_shift_source"), source)]);
        let error = refusal(applied_imu_shift_ns(&statics, IMU));
        assert!(
            error.contains("time_shift_source") && error.contains("rewrite"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn an_integer_gravity_is_refused() -> Result<()> {
        let integer: ArrayRef = Arc::new(Int64Array::from(vec![10]));
        let statics =
            BTreeMap::from([(format!("{WORLD}:simplecv.Gravity:magnitude_ms2"), integer)]);
        assert!(gravity_ms2(&statics, IMU).is_err());
        Ok(())
    }

    #[test]
    fn an_imu_without_a_shift_states_none() -> Result<()> {
        assert_eq!(applied_imu_shift_ns(&Statics::new(), IMU)?, None);
        Ok(())
    }
}
