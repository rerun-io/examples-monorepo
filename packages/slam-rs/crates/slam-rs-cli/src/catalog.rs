//! Read any `exoego:v2` segment from a Rerun catalog into memory, with the rules of `slam_rs::catalog`.
//!
//! The 0.46 client path of the viewer: one `GetRrdManifest` gives the segment's blob-free chunk index (entities,
//! components, time ranges), and `FetchChunks` fetches only the chunks the replay reads, by id.
use std::collections::BTreeMap;
use std::str::FromStr as _;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, Float64Array, Int64Array, ListArray, RecordBatch,
    StringArray, UInt8Array, UInt32Array,
};
use arrow::compute::{cast, take_record_batch};
use arrow::datatypes::DataType;
use re_chunk::{Chunk, ChunkId};
use re_chunk_index::RrdManifest;
use re_redap_client::{ConnectionClient, ConnectionRegistry, FetchedPayloads, RedapClient};
use slam_rs::calib::{
    Calibration, CameraParts, ImuParts,
    catalog::{CameraStatics, ImuStatics},
};
use slam_rs::catalog::{
    Frameset, LayoutColumn, RigLayout, StoredTransform, VideoCodec, frameset_tolerance_ns,
    imu_t_cam, match_framesets, median_rows, pair_imu, rig_layout, select_cameras,
};
use tokio_stream::StreamExt as _;

use crate::{Clip, ImuRow, PixelSource, ReplayInput};

const WORLD: &str = "/world";
const TIMELINE: &str = "video_time";
type Statics = BTreeMap<String, ArrayRef>;
/// One chunk of the segment index on `video_time`: first and last time, rows, id.
type IndexedChunk = (i64, i64, u64, ChunkId);

/// What a replay reads from one catalog segment. Everything but the address is a replay choice, not data.
#[derive(Debug, Clone)]
pub(super) struct CatalogRequest {
    pub url: String,
    pub dataset: String,
    pub segment: String,
    /// Cameras by `name` static or `cam_NN` id, in feed order; None feeds every video camera in rig order.
    pub cameras: Option<Vec<String>>,
    /// Integer area downscale of frames and intrinsics.
    pub downscale: u32,
    pub rig: Option<String>,
    pub imu: Option<String>,
    /// Noise model the caller states for an IMU whose segment has none: gyro and accel noise densities, then gyro
    /// and accel bias random walks.
    pub imu_noise: Option<[f64; 4]>,
    /// The ingestion shift the caller states for an IMU whose segment states none.
    pub imu_time_shift_ns: Option<i64>,
    pub limit: Option<usize>,
}

pub(super) struct Packet {
    pub t: i64,
    pub data: arrow::buffer::ScalarBuffer<u8>,
}

pub(super) fn load(request: &CatalogRequest) -> Result<ReplayInput> {
    ensure!(request.limit != Some(0), "--max-framesets must be positive");
    ensure!(request.downscale >= 1, "--downscale must be at least 1");
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(load_async(request))
}

/// The catalog client: the registry's (stored credentials, TLS) for `rerun+https`, a plain channel for `rerun+http`.
enum Client {
    Registry(ConnectionClient),
    // 0.46's registry channel always loads the system's TLS roots, even for plain HTTP, and iOS exposes none.
    Plain(RedapClient<tonic::transport::Channel>),
}

/// One connection plus the segment's chunk index.
struct Segment {
    client: Client,
    manifest: RrdManifest,
}

impl Segment {
    async fn open(request: &CatalogRequest) -> Result<Self> {
        let origin = re_uri::Origin::from_str(&request.url)
            .with_context(|| format!("{}: expected rerun+http(s)://host:port", request.url))?;
        // The dataset by name, then the segment's index; the same two calls on either client.
        macro_rules! segment_index {
            ($client:expr) => {{
                let entries = $client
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
                $client
                    .get_rrd_manifest(entry.id, request.segment.as_str().into())
                    .await
                    .with_context(|| {
                        format!("{}/{}: segment index", request.dataset, request.segment)
                    })?
            }};
        }
        let (client, raw) = if origin.scheme == re_uri::Scheme::RerunHttp {
            let channel = tonic::transport::Endpoint::new(origin.as_url())?
                .connect_timeout(std::time::Duration::from_secs(10))
                .connect()
                .await?;
            let service =
                re_protos::cloud::v1alpha1::rerun_cloud_service_client::RerunCloudServiceClient::new(
                    channel,
                )
                .max_decoding_message_size(re_redap_client::MAX_DECODING_MESSAGE_SIZE);
            let mut client = RedapClient::new(origin, service, None);
            let raw = segment_index!(client);
            (Client::Plain(client), raw)
        } else {
            let mut client = ConnectionRegistry::new_without_stored_credentials()
                .connection_handle(origin)
                .client()
                .await?;
            let raw = segment_index!(client);
            (Client::Registry(client), raw)
        };
        Ok(Self {
            client,
            manifest: RrdManifest::try_new(&raw)?,
        })
    }

    fn columns(&self) -> Vec<(String, String)> {
        let mut columns = Vec::new();
        for (entity, components) in self.manifest.static_map() {
            columns.extend(
                components
                    .keys()
                    .map(|c| (entity.to_string(), c.to_string())),
            );
        }
        for (entity, timelines) in self.manifest.temporal_map() {
            for components in timelines.values() {
                columns.extend(
                    components
                        .keys()
                        .map(|c| (entity.to_string(), c.to_string())),
                );
            }
        }
        columns.sort();
        columns.dedup();
        columns
    }

    /// Static chunk ids of these entities (every component).
    fn static_chunks(&self, entities: &[String]) -> Vec<ChunkId> {
        let mut ids: Vec<ChunkId> = self
            .manifest
            .static_map()
            .iter()
            .filter(|(entity, _)| entities.contains(&entity.to_string()))
            .flat_map(|(_, components)| components.values().copied())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    /// `video_time` chunks of one component of one entity, by start.
    fn temporal_chunks(&self, entity: &str, component: &str) -> Vec<IndexedChunk> {
        let mut chunks: Vec<IndexedChunk> = self
            .manifest
            .temporal_map()
            .iter()
            .filter(|(path, _)| path.to_string() == entity)
            .flat_map(|(_, timelines)| timelines.iter())
            .filter(|(timeline, _)| timeline.name().as_str() == TIMELINE)
            .flat_map(|(_, components)| components.iter())
            .filter(|(name, _)| **name == component)
            .flat_map(|(_, entries)| entries.iter())
            .map(|(id, entry)| {
                (
                    entry.time_range.min.as_i64(),
                    entry.time_range.max.as_i64(),
                    entry.num_rows,
                    *id,
                )
            })
            .collect();
        chunks.sort();
        chunks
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
        let response = match &mut self.client {
            Client::Registry(client) => client.fetch_segment_chunks_by_id(&batch).await?,
            Client::Plain(client) => client.fetch_segment_chunks_by_id(&batch).await?,
        };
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

async fn load_async(request: &CatalogRequest) -> Result<ReplayInput> {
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
    let resolution_wh: Vec<_> = calibration
        .resolution
        .iter()
        .map(|&[w, h]| (w as usize, h as usize))
        .collect();
    let pixels = decode_videos(
        videos,
        &sets,
        &video_paths,
        &codecs,
        &resolution_wh,
        request.downscale,
    )?;
    eprintln!(
        "catalog: {segment_id}: cameras {} of {}, {} framesets, {} IMU samples, {} MiB gray8 ready",
        fed.iter()
            .map(|c| c.rsplit('/').next().unwrap_or(c))
            .collect::<Vec<_>>()
            .join(" "),
        layout.cameras.len(),
        sets.len(),
        imu.len(),
        pixels.len() / (1024 * 1024)
    );
    let frame_t_ns = sets
        .iter()
        .map(|s| {
            s.0.checked_add(calibration.cam_time_offset_ns)
                .context("camera timestamp overflow")
        })
        .collect::<Result<Vec<_>>>()?;
    let clip = Clip {
        segment_id: segment_id.clone(),
        num_cameras: fed.len(),
        framesets: sets.len(),
        frame_t_ns,
        resolution_wh,
    };
    Ok(ReplayInput {
        clip,
        calibration,
        imu,
        pixels: PixelSource::Memory(pixels),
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
    // Fetch chunks in start order and stop once the prefix is final. No sample precedes its chunk's start, and the
    // last requested frameset depends only on samples within two tolerances of its time, so a chunk starting later
    // cannot change the prefix even when chunks overlap. A short prefix of a long session is never fetched whole.
    let mut videos: Vec<Vec<Packet>> = video_paths.iter().map(|_| Vec::new()).collect();
    let mut sets = Vec::new();
    for start in (0..index.len()).step_by(64) {
        let end = (start + 64).min(index.len());
        let ids: Vec<ChunkId> = index[start..end].iter().map(|(_, id)| *id).collect();
        segment
            .fetch(&ids, |chunk| {
                let path = chunk.entity_path().to_string();
                let camera = video_paths
                    .iter()
                    .position(|p| *p == path)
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
            let last = end == index.len();
            if horizon.is_some_and(|horizon| last || index[end].0 > horizon) {
                break;
            }
        }
    }
    if limit.is_none() {
        (sets, _) = sorted_framesets(&mut videos)?;
    }
    if let Some(n) = limit {
        sets.truncate(n);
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
        let static_of = |component: &str| statics.contains_key(&format!("{pinhole}:{component}"));
        let temporal: Vec<&str> = [K, RESOLUTION, COEFFICIENTS]
            .into_iter()
            .filter(|c| !static_of(c))
            .collect();
        let mut ids = Vec::new();
        for component in &temporal {
            ids.extend(
                segment
                    .temporal_chunks(&pinhole, component)
                    .into_iter()
                    .filter(|(start, end, _, _)| *end >= window.0 && *start <= window.1)
                    .map(|(_, _, _, id)| id),
            );
        }
        ids.sort();
        ids.dedup();
        let mut per_frame: BTreeMap<&str, Vec<Vec<f64>>> = BTreeMap::new();
        segment
            .fetch(&ids, |chunk| {
                for component in &temporal {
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
        let k = value(K)?;
        let resolution = value(RESOLUTION)?;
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

/// `ImuCalibration:rate_hz`, or the gyro's mean rate over the segment index when the segment states none.
fn imu_rate_hz(segment: &Segment, statics: &Statics, imu: &str) -> Result<f64> {
    if let Some(rate) = optional_number(statics, &format!("{imu}:simplecv.ImuCalibration:rate_hz"))?
    {
        return Ok(rate);
    }
    let chunks = segment.temporal_chunks(&format!("{imu}/gyro"), "Scalars:scalars");
    let rows: u64 = chunks.iter().map(|c| c.2).sum();
    let first = chunks
        .iter()
        .map(|c| c.0)
        .min()
        .context("IMU has no gyro samples")?;
    let last = chunks
        .iter()
        .map(|c| c.1)
        .max()
        .context("IMU has no gyro samples")?;
    ensure!(
        rows > 1 && last > first,
        "{imu}: too few gyro samples to tell their rate"
    );
    Ok((rows - 1) as f64 * 1e9 / (last - first) as f64)
}

async fn load_imu(
    segment: &mut Segment,
    imu: &str,
    sets: &[Frameset],
    calibration: &Calibration<f64>,
    video_paths: &[String],
) -> Result<Vec<ImuRow>> {
    let first = sets[0].0;
    let last = sets[sets.len() - 1].0;
    // The Python feed reads two frame periods and two IMU periods either side.
    let period_ns = if sets.len() > 1 {
        let fps = (((sets.len() - 1) as f64 * 1e9 / (last - first) as f64).round() as i64).max(1);
        1_000_000_000 / fps
    } else {
        let chunks = segment.temporal_chunks(&video_paths[0], "VideoStream:sample");
        let rows: u64 = chunks.iter().map(|c| c.2).sum();
        let span = chunks.iter().map(|c| c.1).max().unwrap_or(0)
            - chunks.iter().map(|c| c.0).min().unwrap_or(0);
        ensure!(
            rows > 1 && span > 0,
            "one frame gives no frame period for the IMU window"
        );
        span / (rows - 1) as i64
    };
    let margin = (2 * period_ns + 2 * (1e9 / calibration.imu_update_rate) as i64).max(2_000_000);
    let (low, high) = (first - margin, last + margin);
    let gyro_path = format!("{imu}/gyro");
    let mut ids = Vec::new();
    for path in [&gyro_path, &format!("{imu}/accel")] {
        ids.extend(
            segment
                .temporal_chunks(path, "Scalars:scalars")
                .into_iter()
                .filter(|(start, end, _, _)| *end >= low && *start <= high)
                .map(|(_, _, _, id)| id),
        );
    }
    let mut gyro = Vec::new();
    let mut accel = Vec::new();
    segment
        .fetch(&ids, |chunk| {
            let target = if chunk.entity_path().to_string() == gyro_path {
                &mut gyro
            } else {
                &mut accel
            };
            for (t, values) in rows(&chunk, "Scalars:scalars")? {
                if t < low || t > high {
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
    let offset = calibration.cam_time_offset_ns;
    let mut imu = pair_imu(gyro, accel)?;
    ensure!(!imu.is_empty(), "no IMU samples");
    for row in &mut imu {
        row.t_ns = row
            .t_ns
            .checked_add(offset)
            .context("IMU timestamp overflow")?;
    }
    Ok(imu)
}

fn decode_videos(
    videos: Vec<Vec<Packet>>,
    sets: &[Frameset],
    video_paths: &[String],
    codecs: &[VideoCodec],
    resolution_wh: &[(usize, usize)],
    downscale: u32,
) -> Result<Vec<u8>> {
    let frame_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();
    let mut pixels = vec![
        0;
        frame_bytes
            .checked_mul(sets.len())
            .context("clip size overflow")?
    ];
    let mut camera_offset = 0;
    for (camera, mut video) in videos.into_iter().enumerate() {
        // Always decode from the first packet/keyframe; trim only the tail.
        video.truncate(sets[sets.len() - 1].1[camera] + 1);
        let (width, height) = resolution_wh[camera];
        let mut next = 0;
        let mut destinations = pixels
            .chunks_exact_mut(frame_bytes)
            .map(|frame| &mut frame[camera_offset..camera_offset + width * height]);
        crate::decode::decode(&video, codecs[camera], downscale, width, height, |index| {
            if next < sets.len() && sets[next].1[camera] == index {
                next += 1;
                destinations.next()
            } else {
                None
            }
        })
        .with_context(|| format!("decode {}", video_paths[camera]))?;
        ensure!(
            next == sets.len(),
            "camera {camera}: decoded {next}/{} selected images",
            sets.len()
        );
        camera_offset += width * height;
    }
    Ok(pixels)
}

fn rows<'a>(
    chunk: &'a Chunk,
    component: &'a str,
) -> Result<impl Iterator<Item = (i64, ArrayRef)> + 'a> {
    let times = chunk
        .timelines()
        .iter()
        .find(|(name, _)| name.as_str() == TIMELINE)
        .with_context(|| format!("chunk missing {TIMELINE}"))?
        .1
        .times_raw();
    Ok(chunk
        .components()
        .values()
        .filter(move |column| column.descriptor.component.as_str() == component)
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
    let array = cast(&flat(statics, key)?, &DataType::Float64)?;
    let values = array
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("expected numeric static")?;
    ensure!(
        values.len() == N && values.values().iter().all(|v| v.is_finite()),
        "{key}: expected {N} finite values"
    );
    Ok(std::array::from_fn(|i| values.value(i)))
}
/// An optional scalar static: absent -> `None`, present but malformed -> error.
fn optional_number(statics: &Statics, key: &str) -> Result<Option<f64>> {
    statics
        .contains_key(key)
        .then(|| numbers::<1>(statics, key).map(|v| v[0]))
        .transpose()
}
fn string(statics: &Statics, key: &str) -> Result<String> {
    let array = flat(statics, key)?;
    let values = array
        .as_any()
        .downcast_ref::<StringArray>()
        .with_context(|| format!("{key}: expected string"))?;
    ensure!(values.len() == 1, "{key}: expected one string");
    Ok(values.value(0).into())
}
fn optional_string(statics: &Statics, key: &str) -> Result<Option<String>> {
    statics
        .contains_key(key)
        .then(|| string(statics, key))
        .transpose()
}
/// Fails on the untyped columns an unmigrated layer carries in place of a typed record; readers never read them.
fn refuse_untyped(statics: &Statics, typed: &str, untyped: &[String]) -> Result<()> {
    if statics.contains_key(typed) {
        return Ok(());
    }
    if let Some(column) = untyped.iter().find(|column| statics.contains_key(*column)) {
        bail!(
            "{column} is an untyped column from before {}; rewrite this segment's sensor_metadata layer (or reconvert it) to carry the typed record",
            typed
                .rsplit_once(':')
                .map_or(typed, |(archetype, _)| archetype)
        );
    }
    Ok(())
}
/// The world's gravity magnitude, `simplecv.Gravity` on `/world` (finite and positive); `None` when the recording states none.
fn gravity_ms2(statics: &Statics, imu: &str) -> Result<Option<f64>> {
    let key = format!("{WORLD}:simplecv.Gravity:magnitude_ms2");
    refuse_untyped(statics, &key, &[format!("{imu}:gravity_ms2")])?;
    if !statics.contains_key(&key) {
        return Ok(None);
    }
    // float64 m/s², as Python reads it; a cast would accept an integer column.
    let magnitude = flat(statics, &key)?;
    let magnitude = magnitude
        .as_any()
        .downcast_ref::<Float64Array>()
        .with_context(|| format!("{key}: expected float64 m/s²"))?;
    ensure!(
        magnitude.len() == 1 && magnitude.value(0).is_finite() && magnitude.value(0) > 0.0,
        "{key}: expected one finite, positive gravity magnitude"
    );
    Ok(Some(magnitude.value(0)))
}
/// The shift conversion already added to the IMU stamps, `simplecv.ImuTimeShift:applied_ns`; None when the segment
/// states none.
fn applied_imu_shift_ns(statics: &Statics, imu: &str) -> Result<Option<i64>> {
    let key = format!("{imu}:simplecv.ImuTimeShift:applied_ns");
    refuse_untyped(
        statics,
        &key,
        &[
            "applied_time_shift_ns",
            "time_shift_source",
            "time_shift_spread_ns",
        ]
        .map(|column| format!("{imu}:{column}")),
    )?;
    if !statics.contains_key(&key) {
        return Ok(None);
    }
    // int64 nanoseconds; a cast would round a float or turn a bad value into null.
    let shift = flat(statics, &key)?;
    let shift = shift
        .as_any()
        .downcast_ref::<Int64Array>()
        .with_context(|| format!("{key}: expected int64 nanoseconds"))?;
    ensure!(
        shift.len() == 1 && shift.is_valid(0),
        "{key}: expected one IMU time shift"
    );
    Ok(Some(shift.value(0)))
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
/// The IMU node's `imu_T_rig`; an IMU node without a transform must be the rig's reference sensor.
fn imu_t_rig(statics: &Statics, layout: &RigLayout) -> Result<[f64; 16]> {
    let imu = &layout.imu;
    let Some(stored) = stored_transform(statics, imu)? else {
        let reference = optional_string(statics, &format!("{}:reference", layout.rig))?;
        let id = imu.rsplit('/').next().unwrap_or(imu);
        ensure!(
            reference.as_deref() == Some(id),
            "{imu} has no Transform3D and the rig's reference is {reference:?}, so the IMU cannot be placed"
        );
        return Ok(StoredTransform {
            mat3x3: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            quaternion_xyzw: None,
            translation: [0.0; 3],
            relation: Some(2),
        }
        .sensor_t_rig()?);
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
    let mut noise = [0.0; 4];
    let mut missing = Vec::new();
    for (index, name) in noise_fields.iter().enumerate() {
        let key = format!("{imu}:simplecv.ImuCalibration:{name}");
        match (optional_number(statics, &key)?, request.imu_noise) {
            (Some(value), _) => noise[index] = value,
            (None, Some(given)) => noise[index] = given[index],
            (None, None) => missing.push(*name),
        }
    }
    ensure!(
        missing.is_empty(),
        "{imu} states no {}: the segment has no complete noise model; state one with --imu-noise <gyro_noise_density>,<accel_noise_density>,<gyro_bias_random_walk>,<accel_bias_random_walk>",
        missing.join(", ")
    );
    let shift = match (
        applied_imu_shift_ns(statics, imu)?,
        request.imu_time_shift_ns,
    ) {
        (Some(shift), _) => shift,
        (None, Some(given)) => given,
        (None, None) => bail!(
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
    use std::sync::Arc;

    use super::*;

    const IMU: &str = "/world/rig_00/imu_00";

    fn statics_with(column: &str, value: i64) -> Statics {
        let shift: ArrayRef = Arc::new(Int64Array::from(vec![value]));
        BTreeMap::from([(format!("{IMU}:{column}"), shift)])
    }

    #[test]
    fn the_typed_shift_is_read() {
        let statics = statics_with("simplecv.ImuTimeShift:applied_ns", -1_221_003);
        assert_eq!(
            applied_imu_shift_ns(&statics, IMU).unwrap(),
            Some(-1_221_003)
        );
    }

    #[test]
    fn the_untyped_shift_of_an_unmigrated_layer_is_refused_with_the_fix() {
        let statics = statics_with("applied_time_shift_ns", -14_902_432);
        let error = applied_imu_shift_ns(&statics, IMU).unwrap_err().to_string();
        assert!(
            error.contains("applied_time_shift_ns") && error.contains("rewrite"),
            "{error}"
        );
    }

    #[test]
    fn a_typed_shift_wins_over_the_untyped_column_a_base_keeps() {
        let mut statics = statics_with("simplecv.ImuTimeShift:applied_ns", 0);
        statics.extend(statics_with("applied_time_shift_ns", -14_902_432));
        assert_eq!(applied_imu_shift_ns(&statics, IMU).unwrap(), Some(0));
    }

    #[test]
    fn gravity_is_read_from_the_world_and_an_untyped_imu_column_is_refused() {
        let number = |value: f64| -> ArrayRef { Arc::new(Float64Array::from(vec![value])) };
        let typed = BTreeMap::from([(
            format!("{WORLD}:simplecv.Gravity:magnitude_ms2"),
            number(9.8),
        )]);
        let untyped = BTreeMap::from([(format!("{IMU}:gravity_ms2"), number(9.79))]);
        assert_eq!(gravity_ms2(&typed, IMU).unwrap(), Some(9.8));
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
        assert!(
            gravity_ms2(&untyped, IMU)
                .unwrap_err()
                .to_string()
                .contains("rewrite")
        );
        assert_eq!(gravity_ms2(&Statics::new(), IMU).unwrap(), None);
    }

    #[test]
    fn a_shift_that_is_not_one_valid_int64_is_refused() {
        let float: ArrayRef = Arc::new(Float64Array::from(vec![1.5]));
        let null: ArrayRef = Arc::new(Int64Array::from(vec![None::<i64>]));
        for value in [float, null] {
            let statics =
                BTreeMap::from([(format!("{IMU}:simplecv.ImuTimeShift:applied_ns"), value)]);
            assert!(applied_imu_shift_ns(&statics, IMU).is_err());
        }
    }

    #[test]
    fn any_untyped_shift_column_is_refused_with_the_fix() {
        let source: ArrayRef = Arc::new(StringArray::from(vec!["legacy"]));
        let statics = BTreeMap::from([(format!("{IMU}:time_shift_source"), source)]);
        let error = applied_imu_shift_ns(&statics, IMU).unwrap_err().to_string();
        assert!(
            error.contains("time_shift_source") && error.contains("rewrite"),
            "{error}"
        );
    }

    #[test]
    fn an_integer_gravity_is_refused() {
        let integer: ArrayRef = Arc::new(Int64Array::from(vec![10]));
        let statics =
            BTreeMap::from([(format!("{WORLD}:simplecv.Gravity:magnitude_ms2"), integer)]);
        assert!(gravity_ms2(&statics, IMU).is_err());
    }

    #[test]
    fn an_imu_without_a_shift_states_none() {
        assert_eq!(applied_imu_shift_ns(&Statics::new(), IMU).unwrap(), None);
    }
}
