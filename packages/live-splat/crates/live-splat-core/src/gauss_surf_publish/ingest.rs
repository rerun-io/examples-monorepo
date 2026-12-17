use super::{
    CameraTag, DepthCodes, References, RenderCamera,
    grid::{TIME, UW, WIDE, decode_depth, decode_rgb},
};
use crate::{
    camera::FrameCamera,
    frame::{DepthObservation, FrameSplit, PosedFrame},
};
use anyhow::{Context, Result, ensure};
use exoego_reader::{Segment, VideoCodec, decode_depth_video_luma, decode_video_rgb24};
use image::RgbImage;
use rayon::prelude::*;
use rerun::{
    ComponentIdentifier as Id, Mesh3D,
    components::{
        Blob, Color, DepthMeter, IsKeyframe, Position3D, VideoCodec as Codec, VideoSample,
    },
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
};

const PROMPT: &str = "world/rig_00/cam_00/pinhole/pred/promptda/depth";
const MESH: &str = "world/pred/promptda/mesh";
const MOGE: &str = "world/rig_00/cam_00/pinhole_moge/normals";

pub struct MeshSeed {
    pub vertices: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 3]>,
}

pub struct TrainingData {
    pub frames: Vec<PosedFrame>,
    pub normals: Vec<RgbImage>,
    pub mesh: MeshSeed,
}

async fn mesh(seg: &mut Segment) -> Result<MeshSeed> {
    let mut vertices = vec![];
    let mut colors = vec![];
    let ids = seg.static_chunks(&[MESH.into()]);
    seg.fetch(&ids, |c| {
        for batch in c.iter_component::<Position3D>(Mesh3D::descriptor_vertex_positions().component)
        {
            vertices.extend(batch.as_slice().iter().map(|v| v.0.0));
        }
        for batch in c.iter_component::<Color>(Mesh3D::descriptor_vertex_colors().component) {
            colors.extend(batch.as_slice().iter().map(|v| {
                let [r, g, b, _] = v.to_array();
                [r, g, b]
            }));
        }
        Ok(())
    })
    .await?;
    ensure!(
        !vertices.is_empty() && vertices.len() == colors.len(),
        "missing or unaligned PromptDA mesh colors"
    );
    Ok(MeshSeed { vertices, colors })
}

async fn blobs(
    seg: &mut Segment,
    path: &str,
    field: &'static str,
) -> Result<BTreeMap<i64, Vec<u8>>> {
    let id = Id::from_static_str(field);
    let ids = seg.temporal_ids_in(&[(path, id)], TIME, (i64::MIN, i64::MAX));
    let mut rows = BTreeMap::new();
    seg.fetch(&ids, |c| {
        for ((time, _), batch) in c
            .iter_component_indices(TIME.into(), id)
            .zip(c.iter_component::<Blob>(id))
        {
            let [blob] = batch.as_slice() else {
                anyhow::bail!("expected one {field} at {path}")
            };
            ensure!(
                rows.insert(time.as_i64(), blob.as_ref().to_vec()).is_none(),
                "duplicate {path} at {time:?}"
            );
        }
        Ok(())
    })
    .await?;
    Ok(rows)
}

struct Packets {
    codec: VideoCodec,
    meter: Option<f32>,
    times: Vec<i64>,
    data: Vec<Vec<u8>>,
    starts: Vec<usize>,
}

impl Packets {
    async fn read(seg: &mut Segment, path: &str, kind: &'static str) -> Result<Option<Self>> {
        let field = |name| Id::from_archetype_field(kind.into(), name);
        let sample = field("sample");
        let key = field("is_keyframe");
        let ids = seg.temporal_ids_in(&[(path, sample), (path, key)], TIME, (i64::MIN, i64::MAX));
        if ids.is_empty() {
            return Ok(None);
        }
        let mut packets = BTreeMap::new();
        let mut keys = HashSet::new();
        seg.fetch(&ids, |c| {
            for ((time, _), batch) in c
                .iter_component_indices(TIME.into(), sample)
                .zip(c.iter_component::<VideoSample>(sample))
            {
                let [pkt] = batch.as_slice() else {
                    anyhow::bail!("expected one video packet at {path}")
                };
                ensure!(
                    packets
                        .insert(time.as_i64(), pkt.0.as_ref().to_vec())
                        .is_none(),
                    "duplicate video packet at {time:?}"
                );
            }
            for ((time, _), batch) in c
                .iter_component_indices(TIME.into(), key)
                .zip(c.iter_component::<IsKeyframe>(key))
            {
                if batch.as_slice().first().is_some_and(|k| k.0.0) {
                    keys.insert(time.as_i64());
                }
            }
            Ok(())
        })
        .await?;
        let (mut codec, mut meter) = (None, None);
        let ids = seg.static_chunks(&[path.to_owned()]);
        seg.fetch(&ids, |c| {
            for batch in c.iter_component::<Codec>(field("codec")) {
                if let Some(v) = batch.as_slice().first() {
                    codec = Some(VideoCodec::from_rerun_codec(*v)?);
                }
            }
            for batch in c.iter_component::<DepthMeter>(field("meter")) {
                if let Some(v) = batch.as_slice().first() {
                    meter = Some(v.0.0);
                }
            }
            Ok(())
        })
        .await?;
        ensure!(!packets.is_empty(), "missing {path} samples");
        let (times, data): (Vec<_>, Vec<_>) = packets.into_iter().unzip();
        let mut starts = vec![0];
        starts.extend((1..times.len()).filter(|&i| keys.contains(&times[i])));
        starts.push(times.len());
        Ok(Some(Self {
            codec: codec.context("missing static codec")?,
            meter,
            times,
            data,
            starts,
        }))
    }

    fn decode<T: Send>(
        &self,
        wanted: Option<&HashSet<i64>>,
        decode: impl Fn(&[Vec<u8>]) -> Result<Vec<T>> + Sync,
    ) -> Result<BTreeMap<i64, T>> {
        // A sample depends on its preceding keyframe. Drop unselected rows within
        // each GOP before decoding another, especially for 60 Hz phone video.
        let groups = self
            .starts
            .par_windows(2)
            .map(|pair| -> Result<Vec<_>> {
                let times = &self.times[pair[0]..pair[1]];
                let keep = |t: &i64| wanted.is_none_or(|s| s.contains(t));
                let Some(last) = times.iter().rposition(keep) else {
                    return Ok(vec![]);
                };
                let frames = decode(&self.data[pair[0]..=pair[0] + last])?;
                ensure!(
                    frames.len() == last + 1,
                    "decoded frame count differs from packet count"
                );
                Ok(times
                    .iter()
                    .copied()
                    .zip(frames)
                    .filter(|(t, _)| keep(t))
                    .collect())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(groups.into_iter().flatten().collect())
    }
}

impl References {
    pub async fn load(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Ok(Self::default());
        }
        Self::read(&mut Segment::open_local(paths).await?, None).await
    }

    async fn read(seg: &mut Segment, wanted: Option<&HashSet<i64>>) -> Result<Self> {
        let mut wide = BTreeMap::new();
        if let Some(stream) = Packets::read(seg, PROMPT, "DepthVideoStream").await? {
            let meter = stream.meter.context("missing PromptDA meter")?;
            ensure!(meter.is_finite() && meter > 0., "invalid meter");
            // Training uses the last depth sample at or before the RGB packet.
            // Publication keeps the depth clock so MAE only sees exact joins.
            let samples = wanted.map(|times| {
                times
                    .iter()
                    .filter_map(|t| {
                        let end = stream.times.partition_point(|s| s <= t);
                        stream.times[..end].last().copied()
                    })
                    .collect::<HashSet<_>>()
            });
            let frames = stream.decode(samples.as_ref(), |packets| {
                decode_depth_video_luma(stream.codec, packets)
            })?;
            for (t, f) in frames {
                wide.insert(
                    t,
                    DepthCodes {
                        w: f.width,
                        h: f.height,
                        codes: f.codes,
                        meter,
                    },
                );
            }
        }
        Ok(Self {
            wide,
            uw_depth: blobs(seg, &format!("{UW}/depth"), "EncodedDepthImage:blob").await?,
            uw_rgb: blobs(seg, &format!("{UW}/rgb"), "EncodedImage:blob").await?,
            uw_normals: blobs(seg, &format!("{UW}/normals"), "EncodedImage:blob").await?,
        })
    }
}

pub async fn load_bundle(paths: &[PathBuf], bundle: &Path) -> Result<TrainingData> {
    #[derive(Deserialize)]
    struct Frame {
        #[serde(flatten)]
        camera: RenderCamera,
        holdout: bool,
    }
    #[derive(Deserialize)]
    struct Manifest {
        frames: Vec<Frame>,
    }
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read(bundle.join("transforms.json"))?)?;
    let mut holdout = HashSet::new();
    let mut cameras = vec![];
    for f in manifest.frames {
        let c = f.camera;
        if f.holdout {
            holdout.insert(c.stem.clone());
        }
        cameras.push(c);
    }
    load_posed_frames(paths, &cameras, &holdout).await
}

pub async fn load_posed_frames(
    paths: &[PathBuf],
    cameras: &[RenderCamera],
    holdout: &HashSet<String>,
) -> Result<TrainingData> {
    ensure!(
        !paths.is_empty() && !cameras.is_empty(),
        "empty training input"
    );
    let mut seg = Segment::open_local(paths).await?;
    let mesh = mesh(&mut seg).await?;
    let wide: HashSet<_> = cameras
        .iter()
        .filter(|c| c.camera == CameraTag::Wide)
        .map(|c| c.timestamp_ns)
        .collect();
    let refs = References::read(&mut seg, Some(&wide)).await?;
    let moge = blobs(&mut seg, MOGE, "EncodedImage:blob").await?;
    let mut rgb = BTreeMap::new();
    if let Some(c) = cameras.iter().find(|c| c.camera == CameraTag::Wide) {
        let stream = Packets::read(&mut seg, &format!("{WIDE}/video"), "VideoStream")
            .await?
            .context("missing wide video")?;
        rgb = stream.decode(Some(&wide), |packets| {
            decode_video_rgb24(stream.codec, c.w, c.h, packets)
        })?;
    }
    let rows = cameras
        .iter()
        .map(|c| {
            let t = c.timestamp_ns;
            (
                c,
                if c.camera == CameraTag::Wide {
                    rgb.remove(&t)
                        .zip(refs.wide.range(..=t).next_back().map(|(_, d)| d))
                } else {
                    None
                },
            )
        })
        .collect::<Vec<_>>();
    let decoded = rows
        .into_par_iter()
        .enumerate()
        .map(|(i, (c, video))| -> Result<_> {
            let t = c.timestamp_ns;
            let uw_depth;
            let (rgb, depth, normals) = match c.camera {
                CameraTag::Wide => {
                    let (color, d) = video.with_context(|| format!("missing RGB/depth at {t}"))?;
                    ensure!(
                        (color.width, color.height) == (c.w, c.h),
                        "wide video resolution mismatch"
                    );
                    (color.rgb, d, moge.range(..=t).next_back().map(|(_, b)| b))
                }
                CameraTag::Uw => {
                    uw_depth = decode_depth(refs.uw_depth.get(&t).context("missing uw depth")?)?;
                    (
                        decode_rgb(refs.uw_rgb.get(&t).context("missing uw RGB")?, c.w, c.h)?,
                        &uw_depth,
                        refs.uw_normals.get(&t),
                    )
                }
            };
            ensure!(
                (depth.w, depth.h) == (c.w, c.h),
                "training depth resolution mismatch"
            );
            let normals = image::load_from_memory(normals.context("missing normals")?)?.into_rgb8();
            ensure!(
                c.camera == CameraTag::Wide || normals.dimensions() == (c.w, c.h),
                "unaligned uw normals"
            );
            let camera = FrameCamera::pinhole(c.w, c.h, c.fl_x, c.fl_y, c.cx, c.cy)?;
            let pose = c.rdf();
            let split = if holdout.contains(&c.stem) {
                FrameSplit::Holdout
            } else {
                FrameSplit::Train
            };
            let frame = PosedFrame {
                frame_id: i.try_into()?,
                seq_index: i,
                timestamp_ns: t,
                split,
                rgb,
                camera,
                position: pose.position,
                rotation: pose.rotation,
                depth: Some(DepthObservation {
                    depth_m: depth
                        .codes
                        .iter()
                        .map(|&v| v as f32 / depth.meter)
                        .collect(),
                    camera,
                    rgb_t_depth: glam::Mat4::IDENTITY,
                    confidence: None,
                    min_confidence: 0,
                    min_depth_m: 0.01,
                    max_depth_m: 65.535,
                }),
                sparse_points: None,
                pose_source: c.stem.clone(),
            };
            Ok((frame, normals))
        })
        .collect::<Result<Vec<_>>>()?;
    let (frames, normals) = decoded.into_iter().unzip();
    Ok(TrainingData {
        frames,
        normals,
        mesh,
    })
}
