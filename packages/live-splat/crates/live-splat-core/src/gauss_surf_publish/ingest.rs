use super::{
    DepthCodes, References,
    grid::{TIME, UW},
};
use anyhow::{Context, Result, ensure};
use exoego_reader::{Segment, VideoCodec, decode_depth_video_luma};
use rayon::prelude::*;
use rerun::{
    ComponentIdentifier as Id,
    components::{Blob, DepthMeter, IsKeyframe, VideoCodec as Codec, VideoSample},
};
use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
};

const PROMPT: &str = "world/rig_00/cam_00/pinhole/pred/promptda/depth";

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
        decode: impl Fn(&[Vec<u8>]) -> Result<Vec<T>> + Sync,
    ) -> Result<BTreeMap<i64, T>> {
        let groups = self
            .starts
            .par_windows(2)
            .map(|pair| -> Result<Vec<_>> {
                let times = &self.times[pair[0]..pair[1]];
                let frames = decode(&self.data[pair[0]..pair[1]])?;
                ensure!(
                    frames.len() == times.len(),
                    "decoded frame count differs from packet count"
                );
                Ok(times.iter().copied().zip(frames).collect())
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
        Self::read(&mut Segment::open_local(paths).await?).await
    }

    async fn read(seg: &mut Segment) -> Result<Self> {
        let mut wide = BTreeMap::new();
        if let Some(stream) = Packets::read(seg, PROMPT, "DepthVideoStream").await? {
            let meter = stream.meter.context("missing PromptDA meter")?;
            ensure!(meter.is_finite() && meter > 0., "invalid meter");
            let frames = stream.decode(|packets| decode_depth_video_luma(stream.codec, packets))?;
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
