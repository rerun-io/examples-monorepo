//! Shared recording queries and reference history for depth and segmentation streams.
use crate::archetype::Field;
use crate::codes::DepthMapping;
use crate::decoder::{DecodeError, LumaFrame, Sample, StreamDecoder, is_keyframe};
use crate::segmentation_archetype::Mask;
use crate::segmentation_visualizer::{decode_png, luma_image};
use anyhow::{Context as _, ensure};
use re_viewer::external::{
    re_chunk_store::{ChunkStoreEvent, ChunkTrackingMode, LatestAtQuery, RangeQuery},
    re_entity_db::EntityDb,
    re_log_types::{
        AbsoluteTimeRange, EntityPath, EntityPathHash, TimeInt, TimelineName, hash::Hash64,
    },
    re_sdk_types::{
        ComponentIdentifier, RowId,
        components::{Blob as ImageBlob, MediaType, VideoCodec, VideoSample},
        encodings::Blob,
    },
    re_view,
    re_viewer_context::{ImageInfo, StoredBlobCacheKey, VisualizerExecutionOutput},
};
use std::collections::{BTreeMap, HashMap, btree_map::Entry};
use std::sync::Arc;

type SampleKey = (TimeInt, RowId);
type StreamKey = (EntityPathHash, TimelineName, ComponentIdentifier);
type Metres = Option<(StoredBlobCacheKey, DepthMapping, Blob)>;

pub struct Decoded {
    pub key: SampleKey,
    pub frame: Arc<LumaFrame>,
    pub content: StoredBlobCacheKey,
}

pub enum Shown<T> {
    Loading,
    Nothing,
    Frame(Decoded, T),
}

// Each consumer owns its derived data (e.g. mapped depth) for exactly as long as its stream.
struct Stream {
    keyframes: Vec<SampleKey>,
    decoder: StreamDecoder<SampleKey>,
    metres: Metres,
    idle: u8,
}

#[derive(Default)]
pub struct StreamCache {
    streams: BTreeMap<StreamKey, Stream>,
    pub(crate) images: HashMap<StoredBlobCacheKey, (ImageInfo, bool)>,
}

impl StreamCache {
    pub fn last_depth(
        &self,
        path: EntityPathHash,
        timeline: TimelineName,
    ) -> Option<(&LumaFrame, &Metres)> {
        let s = self
            .streams
            .get(&(path, timeline, Field::Sample.component()))?;
        Some((s.decoder.last()?, &s.metres))
    }

    pub fn sample(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        component: ComponentIdentifier,
        codec: VideoCodec,
    ) -> Result<Shown<&mut Metres>, DecodeError> {
        // Only latest-at resolves separate Clear rows and recursive clears on ancestors.
        let latest = db.latest_at(&LatestAtQuery::new(timeline, time), path, [component]);
        if latest.is_partial() {
            return Ok(Shown::Loading);
        }
        let Some(target) = latest
            .get(component)
            .filter(|chunk| chunk.num_instances(component) > 0)
            .and_then(|chunk| chunk.index(Some(&timeline)))
        else {
            return Ok(Shown::Nothing);
        };

        // Range queries preserve preroll through clears. Ignore unloaded chunks while indexing,
        // then request missing chunks only within the selected GOP.
        let read = |range, tracking| {
            let query = RangeQuery::new(timeline, range);
            let storage = db.storage_engine();
            let results = storage.cache().range(tracking, &query, path, [component]);
            let mut samples = Vec::new();
            for chunk in results.get(component).unwrap_or_default() {
                for (key, batch) in chunk
                    .iter_component_indices(timeline, component)
                    .zip(chunk.iter_component::<VideoSample>(component))
                {
                    if let Some(sample) = batch.first() {
                        samples.push(Sample {
                            key,
                            data: sample.0.0.clone(),
                        });
                    }
                }
            }
            (samples, results.is_partial())
        };
        let key = (path.hash(), timeline, component);
        if self
            .streams
            .get(&key)
            .is_some_and(|s| s.decoder.codec != codec)
        {
            self.streams.remove(&key);
        }
        let stream = match self.streams.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let decoder = StreamDecoder::new(codec)?;
                let (loaded, _) = read(AbsoluteTimeRange::EVERYTHING, ChunkTrackingMode::Ignore);
                let mut keyframes: Vec<_> = loaded
                    .into_iter()
                    .filter(|s| is_keyframe(codec, &s.data))
                    .map(|s| s.key)
                    .collect();
                keyframes.sort_unstable();
                entry.insert(Stream {
                    decoder,
                    keyframes,
                    metres: None,
                    idle: 0,
                })
            }
        };
        stream.idle = 0;
        let end = stream.keyframes.partition_point(|&k| k <= target);
        let start = stream.keyframes[..end].last().map_or(TimeInt::MIN, |k| k.0);
        let (mut samples, partial) = read(
            AbsoluteTimeRange::new(start, target.0),
            ChunkTrackingMode::Report,
        );
        if partial {
            return Ok(Shown::Loading);
        }
        samples.sort_unstable_by_key(|s| s.key);
        let Ok(index) = samples.binary_search_by_key(&target, |s| s.key) else {
            return Ok(Shown::Nothing);
        };
        let frame = stream.decoder.frame(&samples, index)?;
        let content = StoredBlobCacheKey(Hash64::hash((
            target.1,
            component,
            stream.decoder.generation,
        )));
        Ok(Shown::Frame(
            Decoded {
                key: target,
                frame,
                content,
            },
            &mut stream.metres,
        ))
    }

    pub fn depth(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        codec: VideoCodec,
        mapping: Option<DepthMapping>,
    ) -> Result<Shown<Option<Blob>>, DecodeError> {
        let (decoded, metres) =
            match self.sample(db, path, timeline, time, Field::Sample.component(), codec)? {
                Shown::Nothing => return Ok(Shown::Nothing),
                Shown::Loading => return Ok(Shown::Loading),
                Shown::Frame(decoded, metres) => (decoded, metres),
            };
        if let Some(mapping) = mapping {
            if metres
                .as_ref()
                .is_none_or(|(k, m, _)| (*k, *m) != (decoded.content, mapping))
            {
                let buffer = mapping
                    .to_metres(&decoded.frame)
                    .map_err(DecodeError::Mapping)?;
                *metres = Some((decoded.content, mapping, buffer));
            }
        } else {
            *metres = None;
        }
        Ok(Shown::Frame(
            decoded,
            metres.as_ref().map(|(_, _, b)| b.clone()),
        ))
    }

    pub fn mask_video(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        codec: VideoCodec,
        output: &VisualizerExecutionOutput,
    ) -> anyhow::Result<Option<ImageInfo>> {
        match self.sample(
            db,
            path,
            timeline,
            time,
            Mask::Video.component("sample"),
            codec,
        )? {
            Shown::Nothing => Ok(None),
            Shown::Loading => {
                output.set_missing_chunks();
                Ok(None)
            }
            Shown::Frame(d, _) => Ok(Some(luma_image(d.content, &d.frame)?)),
        }
    }

    pub fn mask_png(
        &mut self,
        results: &re_view::BlueprintResolvedLatestAtResults<'_>,
        output: &VisualizerExecutionOutput,
    ) -> anyhow::Result<Option<ImageInfo>> {
        use re_view::ComponentMappingError;
        let media = results.get_mono_with_fallback::<MediaType>(Mask::Png.component("media_type"));
        ensure!(
            media.as_str() == MediaType::PNG,
            "Segmentation requires a PNG, got {media}"
        );
        let component = Mask::Png.component("blob");
        let chunk = match results.get_unit_chunk_with_source(component, true) {
            None | Some((_, Ok(None) | Err(ComponentMappingError::NoComponentDataForQuery(_)))) => {
                return Ok(None);
            }
            Some((_, Err(ComponentMappingError::NoComponentDataForQueryButIsFetchable(_)))) => {
                output.set_missing_chunks();
                return Ok(None);
            }
            Some((_, Err(err))) => anyhow::bail!("{err}"),
            Some((_, Ok(Some(chunk)))) if chunk.num_instances(component) == 0 => return Ok(None),
            Some((_, Ok(Some(chunk)))) => chunk,
        };
        let row = chunk.row_id().context("missing segmentation row ID")?;
        // Rerun zeroes blueprint override row IDs, so hash the blob content for overrides.
        let (key, blob) = if row == RowId::ZERO {
            let blob = results
                .get_mono::<ImageBlob>(component)
                .context("missing PNG data")?;
            (
                StoredBlobCacheKey(Hash64::hash((component, &blob.0[..]))),
                Some(blob),
            )
        } else {
            (StoredBlobCacheKey::new(row, component), None)
        };
        if let Some((image, used)) = self.images.get_mut(&key) {
            *used = true;
            return Ok(Some(image.clone()));
        }
        let blob = match blob {
            Some(b) => b,
            None => results
                .get_mono::<ImageBlob>(component)
                .context("missing PNG data")?,
        };
        let image = decode_png(key, &blob.0)?;
        self.images.insert(key, (image.clone(), true));
        Ok(Some(image))
    }
}

impl re_viewer::external::re_viewer_context::Cache for StreamCache {
    fn name(&self) -> &'static str {
        "Depth and segmentation media"
    }

    fn begin_frame(&mut self) {
        self.images.retain(|_, (_, used)| std::mem::take(used));
        // Evict streams idle for >60 frames so multi-entity sessions do not retain decoders.
        self.streams.retain(|_, s| {
            s.idle = s.idle.saturating_add(1);
            s.idle <= 60
        });
    }

    fn purge_memory(&mut self) {
        self.images.clear();
        self.streams.retain(|_, s| s.idle == 0);
    }

    fn on_store_events(&mut self, events: &[&ChunkStoreEvent], _: &EntityDb) {
        for event in events {
            if event.is_virtual_addition() {
                self.streams.clear();
                break;
            }
            if let Some(chunk) = event.delta_chunk() {
                // Earlier samples can change the pixels of an unchanged target row.
                let entity = chunk.entity_path().hash();
                let components = chunk.components();
                self.streams
                    .retain(|&(e, _, c), _| e != entity || !components.contains_component(c));
            }
        }
    }
}

impl re_byte_size::MemUsageTreeCapture for StreamCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        let images: usize = self.images.values().map(|(i, _)| i.buffer.len()).sum();
        let streams: usize = self
            .streams
            .values()
            .map(|s| {
                s.decoder.last().map_or(0, |f| f.data.len())
                    + s.metres.as_ref().map_or(0, |(_, _, b)| b.len())
                    + s.keyframes.capacity() * size_of::<SampleKey>()
            })
            .sum();
        re_byte_size::MemUsageTree::Bytes((images + streams) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archetype::Field;
    use crate::decoder::testdata::{codes, expected, units};
    use crate::segmentation_archetype::Mask;
    use re_viewer::external::{
        re_chunk::{Chunk, ChunkBuilder, ChunkId, TimePoint, Timeline},
        re_log_types::{StoreId, StoreKind},
        re_sdk_types::{ComponentDescriptor, archetypes::Clear},
    };

    const PATH: &str = "camera/video";

    fn components() -> [ComponentDescriptor; 2] {
        [
            Field::Sample.descriptor(),
            Mask::Video
                .descriptors()
                .into_iter()
                .find(|d| d.component == Mask::Video.component("sample"))
                .unwrap(),
        ]
    }

    fn timeline() -> Timeline {
        Timeline::new_sequence("frame")
    }

    fn row(field: &ComponentDescriptor, time: i64, frame: Option<usize>) -> Arc<Chunk> {
        let samples: Vec<_> = frame
            .into_iter()
            .map(|i| VideoSample::from(units()[i].clone()))
            .collect();
        Arc::new(
            ChunkBuilder::new(ChunkId::new(), PATH.into())
                .with_component_batch(
                    RowId::new(),
                    TimePoint::from_iter([(timeline(), time)]),
                    (field.clone(), &samples as _),
                )
                .build()
                .unwrap(),
        )
    }

    fn at<'a>(
        cache: &'a mut StreamCache,
        db: &EntityDb,
        component: ComponentIdentifier,
        time: i64,
    ) -> Shown<&'a mut Metres> {
        cache
            .sample(
                db,
                &PATH.into(),
                *timeline().name(),
                TimeInt::new_temporal(time),
                component,
                VideoCodec::AV1,
            )
            .unwrap()
    }

    #[test]
    fn direct_recursive_and_empty_clears_preserve_preroll() {
        for field in components() {
            for clear in [
                Some((PATH, Clear::flat())),
                Some(("camera", Clear::recursive())),
                None,
            ] {
                let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "clears"));
                let mut cache = StreamCache::default();
                db.add_chunk(&row(&field, 0, Some(0))).unwrap();
                let tombstone = match clear {
                    None => row(&field, 1, None),
                    Some((path, clear)) => Arc::new(
                        ChunkBuilder::new(ChunkId::new(), path.into())
                            .with_archetype(
                                RowId::new(),
                                TimePoint::from_iter([(timeline(), 1)]),
                                &clear,
                            )
                            .build()
                            .unwrap(),
                    ),
                };
                db.add_chunk(&tombstone).unwrap();
                db.add_chunk(&row(&field, 2, Some(1))).unwrap();
                assert!(matches!(
                    at(&mut cache, &db, field.component, 0),
                    Shown::Frame(..)
                ));
                assert!(matches!(
                    at(&mut cache, &db, field.component, 1),
                    Shown::Nothing
                ));
                let Shown::Frame(decoded, _) = at(&mut cache, &db, field.component, 2) else {
                    panic!("missing delta")
                };
                assert_eq!(codes(&decoded.frame), expected(1));
            }
        }
    }

    #[test]
    fn equal_times_decode_in_row_order_across_reversed_chunks() {
        for field in components() {
            let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "ties"));
            let mut cache = StreamCache::default();
            let key = row(&field, 0, Some(0));
            db.add_chunk(&row(&field, 0, Some(1))).unwrap();
            db.add_chunk(&key).unwrap();
            let Shown::Frame(decoded, _) = at(&mut cache, &db, field.component, 0) else {
                panic!("missing delta")
            };
            assert_eq!(codes(&decoded.frame), expected(1));
        }
    }

    #[test]
    fn mid_gop_manifest_split_waits_for_missing_reference() {
        for field in components() {
            let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "split"));
            let mut cache = StreamCache::default();
            let key = row(&field, 0, Some(0));
            let delta = row(&field, 1, Some(1));
            let mut builder = re_chunk_index::RrdManifestBuilder::default();
            for (start, chunk) in [(0, &key), (100, &delta)] {
                builder
                    .append(
                        &chunk.to_chunk_batch().unwrap(),
                        re_span::Span { start, len: 100 },
                        100,
                    )
                    .unwrap();
            }
            let manifest = builder.build(db.store_id().clone()).unwrap();
            db.add_rrd_manifest_message(Arc::new(
                re_chunk_index::RrdManifest::try_new(&manifest).unwrap(),
            ));
            db.add_chunk(&delta).unwrap();
            assert!(matches!(
                at(&mut cache, &db, field.component, 1),
                Shown::Loading
            ));
            let events = db.add_chunk(&key).unwrap();
            re_viewer::external::re_viewer_context::Cache::on_store_events(
                &mut cache,
                &events.iter().collect::<Vec<_>>(),
                &db,
            );
            let Shown::Frame(decoded, _) = at(&mut cache, &db, field.component, 1) else {
                panic!("missing delta")
            };
            assert_eq!(codes(&decoded.frame), expected(1));
        }
    }
}
