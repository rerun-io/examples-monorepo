//! Shared recording queries and reference history for depth and segmentation streams.
use std::collections::BTreeMap;
use std::sync::Arc;

use re_viewer::external::{
    arrow::buffer::ScalarBuffer,
    re_chunk_store::{ChunkStoreEvent, ChunkTrackingMode, LatestAtQuery, RangeQuery},
    re_entity_db::EntityDb,
    re_log_types::{
        AbsoluteTimeRange, EntityPath, EntityPathHash, TimeInt, TimelineName, hash::Hash64,
    },
    re_sdk_types::{
        ComponentIdentifier, RowId,
        components::{VideoCodec, VideoSample},
    },
    re_viewer_context::StoredBlobCacheKey,
};

use crate::decoder::{DecodeError, LumaFrame, Sample, StreamDecoder, is_keyframe};

type SampleKey = (TimeInt, RowId);
type StreamKey = (EntityPathHash, TimelineName);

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
struct Stream<T> {
    keyframes: Vec<SampleKey>,
    decoder: StreamDecoder<SampleKey>,
    derived: T,
    used: bool,
}

pub struct StreamCache<T> {
    component: ComponentIdentifier,
    streams: BTreeMap<StreamKey, Stream<T>>,
}

impl<T: Default> StreamCache<T> {
    pub fn new(component: ComponentIdentifier) -> Self {
        Self {
            component,
            streams: BTreeMap::new(),
        }
    }

    pub fn last(&self, key: StreamKey) -> Option<(&LumaFrame, &T)> {
        let stream = self.streams.get(&key)?;
        Some((stream.decoder.last()?, &stream.derived))
    }

    pub fn frame(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        codec: VideoCodec,
    ) -> Result<Shown<&mut T>, DecodeError> {
        let component = self.component;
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
            let results = db.storage_engine().cache().range(
                tracking,
                &RangeQuery::new(timeline, range),
                path,
                [component],
            );
            let samples = results
                .get(component)
                .unwrap_or_default()
                .iter()
                .flat_map(|chunk| {
                    chunk
                        .iter_component_indices(timeline, component)
                        .zip(chunk.iter_component::<VideoSample>(component))
                        .filter_map(|(key, batch)| {
                            Some(Sample {
                                key,
                                data: batch.first()?.0.0.clone(),
                            })
                        })
                })
                .collect::<Vec<Sample<SampleKey, ScalarBuffer<u8>>>>();
            (samples, results.is_partial())
        };
        let key = (path.hash(), timeline);
        if self
            .streams
            .get(&key)
            .is_some_and(|s| s.decoder.codec() != codec)
        {
            self.streams.remove(&key);
        }
        let stream = match self.streams.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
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
                    derived: T::default(),
                    used: false,
                })
            }
        };
        stream.used = true;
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
            stream.decoder.generation(),
        )));
        Ok(Shown::Frame(
            Decoded {
                key: target,
                frame,
                content,
            },
            &mut stream.derived,
        ))
    }

    pub fn begin_frame(&mut self) {
        for stream in self.streams.values_mut() {
            stream.used = false;
        }
    }

    pub fn purge_memory(&mut self) {
        self.streams.retain(|_, s| s.used);
    }

    pub fn on_store_events(&mut self, events: &[&ChunkStoreEvent]) {
        for event in events {
            if event.is_virtual_addition() {
                self.streams.clear();
                break;
            }
            if let Some(chunk) = event.delta_chunk()
                && chunk.components().contains_component(self.component)
            {
                // Earlier samples can change the pixels of an unchanged target row.
                self.streams
                    .retain(|(entity, _), _| *entity != chunk.entity_path().hash());
            }
        }
    }

    pub fn bytes(&self, derived_bytes: impl Fn(&T) -> usize) -> usize {
        self.streams
            .values()
            .map(|s| s.decoder.last().map_or(0, |f| f.data.len()) + derived_bytes(&s.derived))
            .sum()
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

    fn at<'a>(cache: &'a mut StreamCache<()>, db: &EntityDb, time: i64) -> Shown<&'a mut ()> {
        cache
            .frame(
                db,
                &PATH.into(),
                *timeline().name(),
                TimeInt::new_temporal(time),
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
                let mut cache = StreamCache::new(field.component);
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
                assert!(matches!(at(&mut cache, &db, 0), Shown::Frame(..)));
                assert!(matches!(at(&mut cache, &db, 1), Shown::Nothing));
                let Shown::Frame(decoded, ()) = at(&mut cache, &db, 2) else {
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
            let mut cache = StreamCache::new(field.component);
            let key = row(&field, 0, Some(0));
            db.add_chunk(&row(&field, 0, Some(1))).unwrap();
            db.add_chunk(&key).unwrap();
            let Shown::Frame(decoded, ()) = at(&mut cache, &db, 0) else {
                panic!("missing delta")
            };
            assert_eq!(codes(&decoded.frame), expected(1));
        }
    }

    #[test]
    fn mid_gop_manifest_split_waits_for_missing_reference() {
        for field in components() {
            let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "split"));
            let mut cache = StreamCache::new(field.component);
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
            assert!(matches!(at(&mut cache, &db, 1), Shown::Loading));
            let events = db.add_chunk(&key).unwrap();
            cache.on_store_events(&events.iter().collect::<Vec<_>>());
            let Shown::Frame(decoded, ()) = at(&mut cache, &db, 1) else {
                panic!("missing delta")
            };
            assert_eq!(codes(&decoded.frame), expected(1));
        }
    }
}
