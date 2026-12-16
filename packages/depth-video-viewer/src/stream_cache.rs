//! Recording queries and reference history for depth streams, plus decoded segmentation PNGs.
use crate::archetype::{Field, Mask};
use crate::codes::DepthMapping;
use crate::decoder::{DecodeError, LumaFrame, Sample, StreamDecoder, is_keyframe};
use anyhow::{Context as _, ensure};
use re_viewer::external::{
    arrow::buffer::ScalarBuffer,
    re_chunk_store::{ChunkStoreEvent, ChunkTrackingMode, LatestAtQuery, RangeQuery},
    re_entity_db::EntityDb,
    re_log_types::{
        AbsoluteTimeRange, EntityPath, EntityPathHash, TimeInt, TimelineName, hash::Hash64,
    },
    re_sdk_types::{
        RowId,
        components::{Blob as ImageBlob, MediaType, VideoCodec, VideoSample},
        encodings::{Blob, ChannelDatatype, ImageFormat},
        image::ImageKind,
    },
    re_view,
    re_viewer_context::{ImageInfo, StoredBlobCacheKey, VisualizerExecutionOutput},
};
use std::collections::{BTreeMap, HashMap, btree_map::Entry};
use std::io::Cursor;
use std::sync::Arc;

type SampleKey = (TimeInt, RowId);
type StreamKey = (EntityPathHash, TimelineName);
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

struct Stream {
    keyframes: Vec<SampleKey>,
    last_time: Option<TimeInt>,
    decoder: StreamDecoder<SampleKey>,
    metres: Metres,
    idle: u8,
}

#[derive(Default)]
pub struct StreamCache {
    streams: BTreeMap<StreamKey, Stream>,
    images: HashMap<StoredBlobCacheKey, (ImageInfo, bool)>,
}

fn read_samples(
    db: &EntityDb,
    path: &EntityPath,
    tl: TimelineName,
    range: AbsoluteTimeRange,
    tracking: ChunkTrackingMode,
) -> (Vec<Sample<SampleKey, ScalarBuffer<u8>>>, bool) {
    let comp = Field::Sample.component();
    let storage = db.storage_engine();
    let res = storage
        .cache()
        .range(tracking, &RangeQuery::new(tl, range), path, [comp]);
    let mut out = Vec::new();
    for chunk in res.get(comp).unwrap_or_default() {
        let it = chunk
            .iter_component_indices(tl, comp)
            .zip(chunk.iter_component::<VideoSample>(comp));
        for (key, batch) in it {
            if let Some(s) = batch.first() {
                out.push(Sample {
                    key,
                    data: s.0.0.clone(),
                });
            }
        }
    }
    (out, res.any_missing_chunks())
}

impl StreamCache {
    pub fn last_depth(
        &self,
        path: EntityPathHash,
        tl: TimelineName,
    ) -> Option<(&LumaFrame, &Metres)> {
        let s = self.streams.get(&(path, tl))?;
        Some((s.decoder.last()?, &s.metres))
    }

    pub fn depth(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        tl: TimelineName,
        time: TimeInt,
        codec: VideoCodec,
        mapping: Option<DepthMapping>,
    ) -> Result<Shown<Option<Blob>>, DecodeError> {
        let comp = Field::Sample.component();
        // Only latest-at resolves separate Clear rows and recursive clears on ancestors.
        let latest = db.latest_at(&LatestAtQuery::new(tl, time), path, [comp]);
        // A missing chunk may hold a newer sample, or a Clear that shadows the loaded one.
        if latest.any_missing_chunks() {
            return Ok(Shown::Loading);
        }
        let target = latest
            .get_if_loaded(comp)
            .filter(|c| c.num_instances(comp) > 0);
        let Some(target) = target.and_then(|c| c.index(Some(&tl))) else {
            return Ok(Shown::Nothing);
        };
        let key = (path.hash(), tl);
        if self
            .streams
            .get(&key)
            .is_some_and(|s| s.decoder.codec() != codec)
        {
            self.streams.remove(&key);
        }
        let stream = match self.streams.entry(key) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let decoder = StreamDecoder::new(codec)?;
                let (loaded, _) = read_samples(
                    db,
                    path,
                    tl,
                    AbsoluteTimeRange::EVERYTHING,
                    ChunkTrackingMode::Ignore,
                );
                let mut keyframes = Vec::new();
                let mut last_time: Option<TimeInt> = None;
                for s in loaded {
                    last_time = Some(last_time.map_or(s.key.0, |prev| prev.max(s.key.0)));
                    if is_keyframe(codec, &s.data) {
                        keyframes.push(s.key);
                    }
                }
                keyframes.sort_unstable();
                e.insert(Stream {
                    decoder,
                    keyframes,
                    last_time,
                    metres: None,
                    idle: 0,
                })
            }
        };
        stream.idle = 0;
        let end = stream.keyframes.partition_point(|&k| k <= target);
        let start = stream.keyframes[..end].last().map_or(TimeInt::MIN, |k| k.0);
        let range = AbsoluteTimeRange::new(start, target.0);
        let (mut samples, partial) = read_samples(db, path, tl, range, ChunkTrackingMode::Report);
        if partial {
            return Ok(Shown::Loading);
        }
        samples.sort_unstable_by_key(|s| s.key);
        let Ok(idx) = samples.binary_search_by_key(&target, |s| s.key) else {
            return Ok(Shown::Nothing);
        };
        let frame = stream.decoder.frame(&samples, idx)?;
        let content = StoredBlobCacheKey(Hash64::hash((target.1, comp, stream.decoder.generation)));
        stream.metres = match mapping {
            Some(m)
                if stream
                    .metres
                    .as_ref()
                    .is_some_and(|(k, p, _)| (*k, *p) == (content, m)) =>
            {
                stream.metres.take()
            }
            Some(m) => Some((
                content,
                m,
                m.to_metres(&frame).map_err(DecodeError::Mapping)?,
            )),
            None => None,
        };
        let metres = stream.metres.as_ref().map(|(_, _, b)| b.clone());
        Ok(Shown::Frame(
            Decoded {
                key: target,
                frame,
                content,
            },
            metres,
        ))
    }

    pub fn mask_png(
        &mut self,
        results: &re_view::BlueprintResolvedLatestAtResults<'_>,
        output: &VisualizerExecutionOutput,
    ) -> anyhow::Result<Option<ImageInfo>> {
        use re_view::ComponentMappingError as E;
        let media = results.get_mono_with_fallback::<MediaType>(Mask::component("media_type"));
        ensure!(
            media.as_str() == MediaType::PNG,
            "Segmentation requires a PNG, got {media}"
        );
        let comp = Mask::component("blob");
        let chunk = match results.get_unit_chunk_with_source(comp, true) {
            None | Some((_, Ok(None) | Err(E::NoComponentDataForQuery(_)))) => return Ok(None),
            Some((_, Err(E::NoComponentDataForQueryButIsFetchable(_)))) => {
                output.set_missing_chunks();
                return Ok(None);
            }
            Some((_, Err(err))) => anyhow::bail!("{err}"),
            Some((_, Ok(Some(c)))) if c.num_instances(comp) == 0 => return Ok(None),
            Some((_, Ok(Some(c)))) => c,
        };
        let row = chunk.row_id().context("missing segmentation row ID")?;
        let read_blob = || {
            results
                .get_mono::<ImageBlob>(comp)
                .context("missing PNG data")
        };
        // Rerun zeroes blueprint override row IDs, so hash the blob content for overrides.
        let (key, blob) = if row == RowId::ZERO {
            let b = read_blob()?;
            (StoredBlobCacheKey(Hash64::hash((comp, &b.0[..]))), Some(b))
        } else {
            (StoredBlobCacheKey::new(row, comp), None)
        };
        if let Some((img, used)) = self.images.get_mut(&key) {
            *used = true;
            return Ok(Some(img.clone()));
        }
        let img = decode_png(key, &blob.map_or_else(read_blob, Ok)?.0)?;
        self.images.insert(key, (img.clone(), true));
        Ok(Some(img))
    }
}

pub fn decode_png(hash: StoredBlobCacheKey, bytes: &[u8]) -> anyhow::Result<ImageInfo> {
    let mut dec = png::Decoder::new(Cursor::new(bytes));
    // Expanding samples would scale grayscale IDs and replace palette indices with colors.
    dec.set_transformations(png::Transformations::IDENTITY);
    let mut reader = dec.read_info()?;
    let info = reader.info();
    let (color, pixels) = (
        info.color_type,
        u64::from(info.width) * u64::from(info.height),
    );
    ensure!(info.animation_control.is_none(), "Animated mask PNG");
    let ok_color = matches!(color, png::ColorType::Grayscale | png::ColorType::Indexed);
    ensure!(
        ok_color,
        "Class IDs require grayscale or indexed PNG, got {color:?}"
    );
    ensure!(pixels <= 128 * 1024 * 1024, "Mask exceeds 128 MP");
    let mut buf = vec![0; reader.output_buffer_size().context("PNG size overflow")?];
    let frame = reader.next_frame(&mut buf)?;
    reader.finish()?;
    buf.truncate(frame.buffer_size());
    let datatype = match frame.bit_depth {
        png::BitDepth::Sixteen => {
            for p in buf.as_chunks_mut::<2>().0 {
                p.swap(0, 1);
            }
            ChannelDatatype::U16
        }
        png::BitDepth::Eight => ChannelDatatype::U8,
        packed => {
            let (bits, mask) = (packed as usize, (1_u8 << packed as usize) - 1);
            buf = buf
                .chunks_exact(frame.line_size)
                .flat_map(|row| {
                    (0..frame.width as usize)
                        .map(move |x| (row[x * bits / 8] >> (8 - bits - (x * bits) % 8)) & mask)
                })
                .collect();
            ChannelDatatype::U8
        }
    };
    let format = ImageFormat::segmentation([frame.width, frame.height], datatype);
    Ok(ImageInfo {
        buffer_content_hash: hash,
        buffer: buf.into(),
        format,
        kind: ImageKind::Segmentation,
    })
}

impl re_viewer::external::re_viewer_context::Cache for StreamCache {
    fn name(&self) -> &'static str {
        "Depth and segmentation media"
    }
    fn begin_frame(&mut self) {
        self.images.retain(|_, (_, used)| std::mem::take(used));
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
        let comp = Field::Sample.component();
        for ev in events {
            if ev.is_virtual_addition() {
                self.streams.clear();
                break;
            }
            let Some(chunk) = ev.delta_chunk() else {
                continue;
            };
            if !chunk.components().contains_component(comp) {
                continue;
            }
            let entity = chunk.entity_path().hash();
            if !ev.is_addition() || chunk.is_static() {
                self.streams.retain(|&(e, _), _| e != entity);
                continue;
            }
            self.streams.retain(|&(e, tl), stream| {
                if e != entity || !chunk.timelines().contains_key(&tl) {
                    return true;
                }
                let (mut min_t, mut max_t) = (None::<TimeInt>, None::<TimeInt>);
                let mut added_kf = Vec::new();
                let it = chunk
                    .iter_component_indices(tl, comp)
                    .zip(chunk.iter_component::<VideoSample>(comp));
                for (key, batch) in it {
                    min_t = Some(min_t.map_or(key.0, |prev| prev.min(key.0)));
                    max_t = Some(max_t.map_or(key.0, |prev| prev.max(key.0)));
                    if batch
                        .first()
                        .is_some_and(|s| is_keyframe(stream.decoder.codec(), &s.0.0))
                    {
                        added_kf.push(key);
                    }
                }
                let Some(min_t) = min_t else {
                    return true;
                };
                if stream.last_time.is_some_and(|prev| min_t > prev) {
                    added_kf.sort_unstable();
                    stream.keyframes.extend(added_kf);
                    stream.last_time = max_t;
                    true
                } else {
                    false
                }
            });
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
#[expect(
    clippy::cast_possible_wrap,
    reason = "frame indices of a 24-frame fixture"
)]
pub(crate) mod tests {
    use super::*;
    use crate::decoder::testdata::{FRAMES, codes, expected, units};
    use png::{BitDepth, ColorType};
    use re_viewer::external::{
        re_chunk::{Chunk, ChunkBuilder, ChunkId, TimePoint, Timeline},
        re_log_types::{StoreId, StoreKind},
        re_sdk_types::archetypes::Clear,
        re_viewer_context::Cache as _,
    };

    pub(crate) const ENTITY: &str = "camera/depth";
    pub(crate) fn timeline() -> Timeline {
        Timeline::new_sequence("frame")
    }

    pub(crate) struct Env {
        pub db: EntityDb,
        pub cache: StreamCache,
    }

    impl Env {
        pub(crate) fn new() -> Self {
            let id = StoreId::random(StoreKind::Recording, "depth_video_test");
            Self {
                db: EntityDb::new(id),
                cache: StreamCache::default(),
            }
        }
        pub(crate) fn add(&mut self, c: &Arc<Chunk>) {
            let ev = self.db.add_chunk(c).unwrap();
            self.cache
                .on_store_events(&ev.iter().collect::<Vec<_>>(), &self.db);
        }
        fn manifest(&mut self, chunks: &[&Arc<Chunk>]) {
            let mut b = re_chunk_index::RrdManifestBuilder::default();
            for (i, c) in chunks.iter().enumerate() {
                let span = re_span::Span {
                    start: 100 * i as u64,
                    len: 100,
                };
                b.append(&c.to_chunk_batch().unwrap(), span, 100).unwrap();
            }
            let raw = b.build(self.db.store_id().clone()).unwrap();
            let m = Arc::new(re_chunk_index::RrdManifest::try_new(&raw).unwrap());
            let ev = self.db.add_rrd_manifest_message(m);
            self.cache
                .on_store_events(&ev.iter().collect::<Vec<_>>(), &self.db);
        }
        fn depth(
            &mut self,
            t: i64,
            codec: VideoCodec,
            map: Option<DepthMapping>,
        ) -> Result<Shown<Option<Blob>>, DecodeError> {
            let (p, tl, t) = (ENTITY.into(), *timeline().name(), TimeInt::new_temporal(t));
            self.cache.depth(&self.db, &p, tl, t, codec, map)
        }
        fn shown(&mut self, t: i64) -> Result<Shown<Option<Blob>>, DecodeError> {
            self.depth(t, VideoCodec::AV1, None)
        }
        fn assert_frame(&mut self, t: i64, f: usize) {
            let Ok(Shown::Frame(Decoded { frame, .. }, _)) = self.shown(t) else {
                panic!("time {t}: expected {f}");
            };
            assert_eq!(codes(&frame), expected(f), "time {t}");
        }
    }

    pub(crate) fn chunk(rows: &[(i64, Vec<VideoSample>)]) -> Arc<Chunk> {
        let mut b = ChunkBuilder::new(ChunkId::new(), ENTITY.into());
        for (t, s) in rows {
            let tp = TimePoint::from_iter([(timeline(), *t)]);
            b = b.with_component_batch(RowId::new(), tp, (Field::Sample.descriptor(), s as _));
        }
        Arc::new(b.build().unwrap())
    }

    pub(crate) fn frame_rows(
        r: std::ops::Range<usize>,
        time: impl Fn(usize) -> i64,
    ) -> Vec<(i64, Vec<VideoSample>)> {
        let u = units();
        r.map(|f| (time(f), vec![VideoSample::from(u[f].clone())]))
            .collect()
    }

    fn seq_chunk(r: std::ops::Range<usize>) -> Arc<Chunk> {
        chunk(&frame_rows(r, |f| f as i64))
    }

    pub(crate) fn make_png(color: ColorType, depth: BitDepth, pixels: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut enc = png::Encoder::new(&mut bytes, 3, 2);
        enc.set_depth(depth);
        enc.set_color(color);
        if color == ColorType::Indexed {
            enc.set_palette(vec![255; 3 << depth as usize]);
        }
        enc.write_header()
            .unwrap()
            .write_image_data(pixels)
            .unwrap();
        bytes
    }

    #[test]
    #[expect(
        deprecated,
        reason = "Rerun 0.45 deprecates logging recursive clears but still honours recorded ones"
    )]
    fn clears_equal_times_empty_samples_and_restarts() {
        for clear in [
            Some((ENTITY, Clear::flat())),
            Some(("camera", Clear::recursive())),
            None,
        ] {
            let mut e = Env::new();
            e.db.add_chunk(&chunk(&frame_rows(0..1, |_| 0))).unwrap();
            let tomb = match clear {
                None => chunk(&[(1, vec![])]),
                Some((p, c)) => {
                    let tp = TimePoint::from_iter([(timeline(), 1)]);
                    let b = ChunkBuilder::new(ChunkId::new(), p.into()).with_archetype(
                        RowId::new(),
                        tp,
                        &c,
                    );
                    Arc::new(b.build().unwrap())
                }
            };
            e.db.add_chunk(&tomb).unwrap();
            e.db.add_chunk(&chunk(&frame_rows(1..2, |_| 2))).unwrap();
            e.assert_frame(0, 0);
            assert!(matches!(e.shown(1), Ok(Shown::Nothing)));
            e.assert_frame(2, 1);
        }
        let (mut e, key) = (Env::new(), chunk(&frame_rows(0..1, |_| 0)));
        e.db.add_chunk(&chunk(&frame_rows(1..2, |_| 0))).unwrap();
        e.db.add_chunk(&key).unwrap();
        e.assert_frame(0, 1);

        let mut e = Env::new();
        let mut rows = frame_rows(0..5, |f| f as i64);
        rows.push((5, vec![]));
        rows.extend(frame_rows(5..10, |f| f as i64 + 1));
        e.add(&chunk(&rows));
        for (t, f) in [(3, 3), (6, 5), (2, 2), (10, 9), (4, 4)] {
            e.assert_frame(t, f);
            assert!(matches!(e.shown(5), Ok(Shown::Nothing)));
        }

        let mut e = Env::new();
        let mut rows = frame_rows(0..3, |f| f as i64);
        rows.push((3, vec![VideoSample::from(Vec::<u8>::new())]));
        e.add(&chunk(&rows));
        e.assert_frame(2, 2);
        assert!(matches!(e.shown(3), Err(DecodeError::EmptySample)));
        e.assert_frame(1, 1);

        // Strictly later appends extend the keyframe index in place without dropping the stream.
        let mut e = Env::new();
        e.add(&seq_chunk(0..5));
        e.assert_frame(4, 4);
        e.add(&seq_chunk(5..12));
        assert!(
            e.cache
                .last_depth(EntityPath::from(ENTITY).hash(), *timeline().name())
                .is_some()
        );
        e.assert_frame(4, 4);
        e.assert_frame(7, 7);
        e.assert_frame(11, 11);

        // Late insertion overlapping history invalidates the stream and refreshes reference frames.
        let mut e = Env::new();
        e.add(&chunk(&frame_rows(0..2, |f| f as i64)));
        let Ok(Shown::Frame(before, _)) = e.shown(1) else {
            panic!("missing initial delta");
        };
        assert_eq!(codes(&before.frame), expected(1));
        e.add(&chunk(&frame_rows(10..11, |_| 0)));
        assert!(
            e.cache
                .last_depth(EntityPath::from(ENTITY).hash(), *timeline().name())
                .is_none()
        );
        let Ok(Shown::Frame(after, _)) = e.shown(1) else {
            panic!("missing refreshed delta");
        };
        assert_eq!(before.key, after.key);
        assert_ne!(before.content, after.content);
        assert_ne!(codes(&before.frame), codes(&after.frame));
    }

    #[test]
    fn manifest_partial_chunks_log_codes_and_codec_switch() {
        let (mut e, key, delta) = (
            Env::new(),
            chunk(&frame_rows(0..1, |_| 0)),
            chunk(&frame_rows(1..2, |_| 1)),
        );
        e.manifest(&[&key, &delta]);
        e.add(&delta);
        assert!(matches!(e.shown(1), Ok(Shown::Loading)));
        e.add(&key);
        e.assert_frame(1, 1);

        let (mut e, first, later) = (Env::new(), seq_chunk(0..10), seq_chunk(10..FRAMES));
        e.manifest(&[&first, &later]);
        assert!(matches!(e.shown(5), Ok(Shown::Loading)));
        e.add(&first);
        e.assert_frame(5, 5);
        e.assert_frame(9, 9);
        assert!(matches!(e.shown(15), Ok(Shown::Loading)));
        e.add(&later);
        e.assert_frame(15, 15);
        e.assert_frame(3, 3);

        let mut e = Env::new();
        e.add(&seq_chunk(0..3));
        let maps = [
            DepthMapping::new(0.1, 10.0, None, true).unwrap(),
            DepthMapping::new(0.5, 4.0, None, true).unwrap(),
        ];
        let seen: Vec<_> = maps
            .into_iter()
            .map(|m| {
                let Ok(Shown::Frame(Decoded { frame, .. }, Some(metres))) =
                    e.depth(2, VideoCodec::AV1, Some(m))
                else {
                    panic!();
                };
                assert_eq!(codes(&frame), expected(2));
                assert_eq!(&metres[..], &m.to_metres(&frame).unwrap()[..]);
                metres
            })
            .collect();
        assert_ne!(&seen[0][..], &seen[1][..]);
        #[cfg(not(target_arch = "wasm32"))]
        {
            e.assert_frame(1, 1);
            assert!(matches!(
                e.depth(1, VideoCodec::H265, None),
                Err(DecodeError::NoKeyframe(2))
            ));
            e.assert_frame(1, 1);
        }
    }

    #[test]
    fn decode_png_handles_packed_gray16_truncation_and_multichannel() {
        let key = || StoredBlobCacheKey::new(RowId::new(), Mask::component("blob"));
        let bytes = make_png(ColorType::Grayscale, BitDepth::Eight, &[0; 6]);
        for cut in [1, 12, 18] {
            assert!(decode_png(key(), &bytes[..bytes.len() - cut]).is_err());
        }
        let cases: &[(BitDepth, &[u8], [u8; 6])] = &[
            (BitDepth::One, &[0xa0, 0x40], [1, 0, 1, 0, 1, 0]),
            (BitDepth::Two, &[0x18, 0xe4], [0, 1, 2, 3, 2, 1]),
            (
                BitDepth::Four,
                &[0x03, 0xf0, 0xb2, 0x10],
                [0, 3, 15, 11, 2, 1],
            ),
            (
                BitDepth::Eight,
                &[0, 1, 2, 17, 128, 255],
                [0, 1, 2, 17, 128, 255],
            ),
        ];
        for color in [ColorType::Grayscale, ColorType::Indexed] {
            for &(bits, packed, ids) in cases {
                let img = decode_png(key(), &make_png(color, bits, packed)).unwrap();
                assert_eq!(
                    (&img.buffer[..], img.kind, img.width(), img.height()),
                    (&ids[..], ImageKind::Segmentation, 3, 2)
                );
            }
        }
        let g16_bytes = make_png(
            ColorType::Grayscale,
            BitDepth::Sixteen,
            &[0, 1, 1, 0, 2, 3, 4, 5, 6, 7, 8, 9],
        );
        let g16 = decode_png(key(), &g16_bytes).unwrap();
        assert_eq!(g16.format.channel_datatype, Some(ChannelDatatype::U16));
        assert_eq!(&g16.buffer[..], &[1, 0, 0, 1, 3, 2, 5, 4, 7, 6, 9, 8]);
        for color in [ColorType::Rgb, ColorType::Rgba, ColorType::GrayscaleAlpha] {
            let png = make_png(color, BitDepth::Eight, &vec![0; 6 * color.samples()]);
            assert!(decode_png(key(), &png).is_err());
        }
    }
}
