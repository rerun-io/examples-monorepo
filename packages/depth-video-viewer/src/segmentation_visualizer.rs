use crate::decoder::LumaFrame;
use crate::segmentation_archetype::Mask;
use crate::stream_cache::{Shown, StreamCache};
use anyhow::{Context as _, ensure};
use re_sdk_types::{
    RowId,
    archetypes::SegmentationImage,
    components::{Blob, DrawOrder, MediaType, Opacity, VideoCodec},
    encodings::{ChannelDatatype, ImageFormat},
    image::ImageKind,
};
use re_viewer::external::{
    re_chunk_store::ChunkStoreEvent,
    re_entity_db::EntityDb,
    re_log_types::{EntityPath, TimeInt, TimelineName},
    re_sdk_types, re_view,
    re_view_spatial::EntityDepthOffsets,
    re_viewer_context,
};
use re_viewer_context::{
    ImageInfo, ImageStats, StoredBlobCacheKey, ViewSystemRegistrator, VisualizerExecutionOutput,
    typed_fallback_for,
};
use std::{collections::HashMap, io::Cursor};

pub fn register_fallbacks(registrator: &mut ViewSystemRegistrator<'_>) {
    registrator.register_fallback_provider(Mask::Png.component("media_type"), |_| {
        MediaType::from(MediaType::PNG)
    });
    for mask in Mask::ALL {
        // Stock opacity depends on the other images in this view.
        registrator.register_fallback_provider(mask.component("opacity"), |ctx| {
            typed_fallback_for::<Opacity>(ctx, SegmentationImage::descriptor_opacity().component)
        });
        registrator.register_fallback_provider(mask.component("draw_order"), |_| {
            DrawOrder::DEFAULT_SEGMENTATION_IMAGE
        });
    }
}

// Rerun caches the palette by annotation row alone, but derives its height AND sampling
// range from these stats. Keep both fixed even when PNG and video share annotations.
pub const MASK_PALETTE: ImageStats = ImageStats {
    range: Some((0.0, u16::MAX as f64)),
    finite_range: (0.0, u16::MAX as f64),
};

pub fn image_bounds(offsets: &EntityDepthOffsets) -> (i16, i16) {
    use re_sdk_types::{Archetype as _, archetypes};
    // Rerun assigns offsets to shapes too. Only image layers anchor mask placement.
    let images = [
        archetypes::Image::name(),
        archetypes::EncodedImage::name(),
        archetypes::DepthImage::name(),
        archetypes::EncodedDepthImage::name(),
        archetypes::VideoStream::name(),
        archetypes::VideoFrameReference::name(),
        SegmentationImage::name(),
    ]
    .map(|name| name.short_name());
    let mut offsets = offsets
        .per_entity_and_visualizer
        .iter()
        .filter(|((id, _), _)| images.contains(&id.as_str()))
        .map(|(_, &offset)| offset);
    let first = offsets.next().unwrap_or(0);
    offsets.fold((first, first), |(bottom, top), offset| {
        (bottom.min(offset), top.max(offset))
    })
}

pub fn rank_masks<T>(
    mut layers: Vec<(DrawOrder, EntityPath, T)>,
    bottom: i16,
    top: i16,
) -> impl Iterator<Item = (EntityPath, T, i16)> {
    layers.sort_by(|(a, path_a, _), (b, path_b, _)| {
        a.0.0.total_cmp(&b.0.0).then_with(|| path_a.cmp(path_b))
    });
    let base = DrawOrder::DEFAULT_IMAGE.0.0;
    let below = layers.partition_point(|(order, _, _)| order.0.0.total_cmp(&base).is_lt());
    layers
        .into_iter()
        .enumerate()
        .map(move |(i, (_, path, layer))| {
            let offset = if i < below {
                bottom.saturating_sub_unsigned(u16::try_from(below - i).unwrap_or(u16::MAX))
            } else {
                top.saturating_add_unsigned(u16::try_from(i - below + 1).unwrap_or(u16::MAX))
            };
            (path, layer, offset)
        })
}

pub struct MaskCache {
    images: HashMap<StoredBlobCacheKey, (ImageInfo, bool)>,
    streams: StreamCache<()>,
}

impl Default for MaskCache {
    fn default() -> Self {
        Self {
            images: HashMap::new(),
            streams: StreamCache::new(Mask::Video.component("sample")),
        }
    }
}

impl MaskCache {
    pub fn video(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        codec: VideoCodec,
        output: &VisualizerExecutionOutput,
    ) -> anyhow::Result<Option<ImageInfo>> {
        match self.streams.frame(db, path, timeline, time, codec)? {
            Shown::Nothing => Ok(None),
            Shown::Loading => {
                output.set_missing_chunks();
                Ok(None)
            }
            Shown::Frame(decoded, ()) => Ok(Some(luma_image(decoded.content, &decoded.frame)?)),
        }
    }

    pub fn png(
        &mut self,
        results: &re_view::BlueprintResolvedLatestAtResults<'_>,
    ) -> anyhow::Result<Option<ImageInfo>> {
        let mask = Mask::Png;
        let media_type = results.get_mono_with_fallback::<MediaType>(mask.component("media_type"));
        ensure!(
            media_type.as_str() == MediaType::PNG,
            "Segmentation requires a PNG, got {media_type}"
        );
        let component = mask.component("blob");
        let Some(chunk) = results
            .get_unit_chunk_with_source(component, true)
            .map_or(Ok(None), |(_, result)| result)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .filter(|c| c.num_instances(component) > 0)
        else {
            return Ok(None);
        };
        let row = chunk.row_id().context("missing segmentation row ID")?;
        let key = StoredBlobCacheKey::new(row, component);
        if let Some((image, used)) = self.images.get_mut(&key) {
            *used = true;
            return Ok(Some(image.clone()));
        }
        let blob = results
            .get_mono::<Blob>(component)
            .context("missing PNG data")?;
        let image = decode_png(row, &blob.0)?;
        self.images.insert(key, (image.clone(), true));
        Ok(Some(image))
    }
}

impl re_viewer_context::Cache for MaskCache {
    fn name(&self) -> &'static str {
        "Segmentation images"
    }

    fn begin_frame(&mut self) {
        self.images.retain(|_, (_, used)| std::mem::take(used));
        self.streams.begin_frame();
    }

    fn purge_memory(&mut self) {
        self.images.clear();
        self.streams.purge_memory();
    }

    fn on_store_events(&mut self, events: &[&ChunkStoreEvent], _: &EntityDb) {
        self.streams.on_store_events(events);
    }
}

impl re_byte_size::MemUsageTreeCapture for MaskCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        let images: usize = self.images.values().map(|(i, _)| i.buffer.len()).sum();
        let frames = self.streams.bytes(|()| 0);
        re_byte_size::MemUsageTree::Bytes((images + frames) as u64)
    }
}

fn luma_image(
    buffer_content_hash: StoredBlobCacheKey,
    frame: &LumaFrame,
) -> anyhow::Result<ImageInfo> {
    let (width, height, bits) = (frame.width, frame.height, frame.bit_depth);
    let expected = u64::from(width) * u64::from(height);
    let size = frame.data.len() as u64;
    ensure!(bits == 8, "Segmentation needs 8-bit luma, got {bits} bits");
    ensure!(
        size == expected,
        "expected {expected} bytes of 8-bit luma, got {size}"
    );
    Ok(ImageInfo {
        buffer_content_hash,
        buffer: frame.data.clone(),
        format: ImageFormat::segmentation([width, height], ChannelDatatype::U8),
        kind: ImageKind::Segmentation,
    })
}

fn decode_png(row: RowId, bytes: &[u8]) -> anyhow::Result<ImageInfo> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    // Expanding samples would scale grayscale IDs and replace palette indices with colors.
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info()?;
    let info = reader.info();
    use png::ColorType::{Grayscale, Indexed};
    let color = info.color_type;
    ensure!(info.animation_control.is_none(), "Animated mask PNG");
    ensure!(
        matches!(color, Grayscale | Indexed),
        "Class IDs require grayscale or indexed PNG, got {color:?}"
    );
    // The decoder's allocation limit excludes the unpacked output.
    let pixels = u64::from(info.width) * u64::from(info.height);
    ensure!(pixels <= 128 * 1024 * 1024, "Mask exceeds 128 MP");
    let size = reader.output_buffer_size().context("PNG size overflow")?;
    let mut buffer = vec![0; size];
    let frame = reader.next_frame(&mut buffer)?;
    reader.finish()?;
    buffer.truncate(frame.buffer_size());
    let datatype = match frame.bit_depth {
        png::BitDepth::Sixteen => {
            for pixel in buffer.as_chunks_mut::<2>().0 {
                pixel.swap(0, 1);
            }
            ChannelDatatype::U16
        }
        png::BitDepth::Eight => ChannelDatatype::U8,
        packed => {
            let bits = packed as usize;
            let mask = (1_u8 << bits) - 1;
            let mut ids = Vec::with_capacity(pixels as usize);
            for line in buffer.chunks_exact(frame.line_size) {
                // Each row starts on a byte boundary, with the first ID in the high bits.
                for x in 0..frame.width as usize {
                    let bit = x * bits;
                    ids.push((line[bit / 8] >> (8 - bits - bit % 8)) & mask);
                }
            }
            buffer = ids;
            ChannelDatatype::U8
        }
    };
    Ok(ImageInfo::from_stored_blob(
        row,
        Mask::Png.component("blob"),
        buffer.into(),
        ImageFormat::segmentation([frame.width, frame.height], datatype),
        ImageKind::Segmentation,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use png::{BitDepth, ColorType};

    fn png(color: ColorType, depth: BitDepth, pixels: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, 3, 2);
            encoder.set_depth(depth);
            encoder.set_color(color);
            if color == ColorType::Indexed {
                encoder.set_palette(vec![255; 3 << depth as usize]);
            }
            encoder
                .write_header()
                .unwrap()
                .write_image_data(pixels)
                .unwrap();
        }
        bytes
    }

    #[test]
    fn palette_height_stays_fixed_across_class_256() {
        for id in [2_u16, 256, 2] {
            let bytes = png(
                ColorType::Grayscale,
                BitDepth::Sixteen,
                &id.to_be_bytes().repeat(6),
            );
            let image = decode_png(RowId::new(), &bytes).unwrap();
            let max = ImageStats::from_image(&image).range.unwrap().1;
            assert_eq!(max as u16, id);
            let rows = (MASK_PALETTE.range.unwrap().1 as usize + 1).div_ceil(256);
            assert_eq!(rows, 256);
            assert!(usize::from(id) / 256 < rows);
        }
    }

    #[test]
    fn fractional_and_negative_orders_rank_around_images() {
        let layers = [
            ("b", 0.1),
            ("low", -30.0),
            ("middle", -5.0),
            ("a", 0.1),
            ("high", 0.4),
            ("below", -10.5),
            ("equal", -10.0),
        ];
        let masks = layers
            .into_iter()
            .map(|(name, order): (_, f32)| (DrawOrder::from(order), EntityPath::from(name), name))
            .collect();
        let ranked: Vec<_> = rank_masks(masks, -2, 2)
            .map(|(_, name, offset)| (name, offset))
            .collect();
        assert_eq!(
            ranked,
            [
                ("low", -4),
                ("below", -3),
                ("equal", 3),
                ("middle", 4),
                ("a", 5),
                ("b", 6),
                ("high", 7)
            ]
        );
    }

    #[test]
    fn truncated_iend_is_not_a_complete_mask() {
        let bytes = png(ColorType::Grayscale, BitDepth::Eight, &[0; 6]);
        for cut in [1, 12, 18] {
            assert!(decode_png(RowId::new(), &bytes[..bytes.len() - cut]).is_err());
        }
    }

    /// PNG expansion turns 2 into 170 or a palette color, and reading padding as IDs shifts the next row.
    #[test]
    fn packed_ids_restart_at_each_scanline() {
        for color in [ColorType::Grayscale, ColorType::Indexed] {
            for (bits, packed, ids) in [
                (BitDepth::One, &[0xa0, 0x40][..], [1, 0, 1, 0, 1, 0]),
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
            ] {
                let image = decode_png(RowId::new(), &png(color, bits, packed)).unwrap();
                assert_eq!(&image.buffer[..], ids);
                assert_eq!(image.kind, ImageKind::Segmentation);
                assert_eq!([image.width(), image.height()], [3, 2]);
            }
        }
    }

    /// PNG stores 16-bit IDs big endian, which would swap class 1 and class 256 on upload.
    #[test]
    fn gray16_is_little_endian() {
        let bytes = png(
            ColorType::Grayscale,
            BitDepth::Sixteen,
            &[0, 1, 1, 0, 2, 3, 4, 5, 6, 7, 8, 9],
        );
        let image = decode_png(RowId::new(), &bytes).unwrap();
        assert_eq!(image.format.channel_datatype, Some(ChannelDatatype::U16));
        assert_eq!(&image.buffer[..], &[1, 0, 0, 1, 3, 2, 5, 4, 7, 6, 9, 8]);
    }

    /// Treating a color or alpha channel as IDs silently creates false classes.
    #[test]
    fn multichannel_png_is_ambiguous() {
        for color in [ColorType::Rgb, ColorType::Rgba, ColorType::GrayscaleAlpha] {
            let bytes = png(color, BitDepth::Eight, &vec![0; 6 * color.samples()]);
            assert!(decode_png(RowId::new(), &bytes).is_err());
        }
    }

    /// Accepting widened bytes or truncating 10-bit luma would insert zero labels or alias IDs.
    #[test]
    fn video_ids_are_exactly_eight_bits() {
        let content = StoredBlobCacheKey::new(RowId::new(), Mask::Video.component("sample"));
        let mut frame = LumaFrame {
            width: 3,
            height: 1,
            bit_depth: 8,
            data: vec![1, 2, 255].into(),
        };
        let image = luma_image(content, &frame).unwrap();
        assert_eq!(&image.buffer[..], &[1, 2, 255]);
        assert_eq!(image.kind, ImageKind::Segmentation);
        assert!(
            luma_image(
                content,
                &LumaFrame {
                    width: 3,
                    height: 1,
                    bit_depth: 8,
                    data: vec![1, 0, 2, 0, 255, 0].into(),
                }
            )
            .is_err()
        );
        frame.bit_depth = 10;
        assert!(luma_image(content, &frame).is_err());
    }

    fn mask_stream() -> (EntityDb, EntityPath, TimelineName) {
        use re_viewer::external::re_chunk::{ChunkBuilder, ChunkId, TimePoint, Timeline};
        use re_viewer::external::re_log_types::{StoreId, StoreKind};
        use std::sync::Arc;

        use re_sdk_types::components::VideoSample;
        // Frozen Python encoder output makes this sensitive to changes in rav1d's 8-bit plane layout.
        let key = VideoSample::from(vec![
            18, 0, 10, 9, 0, 0, 0, 1, 159, 249, 181, 242, 84, 50, 12, 16, 0, 128, 0, 21, 211, 72,
            139, 105, 61, 68, 226,
        ]);
        let delta = VideoSample::from(vec![
            18, 0, 50, 17, 48, 3, 128, 128, 253, 248, 70, 128, 4, 0, 24, 230, 6, 79, 248, 39, 128,
        ]);
        let intra = VideoSample::from(vec![
            18, 0, 10, 9, 0, 0, 0, 1, 159, 249, 255, 240, 84, 50, 10, 20, 0, 32, 0, 140, 156, 160,
            134, 254, 33,
        ]);
        let mut db = EntityDb::new(StoreId::random(StoreKind::Recording, "mask_test"));
        let path: EntityPath = "labels".into();
        let timeline = Timeline::new_sequence("frame");
        let sample = Mask::Video
            .descriptors()
            .into_iter()
            .find(|d| d.component == Mask::Video.component("sample"))
            .unwrap();
        let mut builder = ChunkBuilder::new(ChunkId::new(), path.clone());
        // The alternate timeline puts the same delta first, without its reference.
        let other = Timeline::new_sequence("other");
        for (time, alternate, batch) in [
            (0, 3, vec![key]),
            (1, 1, vec![]),
            (2, 0, vec![delta]),
            (3, 2, vec![intra]),
        ] {
            builder = builder.with_component_batch(
                RowId::new(),
                TimePoint::from_iter([(timeline, time), (other, alternate)]),
                (sample.clone(), &batch as _),
            );
        }
        db.add_chunk(&Arc::new(builder.build().unwrap())).unwrap();

        (db, path, *timeline.name())
    }

    #[test]
    fn switching_timelines_at_same_delta_requires_its_own_keyframe() {
        let (db, path, timeline) = mask_stream();
        let mut cache = MaskCache::default();
        let mut draw = |clock, time| {
            cache.video(
                &db,
                &path,
                clock,
                TimeInt::new_temporal(time),
                VideoCodec::AV1,
                &VisualizerExecutionOutput::default(),
            )
        };
        let first = draw(timeline, 2).unwrap().unwrap();
        let error = draw("other".into(), 0).err().unwrap();
        assert!(error.to_string().contains("no keyframe"), "{error}");
        assert_eq!(
            first.buffer_content_hash,
            draw(timeline, 2).unwrap().unwrap().buffer_content_hash
        );
    }

    #[test]
    fn same_row_mask_codec_override_cannot_return_av1() {
        let (db, path, timeline) = mask_stream();
        let mut cache = MaskCache::default();
        let mut draw = |codec| {
            cache.video(
                &db,
                &path,
                timeline,
                TimeInt::new_temporal(2),
                codec,
                &VisualizerExecutionOutput::default(),
            )
        };
        let first = draw(VideoCodec::AV1).unwrap().unwrap();
        assert_eq!(
            first.buffer_content_hash,
            draw(VideoCodec::AV1).unwrap().unwrap().buffer_content_hash
        );
        let error = draw(VideoCodec::H265).err().unwrap().to_string();
        #[cfg(target_arch = "wasm32")]
        assert!(error.contains("native-only"), "{error}");
        #[cfg(not(target_arch = "wasm32"))]
        assert!(error.contains("no keyframe"), "{error}");
        let again = draw(VideoCodec::AV1).unwrap().unwrap();
        assert_eq!(&first.buffer[..], &again.buffer[..]);
        assert_ne!(first.buffer_content_hash, again.buffer_content_hash);
        assert!(cache.images.is_empty());
    }

    #[test]
    fn av1_seeks_across_clears_preserve_class_ids() {
        let (db, path, timeline) = mask_stream();
        let mut state = MaskCache::default();
        for (time, id) in [(3, 3), (2, 2), (0, 1), (2, 2)] {
            let image = state
                .video(
                    &db,
                    &path,
                    timeline,
                    TimeInt::new_temporal(time),
                    VideoCodec::AV1,
                    &VisualizerExecutionOutput::default(),
                )
                .unwrap()
                .unwrap();
            let mut expected = [0; 256];
            expected[16] = id;
            assert_eq!(&image.buffer[..], expected);
        }
    }
}
