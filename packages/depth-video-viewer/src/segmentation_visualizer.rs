use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;

use anyhow::{Context as _, ensure};
use re_renderer::renderer::{RectangleOptions, TextureFilterMag, TextureFilterMin, TexturedRect};
use re_sdk_types::{
    ComponentIdentifier, RowId, View as _,
    archetypes::SegmentationImage,
    blueprint::views::{Spatial2DView, Spatial3DView},
    components::{Blob, DrawOrder, MediaType, Opacity, VideoCodec, VideoSample},
    datatypes::ChannelDatatype,
    encodings::ImageFormat,
    image::ImageKind,
};
use re_view_spatial::{
    EntityDepthOffsets, PickableRectSourceData, PickableTexturedRect, SpaceKind,
    SpatialViewVisualizerData, TransformTreeContext,
};
use re_viewer::external::{
    arrow::buffer::ScalarBuffer,
    re_chunk::Chunk,
    re_chunk_store::{ChunkStoreEvent, ChunkTrackingMode, RangeQuery},
    re_entity_db::EntityDb,
    re_log_types::{AbsoluteTimeRange, EntityPath, EntityPathHash, TimeInt, TimelineName},
    re_renderer, re_sdk_types, re_view, re_view_spatial, re_viewer_context,
};
use re_viewer_context::{
    Annotations, IdentifiedViewSystem, ImageInfo, ImageStatsCache, ViewContext,
    ViewContextCollection, ViewQuery, ViewSystemExecutionError, ViewSystemIdentifier,
    ViewSystemRegistrator, ViewerReportSeverity, VisualizerExecutionOutput, VisualizerQueryInfo,
    VisualizerSystem, gpu_bridge, typed_fallback_for,
};

use crate::decoder::{LumaFrame, Sample, StreamDecoder, is_keyframe};
use crate::segmentation_archetype::Mask;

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

#[derive(Default)]
pub struct EncodedSegmentationImageVisualizer;

impl IdentifiedViewSystem for EncodedSegmentationImageVisualizer {
    fn identifier() -> ViewSystemIdentifier {
        Mask::Png.name().short_name().into()
    }
}

impl VisualizerSystem for EncodedSegmentationImageVisualizer {
    fn affinity(&self) -> Option<re_sdk_types::ViewClassIdentifier> {
        Some(Spatial2DView::identifier())
    }

    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        let fields = Mask::Png.descriptors();
        VisualizerQueryInfo::single_required_component::<Blob>(&fields[0], &fields)
    }

    fn execute(
        &self,
        ctx: &ViewContext<'_>,
        query: &ViewQuery<'_>,
        systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        execute(Mask::Png, ctx, query, systems)
    }
}

#[derive(Default)]
pub struct SegmentationVideoStreamVisualizer;

impl IdentifiedViewSystem for SegmentationVideoStreamVisualizer {
    fn identifier() -> ViewSystemIdentifier {
        Mask::Video.name().short_name().into()
    }
}

impl VisualizerSystem for SegmentationVideoStreamVisualizer {
    fn affinity(&self) -> Option<re_sdk_types::ViewClassIdentifier> {
        Some(Spatial2DView::identifier())
    }

    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        let fields = Mask::Video.descriptors();
        VisualizerQueryInfo::single_required_component::<VideoCodec>(&fields[0], &fields)
    }

    fn execute(
        &self,
        ctx: &ViewContext<'_>,
        query: &ViewQuery<'_>,
        systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        execute(Mask::Video, ctx, query, systems)
    }
}

fn execute(
    mask: Mask,
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    systems: &ViewContextCollection,
) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
    let output = VisualizerExecutionOutput::default();
    let mut spatial = SpatialViewVisualizerData::default();
    let transforms = systems.get::<TransformTreeContext>(&output)?;
    let offsets = systems.get::<EntityDepthOffsets>(&output)?;
    let latest = query.latest_at_query();
    let annotations = re_view::AnnotationMapCache::for_query(ctx.viewer_ctx, &latest);
    let fields = mask.descriptors();
    let id = mask.name().short_name().into();

    for (data, instruction) in query.iter_visualizer_instruction_for(id) {
        let path = &data.entity_path;
        let report = |message| {
            output.report_unspecified_source(instruction.id, ViewerReportSeverity::Error, message);
        };
        let transform = match transforms.target_from_entity_path(path.hash()) {
            Some(Ok(transform)) => transform,
            Some(Err(err)) => {
                report(format!("Invalid transform: {err}"));
                continue;
            }
            None => {
                report("No transform to the view origin.".to_owned());
                continue;
            }
        };
        let root = transform.tree_root();
        let has_pinhole = transforms.pinhole_tree_root_info(root).is_some();
        if ctx.view_class_identifier == Spatial3DView::identifier() && !has_pinhole {
            report("A segmentation image in 3D needs a pinhole ancestor.".to_owned());
            continue;
        }
        if ctx.view_class_identifier == Spatial2DView::identifier()
            && has_pinhole
            && transforms.target_frame_pinhole_root() != Some(root)
        {
            report("The segmentation image and the 2D view must share a pinhole.".to_owned());
            continue;
        }

        let annotation_context = annotations.find(path);
        let results = re_view::latest_at_with_blueprint_resolved_data(
            ctx,
            annotation_context,
            &latest,
            data,
            fields.iter().map(|d| d.component),
            Some(instruction),
        );
        if results.any_missing_chunks() {
            output.set_missing_chunks();
            continue;
        }
        let image = ctx
            .viewer_ctx
            .store_context
            .memoizer::<MaskCache, _>(|cache| {
                cache.image(mask, &results, ctx.recording(), query, &output)
            });
        let image = match image {
            Ok(Some(image)) => image,
            Ok(None) => continue,
            Err(err) => {
                report(format!("{err:#}"));
                continue;
            }
        };
        let stats = ctx
            .viewer_ctx
            .store_context
            .memoizer_read_or_compute::<ImageStatsCache, _, _>(&image);
        let classes = annotation_context.unwrap_or_else(|| Annotations::missing_ref());
        let texture = match gpu_bridge::image_to_gpu(
            ctx.viewer_ctx.render_ctx(),
            &path.to_string(),
            &image,
            &stats,
            Some(classes),
            None,
        ) {
            Ok(texture) => texture,
            Err(err) => {
                report(err.to_string());
                continue;
            }
        };
        let opacity = results.get_mono_with_fallback::<Opacity>(mask.component("opacity"));
        let order = results.get_mono_with_fallback::<DrawOrder>(mask.component("draw_order"));
        let world = transform
            .single_transform_required_for_entity(path, mask.name())
            .as_affine3a();
        let textured_rect = TexturedRect {
            top_left_corner_position: world.transform_point3(glam::Vec3::ZERO),
            extent_u: world.transform_vector3(glam::Vec3::X * image.width() as f32),
            extent_v: world.transform_vector3(glam::Vec3::Y * image.height() as f32),
            colormapped_texture: texture,
            options: RectangleOptions {
                texture_filter_magnification: TextureFilterMag::Nearest,
                texture_filter_minification: TextureFilterMin::Nearest,
                multiplicative_tint: re_renderer::Rgba::from_white_alpha(opacity.0.clamp(0.0, 1.0)),
                depth_offset: mask_offset(offsets, order),
                outline_mask: query.highlights.entity_outline_mask(path.hash()).overall,
            },
        };
        spatial.add_pickable_rect(
            PickableTexturedRect {
                ent_path: path.clone(),
                textured_rect,
                source_data: PickableRectSourceData::Image {
                    image,
                    depth_meter: None,
                },
            },
            SpaceKind::TwoD,
        );
    }
    Ok(output
        .with_draw_data([PickableTexturedRect::to_draw_data(
            ctx.viewer_ctx.render_ctx(),
            &spatial.pickable_rects,
        )?])
        .with_visualizer_data(spatial))
}

fn mask_offset(offsets: &EntityDepthOffsets, order: DrawOrder) -> re_renderer::DepthOffset {
    // Rerun's private ranking excludes extensions. Anchor zero above the image layers.
    let top_image = offsets
        .per_entity_and_visualizer
        .iter()
        .filter(|((id, _), _)| {
            matches!(
                id.as_str(),
                "Image"
                    | "EncodedImage"
                    | "DepthImage"
                    | "EncodedDepthImage"
                    | "VideoStream"
                    | "VideoFrameReference"
                    | "SegmentationImage"
            )
        })
        .map(|(_, &offset)| offset)
        .max()
        .map_or(0, |offset| offset.saturating_add(1));
    top_image.saturating_add(order.0.0.round() as i16)
}

type SampleKey = (TimeInt, RowId);

fn video_samples(
    chunks: &[Chunk],
    timeline: TimelineName,
    component: ComponentIdentifier,
) -> impl Iterator<Item = Sample<SampleKey, ScalarBuffer<u8>>> {
    // The latest-at query handles clears. They hide the image without breaking inter-frame references.
    chunks.iter().flat_map(move |chunk| {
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
}

struct VideoState {
    codec: VideoCodec,
    decoder: StreamDecoder<SampleKey>,
    keyframes: Vec<TimeInt>,
    used: bool,
}

impl VideoState {
    fn new(
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        codec: VideoCodec,
    ) -> anyhow::Result<Self> {
        let decoder = StreamDecoder::new(codec)?;
        let component = Mask::Video.component("sample");
        // Only the GOP containing the cursor should request unloaded chunks.
        let loaded = db.storage_engine().cache().range(
            ChunkTrackingMode::Ignore,
            &RangeQuery::new(timeline, AbsoluteTimeRange::EVERYTHING),
            path,
            [component],
        );
        let mut keyframes: Vec<_> = video_samples(
            loaded.get(component).unwrap_or_default(),
            timeline,
            component,
        )
        .filter(|sample| is_keyframe(codec, &sample.data))
        .map(|sample| sample.key.0)
        .collect();
        keyframes.sort_unstable();
        Ok(Self {
            codec,
            decoder,
            keyframes,
            used: true,
        })
    }

    fn image(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        output: &VisualizerExecutionOutput,
    ) -> anyhow::Result<Option<ImageInfo>> {
        self.used = true;
        let end = self.keyframes.partition_point(|&key| key <= time);
        let start = self.keyframes[..end]
            .last()
            .copied()
            .unwrap_or(TimeInt::MIN);
        let component = Mask::Video.component("sample");
        let range = db.storage_engine().cache().range(
            ChunkTrackingMode::Report,
            &RangeQuery::new(timeline, AbsoluteTimeRange::new(start, time)),
            path,
            [component],
        );
        if range.is_partial() {
            output.set_missing_chunks();
            return Ok(None);
        }
        let mut samples: Vec<_> = video_samples(
            range.get(component).unwrap_or_default(),
            timeline,
            component,
        )
        .collect();
        samples.sort_unstable_by_key(|s| s.key);
        let Some(target) = samples.last() else {
            return Ok(None);
        };
        let frame = self.decoder.frame(&samples, samples.len() - 1)?;
        Ok(Some(luma_image(target.key.1, &frame)?))
    }
}

#[derive(Default)]
struct MaskCache {
    images: HashMap<re_viewer_context::StoredBlobCacheKey, (ImageInfo, bool)>,
    streams: BTreeMap<(EntityPathHash, TimelineName), VideoState>,
}

impl MaskCache {
    fn image(
        &mut self,
        mask: Mask,
        results: &re_view::BlueprintResolvedLatestAtResults<'_>,
        db: &EntityDb,
        query: &ViewQuery<'_>,
        output: &VisualizerExecutionOutput,
    ) -> anyhow::Result<Option<ImageInfo>> {
        let component = match mask {
            Mask::Png => {
                let media_type =
                    results.get_mono_with_fallback::<MediaType>(mask.component("media_type"));
                ensure!(
                    media_type.as_str() == MediaType::PNG,
                    "Segmentation requires a PNG, got {media_type}"
                );
                mask.component("blob")
            }
            Mask::Video => mask.component("sample"),
        };
        let Some((_, resolved)) = results.get_unit_chunk_with_source(component, true) else {
            return Ok(None);
        };
        let Some(chunk) = resolved.map_err(|e| anyhow::anyhow!("{e}"))? else {
            return Ok(None);
        };
        if chunk.num_instances(component) == 0 {
            return Ok(None);
        }
        let row = chunk.row_id().context("missing segmentation row ID")?;
        let key = re_viewer_context::StoredBlobCacheKey::new(row, component);
        if let Some((image, used)) = self.images.get_mut(&key) {
            *used = true;
            return Ok(Some(image.clone()));
        }
        let image = match mask {
            Mask::Png => {
                let blob = results
                    .get_mono::<Blob>(component)
                    .context("missing PNG data")?;
                decode_png(row, &blob.0)?
            }
            Mask::Video => {
                let path = results.entity_path();
                let codec = results
                    .get_mono::<VideoCodec>(mask.component("codec"))
                    .context("missing segmentation video codec")?;
                let state = match self.streams.entry((path.hash(), query.timeline)) {
                    std::collections::btree_map::Entry::Occupied(entry) => {
                        let state = entry.into_mut();
                        if state.codec != codec {
                            *state = VideoState::new(db, path, query.timeline, codec)?;
                        }
                        state
                    }
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(VideoState::new(db, path, query.timeline, codec)?)
                    }
                };
                let Some(image) = state.image(db, path, query.timeline, query.latest_at, output)?
                else {
                    return Ok(None);
                };
                image
            }
        };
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
        for state in self.streams.values_mut() {
            state.used = false;
        }
    }

    fn purge_memory(&mut self) {
        self.images.clear();
        self.streams.retain(|_, state| state.used);
    }

    fn on_store_events(&mut self, events: &[&ChunkStoreEvent], _: &EntityDb) {
        let sample = Mask::Video.component("sample");
        let codec = Mask::Video.component("codec");
        for event in events {
            if event.is_virtual_addition() {
                self.streams.clear();
                self.images.clear();
            } else if let Some(chunk) = event.delta_chunk()
                && (chunk.components().contains_component(sample)
                    || chunk.components().contains_component(codec))
            {
                // Earlier samples can change the reference frames of an unchanged target row.
                self.streams
                    .retain(|(entity, _), _| *entity != chunk.entity_path().hash());
                self.images.clear();
            }
        }
    }
}

impl re_byte_size::MemUsageTreeCapture for MaskCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        let images = self
            .images
            .values()
            .map(|(image, _)| image.buffer.len())
            .sum::<usize>();
        let frames = self
            .streams
            .values()
            .map(|state| state.decoder.last().map_or(0, |frame| frame.data.len()))
            .sum::<usize>();
        re_byte_size::MemUsageTree::Bytes((images + frames) as u64)
    }
}

fn luma_image(row: RowId, frame: &LumaFrame) -> anyhow::Result<ImageInfo> {
    ensure!(
        frame.bit_depth == 8,
        "Segmentation needs 8-bit luma, got {} bits",
        frame.bit_depth
    );
    let expected_bytes = usize::try_from(frame.width)
        .ok()
        .zip(usize::try_from(frame.height).ok())
        .and_then(|(w, h)| w.checked_mul(h))
        .context("segmentation dimensions overflow")?;
    ensure!(
        frame.data.len() == expected_bytes,
        "expected {expected_bytes} bytes of 8-bit luma, got {}",
        frame.data.len()
    );
    Ok(ImageInfo::from_stored_blob(
        row,
        Mask::Video.component("sample"),
        frame.data.clone(),
        ImageFormat::segmentation([frame.width, frame.height], ChannelDatatype::U8),
        ImageKind::Segmentation,
    ))
}

fn decode_png(row: RowId, bytes: &[u8]) -> anyhow::Result<ImageInfo> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    // Expanding samples would scale grayscale IDs and replace palette indices with colors.
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info()?;
    let info = reader.info();
    ensure!(
        matches!(
            info.color_type,
            png::ColorType::Grayscale | png::ColorType::Indexed
        ),
        "Class IDs require grayscale or indexed PNG, got {:?}",
        info.color_type
    );
    // The decoder's own allocation limit excludes the caller's unpacked output buffer.
    ensure!(
        u64::from(info.width) * u64::from(info.height) <= 128 * 1024 * 1024,
        "Segmentation PNG exceeds 128 megapixels"
    );
    let mut buffer = vec![
        0;
        reader
            .output_buffer_size()
            .context("PNG dimensions overflow")?
    ];
    let frame = reader.next_frame(&mut buffer)?;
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
            let mut ids = Vec::with_capacity(frame.width as usize * frame.height as usize);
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
        let mut frame = LumaFrame {
            width: 3,
            height: 1,
            bit_depth: 8,
            data: vec![1, 2, 255].into(),
        };
        let image = luma_image(RowId::new(), &frame).unwrap();
        assert_eq!(&image.buffer[..], &[1, 2, 255]);
        assert_eq!(image.kind, ImageKind::Segmentation);
        assert!(
            luma_image(
                RowId::new(),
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
        assert!(luma_image(RowId::new(), &frame).is_err());
    }

    /// Dropping the reference frame across a clear, or using the previous seek's Y plane, changes ID (0,1).
    #[test]
    fn av1_seeks_across_clears_preserve_class_ids() {
        use re_viewer::external::re_chunk::{ChunkBuilder, ChunkId, TimePoint, Timeline};
        use re_viewer::external::re_log_types::{StoreId, StoreKind};
        use std::sync::Arc;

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
        for (time, batch) in [
            (0, vec![key]),
            (1, vec![]),
            (2, vec![delta]),
            (3, vec![intra]),
        ] {
            builder = builder.with_component_batch(
                RowId::new(),
                TimePoint::from_iter([(timeline, time)]),
                (sample.clone(), &batch as _),
            );
        }
        db.add_chunk(&Arc::new(builder.build().unwrap())).unwrap();
        let mut state = VideoState::new(&db, &path, *timeline.name(), VideoCodec::AV1).unwrap();
        for (time, id) in [(3, 3), (2, 2), (0, 1), (2, 2)] {
            let image = state
                .image(
                    &db,
                    &path,
                    *timeline.name(),
                    TimeInt::new_temporal(time),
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
