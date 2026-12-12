use crate::archetype::{self, Field};
use crate::codes::DepthMapping;
use crate::color_cloud::{ColorDepthCloud, ColorDepthCloudDrawData};
use crate::decoder::DecodeError;
use crate::segmentation_archetype::Mask;
use crate::segmentation_visualizer::{MASK_PALETTE, MaskCache, image_bounds, rank_masks};
use crate::stream_cache::{Decoded, Shown, StreamCache};
use anyhow::Context as _;
use re_renderer::renderer::{
    ColormappedTexture, DepthCloud, DepthCloudDrawData, DepthClouds, RectangleOptions,
    TextureFilterMag as Mag, TextureFilterMin as Min, TexturedRect,
};
use re_sdk_types::archetypes::VideoStream;
use re_sdk_types::blueprint::views::{Spatial2DView, Spatial3DView};
use re_sdk_types::components::{
    Blob as ImageBlob, Bool, Colormap, DepthMeter, DrawOrder, FillRatio, MagnificationFilter,
    Opacity, Scalar, ValueRange, VideoCodec,
};
use re_sdk_types::encodings::{Blob, ChannelDatatype};
use re_sdk_types::{ComponentDescriptor, ComponentIdentifier, View as _};
use re_video::player::{DecoderDelayState, VideoPlaybackIssueSeverity};
use re_view_spatial::{
    EntityDepthOffsets, PickableRectSourceData, PickableTexturedRect, SpaceKind,
    SpatialViewVisualizerData, TransformTreeContext,
};
use re_viewer::external::{
    egui,
    re_chunk_store::{ChunkStoreEvent, ChunkTrackingMode, LatestAtQuery},
    re_entity_db::EntityDb,
    re_log_types::{EntityPath, TimeInt, TimelineName, hash::Hash64},
    re_renderer, re_sdk_types, re_view, re_view_spatial, re_viewer_context,
};
use re_viewer_context::{
    Annotations, AppContext, ColormapWithRange, IdentifiedViewSystem, ImageInfo, ImageStats,
    MaybeMutRef, StoreViewContext, StoredBlobCacheKey, SystemCommand, SystemCommandSender as _,
    TimeControlCommand, VideoStoreSource, VideoStreamCache, ViewContext, ViewContextCollection,
    ViewQuery, ViewSystemExecutionError, ViewSystemIdentifier, ViewSystemRegistrator,
    ViewerReportSeverity, VisualizerExecutionOutput, VisualizerQueryInfo, VisualizerSystem,
    gpu_bridge, video_stream_time_from_query,
};
use std::sync::Arc;

const DEFAULT_BIT_DEPTH: u8 = 10;

const COLOR_CLOUD_PLAYER_SALT: u64 = 0x6465_7074_685f_7276;

pub fn register_fallbacks(registrator: &mut ViewSystemRegistrator<'_>) {
    registrator.register_fallback_provider(Field::Colormap.component(), |_| {
        ColormapWithRange::DEFAULT_DEPTH_COLORMAP
    });
    registrator.register_fallback_provider(Field::Meter.component(), |_| {
        DepthMeter::from(archetype::DEFAULT_METER)
    });
    registrator.register_fallback_provider(Field::DepthRange.component(), |ctx| {
        let code_range = |bits: u8| ValueRange::from([0.0, f64::from((1_u32 << bits) - 1)]);
        ctx.store_ctx()
            .memoizer_read::<DecoderCache, _>(|cache| {
                let key = (ctx.target_entity_path.hash(), ctx.query.timeline()?);
                let (frame, metres) = cache.streams.last(key)?;
                if let Some((_, mapping, _)) = metres {
                    return Some(ValueRange::from([mapping.depth_min, mapping.depth_max]));
                }
                Some(code_range(frame.bit_depth))
            })
            .flatten()
            .unwrap_or_else(|| code_range(DEFAULT_BIT_DEPTH))
    });
    registrator.register_fallback_provider(Field::ColorReference.component(), |_| {
        re_sdk_types::components::EntityPath::from("")
    });
}

pub fn color_reference_ui(
    ctx: &AppContext<'_>,
    ui: &mut egui::Ui,
    _descriptor: &ComponentDescriptor,
    value: &mut MaybeMutRef<'_, re_sdk_types::components::EntityPath>,
) -> egui::Response {
    let label = |path: &str| if path.is_empty() { "Colormap" } else { path }.to_owned();
    let value = match value {
        MaybeMutRef::Ref(value) => return ui.label(label(value.0.as_str())),
        MaybeMutRef::MutRef(value) => value,
    };
    let previous = value.0.as_str().to_owned();
    // Every entity with video samples, plus the current value (its chunks may not be loaded yet).
    let mut choices = std::collections::BTreeSet::from([String::new(), previous.clone()]);
    if let Some(store_view) = StoreViewContext::for_active_recording(ctx) {
        let storage = store_view.db.storage_engine();
        let store = storage.store();
        let sample = VideoStream::descriptor_sample().component;
        for entity in store.all_entities_sorted() {
            if store.entity_has_component(&entity, sample) {
                choices.insert(entity.to_string());
            }
        }
    }
    let mut selected = previous.clone();
    let mut response = egui::ComboBox::from_id_salt("depth_video_color_reference")
        .selected_text(label(&selected))
        .show_ui(ui, |ui| {
            for choice in &choices {
                ui.selectable_value(&mut selected, choice.clone(), label(choice));
            }
        })
        .response;
    if selected != previous {
        **value = selected.into();
        response.mark_changed();
    }
    response
}

// Each source needs a distinct system ID and required component for Rerun's automatic matching.
macro_rules! visualizer {
    ($name:ident, $mask:expr, $required:ty) => {
        #[derive(Default)]
        pub struct $name;

        impl IdentifiedViewSystem for $name {
            fn identifier() -> ViewSystemIdentifier {
                $mask
                    .map_or("DepthVideoStream", |mask: Mask| mask.name().short_name())
                    .into()
            }
        }

        impl VisualizerSystem for $name {
            fn affinity(&self) -> Option<re_sdk_types::ViewClassIdentifier> {
                Some(Spatial2DView::identifier())
            }

            fn visualizer_query_info(
                &self,
                _: &re_viewer_context::AppOptions,
            ) -> VisualizerQueryInfo {
                let fields = $mask.map_or_else(archetype::all_components, Mask::descriptors);
                VisualizerQueryInfo::single_required_component::<$required>(&fields[0], &fields)
            }

            fn execute(
                &self,
                ctx: &ViewContext<'_>,
                query: &ViewQuery<'_>,
                systems: &ViewContextCollection,
            ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
                execute(ctx, query, systems, Self::identifier(), $mask)
            }
        }
    };
}

visualizer!(DepthVideoStreamVisualizer, None, VideoCodec);
visualizer!(VideoMaskVisualizer, Some(Mask::Video), VideoCodec);
visualizer!(PngMaskVisualizer, Some(Mask::Png), ImageBlob);

fn execute(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    systems: &ViewContextCollection,
    id: ViewSystemIdentifier,
    mask: Option<Mask>,
) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
    re_tracing::profile_function!();
    let output = VisualizerExecutionOutput::default();
    let transforms = systems.get::<TransformTreeContext>(&output)?;
    let offsets = systems.get::<EntityDepthOffsets>(&output)?;
    let is_3d = ctx.view_class_identifier == Spatial3DView::identifier();
    let mut clouds = Vec::new();
    let mut color_clouds = Vec::new();
    let mut layers = Vec::new();
    let mut spatial = SpatialViewVisualizerData::default();
    let latest = query.latest_at_query();
    let annotations = mask.map(|_| re_view::AnnotationMapCache::for_query(ctx.viewer_ctx, &latest));
    // A separate color query lets the cloud keep its colormap until the video arrives.
    let fields = mask.map_or_else(archetype::all_components, Mask::descriptors);
    let separate = [Field::Sample.component(), Field::ColorReference.component()];
    let components: Vec<_> = fields
        .iter()
        .map(|d| d.component)
        .filter(|c| mask.is_some() || !separate.contains(c))
        .collect();
    let behind = offsets
        .per_entity_and_visualizer
        .values()
        .min()
        .map_or(0, |z| z.saturating_sub(1));
    let render_ctx = ctx.render_ctx();
    let (timeline, time) = (query.timeline, query.latest_at);
    for (data, instruction) in query.iter_visualizer_instruction_for(id) {
        let path = &data.entity_path;
        let report = |message: String| {
            output.report_unspecified_source(instruction.id, ViewerReportSeverity::Error, message);
        };
        let mut draw = || -> anyhow::Result<()> {
            let transform = transforms
                .target_from_entity_path(path.hash())
                .context("No transform to the view origin.")?
                .as_ref()
                .map_err(|err| anyhow::anyhow!("Invalid transform: {err}"))?;
            let root = transform.tree_root();
            let pinhole = transforms.pinhole_tree_root_info(root);
            if mask.is_some() {
                if is_3d && pinhole.is_none() {
                    anyhow::bail!("A segmentation image in 3D needs a pinhole ancestor.");
                }
                if !is_3d
                    && pinhole.is_some()
                    && transforms.target_frame_pinhole_root() != Some(root)
                {
                    anyhow::bail!("The segmentation image and the 2D view must share a pinhole.");
                }
            }
            let cloud_camera = if mask.is_none() && is_3d {
                let camera = pinhole.zip(transforms.target_from_pinhole_root(root));
                Some(camera.context("Cannot draw depth video as a 3D point cloud: it is not under a pinhole camera.")?)
            } else {
                None
            };
            let classes = annotations.as_ref().and_then(|map| map.find(path));
            let resolve = |fields: &[ComponentIdentifier]| {
                let fields = fields.iter().copied();
                let results = re_view::latest_at_with_blueprint_resolved_data(
                    ctx,
                    classes,
                    &latest,
                    data,
                    fields,
                    Some(instruction),
                );
                if results.any_missing_chunks() {
                    output.set_missing_chunks();
                    return None;
                }
                Some(results)
            };
            let Some(props) = resolve(&components) else {
                return Ok(());
            };
            let outline_mask = query.highlights.entity_outline_mask(path.hash()).overall;
            let store = ctx.viewer_ctx.store_context;
            let mut options = RectangleOptions {
                texture_filter_magnification: Mag::Nearest,
                texture_filter_minification: Min::Nearest,
                outline_mask,
                ..Default::default()
            };
            let mut order = None;
            let mut depth_meter = None;
            let (image, texture, world, [width, height]) = if let Some(mask) = mask {
                let image = store.memoizer(|cache: &mut MaskCache| match mask {
                    Mask::Png => cache.png(&props),
                    Mask::Video => {
                        let codec = props
                            .get_mono(mask.component("codec"))
                            .context("missing segmentation video codec")?;
                        cache.video(ctx.recording(), path, timeline, time, codec, &output)
                    }
                })?;
                let Some(image) = image else { return Ok(()) };
                let classes = classes.unwrap_or_else(|| Annotations::missing_ref());
                let texture = gpu_bridge::image_to_gpu(
                    render_ctx,
                    &path.to_string(),
                    &image,
                    &MASK_PALETTE,
                    Some(classes),
                    None,
                )?;
                let opacity = props.get_mono_with_fallback::<Opacity>(mask.component("opacity"));
                order =
                    Some(props.get_mono_with_fallback::<DrawOrder>(mask.component("draw_order")));
                options.multiplicative_tint =
                    re_renderer::Rgba::from_white_alpha(opacity.0.clamp(0.0, 1.0));
                let world = transform.single_transform_required_for_entity(path, mask.name());
                let size = [image.width(), image.height()];
                (image, texture, world.as_affine3a(), size)
            } else {
                let Some(drawn) = depth_texture(ctx, query, &props, &output)? else {
                    return Ok(());
                };
                if let Some((camera, world_from_view)) = cloud_camera {
                    let cloud = drawn.cloud(
                        &camera.pinhole_projection,
                        world_from_view.as_affine3a(),
                        path,
                        outline_mask,
                    );
                    let component = Field::ColorReference.component();
                    let color = resolve(&[component])
                        .and_then(|r| r.get_mono::<re_sdk_types::components::EntityPath>(component))
                        .filter(|path| !path.0.as_str().is_empty())
                        .map(|path| EntityPath::from(path.0.as_str()));
                    let texture = color.as_ref().and_then(|color| {
                        color_frame(ctx, query, path, color, drawn.sample_time, &output)
                            .unwrap_or_else(|err| {
                                report(err);
                                None
                            })
                    });
                    match texture {
                        Some(color_texture) => color_clouds.push(ColorDepthCloud {
                            cloud,
                            color_texture,
                        }),
                        None => clouds.push(cloud),
                    }
                    return Ok(());
                }
                let world = transform.target_from_instances().first().as_affine3a();
                depth_meter = Some(drawn.meter);
                options.depth_offset = behind;
                (
                    options.texture_filter_magnification,
                    options.texture_filter_minification,
                ) = match drawn.magnification_filter {
                    MagnificationFilter::Nearest => (Mag::Nearest, Min::Nearest),
                    MagnificationFilter::Linear => (Mag::Linear, Min::Linear),
                    MagnificationFilter::Bicubic => (Mag::Bicubic, Min::Linear),
                };
                let size = drawn.texture.texture.width_height();
                (drawn.image, drawn.texture, world, size)
            };
            let textured_rect = TexturedRect {
                top_left_corner_position: world.transform_point3(glam::Vec3::ZERO),
                extent_u: world.transform_vector3(glam::Vec3::X * width as f32),
                extent_v: world.transform_vector3(glam::Vec3::Y * height as f32),
                colormapped_texture: texture,
                options,
            };
            let rect = PickableTexturedRect {
                ent_path: path.clone(),
                textured_rect,
                source_data: PickableRectSourceData::Image { image, depth_meter },
            };
            if let Some(order) = order {
                layers.push((order, path.clone(), rect));
            } else {
                spatial.add_pickable_rect(rect, SpaceKind::TwoD);
            }
            Ok(())
        };
        if let Err(err) = draw() {
            report(format!("{err:#}"));
        }
    }
    if mask.is_some() {
        let (bottom, top) = image_bounds(offsets);
        for (_, mut rect, offset) in rank_masks(layers, bottom, top) {
            rect.textured_rect.options.depth_offset = offset;
            spatial.add_pickable_rect(rect, SpaceKind::TwoD);
        }
    }
    let radius = re_view::SIZE_BOOST_IN_POINTS_FOR_POINT_OUTLINES;
    let mut draw_data = Vec::new();
    if !clouds.is_empty() {
        let clouds = DepthClouds {
            clouds,
            radius_boost_in_ui_points_for_outlines: radius,
        };
        let cloud = DepthCloudDrawData::new(render_ctx, &clouds)
            .map_err(|err| ViewSystemExecutionError::DrawDataCreationError(Arc::new(err)))?;
        draw_data.push(cloud.into());
    }
    if !color_clouds.is_empty() {
        let cloud = ColorDepthCloudDrawData::new(render_ctx, &color_clouds, radius)
            .map_err(|err| ViewSystemExecutionError::DrawDataCreationError(Arc::new(err)))?;
        draw_data.push(cloud.into());
    }
    if mask.is_some() || !spatial.pickable_rects.is_empty() {
        draw_data.push(PickableTexturedRect::to_draw_data(
            render_ctx,
            &spatial.pickable_rects,
        )?);
    }
    Ok(output
        .with_draw_data(draw_data)
        .with_visualizer_data(spatial))
}

struct DrawnDepth {
    texture: ColormappedTexture,
    image: ImageInfo,
    sample_time: TimeInt,
    meter: DepthMeter,
    fill_ratio: f32,
    magnification_filter: MagnificationFilter,
}

impl DrawnDepth {
    fn cloud(
        &self,
        pinhole: &re_viewer_context::external::re_tf::ResolvedPinholeProjection,
        world_from_view: glam::Affine3A,
        path: &EntityPath,
        outline_mask: re_renderer::OutlineMaskPreference,
    ) -> DepthCloud {
        let world_from_rdf =
            world_from_view * glam::Affine3A::from_mat3(pinhole.view_coordinates.from_rdf());
        let texture = &self.texture;
        let dimensions = glam::UVec2::from_array(texture.texture.width_height());
        let world_depth_from_texture_depth = 1.0 / *self.meter.0;
        let fov_y = pinhole
            .image_from_camera
            .fov_y(pinhole.resolution.unwrap_or_else(|| [1.0, 1.0].into()));
        let pixel_width_from_depth = (0.5 * fov_y).tan() / (0.5 * dimensions.y as f32);
        DepthCloud {
            world_from_rdf,
            depth_camera_intrinsics: pinhole.image_from_camera.0.into(),
            world_depth_from_texture_depth,
            point_radius_from_world_depth: self.fill_ratio * pixel_width_from_depth,
            min_max_depth_in_world: texture.range.map(|d| world_depth_from_texture_depth * d),
            depth_dimensions: dimensions,
            depth_texture: texture.texture.clone(),
            colormap: match texture.color_mapper {
                re_renderer::renderer::ColorMapper::Function(colormap) => colormap,
                _ => re_renderer::Colormap::Grayscale,
            },
            outline_mask_id: outline_mask,
            picking_object_id: re_renderer::PickingLayerObjectId(path.hash64()),
        }
    }
}

fn depth_texture(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    properties: &re_view::BlueprintResolvedLatestAtResults<'_>,
    output: &VisualizerExecutionOutput,
) -> anyhow::Result<Option<DrawnDepth>> {
    let codec = properties
        .get_mono::<VideoCodec>(Field::Codec.component())
        .context("DepthVideoStream has no codec")?;
    let scalar = |f: Field| properties.get_mono::<Scalar>(f.component()).map(|s| s.0.0);
    let shift = scalar(Field::Shift);
    let use_log = properties
        .get_mono::<Bool>(Field::UseLog.component())
        .is_some_and(|b| b.0.0);
    let mapping = if use_log || shift.is_some() {
        let (min, max) = scalar(Field::DepthMin)
            .zip(scalar(Field::DepthMax))
            .context("DepthVideoStream with use_log or shift needs depth_min and depth_max")?;
        Some(DepthMapping::new(min, max, shift, use_log).map_err(anyhow::Error::msg)?)
    } else {
        None
    };

    let entity_path = properties.entity_path();
    let store = ctx.viewer_ctx.store_context;
    let (timeline, time) = (query.timeline, query.latest_at);
    let shown = store
        .memoizer(|cache: &mut DecoderCache| {
            cache.frame(ctx.recording(), entity_path, timeline, time, codec, mapping)
        })
        .context("Failed to decode depth video")?;
    let (decoded, metres) = match shown {
        Shown::Frame(decoded, metres) => (decoded, metres),
        Shown::Nothing => return Ok(None),
        Shown::Loading => {
            output.set_missing_chunks();
            return Ok(None);
        }
    };

    // The range fallback needs the bit depth of the frame we just decoded.
    let colormap = properties.get_mono_with_fallback::<Colormap>(Field::Colormap.component());
    let range = properties.get_mono_with_fallback::<ValueRange>(Field::DepthRange.component());
    let value_range = range.0.0.map(|v| v as f32);
    let fill_ratio = *properties
        .get_mono_with_fallback::<FillRatio>(Field::PointFillRatio.component())
        .0;
    let magnification_filter = properties
        .get_mono_with_fallback::<MagnificationFilter>(Field::MagnificationFilter.component());
    let (sample_time, row_id) = decoded.key;
    let image = depth_image(&decoded, mapping.zip(metres));
    let meter = if mapping.is_some() {
        DepthMeter::from(1.0)
    } else {
        properties.get_mono_with_fallback::<DepthMeter>(Field::Meter.component())
    };
    // With an explicit colormap range the depth upload never reads the image statistics.
    let no_stats = ImageStats {
        range: None,
        finite_range: (0.0, 0.0),
    };
    let label = format!("{entity_path} @ {row_id}");
    let palette = ColormapWithRange {
        colormap,
        value_range,
    };
    let render = ctx.render_ctx();
    let texture =
        gpu_bridge::image_to_gpu(render, &label, &image, &no_stats, None, Some(&palette))?;
    Ok(Some(DrawnDepth {
        texture,
        image,
        sample_time,
        meter,
        fill_ratio,
        magnification_filter,
    }))
}

fn color_frame(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    depth_path: &EntityPath,
    color_path: &EntityPath,
    sample_time: TimeInt,
    output: &VisualizerExecutionOutput,
) -> Result<Option<re_renderer::resource_managers::GpuTexture2D>, String> {
    let viewer_ctx = ctx.viewer_ctx;
    let buffer = || {
        output.set_missing_chunks();
        viewer_ctx
            .command_sender()
            .send_system(SystemCommand::TimeControlCommands {
                store_id: ctx.store_id().clone(),
                time_commands: vec![TimeControlCommand::Buffer],
            });
    };
    let settings = viewer_ctx.app_options().video_decoder_settings();
    let timeline = query.timeline;
    let tracking = ChunkTrackingMode::Report;
    let db = viewer_ctx.recording();
    let video = match viewer_ctx
        .store_context
        .memoizer(|cache: &mut VideoStreamCache| {
            cache.video_entry(db, color_path, timeline, settings, tracking)
        }) {
        Ok(video) => video,
        Err(re_viewer_context::VideoStreamProcessingError::UnloadedCodec) => {
            buffer();
            return Ok(None);
        }
        Err(err) => return Err(format!("color_reference {color_path}: {err}")),
    };
    let sample_component = VideoStream::descriptor_sample().component;
    // A shared player would seek to the cursor instead of the depth sample.
    let key = (
        depth_path.hash(),
        color_path.hash(),
        sample_component,
        COLOR_CLOUD_PLAYER_SALT,
    );
    let player = re_video::player::VideoPlayerStreamId(Hash64::hash(key).hash64());
    let storage = db.storage_engine();
    let decoded = video.read().video_renderer.frame_at(
        viewer_ctx.render_ctx(),
        player,
        video_stream_time_from_query(&LatestAtQuery::new(query.timeline, sample_time)),
        &VideoStoreSource {
            store: storage.store(),
            sample_component,
            indicate: true,
        },
    );
    // Decoders often recover from errors: keep polling, even on a paused timeline.
    let retry = decoded
        .error
        .as_ref()
        .is_some_and(|err| err.should_request_more_frames());
    let behind = decoded
        .output
        .as_ref()
        .is_some_and(|frame| frame.decoder_delay_state.should_request_more_frames());
    if retry || behind {
        viewer_ctx.egui_ctx().request_repaint();
    }
    if let Some(err) = decoded.error {
        match err.severity() {
            VideoPlaybackIssueSeverity::Error => {
                return Err(format!("color_reference {color_path}: {err}"));
            }
            VideoPlaybackIssueSeverity::Informational => {}
            VideoPlaybackIssueSeverity::Loading => buffer(),
        }
        return Ok(None);
    }
    let Some(frame) = decoded.output else {
        return Ok(None);
    };
    if frame.show_loading_indicator {
        buffer();
    }
    // Show tolerated delay during playback, but never a stale frame after a seek.
    if matches!(frame.decoder_delay_state, DecoderDelayState::Behind) {
        return Ok(None);
    }
    // The shader decodes sRGB-encoded Rgba8Unorm frames.
    if let Some(texture) = &frame.texture
        && texture.format() != re_renderer::external::wgpu::TextureFormat::Rgba8Unorm
    {
        let format = texture.format();
        return Err(format!(
            "color_reference {color_path}: expected an Rgba8Unorm video frame, got {format:?}"
        ));
    }
    Ok(frame.texture)
}

fn depth_image(decoded: &Decoded, mapped: Option<(DepthMapping, Blob)>) -> ImageInfo {
    let frame = &decoded.frame;
    let (buffer_content_hash, buffer, datatype) = if let Some((mapping, metres)) = mapped {
        let range = [mapping.depth_min, mapping.depth_max].map(f64::to_bits);
        let shift = mapping.shift.map(f64::to_bits);
        let key = Hash64::hash((decoded.content, mapping.use_log, shift, range));
        (StoredBlobCacheKey(key), metres, ChannelDatatype::F32)
    } else {
        use ChannelDatatype::{U8, U16};
        let datatype = if frame.bit_depth == 8 { U8 } else { U16 };
        (decoded.content, frame.data.clone(), datatype)
    };
    ImageInfo {
        buffer_content_hash,
        buffer,
        format: re_sdk_types::encodings::ImageFormat::depth([frame.width, frame.height], datatype),
        kind: re_sdk_types::image::ImageKind::Depth,
    }
}

type Metres = Option<(StoredBlobCacheKey, DepthMapping, Blob)>;

struct DecoderCache {
    streams: StreamCache<Metres>,
}

impl Default for DecoderCache {
    fn default() -> Self {
        Self {
            streams: StreamCache::new(Field::Sample.component()),
        }
    }
}

impl DecoderCache {
    fn frame(
        &mut self,
        db: &EntityDb,
        path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        codec: VideoCodec,
        mapping: Option<DepthMapping>,
    ) -> Result<Shown<Option<Blob>>, DecodeError> {
        let (decoded, metres) = match self.streams.frame(db, path, timeline, time, codec)? {
            Shown::Nothing => return Ok(Shown::Nothing),
            Shown::Loading => return Ok(Shown::Loading),
            Shown::Frame(decoded, metres) => (decoded, metres),
        };
        if let Some(mapping) = mapping {
            if metres
                .as_ref()
                .is_none_or(|(key, range, _)| (*key, *range) != (decoded.content, mapping))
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
            metres.as_ref().map(|(_, _, buffer)| buffer.clone()),
        ))
    }
}

impl re_viewer_context::Cache for DecoderCache {
    fn name(&self) -> &'static str {
        "DepthVideoStream decoders"
    }
    fn begin_frame(&mut self) {
        self.streams.begin_frame();
    }
    fn purge_memory(&mut self) {
        self.streams.purge_memory();
    }
    fn on_store_events(&mut self, events: &[&ChunkStoreEvent], _: &EntityDb) {
        self.streams.on_store_events(events);
    }
}

impl re_byte_size::MemUsageTreeCapture for DecoderCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        let bytes = self
            .streams
            .bytes(|m| m.as_ref().map_or(0, |(_, _, b)| b.len()));
        re_byte_size::MemUsageTree::Bytes(bytes as u64)
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "frame indices of a 24-frame fixture"
)]
mod tests {
    use super::*;
    use crate::decoder::testdata::{FRAMES, codes, expected, units};
    use re_sdk_types::{RowId, components::VideoSample};
    use re_viewer::external::re_chunk::{Chunk, ChunkBuilder, ChunkId, TimePoint, Timeline};
    use re_viewer::external::re_log_types::{StoreId, StoreKind};

    const ENTITY: &str = "camera/depth";

    fn timeline() -> Timeline {
        Timeline::new_sequence("frame")
    }

    fn new_db() -> EntityDb {
        EntityDb::new(StoreId::random(StoreKind::Recording, "depth_video_test"))
    }

    /// One chunk with a row per `(time, samples)`; an empty list is a clear.
    fn chunk(rows: &[(i64, Vec<VideoSample>)]) -> Arc<Chunk> {
        let mut builder = ChunkBuilder::new(ChunkId::new(), ENTITY.into());
        for (time, samples) in rows {
            builder = builder.with_component_batch(
                RowId::new(),
                TimePoint::from_iter([(timeline(), *time)]),
                (Field::Sample.descriptor(), samples as _),
            );
        }
        Arc::new(builder.build().unwrap())
    }

    fn frame_rows(
        frames: std::ops::Range<usize>,
        time: impl Fn(usize) -> i64,
    ) -> Vec<(i64, Vec<VideoSample>)> {
        let units = units();
        frames
            .map(|f| (time(f), vec![VideoSample::from(units[f].clone())]))
            .collect()
    }

    fn add(db: &mut EntityDb, cache: &mut DecoderCache, chunk: &Arc<Chunk>) {
        let events = db.add_chunk(chunk).unwrap();
        re_viewer_context::Cache::on_store_events(cache, &events.iter().collect::<Vec<_>>(), db);
    }

    fn shown(
        db: &EntityDb,
        cache: &mut DecoderCache,
        time: i64,
    ) -> Result<Shown<Option<Blob>>, DecodeError> {
        cache.frame(
            db,
            &ENTITY.into(),
            *timeline().name(),
            TimeInt::new_temporal(time),
            VideoCodec::AV1,
            None,
        )
    }

    fn assert_frame(db: &EntityDb, cache: &mut DecoderCache, time: i64, f: usize) {
        match shown(db, cache, time) {
            Ok(Shown::Frame(Decoded { frame, .. }, _)) => {
                assert_eq!(codes(&frame), expected(f), "time {time}");
            }
            Ok(Shown::Loading) => panic!("time {time}: loading, expected frame {f}"),
            Ok(Shown::Nothing) => panic!("time {time}: nothing, expected frame {f}"),
            Err(err) => panic!("time {time}: {err}, expected frame {f}"),
        }
    }

    #[test]
    fn changed_preroll_refreshes_linear_and_mapped_textures_for_same_target() {
        for mapping in [
            None,
            Some(DepthMapping::new(0.1, 10.0, None, true).unwrap()),
        ] {
            let mut db = new_db();
            let mut cache = DecoderCache::default();
            add(&mut db, &mut cache, &chunk(&frame_rows(0..2, |f| f as i64)));
            let draw = |db: &EntityDb, cache: &mut DecoderCache| {
                let Shown::Frame(decoded, metres) = cache
                    .frame(
                        db,
                        &ENTITY.into(),
                        *timeline().name(),
                        TimeInt::new_temporal(1),
                        VideoCodec::AV1,
                        mapping,
                    )
                    .unwrap()
                else {
                    panic!("missing delta")
                };
                (decoded.key, depth_image(&decoded, mapping.zip(metres)))
            };
            let (key, before) = draw(&db, &mut cache);
            assert_eq!(
                before.buffer_content_hash,
                draw(&db, &mut cache).1.buffer_content_hash
            );
            add(&mut db, &mut cache, &chunk(&frame_rows(10..11, |_| 0)));
            let (same_key, after) = draw(&db, &mut cache);
            assert_eq!(key, same_key);
            assert_ne!(before.buffer_content_hash, after.buffer_content_hash);
            assert_ne!(&before.buffer[..], &after.buffer[..]);
        }
    }

    /// Frames 0-4 at times 0-4, a clear at 5, frames 5-9 at 6-10 (one GOP): the clear hides the depth until the next
    /// frame, and later frames still decode from the history before it, after seeks in either direction.
    #[test]
    fn a_clear_hides_the_depth_until_the_next_frame() {
        let mut rows = frame_rows(0..5, |f| f as i64);
        rows.push((5, vec![]));
        rows.extend(frame_rows(5..10, |f| f as i64 + 1));
        let mut db = new_db();
        let mut cache = DecoderCache::default();
        add(&mut db, &mut cache, &chunk(&rows));

        assert_frame(&db, &mut cache, 3, 3);
        assert!(matches!(shown(&db, &mut cache, 5), Ok(Shown::Nothing)));
        assert_frame(&db, &mut cache, 6, 5);
        assert_frame(&db, &mut cache, 2, 2);
        assert!(matches!(shown(&db, &mut cache, 5), Ok(Shown::Nothing)));
        assert_frame(&db, &mut cache, 10, 9);
        assert_frame(&db, &mut cache, 4, 4);
    }

    /// A row holding one zero-byte sample is a sample, not a clear: the decoder rejects it (rav1d would abort).
    #[test]
    fn a_zero_byte_sample_is_not_a_clear() {
        let mut rows = frame_rows(0..3, |f| f as i64);
        rows.push((3, vec![VideoSample::from(Vec::<u8>::new())]));
        let mut db = new_db();
        let mut cache = DecoderCache::default();
        add(&mut db, &mut cache, &chunk(&rows));
        assert_frame(&db, &mut cache, 2, 2);
        assert!(matches!(
            shown(&db, &mut cache, 3),
            Err(DecodeError::EmptySample)
        ));
        assert_frame(&db, &mut cache, 1, 1);
    }

    /// New sample rows may change the decode history of a frame already drawn: the next draw restarts at a keyframe.
    #[test]
    fn new_sample_rows_restart_the_decode() {
        let mut db = new_db();
        let mut cache = DecoderCache::default();
        add(&mut db, &mut cache, &chunk(&frame_rows(0..5, |f| f as i64)));
        assert_frame(&db, &mut cache, 4, 4);
        add(&mut db, &mut cache, &chunk(&frame_rows(5..8, |f| f as i64)));
        assert!(
            cache
                .streams
                .last((EntityPath::from(ENTITY).hash(), *timeline().name()))
                .is_none()
        );
        assert_frame(&db, &mut cache, 4, 4);
        assert_frame(&db, &mut cache, 7, 7);
    }

    /// With a mapping range the frame also comes back in metres; another range for the same row gives other metres.
    #[test]
    fn log_codes_come_back_in_metres() {
        let mut db = new_db();
        let mut cache = DecoderCache::default();
        add(&mut db, &mut cache, &chunk(&frame_rows(0..3, |f| f as i64)));
        let mut seen = Vec::new();
        for mapping in [
            DepthMapping::new(0.1, 10.0, None, true).unwrap(),
            DepthMapping::new(0.5, 4.0, None, true).unwrap(),
        ] {
            let time = TimeInt::new_temporal(2);
            let Ok(Shown::Frame(Decoded { frame, .. }, Some(metres))) = cache.frame(
                &db,
                &ENTITY.into(),
                *timeline().name(),
                time,
                VideoCodec::AV1,
                Some(mapping),
            ) else {
                panic!("{mapping:?}: no frame in metres");
            };
            assert_eq!(codes(&frame), expected(2));
            assert_eq!(
                metres.as_ref() as &[u8],
                mapping.to_metres(&frame).unwrap().as_ref() as &[u8]
            );
            seen.push(metres);
        }
        assert_ne!(seen[0].as_ref() as &[u8], seen[1].as_ref() as &[u8]);
    }

    /// Both chunks are in the manifest, only the first GOP is loaded: its frames draw, a later time waits for its
    /// chunk, and draws once that chunk arrives.
    #[test]
    fn an_unloaded_later_chunk_does_not_block_the_current_gop() {
        let first = chunk(&frame_rows(0..10, |f| f as i64));
        let later = chunk(&frame_rows(10..FRAMES, |f| f as i64));
        let mut db = new_db();
        let mut builder = re_chunk_index::RrdManifestBuilder::default();
        for (i, chunk) in [&first, &later].into_iter().enumerate() {
            let span = re_span::Span {
                start: 100 * i as u64,
                len: 100,
            };
            builder
                .append(&chunk.to_chunk_batch().unwrap(), span, 100)
                .unwrap();
        }
        let manifest = builder.build(db.store_id().clone()).unwrap();
        let manifest = re_chunk_index::RrdManifest::try_new(&manifest).unwrap();
        let mut cache = DecoderCache::default();
        let events = db.add_rrd_manifest_message(Arc::new(manifest));
        re_viewer_context::Cache::on_store_events(
            &mut cache,
            &events.iter().collect::<Vec<_>>(),
            &db,
        );
        assert!(matches!(shown(&db, &mut cache, 5), Ok(Shown::Loading)));

        add(&mut db, &mut cache, &first);
        assert_frame(&db, &mut cache, 5, 5);
        assert_frame(&db, &mut cache, 9, 9);
        assert!(matches!(shown(&db, &mut cache, 15), Ok(Shown::Loading)));

        add(&mut db, &mut cache, &later);
        assert_frame(&db, &mut cache, 15, 15);
        assert_frame(&db, &mut cache, 3, 3);
    }

    /// Switching codec at the same cursor must not return the cached AV1 frame or its metres.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn codec_changes_invalidate_the_decoder_and_index() {
        let mut db = new_db();
        let mut cache = DecoderCache::default();
        add(&mut db, &mut cache, &chunk(&frame_rows(0..2, |f| f as i64)));
        assert_frame(&db, &mut cache, 1, 1);
        let changed = cache.frame(
            &db,
            &ENTITY.into(),
            *timeline().name(),
            TimeInt::new_temporal(1),
            VideoCodec::H265,
            None,
        );
        assert!(matches!(changed, Err(DecodeError::NoKeyframe(2))));
        assert_frame(&db, &mut cache, 1, 1);
    }
}
