//! The `DepthVideoStream` visualizer: decode the sample at the time cursor, then draw it like a depth image.
//!
//! Out-of-tree scaffolding, deleted once `DepthVideoStream` ships in Rerun; there the visualizer would be a thin
//! adapter over the built-in video stream path instead of this per-entity decoder cache.
//!
//! The decoded codes become an `ImageInfo` of kind depth and go through the same public upload as
//! `DepthImage` (`gpu_bridge::image_to_gpu`, an `R16Uint` texture with the colormap), so the pixels match
//! a PNG `EncodedDepthImage` of the same codes. In 2D the texture is a colormapped rectangle, handed to the view as a
//! stock pickable rect with the CPU codes, so hover readout, selection and bounds work as for a depth image; in 3D a
//! `DepthCloud` under the entity's pinhole (copy of `re_view_spatial`'s private
//! `process_entity_view_as_depth_cloud`). With a `color_reference`, the 3D cloud is coloured from that entity's video
//! frame at the depth sample's time instead (`crate::color_cloud`); the frame comes from the viewer's `VideoStreamCache`,
//! through a player of the cloud's own, since it follows the depth samples rather than the cursor.
//!
//! The optional fields read through viewer fallbacks (`register_fallbacks`), as the built-in depth archetypes do, so the
//! selection panel shows the values in effect.

use crate::archetype::{self, Field};
use crate::codes::DepthMapping;
use crate::color_cloud::{ColorDepthCloud, ColorDepthCloudDrawData};
use crate::decoder::DecodeError;
use crate::stream_cache::{Decoded, Shown, StreamCache};
use re_renderer::renderer::{
    ColormappedTexture, DepthCloud, DepthCloudDrawData, DepthClouds, RectangleOptions,
    TextureFilterMag, TextureFilterMin, TexturedRect,
};
use re_sdk_types::archetypes::VideoStream;
use re_sdk_types::components::{
    Bool, Colormap, DepthMeter, FillRatio, MagnificationFilter, Scalar, ValueRange, VideoCodec,
};
use re_sdk_types::datatypes::ChannelDatatype;
use re_sdk_types::encodings::Blob;
use re_sdk_types::{ComponentDescriptor, View as _};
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
    AppContext, ColormapWithRange, DataResult, IdentifiedViewSystem, ImageInfo, ImageStats,
    MaybeMutRef, StoreViewContext, StoredBlobCacheKey, SystemCommand, SystemCommandSender as _,
    TimeControlCommand, VideoStoreSource, VideoStreamCache, ViewContext, ViewContextCollection,
    ViewQuery, ViewSystemExecutionError, ViewSystemIdentifier, ViewSystemRegistrator,
    ViewerReportSeverity, VisualizerExecutionOutput, VisualizerInstruction, VisualizerQueryInfo,
    VisualizerSystem, gpu_bridge, video_stream_time_from_query,
};
use std::sync::Arc;

/// Bit depth assumed before the first frame of an entity has decoded: our encoder writes AV1 Main 10-bit.
const DEFAULT_BIT_DEPTH: u8 = 10;

/// Salt of the colour clouds' video players (hashed with the colour entity and the sample component).
const COLOR_CLOUD_PLAYER_SALT: u64 = 0x6465_7074_685f_7276;

/// Register the viewer fallbacks of the optional fields for the view being extended, as the built-in depth archetypes
/// do (`re_component_fallbacks`): the selection panel shows them, and the visualizer reads them back. As for
/// `DepthImage`, `point_fill_ratio` (1) and `magnification_filter` (nearest) take their component types' defaults.
pub fn register_fallbacks(registrator: &mut ViewSystemRegistrator<'_>) {
    registrator.register_fallback_provider(Field::Colormap.component(), |_| {
        ColormapWithRange::DEFAULT_DEPTH_COLORMAP
    });
    registrator.register_fallback_provider(Field::Meter.component(), |_| {
        DepthMeter::from(archetype::DEFAULT_METER)
    });
    // The full code range of the stream's bit depth, or `[depth_min, depth_max]` for range-mapped codes.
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
    // No reference: the colormap.
    registrator.register_fallback_provider(Field::ColorReference.component(), |_| {
        re_sdk_types::components::EntityPath::from("")
    });
}

/// The selection panel's editor of `color_reference`: "Colormap" (an empty path) or one of the recording's
/// `VideoStream` entities. A choice becomes a blueprint override, so it switches the cloud's colours per view.
pub fn color_reference_ui(
    ctx: &AppContext<'_>,
    ui: &mut egui::Ui,
    _descriptor: &ComponentDescriptor,
    value: &mut MaybeMutRef<'_, re_sdk_types::components::EntityPath>,
) -> egui::Response {
    let label = |path: &str| {
        if path.is_empty() {
            "Colormap".to_owned()
        } else {
            path.to_owned()
        }
    };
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
        choices.extend(
            store
                .all_entities_sorted()
                .into_iter()
                .filter(|entity| store.entity_has_component(entity, sample))
                .map(|entity| entity.to_string()),
        );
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

#[derive(Default)]
pub struct DepthVideoStreamVisualizer;

impl IdentifiedViewSystem for DepthVideoStreamVisualizer {
    fn identifier() -> ViewSystemIdentifier {
        "DepthVideoStream".into()
    }
}

impl VisualizerSystem for DepthVideoStreamVisualizer {
    fn affinity(&self) -> Option<re_sdk_types::ViewClassIdentifier> {
        Some(re_sdk_types::blueprint::views::Spatial2DView::identifier())
    }

    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        VisualizerQueryInfo::single_required_component::<VideoCodec>(
            &Field::Codec.descriptor(),
            &archetype::all_components(),
        )
    }

    fn execute(
        &self,
        ctx: &ViewContext<'_>,
        query: &ViewQuery<'_>,
        systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        re_tracing::profile_function!();
        let output = VisualizerExecutionOutput::default();
        let transforms = systems.get::<TransformTreeContext>(&output)?;
        // An out-of-tree visualizer cannot join re_view_spatial's draw-order ranking (README "What is lost"); like
        // `DepthImage`'s default draw order, the 2D depth sits behind every layer that ranking placed.
        let behind_built_in_layers = systems
            .get::<EntityDepthOffsets>(&output)?
            .per_entity_and_visualizer
            .values()
            .min()
            .map_or(0, |offset| offset.saturating_sub(1));
        let is_3d = ctx.view_class_identifier
            == re_sdk_types::blueprint::views::Spatial3DView::identifier();

        let mut clouds = Vec::new();
        let mut color_clouds = Vec::new();
        // The 2D rects go in as stock pickable rects: the view reads them for the hover readout, selection and bounds.
        let mut spatial = SpatialViewVisualizerData::default();
        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let entity = data.entity_path.hash();
            let report = |message: String| {
                output.report_unspecified_source(
                    instruction.id,
                    ViewerReportSeverity::Error,
                    message,
                );
            };

            // Where to draw comes first: nothing is decoded for an entity that cannot be placed.
            let transform = match transforms.target_from_entity_path(entity) {
                Some(Ok(transform)) => transform,
                Some(Err(err)) => {
                    report(format!("Invalid transform: {err}"));
                    continue;
                }
                None => {
                    report("No transform from this entity to the view's origin.".to_owned());
                    continue;
                }
            };
            // A depth cloud needs a pinhole at or above the entity.
            let pinhole = if is_3d {
                let root = transform.tree_root();
                let (Some(pinhole), Some(world_from_view)) = (
                    transforms.pinhole_tree_root_info(root),
                    transforms.target_from_pinhole_root(root),
                ) else {
                    report(
                        "Cannot draw depth video as a 3D point cloud: it is not under a pinhole camera."
                            .to_owned(),
                    );
                    continue;
                };
                Some((&pinhole.pinhole_projection, world_from_view))
            } else {
                None
            };

            let drawn = match depth_texture(ctx, query, data, instruction, &output) {
                Ok(Some(drawn)) => drawn,
                Ok(None) => continue, // Nothing at or before the time cursor, or chunks still loading.
                Err(message) => {
                    report(message);
                    continue;
                }
            };
            let outline_mask = query.highlights.entity_outline_mask(entity).overall;
            if let Some((pinhole, world_from_view)) = pinhole {
                let world_from_rdf = world_from_view.as_affine3a()
                    * glam::Affine3A::from_mat3(pinhole.view_coordinates.from_rdf());
                let texture = &drawn.texture;
                let dimensions = glam::UVec2::from_array(texture.texture.width_height());
                let world_depth_from_texture_depth = 1.0 / *drawn.meter.0;
                let fov_y = pinhole
                    .image_from_camera
                    .fov_y(pinhole.resolution.unwrap_or_else(|| [1.0, 1.0].into()));
                let pixel_width_from_depth = (0.5 * fov_y).tan() / (0.5 * dimensions.y as f32);
                let cloud = DepthCloud {
                    world_from_rdf,
                    depth_camera_intrinsics: pinhole.image_from_camera.0.into(),
                    world_depth_from_texture_depth,
                    point_radius_from_world_depth: drawn.fill_ratio * pixel_width_from_depth,
                    min_max_depth_in_world: texture
                        .range
                        .map(|d| world_depth_from_texture_depth * d),
                    depth_dimensions: dimensions,
                    depth_texture: texture.texture.clone(),
                    colormap: match texture.color_mapper {
                        re_renderer::renderer::ColorMapper::Function(colormap) => colormap,
                        _ => re_renderer::Colormap::Grayscale,
                    },
                    outline_mask_id: outline_mask,
                    picking_object_id: re_renderer::PickingLayerObjectId(data.entity_path.hash64()),
                };
                // Until the colour frame has decoded (or without a reference), the cloud keeps its colormap.
                let color_texture = color_reference(ctx, query, data, instruction, &output)
                    .and_then(|color_path| {
                        color_frame(
                            ctx,
                            query,
                            &data.entity_path,
                            &color_path,
                            drawn.sample_time,
                            &output,
                        )
                        .unwrap_or_else(|message| {
                            report(message);
                            None
                        })
                    });
                match color_texture {
                    Some(color_texture) => color_clouds.push(ColorDepthCloud {
                        cloud,
                        color_texture,
                    }),
                    None => clouds.push(cloud),
                }
            } else {
                let world_from_entity = transform.target_from_instances().first().as_affine3a();
                let [width, height] = drawn.texture.texture.width_height();
                // `DepthImage`'s mapping (re_view_spatial `textured_rect_from_image`): nearest by default, both ways,
                // since interpolating codes before the colormap invents depths.
                let (texture_filter_magnification, texture_filter_minification) =
                    match drawn.magnification_filter {
                        MagnificationFilter::Nearest => {
                            (TextureFilterMag::Nearest, TextureFilterMin::Nearest)
                        }
                        MagnificationFilter::Linear => {
                            (TextureFilterMag::Linear, TextureFilterMin::Linear)
                        }
                        MagnificationFilter::Bicubic => {
                            (TextureFilterMag::Bicubic, TextureFilterMin::Linear)
                        }
                    };
                let textured_rect = TexturedRect {
                    top_left_corner_position: world_from_entity.transform_point3(glam::Vec3::ZERO),
                    extent_u: world_from_entity.transform_vector3(glam::Vec3::X * width as f32),
                    extent_v: world_from_entity.transform_vector3(glam::Vec3::Y * height as f32),
                    colormapped_texture: drawn.texture,
                    options: RectangleOptions {
                        texture_filter_magnification,
                        texture_filter_minification,
                        multiplicative_tint: re_renderer::Rgba::WHITE,
                        depth_offset: behind_built_in_layers,
                        outline_mask,
                    },
                };
                // As `DepthImage` does (re_view_spatial `process_depth_image_data`): the tooltip reads the codes from
                // the CPU image, "Depth" = code / meter.
                spatial.add_pickable_rect(
                    PickableTexturedRect {
                        ent_path: data.entity_path.clone(),
                        textured_rect,
                        source_data: PickableRectSourceData::Image {
                            image: drawn.image,
                            depth_meter: Some(drawn.meter),
                        },
                    },
                    SpaceKind::TwoD,
                );
            }
        }

        let render_ctx = ctx.render_ctx();
        let mut draw_data: Vec<re_renderer::QueueableDrawData> = Vec::new();
        if !clouds.is_empty() {
            let clouds = DepthClouds {
                clouds,
                radius_boost_in_ui_points_for_outlines:
                    re_view::SIZE_BOOST_IN_POINTS_FOR_POINT_OUTLINES,
            };
            let cloud = DepthCloudDrawData::new(render_ctx, &clouds)
                .map_err(|err| ViewSystemExecutionError::DrawDataCreationError(Arc::new(err)))?;
            draw_data.push(cloud.into());
        }
        if !color_clouds.is_empty() {
            let cloud = ColorDepthCloudDrawData::new(
                render_ctx,
                &color_clouds,
                re_view::SIZE_BOOST_IN_POINTS_FOR_POINT_OUTLINES,
            )
            .map_err(|err| ViewSystemExecutionError::DrawDataCreationError(Arc::new(err)))?;
            draw_data.push(cloud.into());
        }
        if !spatial.pickable_rects.is_empty() {
            draw_data.push(PickableTexturedRect::to_draw_data(
                render_ctx,
                &spatial.pickable_rects,
            )?);
        }
        Ok(output
            .with_draw_data(draw_data)
            .with_visualizer_data(spatial))
    }
}

/// The decoded frame at the time cursor as a colormapped GPU texture, with the cloud parameters.
struct DrawnDepth {
    texture: ColormappedTexture,
    /// The decoded codes on the CPU (shares the frame's buffer), for the 2D hover readout.
    image: ImageInfo,
    /// Time of the depth sample shown: the colour frame is taken at this time, not at the cursor.
    sample_time: TimeInt,
    meter: DepthMeter,
    fill_ratio: f32,
    magnification_filter: MagnificationFilter,
}

/// The entity whose `VideoStream` colours the 3D cloud, if one is set. Its own query: while its chunks load, the cloud
/// keeps its colormap instead of disappearing, and the 2D image never waits for it.
fn color_reference(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    data: &DataResult,
    instruction: &VisualizerInstruction,
    output: &VisualizerExecutionOutput,
) -> Option<EntityPath> {
    let component = Field::ColorReference.component();
    let results = re_view::latest_at_with_blueprint_resolved_data(
        ctx,
        None,
        &query.latest_at_query(),
        data,
        [component],
        Some(instruction),
    );
    if results.any_missing_chunks() {
        output.set_missing_chunks();
        return None;
    }
    results
        .get_mono::<re_sdk_types::components::EntityPath>(component)
        .filter(|path| !path.0.as_str().is_empty())
        .map(|path| EntityPath::from(path.0.as_str()))
}

fn depth_texture(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    data: &DataResult,
    instruction: &VisualizerInstruction,
    output: &VisualizerExecutionOutput,
) -> Result<Option<DrawnDepth>, String> {
    let components = [
        Field::Codec,
        Field::Meter,
        Field::UseLog,
        Field::DepthMin,
        Field::DepthMax,
        Field::Shift,
        Field::Colormap,
        Field::DepthRange,
        Field::PointFillRatio,
        Field::MagnificationFilter,
    ]
    .map(Field::component);

    // Properties may be overridden in the blueprint; samples are read straight from the store.
    let properties = re_view::latest_at_with_blueprint_resolved_data(
        ctx,
        None,
        &query.latest_at_query(),
        data,
        components,
        Some(instruction),
    );
    if properties.any_missing_chunks() {
        output.set_missing_chunks();
        return Ok(None);
    }
    let codec = properties
        .get_mono::<VideoCodec>(Field::Codec.component())
        .ok_or_else(|| "DepthVideoStream has no codec".to_owned())?;
    let scalar = |field: Field| {
        properties
            .get_mono::<Scalar>(field.component())
            .map(|s| s.0.0)
    };
    let shift = scalar(Field::Shift);
    let use_log = properties
        .get_mono::<Bool>(Field::UseLog.component())
        .is_some_and(|b| b.0.0);
    let mapping = if use_log || shift.is_some() {
        let (Some(depth_min), Some(depth_max)) = (scalar(Field::DepthMin), scalar(Field::DepthMax))
        else {
            return Err(
                "DepthVideoStream with use_log or shift needs depth_min and depth_max".to_owned(),
            );
        };
        Some(DepthMapping::new(depth_min, depth_max, shift, use_log)?)
    } else {
        None
    };

    let entity_path = &data.entity_path;
    let shown = ctx
        .viewer_ctx
        .store_context
        .memoizer::<DecoderCache, _>(|cache| {
            cache.frame(
                ctx.recording(),
                entity_path,
                query.timeline,
                query.latest_at,
                codec,
                mapping,
            )
        })
        .map_err(|err| format!("Failed to decode depth video: {err}"))?;
    let (decoded, metres) = match shown {
        Shown::Frame(decoded, metres) => (decoded, metres),
        Shown::Nothing => return Ok(None),
        Shown::Loading => {
            output.set_missing_chunks();
            return Ok(None);
        }
    };

    // Logged values or blueprint overrides first, then the registered fallbacks (`register_fallbacks`). The decode
    // above has run, so the depth range fallback already knows this stream's bit depth and mapping range.
    let colormap = properties.get_mono_with_fallback::<Colormap>(Field::Colormap.component());
    let range = properties.get_mono_with_fallback::<ValueRange>(Field::DepthRange.component());
    let value_range = [range.0.0[0] as f32, range.0.0[1] as f32];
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
    let texture = gpu_bridge::image_to_gpu(
        ctx.render_ctx(),
        &format!("{entity_path} @ {row_id}"),
        &image,
        &no_stats,
        None,
        Some(&ColormapWithRange {
            colormap,
            value_range,
        }),
    )
    .map_err(|err| format!("{err:#}"))?;
    Ok(Some(DrawnDepth {
        texture,
        image,
        sample_time,
        meter,
        fill_ratio,
        magnification_filter,
    }))
}

/// The frame of `color_path`'s `VideoStream` at `sample_time` (the depth sample's time, not the cursor), as a GPU
/// texture. Loading, retries and buffering follow Rerun's video visualizer (`re_view_spatial` `video::show_video_frame`).
/// Returns `None`, and the cloud keeps its colormap, while the stream loads, has nothing at that time, or its decoder is
/// still behind (the texture would be an older frame); only a real playback error is an error.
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
    let video = match viewer_ctx
        .store_context
        .memoizer(|cache: &mut VideoStreamCache| {
            cache.video_entry(
                viewer_ctx.recording(),
                color_path,
                query.timeline,
                viewer_ctx.app_options().video_decoder_settings(),
                ChunkTrackingMode::Report,
            )
        }) {
        Ok(video) => video,
        Err(re_viewer_context::VideoStreamProcessingError::UnloadedCodec) => {
            buffer();
            return Ok(None);
        }
        Err(err) => return Err(format!("color_reference {color_path}: {err}")),
    };
    let sample_component = VideoStream::descriptor_sample().component;
    // This cloud's own player: it follows its depth stream's samples, which differ from the cursor a 2D view of the same
    // video follows and from the samples of another depth stream coloured by the same video; a shared player would make
    // them seek each other.
    let player = re_video::player::VideoPlayerStreamId(
        re_viewer::external::re_log_types::hash::Hash64::hash((
            depth_path.hash(),
            color_path.hash(),
            sample_component,
            COLOR_CLOUD_PLAYER_SALT,
        ))
        .hash64(),
    );
    let storage = viewer_ctx.store_context.recording.storage_engine();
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
            VideoPlaybackIssueSeverity::Informational => return Ok(None),
            VideoPlaybackIssueSeverity::Loading => {
                buffer();
                return Ok(None);
            }
        }
    }
    let Some(frame) = decoded.output else {
        return Ok(None);
    };
    if frame.show_loading_indicator {
        buffer();
    }
    // Which decoded frames colour the cloud. A tolerance state shows a frame at most a few frames from the requested one
    // (Rerun's `tolerated_output_delay_in_num_frames`) while the decoder catches up, and a repaint is already requested
    // above: it converges to the exact frame. Rejecting it would flash the whole cloud to the colormap on every lag
    // during playback; Rerun's video visualizer shows those frames too. `Behind` is an older frame (after a seek).
    match frame.decoder_delay_state {
        DecoderDelayState::UpToDate
        | DecoderDelayState::UpToDateWithinTolerance
        | DecoderDelayState::UpToDateToleratedEdgeOfLiveStream => {}
        DecoderDelayState::Behind => return Ok(None),
    }
    let Some(texture) = frame.texture else {
        return Ok(None);
    };
    // The shader decodes sRGB-encoded `Rgba8Unorm`, the format of Rerun's decoded video frames.
    if texture.format() != re_renderer::external::wgpu::TextureFormat::Rgba8Unorm {
        return Err(format!(
            "color_reference {color_path}: expected an Rgba8Unorm video frame, got {:?}",
            texture.format()
        ));
    }
    Ok(Some(texture))
}

fn depth_image(decoded: &Decoded, mapped: Option<(DepthMapping, Blob)>) -> ImageInfo {
    let frame = &decoded.frame;
    let (buffer_content_hash, buffer, datatype) = if let Some((mapping, metres)) = mapped {
        (
            StoredBlobCacheKey(Hash64::hash((
                decoded.content,
                mapping.use_log,
                mapping.shift.map(f64::to_bits),
                [mapping.depth_min, mapping.depth_max].map(f64::to_bits),
            ))),
            metres,
            ChannelDatatype::F32,
        )
    } else {
        (
            decoded.content,
            frame.data.clone(),
            if frame.bit_depth == 8 {
                ChannelDatatype::U8
            } else {
                ChannelDatatype::U16
            },
        )
    };
    ImageInfo {
        buffer_content_hash,
        buffer,
        format: re_sdk_types::components::ImageFormat::depth([frame.width, frame.height], datatype)
            .0,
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
