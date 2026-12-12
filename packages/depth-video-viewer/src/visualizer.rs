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
use crate::decoder::{
    DecodeError, LumaFrame, MAX_GOP, Sample, StreamDecoder, is_keyframe, latest_at,
};
use re_renderer::renderer::{
    ColormappedTexture, DepthCloud, DepthCloudDrawData, DepthClouds, RectangleOptions,
    TextureFilterMag, TextureFilterMin, TexturedRect,
};
use re_sdk_types::archetypes::VideoStream;
use re_sdk_types::components::{
    Bool, Colormap, DepthMeter, FillRatio, MagnificationFilter, Scalar, ValueRange, VideoCodec,
    VideoSample,
};
use re_sdk_types::datatypes::ChannelDatatype;
use re_sdk_types::encodings::Blob;
use re_sdk_types::{ComponentDescriptor, RowId, View as _};
use re_video::player::{DecoderDelayState, VideoPlaybackIssueSeverity};
use re_view_spatial::{
    EntityDepthOffsets, PickableRectSourceData, PickableTexturedRect, SpaceKind,
    SpatialViewVisualizerData, TransformTreeContext,
};
use re_viewer::external::{
    arrow::buffer::ScalarBuffer,
    egui,
    re_chunk_store::{ChunkStoreEvent, ChunkTrackingMode, LatestAtQuery, RangeQuery},
    re_entity_db::EntityDb,
    re_log_types::{
        AbsoluteTimeRange, EntityPath, EntityPathHash, TimeInt, TimelineName, hash::Hash64,
    },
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
use std::collections::BTreeMap;
use std::sync::Arc;

/// (time, row id) of a sample on the queried timeline: the order samples decode in.
type SampleKey = (TimeInt, RowId);

/// A row of the sample component as stored: its blob, which shares the store's buffer, or `None` for an empty
/// batch, which clears the entity from that time on.
type StoredRow = Sample<SampleKey, Option<ScalarBuffer<u8>>>;

/// What a loaded row holds. The index keeps only this, no sample bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RowKind {
    Clear,
    Keyframe,
    Frame,
}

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
        if let Some(mapping) = ctx
            .store_ctx()
            .memoizer_read::<DecoderCache, _>(|cache| {
                cache.mapping_range(ctx.target_entity_path, ctx.query.timeline()?)
            })
            .flatten()
        {
            return ValueRange::from([mapping.depth_min, mapping.depth_max]);
        }
        let bit_depth = ctx
            .store_ctx()
            .memoizer_read::<DecoderCache, _>(|cache| {
                cache.bit_depth(ctx.target_entity_path, ctx.query.timeline()?)
            })
            .flatten()
            .unwrap_or(DEFAULT_BIT_DEPTH);
        ValueRange::from([0.0, f64::from((1_u32 << bit_depth) - 1)])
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
    let ((sample_time, row_id), frame, metres) = match shown {
        Shown::Frame(key, frame, metres) => (key, frame, metres),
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
    let component = Field::Sample.component();
    // Keyed by the sample's row id, so the texture manager uploads each decoded frame once: linear codes as they are
    // (`U16`), range-mapped codes as metres (`F32`, keyed by the range too, since a blueprint override may change it).
    let (image, meter) = match (mapping, metres) {
        (Some(mapping), Some(metres)) => (
            ImageInfo {
                buffer_content_hash: StoredBlobCacheKey(Hash64::hash((
                    row_id,
                    component,
                    codec,
                    mapping.use_log,
                    mapping.shift.map(f64::to_bits),
                    [mapping.depth_min, mapping.depth_max].map(f64::to_bits),
                ))),
                buffer: metres,
                format: re_sdk_types::components::ImageFormat::depth(
                    [frame.width, frame.height],
                    ChannelDatatype::F32,
                )
                .0,
                kind: re_sdk_types::image::ImageKind::Depth,
            },
            DepthMeter::from(1.0),
        ),
        _ => (
            ImageInfo::from_stored_blob(
                row_id,
                component,
                frame.data.clone(),
                re_sdk_types::components::ImageFormat::depth(
                    [frame.width, frame.height],
                    if frame.bit_depth == 8 {
                        ChannelDatatype::U8
                    } else {
                        ChannelDatatype::U16
                    },
                )
                .0,
                re_sdk_types::image::ImageKind::Depth,
            ),
            properties.get_mono_with_fallback::<DepthMeter>(Field::Meter.component()),
        ),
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

/// The rows of the sample component in `range`, in decode order, and whether some of their chunks are not loaded.
fn read_rows(
    recording: &EntityDb,
    entity_path: &EntityPath,
    timeline: TimelineName,
    range: AbsoluteTimeRange,
    tracking: ChunkTrackingMode,
) -> (Vec<StoredRow>, bool) {
    re_tracing::profile_function!();
    let component = Field::Sample.component();
    let results = recording.storage_engine().cache().range(
        tracking,
        &RangeQuery::new(timeline, range),
        entity_path,
        [component],
    );
    let mut rows: Vec<_> = results
        .get(component)
        .unwrap_or(&[])
        .iter()
        .flat_map(|chunk| {
            chunk
                .iter_component_indices(timeline, component)
                .zip(chunk.iter_component::<VideoSample>(component))
                .map(|(key, batch)| Sample {
                    key,
                    data: batch.first().map(|sample| sample.0.0.clone()),
                })
        })
        .collect();
    rows.sort_by_key(|row| row.key);
    (rows, results.is_partial())
}

/// The loaded rows of the sample component on a timeline, without their bytes.
fn read_index(
    codec: VideoCodec,
    recording: &EntityDb,
    entity_path: &EntityPath,
    timeline: TimelineName,
) -> Vec<Sample<SampleKey, RowKind>> {
    // Ignore: the index only bounds the span a decode reads, and that read reports what is missing.
    let (rows, _) = read_rows(
        recording,
        entity_path,
        timeline,
        AbsoluteTimeRange::EVERYTHING,
        ChunkTrackingMode::Ignore,
    );
    rows.into_iter()
        .map(|row| Sample {
            key: row.key,
            data: match row.data {
                None => RowKind::Clear,
                Some(blob) if is_keyframe(codec, &blob) => RowKind::Keyframe,
                Some(_) => RowKind::Frame,
            },
        })
        .collect()
}

/// The first time a decode for `time` reads: the keyframe before the loaded row shown at `time`, or that row if it is
/// a clear. Without either among the loaded rows, the start of the timeline: the read then reports what to load.
fn span_start(index: &[Sample<SampleKey, RowKind>], time: TimeInt) -> TimeInt {
    let Some(target) = latest_at(index, time) else {
        return TimeInt::MIN;
    };
    if index[target].data == RowKind::Clear {
        return index[target].key.0;
    }
    index[..=target]
        .iter()
        .rev()
        .filter(|row| row.data != RowKind::Clear)
        .take(MAX_GOP)
        .find(|row| row.data == RowKind::Keyframe)
        .map_or(TimeInt::MIN, |row| row.key.0)
}

/// What an entity shows at the time cursor.
enum Shown {
    /// Chunks the decode needs are not loaded yet; they have been requested.
    Loading,
    /// No sample at or before the cursor, or a clear.
    Nothing,
    /// The decoded frame, its sample's key (time on the queried timeline, row id) and, for range-mapped codes, the frame in metres.
    Frame(SampleKey, Arc<LumaFrame>, Option<Blob>),
}

/// Per-recording decoder state: a loaded-row index and a decoder per entity and timeline.
#[derive(Default)]
struct DecoderCache {
    streams: BTreeMap<(EntityPathHash, TimelineName), CachedStream>,
}

struct CachedStream {
    /// Rebuilt after the entity's sample chunks change.
    index: Option<Vec<Sample<SampleKey, RowKind>>>,
    decoder: StreamDecoder<SampleKey>,
    /// The last frame in metres: its row id, the mapping range, the `F32` rows.
    metres: Option<(RowId, DepthMapping, Blob)>,
    used: bool,
}

impl DecoderCache {
    /// The bit depth of the frame last decoded for `entity` on `timeline`.
    fn bit_depth(&self, entity: &EntityPath, timeline: TimelineName) -> Option<u8> {
        self.streams
            .get(&(entity.hash(), timeline))
            .and_then(|stream| stream.decoder.last())
            .map(|frame| frame.bit_depth)
    }

    /// The mapping range of the frame last decoded for `entity` on `timeline`, when range-mapped codes are active.
    fn mapping_range(&self, entity: &EntityPath, timeline: TimelineName) -> Option<DepthMapping> {
        self.streams
            .get(&(entity.hash(), timeline))
            .and_then(|stream| stream.metres.as_ref())
            .map(|(_, mapping, _)| *mapping)
    }

    /// The frame `entity_path` shows at `time`, with range-mapped codes also in metres. Only the rows from the keyframe to
    /// `time` are read (and their chunks requested); clears never reach the decoder, which keeps its reference state
    /// across them.
    fn frame(
        &mut self,
        recording: &EntityDb,
        entity_path: &EntityPath,
        timeline: TimelineName,
        time: TimeInt,
        codec: VideoCodec,
        mapping: Option<DepthMapping>,
    ) -> Result<Shown, DecodeError> {
        let key = (entity_path.hash(), timeline);
        // A codec change also invalidates the keyframe index and the converted image.
        if self
            .streams
            .get(&key)
            .is_some_and(|s| s.decoder.codec() != codec)
        {
            self.streams.remove(&key);
        }
        let stream = match self.streams.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => entry.insert(CachedStream {
                index: None,
                decoder: StreamDecoder::new(codec)?,
                metres: None,
                used: false,
            }),
        };
        stream.used = true;
        let index = stream
            .index
            .get_or_insert_with(|| read_index(codec, recording, entity_path, timeline));
        let span = AbsoluteTimeRange::new(span_start(index, time), time);
        let (rows, partial) = read_rows(
            recording,
            entity_path,
            timeline,
            span,
            ChunkTrackingMode::Report,
        );
        if partial {
            return Ok(Shown::Loading);
        }
        if rows.last().is_none_or(|row| row.data.is_none()) {
            return Ok(Shown::Nothing);
        }
        let samples: Vec<_> = rows
            .into_iter()
            .filter_map(|row| {
                Some(Sample {
                    key: row.key,
                    data: row.data?,
                })
            })
            .collect();
        let target = samples.len() - 1;
        let key = samples[target].key;
        let row_id = key.1;
        let frame = stream.decoder.frame(&samples, target)?;
        let Some(mapping) = mapping else {
            stream.metres = None;
            return Ok(Shown::Frame(key, frame, None));
        };
        if stream
            .metres
            .as_ref()
            .is_none_or(|(row, range, _)| (*row, *range) != (row_id, mapping))
        {
            let metres = mapping.to_metres(&frame).map_err(DecodeError::Mapping)?;
            stream.metres = Some((row_id, mapping, metres));
        }
        Ok(Shown::Frame(
            key,
            frame,
            stream.metres.as_ref().map(|(_, _, metres)| metres.clone()),
        ))
    }
}

impl re_viewer_context::Cache for DecoderCache {
    fn name(&self) -> &'static str {
        "DepthVideoStream decoders"
    }

    fn begin_frame(&mut self) {
        for stream in self.streams.values_mut() {
            stream.used = false;
        }
    }

    fn purge_memory(&mut self) {
        // Called before `begin_frame`: keep what the last frame drew.
        self.streams.retain(|_, stream| stream.used);
    }

    fn on_store_events(&mut self, events: &[&ChunkStoreEvent], _: &EntityDb) {
        let component = Field::Sample.component();
        for event in events {
            if event.is_virtual_addition() {
                self.streams.clear();
            } else if let Some(chunk) = event.delta_chunk()
                && chunk.components().contains_component(component)
            {
                let entity = chunk.entity_path().hash();
                // The decode history may have changed under the last decoded frame: restart at a keyframe.
                for ((stream_entity, _), stream) in &mut self.streams {
                    if *stream_entity == entity {
                        stream.index = None;
                        stream.decoder.forget();
                        stream.metres = None;
                    }
                }
            }
        }
    }
}

impl re_byte_size::MemUsageTreeCapture for DecoderCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        // The index holds no sample bytes; the decoded frame and its metres are ours.
        let bytes = self
            .streams
            .values()
            .map(|stream| {
                stream.decoder.last().map_or(0, |frame| frame.data.len())
                    + stream
                        .metres
                        .as_ref()
                        .map_or(0, |(_, _, metres)| metres.len())
            })
            .sum::<usize>() as u64;
        re_byte_size::MemUsageTree::Bytes(bytes)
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
    use re_viewer::external::re_chunk::{Chunk, ChunkBuilder, ChunkId, TimePoint, Timeline};
    use re_viewer::external::re_log_types::{StoreId, StoreKind};

    const ENTITY: &str = "depth";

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

    fn shown(db: &EntityDb, cache: &mut DecoderCache, time: i64) -> Result<Shown, DecodeError> {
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
            Ok(Shown::Frame(_, frame, _)) => assert_eq!(codes(&frame), expected(f), "time {time}"),
            Ok(Shown::Loading) => panic!("time {time}: loading, expected frame {f}"),
            Ok(Shown::Nothing) => panic!("time {time}: nothing, expected frame {f}"),
            Err(err) => panic!("time {time}: {err}, expected frame {f}"),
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
        assert!(cache.streams.values().all(|s| s.decoder.last().is_none()));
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
            let Ok(Shown::Frame(_, frame, Some(metres))) = cache.frame(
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
