use crate::archetype::{self, Field, Mask};
use crate::codes::DepthMapping;
use crate::color_cloud::{ColorDepthCloud, ColorDepthCloudDrawData};
use crate::stream_cache::{Decoded, Shown, StreamCache};
use anyhow::Context as _;
use re_renderer::renderer::{
    DepthCloud, DepthCloudDrawData, DepthClouds, RectangleOptions, TextureFilterMag as Mag,
    TextureFilterMin as Min, TexturedRect,
};
use re_sdk_types::archetypes::{SegmentationImage, VideoStream};
use re_sdk_types::blueprint::views::{Spatial2DView, Spatial3DView};
use re_sdk_types::components::{
    Blob as ImageBlob, Bool, Colormap, DepthMeter, DrawOrder, EntityPath as EntityPathComp,
    FillRatio, MagnificationFilter, MediaType, Opacity, Scalar, ValueRange, VideoCodec,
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
    re_chunk_store::{ChunkTrackingMode, LatestAtQuery},
    re_log_types::{EntityPath, TimeInt, hash::Hash64},
    re_renderer, re_sdk_types, re_view, re_view_spatial, re_viewer_context,
};
use re_viewer_context::{
    Annotations, AppContext, ColormapWithRange, IdentifiedViewSystem, ImageInfo, ImageStats,
    MaybeMutRef, StoreViewContext, StoredBlobCacheKey, SystemCommand, SystemCommandSender as _,
    TimeControlCommand, VideoStoreSource, VideoStreamCache, ViewContext, ViewContextCollection,
    ViewQuery, ViewSystemExecutionError, ViewSystemIdentifier, ViewSystemRegistrator,
    ViewerReportSeverity, VisualizerExecutionOutput, VisualizerQueryInfo, VisualizerSystem,
    gpu_bridge, typed_fallback_for, video_stream_time_from_query,
};
use std::sync::Arc;

const DEFAULT_BIT_DEPTH: u8 = 10;
const COLOR_CLOUD_PLAYER_SALT: u64 = 0x6465_7074_685f_7276;

pub fn register_fallbacks(reg: &mut ViewSystemRegistrator<'_>) {
    let range_for = |b: u8| ValueRange::from([0.0, f64::from((1_u32 << b) - 1)]);
    reg.register_fallback_provider(Field::Colormap.component(), |_| {
        ColormapWithRange::DEFAULT_DEPTH_COLORMAP
    });
    reg.register_fallback_provider(Field::Meter.component(), |_| {
        DepthMeter::from(archetype::DEFAULT_METER)
    });
    reg.register_fallback_provider(Field::DepthRange.component(), move |ctx| {
        let hit = ctx.store_ctx().memoizer_read::<StreamCache, _>(|c| {
            let (f, m) = c.last_depth(ctx.target_entity_path.hash(), ctx.query.timeline()?)?;
            Some(m.as_ref().map_or_else(
                || range_for(f.bit_depth),
                |(_, m, _)| ValueRange::from([m.depth_min, m.depth_max]),
            ))
        });
        hit.flatten()
            .unwrap_or_else(|| range_for(DEFAULT_BIT_DEPTH))
    });
    reg.register_fallback_provider(Field::ColorReference.component(), |_| {
        EntityPathComp::from("")
    });
    reg.register_fallback_provider(Mask::component("media_type"), |_| {
        MediaType::from(MediaType::PNG)
    });
    reg.register_fallback_provider(Mask::component("opacity"), |ctx| {
        typed_fallback_for::<Opacity>(ctx, SegmentationImage::descriptor_opacity().component)
    });
    reg.register_fallback_provider(Mask::component("draw_order"), |_| {
        DrawOrder::DEFAULT_SEGMENTATION_IMAGE
    });
}

pub fn color_reference_ui(
    ctx: &AppContext<'_>,
    ui: &mut egui::Ui,
    _: &ComponentDescriptor,
    value: &mut MaybeMutRef<'_, EntityPathComp>,
) -> egui::Response {
    fn label(p: &str) -> &str {
        if p.is_empty() { "Colormap" } else { p }
    }
    let MaybeMutRef::MutRef(value) = value else {
        return ui.label(label(value.0.as_str()));
    };
    let prev = value.0.as_str().to_owned();
    let mut choices = std::collections::BTreeSet::from([String::new(), prev.clone()]);
    if let Some(sv) = StoreViewContext::for_active_recording(ctx) {
        let (storage, sample) = (
            sv.db.storage_engine(),
            VideoStream::descriptor_sample().component,
        );
        let store = storage.store();
        for e in store.all_entities_sorted() {
            if store.entity_has_component(&e, sample) {
                choices.insert(e.to_string());
            }
        }
    }
    let mut sel = prev.clone();
    let mut resp = egui::ComboBox::from_id_salt("depth_video_color_reference")
        .selected_text(label(&sel))
        .show_ui(ui, |ui| {
            for c in &choices {
                ui.selectable_value(&mut sel, c.clone(), label(c));
            }
        })
        .response;
    if sel != prev {
        **value = sel.into();
        resp.mark_changed();
    }
    resp
}

// Rerun caches the annotation palette by row ID alone while deriving its height from stats.
fn mask_palette(image: &ImageInfo) -> ImageStats {
    let max = match image.format.datatype() {
        ChannelDatatype::U8 => f64::from(u8::MAX),
        _ => f64::from(u16::MAX),
    };
    ImageStats {
        range: Some((0.0, max)),
        finite_range: (0.0, max),
    }
}

fn rank_masks<T>(
    mut layers: Vec<(DrawOrder, EntityPath, T)>,
    bottom: i16,
    top: i16,
) -> impl Iterator<Item = (EntityPath, T, i16)> {
    layers.sort_by(|(a, pa, _), (b, pb, _)| a.0.0.total_cmp(&b.0.0).then_with(|| pa.cmp(pb)));
    let base = DrawOrder::DEFAULT_IMAGE.0.0;
    let below = layers.partition_point(|(o, _, _)| o.0.0.total_cmp(&base).is_lt());
    layers
        .into_iter()
        .enumerate()
        .map(move |(i, (_, path, layer))| {
            let off = if i < below {
                bottom.saturating_sub_unsigned(u16::try_from(below - i).unwrap_or(u16::MAX))
            } else {
                top.saturating_add_unsigned(u16::try_from(i - below + 1).unwrap_or(u16::MAX))
            };
            (path, layer, off)
        })
}

macro_rules! visualizer {
    ($name:ident, $mask:expr, $req:ty) => {
        #[derive(Default)]
        pub struct $name;
        impl IdentifiedViewSystem for $name {
            fn identifier() -> ViewSystemIdentifier {
                $mask
                    .map_or("DepthVideoStream", |_: Mask| Mask::name().short_name())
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
                let f = $mask.map_or_else(archetype::all_components, |_: Mask| Mask::descriptors());
                VisualizerQueryInfo::single_required_component::<$req>(&f[0], &f)
            }
            fn execute(
                &self,
                ctx: &ViewContext<'_>,
                q: &ViewQuery<'_>,
                s: &ViewContextCollection,
            ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
                execute(ctx, q, s, Self::identifier(), $mask)
            }
        }
    };
}

visualizer!(DepthVideoStreamVisualizer, None, VideoCodec);
visualizer!(PngMaskVisualizer, Some(Mask), ImageBlob);

fn pickable_rect(
    path: &EntityPath,
    world: glam::Affine3A,
    [w, h]: [u32; 2],
    colormapped_texture: re_renderer::renderer::ColormappedTexture,
    options: RectangleOptions,
    image: ImageInfo,
    depth_meter: Option<DepthMeter>,
) -> PickableTexturedRect {
    PickableTexturedRect {
        ent_path: path.clone(),
        textured_rect: TexturedRect {
            top_left_corner_position: world.transform_point3(glam::Vec3::ZERO),
            extent_u: world.transform_vector3(glam::Vec3::X * w as f32),
            extent_v: world.transform_vector3(glam::Vec3::Y * h as f32),
            colormapped_texture,
            options,
        },
        source_data: PickableRectSourceData::Image { image, depth_meter },
    }
}

fn execute(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    systems: &ViewContextCollection,
    id: ViewSystemIdentifier,
    mask: Option<Mask>,
) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
    re_tracing::profile_function!();
    let out = VisualizerExecutionOutput::default();
    let transforms = systems.get::<TransformTreeContext>(&out)?;
    let offsets = systems.get::<EntityDepthOffsets>(&out)?;
    let is_3d = ctx.view_class_identifier == Spatial3DView::identifier();
    let (mut clouds, mut color_clouds, mut layers) = (Vec::new(), Vec::new(), Vec::new());
    let mut spatial = SpatialViewVisualizerData::default();
    let latest = query.latest_at_query();
    let annotations = mask.map(|_| re_view::AnnotationMapCache::for_query(ctx.viewer_ctx, &latest));
    // A separate color query lets the cloud keep its colormap until the video arrives.
    let separate = [Field::Sample.component(), Field::ColorReference.component()];
    let fields = mask.map_or_else(archetype::all_components, |_: Mask| Mask::descriptors());
    let components: Vec<_> = fields
        .into_iter()
        .map(|d| d.component)
        .filter(|c| mask.is_some() || !separate.contains(c))
        .collect();
    let behind = offsets
        .per_entity_and_visualizer
        .values()
        .min()
        .map_or(0, |z| z.saturating_sub(1));
    let rctx = ctx.render_ctx();

    for (data, instr) in query.iter_visualizer_instruction_for(id) {
        let path = &data.entity_path;
        let report =
            |msg: String| out.report_unspecified_source(instr.id, ViewerReportSeverity::Error, msg);
        let err = (|| -> anyhow::Result<()> {
            let tf = transforms
                .target_from_entity_path(path.hash())
                .context("No transform to the view origin.")?
                .as_ref()
                .map_err(|e| anyhow::anyhow!("Invalid transform: {e}"))?;
            let (root, pinhole) = (
                tf.tree_root(),
                transforms.pinhole_tree_root_info(tf.tree_root()),
            );
            let classes = annotations.as_ref().and_then(|map| map.find(path));
            let resolve = |fs: &[ComponentIdentifier]| {
                let r = re_view::latest_at_with_blueprint_resolved_data(
                    ctx,
                    classes,
                    &latest,
                    data,
                    fs.iter().copied(),
                    Some(instr),
                );
                if r.any_missing_chunks() {
                    out.set_missing_chunks();
                    None
                } else {
                    Some(r)
                }
            };
            let outline = query.highlights.entity_outline_mask(path.hash()).overall;
            let mut opts = RectangleOptions {
                texture_filter_magnification: Mag::Nearest,
                texture_filter_minification: Min::Nearest,
                outline_mask: outline,
                ..Default::default()
            };
            if mask.is_some() {
                anyhow::ensure!(
                    !is_3d || pinhole.is_some(),
                    "A segmentation image in 3D needs a pinhole ancestor."
                );
                anyhow::ensure!(
                    is_3d
                        || pinhole.is_none()
                        || transforms.target_frame_pinhole_root() == Some(root),
                    "The segmentation image and the 2D view must share a pinhole."
                );
                let Some(props) = resolve(&components) else {
                    return Ok(());
                };
                let Some(image) = ctx
                    .viewer_ctx
                    .store_context
                    .memoizer(|c: &mut StreamCache| c.mask_png(&props, &out))?
                else {
                    return Ok(());
                };
                let cls = classes.unwrap_or_else(|| Annotations::missing_ref());
                let tex = gpu_bridge::image_to_gpu(
                    rctx,
                    &path.to_string(),
                    &image,
                    &mask_palette(&image),
                    Some(cls),
                    None,
                )?;
                let order =
                    props.get_mono_with_fallback::<DrawOrder>(Mask::component("draw_order"));
                let alpha = props
                    .get_mono_with_fallback::<Opacity>(Mask::component("opacity"))
                    .0
                    .clamp(0.0, 1.0);
                opts.multiplicative_tint = re_renderer::Rgba::from_white_alpha(alpha);
                let world = tf
                    .single_transform_required_for_entity(path, Mask::name())
                    .as_affine3a();
                let size = [image.width(), image.height()];
                layers.push((
                    order,
                    path.clone(),
                    pickable_rect(path, world, size, tex, opts, image, None),
                ));
                return Ok(());
            }
            let cloud_cam = if is_3d {
                let cam = pinhole.zip(transforms.target_from_pinhole_root(root));
                Some(cam.context("Cannot draw depth video as a 3D point cloud: it is not under a pinhole camera.")?)
            } else {
                None
            };
            let Some(props) = resolve(&components) else {
                return Ok(());
            };
            let codec = props
                .get_mono::<VideoCodec>(Field::Codec.component())
                .context("DepthVideoStream has no codec")?;
            let scalar = |f: Field| props.get_mono::<Scalar>(f.component()).map(|s| s.0.0);
            let (shift, use_log) = (
                scalar(Field::Shift),
                props
                    .get_mono::<Bool>(Field::UseLog.component())
                    .is_some_and(|b| b.0.0),
            );
            let mapping = if use_log || shift.is_some() {
                let (min, max) = scalar(Field::DepthMin)
                    .zip(scalar(Field::DepthMax))
                    .context(
                        "DepthVideoStream with use_log or shift needs depth_min and depth_max",
                    )?;
                Some(DepthMapping::new(min, max, shift, use_log).map_err(anyhow::Error::msg)?)
            } else {
                None
            };
            let shown = ctx
                .viewer_ctx
                .store_context
                .memoizer(|c: &mut StreamCache| {
                    c.depth(
                        ctx.recording(),
                        path,
                        query.timeline,
                        query.latest_at,
                        codec,
                        mapping,
                    )
                })
                .context("Failed to decode depth video")?;
            let (decoded, metres) = match shown {
                Shown::Frame(d, m) => (d, m),
                Shown::Nothing => return Ok(()),
                Shown::Loading => {
                    out.set_missing_chunks();
                    return Ok(());
                }
            };
            // The range fallback needs the bit depth of the frame we just decoded.
            let palette = ColormapWithRange {
                colormap: props.get_mono_with_fallback::<Colormap>(Field::Colormap.component()),
                value_range: props
                    .get_mono_with_fallback::<ValueRange>(Field::DepthRange.component())
                    .0
                    .0
                    .map(|v| v as f32),
            };
            let image = depth_image(&decoded, mapping.zip(metres));
            let meter = if mapping.is_some() {
                DepthMeter::from(1.0)
            } else {
                props.get_mono_with_fallback::<DepthMeter>(Field::Meter.component())
            };
            let stats = ImageStats {
                range: None,
                finite_range: (0.0, 0.0),
            };
            let tex = gpu_bridge::image_to_gpu(
                rctx,
                &format!("{path} @ {}", decoded.key.1),
                &image,
                &stats,
                None,
                Some(&palette),
            )?;
            if let Some((cam, world_from_view)) = cloud_cam {
                let p = &cam.pinhole_projection;
                let (dims, scale) = (
                    glam::UVec2::from_array(tex.texture.width_height()),
                    1.0 / *meter.0,
                );
                let fill = *props
                    .get_mono_with_fallback::<FillRatio>(Field::PointFillRatio.component())
                    .0;
                let fov_y = p
                    .image_from_camera
                    .fov_y(p.resolution.unwrap_or_else(|| [1.0, 1.0].into()));
                let cloud = DepthCloud {
                    world_from_rdf: world_from_view.as_affine3a()
                        * glam::Affine3A::from_mat3(p.view_coordinates.from_rdf()),
                    depth_camera_intrinsics: p.image_from_camera.0.into(),
                    world_depth_from_texture_depth: scale,
                    point_radius_from_world_depth: fill * (0.5 * fov_y).tan()
                        / (0.5 * dims.y as f32),
                    min_max_depth_in_world: tex.range.map(|d| scale * d),
                    depth_dimensions: dims,
                    depth_texture: tex.texture.clone(),
                    colormap: match tex.color_mapper {
                        re_renderer::renderer::ColorMapper::Function(c) => c,
                        _ => re_renderer::Colormap::Grayscale,
                    },
                    outline_mask_id: outline,
                    picking_object_id: re_renderer::PickingLayerObjectId(path.hash64()),
                };
                let comp = Field::ColorReference.component();
                let color = resolve(&[comp])
                    .and_then(|r| r.get_mono::<EntityPathComp>(comp))
                    .filter(|p| !p.0.as_str().is_empty())
                    .map(|p| EntityPath::from(p.0.as_str()));
                let ctex = color.as_ref().and_then(|c| {
                    color_frame(ctx, query, path, c, decoded.key.0, &out).unwrap_or_else(|e| {
                        report(e);
                        None
                    })
                });
                match ctex {
                    Some(color_texture) => color_clouds.push(ColorDepthCloud {
                        cloud,
                        color_texture,
                    }),
                    None => clouds.push(cloud),
                }
                return Ok(());
            }
            opts.depth_offset = behind;
            (
                opts.texture_filter_magnification,
                opts.texture_filter_minification,
            ) = match props.get_mono_with_fallback::<MagnificationFilter>(
                Field::MagnificationFilter.component(),
            ) {
                MagnificationFilter::Nearest => (Mag::Nearest, Min::Nearest),
                MagnificationFilter::Linear => (Mag::Linear, Min::Linear),
                MagnificationFilter::Bicubic => (Mag::Bicubic, Min::Linear),
            };
            let (world, size) = (
                tf.target_from_instances().first().as_affine3a(),
                tex.texture.width_height(),
            );
            spatial.add_pickable_rect(
                pickable_rect(path, world, size, tex, opts, image, Some(meter)),
                SpaceKind::TwoD,
            );
            Ok(())
        })();
        if let Err(err) = err {
            report(format!("{err:#}"));
        }
    }
    if mask.is_some() {
        const IMAGES: &[&str] = &[
            "Image",
            "EncodedImage",
            "DepthImage",
            "EncodedDepthImage",
            "VideoStream",
            "VideoFrameReference",
            "SegmentationImage",
        ];
        let mut it = offsets
            .per_entity_and_visualizer
            .iter()
            .filter(|((id, _), _)| IMAGES.contains(&id.as_str()))
            .map(|(_, &z)| z);
        let first = it.next().unwrap_or(0);
        let (bottom, top) = it.fold((first, first), |(lo, hi), z| (lo.min(z), hi.max(z)));
        for (_, mut rect, offset) in rank_masks(layers, bottom, top) {
            rect.textured_rect.options.depth_offset = offset;
            spatial.add_pickable_rect(rect, SpaceKind::TwoD);
        }
    }
    let (radius, mut draw_data) = (re_view::SIZE_BOOST_IN_POINTS_FOR_POINT_OUTLINES, Vec::new());
    fn draw_err<E: std::error::Error + Send + Sync + 'static>(e: E) -> ViewSystemExecutionError {
        ViewSystemExecutionError::DrawDataCreationError(Arc::new(e))
    }
    if !clouds.is_empty() {
        let c = DepthClouds {
            clouds,
            radius_boost_in_ui_points_for_outlines: radius,
        };
        draw_data.push(DepthCloudDrawData::new(rctx, &c).map_err(draw_err)?.into());
    }
    if !color_clouds.is_empty() {
        draw_data.push(
            ColorDepthCloudDrawData::new(rctx, &color_clouds, radius)
                .map_err(draw_err)?
                .into(),
        );
    }
    if mask.is_some() || !spatial.pickable_rects.is_empty() {
        draw_data.push(PickableTexturedRect::to_draw_data(
            rctx,
            &spatial.pickable_rects,
        )?);
    }
    Ok(out.with_draw_data(draw_data).with_visualizer_data(spatial))
}

fn color_frame(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    depth_path: &EntityPath,
    color_path: &EntityPath,
    sample_time: TimeInt,
    output: &VisualizerExecutionOutput,
) -> Result<Option<re_renderer::resource_managers::GpuTexture2D>, String> {
    let vc = ctx.viewer_ctx;
    let buffer = || {
        output.set_missing_chunks();
        vc.command_sender()
            .send_system(SystemCommand::TimeControlCommands {
                store_id: ctx.store_id().clone(),
                time_commands: vec![TimeControlCommand::Buffer],
            });
    };
    let (db, settings) = (vc.recording(), vc.app_options().video_decoder_settings());
    let video = match vc.store_context.memoizer(|c: &mut VideoStreamCache| {
        c.video_entry(
            db,
            color_path,
            query.timeline,
            settings,
            ChunkTrackingMode::Report,
        )
    }) {
        Ok(v) => v,
        Err(re_viewer_context::VideoStreamProcessingError::UnloadedCodec) => {
            buffer();
            return Ok(None);
        }
        Err(err) => return Err(format!("color_reference {color_path}: {err}")),
    };
    let sample_comp = VideoStream::descriptor_sample().component;
    // A shared player would seek to the cursor instead of the depth sample.
    let player = re_video::player::VideoPlayerStreamId(
        Hash64::hash((
            depth_path.hash(),
            color_path.hash(),
            sample_comp,
            COLOR_CLOUD_PLAYER_SALT,
        ))
        .hash64(),
    );
    let storage = db.storage_engine();
    let time = video_stream_time_from_query(&LatestAtQuery::new(query.timeline, sample_time));
    let src = VideoStoreSource {
        store: storage.store(),
        sample_component: sample_comp,
        indicate: true,
    };
    let decoded = video
        .read()
        .video_renderer
        .frame_at(vc.render_ctx(), player, time, &src);
    if decoded
        .error
        .as_ref()
        .is_some_and(|e| e.should_request_more_frames())
        || decoded
            .output
            .as_ref()
            .is_some_and(|f| f.decoder_delay_state.should_request_more_frames())
    {
        vc.egui_ctx().request_repaint();
    }
    if let Some(err) = decoded.error {
        match err.severity() {
            VideoPlaybackIssueSeverity::Error => {
                return Err(format!("color_reference {color_path}: {err}"));
            }
            VideoPlaybackIssueSeverity::Loading => buffer(),
            VideoPlaybackIssueSeverity::Informational => {}
        }
        return Ok(None);
    }
    let Some(frame) = decoded.output else {
        return Ok(None);
    };
    if frame.show_loading_indicator {
        buffer();
    }
    if matches!(frame.decoder_delay_state, DecoderDelayState::Behind) {
        return Ok(None);
    }
    if let Some(tex) = &frame.texture
        && tex.format() != re_renderer::external::wgpu::TextureFormat::Rgba8Unorm
    {
        return Err(format!(
            "color_reference {color_path}: expected an Rgba8Unorm video frame, got {:?}",
            tex.format()
        ));
    }
    Ok(frame.texture)
}

fn depth_image(decoded: &Decoded, mapped: Option<(DepthMapping, Blob)>) -> ImageInfo {
    let f = &decoded.frame;
    let (buffer_content_hash, buffer, dt) = if let Some((m, metres)) = mapped {
        let key = Hash64::hash((
            decoded.content,
            m.use_log,
            m.shift.map(f64::to_bits),
            [m.depth_min, m.depth_max].map(f64::to_bits),
        ));
        (StoredBlobCacheKey(key), metres, ChannelDatatype::F32)
    } else {
        (
            decoded.content,
            f.data.clone(),
            if f.bit_depth == 8 {
                ChannelDatatype::U8
            } else {
                ChannelDatatype::U16
            },
        )
    };
    let format = re_sdk_types::encodings::ImageFormat::depth([f.width, f.height], dt);
    ImageInfo {
        buffer_content_hash,
        buffer,
        format,
        kind: re_sdk_types::image::ImageKind::Depth,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream_cache::decode_png;
    use crate::stream_cache::tests::{ENTITY, Env, chunk, frame_rows, make_png, timeline};
    use png::{BitDepth, ColorType};
    use re_sdk_types::RowId;

    #[test]
    fn changed_preroll_refreshes_linear_and_mapped_textures() {
        for mapping in [
            None,
            Some(DepthMapping::new(0.1, 10.0, None, true).unwrap()),
        ] {
            let mut env = Env::new();
            env.add(&chunk(&frame_rows(0..2, |f| i64::try_from(f).unwrap())));
            let draw = |e: &mut Env| {
                let res = e.cache.depth(
                    &e.db,
                    &ENTITY.into(),
                    *timeline().name(),
                    TimeInt::new_temporal(1),
                    VideoCodec::AV1,
                    mapping,
                );
                let Ok(Shown::Frame(d, m)) = res else {
                    panic!("missing delta");
                };
                (d.key, depth_image(&d, mapping.zip(m)))
            };
            let (key, before) = draw(&mut env);
            assert_eq!(
                before.buffer_content_hash,
                draw(&mut env).1.buffer_content_hash
            );
            env.add(&chunk(&frame_rows(10..11, |_| 0)));
            let (same_key, after) = draw(&mut env);
            assert_eq!(key, same_key);
            assert_ne!(before.buffer_content_hash, after.buffer_content_hash);
            assert_ne!(&before.buffer[..], &after.buffer[..]);
        }
    }

    #[test]
    fn palette_height_and_mask_order_ranking() {
        let key = || StoredBlobCacheKey::new(RowId::new(), Mask::component("blob"));
        for id in [2_u16, 256, 2] {
            let png = make_png(
                ColorType::Grayscale,
                BitDepth::Sixteen,
                &id.to_be_bytes().repeat(6),
            );
            let img = decode_png(key(), &png).unwrap();
            assert_eq!(ImageStats::from_image(&img).range.unwrap().1 as u16, id);
            let rows = (mask_palette(&img).range.unwrap().1 as usize + 1).div_ceil(256);
            assert_eq!(rows, 256);
            assert!(usize::from(id) / 256 < rows);
        }
        let u8_png = decode_png(
            key(),
            &make_png(ColorType::Indexed, BitDepth::Eight, &[1; 6]),
        )
        .unwrap();
        assert_eq!(mask_palette(&u8_png).range, Some((0.0, 255.0)));
        let raw = [
            ("b", 0.1),
            ("low", -30.0),
            ("middle", -5.0),
            ("a", 0.1),
            ("high", 0.4),
            ("below", -10.5),
            ("equal", -10.0),
        ];
        let masks = raw
            .into_iter()
            .map(|(n, o): (_, f32)| (DrawOrder::from(o), EntityPath::from(n), n))
            .collect();
        let ranked: Vec<_> = rank_masks(masks, -2, 2).map(|(_, n, z)| (n, z)).collect();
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
}
