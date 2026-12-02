//! A lens camera's image in 3D views, on the lens's ray surface: `LensVideoStream` and `LensEncodedImage`.
//!
//! Stock Rerun shows a camera's image in 3D as a flat rectangle at the pinhole's image plane. Through a lens each pixel
//! looks along its own ray, so here the image is a mesh: a grid of pixels, each moved along its unprojected ray to the
//! pinhole's `image_plane_distance` (radial, as `LensFrustum` draws the rim), textured with the frame. Seen from the
//! camera's own position, every pixel then covers exactly the 3D points it shows.
//!
//! Frames come from the same video player as the stock visualizers: a `VideoStream`, or an `EncodedImage` decoded as a
//! one-frame image sequence (as stock Rerun 0.44 decodes it).

use std::sync::Arc;

use glam::{DAffine3, DVec3, UVec3, Vec2, Vec3};
use re_renderer::mesh::{CpuMesh, GpuMesh, Material};
use re_renderer::renderer::{GpuMeshInstance, MeshDrawData};
use re_renderer::resource_managers::GpuTexture2D;
use re_renderer::{
    PickingLayerId, PickingLayerInstanceId, PickingLayerObjectId, Rgba, Rgba32Unmul,
};
use re_sdk_types::archetypes::{EncodedImage, Pinhole, VideoStream};
use re_sdk_types::components::{Blob, MediaType, PinholeProjection, VideoCodec, VideoSample};
use re_sdk_types::{ComponentIdentifier, FromArrow as _, View as _};
use re_view_spatial::TransformTreeContext;
use re_viewer::external::{
    re_chunk_store::LatestAtQuery, re_log_types::EntityPath, re_renderer, re_sdk_types,
    re_view_spatial, re_viewer_context,
};
use re_viewer_context::{
    IdentifiedViewSystem, VideoStoreSource, VideoStreamCache, ViewContext, ViewContextCollection,
    ViewQuery, ViewSystemExecutionError, ViewSystemIdentifier, ViewerReportSeverity,
    VisualizerExecutionOutput, VisualizerInstruction, VisualizerQueryInfo, VisualizerSystem,
    video_stream_time_from_query,
};

use crate::visualizers::{image_plane_distance, lens_at, rdf_from_cam};

/// Grid cells along the image's longer side; a cell spans about `max(width, height) / GRID` pixels.
const GRID: u32 = 128;
/// The stock video visualizer's player salt (`re_view_spatial` `AT_TIME_CURSOR_SALT`), so both share one decoder.
const AT_TIME_CURSOR_SALT: u64 = 0x12356;

/// The entity at or above `entity` that logs the `Pinhole`.
fn pinhole_entity(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    entity: &EntityPath,
) -> Option<EntityPath> {
    let component = Pinhole::descriptor_image_from_camera().component;
    std::iter::successors(Some(entity.clone()), EntityPath::parent).find(|path| {
        ctx.recording()
            .latest_at(query, path, [component])
            .component_batch_raw(component)
            .is_some()
    })
}

/// The decoded frame of `entity` at the time cursor; `None` while it decodes (a repaint is requested).
fn frame_texture(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    entity: &EntityPath,
    sample: ComponentIdentifier,
    codec: re_video::VideoCodec,
    report: &dyn Fn(String),
) -> Option<GpuTexture2D> {
    let latest_at = query.latest_at_query();
    // A latest-at query on the sample component gives the cache something to hook onto, as in the stock visualizers.
    ctx.recording().latest_at(&latest_at, entity, [sample]);
    let video = match ctx
        .viewer_ctx
        .store_context
        .memoizer(|c: &mut VideoStreamCache| {
            c.entry(
                ctx.recording(),
                entity,
                query.timeline,
                ctx.viewer_ctx.app_options().video_decoder_settings(),
                sample,
                codec,
            )
        }) {
        Ok(video) => video,
        Err(err) => {
            report(err.to_string());
            return None;
        }
    };
    let frame = {
        let video = video.read();
        let player = re_video::player::VideoPlayerStreamId(
            re_viewer::external::re_log_types::hash::Hash64::hash((
                entity.hash(),
                sample,
                AT_TIME_CURSOR_SALT,
            ))
            .hash64(),
        );
        let store = ctx.viewer_ctx.store_context.recording.storage_engine();
        video.video_renderer.frame_at(
            ctx.viewer_ctx.render_ctx(),
            player,
            video_stream_time_from_query(&latest_at),
            &VideoStoreSource {
                store: store.store(),
                sample_component: sample,
                indicate: true,
            },
        )
    };
    if let Some(error) = &frame.error {
        match error.severity() {
            re_video::player::VideoPlaybackIssueSeverity::Error => report(error.to_string()),
            // Sample data still streaming in: draw again once it has arrived.
            re_video::player::VideoPlaybackIssueSeverity::Loading => {
                ctx.egui_ctx().request_repaint()
            }
            re_video::player::VideoPlaybackIssueSeverity::Informational => {}
        }
        if error.should_request_more_frames() {
            ctx.egui_ctx().request_repaint();
        }
    }
    let Some(frame) = frame.output else {
        // Nothing decoded yet: draw again once the decoder has the frame (a failed decode was reported above).
        if frame.error.is_none() {
            ctx.egui_ctx().request_repaint();
        }
        return None;
    };
    if frame.decoder_delay_state.should_request_more_frames() || frame.texture.is_none() {
        ctx.egui_ctx().request_repaint();
    }
    frame.texture
}

fn lens_image(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    transforms: &TransformTreeContext,
    entity: &EntityPath,
    texture: GpuTexture2D,
    report: &dyn Fn(String),
) -> Option<GpuMeshInstance> {
    let latest_at = query.latest_at_query();
    let Some(Ok(info)) = transforms.target_from_entity_path(entity.hash()) else {
        return None;
    };
    let frame = info.tree_root();
    let (camera, world_from_cam) = (
        transforms.pinhole_tree_root_info(frame)?,
        transforms.target_from_pinhole_root(frame)?,
    );
    let pinhole = pinhole_entity(ctx, &latest_at, entity)?;
    let k: &PinholeProjection = &camera.pinhole_projection.image_from_camera;
    let lens = match lens_at(ctx, &latest_at, &pinhole, k)? {
        Ok(lens) => lens,
        Err(err) => {
            report(err);
            return None;
        }
    };
    let [w, h] = camera.pinhole_projection.resolution.map_or_else(
        || texture.width_height().map(f64::from),
        |r| [f64::from(r.x()), f64::from(r.y())],
    );
    let distance = image_plane_distance(ctx, &latest_at, &pinhole);
    let world_from_rdf = world_from_cam
        * DAffine3::from_mat3(
            rdf_from_cam(&camera.pinhole_projection.view_coordinates).transpose(),
        );

    // Vertices on a pixel grid, each at its ray; a cell is drawn when all four corners have a ray.
    let [nx, ny] = [w, h].map(|side| ((f64::from(GRID) * side / w.max(h)).round() as u32).max(1));
    let mut positions = Vec::with_capacity(((nx + 1) * (ny + 1)) as usize);
    let mut texcoords = Vec::with_capacity(positions.capacity());
    let mut valid = Vec::with_capacity(positions.capacity());
    for j in 0..=ny {
        for i in 0..=nx {
            let (s, t) = (f64::from(i) / f64::from(nx), f64::from(j) / f64::from(ny));
            let ray = lens
                .unproject([s * w, t * h])
                .ok()
                .map(DVec3::from)
                .filter(|r| r.is_finite());
            positions.push(ray.map_or(Vec3::ZERO, |r| (r.normalize() * distance).as_vec3()));
            texcoords.push(Vec2::new(s as f32, t as f32));
            valid.push(ray.is_some());
        }
    }
    let index = |i: u32, j: u32| j * (nx + 1) + i;
    let mut triangles = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let [a, b, c, d] = [
                index(i, j),
                index(i + 1, j),
                index(i, j + 1),
                index(i + 1, j + 1),
            ];
            if [a, b, c, d].iter().all(|&v| valid[v as usize]) {
                triangles.push(UVec3::new(a, b, c));
                triangles.push(UVec3::new(c, b, d));
            }
        }
    }
    if triangles.is_empty() {
        return None;
    }
    let num_indices = (triangles.len() * 3) as u32;
    let mesh = CpuMesh {
        label: format!("{entity} lens image").into(),
        triangle_indices: triangles,
        bbox: re_math::BoundingBox::from_points(positions.iter().copied()),
        vertex_colors: vec![Rgba32Unmul::WHITE; positions.len()],
        // Zero normals: unshaded, the frame's own colours.
        vertex_normals: vec![Vec3::ZERO; positions.len()],
        vertex_positions: positions,
        vertex_texcoords: texcoords,
        materials: smallvec::smallvec![Material {
            label: format!("{entity} frame").into(),
            index_range: re_video::Span::from_start_len(0, num_indices),
            albedo: texture,
            albedo_factor: Rgba::WHITE,
        }],
    };
    let gpu_mesh = match GpuMesh::new(ctx.viewer_ctx.render_ctx(), &mesh) {
        Ok(gpu_mesh) => Arc::new(gpu_mesh),
        Err(err) => {
            report(format!("lens image mesh: {err}"));
            return None;
        }
    };
    let mut instance = GpuMeshInstance::new(gpu_mesh);
    instance.world_from_mesh = world_from_rdf.as_affine3a();
    instance.picking_layer_id = PickingLayerId {
        object: PickingLayerObjectId(entity.hash64()),
        instance: PickingLayerInstanceId(0),
    };
    instance.outline_mask_ids = query.highlights.entity_outline_mask(entity.hash()).overall;
    instance.cull_mode = None;
    Some(instance)
}

fn draw(
    ctx: &ViewContext<'_>,
    instances: &[GpuMeshInstance],
    output: VisualizerExecutionOutput,
) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
    if instances.is_empty() {
        return Ok(output);
    }
    let draw_data = MeshDrawData::new(ctx.viewer_ctx.render_ctx(), instances)
        .map_err(|err| ViewSystemExecutionError::DrawDataCreationError(Arc::new(err)))?;
    Ok(output.with_draw_data([draw_data.into()]))
}

fn reporter<'a>(
    output: &'a VisualizerExecutionOutput,
    instruction: &'a VisualizerInstruction,
) -> impl Fn(String) + 'a {
    move |message| {
        output.report_unspecified_source(instruction.id, ViewerReportSeverity::Error, message)
    }
}

/// A `VideoStream` under a lens camera, on the lens surface.
#[derive(Default)]
pub struct LensVideoStream;

impl IdentifiedViewSystem for LensVideoStream {
    fn identifier() -> ViewSystemIdentifier {
        "LensVideoStream".into()
    }
}

impl VisualizerSystem for LensVideoStream {
    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        VisualizerQueryInfo::single_required_component::<VideoSample>(
            &VideoStream::descriptor_sample(),
            &[
                VideoStream::descriptor_sample(),
                VideoStream::descriptor_codec(),
            ],
        )
    }

    fn affinity(&self) -> Option<re_sdk_types::ViewClassIdentifier> {
        Some(re_sdk_types::blueprint::views::Spatial3DView::identifier())
    }

    fn execute(
        &self,
        ctx: &ViewContext<'_>,
        query: &ViewQuery<'_>,
        systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        let output = VisualizerExecutionOutput::default();
        let transforms = systems.get::<TransformTreeContext>(&output)?;
        let latest_at = query.latest_at_query();
        let (sample, codec) = (
            VideoStream::descriptor_sample().component,
            VideoStream::descriptor_codec().component,
        );
        let mut instances = Vec::new();
        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let report = reporter(&output, instruction);
            let entity = &data.entity_path;
            let Some(codec) = ctx
                .recording()
                .latest_at(&latest_at, entity, [codec])
                .component_batch_raw(codec)
                .and_then(|array| VideoCodec::from_arrow(&array).ok())
                .and_then(|codecs| codecs.first().copied())
            else {
                continue;
            };
            let Some(texture) = frame_texture(ctx, query, entity, sample, codec.into(), &report)
            else {
                continue;
            };
            instances.extend(lens_image(ctx, query, transforms, entity, texture, &report));
        }
        draw(ctx, &instances, output)
    }
}

/// An `EncodedImage` under a lens camera, on the lens surface.
#[derive(Default)]
pub struct LensEncodedImage;

impl IdentifiedViewSystem for LensEncodedImage {
    fn identifier() -> ViewSystemIdentifier {
        "LensEncodedImage".into()
    }
}

impl VisualizerSystem for LensEncodedImage {
    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        VisualizerQueryInfo::single_required_component::<Blob>(
            &EncodedImage::descriptor_blob(),
            &[
                EncodedImage::descriptor_blob(),
                EncodedImage::descriptor_media_type(),
            ],
        )
    }

    fn affinity(&self) -> Option<re_sdk_types::ViewClassIdentifier> {
        Some(re_sdk_types::blueprint::views::Spatial3DView::identifier())
    }

    fn execute(
        &self,
        ctx: &ViewContext<'_>,
        query: &ViewQuery<'_>,
        systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        let output = VisualizerExecutionOutput::default();
        let transforms = systems.get::<TransformTreeContext>(&output)?;
        let latest_at = query.latest_at_query();
        let (blob, media) = (
            EncodedImage::descriptor_blob().component,
            EncodedImage::descriptor_media_type().component,
        );
        let mut instances = Vec::new();
        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let report = reporter(&output, instruction);
            let entity = &data.entity_path;
            let media_type = ctx
                .recording()
                .latest_at(&latest_at, entity, [media])
                .component_batch_raw(media)
                .and_then(|array| MediaType::from_arrow(&array).ok())
                .and_then(|types| types.into_iter().next())
                .map(|media_type| media_type.to_string());
            // As stock Rerun 0.44 decodes it: a one-frame image sequence.
            let Some(texture) = frame_texture(
                ctx,
                query,
                entity,
                blob,
                re_video::VideoCodec::ImageSequence(media_type),
                &report,
            ) else {
                continue;
            };
            instances.extend(lens_image(ctx, query, transforms, entity, texture, &report));
        }
        draw(ctx, &instances, output)
    }
}
