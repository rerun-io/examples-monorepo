//! A lens camera's image in 3D views, on the lens's image surface: `LensVideoStream` and `LensEncodedImage`.
//!
//! Stock Rerun shows a camera's image in 3D as a flat rectangle at the pinhole's image plane. Through a lens each pixel
//! looks along its own ray, so here the image is the lens's image surface ([`crate::surface`]), scaled to the pinhole's
//! `image_plane_distance` and textured with the frame. Seen from the camera's own position, every pixel covers the 3D
//! points it shows.
//!
//! The surface and its GPU mesh are built once per calibration, image size and texture (the video player updates its
//! texture in place); each frame only finds them and places them. Frames come from the same video player as the stock
//! visualizers: a `VideoStream`, or an `EncodedImage` decoded as a one-frame image sequence (as stock Rerun 0.44
//! decodes it). Until a frame is shown, and when the player fails, the surface is drawn grey.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{DAffine3, DVec3, Vec2, Vec3};
use re_renderer::mesh::{CpuMesh, GpuMesh, Material};
use re_renderer::renderer::{GpuMeshInstance, MeshDrawData};
use re_renderer::resource_managers::GpuTexture2D;
use re_renderer::{
    PickingLayerId, PickingLayerInstanceId, PickingLayerObjectId, Rgba, Rgba32Unmul,
};
use re_sdk_types::archetypes::{EncodedImage, Pinhole, VideoStream};
use re_sdk_types::components::{Blob, ImagePlaneDistance, MediaType, VideoCodec, VideoSample};
use re_sdk_types::{ComponentIdentifier, FromArrow as _, View as _};
use re_video::player::{InsufficientSampleDataError, VideoPlaybackIssueSeverity, VideoPlayerError};
use re_view_spatial::{SpatialViewState, SpatialViewVisualizerData, TransformTreeContext};
use re_viewer::external::{
    re_chunk_store::LatestAtQuery, re_log_types::EntityPath, re_renderer, re_sdk_types,
    re_view_spatial, re_viewer_context,
};
use re_viewer_context::{
    IdentifiedViewSystem, VideoStoreSource, VideoStreamCache, ViewContext, ViewContextCollection,
    ViewQuery, ViewSystemExecutionError, ViewSystemIdentifier, ViewerReportSeverity,
    VisualizerExecutionOutput, VisualizerQueryInfo, VisualizerSystem, typed_fallback_for,
    video_stream_time_from_query,
};

use re_viewer::external::re_view::DataResultQuery as _;

use crate::camera;
use crate::surface::{Surface, SurfaceCache};

/// The surface's colour while no frame is shown.
const PLACEHOLDER: Rgba = Rgba::from_rgb(0.35, 0.35, 0.35);
/// The tint of a frame far behind the requested time (a long seek), as stock video dims under its loading indicator.
const FAR_BEHIND: Rgba = Rgba::from_rgb(0.5, 0.5, 0.5);

/// How the surface is drawn.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Look {
    Frame,
    FarBehind,
    Placeholder,
}

/// What the video player's answer means for this frame.
#[derive(Debug, PartialEq, Eq)]
enum FrameState {
    /// Draw the decoded texture; `stale` while an older frame stands in for the requested one, `far` when it is so far
    /// behind (a long seek) that it is shown dimmed, as the stock video shows a loading indicator over it.
    Ready { stale: bool, far: bool },
    /// Draw the placeholder; `poll` while the decoder or the data may still deliver this frame.
    Waiting { poll: bool },
    /// Draw the placeholder and report `message`; `poll` when the decoder may recover by itself.
    Failed { message: String, poll: bool },
}

/// The frame state from the player's error and frame: an error decides first (its severity and retry policy), then
/// whether a texture came back. `has_sample`: the entity has a sample at or before the cursor, so "no key frame before
/// the cursor" means its samples do not decode, not that the cursor is before the first frame.
/// What the player handed back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decoded {
    /// No texture yet.
    Nothing,
    /// A texture; `stale` while an older frame stands in for the requested one, `far` when it is far behind.
    Texture { stale: bool, far: bool },
}

fn frame_state(error: Option<&VideoPlayerError>, decoded: Decoded, has_sample: bool) -> FrameState {
    if let Some(error) = error {
        return match error.severity() {
            VideoPlaybackIssueSeverity::Error => FrameState::Failed {
                message: error.to_string(),
                poll: error.should_request_more_frames(),
            },
            // Sample data still streaming in.
            VideoPlaybackIssueSeverity::Loading => FrameState::Waiting { poll: true },
            VideoPlaybackIssueSeverity::Informational => match error {
                // No sample at this time (the cursor before the first frame, a negative timestamp): nothing will come.
                VideoPlayerError::InsufficientSampleData(
                    InsufficientSampleDataError::NoKeyFramesPriorToRequestedTimestamp
                    | InsufficientSampleDataError::NoSamplesPriorToRequestedTimestamp,
                )
                | VideoPlayerError::NegativeTimestamp
                    if !has_sample =>
                {
                    FrameState::Waiting { poll: false }
                }
                // The samples there cannot be played (none decodable, gaps, disorder): say so.
                _ => FrameState::Failed {
                    message: error.to_string(),
                    poll: false,
                },
            },
        };
    }
    match decoded {
        Decoded::Texture { stale, far } => FrameState::Ready { stale, far },
        // Decoding, first frame not out yet.
        Decoded::Nothing => FrameState::Waiting { poll: true },
    }
}

/// The decoded frame of `entity` at the time cursor, and what to do about it.
fn frame_texture(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    entity: &EntityPath,
    sample: ComponentIdentifier,
    codec: re_video::VideoCodec,
) -> (Option<GpuTexture2D>, FrameState) {
    re_tracing::profile_function!();
    let latest_at = query.latest_at_query();
    // A latest-at query on the sample component gives the cache something to hook onto, as in the stock visualizers.
    let has_sample = ctx
        .recording()
        .latest_at(&latest_at, entity, [sample])
        .component_batch_raw(sample)
        .is_some();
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
            let message = err.to_string();
            return (
                None,
                FrameState::Failed {
                    message,
                    poll: false,
                },
            );
        }
    };
    let frame = {
        let video = video.read();
        let player = video_player_id_at_cursor(entity, sample);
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
    let stale = frame
        .output
        .as_ref()
        .is_some_and(|f| f.decoder_delay_state.should_request_more_frames());
    let far = frame
        .output
        .as_ref()
        .is_some_and(|f| f.show_loading_indicator);
    let texture = frame.output.and_then(|f| f.texture);
    let decoded = if texture.is_some() {
        Decoded::Texture { stale, far }
    } else {
        Decoded::Nothing
    };
    let state = frame_state(frame.error.as_ref(), decoded, has_sample);
    (texture, state)
}

/// The stock video visualizer's player id for `entity`'s video at the time cursor, so both share one decoder.
///
/// A copy of stock's private recipe (`re_view_spatial` `visualizers/video/mod.rs`: `video_stream_id` with
/// `AT_TIME_CURSOR_SALT`); if it drifts, each lens video gets a second decoder. TODO: call
/// `re_view_spatial::video_player_id_at_cursor` once the spatial export patch adds it.
fn video_player_id_at_cursor(
    entity: &EntityPath,
    sample: ComponentIdentifier,
) -> re_video::player::VideoPlayerStreamId {
    const AT_TIME_CURSOR_SALT: u64 = 0x12356;
    re_video::player::VideoPlayerStreamId(
        re_viewer::external::re_log_types::hash::Hash64::hash((
            entity.hash(),
            sample,
            AT_TIME_CURSOR_SALT,
        ))
        .hash64(),
    )
}

/// Whether a mesh texture can show `format`: the stock mesh material samples a filterable float texture.
fn mesh_can_sample(format: re_renderer::external::wgpu::TextureFormat) -> bool {
    matches!(
        format.sample_type(None, None),
        Some(re_renderer::external::wgpu::TextureSampleType::Float { filterable: true })
    )
}

/// GPU meshes of surfaces by lens, image size and texture: rebuilt only when the decoder hands over another texture.
#[derive(Default)]
struct MeshCache {
    meshes: HashMap<MeshKey, (Arc<GpuMesh>, u64)>,
    frame: u64,
}

/// Lens key, image size bits, the texture (`None`: the placeholder) and how it is drawn.
type MeshKey = (u64, [u64; 2], Option<re_renderer::GpuTextureHandle>, Look);

impl MeshCache {
    fn get(
        &mut self,
        key: MeshKey,
        build: impl FnOnce() -> Result<GpuMesh, String>,
    ) -> Result<Arc<GpuMesh>, String> {
        let frame = self.frame;
        if let Some((mesh, used)) = self.meshes.get_mut(&key) {
            *used = frame;
            return Ok(mesh.clone());
        }
        let mesh = Arc::new(build()?);
        self.meshes.insert(key, (mesh.clone(), frame));
        Ok(mesh)
    }
}

impl re_viewer_context::Cache for MeshCache {
    fn name(&self) -> &'static str {
        "LensImageMeshCache"
    }

    fn begin_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        // A texture handle that was not drawn last frame is gone (the player made a new one), and so is its mesh.
        self.meshes.retain(|_, (_, used)| frame - *used <= 1);
    }

    fn purge_memory(&mut self) {
        self.meshes.clear();
    }

    /// The meshes' GPU buffers, as stock `SolidCache` reports its meshes.
    fn vram_usage(&self) -> re_byte_size::MemUsageTree {
        re_byte_size::MemUsageTree::Bytes(
            self.meshes
                .values()
                .map(|(mesh, _)| mesh.gpu_byte_size())
                .sum(),
        )
    }
}

impl re_byte_size::MemUsageTreeCapture for MeshCache {
    /// Host memory: the map's entries (the meshes themselves live on the GPU, see `vram_usage`).
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        re_byte_size::MemUsageTree::Bytes(
            (self.meshes.len() * size_of::<(MeshKey, (Arc<GpuMesh>, u64))>()) as u64,
        )
    }
}

/// The surface as a CPU mesh: unit rays, the frame as its texture (or white, tinted grey, for the placeholder).
fn cpu_mesh(
    entity: &EntityPath,
    surface: &Surface,
    size: [f64; 2],
    texture: GpuTexture2D,
    look: Look,
) -> CpuMesh {
    re_tracing::profile_function!();
    let num_indices = (surface.triangles.len() * 3) as u32;
    CpuMesh {
        label: format!("{entity} lens image").into(),
        triangle_indices: surface.triangles.clone(),
        bbox: surface.bbox,
        vertex_colors: vec![Rgba32Unmul::WHITE; surface.rays.len()],
        // Zero normals: unshaded, the frame's own colours.
        vertex_normals: vec![Vec3::ZERO; surface.rays.len()],
        // Flat for a narrow lens, on the sphere for a wide one: the same surface the frustum draws.
        vertex_positions: (0..surface.rays.len() as u32)
            .map(|v| surface.point(v))
            .collect(),
        vertex_texcoords: surface
            .pixels
            .iter()
            .map(|p| Vec2::new((p.x / size[0]) as f32, (p.y / size[1]) as f32))
            .collect(),
        materials: smallvec::smallvec![Material {
            label: format!("{entity} frame").into(),
            index_range: re_video::Span::from_start_len(0, num_indices),
            albedo: texture,
            albedo_factor: match look {
                Look::Frame => Rgba::WHITE,
                Look::FarBehind => FAR_BEHIND,
                Look::Placeholder => PLACEHOLDER,
            },
        }],
    }
}

/// Whether a world-space box lies entirely outside last frame's eye frustum (one frame behind, so with a margin): its
/// frame need not be decoded. Without an eye (first frame, orthographic) nothing is skipped.
fn off_screen(ctx: &ViewContext<'_>, corners: &[DVec3; 8]) -> bool {
    let Some(state) = ctx.view_state.as_any().downcast_ref::<SpatialViewState>() else {
        return false;
    };
    let Some(eye) = &state.state_3d.eye_state.last_eye else {
        return false;
    };
    let Some(fov_y) = eye.fov_y else { return false };
    let world_from_view = eye.world_from_rub_view;
    let rotation = world_from_view.rotation().as_dquat();
    // The vertical half angle widened by a quarter (stock `ExtendedEyeFrustum`). The view's aspect ratio is not known
    // here, so nothing is rejected sideways.
    let half_y = (0.5 * f64::from(fov_y) * 1.25).min(std::f64::consts::FRAC_PI_2);
    outside_frustum(
        world_from_view.translation().as_dvec3(),
        (rotation * DVec3::Y, rotation * -DVec3::Z),
        half_y,
        corners,
    )
}

/// Whether every corner lies behind the eye, or every corner lies above (or below) the frustum with vertical half
/// angle `half_y`.
fn outside_frustum(
    origin: DVec3,
    (up, forward): (DVec3, DVec3),
    half_y: f64,
    corners: &[DVec3; 8],
) -> bool {
    let (sy, cy) = half_y.sin_cos();
    // Inward plane normals through the eye.
    [forward, up * -cy + forward * sy, up * cy + forward * sy]
        .iter()
        .any(|n| corners.iter().all(|c| (*c - origin).dot(*n) < 0.0))
}

struct LensImage<'a> {
    ctx: &'a ViewContext<'a>,
    query: &'a ViewQuery<'a>,
    transforms: &'a TransformTreeContext,
    output: VisualizerExecutionOutput,
    instances: Vec<GpuMeshInstance>,
    /// Each drawn image's 3D bounds: the view frames them and a double-click focuses on them.
    bounds: SpatialViewVisualizerData,
}

impl LensImage<'_> {
    /// Draw `entity`'s frame on its lens camera's surface; `decode` is called only for an on-screen lens camera.
    fn draw(
        &mut self,
        data: &re_viewer_context::DataResult,
        instruction: &re_viewer_context::VisualizerInstruction,
        decode: impl FnOnce() -> (Option<GpuTexture2D>, FrameState),
    ) {
        re_tracing::profile_function!();
        let (ctx, entity) = (self.ctx, &data.entity_path);
        let output = &self.output;
        let report = |message: String| {
            output.report_unspecified_source(instruction.id, ViewerReportSeverity::Error, message);
        };
        let latest_at: LatestAtQuery = self.query.latest_at_query();
        let Some(Ok(info)) = self.transforms.target_from_entity_path(entity.hash()) else {
            return;
        };
        let frame = info.tree_root();
        let Some(world_from_cam) = self.transforms.target_from_pinhole_root(frame) else {
            return;
        };
        // Not under a lens camera: the stock visualizer's business, and no decoding.
        let camera = match camera::pinhole_entity(ctx, &latest_at, frame, entity)
            .and_then(|pinhole| camera::camera(ctx, &latest_at, &pinhole).map(|c| (pinhole, c)))
        {
            None => return,
            Some((_, Err(err))) => return report(err),
            Some((pinhole, Ok(camera))) => (pinhole, camera),
        };
        let (pinhole, camera) = camera;
        // The image must be the camera's whole sensor: one moved or cropped inside the pinhole's 2D space is not drawn.
        let image_frame = self.transforms.transform_frame_id_for(entity.hash());
        if image_frame != frame {
            let shifted = self
                .transforms
                .transform_forest()
                .root_from_frame(image_frame)
                .is_none_or(|t| !t.target_from_source.abs_diff_eq(DAffine3::IDENTITY, 1e-9));
            if shifted {
                return report(format!(
                    "{entity}: an image transformed inside the pinhole's 2D space is not drawn on the lens surface"
                ));
            }
        }
        // The distance the frustum of this camera is drawn at, where the view holds one (its blueprint overrides
        // included); else an override on this image's instruction, the camera's logged value, the stock fallback.
        let distance_id = Pinhole::descriptor_image_plane_distance().component;
        let frustum = self
            .query
            .iter_visualizer_instruction_for(crate::visualizers::LensFrustum::identifier())
            .find(|(frustum, _)| frustum.entity_path == pinhole)
            .map(|(frustum, frustum_instruction)| {
                frustum
                    .latest_at_with_blueprint_resolved_data_for_component(
                        ctx,
                        &latest_at,
                        distance_id,
                        Some(frustum_instruction),
                    )
                    .get_mono_with_fallback::<ImagePlaneDistance>(distance_id)
            });
        let distance = frustum
            .or_else(|| {
                data.latest_at_with_blueprint_resolved_data_for_component(
                    ctx,
                    &latest_at,
                    distance_id,
                    Some(instruction),
                )
                .get_mono::<ImagePlaneDistance>(distance_id)
            })
            .or_else(|| {
                let logged = ctx
                    .recording()
                    .latest_at(&latest_at, &pinhole, [distance_id])
                    .component_batch_raw(distance_id)?;
                ImagePlaneDistance::from_arrow(&logged)
                    .ok()?
                    .first()
                    .copied()
            })
            .unwrap_or_else(|| {
                let query_ctx = ctx.query_context(data, latest_at.clone(), instruction.id);
                typed_fallback_for(&query_ctx, distance_id)
            });
        let distance = f64::from(f32::from(distance));
        let world_from_rdf = world_from_cam
            * DAffine3::from_mat3(camera.rdf_from_cam.transpose())
            * DAffine3::from_scale(DVec3::splat(distance));
        // With a logged resolution the surface is known before decoding: report its bounds, and skip decoding while
        // last frame's eye does not see its box. Without one, the image's extent is known only once a frame decodes,
        // so nothing is skipped.
        let surface = if camera.size_logged {
            if let Err(err) = crate::surface::check_size(camera.size) {
                return report(format!("{entity}: {err}"));
            }
            let surface = ctx
                .viewer_ctx
                .store_context
                .memoizer(|cache: &mut SurfaceCache| cache.get(&camera.lens, camera.size));
            if surface.triangles.is_empty() {
                return;
            }
            self.bounds.add_bounding_box_3d(
                entity.hash(),
                surface.bbox,
                world_from_rdf.as_affine3a(),
            );
            let corners = surface
                .bbox
                .corners()
                .map(|c| world_from_rdf.transform_point3(c.as_dvec3()));
            if off_screen(ctx, &corners) {
                return;
            }
            Some(surface)
        } else {
            None
        };

        let (texture, state) = decode();
        // The decoder's state is settled first: an image without a logged resolution has no extent until a frame decodes.
        match &state {
            FrameState::Ready { stale: true, .. }
            | FrameState::Waiting { poll: true }
            | FrameState::Failed { poll: true, .. } => ctx.egui_ctx().request_repaint(),
            _ => {}
        }
        if let FrameState::Failed { message, .. } = &state {
            report(format!("{entity}: {message}"));
        }
        // Without a logged resolution, the decoded image's size is the camera's.
        let size = match &texture {
            _ if camera.size_logged => camera.size,
            Some(texture) => texture.width_height().map(f64::from),
            None => return,
        };
        if let Err(err) = crate::surface::check_size(size) {
            return report(format!("{entity}: {err}"));
        }
        let surface = if let Some(surface) = surface {
            surface
        } else {
            let surface = ctx
                .viewer_ctx
                .store_context
                .memoizer(|cache: &mut SurfaceCache| cache.get(&camera.lens, size));
            if surface.triangles.is_empty() {
                return;
            }
            self.bounds.add_bounding_box_3d(
                entity.hash(),
                surface.bbox,
                world_from_rdf.as_affine3a(),
            );
            surface
        };
        let (texture, look) = match (texture, state) {
            (Some(texture), FrameState::Ready { far, .. }) => {
                if mesh_can_sample(texture.format()) {
                    (
                        Some(texture),
                        if far { Look::FarBehind } else { Look::Frame },
                    )
                } else {
                    report(format!(
                        "{entity}: frame format {:?} cannot be drawn on the lens surface; log 8-bit or float images",
                        texture.format()
                    ));
                    (None, Look::Placeholder)
                }
            }
            _ => (None, Look::Placeholder),
        };
        let render_ctx = ctx.viewer_ctx.render_ctx();
        let texture = texture.unwrap_or_else(|| {
            render_ctx
                .texture_manager_2d
                .white_texture_unorm_handle()
                .clone()
        });
        let key: MeshKey = (
            camera.lens.key(),
            size.map(f64::to_bits),
            (look != Look::Placeholder).then(|| texture.handle()),
            look,
        );
        let mesh = ctx
            .viewer_ctx
            .store_context
            .memoizer(|cache: &mut MeshCache| {
                cache.get(key, || {
                    GpuMesh::new(render_ctx, &cpu_mesh(entity, &surface, size, texture, look))
                        .map_err(|err| format!("lens image mesh: {err}"))
                })
            });
        let mesh = match mesh {
            Ok(mesh) => mesh,
            Err(err) => return report(err),
        };
        let mut instance = GpuMeshInstance::new(mesh);
        instance.world_from_mesh = world_from_rdf.as_affine3a();
        instance.picking_layer_id = PickingLayerId {
            object: PickingLayerObjectId(entity.hash64()),
            instance: PickingLayerInstanceId(0),
        };
        instance.outline_mask_ids = self
            .query
            .highlights
            .entity_outline_mask(entity.hash())
            .overall;
        instance.cull_mode = None;
        self.instances.push(instance);
    }

    fn finish(self) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        let output = self.output.with_visualizer_data(self.bounds);
        if self.instances.is_empty() {
            return Ok(output);
        }
        let draw_data = MeshDrawData::new(self.ctx.viewer_ctx.render_ctx(), &self.instances)
            .map_err(|err| ViewSystemExecutionError::DrawDataCreationError(Arc::new(err)))?;
        Ok(output.with_draw_data([draw_data.into()]))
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
        re_tracing::profile_function!();
        let output = VisualizerExecutionOutput::default();
        let transforms = systems.get::<TransformTreeContext>(&output)?;
        let latest_at = query.latest_at_query();
        let (sample, codec) = (
            VideoStream::descriptor_sample().component,
            VideoStream::descriptor_codec().component,
        );
        let mut images = LensImage {
            ctx,
            query,
            transforms,
            output,
            instances: Vec::new(),
            bounds: SpatialViewVisualizerData::default(),
        };
        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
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
            images.draw(data, instruction, || {
                frame_texture(ctx, query, entity, sample, codec.into())
            });
        }
        images.finish()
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
        re_tracing::profile_function!();
        let output = VisualizerExecutionOutput::default();
        let transforms = systems.get::<TransformTreeContext>(&output)?;
        let latest_at = query.latest_at_query();
        let (blob, media) = (
            EncodedImage::descriptor_blob().component,
            EncodedImage::descriptor_media_type().component,
        );
        let mut images = LensImage {
            ctx,
            query,
            transforms,
            output,
            instances: Vec::new(),
            bounds: SpatialViewVisualizerData::default(),
        };
        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let entity = &data.entity_path;
            let media_type = ctx
                .recording()
                .latest_at(&latest_at, entity, [media])
                .component_batch_raw(media)
                .and_then(|array| MediaType::from_arrow(&array).ok())
                .and_then(|types| types.into_iter().next())
                .map(|media_type| media_type.to_string());
            images.draw(data, instruction, || {
                frame_texture(
                    ctx,
                    query,
                    entity,
                    blob,
                    re_video::VideoCodec::ImageSequence(media_type),
                )
            });
        }
        images.finish()
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;
    use re_video::player::{
        InsufficientSampleDataError, UnloadedSampleDataError, VideoPlayerError,
    };

    use super::{Decoded, FrameState, frame_state, outside_frustum};
    use crate::contract::Lens;
    use crate::surface::build;

    #[test]
    fn a_frame_is_drawn_once_decoded_and_polled_while_stale() {
        assert_eq!(
            frame_state(
                None,
                Decoded::Texture {
                    stale: false,
                    far: false
                },
                true
            ),
            FrameState::Ready {
                stale: false,
                far: false
            }
        );
        assert_eq!(
            frame_state(
                None,
                Decoded::Texture {
                    stale: true,
                    far: true
                },
                true
            ),
            FrameState::Ready {
                stale: true,
                far: true
            }
        );
    }

    #[test]
    fn a_frame_still_decoding_or_loading_is_polled() {
        assert_eq!(
            frame_state(None, Decoded::Nothing, true),
            FrameState::Waiting { poll: true }
        );
        assert_eq!(
            frame_state(None, Decoded::Nothing, false),
            FrameState::Waiting { poll: true }
        );
        let loading =
            VideoPlayerError::UnloadedSampleData(UnloadedSampleDataError::ExpectedSampleNotLoaded);
        assert_eq!(
            frame_state(Some(&loading), Decoded::Nothing, true),
            FrameState::Waiting { poll: true }
        );
    }

    #[test]
    fn no_sample_at_the_cursor_is_not_polled_forever() {
        // The paused cursor before the first frame: the player returns an output without texture and this error.
        let before_first = VideoPlayerError::InsufficientSampleData(
            InsufficientSampleDataError::NoSamplesPriorToRequestedTimestamp,
        );
        assert_eq!(
            frame_state(Some(&before_first), Decoded::Nothing, false),
            FrameState::Waiting { poll: false }
        );
    }

    #[test]
    fn samples_that_cannot_be_played_are_reported_not_awaited() {
        // A corrupt image sample: the cache finds no key frame in it.
        let corrupt =
            VideoPlayerError::InsufficientSampleData(InsufficientSampleDataError::NoKeyFrames);
        let state = frame_state(Some(&corrupt), Decoded::Nothing, true);
        assert!(
            matches!(state, FrameState::Failed { poll: false, .. }),
            "{state:?}"
        );
    }

    #[test]
    fn no_key_frame_before_a_logged_sample_means_it_does_not_decode() {
        // What the player says for a corrupt image sample: the sample is there, but no key frame came out of it.
        let corrupt = VideoPlayerError::InsufficientSampleData(
            InsufficientSampleDataError::NoKeyFramesPriorToRequestedTimestamp,
        );
        let state = frame_state(Some(&corrupt), Decoded::Nothing, true);
        assert!(
            matches!(state, FrameState::Failed { poll: false, .. }),
            "{state:?}"
        );
        assert_eq!(
            frame_state(Some(&corrupt), Decoded::Nothing, false),
            FrameState::Waiting { poll: false }
        );
    }

    #[test]
    fn a_failed_decode_is_reported_and_not_polled_unless_the_decoder_retries() {
        let state = frame_state(Some(&VideoPlayerError::BadData), Decoded::Nothing, true);
        assert!(
            matches!(state, FrameState::Failed { poll: false, .. }),
            "{state:?}"
        );
    }

    /// The corners of the unit cube around `centre`.
    fn cube(centre: DVec3) -> [DVec3; 8] {
        std::array::from_fn(|i| {
            centre + DVec3::new((i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64) - 0.5
        })
    }

    #[test]
    fn a_box_behind_above_or_below_the_eye_is_off_screen() {
        // Eye at the origin looking along -z, y up, half the vertical field 0.5 rad.
        let axes = (DVec3::Y, -DVec3::Z);
        let off = |centre: DVec3| outside_frustum(DVec3::ZERO, axes, 0.5, &cube(centre));
        assert!(!off(DVec3::new(0.0, 0.0, -5.0)), "ahead");
        assert!(off(DVec3::new(0.0, 0.0, 5.0)), "behind");
        assert!(off(DVec3::new(0.0, 50.0, -5.0)), "above");
        assert!(off(DVec3::new(0.0, -50.0, -5.0)), "below");
        // Far to the side is kept: the view's aspect ratio is not known, so nothing is rejected sideways.
        assert!(!off(DVec3::new(50.0, 0.0, -5.0)), "beside");
        assert!(!off(DVec3::ZERO), "straddling the eye");
    }

    #[test]
    fn an_oblique_view_sees_a_narrow_lens_image_that_the_unit_cube_would_have_hidden() {
        // A planar narrow lens whose image reaches a ray at atan(2) (63.4 degrees, under the 75-degree planar limit):
        // at unit distance its surface holds (2, 0, 1). An eye at (1.1, 0, 1) looking along +x sees that point,
        // while every corner of the unit cube that used to stand in for an image without a logged resolution lies
        // behind the eye. So without a resolution nothing may be culled before decoding.
        let lens = Lens::new([100.0, 100.0, 49.5, 49.5], "brown_conrady", &[0.0; 4]).unwrap();
        let surface = build(&lens, [300.0, 100.0]);
        assert!(surface.planar);
        let (eye, axes) = (DVec3::new(1.1, 0.0, 1.0), (-DVec3::Y, DVec3::X));
        let ray = lens.unproject([250.0, 50.0]).unwrap();
        assert!((ray[0] / ray[2] - 2.0).abs() < 1e-9, "{ray:?}");
        assert!(
            outside_frustum(eye, axes, 0.5, &cube(DVec3::ZERO).map(|c| c * 2.0)),
            "the old unit-cube stand-in is culled"
        );
        let corners = surface.bbox.corners().map(|c| c.as_dvec3());
        assert!(
            !outside_frustum(eye, axes, 0.5, &corners),
            "the real surface is kept: {:?}",
            surface.bbox
        );
    }
}
