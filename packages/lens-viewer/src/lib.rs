//! Canonical-viewer extension for lens (fisheye) cameras.
//!
//! Reads the simplecv lens contract ([`contract`]) and draws through the lens.
//!
//! - In a lens camera's 2D view, every stock 3D visualizer draws through the lens: the extension gives the view its
//!   lens ([`view_lens`]) and the renderer moves points, lines and meshes there on the GPU.
//! - In 3D, `LensFrustum` draws the lens's frustum, and `LensVideoStream` / `LensEncodedImage` put the camera's image
//!   on the lens's ray surface. They draw only for cameras that log a lens, beside the stock visualizers.

use canonical_viewer_extension::Extension;
use re_viewer::external::re_sdk_types::{self, View as _};
use re_viewer::external::re_view_spatial::ViewLens;

#[cfg(test)]
#[path = "../tests/common/calibrations.rs"]
mod calibrations;
mod camera;
pub mod contract;
mod image3d;
pub mod line_cuts;
mod surface;
mod visualizers;

pub const EXTENSION: Extension = Extension {
    name: "lens",
    device_needs: None,
    replaces_fallbacks: &[],
    register,
};

/// The lens of a 2D view's camera: for the renderer (3D content drawn into the view goes through it on the GPU), and
/// on the CPU for the view's labels and hover marker.
///
/// Rerun asks for it from the view's UI and from each 3D visualizer that draws into the view, so the answer is
/// computed once per frame for each view frame, origin and query time ([`ViewLensCache`]).
fn view_lens(
    ctx: &re_viewer::external::re_viewer_context::ViewContext<'_>,
    query: &re_viewer::external::re_chunk_store::LatestAtQuery,
    frame: re_sdk_types::TransformFrameIdHash,
    origin: &re_viewer::external::re_log_types::EntityPath,
) -> Option<ViewLens> {
    let key = (frame, origin.hash(), query.clone());
    let store = &ctx.viewer_ctx.store_context;
    if let Some(Some(lens)) =
        store.memoizer_read(|cache: &ViewLensCache| cache.0.get(&key).cloned())
    {
        return lens;
    }
    let lens = compute_view_lens(ctx, query, frame, origin);
    store.memoizer(|cache: &mut ViewLensCache| cache.0.insert(key, lens.clone()));
    lens
}

/// Whether the camera whose `Pinhole` defines `frame` logs a lens this extension draws in 3D. Stock's frustum and flat
/// image then step aside where `LensFrustum` or a lens image visualizer runs on the same entity, and stock's 2D shapes
/// leave the camera unless the blueprint picks them; a camera whose lens data is broken stays stock's.
fn is_lens_camera(
    ctx: &re_viewer::external::re_viewer_context::ViewContext<'_>,
    query: &re_viewer::external::re_chunk_store::LatestAtQuery,
    frame: re_sdk_types::TransformFrameIdHash,
    near: &re_viewer::external::re_log_types::EntityPath,
) -> bool {
    camera::pinhole_entity(ctx, query, frame, near)
        .and_then(|entity| camera::camera(ctx, query, &entity))
        .is_some_and(|camera| camera.is_ok())
}

fn compute_view_lens(
    ctx: &re_viewer::external::re_viewer_context::ViewContext<'_>,
    query: &re_viewer::external::re_chunk_store::LatestAtQuery,
    frame: re_sdk_types::TransformFrameIdHash,
    origin: &re_viewer::external::re_log_types::EntityPath,
) -> Option<ViewLens> {
    let entity = camera::pinhole_entity(ctx, query, frame, origin)?;
    let camera = match camera::camera(ctx, query, &entity)? {
        Ok(camera) => camera,
        Err(err) => {
            // The view then draws as a plain pinhole; say why, once.
            re_viewer::external::re_log::warn_once!("lens-viewer: {err}");
            return None;
        }
    };
    let [intrinsics, size_model, p0, p1, p2, p3, p4] = camera.lens.gpu(camera.size)?;
    let lens = camera.lens;
    Some(ViewLens {
        gpu: re_viewer::external::re_renderer::GpuLens {
            intrinsics,
            size_model,
            params: [p0, p1, p2, p3, p4],
        },
        project: std::sync::Arc::new(move |p: glam::DVec3| {
            lens.project(p.to_array()).map(glam::DVec2::from)
        }),
        lines: std::sync::Arc::new(line_cuts::LensSubdivision::for_lens(
            glam::vec2(intrinsics[2], intrinsics[3]),
            intrinsics[0],
            intrinsics[1],
            // p4.w: the logged field limit in radians, -1 when there is none.
            (p4[3] > 0.0).then_some(p4[3]),
        )),
    })
}

/// Each 2D view's lens this frame, by view frame, origin and query: cleared every frame and on every store change.
#[derive(Default)]
struct ViewLensCache(
    std::collections::HashMap<
        (
            re_sdk_types::TransformFrameIdHash,
            re_viewer::external::re_log_types::EntityPathHash,
            re_viewer::external::re_chunk_store::LatestAtQuery,
        ),
        Option<ViewLens>,
    >,
);

impl re_viewer::external::re_viewer_context::Cache for ViewLensCache {
    fn name(&self) -> &'static str {
        "LensViewLensCache"
    }

    fn begin_frame(&mut self) {
        self.0.clear();
    }

    fn purge_memory(&mut self) {
        self.0.clear();
    }

    fn on_store_events(
        &mut self,
        _events: &[&re_viewer::external::re_chunk_store::ChunkStoreEvent],
        _entity_db: &re_viewer::external::re_entity_db::EntityDb,
    ) {
        self.0.clear();
    }
}

impl re_byte_size::MemUsageTreeCapture for ViewLensCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        re_byte_size::MemUsageTree::Bytes((self.0.len() * size_of::<ViewLens>()) as u64)
    }
}

fn register(app: &mut re_viewer::App) -> anyhow::Result<()> {
    re_viewer::external::re_view_spatial::set_lens_provider(view_lens);
    re_viewer::external::re_view_spatial::set_lens_camera_test(is_lens_camera);
    // Stock gives a camera's axes half its image-plane distance only when it draws the camera; LensFrustum's too.
    re_viewer::external::re_view_spatial::set_extra_camera_visualizers(vec![
        <visualizers::LensFrustum as re_viewer::external::re_viewer_context::IdentifiedViewSystem>::identifier(),
    ]);
    // Stock's flat video and image step aside where one of these draws the same entity on the lens surface.
    re_viewer::external::re_view_spatial::set_lens_image_visualizers(vec![
        <image3d::LensVideoStream as re_viewer::external::re_viewer_context::IdentifiedViewSystem>::identifier(),
        <image3d::LensEncodedImage as re_viewer::external::re_viewer_context::IdentifiedViewSystem>::identifier(),
    ]);
    app.extend_view_class(
        re_sdk_types::blueprint::views::Spatial3DView::identifier(),
        |registrator| {
            registrator.register_visualizer::<visualizers::LensFrustum>()?;
            registrator.register_visualizer::<image3d::LensVideoStream>()?;
            registrator.register_visualizer::<image3d::LensEncodedImage>()
        },
    )?;
    Ok(())
}
