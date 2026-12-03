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

mod camera;
pub mod contract;
mod image3d;
pub mod segment;
mod surface;
mod visualizers;

pub const EXTENSION: Extension = Extension {
    name: "lens",
    device_needs: None,
    // Stock gives a camera's axes half its image-plane distance only for its own frustum visualizer; ours too.
    replaces_fallbacks: &[("3D", "TransformAxes3D:axis_length")],
    register,
};

/// The lens of a 2D view's camera: for the renderer (3D content drawn into the view goes through it on the GPU), and
/// on the CPU for the view's labels and hover marker.
fn view_lens(
    ctx: &re_viewer::external::re_viewer_context::ViewContext<'_>,
    query: &re_viewer::external::re_chunk_store::LatestAtQuery,
    frame: re_sdk_types::TransformFrameIdHash,
    origin: &re_viewer::external::re_log_types::EntityPath,
) -> Option<re_viewer::external::re_view_spatial::ViewLens> {
    let entity = camera::pinhole_entity(ctx, query, frame, origin)?;
    let camera = camera::camera(ctx, query, &entity, None)?.ok()?;
    let [intrinsics, size_model, p0, p1, p2, p3, p4] = camera.lens.gpu(camera.size)?;
    let lens = camera.lens;
    Some(re_viewer::external::re_view_spatial::ViewLens {
        gpu: re_viewer::external::re_renderer::GpuLens {
            intrinsics,
            size_model,
            params: [p0, p1, p2, p3, p4],
        },
        project: std::sync::Arc::new(move |p: glam::DVec3| {
            lens.project(p.to_array()).map(glam::DVec2::from)
        }),
    })
}

fn register(app: &mut re_viewer::App) -> anyhow::Result<()> {
    re_viewer::external::re_view_spatial::set_lens_provider(view_lens);
    app.extend_view_class(
        re_sdk_types::blueprint::views::Spatial3DView::identifier(),
        |registrator| {
            visualizers::register_axis_length(registrator);
            registrator.register_visualizer::<visualizers::LensFrustum>()?;
            registrator.register_visualizer::<image3d::LensVideoStream>()?;
            registrator.register_visualizer::<image3d::LensEncodedImage>()
        },
    )?;
    Ok(())
}
