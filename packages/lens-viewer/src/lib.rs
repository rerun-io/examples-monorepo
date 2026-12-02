//! Canonical-viewer extension for lens (fisheye) cameras.
//!
//! Reads the simplecv lens contract ([`contract`]) and draws through the lens ([`visualizers`]): `LensPoints3D` puts
//! world `Points3D` and their keypoint connections into a camera's 2D view, `LensFrustum` draws the lens's frustum in
//! 3D. Both sit beside the stock visualizers and draw only for cameras that log a lens.

use canonical_viewer_extension::Extension;
use re_viewer::external::re_sdk_types::{self, View as _};

mod camera;
pub mod contract;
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

fn register(app: &mut re_viewer::App) -> anyhow::Result<()> {
    app.extend_view_class(
        re_sdk_types::blueprint::views::Spatial2DView::identifier(),
        |registrator| registrator.register_visualizer::<visualizers::LensPoints3D>(),
    )?;
    app.extend_view_class(
        re_sdk_types::blueprint::views::Spatial3DView::identifier(),
        |registrator| {
            visualizers::register_axis_length(registrator);
            registrator.register_visualizer::<visualizers::LensFrustum>()
        },
    )?;
    Ok(())
}
