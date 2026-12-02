//! Canonical-viewer extension for lens (fisheye) cameras.
//!
//! Reads the simplecv lens contract ([`contract`]) and draws through the lens ([`visualizers`]): `LensPoints3D` puts
//! world `Points3D` and their keypoint connections into a camera's 2D view, `LensMesh3D` puts world `Mesh3D` there, `LensFrustum` draws the lens's frustum in
//! 3D, and `LensVideoStream` / `LensEncodedImage` put the camera's image in 3D on the lens's ray surface. All sit
//! beside the stock visualizers and draw only for cameras that log a lens.

use canonical_viewer_extension::Extension;
use re_viewer::external::re_sdk_types::{self, View as _};

mod camera;
pub mod contract;
mod image3d;
mod mesh2d;
pub mod segment;
mod surface;
mod visualizers;

pub const EXTENSION: Extension = Extension {
    name: "lens",
    device_needs: None,
    replaces_fallbacks: &[],
    register,
};

fn register(app: &mut re_viewer::App) -> anyhow::Result<()> {
    app.extend_view_class(
        re_sdk_types::blueprint::views::Spatial2DView::identifier(),
        |registrator| {
            registrator.register_visualizer::<visualizers::LensPoints3D>()?;
            registrator.register_visualizer::<mesh2d::LensMesh3D>()
        },
    )?;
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
