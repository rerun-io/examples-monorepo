//! Depth video and lossless class IDs in the canonical viewer's 2D and 3D spatial views.
mod archetype;
mod codes;
mod color_cloud;
mod decoder;
#[cfg(not(target_arch = "wasm32"))]
mod hevc;
mod stream_cache;
mod visualizer;

use anyhow::Context as _;
use canonical_viewer_extension::Extension;
use re_sdk_types::View as _;
use re_sdk_types::blueprint::views::{Spatial2DView, Spatial3DView};
use re_viewer::external::{re_sdk_types, re_viewer_context};

/// Extends both stock spatial views so masks can overlay depth and color images.
pub const EXTENSION: Extension = Extension {
    name: "depth-video",
    device_needs: None,
    replaces_fallbacks: &[],
    register: register_depth_video,
};

fn register_depth_video(app: &mut re_viewer::App) -> anyhow::Result<()> {
    app.with_render_ctx_mut(|c| {
        c.renderers_mut()
            .register::<color_cloud::ColorDepthCloudRenderer>();
    })
    .context("the DepthVideoStream visualizer needs a wgpu render context")?;
    let (name, refl) = archetype::reflection();
    app.add_archetype_reflection(name, refl);
    app.add_archetype_reflection(archetype::Mask::name(), archetype::Mask::reflection());
    app.component_ui_registry_mut()
        .add_singleline_edit_or_view_for_component(
            archetype::Field::ColorReference.component(),
            visualizer::color_reference_ui,
        );
    for view in [Spatial2DView::identifier(), Spatial3DView::identifier()] {
        app.extend_view_class(view, register_visualizer)?;
    }
    Ok(())
}

fn register_visualizer(
    reg: &mut re_viewer_context::ViewSystemRegistrator<'_>,
) -> Result<(), re_viewer_context::ViewClassRegistryError> {
    reg.register_visualizer::<visualizer::DepthVideoStreamVisualizer>()?;
    reg.register_visualizer::<visualizer::PngMaskVisualizer>()?;
    visualizer::register_fallbacks(reg);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use re_view_spatial::{SpatialView2D, SpatialView3D};
    use re_viewer::external::{parking_lot, re_view_spatial};
    use re_viewer_context::{ViewClass as _, ViewClassRegistry};
    use std::sync::Arc;

    #[test]
    fn both_spatial_views_get_the_visualizer() {
        let mut reg = ViewClassRegistry::default();
        let refl = Arc::new(parking_lot::RwLock::new(
            re_sdk_types::reflection::reflection().clone(),
        ));
        let (opts, mut fb) = (Default::default(), Default::default());
        reg.add_class::<SpatialView2D>(&refl, &opts, &mut fb)
            .unwrap();
        reg.add_class::<SpatialView3D>(&refl, &opts, &mut fb)
            .unwrap();
        for view in [SpatialView2D::identifier(), SpatialView3D::identifier()] {
            reg.extend_class(view, &refl, &opts, &mut fb, register_visualizer)
                .unwrap();
            let ids: Vec<_> = reg
                .new_visualizer_collection(view)
                .iter_with_identifiers()
                .map(|(id, _)| id.as_str())
                .collect();
            for expected in ["DepthImage", "DepthVideoStream", "EncodedSegmentationImage"] {
                assert!(
                    ids.contains(&expected),
                    "{view}: missing {expected} in {ids:?}"
                );
            }
        }
    }
}
