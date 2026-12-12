//! Depth video and lossless class IDs in the canonical viewer's 2D and 3D spatial views.
mod archetype;
mod codes;
mod color_cloud;
mod decoder;
#[cfg(not(target_arch = "wasm32"))]
mod hevc;
mod segmentation_archetype;
mod segmentation_visualizer;
mod stream_cache;
mod visualizer;

use canonical_viewer_extension::Extension;
use re_sdk_types::View as _;
use re_viewer::external::{re_sdk_types, re_viewer_context};

/// Extends both stock spatial views so masks can overlay depth and color images.
pub const EXTENSION: Extension = Extension {
    name: "depth-video",
    device_needs: None,
    replaces_fallbacks: &[],
    register: register_depth_video,
};

fn register_depth_video(app: &mut re_viewer::App) -> anyhow::Result<()> {
    // `color_reference` clouds draw with this crate's renderer; re_renderer only hands out registered renderers.
    app.with_render_ctx_mut(|ctx| {
        ctx.renderers_mut()
            .register::<color_cloud::ColorDepthCloudRenderer>();
    })
    .ok_or_else(|| {
        anyhow::anyhow!("the DepthVideoStream visualizer needs a wgpu render context")
    })?;
    // Before any data arrives: reflection edits do not re-match existing data.
    let (name, reflection) = archetype::reflection();
    app.add_archetype_reflection(name, reflection);
    for mask in segmentation_archetype::Mask::ALL {
        app.add_archetype_reflection(mask.name(), mask.reflection());
    }
    app.component_ui_registry_mut()
        .add_singleline_edit_or_view_for_component(
            archetype::Field::ColorReference.component(),
            visualizer::color_reference_ui,
        );
    for view in [
        re_sdk_types::blueprint::views::Spatial2DView::identifier(),
        re_sdk_types::blueprint::views::Spatial3DView::identifier(),
    ] {
        app.extend_view_class(view, register_visualizer)?;
    }
    Ok(())
}

fn register_visualizer(
    registrator: &mut re_viewer_context::ViewSystemRegistrator<'_>,
) -> Result<(), re_viewer_context::ViewClassRegistryError> {
    registrator.register_visualizer::<visualizer::DepthVideoStreamVisualizer>()?;
    registrator
        .register_visualizer::<segmentation_visualizer::EncodedSegmentationImageVisualizer>()?;
    registrator
        .register_visualizer::<segmentation_visualizer::SegmentationVideoStreamVisualizer>()?;
    segmentation_visualizer::register_fallbacks(registrator);
    visualizer::register_fallbacks(registrator);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use re_viewer::external::{parking_lot, re_view_spatial};
    use re_viewer_context::{IdentifiedViewSystem as _, ViewClass as _, ViewClassRegistry};
    use std::sync::Arc;

    /// Missing registration in either view hides masks on pinhole image planes or in 2D.
    #[test]
    fn both_spatial_views_get_the_visualizer() {
        let mut registry = ViewClassRegistry::default();
        let reflection = Arc::new(parking_lot::RwLock::new(
            re_sdk_types::reflection::reflection().clone(),
        ));
        let options = Default::default();
        let mut fallbacks = Default::default();
        registry
            .add_class::<re_view_spatial::SpatialView2D>(&reflection, &options, &mut fallbacks)
            .unwrap();
        registry
            .add_class::<re_view_spatial::SpatialView3D>(&reflection, &options, &mut fallbacks)
            .unwrap();
        for view in [
            re_view_spatial::SpatialView2D::identifier(),
            re_view_spatial::SpatialView3D::identifier(),
        ] {
            registry
                .extend_class(
                    view,
                    &reflection,
                    &options,
                    &mut fallbacks,
                    register_visualizer,
                )
                .unwrap();
            let visualizers = registry.new_visualizer_collection(view);
            let ids: Vec<_> = visualizers
                .iter_with_identifiers()
                .map(|(id, _)| id)
                .collect();
            assert!(ids.contains(&visualizer::DepthVideoStreamVisualizer::identifier()));
            assert!(ids.contains(&"EncodedSegmentationImage".into()));
            assert!(ids.contains(&"SegmentationVideoStream".into()));
            assert!(
                ids.contains(&"DepthImage".into()),
                "the stock depth visualizer remains"
            );
        }
    }
}
