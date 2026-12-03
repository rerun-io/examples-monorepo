//! `LensFrustum` (3D views): a lens camera's frustum, and the ray through a pixel hovered in its 2D view.
//!
//! It takes the camera's pose from the stock transform tree, and its pinhole and lens from the one entity that logs
//! them ([`crate::camera`]). Where a camera has no lens it draws nothing, so the stock `Cameras` visualizer stays in
//! charge. (3D content in a lens camera's 2D view needs no visualizer of ours: the renderer draws it through the
//! lens, see `lib.rs`.)

use glam::{DAffine3, DVec2, DVec3, Vec3};
use re_renderer::{Color32, LineDrawableBuilder, PickingLayerObjectId, Size};
use re_sdk_types::archetypes::Pinhole;
use re_sdk_types::components::{Color, ImagePlaneDistance, PinholeProjection, Radius};
use re_view::DataResultQuery as _;
use re_view_spatial::{SpatialViewState, SpatialViewVisualizerData, TransformTreeContext};
use re_viewer::external::{re_renderer, re_sdk_types, re_view, re_view_spatial, re_viewer_context};
use re_viewer_context::{
    IdentifiedViewSystem, ItemContext, ViewContext, ViewContextCollection, ViewQuery,
    ViewSystemExecutionError, ViewSystemIdentifier, ViewerReportSeverity,
    VisualizerExecutionOutput, VisualizerQueryInfo, VisualizerSystem,
};

use crate::camera::{self, Camera};
use crate::surface::SurfaceCache;

/// A camera frustum whose border is the border of the lens's image surface ([`crate::surface`]): the image's edges
/// where the lens sees them, and the lens's own field edge where it does not, at the image-plane distance from the
/// camera (radial, so rays past 90 degrees stay finite).
#[derive(Default)]
pub struct LensFrustum;

impl IdentifiedViewSystem for LensFrustum {
    fn identifier() -> ViewSystemIdentifier {
        "LensFrustum".into()
    }
}

impl VisualizerSystem for LensFrustum {
    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        VisualizerQueryInfo::single_required_component::<PinholeProjection>(
            &Pinhole::descriptor_image_from_camera(),
            &[
                Pinhole::descriptor_image_from_camera(),
                Pinhole::descriptor_image_plane_distance(),
                Pinhole::descriptor_color(),
                Pinhole::descriptor_line_width(),
            ],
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
        let latest_at = query.latest_at_query();
        let mut lines = LineDrawableBuilder::new(ctx.viewer_ctx.render_ctx());
        // The frustum's 3D bounds, as the stock camera visualizer reports its own: the view frames them and a
        // double-click focuses on them.
        let mut bounds = SpatialViewVisualizerData::default();

        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let frame = camera::pinhole_frame(ctx, &latest_at, &data.entity_path);
            let Some(world_from_cam) = transforms.target_from_pinhole_root(frame) else {
                continue;
            };
            let Camera {
                lens,
                size,
                rdf_from_cam,
                ..
            } = match camera::camera(ctx, &latest_at, &data.entity_path, None) {
                None => continue,
                Some(Ok(camera)) => camera,
                Some(Err(err)) => {
                    output.report_unspecified_source(
                        instruction.id,
                        ViewerReportSeverity::Error,
                        err,
                    );
                    continue;
                }
            };
            // Blueprint overrides and the stock fallbacks, as the stock camera visualizer resolves them.
            let resolved = data.latest_at_with_blueprint_resolved_data::<Pinhole>(
                ctx,
                &latest_at,
                Some(instruction),
            );
            let distance = f64::from(f32::from(
                resolved.get_mono_with_fallback::<ImagePlaneDistance>(
                    Pinhole::descriptor_image_plane_distance().component,
                ),
            ));
            // Colour and line width as the stock camera visualizer resolves them: logged value, blueprint override,
            // else the stock fallback (grey, thin), so a lens camera looks like any other camera.
            let color = Color32::from(
                resolved.get_mono_with_fallback::<Color>(Pinhole::descriptor_color().component),
            );
            let radius = Size(
                *resolved
                    .get_mono_with_fallback::<Radius>(Pinhole::descriptor_line_width().component)
                    .0,
            );
            let outline = query
                .highlights
                .entity_outline_mask(data.entity_path.hash())
                .overall;
            if let Err(err) = crate::surface::check_size(size) {
                output.report_unspecified_source(
                    instruction.id,
                    ViewerReportSeverity::Error,
                    format!("{}: {err}", data.entity_path),
                );
                continue;
            }
            let surface = ctx
                .viewer_ctx
                .store_context
                .memoizer(|cache: &mut SurfaceCache| cache.get(&lens, size));
            let world_from_rdf = world_from_cam * DAffine3::from_mat3(rdf_from_cam.transpose());
            // Flat at z = distance for a narrow lens (as stock), on the sphere of that radius for a wide one.
            let at = |v: u32| surface.point(v) * distance as f32;

            let mut batch = lines
                .batch(data.entity_path.to_string())
                .world_from_obj(world_from_rdf.as_affine3a())
                .outline_mask_ids(outline)
                .picking_object_id(PickingLayerObjectId(data.entity_path.hash64()));
            // Stock's "up" triangle above the image's top edge, where the lens sees that edge: its base spans 40 % to
            // 60 % of the width, its tip sits a tenth of the width above the edge.
            let [w, _] = size;
            let top = |u: f64| lens.unproject([u, 0.0]).map(|r| DVec3::from(r) / r[2]);
            if let (Some(a), Some(b)) = (top(0.4 * w), top(0.6 * w)) {
                let tip = (a + b) / 2.0 - DVec3::Y * a.distance(b) / 2.0;
                let place = |p: DVec3| {
                    let p = if surface.planar { p } else { p.normalize() };
                    (p * distance).as_vec3()
                };
                batch
                    .add_strip([place(a), place(tip), place(b)].into_iter())
                    .color(color)
                    .radius(radius);
            }
            for rim in &surface.rims {
                let closed: Vec<Vec3> = rim.iter().chain(rim.first()).map(|&v| at(v)).collect();
                batch
                    .add_strip(closed.into_iter())
                    .color(color)
                    .radius(radius);
            }
            // Spokes to the border vertices nearest the image's corners, as the stock frustum's corner edges.
            let mut spokes: Vec<u32> = [[0.0, 0.0], [size[0], 0.0], size, [0.0, size[1]]]
                .iter()
                .filter_map(|&corner| {
                    surface.rims.iter().flatten().copied().min_by(|&a, &b| {
                        let d = |v: u32| surface.pixels[v as usize].distance(DVec2::from(corner));
                        d(a).total_cmp(&d(b))
                    })
                })
                .collect();
            spokes.dedup();
            // The ray through a pixel hovered or selected in this camera's 2D view, as stock draws it for its own
            // cameras, but through the lens: a thick line to the hovered depth (or the frustum), then a thin one beyond.
            let style = ctx.egui_ctx().global_style();
            let state = ctx.viewer_ctx.selection_state();
            let pointed = state
                .hovered_item_context()
                .map(|c| (c, style.visuals.widgets.active.fg_stroke.color))
                .into_iter()
                .chain(
                    state
                        .selection_item_contexts()
                        .map(|c| (c, style.visuals.selection.stroke.color)),
                );
            for (context, ray_color) in pointed {
                let ItemContext::TwoD {
                    space_2d_target_frame,
                    pos,
                } = context
                else {
                    continue;
                };
                if *space_2d_target_frame != frame {
                    continue;
                }
                let Some(ray) = lens.unproject([f64::from(pos.x), f64::from(pos.y)]) else {
                    continue;
                };
                let dir = DVec3::from_array(ray).normalize();
                // A depth at the pointer is the z of the hovered point; along the ray that is z / dir.z.
                let near = if pos.z > 0.0 && pos.z.is_finite() && dir.z > 1e-6 {
                    f64::from(pos.z) / dir.z
                } else if surface.planar && dir.z > 1e-6 {
                    distance / dir.z // ends on the flat surface at z = distance
                } else {
                    distance
                };
                // As stock: the thin part runs far past the scene (ten times its size), so it reaches what the pixel
                // shows wherever that is; ten times the image-plane distance stopped short of a hand half a metre away.
                let scene = ctx
                    .view_state
                    .as_any()
                    .downcast_ref::<SpatialViewState>()
                    .map_or(0.0, |state| {
                        f64::from(
                            state
                                .bounding_boxes
                                .region_of_interest_smoothed
                                .size()
                                .length(),
                        )
                    });
                let length = if scene.is_finite() {
                    (scene * 10.0).max(near * 10.0)
                } else {
                    near * 10.0
                };
                let (end, far) = ((dir * near).as_vec3(), (dir * length).as_vec3());
                batch
                    .add_segment(Vec3::ZERO, end)
                    .color(ray_color)
                    .radius(Size::new_ui_points(1.0));
                batch
                    .add_segment(end, far)
                    .color(ray_color.gamma_multiply(0.7))
                    .radius(Size::new_ui_points(0.5));
            }
            for v in &spokes {
                batch
                    .add_segment(Vec3::ZERO, at(*v))
                    .color(color)
                    .radius(radius);
            }
            let drawn = surface.rims.iter().flatten().chain(&spokes).map(|&v| at(v));
            bounds.add_bounding_box_3d(
                data.entity_path.hash(),
                re_math::BoundingBox::from_points(drawn.chain([Vec3::ZERO])),
                world_from_rdf.as_affine3a(),
            );
        }
        Ok(output
            .with_draw_data([lines.into_draw_data()?.into()])
            .with_visualizer_data(bounds))
    }
}

/// The visualizers that draw a camera in 3D: stock's frustum and the lens frustum.
const CAMERA_VISUALIZERS: [&str; 2] = ["Cameras", "LensFrustum"];

/// Stock's fallback for `TransformAxes3D:axis_length`, extended to lens cameras: a camera drawn by either frustum
/// visualizer gets axes half its image-plane distance long; anything else gets 5 % of the scene's size, else 0.3.
/// (Stock looks only for its own camera visualizer, so a lens camera's axes came out at the scene-size length.)
pub(crate) fn register_axis_length(registrator: &mut re_viewer_context::ViewSystemRegistrator<'_>) {
    use re_sdk_types::archetypes::TransformAxes3D;
    use re_sdk_types::components::AxisLength;
    use re_viewer_context::ViewStateExt as _;
    registrator.register_fallback_provider(
        TransformAxes3D::descriptor_axis_length().component,
        |ctx| {
            let query_result = ctx.viewer_ctx().lookup_query_result(ctx.view_ctx.view_id);
            let camera = query_result
                .tree
                .lookup_result_by_path(ctx.target_entity_path.hash())
                .cloned()
                .and_then(|data_result| {
                    let instruction = data_result
                        .visualizer_instructions
                        .iter()
                        .find(|i| CAMERA_VISUALIZERS.contains(&i.visualizer_type.as_str()))?
                        .clone();
                    Some(
                        data_result
                            .latest_at_with_blueprint_resolved_data::<Pinhole>(
                                ctx.view_ctx,
                                &ctx.query,
                                Some(&instruction),
                            )
                            .get_mono_with_fallback::<ImagePlaneDistance>(
                                Pinhole::descriptor_image_plane_distance().component,
                            ),
                    )
                });
            if let Some(distance) = camera {
                return AxisLength::from(f32::from(distance) * 0.5);
            }
            if let Ok(state) = ctx.view_state().downcast_ref::<SpatialViewState>() {
                let scene = state
                    .bounding_boxes
                    .region_of_interest_smoothed
                    .size()
                    .length();
                if scene.is_finite() && scene > 0.0 {
                    return AxisLength::from(scene * 0.05);
                }
            }
            AxisLength::from(0.3)
        },
    );
}
