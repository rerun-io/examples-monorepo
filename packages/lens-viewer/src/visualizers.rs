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
use crate::contract::Lens;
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
            } = match camera::camera(ctx, &latest_at, &data.entity_path) {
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
            if let Some(marker) = up_marker(&lens, size[0], surface.planar) {
                batch
                    .add_strip(marker.into_iter().map(|p| (p * distance).as_vec3()))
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
                let near = hover_range(pos.z, dir, distance, surface.planar);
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

/// Stock's "up" triangle above the image's top edge, at unit distance, where the lens sees that edge: its base spans
/// 40 % to 60 % of the width, its tip sits about a tenth of the width above the edge. `None` where the lens does not
/// see the edge.
///
/// On a planar surface it lies on the plane z = 1, as stock draws it. On the sphere (a wide lens, where the top edge
/// can be at or past 90 degrees and a plane cannot hold it) it lies on the unit sphere, and the tip leaves the base's
/// middle the way the image's middle column runs upwards there.
fn up_marker(lens: &Lens, width: f64, planar: bool) -> Option<[DVec3; 3]> {
    let ray = |u: f64, v: f64| {
        let r = lens.unproject([u, v])?;
        DVec3::from(r).try_normalize()
    };
    let (a, b) = (ray(0.4 * width, 0.0)?, ray(0.6 * width, 0.0)?);
    if planar {
        if a.z <= 1e-6 || b.z <= 1e-6 {
            return None;
        }
        let (a, b) = (a / a.z, b / b.z);
        return Some([a, (a + b) / 2.0 - DVec3::Y * a.distance(b) / 2.0, b]);
    }
    let middle = (a + b).try_normalize()?;
    let up = (ray(0.5 * width, 0.0)? - ray(0.5 * width, 0.01 * width)?)
        .reject_from(middle)
        .try_normalize()?;
    Some([a, (middle + up * a.distance(b) / 2.0).normalize(), b])
}

/// How far along the unit ray `dir` the thick part of a hover ray runs. `depth` is the hovered point's depth from
/// Rerun's 2D hover (`ItemContext::TwoD` `pos.z`): a depth image's value in metres, which Rerun treats as planar z
/// (its `Pinhole::unproject` scales x and y by it), so the range is `depth / dir.z`. A planar z has no meaning for a
/// ray at or past 90 degrees: such a ray ends at the frustum's surface, as one without a depth does.
fn hover_range(depth: f32, dir: DVec3, distance: f64, planar: bool) -> f64 {
    if depth > 0.0 && depth.is_finite() && dir.z > 1e-6 {
        f64::from(depth) / dir.z
    } else if planar && dir.z > 1e-6 {
        distance / dir.z // ends on the flat surface at z = distance
    } else {
        distance
    }
}

/// The visualizers that draw a camera in 3D: stock's frustum and the lens frustum.
const CAMERA_VISUALIZERS: [&str; 2] = ["Cameras", "LensFrustum"];

/// Stock's fallback for `TransformAxes3D:axis_length`, extended to lens cameras: a camera drawn by either frustum
/// visualizer gets axes half its image-plane distance long; anything else gets 5 % of the scene's size, else 0.3.
/// (Stock looks only for its own camera visualizer, so a lens camera's axes came out at the scene-size length.)
///
/// A copy of stock's provider (`re_view_spatial` `shared_fallbacks.rs`) with one more camera visualizer. TODO: call
/// `re_view_spatial::axis_length_fallback(ctx, &CAMERA_VISUALIZERS)` once the spatial export patch adds it.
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

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::{hover_range, up_marker};
    use crate::contract::Lens;

    #[test]
    fn the_up_marker_of_a_lens_wider_than_180_degrees_stays_above_its_top_edge() {
        // TartanAir's fisheye: KB4 with zeros, 195 degrees on 1000 x 1000; the top edge's middle is 99 degrees off
        // axis (z < 0). Dividing those rays by z flipped the marker to the bottom front.
        let f = 1000.0 / 195_f64.to_radians();
        let lens = Lens::new([f, f, 499.5, 499.5], "kannala_brandt", &[0.0; 4]).unwrap();
        let [a, tip, b] = up_marker(&lens, 1000.0, false).unwrap();
        assert!(
            a.z < 0.0 && b.z < 0.0,
            "the base is behind the image plane: {a} {b}"
        );
        assert!(
            [a, tip, b]
                .iter()
                .all(|p| p.is_finite() && (p.length() - 1.0).abs() < 1e-9),
            "on the unit sphere: {a} {tip} {b}"
        );
        assert!(
            tip.y < 0.0 && tip.z < 0.0,
            "up and behind, like the base: {tip}"
        );
        // Above the top edge in the image, further off axis than the base.
        let [_, v] = lens.project(tip.to_array()).unwrap();
        assert!(v < -20.0, "tip at v = {v}");
        let off_axis = |p: DVec3| p.truncate().length().atan2(p.z);
        assert!(off_axis(tip) > off_axis((a + b) / 2.0));
    }

    #[test]
    fn the_up_marker_of_a_narrow_lens_lies_on_the_plane_as_stock_draws_it() {
        let lens = Lens::new([500.0, 500.0, 319.5, 239.5], "brown_conrady", &[0.0; 4]).unwrap();
        let [a, tip, b] = up_marker(&lens, 640.0, true).unwrap();
        for p in [a, tip, b] {
            assert!((p.z - 1.0).abs() < 1e-12, "{p}");
        }
        // Base on the top edge (y = -240 / 500), tip a tenth of the width (64 px) above it.
        assert!((a.y + 240.0 / 500.0).abs() < 1e-9, "{a}");
        assert!((tip.y - a.y + 64.0 / 500.0).abs() < 1e-9, "{tip}");
    }

    #[test]
    fn a_hovered_depth_ends_the_ray_only_in_front_of_the_camera() {
        let ray = |deg: f64| DVec3::new(deg.to_radians().sin(), 0.0, deg.to_radians().cos());
        // Planar depth 2 m along a ray 60 degrees off axis: 4 m along the ray.
        assert!((hover_range(2.0, ray(60.0), 0.5, false) - 4.0).abs() < 1e-9);
        // At or past 90 degrees a planar depth means nothing: the ray ends on the sphere of the frustum.
        assert_eq!(hover_range(2.0, ray(90.0), 0.5, false), 0.5);
        assert_eq!(hover_range(2.0, ray(100.0), 0.5, false), 0.5);
        // No depth (Rerun sends infinity): the frustum's surface, flat or round.
        assert!((hover_range(f32::INFINITY, ray(60.0), 0.5, true) - 1.0).abs() < 1e-9);
        assert_eq!(hover_range(f32::INFINITY, ray(60.0), 0.5, false), 0.5);
    }
}
