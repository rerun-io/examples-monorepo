//! `LensPoints3D` (2D views) and `LensFrustum` (3D views).
//!
//! Both take the camera's pose from the stock transform tree, and its pinhole and lens from the one entity that logs
//! them ([`crate::camera`]). Where a camera has no lens they draw nothing, so the stock visualizers stay in charge.
//! Beside a lens camera both draw; a blueprint picks one per entity.

use std::collections::HashMap;

use glam::{DAffine3, DVec2, DVec3, Vec3};
use re_renderer::{
    Color32, LineDrawableBuilder, PickingLayerInstanceId, PickingLayerObjectId, PointCloudBuilder,
    Size,
};
use re_sdk_types::archetypes::{Pinhole, Points3D};
use re_sdk_types::components::{
    ClassId, Color, ImagePlaneDistance, PinholeProjection, Position3D, Radius,
};
use re_view::{AnnotationMapCache, DataResultQuery as _, VisualizerInstructionQueryResults};
use re_view_spatial::{
    EntityDepthOffsets, SpatialViewState, SpatialViewVisualizerData, TransformTreeContext,
};
use re_viewer::external::re_log_types::Instance;
use re_viewer::external::{re_renderer, re_sdk_types, re_view, re_view_spatial, re_viewer_context};
use re_viewer_context::{
    IdentifiedViewSystem, ItemContext, ViewContext, ViewContextCollection, ViewQuery,
    ViewSystemExecutionError, ViewSystemIdentifier, ViewerReportSeverity,
    VisualizerExecutionOutput, VisualizerQueryInfo, VisualizerSystem, typed_fallback_for,
};

use crate::camera::{self, Camera};
use crate::segment::{in_image, project_segment};
use crate::surface::SurfaceCache;

const LINE_RADIUS: Size = Size::ONE_UI_POINT;

/// The image radius, in pixels, of a sphere of `radius` metres at `point` (camera frame): how far its pixel moves
/// when the point moves `radius` across its ray, toward the optical axis first (every contract field is a cone around
/// it, so that side stays in the field at its edge), else any other way across.
fn pixel_radius(
    lens: &crate::contract::Lens,
    point: DVec3,
    pixel: [f64; 2],
    radius: f64,
) -> Option<f32> {
    let ray = point.try_normalize()?;
    let inward = (DVec3::Z - ray * ray.dot(DVec3::Z)).try_normalize();
    let across = ray.any_orthonormal_vector();
    inward
        .into_iter()
        .chain([across, -across])
        .find_map(|d| lens.project((point + d * radius).to_array()))
        .map(|moved| DVec2::from(moved).distance(DVec2::from(pixel)) as f32)
}

/// World `Points3D`, and their annotation-context keypoint connections, through the lens of the 2D view's camera.
#[derive(Default)]
pub struct LensPoints3D;

impl IdentifiedViewSystem for LensPoints3D {
    fn identifier() -> ViewSystemIdentifier {
        "LensPoints3D".into()
    }
}

impl VisualizerSystem for LensPoints3D {
    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        VisualizerQueryInfo::single_required_component::<Position3D>(
            &Points3D::descriptor_positions(),
            &[
                Points3D::descriptor_positions(),
                Points3D::descriptor_colors(),
                Points3D::descriptor_radii(),
                Points3D::descriptor_class_ids(),
                Points3D::descriptor_keypoint_ids(),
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
        let (Some(pinhole_frame), Some(_)) = (
            transforms.target_frame_pinhole_root(),
            query
                .iter_visualizer_instruction_for(Self::identifier())
                .next(),
        ) else {
            return Ok(output);
        };
        let Some(pose) = transforms.pinhole_tree_root_info(pinhole_frame) else {
            return Ok(output);
        };
        let camera =
            match camera::pinhole_entity(ctx, &latest_at, pinhole_frame, query.space_origin)
                .and_then(|entity| camera::camera(ctx, &latest_at, &entity, None))
            {
                None => return Ok(output),
                Some(Ok(camera)) => camera,
                Some(Err(err)) => {
                    for (_, instruction) in
                        query.iter_visualizer_instruction_for(Self::identifier())
                    {
                        output.report_unspecified_source(
                            instruction.id,
                            ViewerReportSeverity::Error,
                            err.clone(),
                        );
                    }
                    return Ok(output);
                }
            };
        let rdf_from_world =
            DAffine3::from_mat3(camera.rdf_from_cam) * pose.parent_root_from_pinhole_root.inverse();
        // Pixels are in the pinhole's 2D frame; the view's origin may sit below it.
        let target_from_image = if transforms.target_frame() == pinhole_frame {
            DAffine3::IDENTITY
        } else {
            match transforms
                .transform_forest()
                .root_from_frame(transforms.target_frame())
            {
                Some(image_from_target) => image_from_target.target_from_source.inverse(),
                None => return Ok(output),
            }
        };
        // Above the image, as stock 2D points are: one past the largest depth offset in the view.
        let depth_offset = systems
            .get::<EntityDepthOffsets>(&output)?
            .per_entity_and_visualizer
            .values()
            .max()
            .map_or(1, |offset| offset.saturating_add(1));
        let annotation_map = AnnotationMapCache::for_query(ctx.viewer_ctx, &latest_at);

        let mut points = PointCloudBuilder::new(ctx.viewer_ctx.render_ctx());
        let mut lines = LineDrawableBuilder::new(ctx.viewer_ctx.render_ctx());
        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let frame = transforms.transform_frame_id_for(data.entity_path.hash());
            let Some(world_from_entity) = transforms.transform_forest().root_from_frame(frame)
            else {
                continue;
            };
            if world_from_entity.root != pose.parent_tree_root {
                continue; // Not in the camera's 3D tree.
            }
            let rdf_from_entity = rdf_from_world * world_from_entity.target_from_source;
            let annotations = annotation_map.find(&data.entity_path);
            let resolved =
                data.query_archetype_with_history::<Points3D>(ctx, query, instruction, annotations);
            let results = VisualizerInstructionQueryResults::new(instruction, &resolved, &output);
            let query_ctx = ctx.query_context(data, latest_at.clone(), instruction.id);
            let [colors_id, radii_id] = [
                Points3D::descriptor_colors().component,
                Points3D::descriptor_radii().component,
            ];
            let (all_positions, all_colors, all_radii, all_classes, all_keypoints) = (
                results.iter_required(Points3D::descriptor_positions().component),
                results.iter_optional(colors_id),
                results.iter_optional(radii_id),
                results.iter_optional(Points3D::descriptor_class_ids().component),
                results.iter_optional(Points3D::descriptor_keypoint_ids().component),
            );
            let picking_object = PickingLayerObjectId(data.entity_path.hash64());
            let world_from_obj = target_from_image.as_affine3a();
            // (time, class, keypoint) -> the point in RDF, for the connections below.
            let mut keypoints: HashMap<(i64, u16, u16), DVec3> = HashMap::new();
            let mut pixels = Vec::new();
            let mut pixel_colors = Vec::new();
            let mut pixel_radii = Vec::new();
            let mut picking = Vec::new();
            // Hover and selection outlines, as stock Points3D draws them (the same instance in every view).
            let masks = query
                .highlights
                .entity_outline_mask(data.entity_path.hash());
            let mut outlined = Vec::new();
            for ((time, _), positions, colors, radii, classes, keypoint_ids) in
                re_query::range_zip_1x4(
                    all_positions.slice::<[f32; 3]>(),
                    all_colors.slice::<u32>(),
                    all_radii.slice::<f32>(),
                    all_classes.slice::<u16>(),
                    all_keypoints.slice::<u16>(),
                )
            {
                let n = positions.len();
                let colors: &[Color] = colors.map_or(&[], bytemuck::cast_slice);
                let classes: &[ClassId] = classes.map_or(&[], bytemuck::cast_slice);
                let radii: &[Radius] = radii.map_or(&[], bytemuck::cast_slice);
                let keypoint_ids: &[u16] = keypoint_ids.unwrap_or_default();
                // Rerun's instance rules: a short batch repeats its last value.
                let class_of = |i: usize| classes.get(i).or_else(|| classes.last()).copied();
                let colors = if colors.is_empty() && annotations.is_some() {
                    (0..n)
                        .map(|i| {
                            annotations
                                .and_then(|a| {
                                    a.resolved_class_description(class_of(i)).class_description
                                })
                                .and_then(|d| d.info.color)
                                .map_or_else(
                                    || typed_fallback_for::<Color>(&query_ctx, colors_id).into(),
                                    Color32::from,
                                )
                        })
                        .collect()
                } else {
                    re_view::process_color_slice(&query_ctx, colors_id, n, colors)
                };
                let radii: Vec<Radius> = re_view::clamped_or_else(radii, || {
                    typed_fallback_for::<Radius>(&query_ctx, radii_id)
                })
                .take(n)
                .collect();
                for (i, position) in positions.iter().enumerate() {
                    let rdf = rdf_from_entity.transform_point3(Vec3::from(*position).as_dvec3());
                    if !rdf.is_finite() {
                        continue;
                    }
                    if let (Some(class), Some(keypoint)) = (class_of(i), keypoint_ids.get(i)) {
                        keypoints.insert((time.as_i64(), class.0.0, *keypoint), rdf);
                    }
                    let Some(pixel) = camera.lens.project(rdf.to_array()) else {
                        continue;
                    };
                    if !in_image(pixel, camera.size) {
                        continue;
                    }
                    let radius = *radii[i].0;
                    // Negative radii are UI points, as in stock; positive ones are metres, scaled through the lens.
                    let size = if radius < 0.0 {
                        Some(Size(radius))
                    } else {
                        pixel_radius(&camera.lens, rdf, pixel, f64::from(radius)).map(Size)
                    };
                    let Some(size) = size else { continue };
                    if let Some(mask) = masks.instances.get(&Instance::from(i as u64)) {
                        outlined.push((pixels.len() as u32, *mask));
                    }
                    pixels.push(Vec3::new(pixel[0] as f32, pixel[1] as f32, 0.0));
                    pixel_colors.push(colors[i]);
                    pixel_radii.push(size);
                    picking.push(PickingLayerInstanceId(i as u64));
                }
            }
            let mut drawn = points
                .batch(data.entity_path.to_string())
                .world_from_obj(world_from_obj)
                .depth_offset(depth_offset)
                .outline_mask_ids(masks.overall)
                .picking_object_id(picking_object)
                .add_points_2d(&pixels, &pixel_radii, &pixel_colors, &picking);
            for (index, mask) in outlined {
                drawn = drawn.push_additional_outline_mask_ids_for_range(
                    re_renderer::Span::from_start_len(index, 1),
                    mask,
                );
            }

            let Some(annotations) = annotations else {
                continue;
            };
            let mut batch = lines
                .batch(format!("{} keypoint connections", data.entity_path))
                .world_from_obj(world_from_obj)
                .depth_offset(depth_offset)
                .outline_mask_ids(masks.overall)
                .picking_object_id(picking_object);
            let mut groups: Vec<(i64, u16)> = keypoints.keys().map(|&(t, c, _)| (t, c)).collect();
            groups.sort_unstable();
            groups.dedup();
            for (time, class) in groups {
                let Some(description) = annotations
                    .resolved_class_description(Some(ClassId::from(class)))
                    .class_description
                else {
                    continue;
                };
                let color = description.info.color.map_or(Color32::WHITE, Color32::from);
                for pair in &description.keypoint_connections {
                    let (Some(a), Some(b)) = (
                        keypoints.get(&(time, class, pair.keypoint0.0)),
                        keypoints.get(&(time, class, pair.keypoint1.0)),
                    ) else {
                        continue;
                    };
                    // The straight 3D segment is a curve in a lens image, cut where it leaves the image.
                    for run in
                        project_segment(&camera.lens, a.to_array(), b.to_array(), camera.size)
                    {
                        let points = run
                            .into_iter()
                            .map(|[u, v]| Vec3::new(u as f32, v as f32, 0.0));
                        // A connection belongs to no single keypoint: hovering or clicking it means the whole
                        // entity (u64::MAX is "all instances" in Rerun's picking ids), which outlines every keypoint.
                        batch
                            .add_strip(points)
                            .color(color)
                            .radius(LINE_RADIUS)
                            .picking_instance_id(PickingLayerInstanceId(u64::MAX));
                    }
                }
            }
        }
        Ok(output.with_draw_data([
            points.into_draw_data()?.into(),
            lines.into_draw_data()?.into(),
        ]))
    }
}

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

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::pixel_radius;
    use crate::contract::Lens;

    #[test]
    fn a_metric_radius_shrinks_with_range_and_survives_the_rim() {
        // Equidistant, f = 100: a 5 cm ball 45 degrees off axis spans 100 * 0.05 / d pixels at range d.
        let lens = Lens::new([100.0, 100.0, 99.5, 99.5], "kannala_brandt", &[0.0; 4]).unwrap();
        let radius_at = |d: f64| {
            let point = DVec3::new(0.0, 1.0, 1.0).normalize() * d;
            pixel_radius(&lens, point, lens.project(point.to_array()).unwrap(), 0.05).unwrap()
        };
        let (near, far) = (radius_at(1.0), radius_at(2.0));
        assert!(
            (near - 5.0).abs() < 0.1 && (far - 2.5).abs() < 0.05,
            "{near} {far}"
        );
        // Just inside the 90-degree rim: one side of the ball leaves the field, the other does not.
        let rim = DVec3::new(1.0, 0.0, 0.001);
        assert!(pixel_radius(&lens, rim, lens.project(rim.to_array()).unwrap(), 0.01).is_some());
        // At the edge of a 45-degree field both sideways offsets leave it (Codex's probe): toward the axis does not.
        let mei = Lens::new(
            [100.0, 100.0, 50.0, 50.0],
            "mei_v3",
            &[0.0, 45_f64.to_radians(), 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let edge = DVec3::new(0.99999, 0.0, 1.0);
        assert!(pixel_radius(&mei, edge, mei.project(edge.to_array()).unwrap(), 0.01).is_some());
    }
}
