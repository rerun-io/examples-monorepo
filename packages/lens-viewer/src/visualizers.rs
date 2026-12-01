//! `LensPoints3D` (2D views) and `LensFrustum` (3D views).
//!
//! Both take the camera's pose and `Pinhole` from the stock transform tree, which stays the camera's transform, and its
//! lens from the contract components on the pinhole entity ([`crate::contract`]). Where a camera has no lens they draw
//! nothing, so the stock visualizers stay in charge. Beside a lens camera both draw; a blueprint picks one per entity.

use std::collections::HashMap;

use arrow::array::Array as _;
use glam::{DAffine3, DMat3, DVec2, DVec3, Vec3};
use kornia_staging_3d::camera::CameraModelKind;
use re_renderer::{
    Color32, LineDrawableBuilder, PickingLayerInstanceId, PickingLayerObjectId, PointCloudBuilder,
    Size,
};
use re_sdk_types::archetypes::{Pinhole, Points3D};
use re_sdk_types::components::{
    ClassId, Color, ImagePlaneDistance, KeypointId, PinholeProjection, Position3D,
    TransformFrameId, ViewCoordinates,
};
use re_sdk_types::{ComponentIdentifier, FromArrow as _, TransformFrameIdHash};
use re_view_spatial::{EntityDepthOffsets, TransformTreeContext};
use re_viewer::external::{
    arrow, re_chunk_store::LatestAtQuery, re_log_types::EntityPath, re_renderer, re_sdk_types,
    re_view_spatial, re_viewer_context,
};
use re_viewer_context::{
    AnnotationMap, IdentifiedViewSystem, ViewContext, ViewContextCollection, ViewQuery,
    ViewSystemExecutionError, ViewSystemIdentifier, ViewerReportSeverity,
    VisualizerExecutionOutput, VisualizerQueryInfo, VisualizerSystem,
};

const MODEL: &str = "simplecv.components.DistortionModel";
const COEFFICIENTS: &str = "simplecv.components.DistortionCoefficients";
/// Points have no size in pixels when they come from 3D, so they get one, as large as the stock 2D point default.
const POINT_RADIUS: Size = Size(-2.5); // negative: UI points (`Size::ONE_UI_POINT`)
const LINE_RADIUS: Size = Size::ONE_UI_POINT;
const FRUSTUM_COLOR: Color32 = Color32::from_rgb(255, 150, 40);

/// The lens logged on `entity` or its nearest ancestor, with the pinhole's K; `None` when none logs one, an error when
/// it cannot be read.
pub(crate) fn lens_at(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    entity: &EntityPath,
    k: &PinholeProjection,
) -> Option<Result<CameraModelKind<f64>, String>> {
    let model_id = ComponentIdentifier::from(MODEL);
    let coefficients_id = ComponentIdentifier::from(COEFFICIENTS);
    // The view's origin may sit below the pinhole entity that logs the lens: take the nearest one at or above it.
    let (results, model) = std::iter::successors(Some(entity.clone()), EntityPath::parent)
        .find_map(|path| {
            let results = ctx
                .recording()
                .latest_at(query, &path, [model_id, coefficients_id]);
            let model = results.component_batch_raw(model_id)?;
            Some((results, model))
        })?;
    Some((|| {
        let model = model
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .filter(|m| m.len() == 1)
            .ok_or("DistortionModel is not one string")?;
        let coefficients = results
            .component_batch_raw(coefficients_id)
            .ok_or("DistortionCoefficients missing")?;
        let list = coefficients
            .as_any()
            .downcast_ref::<arrow::array::ListArray>()
            .filter(|l| l.len() == 1)
            .ok_or("DistortionCoefficients is not one list")?;
        let values = list.value(0);
        let values = values
            .as_any()
            .downcast_ref::<arrow::array::Float32Array>()
            .ok_or("DistortionCoefficients are not float32")?;
        let focal = k.focal_length_in_pixels();
        let principal = k.principal_point();
        let coefficients: Vec<f64> = values.values().iter().map(|&v| f64::from(v)).collect();
        crate::contract::camera_model(
            [
                f64::from(focal.x()),
                f64::from(focal.y()),
                f64::from(principal.x),
                f64::from(principal.y),
            ],
            model.value(0),
            &coefficients,
        )
        .map_err(|err| err.to_string())
    })())
}

/// The pinhole's `image_plane_distance`: the radial distance at which the lens's frustum and image are drawn in 3D.
pub(crate) fn image_plane_distance(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    pinhole_entity: &EntityPath,
) -> f64 {
    let component = Pinhole::descriptor_image_plane_distance().component;
    ctx.recording()
        .latest_at(query, pinhole_entity, [component])
        .component_batch_raw(component)
        .and_then(|array| ImagePlaneDistance::from_arrow(&array).ok())
        .and_then(|d| d.first().copied())
        .map_or(1.0, |d| f64::from(f32::from(d)))
}

/// Rotation from the camera's own axes to RDF (x right, y down, z forward), the lens models' frame.
pub(crate) fn rdf_from_cam(view_coordinates: &ViewCoordinates) -> DMat3 {
    view_coordinates.from_rdf().transpose().as_dmat3()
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
        let output = VisualizerExecutionOutput::default();
        let transforms = systems.get::<TransformTreeContext>(&output)?;
        let (Some(pinhole_frame), Some(_)) = (
            transforms.target_frame_pinhole_root(),
            query
                .iter_visualizer_instruction_for(Self::identifier())
                .next(),
        ) else {
            return Ok(output);
        };
        let Some(camera) = transforms.pinhole_tree_root_info(pinhole_frame) else {
            return Ok(output);
        };
        let latest_at = query.latest_at_query();
        let lens = match lens_at(
            ctx,
            &latest_at,
            query.space_origin,
            &camera.pinhole_projection.image_from_camera,
        ) {
            None => return Ok(output),
            Some(Ok(lens)) => lens,
            Some(Err(err)) => {
                for (_, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
                    output.report_unspecified_source(
                        instruction.id,
                        ViewerReportSeverity::Error,
                        format!("{}: {err}", query.space_origin),
                    );
                }
                return Ok(output);
            }
        };
        let rdf_from_world =
            DAffine3::from_mat3(rdf_from_cam(&camera.pinhole_projection.view_coordinates))
                * camera.parent_root_from_pinhole_root.inverse();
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
        // The camera's image: what it can see. Points and lines are cut to it, as the writers' 2D projections are.
        let k = &camera.pinhole_projection.image_from_camera;
        let size = camera.pinhole_projection.resolution.map_or_else(
            || {
                let c = k.principal_point();
                [2.0 * f64::from(c.x), 2.0 * f64::from(c.y)]
            },
            |r| [f64::from(r.x()), f64::from(r.y())],
        );
        let project = |rdf: DVec3| {
            lens.project(rdf.to_array())
                .ok()
                .filter(|[u, v]| (0.0..=size[0]).contains(u) && (0.0..=size[1]).contains(v))
                .map(|[u, v]| Vec3::new(u as f32, v as f32, 0.0))
        };
        // Above the image, as stock 2D points are: one past the largest depth offset in the view.
        let depth_offset = systems
            .get::<EntityDepthOffsets>(&output)?
            .per_entity_and_visualizer
            .values()
            .max()
            .map_or(1, |offset| offset.saturating_add(1));
        let mut annotations = AnnotationMap::default();
        annotations.load(ctx.recording(), &latest_at);

        let mut points = PointCloudBuilder::new(ctx.viewer_ctx.render_ctx());
        let mut lines = LineDrawableBuilder::new(ctx.viewer_ctx.render_ctx());
        for (data, _instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let frame = transforms.transform_frame_id_for(data.entity_path.hash());
            let Some(world_from_entity) = transforms.transform_forest().root_from_frame(frame)
            else {
                continue;
            };
            if world_from_entity.root != camera.parent_tree_root {
                continue; // Not in the camera's 3D tree.
            }
            let rdf_from_entity = rdf_from_world * world_from_entity.target_from_source;
            let components = [
                Points3D::descriptor_positions().component,
                Points3D::descriptor_colors().component,
                Points3D::descriptor_class_ids().component,
                Points3D::descriptor_keypoint_ids().component,
            ];
            let results = ctx
                .recording()
                .latest_at(&latest_at, &data.entity_path, components);
            let Some(positions) = results
                .component_batch_raw(components[0])
                .and_then(|array| Position3D::from_arrow(&array).ok())
            else {
                continue;
            };
            let colors = results
                .component_batch_raw(components[1])
                .and_then(|a| Color::from_arrow(&a).ok())
                .unwrap_or_default();
            let class_ids = results
                .component_batch_raw(components[2])
                .and_then(|a| ClassId::from_arrow(&a).ok())
                .unwrap_or_default();
            let keypoint_ids = results
                .component_batch_raw(components[3])
                .and_then(|a| KeypointId::from_arrow(&a).ok())
                .unwrap_or_default();
            let annotations = annotations.find(&data.entity_path);
            let class_of = |i: usize| class_ids.get(i).or(class_ids.first()).copied();

            let mut pixels = Vec::new();
            let mut pixel_colors = Vec::new();
            let mut picking = Vec::new();
            // (class, keypoint) -> the point in RDF, for the connections below.
            let mut keypoints: HashMap<(u16, u16), DVec3> = HashMap::new();
            for (i, position) in positions.iter().enumerate() {
                let rdf = rdf_from_entity.transform_point3(glam::Vec3::from(*position).as_dvec3());
                if !rdf.is_finite() {
                    continue;
                }
                if let (Some(class), Some(keypoint)) = (class_of(i), keypoint_ids.get(i)) {
                    keypoints.insert((class.0.0, keypoint.0.0), rdf);
                }
                let Some(pixel) = project(rdf) else { continue };
                let class_color = annotations
                    .and_then(|a| a.resolved_class_description(class_of(i)).class_description)
                    .and_then(|description| description.info.color)
                    .map(Color32::from);
                pixels.push(pixel);
                pixel_colors.push(
                    colors
                        .get(i)
                        .or(colors.first())
                        .map(|&c| Color32::from(c))
                        .or(class_color)
                        .unwrap_or(Color32::WHITE),
                );
                picking.push(PickingLayerInstanceId(i as u64));
            }
            let picking_object = PickingLayerObjectId(data.entity_path.hash64());
            let world_from_obj = target_from_image.as_affine3a();
            points
                .batch(data.entity_path.to_string())
                .world_from_obj(world_from_obj)
                .depth_offset(depth_offset)
                .picking_object_id(picking_object)
                .add_points_2d(
                    &pixels,
                    &vec![POINT_RADIUS; pixels.len()],
                    &pixel_colors,
                    &picking,
                );

            let Some(annotations) = annotations else {
                continue;
            };
            let mut batch = lines
                .batch(format!("{} keypoint connections", data.entity_path))
                .world_from_obj(world_from_obj)
                .depth_offset(depth_offset)
                .picking_object_id(picking_object);
            let mut classes: Vec<u16> = keypoints.keys().map(|(class, _)| *class).collect();
            classes.sort_unstable();
            classes.dedup();
            for class in classes {
                let Some(description) = annotations
                    .resolved_class_description(Some(ClassId::from(class)))
                    .class_description
                else {
                    continue;
                };
                let color = description.info.color.map_or(Color32::WHITE, Color32::from);
                for pair in &description.keypoint_connections {
                    let (Some(a), Some(b)) = (
                        keypoints.get(&(class, pair.keypoint0.0)),
                        keypoints.get(&(class, pair.keypoint1.0)),
                    ) else {
                        continue;
                    };
                    // The straight 3D segment is a curve in a lens image, cut where it leaves the image.
                    for run in
                        crate::segment::project_segment(&lens, a.to_array(), b.to_array(), size)
                    {
                        let points = run
                            .into_iter()
                            .map(|[u, v]| Vec3::new(u as f32, v as f32, 0.0));
                        batch.add_strip(points).color(color).radius(LINE_RADIUS);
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

/// A camera frustum whose border is the lens's image border, unprojected to the image-plane distance from the camera
/// (a dome: radial distance, so rays past 90 degrees stay finite).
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
            ],
        )
    }

    fn execute(
        &self,
        ctx: &ViewContext<'_>,
        query: &ViewQuery<'_>,
        systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        /// Pixels sampled along each image edge.
        const EDGE_SAMPLES: usize = 48;
        let output = VisualizerExecutionOutput::default();
        let transforms = systems.get::<TransformTreeContext>(&output)?;
        let latest_at = query.latest_at_query();
        let mut lines = LineDrawableBuilder::new(ctx.viewer_ctx.render_ctx());

        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            // The camera's frame is `Pinhole:child_frame`, else the entity's own (as the stock camera visualizer reads it).
            let frame = ctx
                .recording()
                .latest_at(
                    &latest_at,
                    &data.entity_path,
                    [Pinhole::descriptor_child_frame().component],
                )
                .component_batch_raw(Pinhole::descriptor_child_frame().component)
                .and_then(|array| TransformFrameId::from_arrow(&array).ok())
                .and_then(|frames| frames.first().map(TransformFrameIdHash::new))
                .unwrap_or_else(|| TransformFrameIdHash::from_entity_path(&data.entity_path));
            let (Some(camera), Some(world_from_cam)) = (
                transforms.pinhole_tree_root_info(frame),
                transforms.target_from_pinhole_root(frame),
            ) else {
                continue;
            };
            let k = &camera.pinhole_projection.image_from_camera;
            let lens = match lens_at(ctx, &latest_at, &data.entity_path, k) {
                None => continue,
                Some(Ok(lens)) => lens,
                Some(Err(err)) => {
                    output.report_unspecified_source(
                        instruction.id,
                        ViewerReportSeverity::Error,
                        err,
                    );
                    continue;
                }
            };
            let [w, h] = camera.pinhole_projection.resolution.map_or_else(
                || {
                    let c = k.principal_point();
                    [2.0 * f64::from(c.x), 2.0 * f64::from(c.y)]
                },
                |r| [f64::from(r.x()), f64::from(r.y())],
            );
            let distance = image_plane_distance(ctx, &latest_at, &data.entity_path);
            let world_from_rdf = world_from_cam
                * DAffine3::from_mat3(
                    rdf_from_cam(&camera.pinhole_projection.view_coordinates).transpose(),
                );
            let ray = |pixel: DVec2| {
                lens.unproject(pixel.to_array())
                    .ok()
                    .map(|r| (DVec3::from(r).normalize() * distance).as_vec3())
            };

            let mut batch = lines
                .batch(data.entity_path.to_string())
                .world_from_obj(world_from_rdf.as_affine3a())
                .picking_object_id(PickingLayerObjectId(data.entity_path.hash64()));
            let corners = [
                DVec2::new(0.0, 0.0),
                DVec2::new(w, 0.0),
                DVec2::new(w, h),
                DVec2::new(0.0, h),
            ];
            for edge in 0..4 {
                let (a, b) = (corners[edge], corners[(edge + 1) % 4]);
                let border: Vec<Vec3> = (0..=EDGE_SAMPLES)
                    .filter_map(|i| ray(a.lerp(b, i as f64 / EDGE_SAMPLES as f64)))
                    .collect();
                batch
                    .add_strip(border.into_iter())
                    .color(FRUSTUM_COLOR)
                    .radius(LINE_RADIUS);
                if let Some(corner) = ray(a) {
                    batch
                        .add_segment(Vec3::ZERO, corner)
                        .color(FRUSTUM_COLOR)
                        .radius(LINE_RADIUS);
                }
            }
        }
        Ok(output.with_draw_data([lines.into_draw_data()?.into()]))
    }
}
