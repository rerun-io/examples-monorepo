//! `LensMesh3D` (2D views): a world `Mesh3D` drawn in a lens camera's 2D view, every vertex projected through the lens.
//!
//! Hand meshes have small triangles, so straight edges between projected vertices are close to the curved image of each
//! edge. A triangle is drawn only when all three of its vertices are inside the lens's field and inside the image: one
//! that crosses the rim or the field's edge is left out (at most one triangle's width at the rim), so no triangle is
//! stretched across a part of the image the lens never sees.

use std::sync::Arc;

use glam::{DAffine3, DVec3, Vec2, Vec3};
use re_renderer::mesh::{CpuMesh, GpuMesh, Material};
use re_renderer::renderer::{GpuMeshInstance, MeshDrawData};
use re_renderer::{
    PickingLayerId, PickingLayerInstanceId, PickingLayerObjectId, Rgba, Rgba32Unmul,
};
use re_sdk_types::ComponentIdentifier;
use re_sdk_types::archetypes::Mesh3D;
use re_sdk_types::components::{AlbedoFactor, Color, Position3D, TriangleIndices};
use re_view::DataResultQuery as _;
use re_view_spatial::TransformTreeContext;
use re_viewer::external::{re_renderer, re_sdk_types, re_view, re_view_spatial, re_viewer_context};
use re_viewer_context::{
    IdentifiedViewSystem, ViewContext, ViewContextCollection, ViewQuery, ViewSystemExecutionError,
    ViewSystemIdentifier, ViewerReportSeverity, VisualizerExecutionOutput, VisualizerQueryInfo,
    VisualizerSystem,
};

use crate::camera;
use crate::segment::in_image;

/// How far in front of the image plane the mesh sits, in pixels (the 2D view's eye is a focal length away).
const MESH_LIFT: f64 = 0.5;

/// A world `Mesh3D` through the lens of the 2D view's camera.
#[derive(Default)]
pub struct LensMesh3D;

impl IdentifiedViewSystem for LensMesh3D {
    fn identifier() -> ViewSystemIdentifier {
        "LensMesh3D".into()
    }
}

/// One component of the latest-at results, parsed; empty when absent or malformed.
fn read<C: re_sdk_types::Component>(
    results: &re_view::BlueprintResolvedLatestAtResults<'_>,
    component: ComponentIdentifier,
) -> Vec<C> {
    results
        .get_raw_cell(component)
        .and_then(|array| C::from_arrow(&array).ok())
        .unwrap_or_default()
}

impl VisualizerSystem for LensMesh3D {
    fn visualizer_query_info(&self, _: &re_viewer_context::AppOptions) -> VisualizerQueryInfo {
        VisualizerQueryInfo::single_required_component::<Position3D>(
            &Mesh3D::descriptor_vertex_positions(),
            &[
                Mesh3D::descriptor_vertex_positions(),
                Mesh3D::descriptor_triangle_indices(),
                Mesh3D::descriptor_vertex_colors(),
                Mesh3D::descriptor_albedo_factor(),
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
        let render_ctx = ctx.viewer_ctx.render_ctx();

        let mut instances = Vec::new();
        for (data, instruction) in query.iter_visualizer_instruction_for(Self::identifier()) {
            let entity = &data.entity_path;
            let frame = transforms.transform_frame_id_for(entity.hash());
            let Some(world_from_entity) = transforms.transform_forest().root_from_frame(frame)
            else {
                continue;
            };
            if world_from_entity.root != pose.parent_tree_root {
                continue; // Not in the camera's 3D tree.
            }
            let rdf_from_entity = rdf_from_world * world_from_entity.target_from_source;
            let results = data.latest_at_with_blueprint_resolved_data::<Mesh3D>(
                ctx,
                &latest_at,
                Some(instruction),
            );
            let positions: Vec<Position3D> =
                read(&results, Mesh3D::descriptor_vertex_positions().component);
            if positions.is_empty() {
                continue;
            }
            let triangles: Vec<[u32; 3]> =
                read::<TriangleIndices>(&results, Mesh3D::descriptor_triangle_indices().component)
                    .into_iter()
                    .map(|t| [t.0.x(), t.0.y(), t.0.z()])
                    .collect();
            let triangles: Vec<[u32; 3]> = if triangles.is_empty() {
                // Without indices, consecutive vertex triples are the triangles (as in stock).
                (0..positions.len() as u32 / 3)
                    .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                    .collect()
            } else {
                triangles
            };
            let colors: Vec<Color> = read(&results, Mesh3D::descriptor_vertex_colors().component);
            let albedo: Option<AlbedoFactor> =
                read(&results, Mesh3D::descriptor_albedo_factor().component)
                    .into_iter()
                    .next();

            // Every vertex through the lens; `None` outside the lens's field or the image.
            let pixels: Vec<Option<Vec3>> = positions
                .iter()
                .map(|p| {
                    let rdf = rdf_from_entity.transform_point3(Vec3::from(p.0).as_dvec3());
                    let pixel = camera.lens.project(rdf.to_array())?;
                    // Slightly toward the 2D view's eye (it looks along +z at the image plane z = 0), so the mesh
                    // draws over the image there: mesh instances have no depth offset as points and lines do.
                    in_image(pixel, camera.size)
                        .then(|| DVec3::new(pixel[0], pixel[1], -MESH_LIFT).as_vec3())
                })
                .collect();
            let kept: Vec<u32> = triangles
                .iter()
                .filter(|t| {
                    t.iter()
                        .all(|&v| pixels.get(v as usize).is_some_and(Option::is_some))
                })
                .flatten()
                .copied()
                .collect();
            if kept.is_empty() {
                continue;
            }
            let vertex_positions: Vec<Vec3> =
                pixels.iter().map(|p| p.unwrap_or(Vec3::ZERO)).collect();
            let vertex_colors: Vec<Rgba32Unmul> = (0..positions.len())
                .map(|i| {
                    colors
                        .get(i)
                        .or_else(|| colors.last())
                        .map_or(Rgba32Unmul::WHITE, |c| {
                            let [r, g, b, a] = c.to_array();
                            Rgba32Unmul::from_rgba_unmul_array([r, g, b, a])
                        })
                })
                .collect();
            let num_indices = kept.len() as u32;
            let cpu = CpuMesh {
                label: format!("{entity} through the lens").into(),
                triangle_indices: kept
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| glam::UVec3::new(t[0], t[1], t[2]))
                    .collect(),
                bbox: re_math::BoundingBox::from_points(vertex_positions.iter().copied()),
                vertex_normals: vec![Vec3::ZERO; vertex_positions.len()], // unshaded, as stock 2D content
                vertex_texcoords: vec![Vec2::ZERO; vertex_positions.len()],
                vertex_colors,
                vertex_positions,
                materials: smallvec::smallvec![Material {
                    label: format!("{entity} albedo").into(),
                    index_range: re_video::Span::from_start_len(0, num_indices),
                    albedo: render_ctx
                        .texture_manager_2d
                        .white_texture_unorm_handle()
                        .clone(),
                    albedo_factor: albedo.map_or(Rgba::WHITE, |a| Rgba::from(a.0)),
                }],
            };
            let mesh = match GpuMesh::new(render_ctx, &cpu) {
                Ok(mesh) => Arc::new(mesh),
                Err(err) => {
                    output.report_unspecified_source(
                        instruction.id,
                        ViewerReportSeverity::Error,
                        format!("{entity}: lens mesh: {err}"),
                    );
                    continue;
                }
            };
            let mut instance = GpuMeshInstance::new(mesh);
            instance.world_from_mesh = target_from_image.as_affine3a();
            instance.picking_layer_id = PickingLayerId {
                object: PickingLayerObjectId(entity.hash64()),
                instance: PickingLayerInstanceId(0),
            };
            instance.outline_mask_ids = query.highlights.entity_outline_mask(entity.hash()).overall;
            instance.cull_mode = None;
            instances.push(instance);
        }
        if instances.is_empty() {
            return Ok(output);
        }
        let draw_data = MeshDrawData::new(render_ctx, &instances)
            .map_err(|err| ViewSystemExecutionError::DrawDataCreationError(Arc::new(err)))?;
        Ok(output.with_draw_data([draw_data.into()]))
    }
}
