//! A depth cloud coloured from a registered colour frame: `DepthVideoStream:color_reference` in 3D.
//!
//! A port of Rerun 0.44.0's `re_renderer::renderer::depth_cloud` (the renderer behind every depth cloud), whose shader
//! leaves `TODO(cmc): albedo textures`. It adds one texture binding and one mode flag: each point takes the colour of the
//! colour frame's pixel at the same normalized position (`shader/color_depth_cloud.wgsl`). Everything else, the
//! back-projection, point sizes, picking and outlines, is the stock code, so the cloud lines up with a stock cloud of
//! the same depth. Clouds without a colour reference keep using the stock renderer.
//!
//! Out-of-tree scaffolding like the rest of this crate: it goes away once Rerun's depth clouds take an albedo texture.

use re_renderer::external::{bytemuck, smallvec::smallvec, wgpu};
use re_renderer::renderer::{
    DrawData, DrawDataDrawable, DrawError, DrawInstruction, DrawableCollectionViewInfo, Renderer,
};
use re_renderer::resource_managers::GpuTexture2D;
use re_renderer::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, Colormap, DrawPhase, DrawableCollector,
    GpuBindGroup, GpuBindGroupLayoutHandle, GpuRenderPipelineHandle, GpuRenderPipelinePoolAccessor,
    OutlineMaskPreference, OutlineMaskProcessor, PickingLayerObjectId, PickingLayerProcessor,
    PipelineLayoutDesc, RenderContext, RenderPipelineDesc, ShaderModuleDesc, ViewBuilder,
    create_and_fill_uniform_buffer_batch, wgpu_buffer_types,
};
use re_viewer::external::re_renderer;
use std::sync::OnceLock;

/// Where the shader is registered in `re_renderer`'s virtual file system, beside Rerun's own shaders (its `#import`s
/// resolve against them).
const SHADER_PATH: &str = "shader/color_depth_cloud.wgsl";

// Keep in sync with `color_depth_cloud.wgsl` (and Rerun's `depth_cloud.rs`, which this layout copies).
const SAMPLE_TYPE_FLOAT: u32 = 1;
const SAMPLE_TYPE_SINT: u32 = 2;
const SAMPLE_TYPE_UINT: u32 = 3;
const COLOR_SOURCE_TEXTURE: u32 = 1;

/// Rerun's `DepthCloudInfoUBO`, with its row padding used for `color_source`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[bytemuck(crate = "re_renderer::external::bytemuck")]
struct ColorDepthCloudInfoUbo {
    world_from_rdf: wgpu_buffer_types::Mat4,
    depth_camera_intrinsics: wgpu_buffer_types::Mat3,
    outline_mask_id: wgpu_buffer_types::UVec2,
    picking_layer_object_id: PickingLayerObjectId,
    world_depth_from_texture_depth: f32,
    point_radius_from_world_depth: f32,
    min_max_depth_in_world: [f32; 2],
    colormap: u32,
    sample_type: u32,
    radius_boost_in_ui_points: f32,
    color_source: u32,
    _end_padding: [wgpu_buffer_types::PaddingRow; 16 - 4 - 3 - 1 - 1 - 1],
}

/// A depth cloud and the colour frame registered to its pixel grid.
pub struct ColorDepthCloud {
    /// The extrinsics of the camera, with an RDF coordinate system on the right-hand side.
    pub world_from_rdf: glam::Affine3A,
    /// The pinhole intrinsics of the depth image.
    pub depth_camera_intrinsics: glam::Mat3,
    /// Multiplier to get world-space depth from the depth texture's values.
    pub world_depth_from_texture_depth: f32,
    /// Point radius is world-space depth times this value.
    pub point_radius_from_world_depth: f32,
    /// The depth range in world units (kept for the shared layout; the colour texture decides colours).
    pub min_max_depth_in_world: [f32; 2],
    /// The depth texture's size in pixels.
    pub depth_dimensions: glam::UVec2,
    /// The depth values.
    pub depth_texture: GpuTexture2D,
    /// The colour frame, any size: sampled at the same normalized position as each depth pixel.
    pub color_texture: GpuTexture2D,
    /// Outline mask of the entity.
    pub outline_mask_id: OutlineMaskPreference,
    /// Picking id of the whole cloud.
    pub picking_object_id: PickingLayerObjectId,
}

#[derive(thiserror::Error, Debug)]
pub enum ColorDepthCloudError {
    #[error("Depth texture format not supported: {0:?} - use float or integer textures instead.")]
    DepthTextureFormat(wgpu::TextureFormat),
    #[error(
        "Colour texture format not supported: {0:?} - expected a float (normalized) colour texture."
    )]
    ColorTextureFormat(wgpu::TextureFormat),
    #[error(transparent)]
    Renderer(#[from] re_renderer::RendererRegistrationError),
}

#[derive(Clone)]
struct Instance {
    sorting_world_position: glam::Vec3A,
    bind_group_opaque: GpuBindGroup,
    bind_group_outline: GpuBindGroup,
    num_points: u32,
    render_outline_mask: bool,
}

#[derive(Clone)]
pub struct ColorDepthCloudDrawData {
    instances: Vec<Instance>,
}

impl DrawData for ColorDepthCloudDrawData {
    type Renderer = ColorDepthCloudRenderer;

    fn collect_drawables(
        &self,
        view_info: &DrawableCollectionViewInfo,
        collector: &mut DrawableCollector<'_>,
    ) {
        for (index, instance) in self.instances.iter().enumerate() {
            let drawable = DrawDataDrawable::from_world_position(
                view_info,
                instance.sorting_world_position,
                index as u32,
            );
            collector.add_drawable(DrawPhase::Opaque | DrawPhase::PickingLayer, drawable);
            if instance.render_outline_mask {
                collector.add_drawable(DrawPhase::OutlineMask, drawable);
            }
        }
    }
}

fn depth_sample_type(texture: &GpuTexture2D) -> Result<u32, ColorDepthCloudError> {
    let format = texture.format();
    match format.sample_type(None, None) {
        Some(wgpu::TextureSampleType::Float { .. }) => Ok(SAMPLE_TYPE_FLOAT),
        Some(wgpu::TextureSampleType::Sint) => Ok(SAMPLE_TYPE_SINT),
        Some(wgpu::TextureSampleType::Uint) => Ok(SAMPLE_TYPE_UINT),
        _ => Err(ColorDepthCloudError::DepthTextureFormat(format)),
    }
}

fn ubo(
    cloud: &ColorDepthCloud,
    radius_boost_in_ui_points: f32,
) -> Result<ColorDepthCloudInfoUbo, ColorDepthCloudError> {
    Ok(ColorDepthCloudInfoUbo {
        world_from_rdf: cloud.world_from_rdf.into(),
        depth_camera_intrinsics: cloud.depth_camera_intrinsics.into(),
        outline_mask_id: cloud.outline_mask_id.0.unwrap_or_default().into(),
        picking_layer_object_id: cloud.picking_object_id,
        world_depth_from_texture_depth: cloud.world_depth_from_texture_depth,
        point_radius_from_world_depth: cloud.point_radius_from_world_depth,
        min_max_depth_in_world: cloud.min_max_depth_in_world,
        colormap: Colormap::Grayscale as u32,
        sample_type: depth_sample_type(&cloud.depth_texture)?,
        radius_boost_in_ui_points,
        color_source: COLOR_SOURCE_TEXTURE,
        _end_padding: Default::default(),
    })
}

impl ColorDepthCloudDrawData {
    pub fn new(
        ctx: &RenderContext,
        clouds: &[ColorDepthCloud],
        radius_boost_in_ui_points_for_outlines: f32,
    ) -> Result<Self, ColorDepthCloudError> {
        re_tracing::profile_function!();
        let renderer = ctx.renderer::<ColorDepthCloudRenderer>()?;
        let layout = renderer.bind_group_layout;
        if clouds.is_empty() {
            return Ok(Self {
                instances: Vec::new(),
            });
        }
        let outline_ubos = clouds
            .iter()
            .map(|cloud| ubo(cloud, radius_boost_in_ui_points_for_outlines))
            .collect::<Result<Vec<_>, _>>()?;
        let opaque_ubos = clouds
            .iter()
            .map(|cloud| ubo(cloud, 0.0))
            .collect::<Result<Vec<_>, _>>()?;
        let outline_ubos = create_and_fill_uniform_buffer_batch(
            ctx,
            "color_depth_cloud_ubos".into(),
            outline_ubos.into_iter(),
        );
        let opaque_ubos = create_and_fill_uniform_buffer_batch(
            ctx,
            "color_depth_cloud_ubos".into(),
            opaque_ubos.into_iter(),
        );

        let mut instances = Vec::with_capacity(clouds.len());
        for ((cloud, ubo_outline), ubo_opaque) in clouds.iter().zip(outline_ubos).zip(opaque_ubos) {
            // As in Rerun's renderer: bind every depth sample type, the shader reads only the one in use.
            let mut texture_float = ctx.texture_manager_2d.zeroed_texture_float().handle;
            let mut texture_sint = ctx.texture_manager_2d.zeroed_texture_sint().handle;
            let mut texture_uint = ctx.texture_manager_2d.zeroed_texture_uint().handle;
            match depth_sample_type(&cloud.depth_texture)? {
                SAMPLE_TYPE_FLOAT => texture_float = cloud.depth_texture.handle,
                SAMPLE_TYPE_SINT => texture_sint = cloud.depth_texture.handle,
                _ => texture_uint = cloud.depth_texture.handle,
            }
            let color_format = cloud.color_texture.format();
            if !matches!(
                color_format.sample_type(None, None),
                Some(wgpu::TextureSampleType::Float { .. })
            ) {
                return Err(ColorDepthCloudError::ColorTextureFormat(color_format));
            }
            let bind_group = |label: &str, ubo: BindGroupEntry| {
                ctx.gpu_resources.bind_groups.alloc(
                    &ctx.device,
                    &ctx.gpu_resources,
                    &BindGroupDesc {
                        label: label.into(),
                        entries: smallvec![
                            ubo,
                            BindGroupEntry::DefaultTextureView(texture_float),
                            BindGroupEntry::DefaultTextureView(texture_sint),
                            BindGroupEntry::DefaultTextureView(texture_uint),
                            BindGroupEntry::DefaultTextureView(cloud.color_texture.handle),
                        ],
                        layout,
                    },
                )
            };
            instances.push(Instance {
                sorting_world_position: cloud.world_from_rdf.translation,
                num_points: cloud.depth_dimensions.x * cloud.depth_dimensions.y,
                bind_group_opaque: bind_group("color_depth_cloud_opaque", ubo_opaque),
                bind_group_outline: bind_group("color_depth_cloud_outline", ubo_outline),
                render_outline_mask: cloud.outline_mask_id.is_some(),
            });
        }
        Ok(Self { instances })
    }
}

pub struct ColorDepthCloudRenderer {
    render_pipeline_color: GpuRenderPipelineHandle,
    render_pipeline_picking_layer: GpuRenderPipelineHandle,
    render_pipeline_outline_mask: GpuRenderPipelineHandle,
    bind_group_layout: GpuBindGroupLayoutHandle,
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl Renderer for ColorDepthCloudRenderer {
    type RendererDrawData = ColorDepthCloudDrawData;

    fn create_renderer(ctx: &RenderContext) -> Self {
        re_tracing::profile_function!();
        register_shader();
        let render_pipelines = &ctx.gpu_resources.render_pipelines;
        let bind_group_layout = ctx.gpu_resources.bind_group_layouts.get_or_create(
            &ctx.device,
            &BindGroupLayoutDesc {
                label: "color_depth_cloud_bg_layout".into(),
                entries: vec![
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: (size_of::<ColorDepthCloudInfoUbo>() as u64)
                                .try_into()
                                .ok(),
                        },
                        count: None,
                    },
                    texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                    texture_entry(2, wgpu::TextureSampleType::Sint),
                    texture_entry(3, wgpu::TextureSampleType::Uint),
                    // The colour frame: read with `textureLoad`, so no sampler and no filtering.
                    texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                ],
            },
        );
        let pipeline_layout = ctx.gpu_resources.pipeline_layouts.get_or_create(
            ctx,
            &PipelineLayoutDesc {
                label: "color_depth_cloud_rp_layout".into(),
                entries: vec![ctx.global_bindings.layout, bind_group_layout],
            },
        );
        let shader_module = ctx.gpu_resources.shader_modules.get_or_create(
            ctx,
            &ShaderModuleDesc {
                label: "color_depth_cloud".into(),
                source: SHADER_PATH.into(),
                extra_workaround_replacements: Vec::new(),
            },
        );
        let color = RenderPipelineDesc {
            label: "ColorDepthCloudRenderer::render_pipeline_color".into(),
            pipeline_layout,
            vertex_entrypoint: "vs_main".into(),
            vertex_handle: shader_module,
            fragment_entrypoint: "fs_main".into(),
            fragment_handle: shader_module,
            vertex_buffers: smallvec![],
            render_targets: smallvec![Some(ViewBuilder::MAIN_TARGET_ALPHA_TO_COVERAGE_COLOR_STATE)],
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(ViewBuilder::MAIN_TARGET_DEFAULT_DEPTH_STATE),
            multisample: ViewBuilder::main_target_default_msaa_state(ctx.render_config(), true),
        };
        let render_pipeline_color = render_pipelines.get_or_create(ctx, &color);
        let render_pipeline_picking_layer = render_pipelines.get_or_create(
            ctx,
            &RenderPipelineDesc {
                label: "ColorDepthCloudRenderer::render_pipeline_picking_layer".into(),
                fragment_entrypoint: "fs_main_picking_layer".into(),
                render_targets: smallvec![Some(PickingLayerProcessor::PICKING_LAYER_FORMAT.into())],
                depth_stencil: PickingLayerProcessor::PICKING_LAYER_DEPTH_STATE,
                multisample: PickingLayerProcessor::PICKING_LAYER_MSAA_STATE,
                ..color.clone()
            },
        );
        let render_pipeline_outline_mask = render_pipelines.get_or_create(
            ctx,
            &RenderPipelineDesc {
                label: "ColorDepthCloudRenderer::render_pipeline_outline_mask".into(),
                fragment_entrypoint: "fs_main_outline_mask".into(),
                render_targets: smallvec![Some(OutlineMaskProcessor::MASK_FORMAT.into())],
                depth_stencil: OutlineMaskProcessor::MASK_DEPTH_STATE,
                // Alpha to coverage doesn't work with the mask integer target.
                multisample: OutlineMaskProcessor::mask_default_msaa_state(ctx.device_caps().tier),
                ..color
            },
        );
        Self {
            render_pipeline_color,
            render_pipeline_picking_layer,
            render_pipeline_outline_mask,
            bind_group_layout,
        }
    }

    fn draw(
        &self,
        render_pipelines: &GpuRenderPipelinePoolAccessor<'_>,
        phase: DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        draw_instructions: &[DrawInstruction<'_, Self::RendererDrawData>],
    ) -> Result<(), DrawError> {
        re_tracing::profile_function!();
        let pipeline = match phase {
            DrawPhase::Opaque => self.render_pipeline_color,
            DrawPhase::PickingLayer => self.render_pipeline_picking_layer,
            DrawPhase::OutlineMask => self.render_pipeline_outline_mask,
            _ => unreachable!("We were called on a phase we weren't subscribed to: {phase:?}"),
        };
        pass.set_pipeline(render_pipelines.get(pipeline)?);
        for DrawInstruction {
            draw_data,
            drawables,
        } in draw_instructions
        {
            for drawable in *drawables {
                let instance = &draw_data.instances[drawable.draw_data_payload as usize];
                let bind_group = match phase {
                    DrawPhase::OutlineMask => &instance.bind_group_outline,
                    _ => &instance.bind_group_opaque,
                };
                pass.set_bind_group(1, bind_group, &[]);
                pass.draw(0..instance.num_points * 6, 0..1);
            }
        }
        Ok(())
    }
}

/// Put the shader into `re_renderer`'s virtual file system once, beside Rerun's shaders.
fn register_shader() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        use re_renderer::FileSystem as _;
        re_renderer::get_filesystem()
            .create_file(
                SHADER_PATH,
                include_str!("../shader/color_depth_cloud.wgsl").into(),
            )
            .expect("register color_depth_cloud.wgsl");
    });
}

#[cfg(test)]
mod tests {
    use super::ColorDepthCloudInfoUbo;

    /// The uniform keeps Rerun's depth-cloud layout: one 256-byte block, `color_source` in the stock padding slot.
    #[test]
    fn the_uniform_keeps_the_stock_layout() {
        assert_eq!(size_of::<ColorDepthCloudInfoUbo>(), 256);
        assert_eq!(
            std::mem::offset_of!(ColorDepthCloudInfoUbo, color_source),
            64 + 48 + 16 + 16 + 12
        );
    }
}
