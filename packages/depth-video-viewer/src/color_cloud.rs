//! Depth cloud coloured from a registered colour frame (`DepthVideoStream:color_reference` in 3D).
//! Port of Rerun 0.46.1's `re_renderer::renderer::depth_cloud` with one extra texture binding.

use re_renderer::external::{bytemuck, smallvec::smallvec, wgpu};
use re_renderer::renderer::{
    DepthCloud, DrawData, DrawDataDrawable, DrawError, DrawInstruction, DrawableCollectionViewInfo,
    Renderer,
};
use re_renderer::resource_managers::GpuTexture2D;
use re_renderer::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, DrawPhase, DrawableCollector, GpuBindGroup,
    GpuBindGroupLayoutHandle, GpuRenderPipelineHandle, GpuRenderPipelinePoolAccessor,
    OutlineMaskProcessor, PickingLayerObjectId, PickingLayerProcessor, PipelineLayoutDesc,
    RenderContext, RenderPipelineDesc, ShaderModuleDesc, ViewBuilder,
    create_and_fill_uniform_buffer_batch, wgpu_buffer_types,
};
use re_viewer::external::re_renderer;
use std::sync::OnceLock;

const SHADER_PATH: &str = "shader/color_depth_cloud.wgsl";
const SAMPLE_TYPE_FLOAT: u32 = 1;
const SAMPLE_TYPE_SINT: u32 = 2;
const SAMPLE_TYPE_UINT: u32 = 3;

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
    _row_padding: [f32; 1],
    _end_padding: [wgpu_buffer_types::PaddingRow; 16 - 4 - 3 - 1 - 1 - 1],
}

pub struct ColorDepthCloud {
    pub cloud: DepthCloud,
    pub color_texture: GpuTexture2D,
}

#[derive(thiserror::Error, Debug)]
pub enum ColorDepthCloudError {
    #[error("Depth texture format not supported: {0:?} - use float or integer textures instead.")]
    DepthTextureFormat(wgpu::TextureFormat),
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
        for (index, inst) in self.instances.iter().enumerate() {
            let d = DrawDataDrawable::from_world_position(
                view_info,
                inst.sorting_world_position,
                index as u32,
            );
            collector.add_drawable(DrawPhase::Opaque | DrawPhase::PickingLayer, d);
            if inst.render_outline_mask {
                collector.add_drawable(DrawPhase::OutlineMask, d);
            }
        }
    }
}

impl ColorDepthCloudDrawData {
    pub fn new(
        ctx: &RenderContext,
        clouds: &[ColorDepthCloud],
        outline_boost: f32,
    ) -> Result<Self, ColorDepthCloudError> {
        re_tracing::profile_function!();
        let layout = ctx.renderer::<ColorDepthCloudRenderer>()?.bind_group_layout;
        if clouds.is_empty() {
            return Ok(Self {
                instances: Vec::new(),
            });
        }
        let sample_types: Vec<u32> = clouds
            .iter()
            .map(
                |c| match c.cloud.depth_texture.format().sample_type(None, None) {
                    Some(wgpu::TextureSampleType::Float { .. }) => Ok(SAMPLE_TYPE_FLOAT),
                    Some(wgpu::TextureSampleType::Sint) => Ok(SAMPLE_TYPE_SINT),
                    Some(wgpu::TextureSampleType::Uint) => Ok(SAMPLE_TYPE_UINT),
                    _ => Err(ColorDepthCloudError::DepthTextureFormat(
                        c.cloud.depth_texture.format(),
                    )),
                },
            )
            .collect::<Result<_, _>>()?;
        let make_ubos = |boost: f32| {
            let iter = clouds
                .iter()
                .zip(&sample_types)
                .map(move |(c, &sample_type)| {
                    let cl = &c.cloud;
                    ColorDepthCloudInfoUbo {
                        world_from_rdf: cl.world_from_rdf.into(),
                        depth_camera_intrinsics: cl.depth_camera_intrinsics.into(),
                        outline_mask_id: cl.outline_mask_id.0.unwrap_or_default().into(),
                        picking_layer_object_id: cl.picking_object_id,
                        world_depth_from_texture_depth: cl.world_depth_from_texture_depth,
                        point_radius_from_world_depth: cl.point_radius_from_world_depth,
                        min_max_depth_in_world: cl.min_max_depth_in_world,
                        colormap: cl.colormap as u32,
                        sample_type,
                        radius_boost_in_ui_points: boost,
                        _row_padding: Default::default(),
                        _end_padding: Default::default(),
                    }
                });
            create_and_fill_uniform_buffer_batch(ctx, "color_depth_cloud_ubos".into(), iter)
        };
        let (outline_ubos, opaque_ubos) = (make_ubos(outline_boost), make_ubos(0.0));
        let mut instances = Vec::with_capacity(clouds.len());
        for (((entry, &sample_type), ubo_outline), ubo_opaque) in clouds
            .iter()
            .zip(&sample_types)
            .zip(outline_ubos)
            .zip(opaque_ubos)
        {
            let ColorDepthCloud {
                cloud,
                color_texture,
            } = entry;
            let mut tf = ctx.texture_manager_2d.zeroed_texture_float().handle;
            let mut ts = ctx.texture_manager_2d.zeroed_texture_sint().handle;
            let mut tu = ctx.texture_manager_2d.zeroed_texture_uint().handle;
            match sample_type {
                SAMPLE_TYPE_FLOAT => tf = cloud.depth_texture.handle,
                SAMPLE_TYPE_SINT => ts = cloud.depth_texture.handle,
                _ => tu = cloud.depth_texture.handle,
            }
            let alloc_bg = |label: &str, ubo: BindGroupEntry| {
                let entries = smallvec![
                    ubo,
                    BindGroupEntry::DefaultTextureView(tf),
                    BindGroupEntry::DefaultTextureView(ts),
                    BindGroupEntry::DefaultTextureView(tu),
                    BindGroupEntry::DefaultTextureView(color_texture.handle),
                ];
                let desc = BindGroupDesc {
                    label: label.into(),
                    entries,
                    layout,
                };
                ctx.gpu_resources
                    .bind_groups
                    .alloc(&ctx.device, &ctx.gpu_resources, &desc)
            };
            instances.push(Instance {
                sorting_world_position: cloud.world_from_rdf.translation,
                num_points: cloud.depth_dimensions.x * cloud.depth_dimensions.y,
                bind_group_opaque: alloc_bg("color_depth_cloud_opaque", ubo_opaque),
                bind_group_outline: alloc_bg("color_depth_cloud_outline", ubo_outline),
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

impl Renderer for ColorDepthCloudRenderer {
    type RendererDrawData = ColorDepthCloudDrawData;

    fn create_renderer(ctx: &RenderContext) -> Self {
        re_tracing::profile_function!();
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
        let tex_entry = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let ubo_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: (size_of::<ColorDepthCloudInfoUbo>() as u64).try_into().ok(),
            },
            count: None,
        };
        let bg_desc = BindGroupLayoutDesc {
            label: "color_depth_cloud_bg_layout".into(),
            entries: vec![
                ubo_entry,
                tex_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                tex_entry(2, wgpu::TextureSampleType::Sint),
                tex_entry(3, wgpu::TextureSampleType::Uint),
                tex_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        };
        let bind_group_layout = ctx
            .gpu_resources
            .bind_group_layouts
            .get_or_create(&ctx.device, &bg_desc);
        let pipeline_layout = ctx.gpu_resources.pipeline_layouts.get_or_create(
            ctx,
            &PipelineLayoutDesc {
                label: "color_depth_cloud_rp_layout".into(),
                entries: vec![ctx.global_bindings.layout, bind_group_layout],
            },
        );
        let shader = ctx.gpu_resources.shader_modules.get_or_create(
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
            vertex_handle: shader,
            fragment_entrypoint: "fs_main".into(),
            fragment_handle: shader,
            vertex_buffers: smallvec![],
            render_targets: smallvec![Some(ViewBuilder::MAIN_TARGET_ALPHA_TO_COVERAGE_COLOR_STATE)],
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(ViewBuilder::MAIN_TARGET_DEFAULT_DEPTH_STATE),
            multisample: ViewBuilder::main_target_default_msaa_state(ctx.render_config(), true),
        };
        let rps = &ctx.gpu_resources.render_pipelines;
        let render_pipeline_color = rps.get_or_create(ctx, &color);
        let render_pipeline_picking_layer = rps.get_or_create(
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
        let render_pipeline_outline_mask = rps.get_or_create(
            ctx,
            &RenderPipelineDesc {
                label: "ColorDepthCloudRenderer::render_pipeline_outline_mask".into(),
                fragment_entrypoint: "fs_main_outline_mask".into(),
                render_targets: smallvec![Some(OutlineMaskProcessor::MASK_FORMAT.into())],
                depth_stencil: OutlineMaskProcessor::MASK_DEPTH_STATE,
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
            _ => unreachable!("unexpected draw phase: {phase:?}"),
        };
        pass.set_pipeline(render_pipelines.get(pipeline)?);
        for DrawInstruction {
            draw_data,
            drawables,
        } in draw_instructions
        {
            for d in *drawables {
                let inst = &draw_data.instances[d.draw_data_payload as usize];
                let bg = if phase == DrawPhase::OutlineMask {
                    &inst.bind_group_outline
                } else {
                    &inst.bind_group_opaque
                };
                pass.set_bind_group(1, bg, &[]);
                pass.draw(0..inst.num_points * 6, 0..1);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::ColorDepthCloudInfoUbo;

    #[test]
    fn the_uniform_keeps_the_stock_layout() {
        assert_eq!(size_of::<ColorDepthCloudInfoUbo>(), 256);
        assert_eq!(
            std::mem::offset_of!(ColorDepthCloudInfoUbo, radius_boost_in_ui_points),
            64 + 48 + 16 + 16 + 8
        );
    }
}
