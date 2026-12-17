//! Device-lifetime modules and pipelines; allocation paths never compile shaders.
use crate::gpu::{Kernel, module, pipeline};

pub(crate) const TILE_WIDTH: u32 = 16;

pub(crate) const WG: u32 = 256;

pub(crate) const ELEMENTS_PER_THREAD: u32 = 4;

pub(crate) const BLOCK_SIZE: u32 = WG * ELEMENTS_PER_THREAD;

pub(crate) const BITS_PER_PASS: u32 = 4;

pub(crate) const BIN_COUNT: u32 = 1 << BITS_PER_PASS;

pub(crate) const CHECKS_PER_ITER: u32 = 8;

/// Every module; `subgroups` selects the scan helpers (see `shader::resolve_variant`).
pub(crate) fn sources(subgroups: bool) -> [String; 15] {
    [
        "project.wgsl",
        "map.wgsl",
        "raster.wgsl",
        "scan.wgsl",
        "sort.wgsl",
        "dispatch.wgsl",
        "hexel_project.wgsl",
        "hexel_map.wgsl",
        "hexel_raster.wgsl",
        "image_project.wgsl",
        "image_map.wgsl",
        "image_raster.wgsl",
        "sog_dequant.wgsl",
        "trigs_deform.wgsl",
        "asog_motion.wgsl",
    ]
    .map(|name| crate::shader::resolve_variant(name, subgroups))
}

const U: wgpu::BindingType = wgpu::BindingType::Buffer {
    ty: wgpu::BufferBindingType::Uniform,
    has_dynamic_offset: false,
    min_binding_size: None,
};

const R: wgpu::BindingType = wgpu::BindingType::Buffer {
    ty: wgpu::BufferBindingType::Storage { read_only: true },
    has_dynamic_offset: false,
    min_binding_size: None,
};

pub(crate) const W: wgpu::BindingType = wgpu::BindingType::Buffer {
    ty: wgpu::BufferBindingType::Storage { read_only: false },
    has_dynamic_offset: false,
    min_binding_size: None,
};

const COLOR: wgpu::BindingType = wgpu::BindingType::StorageTexture {
    access: wgpu::StorageTextureAccess::WriteOnly,
    format: wgpu::TextureFormat::Rgba8Unorm,
    view_dimension: wgpu::TextureViewDimension::D2,
};

const DEPTH: wgpu::BindingType = wgpu::BindingType::StorageTexture {
    access: wgpu::StorageTextureAccess::WriteOnly,
    format: wgpu::TextureFormat::R32Float,
    view_dimension: wgpu::TextureViewDimension::D2,
};

const ID: wgpu::BindingType = wgpu::BindingType::StorageTexture {
    access: wgpu::StorageTextureAccess::WriteOnly,
    format: wgpu::TextureFormat::R32Uint,
    view_dimension: wgpu::TextureViewDimension::D2,
};

pub(crate) fn bindings(entry: &str) -> &'static [(u32, wgpu::BindingType)] {
    match entry {
        "project_forward" => &[
            (0, U),
            (1, R),
            (2, R),
            (3, R),
            (4, W),
            (5, W),
            (6, W),
            (8, W),
            (9, R),
            (10, U),
        ],
        "gather" => &[(1, R), (2, R), (3, R), (4, W)],
        "map_tiles" => &[(0, U), (1, R), (2, R), (5, R), (6, R), (7, W), (8, W)],
        "tile_offsets" => &[(0, U), (1, R), (7, W), (9, W)],
        "raster_float" => &[(0, U), (1, R), (2, R), (3, R), (4, W), (7, R)],
        "raster_packed" => &[(0, U), (1, R), (2, R), (3, R), (5, W), (7, R)],
        "raster_texture" => &[(0, U), (1, R), (2, R), (3, R), (6, COLOR), (7, R)],
        "raster_texture_depth" => &[
            (0, U),
            (1, R),
            (2, R),
            (3, R),
            (6, COLOR),
            (7, R),
            (8, DEPTH),
            (12, ID),
        ],
        "hexel_forward" | "image_forward" => &[(0, U), (1, R), (4, W), (5, W), (6, W), (8, W)],
        "raster_surface" => &[
            (0, U),
            (1, R),
            (2, R),
            (3, R),
            (4, W),
            (7, R),
            (9, W),
            (10, W),
        ],
        "scan" => &[(0, R), (1, R), (2, W), (3, W), (4, U)],
        "add_offsets" => &[(0, R), (1, R), (2, W), (4, U)],
        "count_keys" => &[(0, R), (1, R), (3, W), (7, U)],
        "reduce_counts" | "scan_add" => &[(0, R), (3, W), (4, W), (7, U)],
        "scan_counts" => &[(0, R), (4, W), (7, U)],
        "scatter" => &[(0, R), (1, R), (2, R), (3, W), (5, W), (6, W), (7, U)],
        "prepare" => &[(0, R), (1, R), (2, W)],
        "sog_dequant" => &[(0, U), (1, R), (2, R), (3, W), (4, W), (5, W)],
        "trigs_deform" => &[(0, U), (1, R), (2, R), (3, R), (4, W), (5, W)],
        "asog_motion_dequant" => &[(0, U), (1, R), (2, R), (3, W)],
        _ => unreachable!("unknown gsplat kernel: {entry}"),
    }
}

/// Kernels that depend on the primitive; the sort, scan and tile-range kernels are shared.
pub(crate) struct Stages {
    pub forward: Kernel,
    pub map_tiles: Kernel,
    /// Rasterizers in `RasterKind` order; `None` where unsupported.
    rasters: [Option<Kernel>; 5],
}

impl Stages {
    pub fn raster(&self, kind: crate::output::RasterKind) -> Result<&Kernel, crate::Error> {
        self.rasters[kind as usize]
            .as_ref()
            .ok_or(crate::Error::Input(
                "this primitive has no such render target",
            ))
    }
}

pub(crate) struct Kernels {
    planes: std::sync::OnceLock<Kernel>,
    pub splats: Stages,
    pub hexels: Stages,
    pub images: Stages,
    pub gather: Kernel,
    pub tile_offsets: Kernel,
    pub scan: Kernel,
    pub add_offsets: Kernel,
    pub count_keys: Kernel,
    pub reduce_counts: Kernel,
    pub scan_counts: Kernel,
    pub scan_add: Kernel,
    pub scatter: Kernel,
    pub prepare: Kernel,
    /// SOG / ASOG de-quantisation at load (`sog_dequant.wgsl`).
    pub sog_dequant: Kernel,
    /// Motion pre-pass per time change (`trigs_deform.wgsl`).
    pub trigs_deform: Kernel,
    /// ASOG motion de-quantisation at load (`asog_motion.wgsl`).
    pub asog_motion: Kernel,
}

/// Raster entry points in `RasterKind` order; every primitive module declares all of them.
const RASTERS: [&str; 5] = [
    "raster_float",
    "raster_packed",
    "raster_texture",
    "raster_texture_depth",
    "raster_surface",
];

impl Kernels {
    pub fn planes(&self, device: &wgpu::Device) -> &Kernel {
        self.planes.get_or_init(|| {
            let source = crate::shader::resolve_variant("planes.wgsl", false);
            pipeline(
                device,
                &module(device, &source),
                "raster_planes",
                &[(0, U), (1, R), (2, R), (3, R), (5, W), (7, R), (11, R)],
            )
        })
    }
    /// Pipelines for the device: the subgroup scan and sort where `SUBGROUP` is enabled, the
    /// workgroup-memory variant otherwise (same results; WebGPU without "subgroups").
    pub fn new(device: &wgpu::Device) -> Self {
        let subgroups = device.features().contains(wgpu::Features::SUBGROUP);
        let [
            projection,
            mapping,
            raster,
            scan,
            sort,
            prepare,
            hexel_projection,
            hexel_mapping,
            hexel_raster,
            image_projection,
            image_mapping,
            image_raster,
            sog,
            deform,
            asog_motion,
        ] = sources(subgroups).map(|s| module(device, &s));
        let kernel = |module: &wgpu::ShaderModule, entry: &str| {
            pipeline(device, module, entry, bindings(entry))
        };
        // 2D fits keep only the float and packed targets.
        let stages = |project, forward, map, raster: &wgpu::ShaderModule, targets: usize| Stages {
            forward: kernel(project, forward),
            map_tiles: kernel(map, "map_tiles"),
            rasters: std::array::from_fn(|i| (i < targets).then(|| kernel(raster, RASTERS[i]))),
        };
        Self {
            planes: Default::default(),
            splats: stages(
                &projection,
                "project_forward",
                &mapping,
                &raster,
                RASTERS.len(),
            ),
            hexels: stages(
                &hexel_projection,
                "hexel_forward",
                &hexel_mapping,
                &hexel_raster,
                RASTERS.len(),
            ),
            images: stages(
                &image_projection,
                "image_forward",
                &image_mapping,
                &image_raster,
                2,
            ),
            gather: kernel(&mapping, "gather"),
            tile_offsets: kernel(&mapping, "tile_offsets"),
            scan: kernel(&scan, "scan"),
            add_offsets: kernel(&scan, "add_offsets"),
            count_keys: kernel(&sort, "count_keys"),
            reduce_counts: kernel(&sort, "reduce_counts"),
            scan_counts: kernel(&sort, "scan_counts"),
            scan_add: kernel(&sort, "scan_add"),
            scatter: kernel(&sort, "scatter"),
            prepare: kernel(&prepare, "prepare"),
            sog_dequant: kernel(&sog, "sog_dequant"),
            trigs_deform: kernel(&deform, "trigs_deform"),
            asog_motion: kernel(&asog_motion, "asog_motion_dequant"),
        }
    }

    pub fn stages(&self, scene: &crate::Scene) -> &Stages {
        use crate::scene::Inputs;
        match scene.inputs {
            Inputs::Splats { .. } => &self.splats,
            Inputs::Hexels {
                variant: crate::HexelVariant::Image,
                ..
            } => &self.images,
            Inputs::Hexels { .. } => &self.hexels,
        }
    }

    /// Rebuild the splat rasterizers from `source`, a patched `raster.wgsl` (tests).
    #[cfg(test)]
    pub fn set_splat_raster(&mut self, device: &wgpu::Device, source: &str) {
        let raster = module(device, source);
        self.splats.rasters =
            RASTERS.map(|entry| Some(pipeline(device, &raster, entry, bindings(entry))));
    }

    /// Rebuild the splat projection and tile mapping from `project` and `map`, a patched `project.wgsl`
    /// and `map.wgsl` (tests).
    #[cfg(test)]
    pub fn set_splat_tiles(&mut self, device: &wgpu::Device, project: &str, map: &str) {
        let kernel = |source: &str, entry: &str| {
            pipeline(device, &module(device, source), entry, bindings(entry))
        };
        self.splats.forward = kernel(project, "project_forward");
        self.splats.map_tiles = kernel(map, "map_tiles");
    }
}

#[cfg(test)]
mod tests {
    /// The viewer asks WebGPU default limits: no stage may declare a 9th storage buffer (the GPU test device takes
    /// the adapter's limits, so the GPU tests would not catch it).
    #[test]
    fn no_entry_point_declares_more_than_eight_storage_buffers() {
        for source in super::sources(true) {
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            for entry in &module.entry_points {
                let storage = super::bindings(&entry.name)
                    .iter()
                    .filter(|(_, ty)| {
                        matches!(
                            ty,
                            wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { .. },
                                ..
                            }
                        )
                    })
                    .count();
                assert!(
                    storage <= 8,
                    "{} declares {storage} storage buffers",
                    entry.name
                );
            }
        }
    }

    #[test]
    fn every_native_shader_validates_with_naga() {
        for source in super::sources(true)
            .into_iter()
            .chain(super::sources(false))
        {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
            for (index, entry) in module.entry_points.iter().enumerate() {
                let mut used: Vec<_> = module
                    .global_variables
                    .iter()
                    .filter_map(|(handle, variable)| {
                        variable
                            .binding
                            .as_ref()
                            .filter(|_| !info.get_entry_point(index)[handle].is_empty())
                            .map(|binding| binding.binding)
                    })
                    .collect();
                used.sort_unstable();
                let declared: Vec<_> = super::bindings(&entry.name)
                    .iter()
                    .map(|(binding, _)| *binding)
                    .collect();
                assert_eq!(used, declared, "{} layout bindings", entry.name);
            }
            let mut layout = naga::proc::Layouter::default();
            layout.update(module.to_ctx()).unwrap();
            for (handle, ty) in module.types.iter() {
                if ty.name.as_deref() == Some("Uniforms") {
                    assert_eq!(layout[handle].size, 256);
                }
                if ty.name.as_deref() == Some("RunList") {
                    assert_eq!(layout[handle].size as usize, crate::lod::RUN_UNIFORM_BYTES);
                }
                if ty.name.as_deref() == Some("Splat") {
                    assert_eq!(layout[handle].size, 40);
                }
                if ty.name.as_deref() == Some("Hexel") {
                    assert_eq!(layout[handle].size, 84);
                }
                if ty.name.as_deref() == Some("ImageHexel") {
                    assert_eq!(layout[handle].size, 64);
                }
            }
            let workgroup_bytes: u32 = module
                .global_variables
                .iter()
                .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
                .map(|(_, variable)| layout[variable.ty].size)
                .sum();
            assert!(
                workgroup_bytes <= crate::device_caps::REQUIRED_WORKGROUP_STORAGE_BYTES,
                "shader needs {workgroup_bytes} workgroup bytes, exceeding the device guard"
            );
        }
    }
}
