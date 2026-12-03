//! The GPU lens (`lens_model_project` in `re_renderer`'s patched `shader/utils/lens.wgsl`) against the CPU reference
//! (`Lens::project`, kornia-staging-3d in f64), for every model family `Lens::gpu` packs, with real calibrations.
//!
//! Each case runs about 1,000 rays through a compute shader that wraps the WGSL function as is: angles up to 180
//! degrees at every azimuth, points behind the camera, on the plane z = 0, rays a hair either side of the domain's edge,
//! ranges from 1 cm to 10 km, and NaN / inf inputs. Checks:
//! - validity matches the CPU on every ray, except rays within 1e-5 rad of the domain's edge angle;
//! - where both are valid, pixels on or near the image (within half an image of it) agree to 1e-3 px; pixels far off the
//!   image (which the viewer never draws) agree to a relative 1e-5.
//!
//! The test also checks that the shaders that draw through the lens parse, validate and translate to GLSL ES 3.0
//! (WebGL2) with naga.
//!
//! Needs the prepared Rerun tree (`pixi run -e canonical-viewer-dev canonical-viewer-prepare`) and, for the parity
//! cases, a GPU adapter (Vulkan or Metal); either missing skips the test with a message.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use lens_viewer::contract::Lens;
use re_viewer::external::re_renderer::external::wgpu;
use wgpu::naga;

/// `re_renderer`'s shader directory in the prepared, patched Rerun tree.
fn shader_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../canonical-viewer/target/patch/rerun-0.44.0/crates/ui_tools/re_renderer/shader");
    if dir.join("utils/lens.wgsl").is_file() {
        Some(dir)
    } else {
        eprintln!(
            "SKIPPED: no prepared Rerun tree at {} (run canonical-viewer-prepare)",
            dir.display()
        );
        None
    }
}

/// Runs a future to completion by polling it (wgpu's native futures are ready once the device has been polled).
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

static GPU: LazyLock<Option<(wgpu::Device, wgpu::Queue)>> = LazyLock::new(|| {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = match block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })) {
        Ok(adapter) => adapter,
        Err(err) => {
            eprintln!("SKIPPED: no GPU adapter ({err})");
            return None;
        }
    };
    eprintln!("GPU adapter: {:?}", adapter.get_info());
    block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
});

/// `lens_model_project` over `points` on the GPU: `[x, y, valid]` per point.
fn gpu_project(lens: &[[f32; 4]; 7], points: &[[f32; 3]]) -> Option<Vec<[f32; 3]>> {
    use wgpu::util::DeviceExt as _;
    let (device, queue) = GPU.as_ref()?;
    let lens_wgsl = std::fs::read_to_string(shader_dir()?.join("utils/lens.wgsl")).ok()?;
    let source = format!(
        "{lens_wgsl}\n\
         @group(0) @binding(0) var<uniform> lens: GpuLens;\n\
         @group(0) @binding(1) var<storage, read> points: array<vec4f>;\n\
         @group(0) @binding(2) var<storage, read_write> pixels: array<vec4f>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(global_invocation_id) id: vec3u) {{\n\
             if id.x >= arrayLength(&points) {{ return; }}\n\
             pixels[id.x] = vec4f(lens_model_project(lens, points[id.x].xyz), 0.0);\n\
         }}\n"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lens parity"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lens parity"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &bytes(lens.as_flattened()),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let input: Vec<f32> = points
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 0.0])
        .collect();
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &bytes(&input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (points.len() * 16) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(points.len().div_ceil(64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |result| {
        result.expect("map the readback buffer");
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(30)),
        })
        .expect("GPU work finishes");
    let data = readback.get_mapped_range(..).expect("mapped");
    let values: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some(
        values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| [v[0], v[1], v[2]])
            .collect(),
    )
}

/// A real calibration: `fx fy cx cy`, model, coefficients, image size.
struct Case {
    name: &'static str,
    k: [f64; 4],
    model: &'static str,
    coefficients: &'static [f64],
    size: [f64; 2],
}

/// The angle off the optical axis where the lens's domain ends (the 1e-5 rad band around it may disagree), from the
/// packed domain limit.
fn edge_angle(gpu: &[[f32; 4]; 7]) -> f64 {
    let [_, _, model, domain] = gpu[1].map(f64::from);
    match model as u32 {
        1 => domain,
        2 => domain.sqrt().atan(),
        3 => (-domain).acos(),
        4 => domain.acos(),
        other => panic!("model {other}"),
    }
}

/// About 1,000 camera-frame points: a fan from 0 to 180 degrees at 24 azimuths and three ranges, rays either side of
/// the domain's edge (and of 90 degrees), the axis both ways, z = 0, tiny and huge ranges, NaN and inf.
fn rays(edge: f64) -> Vec<[f64; 3]> {
    let ray = |theta: f64, phi: f64, range: f64| {
        [
            range * theta.sin() * phi.cos(),
            range * theta.sin() * phi.sin(),
            range * theta.cos(),
        ]
    };
    let mut rays = Vec::new();
    for t in 0..=36 {
        for a in 0..24 {
            let phi = f64::from(a) * 15.0_f64.to_radians() + 0.1;
            let range = [0.3, 2.0, 40.0][(t + a) as usize % 3];
            rays.push(ray(f64::from(t) * 5.0_f64.to_radians(), phi, range));
        }
    }
    for offset in [
        -1e-2, -1e-3, -1e-4, -2e-5, -1e-6, 1e-6, 2e-5, 1e-4, 1e-3, 1e-2,
    ] {
        for a in 0..8 {
            let phi = f64::from(a) * 45.0_f64.to_radians() + 0.3;
            rays.push(ray(edge + offset, phi, 1.5));
            rays.push(ray(std::f64::consts::FRAC_PI_2 + offset, phi, 1.5));
        }
    }
    rays.extend([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.7, 0.7, 0.0],
        [0.01, 0.02, 0.05],
        [3e3, -2e3, 1e4],
        [1e-3, 1e-3, 1e-2],
        [f64::NAN, 0.0, 1.0],
        [0.0, f64::NAN, 1.0],
        [0.0, 0.0, f64::NAN],
        [f64::INFINITY, 0.0, 1.0],
        [0.0, 0.0, f64::INFINITY],
        [0.0, 0.0, f64::NEG_INFINITY],
    ]);
    // Every point as the GPU sees it, so both sides project the same input.
    rays.into_iter()
        .map(|p| p.map(|c| f64::from(c as f32)))
        .collect()
}

/// Runs a case; returns `(rays, edge-band validity disagreements, max error in px near the image, max relative error
/// off it)`, or `None` when skipped.
fn check(case: &Case) -> Option<(usize, usize, f64, f64)> {
    let lens = Lens::new(case.k, case.model, case.coefficients).expect(case.name);
    let packed = lens.gpu(case.size).expect(case.name);
    let edge = edge_angle(&packed);
    let points = rays(edge);
    let f32_points: Vec<[f32; 3]> = points.iter().map(|p| p.map(|c| c as f32)).collect();
    let gpu = gpu_project(&packed, &f32_points)?;
    let [w, h] = case.size;
    let (mut band, mut near, mut far) = (0, 0.0_f64, 0.0_f64);
    let mut failures = Vec::new();
    for (p, g) in points.iter().zip(&gpu) {
        let cpu = lens.project(*p);
        let gpu_valid = g[2] > 0.5;
        if cpu.is_some() != gpu_valid {
            let theta = p[0].hypot(p[1]).atan2(p[2]);
            if (theta - edge).abs() <= 1e-5 || (theta - std::f64::consts::FRAC_PI_2).abs() <= 1e-5 {
                band += 1;
                if std::env::var_os("LENS_PARITY_VERBOSE").is_some() {
                    eprintln!(
                        "  edge band: {p:?} theta {:.7} deg: CPU {cpu:?}, GPU {g:?}",
                        theta.to_degrees()
                    );
                }
            } else {
                failures.push(format!(
                    "{p:?} (theta {:.6} deg, edge {:.6} deg): CPU {cpu:?}, GPU {g:?}",
                    theta.to_degrees(),
                    edge.to_degrees()
                ));
            }
            continue;
        }
        let Some([u, v]) = cpu else { continue };
        let error = (f64::from(g[0]) - u).hypot(f64::from(g[1]) - v);
        if (-0.5 * w..=1.5 * w).contains(&u) && (-0.5 * h..=1.5 * h).contains(&v) {
            near = near.max(error);
            if error > 1e-3 {
                failures.push(format!("{p:?}: CPU {u} {v}, GPU {g:?}, {error} px"));
            }
        } else {
            let relative = error / u.hypot(v);
            far = far.max(relative);
            if relative > 1e-5 {
                failures.push(format!(
                    "{p:?}: CPU {u} {v}, GPU {g:?}, relative {relative}"
                ));
            }
        }
    }
    eprintln!(
        "{}: {} rays, {} valid on the CPU, {band} edge-band disagreements, max {near:.2e} px near the image, max \
         relative {far:.2e} off it",
        case.name,
        points.len(),
        points
            .iter()
            .filter(|p| lens.project(**p).is_some())
            .count()
    );
    assert!(
        failures.is_empty(),
        "{}: {} failures:\n{}",
        case.name,
        failures.len(),
        failures.join("\n")
    );
    Some((points.len(), band, near, far))
}

fn run(cases: &[Case]) {
    for case in cases {
        if check(case).is_none() {
            return;
        }
    }
}

#[test]
fn kannala_brandt_matches_the_cpu() {
    let f = 1000.0 / 195.0_f64.to_radians();
    run(&[
        // TartanAir fisheye: KB4 with zero coefficients, 195-degree field (KB4's branch runs to pi).
        Case {
            name: "TartanAir KB4",
            k: [f, f, 499.5, 499.5],
            model: "kannala_brandt",
            coefficients: &[0.0; 4],
            size: [1000.0, 1000.0],
        },
        // The same lens with fx != fy and an off-centre principal point.
        Case {
            name: "KB4 anisotropic, off-centre",
            k: [f, 0.97 * f, 471.3, 528.9],
            model: "kannala_brandt",
            coefficients: &[0.01, -0.002, 0.0003, -0.00002],
            size: [1000.0, 1000.0],
        },
        // UmeTrack Fisheye62 (front hemisphere, tangential terms).
        Case {
            name: "UmeTrack Fisheye62",
            k: [238.429, 237.849, 317.186, 240.955],
            model: "kannala_brandt",
            coefficients: &[
                -0.0166551,
                0.0859638,
                -0.0620953,
                0.0152333,
                -0.00315647,
                0.000653011,
                0.00192903,
                -0.000241623,
            ],
            size: [640.0, 480.0],
        },
    ]);
}

#[test]
fn brown_conrady_matches_the_cpu() {
    run(&[
        // SelfCap's 14-term rational lens with tilt (dataforge tests/test_selfcap.py).
        Case {
            name: "SelfCap Brown14",
            k: [572.2, 572.1, 648.4, 356.7],
            model: "brown_conrady",
            coefficients: &[
                5.53, 1.66, 8.6e-05, 1.9e-04, 0.0259, 5.9, 3.36, 0.226, 0.0, 0.0, 0.0, 0.0,
                -0.00158, 0.0067,
            ],
            size: [1280.0, 720.0],
        },
        // EuRoC cam0 (Brown4, radial fold at about 69 degrees).
        Case {
            name: "EuRoC Brown4",
            k: [458.6539916992, 457.2959899902, 367.2149963379, 248.375],
            model: "brown_conrady",
            coefficients: &[
                -0.2834081054,
                0.07395906746,
                0.0001935900073,
                1.761871135e-05,
            ],
            size: [752.0, 480.0],
        },
        // Every term non-zero: thin prism and tilt too.
        Case {
            name: "Brown14 all terms",
            k: [600.0, 590.0, 330.0, 250.0],
            model: "brown_conrady",
            coefficients: &[
                -0.3, 0.1, 0.001, -0.002, -0.01, 0.02, -0.01, 0.005, 0.002, -0.001, 0.0015, 0.0008,
                0.01, -0.02,
            ],
            size: [640.0, 480.0],
        },
    ]);
}

#[test]
fn double_sphere_matches_the_cpu() {
    run(&[
        // GenRobot (das_ego), alpha > 0.5: about a 200-degree field, rear rays included.
        Case {
            name: "GenRobot double sphere",
            k: [
                508.3254130426,
                509.8772917662,
                831.3277462404,
                668.4778376156,
            ],
            model: "double_sphere",
            coefficients: &[0.0004869995154, 0.5648301899],
            size: [1600.0, 1300.0],
        },
        // A Basalt-style calibration (xi < 0, alpha < 0.5).
        Case {
            name: "double sphere xi < 0",
            k: [349.7, 348.9, 365.2, 362.6],
            model: "double_sphere",
            coefficients: &[-0.2, 0.59],
            size: [752.0, 752.0],
        },
    ]);
}

#[test]
fn mei_matches_the_cpu() {
    run(&[
        // Insta360 X5 factory lens, V6 unified (gamma, not the Pinhole, is the focal).
        Case {
            name: "Insta360 X5 Mei V6",
            k: [
                1027.9614257812,
                1028.0457763672,
                1920.7650146484,
                1930.7626953125,
            ],
            model: "mei_v6_unified",
            coefficients: &[
                3083.884277,
                3084.137451,
                2.0,
                1.745329261,
                0.2425984293,
                1.331837773,
                0.03402104974,
                -4.604480743,
                0.0,
                -0.0007877600146,
                -0.001092090039,
                0.01341256965,
                0.003418140113,
                -0.005050660111,
                0.0007031700225,
                -0.008312949911,
                -0.002884649904,
            ],
            size: [3840.0, 3840.0],
        },
        // Insta360 X4 Air, V3 (posekit tests/test_mei_parity.py): V3's p1, p2 land in V6's swapped tangential slots.
        Case {
            name: "Insta360 X4 Air Mei V3",
            k: [1834.6, 1834.2, 960.242, 965.681],
            model: "mei_v3",
            coefficients: &[
                2.31494,
                1.7453292519943295,
                0.96273077,
                -2.06431413,
                4.31214333,
                0.00172895,
                -0.00121632,
            ],
            size: [1920.0, 1920.0],
        },
    ]);
}

#[test]
fn the_optical_axis_lands_on_the_principal_point_plus_a_half() {
    let lens = Lens::new([300.0, 290.0, 320.0, 240.0], "double_sphere", &[0.1, 0.6]).unwrap();
    let Some(pixels) = gpu_project(&lens.gpu([640.0, 480.0]).unwrap(), &[[0.0, 0.0, 1.0]]) else {
        return;
    };
    assert_eq!(pixels[0], [320.5, 240.5, 1.0]);
}

#[test]
fn a_unified_mei_lens_packs_the_pinhole_as_intrinsics_and_gamma_in_p4() {
    // The 2D view's affine copy of the camera frame uses the Pinhole (gamma / (1 + xi)); the Mei maths uses gamma.
    let lens = Lens::new(
        [250.0, 260.0, 100.0, 110.0],
        "mei_v3_unified",
        &[500.0, 520.0, 1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let packed = lens.gpu([200.0, 220.0]).unwrap();
    assert_eq!(packed[0], [250.0, 260.0, 100.0, 110.0]);
    // p4.w = -1: no logged field limit.
    assert_eq!(packed[6], [500.0, 520.0, 0.0, -1.0]);
    // And the GPU projects with gamma: u = cx + 0.5 + gamma sin(t) / (cos(t) + xi).
    let t = 0.4_f64;
    let Some(pixels) = gpu_project(&packed, &[[t.sin() as f32, 0.0, t.cos() as f32]]) else {
        return;
    };
    let expected = 100.5 + 500.0 * t.sin() / (t.cos() + 1.0);
    assert!(
        (f64::from(pixels[0][0]) - expected).abs() < 1e-3,
        "{pixels:?} vs {expected}"
    );
}

/// A [`re_viewer::external::re_renderer::FileSystem`] on `std::fs`, for resolving the shaders' `#import`s.
struct DiskFileSystem;

impl re_viewer::external::re_renderer::FileSystem for DiskFileSystem {
    fn read_to_string(
        &self,
        path: impl AsRef<Path>,
    ) -> anyhow::Result<std::borrow::Cow<'static, str>> {
        Ok(std::fs::read_to_string(path)?.into())
    }

    fn canonicalize(&self, path: impl AsRef<Path>) -> anyhow::Result<PathBuf> {
        Ok(std::fs::canonicalize(path)?)
    }

    fn exists(&self, path: impl AsRef<Path>) -> bool {
        path.as_ref().exists()
    }
}

/// Parses, validates and translates `shader` (with its `#import`s resolved) to GLSL ES 3.0 for WebGL2, every entry
/// point; returns the failures.
fn webgl2_failures(shader: &str) -> Option<Vec<String>> {
    use re_viewer::external::re_renderer::{FileResolver, SearchPath};
    let dir = shader_dir()?;
    let mut search_path = SearchPath::default();
    search_path.push(&dir);
    let resolver = FileResolver::with_search_path(DiskFileSystem, search_path);
    let source = resolver
        .populate(dir.join(shader))
        .unwrap_or_else(|err| panic!("{shader}: {err}"))
        .contents;
    assert!(
        source.contains("fn lens_model_project"),
        "{shader} does not import the lens"
    );
    let module = match naga::front::wgsl::parse_str(&source) {
        Ok(module) => module,
        Err(err) => return Some(vec![format!("{shader}: {}", err.emit_to_string(&source))]),
    };
    // What wgpu's GLES backend grants every WebGL2 device: f16 packing in f32 (`unpack2x16float`), nothing else.
    let info = match naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    {
        Ok(info) => info,
        Err(err) => return Some(vec![format!("{shader}: {}", err.emit_to_string(&source))]),
    };
    let options = naga::back::glsl::Options {
        version: naga::back::glsl::Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        ..Default::default()
    };
    let mut failures = Vec::new();
    for entry in &module.entry_points {
        let pipeline = naga::back::glsl::PipelineOptions {
            shader_stage: entry.stage,
            entry_point: entry.name.clone(),
            multiview: None,
        };
        let mut glsl = String::new();
        let result = naga::back::glsl::Writer::new(
            &mut glsl,
            &module,
            &info,
            &options,
            &pipeline,
            naga::proc::BoundsCheckPolicies::default(),
        )
        .and_then(|mut writer| writer.write());
        if let Err(err) = result {
            failures.push(format!("{shader} {}: {err}", entry.name));
        }
    }
    Some(failures)
}

#[test]
fn the_point_and_line_shaders_translate_to_webgl2() {
    for shader in ["point_cloud.wgsl", "lines.wgsl"] {
        let Some(failures) = webgl2_failures(shader) else {
            return;
        };
        assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    }
}

#[test]
fn the_mesh_shader_translates_to_webgl2() {
    let Some(failures) = webgl2_failures("instanced_mesh.wgsl") else {
        return;
    };
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn a_logged_field_limit_only_narrows_the_lens_on_cpu_and_gpu() {
    // TartanAir's fisheye: KB4 with zero terms runs past 97.5 degrees; its logged limit (MaxHalfFieldAngle) stops it.
    let f = 1000.0 / 195_f64.to_radians();
    let kb4 = || Lens::new([f, f, 499.5, 499.5], "kannala_brandt", &[0.0; 8]).unwrap();
    let ray = |deg: f64, azimuth_deg: f64| {
        let (t, a) = (deg.to_radians(), azimuth_deg.to_radians());
        [t.sin() * a.cos(), t.sin() * a.sin(), t.cos()]
    };
    // (lens, ray, expected on both CPU and GPU)
    let capped = kb4().with_max_angle(Some(97.5_f64.to_radians())).unwrap();
    let uncapped = kb4();
    let at_pi = kb4().with_max_angle(Some(std::f64::consts::PI)).unwrap();
    // A fold tighter than the cap wins: k1 = -1 folds at about 33 degrees.
    let folding = Lens::new(
        [f, f, 499.5, 499.5],
        "kannala_brandt",
        &[-1.0, 0.0, 0.0, 0.0],
    )
    .unwrap()
    .with_max_angle(Some(97.5_f64.to_radians()))
    .unwrap();
    // Tangential terms make it Fisheye62, the front hemisphere: a wide cap does not widen it.
    let fisheye62 = Lens::new(
        [f, f, 499.5, 499.5],
        "kannala_brandt",
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0005, -0.0004],
    )
    .unwrap()
    .with_max_angle(Some(97.5_f64.to_radians()))
    .unwrap();
    let cases: [(&str, &Lens, [f64; 3], bool); 10] = [
        ("capped 95", &capped, ray(95.0, 0.0), true),
        ("capped 97", &capped, ray(97.0, 0.0), true),
        ("capped 98", &capped, ray(98.0, 0.0), false),
        ("capped 100 diagonal", &capped, ray(100.0, 45.0), false),
        ("uncapped 95", &uncapped, ray(95.0, 0.0), true),
        ("uncapped 100 diagonal", &uncapped, ray(100.0, 45.0), true),
        ("cap pi, 100 diagonal", &at_pi, ray(100.0, 45.0), true),
        ("fold 25 under the cap", &folding, ray(25.0, 0.0), true),
        ("fold 40 past the fold", &folding, ray(40.0, 0.0), false),
        (
            "fisheye62 94 under a wide cap",
            &fisheye62,
            ray(94.0, 30.0),
            false,
        ),
    ];
    for (name, lens, r, want) in &cases {
        assert_eq!(lens.project(*r).is_some(), *want, "CPU: {name}");
        if let Some(pixel) = lens.project(*r) {
            // The pixel has the ray back.
            let back = lens.unproject(pixel).expect(name);
            let n = |v: [f64; 3]| {
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                v.map(|c| c / l)
            };
            let (a, b) = (n(back), n(*r));
            assert!(
                (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() < 1e-9,
                "{name}"
            );
        }
        // Without a GPU adapter only the GPU half is skipped; every CPU case above still runs.
        let packed = lens.gpu([1000.0, 1000.0]).unwrap();
        if let Some(pixels) = gpu_project(&packed, &[r.map(|v| v as f32)]) {
            assert_eq!(pixels[0][2] > 0.0, *want, "GPU: {name} {:?}", pixels[0]);
        }
    }
    // The capped lens's pixel for the 100-degree diagonal (inside the image square, outside the circle) has no ray.
    let corner = uncapped.project(ray(100.0, 45.0)).unwrap();
    assert!(
        (0.0..1000.0).contains(&corner[0]) && (0.0..1000.0).contains(&corner[1]),
        "{corner:?}"
    );
    assert!(capped.unproject(corner).is_none());
    assert!(uncapped.unproject(corner).is_some());
}
