use super::{CameraTag, Pixels, RenderCamera};
use crate::sog::Scene;
use anyhow::{Context, Result};
use brush_serde::SplatData;
use gsplat_core::{Renderer, Splats, ViewState};
use std::sync::mpsc;
use wgpu::{Buffer, BufferUsages, Device, Queue};

pub struct PlaneRenderer {
    device: Device,
    queue: Queue,
    renderer: Renderer,
    view: ViewState,
    output: Option<Buffer>,
    recycle: mpsc::Sender<Buffer>,
    available: mpsc::Receiver<Buffer>,
}

pub struct PackedPixels {
    bytes: wgpu::BufferView,
    buffer: Buffer,
    recycle: mpsc::Sender<Buffer>,
    uw: bool,
}

impl From<PackedPixels> for Pixels {
    fn from(p: PackedPixels) -> Self {
        let n = p.bytes.len() / 8;
        let mut depth_mm = Vec::with_capacity(n);
        let mut normal = Vec::with_capacity(3 * n);
        let mut rgb = p.uw.then(|| Vec::with_capacity(3 * n));
        for row in p.bytes.as_chunks::<8>().0 {
            depth_mm.push(u16::from_le_bytes([row[0], row[1]]));
            normal.extend_from_slice(&row[2..5]);
            if let Some(rgb) = &mut rgb {
                rgb.extend_from_slice(&row[5..]);
            }
        }
        drop(p.bytes);
        p.buffer.unmap();
        let _ = p.recycle.send(p.buffer);
        Self {
            depth_mm,
            normal,
            rgb,
        }
    }
}

impl PlaneRenderer {
    pub async fn new(data: &SplatData) -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await?;
        eprintln!("plane renderer: {}", adapter.get_info().name);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: gsplat_core::required_features(&adapter),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await?;
        let renderer = Renderer::new(&device)?;
        let scene = Scene::new(data)?;
        let splats = Splats {
            transforms: (0..scene.num_splats())
                .map(|i| {
                    let [x, y, z] = scene.means[i];
                    let [w, a, b, c] = scene.rotation(i);
                    let [sx, sy, sz] = scene.scales[i];
                    [x, y, z, w, a, b, c, sx, sy, sz]
                })
                .collect(),
            raw_opacities: scene.logits.to_vec(),
            sh_coefficients: scene.sh.to_vec(),
            sh_degree: scene.sh_degree(),
            min_scale: None,
        };
        let view = renderer.create_view(
            &renderer.upload(&splats)?,
            (scene.num_splats() as u32).saturating_mul(8).max(1024),
        )?;
        let (recycle, available) = mpsc::channel();
        Ok(Self {
            device,
            queue,
            renderer,
            view,
            output: None,
            recycle,
            available,
        })
    }

    pub fn render(&mut self, camera: &RenderCamera) -> Result<PackedPixels> {
        let cam = camera.rdf();
        let size = u64::from(camera.w) * u64::from(camera.h) * 8;
        let buffer = |usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                size,
                usage,
                mapped_at_creation: false,
                label: None,
            })
        };
        if self.output.as_ref().is_none_or(|b| b.size() != size) {
            self.output = Some(buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC));
        }
        let out = self.output.as_ref().unwrap();
        // Keep the mapping alive through unpack on an encoder worker to avoid a
        // second copy of the entire grid on the submission thread.
        let cpu = self
            .available
            .try_iter()
            .find(|b| b.size() == size)
            .unwrap_or_else(|| buffer(BufferUsages::COPY_DST | BufferUsages::MAP_READ));
        loop {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.renderer.render_planes(
                &self.queue,
                &mut encoder,
                &mut self.view,
                &cam,
                gsplat_core::glam::vec3(0.1490, 0.1647, 0.2157),
                out.clone(),
            )?;
            encoder.copy_buffer_to_buffer(out, 0, &cpu, 0, size);
            let (tx, rx) = mpsc::sync_channel(1);
            encoder.map_buffer_on_submit(&cpu, wgpu::MapMode::Read, .., move |r| {
                let _ = tx.send(r);
            });
            self.queue.submit([encoder.finish()]);
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
            rx.recv()??;
            if self
                .view
                .poll_feedback()?
                .context("missing intersection feedback")?
                .needs_rerender
            {
                cpu.unmap();
                continue;
            }
            return Ok(PackedPixels {
                bytes: cpu.get_mapped_range(..)?,
                buffer: cpu,
                recycle: self.recycle.clone(),
                uw: camera.camera == CameraTag::Uw,
            });
        }
    }
}
