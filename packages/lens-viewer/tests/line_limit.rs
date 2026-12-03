//! A lens line batch at the renderer's vertex limit (`LineDrawableBuilder::add_vertices` in the Rerun lens-lines patch).
//!
//! The device is opened with 256-texel data textures, so a line batch holds at most 256 x 256 = 65,536 vertices. The
//! cut points a lens batch adds count against that limit, and are only made while there is room. The builder always
//! keeps the last slot free for the end sentinel, which `into_draw_data` writes.
//!
//! GPU test: run it with `cargo test -p lens-viewer --test line_limit -- --ignored`.

use std::sync::Arc;

use re_viewer::external::re_renderer::external::wgpu;
use re_viewer::external::re_renderer::{
    LineCuts, LineDrawableBuilder, RenderConfig, RenderContext,
};

/// 256 x 256 data textures: 65,536 line vertices.
const MAX_TEXTURE: u32 = 256;
const MAX_VERTICES: usize = (MAX_TEXTURE * MAX_TEXTURE) as usize;

/// Cuts every segment into ten pieces: nine cut points.
struct TenPieces;

impl LineCuts for TenPieces {
    fn num_cuts(&self, _: glam::Vec3, _: glam::Vec3) -> usize {
        9
    }

    fn push_cuts(&self, _: glam::Vec3, _: glam::Vec3, out: &mut Vec<f32>) {
        out.extend((1..10).map(|k| k as f32 / 10.0));
    }
}

fn render_context() -> RenderContext {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .unwrap_or_else(|err| {
                panic!("no GPU adapter ({err}): this test needs a Vulkan or Metal GPU")
            });
    let caps = re_viewer::external::re_renderer::device_caps::DeviceCaps::from_adapter(&adapter)
        .expect("device caps");
    let mut descriptor = caps.device_descriptor();
    descriptor.required_limits.max_texture_dimension_2d = MAX_TEXTURE;
    let (device, queue) =
        pollster_block_on(adapter.request_device(&descriptor)).expect("a GPU device");
    RenderContext::new(
        &adapter,
        device,
        queue,
        wgpu::TextureFormat::Rgba8Unorm,
        |_| RenderConfig::testing(),
    )
    .expect("a render context")
}

fn pollster_block_on<F: std::future::Future>(future: F) -> F::Output {
    let waker = std::task::Waker::noop();
    let mut context = std::task::Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let std::task::Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
        std::thread::yield_now();
    }
}

fn strip(n: usize) -> impl ExactSizeIterator<Item = glam::Vec3> {
    (0..n).map(|i| glam::vec3(i as f32, 0.0, 1.0))
}

/// Room left in the builder's vertex buffer.
fn room(builder: &mut LineDrawableBuilder<'_>) -> usize {
    builder.reserve_vertices(0).expect("reserve")
}

#[test]
#[ignore = "needs a GPU adapter: cargo test -p lens-viewer --test line_limit -- --ignored"]
fn a_lens_strip_on_a_full_buffer_adds_nothing_and_does_not_underflow() {
    let ctx = render_context();
    let mut builder = LineDrawableBuilder::new(&ctx);
    // A plain strip longer than the limit fills the buffer (stock truncates it).
    builder.batch("plain").add_strip(strip(MAX_VERTICES + 100));
    assert_eq!(
        room(&mut builder),
        1,
        "the plain strip fills the buffer up to the end sentinel's slot"
    );
    // The only free slot is the end sentinel's: the lens strip must add nothing and keep that slot free.
    builder
        .batch("lens")
        .lens(Some(Arc::new(TenPieces)))
        .add_strip(strip(2));
    assert_eq!(
        room(&mut builder),
        1,
        "the lens strip took the end sentinel's slot"
    );
    builder
        .into_draw_data()
        .expect("the draw data builds at the limit");
}

#[test]
#[ignore = "needs a GPU adapter: cargo test -p lens-viewer --test line_limit -- --ignored"]
fn a_lens_strip_near_the_limit_is_cut_short_not_overrun() {
    let ctx = render_context();
    let mut builder = LineDrawableBuilder::new(&ctx);
    // The start sentinel and M - 52 points leave 51 slots: 50 for the next strip, 1 for the end sentinel.
    builder.batch("plain").add_strip(strip(MAX_VERTICES - 52));
    assert_eq!(room(&mut builder), 51, "room before the lens strip");
    // Ten points want 10 + 9 x 9 = 91 vertices: more than the 50 left. The strip is cut short to fit.
    builder
        .batch("lens")
        .lens(Some(Arc::new(TenPieces)))
        .add_strip(strip(10));
    assert_eq!(
        room(&mut builder),
        1,
        "the lens strip must use the 50 slots left and keep the end sentinel's"
    );
    builder
        .into_draw_data()
        .expect("the draw data builds at the limit");
}
