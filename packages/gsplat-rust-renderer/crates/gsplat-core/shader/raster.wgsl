#import <./raster_common.wgsl>

// Gaussian splat coverage, as Brush rasterize 1388f74c. 232 splats of 40 bytes and their block masks fill the
// core's 10 KiB workgroup budget.
alias Primitive = Splat;
const BATCH = 232u;
#import <./splat_coverage.wgsl>

fn load_primitive(id: u32) -> Splat { return projected[id]; }
fn stage(t: u32, p: Splat, tile: vec2u) { stage_splat(t, p, tile); }
fn sample(p: Splat, pix: vec2u, surface: bool) -> Sample { return sample_splat(p, pix); }
