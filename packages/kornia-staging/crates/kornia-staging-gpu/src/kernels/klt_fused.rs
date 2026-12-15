//! Register-resident KLT: one 16-lane group per point, both passes.
use super::layout::*;
use super::sampling::{at, in_bounds, interp, interp_packed_u8};
use super::{finite::is_finite, trig};
use cubecl::prelude::*;

/// Point-major input/output record: warp (6), validity, source (2), camera.
pub const FUSED_RUNS: usize = 10;
/// First warp coefficient.
pub const RUN_WARP: usize = 0;
/// Validity flag.
pub const RUN_VALID: usize = 6;
/// Source x coordinate.
pub const RUN_SOURCE_X: usize = 7;
/// Source y coordinate.
pub const RUN_SOURCE_Y: usize = 8;
/// Camera pair index.
pub const RUN_CAMERA: usize = 9;

/// Destination x coordinate.
pub const RUN_TARGET_X: usize = 4;
/// Destination y coordinate.
pub const RUN_TARGET_Y: usize = 5;

/// Camera source/target geometry followed by the shared pattern offsets.
#[inline]
pub(crate) const fn meta_len(levels: usize, cameras: usize, taps: usize) -> usize {
    2 * levels * 4 * cameras + taps * 2
}

/// Validated fused-dispatch parameters. Low-level callers uphold the launch safety contract.
#[derive(Clone, Copy)]
pub(crate) struct FusedParams {
    /// Pyramid levels including full resolution.
    pub levels: usize,
    /// Sampling-pattern coordinates.
    pub taps: usize,
    /// Maximum iterations per level.
    pub iterations: usize,
    /// Squared recovery-distance threshold.
    pub max_dist2: f32,
    /// Optional positive finite convergence threshold.
    pub exit_step_px: Option<f32>,
    /// True when either pyramid stores level 0 as packed gray8 bytes (2 pixels per u16).
    pub packed_level0: bool,
}

const FUSED_CUBE_UNITS: usize = 64;
const FUSED_LANES_PER_POINT: usize = 16;
const FUSED_POINTS_PER_CUBE: usize = FUSED_CUBE_UNITS / FUSED_LANES_PER_POINT;

/// Enqueue the fused kernel using externally prepared bindings.
///
/// # Safety
/// Images, geometry, pattern coordinates and point records must match `params`.
/// All lengths and camera indices must fit the bindings. Parameters must pass
/// CPU tracking validation; use one client stream without concurrent accesses.
/// `count` must be in 1..=262140, the portable single-row dispatch limit.
pub(crate) unsafe fn launch_fused<R: Runtime>(
    client: &ComputeClient<R>,
    images: [(&cubecl::server::Handle, usize); 4],
    meta: (&cubecl::server::Handle, usize),
    io: &cubecl::server::Handle,
    count: usize,
    cameras: usize,
    params: FusedParams,
) {
    let plane_is_16 = client.properties().hardware.plane_size_min == 16
        && client.properties().hardware.plane_size_max == 16;
    // SAFETY: Callers supply validated pyramid metadata and FUSED_RUNS values per
    // point. Each 16-unit group owns one point; the kernel rejects groups beyond count.
    unsafe {
        fused_kernel::launch_unchecked::<R>(
            client,
            CubeCount::Static(
                (count * FUSED_LANES_PER_POINT).div_ceil(FUSED_CUBE_UNITS) as u32,
                1,
                1,
            ),
            CubeDim::new_1d(FUSED_CUBE_UNITS as u32),
            BufferArg::from_raw_parts(images[0].0.clone(), images[0].1),
            BufferArg::from_raw_parts(images[1].0.clone(), images[1].1),
            BufferArg::from_raw_parts(images[2].0.clone(), images[2].1),
            BufferArg::from_raw_parts(images[3].0.clone(), images[3].1),
            BufferArg::from_raw_parts(meta.0.clone(), meta.1),
            BufferArg::from_raw_parts(io.clone(), count * FUSED_RUNS),
            count,
            cameras,
            params.max_dist2,
            params.exit_step_px.unwrap_or(0.0),
            params.levels,
            params.taps,
            params.iterations,
            params.exit_step_px.is_some(),
            plane_is_16,
            params.packed_level0,
            !cfg!(target_vendor = "apple"),
        );
    }
}

/// Persistent metadata upload, rewritten only when its contents change.
pub(crate) struct CachedU32Upload {
    host: Vec<u32>,
    /// Device allocation shared by prepared launches.
    pub handle: cubecl::server::Handle,
}

impl CachedU32Upload {
    // Allocation shape and multiplication are checked by KltBuffers::new.
    pub(crate) fn new<R: Runtime>(client: &ComputeClient<R>, capacity: usize) -> Self {
        Self {
            host: Vec::with_capacity(capacity),
            handle: client.empty(capacity * size_of::<u32>()),
        }
    }

    pub(crate) fn update<R: Runtime>(&mut self, client: &ComputeClient<R>, values: &[u32]) {
        if self.host != values {
            client.write(
                &self.handle,
                cubecl::bytes::Bytes::from_elems(values.to_vec()),
            );
            self.host.clear();
            self.host.extend_from_slice(values);
        }
    }

    /// Uploaded word count.
    pub fn len(&self) -> usize {
        self.host.len()
    }
}

/// Encode one warp, validity flag, source position and camera index.
#[inline]
pub(crate) fn encode_point(
    warp: [f32; 6],
    valid: f32,
    source: [f32; 2],
    camera: usize,
) -> [f32; FUSED_RUNS] {
    let mut values = [0.0; FUSED_RUNS];
    values[RUN_WARP..RUN_VALID].copy_from_slice(&warp);
    values[RUN_VALID] = valid;
    values[RUN_SOURCE_X] = source[0];
    values[RUN_SOURCE_Y] = source[1];
    values[RUN_CAMERA] = camera as f32;
    values
}

/// Decode one kernel result into an already sized output slot.
///
/// # Panics
/// If `values` has fewer than FUSED_RUNS entries or `out` lacks `index`.
#[inline]
pub(crate) fn decode_point(
    values: &[f32],
    out: &mut kornia_staging_imgproc::optical_flow::patch_tracker::FlowResult,
    index: usize,
) {
    let transform = kornia_staging_imgproc::optical_flow::patch_se2::AffineCompact2f {
        linear: [
            [values[RUN_WARP], values[RUN_WARP + 2]],
            [values[RUN_WARP + 1], values[RUN_WARP + 3]],
        ],
        translation: [values[RUN_WARP + 4], values[RUN_WARP + 5]],
    };
    out.set_track(index, values[RUN_VALID] != 0.0, &transform);
}

// Central-difference interpolation: 8 packed u16 loads on level-0 gray8 (12 on u16 levels).
#[cube]
fn gradient(
    image: &[u16],
    base: usize,
    stride: usize,
    x: f32,
    y: f32,
    output: &mut Array<f32>,
    #[comptime] packed_u8: bool,
) {
    let ix = usize::cast_from(x);
    let iy = usize::cast_from(y);
    let dx = x - f32::cast_from(ix);
    let dy = y - f32::cast_from(iy);
    let ddx = 1.0f32 - dx;
    let ddy = 1.0f32 - dy;
    let w00 = ddx * ddy;
    let w01 = ddx * dy;
    let w10 = dx * ddy;
    let w11 = dx * dy;
    // [0..4]=x{0,1}y{0,1}, [4..8]=xm1/x2 y{0,1}, [8..12]=x{0,1} ym1/y2.
    let mut p = Array::<f32>::new(12usize);
    if comptime!(packed_u8) {
        let half = stride / 2usize;
        let rm1 = base + (iy - 1usize) * half + ix / 2usize;
        let r0 = rm1 + half;
        let r1 = r0 + half;
        let r2 = r1 + half;
        let wm1_0 = u32::cast_from(image[rm1]);
        let w0_0 = u32::cast_from(image[r0]);
        let w1_0 = u32::cast_from(image[r1]);
        let w2_0 = u32::cast_from(image[r2]);
        let w0_1 = u32::cast_from(image[r0 + 1usize]);
        let w1_1 = u32::cast_from(image[r1 + 1usize]);
        let mut u = Array::<u32>::new(12usize);
        if (ix & 1usize) == 0usize {
            let w0_m = u32::cast_from(image[r0 - 1usize]);
            let w1_m = u32::cast_from(image[r1 - 1usize]);
            u[0usize] = w0_0;
            u[1usize] = w0_0 >> 8u32;
            u[2usize] = w1_0;
            u[3usize] = w1_0 >> 8u32;
            u[4usize] = w0_m >> 8u32;
            u[5usize] = w1_m >> 8u32;
            u[6usize] = w0_1;
            u[7usize] = w1_1;
            u[8usize] = wm1_0;
            u[9usize] = wm1_0 >> 8u32;
            u[10usize] = w2_0;
            u[11usize] = w2_0 >> 8u32;
        } else {
            let wm1_1 = u32::cast_from(image[rm1 + 1usize]);
            let w2_1 = u32::cast_from(image[r2 + 1usize]);
            u[0usize] = w0_0 >> 8u32;
            u[1usize] = w0_1;
            u[2usize] = w1_0 >> 8u32;
            u[3usize] = w1_1;
            u[4usize] = w0_0;
            u[5usize] = w1_0;
            u[6usize] = w0_1 >> 8u32;
            u[7usize] = w1_1 >> 8u32;
            u[8usize] = wm1_0 >> 8u32;
            u[9usize] = wm1_1;
            u[10usize] = w2_0 >> 8u32;
            u[11usize] = w2_1;
        }
        #[unroll]
        for k in 0..12usize {
            p[k] = f32::cast_from((u[k] & 255u32) << 8u32);
        }
    } else {
        p[0usize] = at(image, base, stride, ix, iy);
        p[1usize] = at(image, base, stride, ix + 1usize, iy);
        p[2usize] = at(image, base, stride, ix, iy + 1usize);
        p[3usize] = at(image, base, stride, ix + 1usize, iy + 1usize);
        p[4usize] = at(image, base, stride, ix - 1usize, iy);
        p[5usize] = at(image, base, stride, ix - 1usize, iy + 1usize);
        p[6usize] = at(image, base, stride, ix + 2usize, iy);
        p[7usize] = at(image, base, stride, ix + 2usize, iy + 1usize);
        p[8usize] = at(image, base, stride, ix, iy - 1usize);
        p[9usize] = at(image, base, stride, ix + 1usize, iy - 1usize);
        p[10usize] = at(image, base, stride, ix, iy + 2usize);
        p[11usize] = at(image, base, stride, ix + 1usize, iy + 2usize);
    }
    output[0usize] = w00 * p[0usize] + w01 * p[2usize] + w10 * p[1usize] + w11 * p[3usize];
    let res_mx = w00 * p[4usize] + w01 * p[5usize] + w10 * p[0usize] + w11 * p[2usize];
    let res_px = w00 * p[1usize] + w01 * p[3usize] + w10 * p[6usize] + w11 * p[7usize];
    output[1usize] = 0.5f32 * (res_px - res_mx);
    let res_my = w00 * p[8usize] + w01 * p[0usize] + w10 * p[9usize] + w11 * p[1usize];
    let res_py = w00 * p[2usize] + w01 * p[10usize] + w10 * p[3usize] + w11 * p[11usize];
    output[2usize] = 0.5f32 * (res_py - res_my);
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn gradient_pair(
    even: &[u16],
    odd: &[u16],
    base: usize,
    stride: usize,
    parity: usize,
    x: f32,
    y: f32,
    out: &mut Array<f32>,
    #[comptime] packed_level0: bool,
) {
    if comptime!(packed_level0) && parity == 2usize {
        gradient(even, base, stride, x, y, out, true);
    } else if parity == 0usize {
        gradient(even, base, stride, x, y, out, false);
    } else {
        gradient(odd, base, stride, x, y, out, false);
    }
}

#[cube]
fn reduce_16(val: f32, #[comptime] plane_is_16: bool) -> f32 {
    if plane_is_16 {
        plane_sum(val)
    } else {
        let mut sum = val;
        #[unroll]
        for bit in 0..4u32 {
            sum += plane_shuffle_xor(sum, 1u32 << bit);
        }
        sum
    }
}

/// Write an element of a small register array at a runtime index using constant-index stores
/// so CubeCL keeps the array in SSA registers (zero `OpVariable Function` spills) while letting
/// the surrounding heavy sampling loop stay rolled.
#[cube]
fn write_slot(arr: &mut Array<f32>, slot: usize, val: f32, #[comptime] slots: usize) {
    #[unroll]
    for k in 0..slots {
        if slot == k {
            arr[k] = val;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn sample_one(
    even: &[u16],
    odd: &[u16],
    base: usize,
    width: usize,
    parity: usize,
    x: f32,
    y: f32,
    #[comptime] packed_level0: bool,
) -> f32 {
    if comptime!(packed_level0) && parity == 2usize {
        interp_packed_u8(even, base, width, x, y)
    } else if parity == 0usize {
        interp(even, base, width, x, y)
    } else {
        interp(odd, base, width, x, y)
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn sample_slots(
    image: &[u16],
    base: usize,
    width: usize,
    xs: &Array<f32>,
    ys: &Array<f32>,
    sampled: &mut Array<f32>,
    #[comptime] slots: usize,
    #[comptime] packed: bool,
) {
    // Independent loads can overlap when every tap uses the same pyramid binding.
    #[unroll]
    for slot in 0..slots {
        let x = xs[slot];
        let y = ys[slot];
        let v = if comptime!(packed) {
            interp_packed_u8(image, base, width, x, y)
        } else {
            interp(image, base, width, x, y)
        };
        sampled[slot] = v;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn sample_pair(
    even: &[u16],
    odd: &[u16],
    base: usize,
    width: usize,
    parity: usize,
    xs: &Array<f32>,
    ys: &Array<f32>,
    sampled: &mut Array<f32>,
    #[comptime] slots: usize,
    #[comptime] packed_level0: bool,
) {
    if comptime!(packed_level0) && parity == 2usize {
        sample_slots(even, base, width, xs, ys, sampled, slots, true);
    } else if parity == 0usize {
        sample_slots(even, base, width, xs, ys, sampled, slots, false);
    } else {
        sample_slots(odd, base, width, xs, ys, sampled, slots, false);
    }
}

#[cube]
#[allow(clippy::assign_op_pattern)]
fn compose(state: &mut Array<f32>, t0: f32, t1: f32, theta: f32) {
    let cos_theta = f32::cos(theta);
    let sin_theta = trig::sin(theta);
    let length = f32::sqrt(cos_theta * cos_theta + sin_theta * sin_theta);
    let real = cos_theta / length;
    let imaginary = sin_theta / length;
    let mut sin_by_theta = imaginary / theta;
    let mut one_minus_cos_by_theta = (1.0f32 - real) / theta;
    if f32::abs(theta) < SOPHUS_EPSILON {
        let theta_sq = theta * theta;
        sin_by_theta = 1.0f32 - (1.0f32 / 6.0f32) * theta_sq;
        one_minus_cos_by_theta = 0.5f32 * theta - (1.0f32 / 24.0f32) * theta * theta_sq;
    }
    let exp_x = sin_by_theta * t0 - one_minus_cos_by_theta * t1;
    let exp_y = one_minus_cos_by_theta * t0 + sin_by_theta * t1;
    let m00 = state[0usize];
    let m01 = state[1usize];
    let m10 = state[2usize];
    let m11 = state[3usize];
    state[0usize] = m00 * real + m01 * imaginary;
    state[1usize] = m00 * -imaginary + m01 * real;
    state[2usize] = m10 * real + m11 * imaginary;
    state[3usize] = m10 * -imaginary + m11 * real;
    state[4usize] = m00 * exp_x + m01 * exp_y + state[4usize];
    state[5usize] = m10 * exp_x + m11 * exp_y + state[5usize];
}

#[cube]
fn div_or_zero(v: f32, d: f32) -> f32 {
    if f32::abs(d) > LDLT_TOLERANCE {
        v / d
    } else {
        0.0f32
    }
}

// Fixed-index pivoted LDLT. Dynamic pivot indices
// force function-local arrays onto Mali's stack. Keep the pivot decisions, but
// express each possible swap with scalar indices so the compiler can promote
// every element. Solve H * G = J directly: forming the nine-entry inverse
// first costs more registers and is only equivalent up to float order.
#[cube]
#[allow(clippy::manual_swap, clippy::too_many_arguments)] // CubeCL expands assignments, not std::mem::swap.
fn precondition(
    h00: f32,
    h10: f32,
    h11: f32,
    h20: f32,
    h21: f32,
    h22: f32,
    j0: &mut Array<f32>,
    j1: &mut Array<f32>,
    j2: &mut Array<f32>,
    #[comptime] slots: usize,
) {
    let mut d0 = h00;
    let mut l10 = h10;
    let mut d1 = h11;
    let mut l20 = h20;
    let mut l21 = h21;
    let mut d2 = h22;
    let mut pivot0 = 0usize;
    let mut largest = f32::abs(d0);
    if f32::abs(d1) > largest {
        pivot0 = 1usize;
        largest = f32::abs(d1);
    }
    if f32::abs(d2) > largest {
        pivot0 = 2usize;
    }
    if pivot0 == 1usize {
        let s = d0;
        d0 = d1;
        d1 = s;
        let s = l20;
        l20 = l21;
        l21 = s;
    }
    if pivot0 == 2usize {
        let s = d0;
        d0 = d2;
        d2 = s;
        let s = l10;
        l10 = l21;
        l21 = s;
    }
    let mut pivot1 = false;
    if f32::abs(d0) > 0.0f32 {
        l10 /= d0;
        l20 /= d0;
        // Reference selects pivot1 before the delayed diagonal update.
        pivot1 = f32::abs(d2) > f32::abs(d1);
        if pivot1 {
            let s = d1;
            d1 = d2;
            d2 = s;
            let s = l10;
            l10 = l20;
            l20 = s;
        }
        let t0 = d0 * l10;
        d1 -= l10 * t0;
        l21 -= l20 * t0;
        if f32::abs(d1) > 0.0f32 {
            l21 /= d1;
        }
        d2 -= l20 * (d0 * l20) + l21 * (d1 * l21);
    } else {
        pivot0 = 0usize;
    }
    #[unroll]
    for column in 0..slots {
        let mut x = j0[column];
        let mut y = j1[column];
        let mut z = j2[column];
        if pivot0 == 1usize {
            let s = x;
            x = y;
            y = s;
        }
        if pivot0 == 2usize {
            let s = x;
            x = z;
            z = s;
        }
        if pivot1 {
            let s = y;
            y = z;
            z = s;
        }
        y -= l10 * x;
        z -= l20 * x;
        z -= l21 * y;
        x = div_or_zero(x, d0);
        y = div_or_zero(y, d1);
        z = div_or_zero(z, d2);
        y -= l21 * z;
        x -= l10 * y;
        x -= l20 * z;
        if pivot1 {
            let s = y;
            y = z;
            z = s;
        }
        if pivot0 == 2usize {
            let s = x;
            x = z;
            z = s;
        }
        if pivot0 == 1usize {
            let s = x;
            x = y;
            y = s;
        }
        j0[column] = x;
        j1[column] = y;
        j2[column] = z;
    }
}

/// Metadata: `[camera][source/target][level][base,width,height,parity]`, then taps.
/// In/out: point-major `[m00,m01,m10,m11,guess_x,guess_y,selected,source_x,source_y,camera]`.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::collapsible_if // Keep the compile-time exit switch outside the runtime condition.
)]
fn fused_kernel(
    prev_a: &[u16],
    prev_b: &[u16],
    next_a: &[u16],
    next_b: &[u16],
    meta: &[u32],
    io: &mut [f32],
    count: usize,
    cameras: usize,
    max_dist2: f32,
    exit_step_px: f32,
    #[comptime] levels: usize,
    #[comptime] taps: usize,
    #[comptime] iterations: usize,
    #[comptime] exit_enabled: bool,
    #[comptime] plane_is_16: bool,
    #[comptime] packed_level0: bool,
    #[comptime] overlap_taps: bool,
) {
    let lanes = comptime!(16usize);
    let slots = comptime!(taps.div_ceil(16usize));
    let exact_slots = comptime!(taps == slots * lanes);
    let unit_in_cube = usize::cast_from(UNIT_POS_X);
    let pattern = cameras * comptime!(meta_len(levels, 1, 0));
    // Stage shared pattern offsets (416 B for Pattern51) before any early exit so sync_cube is uniform.
    let mut pat_x = Shared::<[f32]>::new_slice(taps);
    let mut pat_y = Shared::<[f32]>::new_slice(taps);
    for i in range_stepped(unit_in_cube, taps, comptime!(FUSED_CUBE_UNITS)) {
        pat_x[i] = f32::reinterpret(meta[pattern + 2usize * i]);
        pat_y[i] = f32::reinterpret(meta[pattern + 2usize * i + 1usize]);
    }
    // Hold pass-0 forward warps for the points in this workgroup (lane-0 private, no barrier).
    let mut forward_buf = Shared::<[f32]>::new_slice(comptime!(FUSED_POINTS_PER_CUBE * 6usize));
    sync_cube();

    let unit = CUBE_POS_X * CUBE_DIM + PLANE_POS * PLANE_DIM + UNIT_POS_PLANE;
    let point = usize::cast_from(unit) / lanes;
    let lane = usize::cast_from(UNIT_POS_PLANE) % lanes;
    let point_in_cube = usize::cast_from(PLANE_POS * PLANE_DIM + UNIT_POS_PLANE) / lanes;
    if point >= count {
        terminate!();
    }
    let idx = point * FUSED_RUNS;
    // Device-prepared stereo reserves one slot per cell. Entire point groups
    // share this flag, so unused capacity can leave before sampling or shuffles.
    if io[idx + RUN_VALID] == 0.0f32 {
        terminate!();
    }
    let camera = usize::cast_from(io[idx + RUN_CAMERA]);
    let source_x = io[idx + RUN_SOURCE_X];
    let source_y = io[idx + RUN_SOURCE_Y];
    let guess_x = io[idx + RUN_WARP + 4];
    let guess_y = io[idx + RUN_WARP + 5];
    let offset_x = source_x - guess_x;
    let offset_y = source_y - guess_y;
    let mut template_x = source_x;
    let mut template_y = source_y;
    let mut target_x = guess_x;
    let mut target_y = guess_y;
    let mut state = Array::<f32>::new(6usize);
    let mut alive = io[idx + RUN_VALID] != 0.0f32;
    let width0 = f32::cast_from(meta[(camera * 2usize + 1usize) * levels * 4usize + 1usize]);
    let height0 = f32::cast_from(meta[(camera * 2usize + 1usize) * levels * 4usize + 2usize]);
    let inside = !(guess_x < 0.0f32 || guess_y < 0.0f32 || guess_x >= width0 || guess_y >= height0);
    alive = alive && inside;
    for pass in 0..2usize {
        state[0usize] = 1.0f32;
        state[1usize] = 0.0f32;
        state[2usize] = 0.0f32;
        state[3usize] = 1.0f32;
        state[4usize] = target_x;
        state[5usize] = target_y;
        for step in 0..levels {
            let level = levels - 1usize - step;
            if alive {
                let scale = f32::cast_from(1usize << level);
                let inv_scale = 1.0f32 / scale;
                state[4usize] *= inv_scale;
                state[5usize] *= inv_scale;
                let base_tx = template_x * inv_scale;
                let base_ty = template_y * inv_scale;
                let src = ((camera * 2usize + pass) * levels + level) * 4usize;
                let dst = ((camera * 2usize + 1usize - pass) * levels + level) * 4usize;
                let sb = usize::cast_from(meta[src]);
                let sw = usize::cast_from(meta[src + 1usize]);
                let sh = usize::cast_from(meta[src + 2usize]);
                let sp = usize::cast_from(meta[src + 3usize]);
                let db = usize::cast_from(meta[dst]);
                let dw = usize::cast_from(meta[dst + 1usize]);
                let dh = usize::cast_from(meta[dst + 2usize]);
                let dp = usize::cast_from(meta[dst + 3usize]);
                let mut data = Array::<f32>::new(slots);
                let mut j0 = Array::<f32>::new(slots);
                let mut j1 = Array::<f32>::new(slots);
                let mut j2 = Array::<f32>::new(slots);
                #[unroll]
                for slot in 0..slots {
                    data[slot] = -1.0f32;
                    j0[slot] = 0.0f32;
                    j1[slot] = 0.0f32;
                    j2[slot] = 0.0f32;
                }
                let mut sum_l = 0.0f32;
                let mut pts_l = 0.0f32;
                let mut sx_l = 0.0f32;
                let mut sy_l = 0.0f32;
                let mut st_l = 0.0f32;
                // Keep the 12-load gradient loop rolled (4x smaller SPIR-V, faster compile & icache)
                // while write_slot preserves constant-index SSA registers.
                for slot in 0..slots {
                    let tap = slot * lanes + lane;
                    if comptime!(exact_slots) || tap < taps {
                        let tx = pat_x[tap];
                        let ty = pat_y[tap];
                        let x = base_tx + tx;
                        let y = base_ty + ty;
                        if in_bounds(x, y, PATCH_BORDER, sw, sh) {
                            let mut val_grad = Array::<f32>::new(3usize);
                            if pass == 0usize {
                                gradient_pair(
                                    prev_a,
                                    prev_b,
                                    sb,
                                    sw,
                                    sp,
                                    x,
                                    y,
                                    &mut val_grad,
                                    packed_level0,
                                );
                            } else {
                                gradient_pair(
                                    next_a,
                                    next_b,
                                    sb,
                                    sw,
                                    sp,
                                    x,
                                    y,
                                    &mut val_grad,
                                    packed_level0,
                                );
                            }
                            let v = val_grad[0usize];
                            let gx = val_grad[1usize];
                            let gy = val_grad[2usize];
                            let gt = gx * -ty + gy * tx;
                            write_slot(&mut data, slot, v, slots);
                            write_slot(&mut j0, slot, gx, slots);
                            write_slot(&mut j1, slot, gy, slots);
                            write_slot(&mut j2, slot, gt, slots);
                            sum_l += v;
                            pts_l += 1.0f32;
                            sx_l += gx;
                            sy_l += gy;
                            st_l += gt;
                        }
                    }
                }
                let sum = reduce_16(sum_l, plane_is_16);
                let points = reduce_16(pts_l, plane_is_16);
                let sx = reduce_16(sx_l, plane_is_16);
                let sy = reduce_16(sy_l, plane_is_16);
                let st = reduce_16(st_l, plane_is_16);
                let inv_mean = points / sum;
                let template_full = points == f32::cast_from(taps);
                let mut h00_l = 0.0f32;
                let mut h10_l = 0.0f32;
                let mut h11_l = 0.0f32;
                let mut h20_l = 0.0f32;
                let mut h21_l = 0.0f32;
                let mut h22_l = 0.0f32;
                #[unroll]
                for slot in 0..slots {
                    let raw = data[slot];
                    if raw >= 0.0f32 {
                        let g0 = (j0[slot] - sx * raw / sum) * inv_mean;
                        let g1 = (j1[slot] - sy * raw / sum) * inv_mean;
                        let g2 = (j2[slot] - st * raw / sum) * inv_mean;
                        j0[slot] = g0;
                        j1[slot] = g1;
                        j2[slot] = g2;
                        data[slot] = raw * inv_mean;
                        h00_l += g0 * g0;
                        h10_l += g1 * g0;
                        h11_l += g1 * g1;
                        h20_l += g2 * g0;
                        h21_l += g2 * g1;
                        h22_l += g2 * g2;
                    }
                }
                let h00 = reduce_16(h00_l, plane_is_16);
                let h10 = reduce_16(h10_l, plane_is_16);
                let h11 = reduce_16(h11_l, plane_is_16);
                let h20 = reduce_16(h20_l, plane_is_16);
                let h21 = reduce_16(h21_l, plane_is_16);
                let h22 = reduce_16(h22_l, plane_is_16);
                precondition(
                    h00, h10, h11, h20, h21, h22, &mut j0, &mut j1, &mut j2, slots,
                );
                let mut bad_l = 0.0f32;
                #[unroll]
                for slot in 0..slots {
                    if (comptime!(exact_slots) || slot * lanes + lane < taps)
                        && !(is_finite(j0[slot])
                            && is_finite(j1[slot])
                            && is_finite(j2[slot])
                            && is_finite(data[slot]))
                    {
                        bad_l += 1.0f32;
                    }
                }
                alive = sum > points * f32::new(f32::EPSILON)
                    && reduce_16(bad_l, plane_is_16) == 0.0f32;
                for _iteration in 0..iterations {
                    if alive {
                        let mut sampled = Array::<f32>::new(slots);
                        #[unroll]
                        for slot in 0..slots {
                            sampled[slot] = -1.0f32;
                        }
                        let mut sum_t = 0.0f32;
                        let mut pts_t = 0.0f32;
                        let s0 = state[0usize];
                        let s1 = state[1usize];
                        let s2 = state[2usize];
                        let s3 = state[3usize];
                        let s4 = state[4usize];
                        let s5 = state[5usize];
                        if comptime!(overlap_taps) {
                            let mut xs = Array::<f32>::new(slots);
                            let mut ys = Array::<f32>::new(slots);
                            let mut valid = Array::<bool>::new(slots);
                            #[unroll]
                            for slot in 0..slots {
                                let tap = slot * lanes + lane;
                                let safe = min(tap, taps - 1usize);
                                let tx = pat_x[safe];
                                let ty = pat_y[safe];
                                let x = s0 * tx + s1 * ty + s4;
                                let y = s2 * tx + s3 * ty + s5;
                                let ok = tap < taps && in_bounds(x, y, PATCH_BORDER, dw, dh);
                                valid[slot] = ok;
                                xs[slot] = select(ok, x, 0.0f32);
                                ys[slot] = select(ok, y, 0.0f32);
                            }
                            // Even the masked lanes need a readable 2x2 footprint at the origin.
                            if dw >= 2usize && dh >= 2usize {
                                if pass == 0usize {
                                    sample_pair(
                                        next_a,
                                        next_b,
                                        db,
                                        dw,
                                        dp,
                                        &xs,
                                        &ys,
                                        &mut sampled,
                                        slots,
                                        packed_level0,
                                    );
                                } else {
                                    sample_pair(
                                        prev_a,
                                        prev_b,
                                        db,
                                        dw,
                                        dp,
                                        &xs,
                                        &ys,
                                        &mut sampled,
                                        slots,
                                        packed_level0,
                                    );
                                }
                                #[unroll]
                                for slot in 0..slots {
                                    let v = sampled[slot];
                                    sampled[slot] = select(valid[slot], v, -1.0f32);
                                    sum_t += select(valid[slot], v, 0.0f32);
                                    pts_t += select(valid[slot], 1.0f32, 0.0f32);
                                }
                            }
                        } else {
                            // Apple Metal: keep the compact single-tap loop to avoid
                            // +120ms cold MSL JIT bloat while preserving exact Metal ATE.
                            for slot in 0..slots {
                                let tap = slot * lanes + lane;
                                if comptime!(exact_slots) || tap < taps {
                                    let tx = pat_x[tap];
                                    let ty = pat_y[tap];
                                    let x = s0 * tx + s1 * ty + s4;
                                    let y = s2 * tx + s3 * ty + s5;
                                    if in_bounds(x, y, PATCH_BORDER, dw, dh) {
                                        let v = if pass == 0usize {
                                            sample_one(
                                                next_a,
                                                next_b,
                                                db,
                                                dw,
                                                dp,
                                                x,
                                                y,
                                                packed_level0,
                                            )
                                        } else {
                                            sample_one(
                                                prev_a,
                                                prev_b,
                                                db,
                                                dw,
                                                dp,
                                                x,
                                                y,
                                                packed_level0,
                                            )
                                        };
                                        write_slot(&mut sampled, slot, v, slots);
                                        sum_t += v;
                                        pts_t += 1.0f32;
                                    }
                                }
                            }
                        }
                        let sum = reduce_16(sum_t, plane_is_16);
                        let points = reduce_16(pts_t, plane_is_16);
                        // Compute exact per-tap residuals before summing to avoid f32 cancellation,
                        // while accumulating inc0/inc1/inc2/residuals in scalars (no temp/valid arrays).
                        let mut i0_l = 0.0f32;
                        let mut i1_l = 0.0f32;
                        let mut i2_l = 0.0f32;
                        let mut ok_l = 0.0f32;
                        #[unroll]
                        for slot in 0..slots {
                            let sv = sampled[slot];
                            let dv = data[slot];
                            if (comptime!(exact_slots) || slot * lanes + lane < taps)
                                && sv >= 0.0f32
                                && dv >= 0.0f32
                            {
                                let residual = points * sv / sum - dv;
                                ok_l += 1.0f32;
                                i0_l += j0[slot] * residual;
                                i1_l += j1[slot] * residual;
                                i2_l += j2[slot] * residual;
                            }
                        }
                        let inc0 = -reduce_16(i0_l, plane_is_16);
                        let inc1 = -reduce_16(i1_l, plane_is_16);
                        let inc2 = -reduce_16(i2_l, plane_is_16);
                        // When every template tap was in-bounds (`dv >= 0`), `ok_l` equals `pts_t`.
                        let residuals = if template_full {
                            points
                        } else {
                            reduce_16(ok_l, plane_is_16)
                        };
                        let norm = max(f32::abs(inc0), max(f32::abs(inc1), f32::abs(inc2)));
                        alive = !(sum < f32::new(f32::EPSILON))
                            && residuals * 2.0f32 > taps as f32
                            && is_finite(inc0)
                            && is_finite(inc1)
                            && is_finite(inc2)
                            && norm < MAX_INCREMENT_INFINITY_NORM;
                        if alive {
                            compose(&mut state, inc0, inc1, inc2);
                            alive = in_bounds(state[4usize], state[5usize], FILTER_MARGIN, dw, dh);
                            // Uniform within the point's lane group: every lane
                            // holds the same reduced increment. No barrier is needed.
                            // Specialize this away entirely when the knob is off.
                            if exit_enabled {
                                if inc0 * inc0 + inc1 * inc1 < exit_step_px * exit_step_px
                                    && f32::abs(inc2) * 4.0f32 < exit_step_px
                                {
                                    break;
                                }
                            }
                        }
                    }
                }
                state[4usize] *= scale;
                state[5usize] *= scale;
            }
        }
        if pass == 0usize {
            if lane == 0usize {
                let fbase = point_in_cube * 6usize;
                #[unroll]
                for k in 0..6usize {
                    forward_buf[fbase + k] = state[k];
                }
            }
            template_x = state[4usize];
            template_y = state[5usize];
            target_x = template_x + offset_x;
            target_y = template_y + offset_y;
        }
    }
    let dx = source_x - state[4usize];
    let dy = source_y - state[5usize];
    alive = alive && dx * dx + dy * dy < max_dist2;
    if lane == 0usize {
        let fbase = point_in_cube * 6usize;
        let f0 = forward_buf[fbase];
        let f1 = forward_buf[fbase + 1usize];
        let f2 = forward_buf[fbase + 2usize];
        let f3 = forward_buf[fbase + 3usize];
        let f4 = forward_buf[fbase + 4usize];
        let f5 = forward_buf[fbase + 5usize];
        let o00 = io[idx + RUN_WARP];
        let o01 = io[idx + RUN_WARP + 1];
        let o10 = io[idx + RUN_WARP + 2];
        let o11 = io[idx + RUN_WARP + 3];
        io[idx + RUN_WARP] = o00 * f0 + o01 * f2;
        io[idx + RUN_WARP + 1] = o00 * f1 + o01 * f3;
        io[idx + RUN_WARP + 2] = o10 * f0 + o11 * f2;
        io[idx + RUN_WARP + 3] = o10 * f1 + o11 * f3;
        io[idx + RUN_WARP + 4] = f4;
        io[idx + RUN_WARP + 5] = f5;
        if !inside {
            io[idx + RUN_WARP] = 1.0f32;
            io[idx + RUN_WARP + 1] = 0.0f32;
            io[idx + RUN_WARP + 2] = 0.0f32;
            io[idx + RUN_WARP + 3] = 1.0f32;
            io[idx + RUN_WARP + 4] = 0.0f32;
            io[idx + RUN_WARP + 5] = 0.0f32;
        }
        io[idx + RUN_VALID] = select(alive, 1.0f32, 0.0f32);
    }
}
