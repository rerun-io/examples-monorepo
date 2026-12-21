//! Shared image-sampled observation colouring and visual convention constants for every `slam-rs` viewer
//! entry point (CLI, iPad `SlamViewer`, K1 `k1-slam-rs`, RoboCap).
//!
//! Keeps zero dependency on `rerun` so host, iOS, wasm, and robot builds all share one colour sampler,
//! one first-seen landmark colour cache, and one palette/radii convention matching `dataforge.blueprints`
//! and `slam_rs.landmark_colors`.

use crate::frontend::flow::Keypoints;
use std::collections::{HashMap, VecDeque};

/// Neutral fallback RGB for a landmark or keypoint whose observation image colour is unknown
/// (matches `slam_rs.vio_log.LANDMARK_COLOR`).
pub const FALLBACK_LANDMARK_RGB: [u8; 3] = [200, 200, 210];

/// Bright cyan stroke for the sliding `slam_rs` trail.
pub const SLAM_TRAIL_RGB: [u8; 3] = [80, 200, 255];

/// Cool desaturated slate for the thin full trajectory (matches `dataforge.blueprints.DIM_TRAJECTORY_COLOR`).
pub const DIM_TRAJECTORY_RGB: [u8; 3] = [90, 110, 140];

/// Warm amber for an optional device-pose comparison trail (e.g. ARKit).
pub const ARKIT_TRAIL_RGB: [u8; 3] = [255, 150, 40];

/// Amber-gold for RoboCap live trajectory/trail (`robocap-live`, `robocap-recorder`).
pub const ROBOCAP_TRAJECTORY_RGB: [u8; 3] = [255, 180, 40];

/// Screen-space 2D keypoint radius in UI points (consistent across 640x480 and 1920x1440 frames).
pub const KEYPOINT_RADIUS_UI_POINTS: f32 = 2.5;

/// World-space 3D landmark radius in metres.
pub const LANDMARK_RADIUS_M: f32 = 0.02;

/// Default 3D pinhole frustum image-plane distance in metres so live video / images read clearly
/// at `slam_rs.blueprint.CHASE_DISTANCE_M`.
pub const IMAGE_PLANE_DISTANCE_M: f32 = 0.35;

/// Default bounded capacity of [`ObservationColors`], preventing unbounded growth on long live runs.
pub const DEFAULT_MAX_OBSERVATION_COLORS: usize = 16_384;

/// Borrowed camera image from which keypoint and landmark RGB colours are sampled.
#[derive(Debug, Clone, Copy)]
pub enum ColorImage<'a> {
    /// Interleaved 8-bit RGB (`width * 3 <= stride`, `height` rows).
    Rgb8 {
        data: &'a [u8],
        stride: usize,
        width: usize,
        height: usize,
    },
    /// 8-bit grayscale luma (`width <= stride`, `height` rows); samples as `[y, y, y]`.
    Gray8 {
        data: &'a [u8],
        stride: usize,
        width: usize,
        height: usize,
    },
    /// Full-range BT.601 NV12 (`420YpCbCr8BiPlanarFullRange` from iOS AVFoundation / ARKit).
    Nv12FullRange {
        y: &'a [u8],
        y_stride: usize,
        uv: &'a [u8],
        uv_stride: usize,
        width: usize,
        height: usize,
    },
    /// Video/limited-range BT.601 NV12 (e.g. V4L2 / GStreamer `nv12` on embedded Linux / K1).
    Nv12LimitedRange {
        y: &'a [u8],
        y_stride: usize,
        uv: &'a [u8],
        uv_stride: usize,
        width: usize,
        height: usize,
    },
}

#[inline]
fn clamp_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Convert one full-range BT.601 YCbCr pixel (iOS `420YpCbCr8BiPlanarFullRange`) to RGB.
#[inline]
pub fn ycbcr_full_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let yf = f32::from(y);
    let u = f32::from(cb) - 128.0;
    let v = f32::from(cr) - 128.0;
    [
        clamp_u8(yf + 1.402 * v),
        clamp_u8(yf - 0.344_136 * u - 0.714_136 * v),
        clamp_u8(yf + 1.772 * u),
    ]
}

/// Convert one limited-range BT.601 YCbCr pixel (V4L2 / GStreamer NV12) to RGB.
#[inline]
pub fn ycbcr_limited_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let c = f32::from(y) - 16.0;
    let u = f32::from(cb) - 128.0;
    let v = f32::from(cr) - 128.0;
    [
        clamp_u8(1.164_383 * c + 1.596_027 * v),
        clamp_u8(1.164_383 * c - 0.391_762 * u - 0.812_968 * v),
        clamp_u8(1.164_383 * c + 2.017_232 * u),
    ]
}

impl ColorImage<'_> {
    /// Image dimensions `(width, height)`.
    pub fn dimensions(&self) -> (usize, usize) {
        match *self {
            Self::Rgb8 { width, height, .. }
            | Self::Gray8 { width, height, .. }
            | Self::Nv12FullRange { width, height, .. }
            | Self::Nv12LimitedRange { width, height, .. } => (width, height),
        }
    }

    #[inline]
    fn sample_pixel(&self, x: usize, y: usize) -> Option<[u8; 3]> {
        match *self {
            Self::Rgb8 { data, stride, .. } => {
                let off = y.checked_mul(stride)?.checked_add(x.checked_mul(3)?)?;
                let px = data.get(off..off + 3)?;
                Some([px[0], px[1], px[2]])
            }
            Self::Gray8 { data, stride, .. } => {
                let off = y.checked_mul(stride)?.checked_add(x)?;
                let luma = *data.get(off)?;
                Some([luma, luma, luma])
            }
            Self::Nv12FullRange {
                y: yp,
                y_stride,
                uv,
                uv_stride,
                ..
            } => {
                let y_off = y.checked_mul(y_stride)?.checked_add(x)?;
                let uv_off = (y / 2)
                    .checked_mul(uv_stride)?
                    .checked_add((x / 2).checked_mul(2)?)?;
                let luma = *yp.get(y_off)?;
                let cb = *uv.get(uv_off)?;
                let cr = *uv.get(uv_off + 1)?;
                Some(ycbcr_full_to_rgb(luma, cb, cr))
            }
            Self::Nv12LimitedRange {
                y: yp,
                y_stride,
                uv,
                uv_stride,
                ..
            } => {
                let y_off = y.checked_mul(y_stride)?.checked_add(x)?;
                let uv_off = (y / 2)
                    .checked_mul(uv_stride)?
                    .checked_add((x / 2).checked_mul(2)?)?;
                let luma = *yp.get(y_off)?;
                let cb = *uv.get(uv_off)?;
                let cr = *uv.get(uv_off + 1)?;
                Some(ycbcr_limited_to_rgb(luma, cb, cr))
            }
        }
    }

    /// Average RGB over the 3x3 pixel neighbourhood around `(u, v)`, clamped to image bounds.
    ///
    /// Mirrors `slam_rs.landmark_colors.sample_rgb` and K1's `sample_nv12_rgb_3x3`: suppresses single-pixel
    /// Bayer/demosaic noise while keeping sharp feature colours. Returns [`FALLBACK_LANDMARK_RGB`] when
    /// the image is empty, out of bounds, or `(u, v)` is non-finite.
    pub fn sample_rgb_3x3(&self, u: f32, v: f32) -> [u8; 3] {
        let (width, height) = self.dimensions();
        if width == 0 || height == 0 || !u.is_finite() || !v.is_finite() {
            return FALLBACK_LANDMARK_RGB;
        }
        let max_x = (width - 1) as isize;
        let max_y = (height - 1) as isize;
        let cx = (u.round() as isize).clamp(0, max_x);
        let cy = (v.round() as isize).clamp(0, max_y);
        let mut sum = [0u32; 3];
        let mut count = 0u32;
        for dy in -1..=1 {
            let py = (cy + dy).clamp(0, max_y) as usize;
            for dx in -1..=1 {
                let px = (cx + dx).clamp(0, max_x) as usize;
                if let Some([r, g, b]) = self.sample_pixel(px, py) {
                    sum[0] += u32::from(r);
                    sum[1] += u32::from(g);
                    sum[2] += u32::from(b);
                    count += 1;
                }
            }
        }
        if count == 0 {
            return FALLBACK_LANDMARK_RGB;
        }
        [
            ((sum[0] + count / 2) / count) as u8,
            ((sum[1] + count / 2) / count) as u8,
            ((sum[2] + count / 2) / count) as u8,
        ]
    }
}

/// Downscale a bi-planar NV12 image into a compact contiguous RGB8 buffer (`(width / factor) x (height / factor)`)
/// for lightweight cross-thread colour sampling without copying the full-resolution sensor buffer.
///
/// Each output pixel samples the centre of its `factor x factor` block in the source NV12 planes.
/// Returns `(rgb_bytes, out_width, out_height)` or `None` if dimensions/strides are invalid.
#[allow(clippy::too_many_arguments)]
pub fn downscale_nv12_to_rgb(
    y: &[u8],
    y_stride: usize,
    uv: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
    factor: usize,
    full_range: bool,
) -> Option<(Vec<u8>, usize, usize)> {
    let factor = factor.max(1);
    let out_w = width / factor;
    let out_h = height / factor;
    if out_w == 0 || out_h == 0 || y_stride < width || uv_stride < (width / 2) * 2 {
        return None;
    }
    let needed_y = (height - 1).checked_mul(y_stride)?.checked_add(width)?;
    let needed_uv = (height / 2)
        .saturating_sub(1)
        .checked_mul(uv_stride)?
        .checked_add((width / 2) * 2)?;
    if y.len() < needed_y || uv.len() < needed_uv {
        return None;
    }
    let mut out = vec![0u8; out_w * out_h * 3];
    let half = factor / 2;
    for oy in 0..out_h {
        let sy = (oy * factor + half).min(height - 1);
        let y_row = sy * y_stride;
        let uv_row = (sy / 2) * uv_stride;
        let dst_row = oy * out_w * 3;
        for ox in 0..out_w {
            let sx = (ox * factor + half).min(width - 1);
            let luma = y[y_row + sx];
            let uv_col = (sx / 2) * 2;
            let cb = uv[uv_row + uv_col];
            let cr = uv[uv_row + uv_col + 1];
            let rgb = if full_range {
                ycbcr_full_to_rgb(luma, cb, cr)
            } else {
                ycbcr_limited_to_rgb(luma, cb, cr)
            };
            let dst = dst_row + ox * 3;
            out[dst] = rgb[0];
            out[dst + 1] = rgb[1];
            out[dst + 2] = rgb[2];
        }
    }
    Some((out, out_w, out_h))
}

/// Bounded first-seen observation colour cache shared by 2D tracks and 3D landmarks.
///
/// The first time a keypoint/landmark ID is observed, its 3x3 image RGB colour is sampled and cached.
/// Subsequent 2D track observations and 3D landmark snapshots look up that same colour so every track
/// dot and its corresponding 3D landmark share one stable colour from the camera image.
#[derive(Debug, Clone)]
pub struct ObservationColors {
    colors: HashMap<u64, [u8; 3]>,
    order: VecDeque<u64>,
    max_entries: usize,
}

impl Default for ObservationColors {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_OBSERVATION_COLORS)
    }
}

impl ObservationColors {
    /// Create a cache holding at most `max_entries` IDs (oldest evicted FIFO when exceeded).
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            colors: HashMap::with_capacity(cap.min(4096)),
            order: VecDeque::with_capacity(cap.min(4096)),
            max_entries: cap,
        }
    }

    /// Clear all cached colours (call when VIO resets its map / track IDs).
    pub fn clear(&mut self) {
        self.colors.clear();
        self.order.clear();
    }

    /// Number of cached track/landmark colours.
    pub fn len(&self) -> usize {
        self.colors.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }

    fn insert_if_new(&mut self, id: u64, rgb: [u8; 3]) -> [u8; 3] {
        if let Some(&existing) = self.colors.get(&id) {
            return existing;
        }
        if self.colors.len() >= self.max_entries
            && let Some(oldest) = self.order.pop_front()
        {
            self.colors.remove(&oldest);
        }
        self.colors.insert(id, rgb);
        self.order.push_back(id);
        rgb
    }

    /// Record first-seen image colours for `(ids, positions_uv)` and return the aligned RGB colour
    /// for every keypoint (for `Points2D::with_colors`).
    ///
    /// `coord_scale = [img_w / tracked_w, img_h / tracked_h]` maps keypoint coordinates into `image`.
    pub fn observe_keypoints(
        &mut self,
        ids: &[u64],
        positions_uv: &[[f32; 2]],
        image: &ColorImage<'_>,
        coord_scale: [f32; 2],
    ) -> Vec<[u8; 3]> {
        let n = ids.len().min(positions_uv.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let id = ids[i];
            let rgb = if let Some(&cached) = self.colors.get(&id) {
                cached
            } else {
                let [u, v] = positions_uv[i];
                let sampled = image.sample_rgb_3x3(u * coord_scale[0], v * coord_scale[1]);
                self.insert_if_new(id, sampled)
            };
            out.push(rgb);
        }
        out
    }

    /// Record first-seen image colours directly from a frontend [`Keypoints`] camera view and return
    /// aligned RGB colours for every tracked keypoint.
    pub fn observe_flow_camera(
        &mut self,
        keypoints: &Keypoints,
        image: &ColorImage<'_>,
        coord_scale: [f32; 2],
    ) -> Vec<[u8; 3]> {
        let n = keypoints.ids.len();
        let mut out = Vec::with_capacity(n);
        for slot in 0..n {
            let id = keypoints.ids[slot].0;
            let rgb = if let Some(&cached) = self.colors.get(&id) {
                cached
            } else {
                let warp: [f32; 6] = keypoints.transforms.coefficients(slot);
                let sampled = image.sample_rgb_3x3(warp[4] * coord_scale[0], warp[5] * coord_scale[1]);
                self.insert_if_new(id, sampled)
            };
            out.push(rgb);
        }
        out
    }

    /// Look up the cached RGB colour for `id`, or [`FALLBACK_LANDMARK_RGB`] if never observed.
    pub fn color_of(&self, id: u64) -> [u8; 3] {
        self.colors
            .get(&id)
            .copied()
            .unwrap_or(FALLBACK_LANDMARK_RGB)
    }

    /// Look up aligned RGB colours for an iterator of landmark IDs (for `Points3D::with_colors`).
    pub fn colors_for(&self, ids: impl IntoIterator<Item = u64>) -> Vec<[u8; 3]> {
        ids.into_iter().map(|id| self.color_of(id)).collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rgb8_sample_3x3_averages_and_clamps_edges() {
        // 4x4 image: left half pure red, right half pure blue.
        let mut data = vec![0u8; 4 * 4 * 3];
        for y in 0..4 {
            for x in 0..4 {
                let off = (y * 4 + x) * 3;
                if x < 2 {
                    data[off] = 240;
                } else {
                    data[off + 2] = 180;
                }
            }
        }
        let img = ColorImage::Rgb8 {
            data: &data,
            stride: 12,
            width: 4,
            height: 4,
        };
        assert_eq!(img.sample_rgb_3x3(0.0, 0.0), [240, 0, 0]);
        assert_eq!(img.sample_rgb_3x3(3.0, 3.0), [0, 0, 180]);
        // Boundary pixel (x=1, y=1): 6 red neighbours + 3 blue neighbours -> (160, 0, 60).
        assert_eq!(img.sample_rgb_3x3(1.0, 1.0), [160, 0, 60]);
        assert_eq!(img.sample_rgb_3x3(f32::NAN, 1.0), FALLBACK_LANDMARK_RGB);
    }

    #[test]
    fn gray8_samples_replicated_luma() {
        let data = vec![42u8; 4 * 4];
        let img = ColorImage::Gray8 {
            data: &data,
            stride: 4,
            width: 4,
            height: 4,
        };
        assert_eq!(img.sample_rgb_3x3(2.0, 2.0), [42, 42, 42]);
    }

    #[test]
    fn nv12_full_and_limited_range_decode_primaries_and_gray() {
        // Neutral mid-gray: Cb=128, Cr=128.
        let y_full = vec![128u8; 4 * 4];
        let uv_gray = vec![128u8; 4 * 2];
        let full = ColorImage::Nv12FullRange {
            y: &y_full,
            y_stride: 4,
            uv: &uv_gray,
            uv_stride: 4,
            width: 4,
            height: 4,
        };
        assert_eq!(full.sample_rgb_3x3(1.0, 1.0), [128, 128, 128]);

        // Pure red in full-range BT.601: Y=76, Cb=85, Cr=255.
        let y_red = vec![76u8; 4 * 4];
        let uv_red: Vec<u8> = [85u8, 255u8].repeat(4);
        let red_full = ColorImage::Nv12FullRange {
            y: &y_red,
            y_stride: 4,
            uv: &uv_red,
            uv_stride: 4,
            width: 4,
            height: 4,
        };
        let [r, g, b] = red_full.sample_rgb_3x3(2.0, 2.0);
        assert!(r >= 250 && g <= 10 && b <= 10, "expected red, got [{r},{g},{b}]");

        // Limited-range white: Y=235, Cb=128, Cr=128 -> ~255.
        let y_white = vec![235u8; 4 * 4];
        let white_lim = ColorImage::Nv12LimitedRange {
            y: &y_white,
            y_stride: 4,
            uv: &uv_gray,
            uv_stride: 4,
            width: 4,
            height: 4,
        };
        let [rw, gw, bw] = white_lim.sample_rgb_3x3(1.0, 1.0);
        assert!(rw >= 254 && gw >= 254 && bw >= 254, "expected white, got [{rw},{gw},{bw}]");
    }

    #[test]
    fn downscale_nv12_to_rgb_preserves_spatial_colors() {
        // 8x4 full-range NV12: left 4 cols red (Y=76, Cb=85, Cr=255), right 4 cols blue (Y=29, Cb=255, Cr=107).
        let mut y = vec![0u8; 8 * 4];
        let mut uv = vec![0u8; 8 * 2];
        for row in 0..4 {
            for col in 0..8 {
                y[row * 8 + col] = if col < 4 { 76 } else { 29 };
            }
        }
        for row in 0..2 {
            for pair in 0..4 {
                let (cb, cr) = if pair < 2 { (85, 255) } else { (255, 107) };
                uv[row * 8 + pair * 2] = cb;
                uv[row * 8 + pair * 2 + 1] = cr;
            }
        }
        let (rgb, w, h) = downscale_nv12_to_rgb(&y, 8, &uv, 8, 8, 4, 2, true).unwrap();
        assert_eq!((w, h), (4, 2));
        let img = ColorImage::Rgb8 {
            data: &rgb,
            stride: w * 3,
            width: w,
            height: h,
        };
        let left = img.sample_rgb_3x3(0.0, 0.0);
        let right = img.sample_rgb_3x3(3.0, 1.0);
        assert!(left[0] >= 245 && left[2] <= 15, "left={left:?}");
        assert!(right[2] >= 245 && right[0] <= 15, "right={right:?}");
    }

    #[test]
    fn observation_colors_keeps_first_seen_evicts_fifo_and_clears() {
        let red = [220u8, 30, 40].repeat(4 * 4);
        let green = [20u8, 210, 50].repeat(4 * 4);
        let img_red = ColorImage::Rgb8 {
            data: &red,
            stride: 12,
            width: 4,
            height: 4,
        };
        let img_green = ColorImage::Rgb8 {
            data: &green,
            stride: 12,
            width: 4,
            height: 4,
        };
        let mut cache = ObservationColors::new(2);
        let c1 = cache.observe_keypoints(&[10, 20], &[[1.0, 1.0], [2.0, 2.0]], &img_red, [1.0, 1.0]);
        assert_eq!(c1, vec![[220, 30, 40], [220, 30, 40]]);

        // Re-observing ID 10 on a green frame keeps its first-seen red colour; new ID 30 gets green and evicts 10?
        // Wait: cache holds 2 -> adding 30 evicts oldest (10), keeping 20 (red) and 30 (green).
        let c2 = cache.observe_keypoints(&[10, 30], &[[1.0, 1.0], [2.0, 2.0]], &img_green, [1.0, 1.0]);
        assert_eq!(c2[0], [220, 30, 40]);
        assert_eq!(c2[1], [20, 210, 50]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.color_of(10), FALLBACK_LANDMARK_RGB);
        assert_eq!(cache.color_of(20), [220, 30, 40]);
        assert_eq!(cache.color_of(30), [20, 210, 50]);

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.color_of(20), FALLBACK_LANDMARK_RGB);
    }
}
