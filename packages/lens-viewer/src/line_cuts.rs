//! How a 2D lens view cuts 3D line segments so the GPU can bend them (`re_renderer::LineCuts`).
//!
//! The GPU moves each vertex to its lens position but draws straight pieces between vertices, so a long segment is cut
//! first, on the CPU, into pieces that each subtend at most `max_piece_angle` at the 2D view's eye.

use re_viewer::external::re_renderer::LineCuts;

/// The cut rule of one lens camera's 2D view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensSubdivision {
    /// The 2D view's eye in its world space: `(cx, cy, -f)`, `f` the mean focal length in pixels.
    pub eye: glam::Vec3,
    /// Undoes the 2D view's affine copy of the camera frame: `metric = (p - eye) * metric_scale`.
    pub metric_scale: glam::Vec3,
    /// Largest angle a piece may subtend at the eye, in radians.
    pub max_piece_angle: f32,
    /// The logged field limit (`MaxHalfFieldAngle`), radians off the optical axis; `None` when there is none.
    pub max_field_angle: Option<f32>,
}

impl LensSubdivision {
    /// Most pieces one segment is cut into (a segment through the eye would need infinitely many).
    pub const MAX_PIECES: usize = 512;

    /// The cut for a lens with focal lengths `fx fy`, principal point `c` and an optional field limit: each piece's
    /// chord stays within about 0.1 pixel of the curve (sag ~ f a^2 / 8 for a piece subtending `a`), between 0.2 and
    /// 3 degrees.
    pub fn for_lens(c: glam::Vec2, fx: f32, fy: f32, max_field_angle: Option<f32>) -> Self {
        let f = f32::midpoint(fx, fy);
        let angle = (8.0 * 0.1 / f.max(1.0)).sqrt();
        Self {
            eye: c.extend(-f),
            metric_scale: glam::vec3(500.0 / fx, 500.0 / fy, 500.0 / f),
            max_piece_angle: angle.clamp(0.2_f32.to_radians(), 3.0_f32.to_radians()),
            max_field_angle,
        }
    }

    /// The number of equal-angle pieces of `a -> b`, and the angle it subtends at the eye.
    fn pieces(&self, a: glam::Vec3, b: glam::Vec3) -> (usize, f32) {
        let (ra, rb) = (a - self.eye, b - self.eye);
        let theta = if ra.length() > 0.0 && rb.length() > 0.0 {
            ra.angle_between(rb)
        } else {
            0.0
        };
        let pieces = if theta.is_finite() {
            ((theta / self.max_piece_angle).ceil() as usize).clamp(1, Self::MAX_PIECES)
        } else {
            1
        };
        (pieces, theta)
    }

    /// The fraction of `a -> b` nearest the optical axis, when it is inside the logged field and both ends are not.
    fn axis_seed(&self, a: glam::Vec3, b: glam::Vec3) -> Option<f32> {
        let limit = self.max_field_angle?;
        let off_axis = |p: glam::Vec3| p.truncate().length().atan2(p.z);
        let (ma, mb) = (
            (a - self.eye) * self.metric_scale,
            (b - self.eye) * self.metric_scale,
        );
        if off_axis(ma) <= limit || off_axis(mb) <= limit {
            return None;
        }
        // z / |p| along p(t) = ma + t d has one stationary point: t = (a_z a.d - d_z |a|^2) / (d_z a.d - a_z |d|^2).
        let d = mb - ma;
        let den = d.z * ma.dot(d) - ma.z * d.length_squared();
        let t = (ma.z * ma.dot(d) - d.z * ma.length_squared()) / den;
        (t.is_finite() && t > 0.0 && t < 1.0 && off_axis(ma + t * d) <= limit).then_some(t)
    }
}

impl LineCuts for LensSubdivision {
    fn num_cuts(&self, a: glam::Vec3, b: glam::Vec3) -> usize {
        let (pieces, _) = self.pieces(a, b);
        pieces - 1 + usize::from(self.axis_seed(a, b).is_some())
    }

    /// Equal angles apart as seen from the eye, plus the point nearest the optical axis when only that point is inside
    /// the logged field (a segment can cross a narrow field between two ends outside it).
    fn push_cuts(&self, a: glam::Vec3, b: glam::Vec3, out: &mut Vec<f32>) {
        let (pieces, theta) = self.pieces(a, b);
        let (da, db) = ((a - self.eye).length(), (b - self.eye).length());
        let start = out.len();
        out.extend((1..pieces).map(|k| {
            // Law of sines: the point of a -> b seen at angle `alpha` from `a`.
            let alpha = theta * k as f32 / pieces as f32;
            let (num, rest) = (da * alpha.sin(), db * (theta - alpha).sin());
            if num + rest > 0.0 {
                num / (num + rest)
            } else {
                k as f32 / pieces as f32
            }
        }));
        out.extend(self.axis_seed(a, b));
        out[start..].sort_by(f32::total_cmp);
    }
}
