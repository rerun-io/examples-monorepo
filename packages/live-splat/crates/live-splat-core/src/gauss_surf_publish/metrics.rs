pub fn quantize_depth_m_to_mm(m: f32) -> u16 {
    if m.is_finite() {
        (m * 1000.).round_ties_even() as u16
    } else {
        0
    }
}
pub fn quantize_normal_to_uint8(n: f32) -> u8 {
    ((n.clamp(-1., 1.) + 1.) * 127.5).round_ties_even() as u8
}

pub fn decode_normal_codes(rgb: [u8; 3]) -> [f32; 3] {
    rgb.map(|c| {
        if c == 128 {
            0.
        } else {
            c as f32 / 255. * 2. - 1.
        }
    })
}

pub fn angular_error_degrees(a: [f32; 3], b: [f32; 3]) -> Option<f32> {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let la = dot(a, a).sqrt();
    let lb = dot(b, b).sqrt();
    (la > 1e-6 && lb > 1e-6 && la.is_finite() && lb.is_finite())
        .then(|| (dot(a, b) / (la * lb)).clamp(-1., 1.).acos().to_degrees())
}

pub fn viridis_like(value: f32) -> [u8; 3] {
    const X: [f32; 6] = [0., 0.2, 0.4, 0.6, 0.8, 1.];
    const RGB: [[f64; 3]; 6] = [
        [68., 1., 84.],
        [65., 68., 135.],
        [42., 120., 142.],
        [34., 168., 132.],
        [122., 209., 81.],
        [253., 231., 37.],
    ];
    let x = value.clamp(0., 1.);
    let i = X[1..5].partition_point(|&v| v < x);
    // np.interp widens both the knots and samples before interpolation.
    let t = (x as f64 - X[i] as f64) / (X[i + 1] as f64 - X[i] as f64);
    std::array::from_fn(|c| {
        ((RGB[i][c] + t * (RGB[i + 1][c] - RGB[i][c])) as f32).round_ties_even() as u8
    })
}

pub struct TriageErrors {
    pub maps: [Vec<u8>; 3],
    pub means: [f64; 3],
}

pub const MAXIMA: [f32; 3] = [0.5, 0.5, 45.];

pub fn compute_triage_errors(
    source_rgb: &[u8],
    rgb: &[u8],
    mesh_m: &[f32],
    depth_mm: &[u16],
    moge: &[u8],
    normal: &[u8],
) -> Option<TriageErrors> {
    let n = depth_mm.len();
    if mesh_m.len() != n
        || [source_rgb, rgb, moge, normal]
            .iter()
            .any(|s| s.len() != 3 * n)
    {
        return None;
    }
    let mut maps = std::array::from_fn(|_| Vec::with_capacity(n * 3));
    let mut sums = [0.; 3];
    let mut counts = [0usize; 3];
    for i in 0..n {
        if depth_mm[i] == 0 {
            for map in &mut maps {
                map.extend_from_slice(&[0; 3]);
            }
            continue;
        }
        let rgb_error = (3 * i..3 * i + 3)
            .map(|c| (source_rgb[c] as f32 / 255. - rgb[c] as f32 / 255.).abs())
            .sum::<f32>()
            / 3.;
        let d = mesh_m[i];
        let depth = (d.is_finite() && d > 0.).then(|| (depth_mm[i] as f32 / 1000. - d).abs());
        let decode = |v: &[u8]| decode_normal_codes(v.as_chunks::<3>().0[i]);
        let angle = angular_error_degrees(decode(normal), decode(moge));
        for (j, error) in [Some(rgb_error), depth, angle].into_iter().enumerate() {
            let color = if let Some(e) = error {
                sums[j] += e as f64;
                counts[j] += 1;
                viridis_like(e / MAXIMA[j])
            } else {
                [0; 3]
            };
            maps[j].extend_from_slice(&color);
        }
    }
    Some(TriageErrors {
        maps,
        means: std::array::from_fn(|i| sums[i] / counts[i] as f64),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn triage_vectors() {
        assert_eq!(viridis_like(0.), [68, 1, 84]);
        assert_eq!(viridis_like(1.), [253, 231, 37]);
        let z = [0., 0., 1.];
        assert_eq!(angular_error_degrees(z, z), Some(0.));
        assert_eq!(angular_error_degrees(z, [0.; 3]), None);
        let errors = compute_triage_errors(
            &[255; 6],
            &[0; 6],
            &[1.5, 1.],
            &[1000, 0],
            &[128, 255, 128, 128, 128, 255],
            &[128, 128, 255, 128, 128, 128],
        )
        .unwrap();
        assert_eq!(errors.means, [1., 0.5, 90.]);
        for map in errors.maps {
            assert_eq!(map, [253, 231, 37, 0, 0, 0]);
        }
    }
    #[test]
    fn quantization_matches_torch() {
        assert_eq!(
            [f32::NAN, f32::INFINITY, -1., 0., 0.0005, 0.0015, 1.234, 80.]
                .map(quantize_depth_m_to_mm),
            [0, 0, 0, 0, 0, 2, 1234, 65535]
        );
        assert_eq!(
            [-2., -0.5, 0., 0.5, 1.2].map(quantize_normal_to_uint8),
            [0, 64, 128, 191, 255]
        );
    }
}
