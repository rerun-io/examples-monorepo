use anyhow::{Result, ensure};
use glam::Vec3;
use rayon::prelude::*;

// Store the balanced k-d tree in median order to avoid one allocation per vertex.
fn partition(points: &mut [Vec3], axis: usize) {
    if points.len() < 2 {
        return;
    }
    let (left, _, right) =
        points.select_nth_unstable_by(points.len() / 2, |a, b| a[axis].total_cmp(&b[axis]));
    partition(left, (axis + 1) % 3);
    partition(right, (axis + 1) % 3);
}

fn nearest(points: &[Vec3], p: Vec3, axis: usize, best: &mut [f32; 4]) {
    if points.is_empty() {
        return;
    }
    let (left, rest) = points.split_at(points.len() / 2);
    let (pivot, right) = rest.split_first().unwrap();
    let d = p.distance_squared(*pivot);
    if d < best[3] {
        let i = best.partition_point(|&x| x < d);
        best.copy_within(i..3, i + 1);
        best[i] = d;
    }
    let delta = p[axis] - pivot[axis];
    let (near, far) = if delta < 0. {
        (left, right)
    } else {
        (right, left)
    };
    nearest(near, p, (axis + 1) % 3, best);
    if delta * delta < best[3] {
        nearest(far, p, (axis + 1) % 3, best);
    }
}

pub(super) fn neighbor_scales(points: &[Vec3]) -> Result<Vec<f32>> {
    ensure!(
        points.len() >= 4,
        "3-NN needs at least four vertices or an explicit scale"
    );
    let mut tree = points.to_vec();
    partition(&mut tree, 0);
    let mut scales: Vec<_> = points
        .par_iter()
        .map(|&p| {
            let mut best = [f32::INFINITY; 4];
            nearest(&tree, p, 0, &mut best);
            (best[1].sqrt() + best[2].sqrt() + best[3].sqrt()) / 3.
        })
        .collect();
    let min = scales
        .iter()
        .copied()
        .filter(|&x| x > 0.)
        .fold(f32::INFINITY, f32::min);
    ensure!(min.is_finite(), "mesh has no positive neighbor distances");
    for s in &mut scales {
        if *s == 0. {
            *s = min;
        }
    }
    Ok(scales)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_use_three_nearest_other_vertices_and_repair_duplicates() {
        let p = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y * 2.,
            Vec3::Z * 3.,
            Vec3::splat(10.),
        ];
        let scales = neighbor_scales(&p).unwrap();
        assert_eq!(scales[0], 2.);
        for (i, point) in p.iter().enumerate() {
            let mut distances = p.map(|v| v.distance(*point));
            distances.sort_by(f32::total_cmp);
            assert!((scales[i] - distances[1..4].iter().sum::<f32>() / 3.).abs() < 1e-5);
        }
        let dup = [Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::X];
        assert_eq!(neighbor_scales(&dup).unwrap(), vec![1.; 5]);
        assert!(neighbor_scales(&dup[..4]).is_err());
    }
}
