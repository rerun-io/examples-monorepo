//! Fixed-budget relocation into low-opacity slots.

use crate::map::Map;
use anyhow::{Result, ensure};
use burn::tensor::{IndexingUpdateOp::Assign, Int, Tensor, TensorData, s};

impl Map {
    pub(crate) async fn relocate(&mut self, gradient: Tensor<2>, budget: usize) -> Result<()> {
        let n = self.ids.len();
        ensure!(n <= budget, "relocation requires a bounded map");
        if n < 2 {
            return Ok(());
        }
        let device = self.splats.device();
        let logits = self.splats.raw_opacities.val();
        let cutoff = (0.01f32 / 0.99).ln();
        let norm2 = self.splats.rotations().square().sum_dim(1).reshape([n]);
        let invalid = norm2
            .clone()
            .lower_elem(1e-20)
            .bool_or(norm2.is_finite().bool_not());
        let score = gradient
            .slice(s![.., 0..3])
            .abs()
            .max_dim(1)
            .reshape([n])
            .mask_fill(logits.clone().lower_elem(cutoff).bool_or(invalid), 0.);

        // Stride across Morton runs to pair distant vacancies and visible parents.
        // Disjoint groups bound both the work and the anchor-ID transfer.
        let groups = n.div_ceil(32);
        let grouped = |x: Tensor<1>, fill: f32| {
            let pad = 32 * groups - n;
            let padded = if pad > 0 {
                Tensor::cat(vec![x, Tensor::full([pad], fill, &device)], 0)
            } else {
                x
            };
            padded.reshape([32, groups])
        };
        let (best, parent) = grouped(score, 0.).max_dim_with_indices(0);
        let (worst, dead) = grouped(logits, 0.).min_dim_with_indices(0);
        let skip = best
            .lower_equal_elem(0.)
            .bool_or(worst.greater_equal_elem(cutoff));
        let pair = Tensor::cat(vec![parent.mask_fill(skip, -1), dead], 0);
        let moves = pair.into_data_async().await?.try_into_vec::<i32>()?;
        let mut parents = vec![];
        let mut destinations = vec![];
        for i in 0..groups {
            if moves[i] < 0 {
                continue;
            }
            let parent = moves[i] as usize * groups + i;
            let dead = moves[groups + i] as usize * groups + i;
            self.ids[dead] = self.ids[parent];
            parents.push(parent as i32);
            destinations.push(dead as i32);
        }
        let count = parents.len();
        if count == 0 {
            return Ok(());
        }
        let indices =
            |x: Vec<i32>| Tensor::<1, Int>::from_data(TensorData::new(x, [count]), &device);
        let parent = indices(parents);
        let dead = indices(destinations);
        let both = Tensor::cat(vec![parent.clone(), dead.clone()], 0);
        let t = self.splats.transforms.val().select(0, parent.clone());
        let center = t.clone().slice(s![.., 0..3]);
        let q = t.clone().slice(s![.., 3..7]);
        let logs = t.slice(s![.., 7..10]);
        let axis = logs
            .clone()
            .argmax(1)
            .equal(Tensor::<1, Int>::arange(0..3, &device).reshape([1, 3]))
            .float();
        // Halving sigma leaves 3/4 of the variance in the separation of the means.
        let local = axis.clone() * logs.clone().clamp(-30., 30.).exp() * (3f32.sqrt() / 2.);
        let unit = q.clone() / q.square().sum_dim(1).clamp_min(1e-20).sqrt();
        let xyz = unit.clone().slice(s![.., 1..4]);
        let uv = xyz.clone().cross(local.clone(), 1);
        let offset =
            local + (uv.clone() * unit.clone().slice(s![.., 0..1]) + xyz.cross(uv, 1)) * 2.;
        let child_logs = logs - axis * std::f32::consts::LN_2;
        let child = |pos| Tensor::cat(vec![pos, unit.clone(), child_logs.clone()], 1);
        let children = Tensor::cat(
            vec![
                child(center.clone() - offset.clone()),
                child(center + offset),
            ],
            0,
        );
        self.splats.transforms = self
            .splats
            .transforms
            .clone()
            .map(|x| x.select_assign(0, both.clone(), children, Assign));
        fn inherit<const D: usize>(
            x: Tensor<D>,
            parent: &Tensor<1, Int>,
            dead: &Tensor<1, Int>,
        ) -> Tensor<D> {
            let values = x.clone().select(0, parent.clone());
            x.select_assign(0, dead.clone(), values, Assign)
        }
        self.splats.sh_coeffs = self
            .splats
            .sh_coeffs
            .clone()
            .map(|x| inherit(x, &parent, &dead));
        self.splats.raw_opacities = self
            .splats
            .raw_opacities
            .clone()
            .map(|x| inherit(x, &parent, &dead));
        self.splats.min_scale = self
            .splats
            .min_scale
            .take()
            .map(|x| inherit(x, &parent, &dead));
        if let Some(state) = self.fast_adam.state.take() {
            let cleared = Tensor::zeros([2 * count, state.dims()[1]], &device);
            self.fast_adam.state = Some(state.select_assign(0, both, cleared, Assign));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seeding::Seed;
    use burn::backend::wgpu::WgpuDevice;
    use glam::Vec3;

    #[tokio::test]
    async fn relocation_preserves_rotated_covariance_budget_and_anchors() -> Result<()> {
        let device = burn::tensor::Device::from(WgpuDevice::default());
        let mut map = None;
        let seeds = (0..3)
            .map(|i| Seed {
                mean: Vec3::new(i as f32, 0., 0.),
                dc: Vec3::splat(i as f32),
                log_scale: 0.,
                anchor_id: 10 + i,
            })
            .collect();
        Map::append(&mut map, seeds, 1, &device);
        let mut map = map.unwrap();
        let q = std::f32::consts::FRAC_1_SQRT_2;
        map.splats.transforms = map.splats.transforms.map(|_| {
            Tensor::from_floats(
                [
                    [0., 0., 0., 1., 0., 0., 0., 0., 0., 0.],
                    [1., 0., 0., q, 0., 0., q, 2f32.ln(), 0., 0.],
                    [2., 0., 0., 1., 0., 0., 0., 0., 0., 0.],
                ],
                &device,
            )
        });
        map.splats.raw_opacities = map
            .splats
            .raw_opacities
            .map(|_| Tensor::from_floats([0., 1., -8.], &device));
        map.fast_adam.state = Some(Tensor::ones([3, 24], &device));
        let grad = Tensor::from_floats([[1.; 10], [-3.; 10], [5.; 10]], &device);
        map.relocate(grad.clone(), 3).await?;
        assert_eq!(map.ids, [10, 11, 11]);
        assert_eq!(map.splats.num_splats(), 3);
        let transforms = map
            .splats
            .transforms
            .val()
            .into_data_async()
            .await?
            .try_into_vec::<f32>()?;
        assert!(transforms.iter().all(|x| x.is_finite()));
        let rows = transforms.as_chunks::<10>().0;
        for row in &rows[1..] {
            assert!((row[0] - 1.).abs() < 1e-5 && row[2].abs() < 1e-5);
            assert!((row[1].abs() - 3f32.sqrt()).abs() < 1e-5);
            assert!((row[1].powi(2) + (2. * row[7]).exp() - 4.).abs() < 1e-5);
            assert_eq!(row[8..], [0., 0.]);
        }
        assert!((rows[1][1] + rows[2][1]).abs() < 1e-5);
        let sh = map
            .splats
            .sh_coeffs
            .val()
            .into_data_async()
            .await?
            .try_into_vec::<f32>()?;
        assert_eq!(sh[12..24], sh[24..]);
        assert_eq!(
            map.splats
                .raw_opacities
                .val()
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?,
            [0., 1., 1.]
        );
        let state = map
            .fast_adam
            .state
            .as_ref()
            .unwrap()
            .clone()
            .into_data_async()
            .await?
            .try_into_vec::<i32>()?;
        assert_eq!(state[..24], [1; 24]);
        assert_eq!(state[24..], [0; 48]);
        map.relocate(grad, 3).await?;
        assert_eq!(map.ids, [10, 11, 11]);
        Ok(())
    }

    #[tokio::test]
    async fn partial_groups_keep_a_finite_map_without_valid_parents() -> Result<()> {
        let device = burn::tensor::Device::from(WgpuDevice::default());
        for n in [1, 2, 31, 32, 33, 65] {
            let mut map = None;
            let seeds = (0..n)
                .map(|i| Seed {
                    mean: Vec3::ZERO,
                    dc: Vec3::ZERO,
                    log_scale: -20.,
                    anchor_id: i as u32,
                })
                .collect();
            Map::append(&mut map, seeds, 0, &device);
            let mut map = map.unwrap();
            map.splats.raw_opacities = map
                .splats
                .raw_opacities
                .map(|_| Tensor::full([n], -30., &device));
            map.relocate(Tensor::ones([n, 10], &device), n).await?;
            assert_eq!(map.ids, (0..n as u32).collect::<Vec<_>>());
            assert_eq!(map.splats.num_splats() as usize, n);
            assert!(
                map.splats
                    .transforms
                    .val()
                    .into_data_async()
                    .await?
                    .try_into_vec::<f32>()?
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
        Ok(())
    }
}
