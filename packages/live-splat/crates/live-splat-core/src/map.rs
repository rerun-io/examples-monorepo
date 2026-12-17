//! Live splat storage keeping parameters, Adam moments, and anchor IDs aligned across appends, pruning, and Morton reorders.

use crate::{
    fast_train::morton_sort_permutation,
    seeding::{Occupancy, Seed},
};
use anyhow::{Result, ensure};
use brush_render::{
    gaussian_splats::{SplatRenderMode, Splats, inverse_sigmoid},
    sh::rgb_to_sh,
};
use burn::{
    module::Param,
    optim::{AdamState, AdaptiveMomentumState},
    tensor::{Device, Gradients, Int, Tensor, TensorData},
};
use glam::Vec3;
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};

// Parameters, optimizer rows and anchor IDs always share the same ordering.
pub(crate) enum Rows<const D: usize> {
    Append(Tensor<D>),
    Keep(Tensor<1, Int>),
}

#[derive(Default)]
pub(crate) struct Slots<const D: usize>(pub(crate) Option<AdamState<D>>);

impl<const D: usize> Slots<D> {
    pub(crate) fn resize(&mut self, param: &mut Param<Tensor<D>>, rows: Rows<D>) {
        let change = |x: Tensor<D>, moment: bool| match &rows {
            Rows::Append(new) => Tensor::cat(
                vec![
                    x,
                    if moment {
                        new.zeros_like()
                    } else {
                        new.clone()
                    },
                ],
                0,
            ),
            Rows::Keep(keep) => x.select(0, keep.clone()),
        };
        *param = param.clone().map(|x| change(x, false));
        if let Some(state) = self.0.as_mut() {
            let m = &mut state.momentum;
            m.moment_1 = change(m.moment_1.clone(), true);
            m.moment_2 = change(m.moment_2.clone(), true);
        }
    }

    pub(crate) fn take(
        &mut self,
        param: &Param<Tensor<D>>,
        grads: &mut Gradients,
    ) -> (usize, crate::splat_adam::Input<D>) {
        let t = param.val();
        let grad = t.grad_remove(grads).expect("missing splat gradient");
        let value = t.inner();
        let (time, first, second) = if let Some(state) = self.0.take() {
            let m = state.momentum;
            (m.time + 1, m.moment_1, m.moment_2)
        } else {
            (1, Tensor::zeros_like(&value), Tensor::zeros_like(&value))
        };
        (time, (value, first, second, grad))
    }

    pub(crate) fn put(
        &mut self,
        param: &mut Param<Tensor<D>>,
        time: usize,
        (value, first, second): crate::splat_adam::State<D>,
    ) {
        self.0 = Some(AdamState::new(AdaptiveMomentumState::new(
            time, first, second,
        )));
        *param = param
            .clone()
            .map(|_| Tensor::from_inner(value).require_grad());
    }
}

pub struct Map {
    pub(crate) splats: Splats,
    pub(crate) ids: Vec<u32>,
    pub(crate) transforms: Slots<2>,
    pub(crate) sh: Slots<3>,
    pub(crate) opacity: Slots<1>,
    pub(crate) fast_adam: crate::splat_adam::FastAdam,
}

impl Map {
    pub(crate) fn append(map: &mut Option<Self>, seeds: Vec<Seed>, degree: u32, device: &Device) {
        let n = seeds.len();
        if n == 0 {
            return;
        }
        let new = Splats::from_raw(
            seeds.iter().flat_map(|s| s.mean.to_array()).collect(),
            [1., 0., 0., 0.].repeat(n),
            seeds.iter().flat_map(|s| [s.log_scale; 3]).collect(),
            seeds.iter().flat_map(|s| s.dc.to_array()).collect(),
            vec![0.; n],
            SplatRenderMode::Default,
            device,
        )
        .with_sh_degree(degree);
        let ids = seeds.into_iter().map(|s| s.anchor_id);
        if let Some(m) = map {
            m.transforms
                .resize(&mut m.splats.transforms, Rows::Append(new.transforms.val()));
            m.sh.resize(&mut m.splats.sh_coeffs, Rows::Append(new.sh_coeffs.val()));
            m.opacity.resize(
                &mut m.splats.raw_opacities,
                Rows::Append(new.raw_opacities.val()),
            );
            if let Some(state) = m.fast_adam.state.take() {
                let extra = Tensor::zeros([n, state.dims()[1]], device);
                m.fast_adam.state = Some(Tensor::cat(vec![state, extra], 0));
            }
            m.ids.extend(ids);
        } else {
            *map = Some(Self {
                splats: new,
                ids: ids.collect(),
                transforms: Slots::default(),
                sh: Slots::default(),
                opacity: Slots::default(),
                fast_adam: Default::default(),
            });
        }
    }

    pub(crate) async fn prune(&mut self, budget: usize, morton: bool, prune: bool) -> Result<()> {
        if !prune && !morton {
            return Ok(());
        }
        let mut indices: Vec<_> = (0..self.ids.len()).collect();
        if prune {
            let alpha = self
                .splats
                .opacities()
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?;
            indices.retain(|&i| alpha[i] >= 0.01);
            ensure!(!indices.is_empty(), "all splats transparent");
            if indices.len() > budget {
                indices.select_nth_unstable_by(budget, |&a, &b| alpha[b].total_cmp(&alpha[a]));
                indices.truncate(budget);
            }
        }
        if morton {
            // Compose pruning and Morton ordering before gathering any GPU rows.
            let means = self
                .splats
                .means()
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?;
            let points = means.as_chunks::<3>().0;
            let survivors: Vec<_> = indices.iter().map(|&i| points[i]).collect();
            ensure!(
                survivors.iter().flatten().all(|x| x.is_finite()),
                "nonfinite splat position"
            );
            indices = morton_sort_permutation(&survivors)
                .into_iter()
                .map(|i| indices[i as usize])
                .collect();
        } else if indices.len() == self.ids.len() {
            return Ok(());
        }
        self.ids = indices.iter().map(|&i| self.ids[i]).collect();
        let data = TensorData::new(
            indices.into_iter().map(|i| i as i32).collect(),
            [self.ids.len()],
        );
        let keep: Tensor<1, Int> = Tensor::from_data(data, &self.splats.device());
        if let Some(state) = self.fast_adam.state.take() {
            self.fast_adam.state = Some(state.select(0, keep.clone()));
        }
        self.transforms
            .resize(&mut self.splats.transforms, Rows::Keep(keep.clone()));
        self.sh
            .resize(&mut self.splats.sh_coeffs, Rows::Keep(keep.clone()));
        self.opacity
            .resize(&mut self.splats.raw_opacities, Rows::Keep(keep.clone()));
        Ok(())
    }
}

mod mesh;

#[derive(Clone, Debug)]
pub struct MeshSeed {
    pub positions: Vec<Vec3>,
    pub colors: Vec<[u8; 3]>,
    /// Linear standard deviations in metres. None selects mean 3-NN distance.
    pub scales: Option<Vec<Vec3>>,
}

impl MeshSeed {
    fn validate(&self) -> Result<()> {
        let n = self.positions.len();
        ensure!(
            n > 0 && n == self.colors.len() && self.positions.iter().all(|p| p.is_finite()),
            "invalid mesh positions or colors"
        );
        if let Some(s) = &self.scales {
            ensure!(
                s.len() == n && s.iter().all(|v| v.is_finite() && v.min_element() > 0.),
                "expected a positive scale per vertex"
            );
        }
        Ok(())
    }

    pub fn decimate(self, voxel_size: Option<f32>, cap: usize) -> Result<Self> {
        self.validate()?;
        ensure!(
            cap > 0 && voxel_size.is_none_or(|x| x.is_finite() && x > 0.),
            "invalid mesh decimation"
        );
        if voxel_size.is_none() && self.positions.len() <= cap {
            return Ok(self);
        }
        let mut grid = voxel_size.map(Occupancy::new);
        let mut keep: Vec<_> = (0..self.positions.len())
            .filter(|&i| grid.as_mut().is_none_or(|g| g.insert(self.positions[i])))
            .collect();
        if keep.len() > cap {
            // Taking an ordered prefix would discard whole regions of a scanned mesh.
            keep.shuffle(&mut StdRng::seed_from_u64(42));
            keep.truncate(cap);
        }
        Ok(Self {
            positions: keep.iter().map(|&i| self.positions[i]).collect(),
            colors: keep.iter().map(|&i| self.colors[i]).collect(),
            scales: self.scales.map(|v| keep.iter().map(|&i| v[i]).collect()),
        })
    }
}

impl Map {
    pub fn from_mesh_seeds(
        positions: Vec<Vec3>,
        colors: Vec<[u8; 3]>,
        scales: Option<Vec<Vec3>>,
        sh_degree: u32,
        device: &Device,
    ) -> Result<Self> {
        let seed = MeshSeed {
            positions,
            colors,
            scales,
        };
        seed.validate()?;
        ensure!(sh_degree <= 3, "SH degree must be <=3");
        let n = seed.positions.len();
        let mut rng = StdRng::seed_from_u64(42);
        let (logs, rotations) = if let Some(scales) = seed.scales {
            (
                scales
                    .into_iter()
                    .flat_map(|v| v.to_array().map(f32::ln))
                    .collect(),
                [1., 0., 0., 0.].repeat(n),
            )
        } else {
            // Random orientations break the argmin tie of isotropic seeds without a preferred world axis.
            let logs = mesh::neighbor_scales(&seed.positions)?
                .into_iter()
                .flat_map(|d| [d.ln(); 3])
                .collect();
            let rotations = (0..n)
                .flat_map(|_| {
                    let u = rng.random::<f32>();
                    let (a, b) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
                    let (c, d) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
                    [
                        (1. - u).sqrt() * a,
                        (1. - u).sqrt() * b,
                        u.sqrt() * c,
                        u.sqrt() * d,
                    ]
                })
                .collect();
            (logs, rotations)
        };
        let splats = Splats::from_raw(
            seed.positions
                .into_iter()
                .flat_map(|p| p.to_array())
                .collect(),
            rotations,
            logs,
            seed.colors
                .into_iter()
                .flat_map(|rgb| rgb_to_sh(Vec3::from_array(rgb.map(f32::from)) / 255.).to_array())
                .collect(),
            vec![inverse_sigmoid(0.1); n],
            SplatRenderMode::Default,
            device,
        )
        .with_sh_degree(sh_degree);
        Ok(Self {
            splats,
            ids: vec![u32::MAX; n],
            transforms: Slots::default(),
            sh: Slots::default(),
            opacity: Slots::default(),
            fast_adam: Default::default(),
        })
    }

    pub fn splats(&self) -> &Splats {
        &self.splats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinning_preserves_vertex_attributes_and_caps_seeds() {
        let mesh = MeshSeed {
            positions: vec![Vec3::ZERO, Vec3::splat(0.01), Vec3::X, Vec3::Y],
            colors: vec![[1; 3], [2; 3], [3; 3], [4; 3]],
            scales: Some(vec![
                Vec3::ONE,
                Vec3::splat(2.),
                Vec3::splat(3.),
                Vec3::splat(4.),
            ]),
        };
        let thin = mesh.decimate(Some(0.1), 3).unwrap();
        assert_eq!(thin.positions, [Vec3::ZERO, Vec3::X, Vec3::Y]);
        assert_eq!(thin.colors, [[1; 3], [3; 3], [4; 3]]);
        assert_eq!(thin.scales.as_ref().unwrap()[1], Vec3::splat(3.));
        assert_eq!(thin.decimate(None, 2).unwrap().positions.len(), 2);
    }
}
