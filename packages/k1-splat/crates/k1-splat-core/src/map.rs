//! Live splat storage keeping parameters, Adam moments, and anchor IDs aligned across appends, pruning, and Morton reorders.

use crate::{fast_train::morton_sort_permutation, seeding::Seed};
use anyhow::{Result, ensure};
use brush_render::gaussian_splats::{SplatRenderMode, Splats};
use burn::{
    module::Param,
    optim::{AdamState, AdaptiveMomentumState},
    tensor::{Device, Gradients, Int, Tensor, TensorData},
};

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

pub(crate) struct Map {
    pub(crate) splats: Splats,
    pub(crate) ids: Vec<u32>,
    pub(crate) born_batch: Vec<usize>,
    pub(crate) transforms: Slots<2>,
    pub(crate) sh: Slots<3>,
    pub(crate) opacity: Slots<1>,
}

impl Map {
    pub(crate) fn append(
        map: &mut Option<Self>,
        seeds: Vec<Seed>,
        batch: usize,
        degree: u32,
        device: &Device,
    ) {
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
        let born = std::iter::repeat_n(batch, n);
        if let Some(m) = map {
            m.transforms
                .resize(&mut m.splats.transforms, Rows::Append(new.transforms.val()));
            m.sh.resize(&mut m.splats.sh_coeffs, Rows::Append(new.sh_coeffs.val()));
            m.opacity.resize(
                &mut m.splats.raw_opacities,
                Rows::Append(new.raw_opacities.val()),
            );
            m.ids.extend(ids);
            m.born_batch.extend(born);
        } else {
            *map = Some(Self {
                splats: new,
                ids: ids.collect(),
                born_batch: born.collect(),
                transforms: Slots::default(),
                sh: Slots::default(),
                opacity: Slots::default(),
            });
        }
    }

    pub(crate) async fn prune(
        &mut self,
        budget: usize,
        morton: bool,
        prune: bool,
        protect_since_batch: Option<usize>,
    ) -> Result<()> {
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
            indices.retain(|&i| {
                alpha[i] >= 0.01 || protect_since_batch.is_some_and(|b| self.born_batch[i] >= b)
            });
            ensure!(!indices.is_empty(), "all splats transparent");
            if indices.len() > budget {
                if let Some(b_min) = protect_since_batch {
                    let (mut fresh, mut old): (Vec<_>, Vec<_>) = indices
                        .into_iter()
                        .partition(|&i| self.born_batch[i] >= b_min);
                    if fresh.len() >= budget {
                        fresh
                            .select_nth_unstable_by(budget, |&a, &b| alpha[b].total_cmp(&alpha[a]));
                        fresh.truncate(budget);
                        indices = fresh;
                    } else {
                        let rem = budget - fresh.len();
                        if old.len() > rem {
                            old.select_nth_unstable_by(rem, |&a, &b| alpha[b].total_cmp(&alpha[a]));
                            old.truncate(rem);
                        }
                        fresh.extend(old);
                        indices = fresh;
                    }
                } else {
                    indices.select_nth_unstable_by(budget, |&a, &b| alpha[b].total_cmp(&alpha[a]));
                    indices.truncate(budget);
                }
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
        self.born_batch = indices.iter().map(|&i| self.born_batch[i]).collect();
        let data = TensorData::new(
            indices.into_iter().map(|i| i as i32).collect(),
            [self.ids.len()],
        );
        let keep: Tensor<1, Int> = Tensor::from_data(data, &self.splats.device());
        self.transforms
            .resize(&mut self.splats.transforms, Rows::Keep(keep.clone()));
        self.sh
            .resize(&mut self.splats.sh_coeffs, Rows::Keep(keep.clone()));
        self.opacity
            .resize(&mut self.splats.raw_opacities, Rows::Keep(keep.clone()));
        Ok(())
    }
}
