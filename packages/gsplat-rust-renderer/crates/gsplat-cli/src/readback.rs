//! Burn tensor readback helpers.
//!
//! Burn 0.23's `into_data_async` / `into_scalar_async` futures exceed the
//! 16 KiB `clippy::large_futures` threshold (~18.5 KiB); boxing once here keeps
//! every call site to a single expression without relaxing the workspace lint.

use anyhow::Result;
use burn::tensor::Tensor;

pub async fn read_f32<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
    let data = Box::pin(tensor.into_data_async()).await?;
    Ok(data.try_into_vec::<f32>()?)
}

pub async fn read_scalar(tensor: Tensor<1>) -> Result<f32> {
    Ok(Box::pin(tensor.into_scalar_async::<f32>()).await?)
}
