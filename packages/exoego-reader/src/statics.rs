//! Typed reads of a segment's static components, keyed `"{entity}:{component}"`.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use arrow::array::{Array, ArrayRef, FixedSizeListArray, Float64Array, ListArray, StringArray};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use re_entity_db::EntityDb;

use crate::source::Segment;

pub const WORLD: &str = "/world";
pub type Statics = BTreeMap<String, ArrayRef>;

pub fn unwrap_lists(mut array: ArrayRef) -> ArrayRef {
    loop {
        if let Some(list) = array.as_any().downcast_ref::<FixedSizeListArray>() {
            array = list.values().clone();
        } else if let Some(list) = array.as_any().downcast_ref::<ListArray>() {
            // `values()` is the whole child buffer; one row's list is only its offsets' span of it.
            let offsets = list.value_offsets();
            let (start, end) = (offsets[0] as usize, offsets[list.len()] as usize);
            array = list.values().slice(start, end - start);
        } else {
            return array;
        }
    }
}

pub fn flat(statics: &Statics, key: &str) -> Result<ArrayRef> {
    let array = unwrap_lists(
        statics
            .get(key)
            .with_context(|| format!("missing static {key}"))?
            .clone(),
    );
    ensure!(array.null_count() == 0, "null static {key}");
    Ok(array)
}

pub fn flat_values(value: &ArrayRef) -> Result<Vec<f64>> {
    let array = cast(&unwrap_lists(value.clone()), &DataType::Float64)?;
    let values = array
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("expected numbers")?;
    ensure!(
        values.null_count() == 0 && values.values().iter().all(|v| v.is_finite()),
        "expected finite numbers"
    );
    Ok(values.values().to_vec())
}

pub fn numbers<const N: usize>(statics: &Statics, key: &str) -> Result<[f64; N]> {
    let value = statics
        .get(key)
        .with_context(|| format!("missing static {key}"))?;
    flat_values(value)?
        .try_into()
        .map_err(|_| anyhow::anyhow!("{key}: expected {N} finite values"))
}

pub fn optional_number(statics: &Statics, key: &str) -> Result<Option<f64>> {
    statics
        .contains_key(key)
        .then(|| numbers::<1>(statics, key).map(|v| v[0]))
        .transpose()
}

pub fn typed_scalar<A: Array + 'static, T>(
    statics: &Statics,
    key: &str,
    expected: &str,
    extract: impl FnOnce(&A) -> Result<T>,
) -> Result<T> {
    let array = flat(statics, key)?;
    let typed = array
        .as_any()
        .downcast_ref::<A>()
        .with_context(|| format!("{key}: expected {expected}"))?;
    ensure!(typed.len() == 1, "{key}: expected one {expected}");
    extract(typed)
}

pub fn string(statics: &Statics, key: &str) -> Result<String> {
    typed_scalar::<StringArray, _>(statics, key, "string", |a| Ok(a.value(0).into()))
}

pub fn optional_string(statics: &Statics, key: &str) -> Result<Option<String>> {
    statics
        .contains_key(key)
        .then(|| string(statics, key))
        .transpose()
}

/// Fetch the static chunks of `entities` into a `Statics` map and into `tf_db` for `re_tf`.
/// A static written more than once keeps its last write, as in the viewer.
pub async fn load_statics(
    segment: &mut Segment,
    entities: &[String],
    tf_db: &mut EntityDb,
) -> Result<Statics> {
    let ids = segment.static_chunks(entities);
    let mut statics = Statics::new();
    segment
        .fetch(&ids, |chunk| {
            for column in chunk.components().values() {
                let key = format!("{}:{}", chunk.entity_path(), column.descriptor.component);
                let Some(row) = (0..column.list_array.len())
                    .rev()
                    .find(|&row| column.list_array.is_valid(row))
                else {
                    continue;
                };
                let value = column.list_array.value(row);
                if let Some(previous) = statics.insert(key.clone(), value.clone()) {
                    ensure!(previous == value, "conflicting static {key}");
                }
            }
            tf_db
                .add_chunk(&Arc::new(chunk))
                .context("insert static chunk into re_tf EntityDb")?;
            Ok(())
        })
        .await?;
    Ok(statics)
}
