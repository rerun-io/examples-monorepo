//! SLAM-specific static component reads built on `exoego_reader::statics`.

use anyhow::{Result, bail, ensure};
use arrow::array::{Float64Array, Int64Array};

pub(super) use exoego_reader::statics::{
    Statics, WORLD, flat_values, numbers, optional_number, optional_string, typed_scalar,
};

use super::{RigLayout, StoredTransform};

fn refuse_untyped(statics: &Statics, typed: &str, untyped: &[String]) -> Result<bool> {
    if statics.contains_key(typed) {
        return Ok(true);
    }
    if let Some(column) = untyped.iter().find(|c| statics.contains_key(*c)) {
        bail!(
            "{column} is an untyped column from before {}; rewrite this segment's sensor_metadata layer (or reconvert it) to carry the typed record",
            typed.rsplit_once(':').map_or(typed, |(a, _)| a)
        );
    }
    Ok(false)
}
pub(super) fn gravity_ms2(statics: &Statics, imu: &str) -> Result<Option<f64>> {
    let key = format!("{WORLD}:simplecv.Gravity:magnitude_ms2");
    if !refuse_untyped(statics, &key, &[format!("{imu}:gravity_ms2")])? {
        return Ok(None);
    }
    // float64 m/s², as Python reads it; a cast would accept an integer column.
    typed_scalar::<Float64Array, _>(statics, &key, "float64 m/s²", |a| {
        let v = a.value(0);
        ensure!(
            v.is_finite() && v > 0.0,
            "{key}: expected one finite, positive gravity magnitude"
        );
        Ok(Some(v))
    })
}
pub(super) fn applied_imu_shift_ns(statics: &Statics, imu: &str) -> Result<Option<i64>> {
    let key = format!("{imu}:simplecv.ImuTimeShift:applied_ns");
    let legacy = [
        "applied_time_shift_ns",
        "time_shift_source",
        "time_shift_spread_ns",
    ]
    .map(|c| format!("{imu}:{c}"));
    if !refuse_untyped(statics, &key, &legacy)? {
        return Ok(None);
    }
    // int64 nanoseconds; a cast would round a float or turn a bad value into null.
    typed_scalar::<Int64Array, _>(statics, &key, "int64 nanoseconds", |a| Ok(Some(a.value(0))))
}
/// A node's static `Transform3D` as stored, or None when it states none.
pub(super) fn stored_transform(statics: &Statics, entity: &str) -> Result<Option<StoredTransform>> {
    let field = |name: &str, n: usize| -> Result<Option<Vec<f64>>> {
        let key = format!("{entity}:Transform3D:{name}");
        let Some(value) = statics.get(&key) else {
            return Ok(None);
        };
        let values = flat_values(value)?;
        ensure!(values.len() == n, "{key}: expected {n} values");
        Ok(Some(values))
    };
    let mat3x3 = field("mat3x3", 9)?;
    let quaternion = field("quaternion", 4)?;
    let translation = field("translation", 3)?;
    if mat3x3.is_none() && quaternion.is_none() && translation.is_none() {
        return Ok(None);
    }
    let relation = field("relation", 1)?.map(|r| r[0] as i64);
    let translation = translation.unwrap_or_else(|| vec![0.0; 3]);
    Ok(Some(StoredTransform {
        mat3x3: match (&mat3x3, &quaternion) {
            (Some(m), _) => Some(std::array::from_fn(|i| m[i])),
            (None, Some(_)) => None,
            (None, None) => Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        },
        quaternion_xyzw: quaternion.map(|q| std::array::from_fn(|i| q[i])),
        translation: std::array::from_fn(|i| translation[i]),
        relation,
    }))
}
pub(super) fn imu_t_rig(statics: &Statics, layout: &RigLayout) -> Result<[f64; 16]> {
    let imu = &layout.imu;
    let Some(stored) = stored_transform(statics, imu)? else {
        let reference = optional_string(statics, &format!("{}:reference", layout.rig))?;
        let id = imu.rsplit('/').next().unwrap_or(imu);
        ensure!(
            reference.as_deref() == Some(id),
            "{imu} has no Transform3D and the rig's reference is {reference:?}, so the IMU cannot be placed"
        );
        return Ok(super::IDENTITY);
    };
    Ok(stored.sensor_t_rig()?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use arrow::array::{ArrayRef, StringArray};

    use super::*;

    const IMU: &str = "/world/rig_00/imu_00";

    /// The message of an error the reader must return.
    fn refusal<T: std::fmt::Debug>(result: Result<T>) -> String {
        match result {
            Ok(value) => panic!("accepted {value:?}"),
            Err(error) => error.to_string(),
        }
    }

    fn statics_with(column: &str, value: i64) -> Statics {
        let shift: ArrayRef = Arc::new(Int64Array::from(vec![value]));
        BTreeMap::from([(format!("{IMU}:{column}"), shift)])
    }

    #[test]
    fn the_typed_shift_is_read() -> Result<()> {
        let statics = statics_with("simplecv.ImuTimeShift:applied_ns", -1_221_003);
        assert_eq!(applied_imu_shift_ns(&statics, IMU)?, Some(-1_221_003));
        Ok(())
    }

    #[test]
    fn the_untyped_shift_of_an_unmigrated_layer_is_refused_with_the_fix() -> Result<()> {
        let statics = statics_with("applied_time_shift_ns", -14_902_432);
        let error = refusal(applied_imu_shift_ns(&statics, IMU));
        assert!(
            error.contains("applied_time_shift_ns") && error.contains("rewrite"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn a_typed_shift_wins_over_the_untyped_column_a_base_keeps() -> Result<()> {
        let mut statics = statics_with("simplecv.ImuTimeShift:applied_ns", 0);
        statics.extend(statics_with("applied_time_shift_ns", -14_902_432));
        assert_eq!(applied_imu_shift_ns(&statics, IMU)?, Some(0));
        Ok(())
    }

    #[test]
    fn gravity_is_read_from_the_world_and_an_untyped_imu_column_is_refused() -> Result<()> {
        let number = |value: f64| -> ArrayRef { Arc::new(Float64Array::from(vec![value])) };
        let typed = BTreeMap::from([(
            format!("{WORLD}:simplecv.Gravity:magnitude_ms2"),
            number(9.8),
        )]);
        let untyped = BTreeMap::from([(format!("{IMU}:gravity_ms2"), number(9.79))]);
        assert_eq!(gravity_ms2(&typed, IMU)?, Some(9.8));
        for invalid in [0.0, -9.8] {
            let stated = BTreeMap::from([(
                format!("{WORLD}:simplecv.Gravity:magnitude_ms2"),
                number(invalid),
            )]);
            assert!(
                gravity_ms2(&stated, IMU).is_err(),
                "accepted gravity {invalid}"
            );
        }
        assert!(refusal(gravity_ms2(&untyped, IMU)).contains("rewrite"));
        assert_eq!(gravity_ms2(&Statics::new(), IMU)?, None);
        Ok(())
    }

    #[test]
    fn a_shift_that_is_not_one_valid_int64_is_refused() -> Result<()> {
        let float: ArrayRef = Arc::new(Float64Array::from(vec![1.5]));
        let null: ArrayRef = Arc::new(Int64Array::from(vec![None::<i64>]));
        for value in [float, null] {
            let statics =
                BTreeMap::from([(format!("{IMU}:simplecv.ImuTimeShift:applied_ns"), value)]);
            assert!(applied_imu_shift_ns(&statics, IMU).is_err());
        }
        Ok(())
    }

    #[test]
    fn any_untyped_shift_column_is_refused_with_the_fix() -> Result<()> {
        let source: ArrayRef = Arc::new(StringArray::from(vec!["legacy"]));
        let statics = BTreeMap::from([(format!("{IMU}:time_shift_source"), source)]);
        let error = refusal(applied_imu_shift_ns(&statics, IMU));
        assert!(
            error.contains("time_shift_source") && error.contains("rewrite"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn an_integer_gravity_is_refused() -> Result<()> {
        let integer: ArrayRef = Arc::new(Int64Array::from(vec![10]));
        let statics =
            BTreeMap::from([(format!("{WORLD}:simplecv.Gravity:magnitude_ms2"), integer)]);
        assert!(gravity_ms2(&statics, IMU).is_err());
        Ok(())
    }

    #[test]
    fn an_imu_without_a_shift_states_none() -> Result<()> {
        assert_eq!(applied_imu_shift_ns(&Statics::new(), IMU)?, None);
        Ok(())
    }
}
