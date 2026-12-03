//! A lens camera: the entity that logs a `Pinhole` and the lens contract beside it, read together.
//!
//! The pinhole, its resolution and image-plane distance and the lens always come from that one entity, so a camera
//! never pairs one camera's K with another's distortion. The camera of a transform frame is the entity whose
//! `Pinhole` defines that frame (`Pinhole:child_frame`, else the entity's own frame).

use arrow::array::{Array, Float32Array, Float64Array, ListArray, StringArray};
use glam::DMat3;
use re_sdk_types::archetypes::Pinhole;
use re_sdk_types::components::{PinholeProjection, Resolution, TransformFrameId, ViewCoordinates};
use re_sdk_types::{ComponentIdentifier, FromArrow as _, TransformFrameIdHash};
use re_viewer::external::{
    arrow, re_chunk_store::LatestAtQuery, re_log_types::EntityPath, re_sdk_types,
    re_viewer_context::ViewContext,
};

use crate::contract::{ContractError, Lens};

pub(crate) const MODEL: &str = "simplecv.components.DistortionModel";
pub(crate) const COEFFICIENTS: &str = "simplecv.components.DistortionCoefficients";
/// Optional lens field limit (exoego:v2): the largest angle off the optical axis, in radians in `(0, pi]`, at which the
/// lens has pixels (one float64). Readers take the smaller of it and the model's own domain.
pub(crate) const MAX_ANGLE: &str = "simplecv.components.MaxHalfFieldAngle";
/// The legacy form of the field limit, written for the Monado SLAM Datasets: `rpmax`, a radius in normalized image
/// coordinates (`|xy| / z <= rpmax`), an `AnyValue` on the camera node above the pinhole. Its angle is `atan(rpmax)`.
const LEGACY_VALID_RADIUS: &str = "distortion_valid_radius";
/// The longest coefficient list of the contract (`mei_v6_unified`: gamma 2, xi, field, 13 terms).
const MAX_COEFFICIENTS: usize = 17;

/// Why a logged lens cannot be read.
#[derive(Debug, PartialEq, thiserror::Error)]
pub(crate) enum LensError {
    #[error("{MODEL}: {0}")]
    Model(&'static str),
    #[error("{COEFFICIENTS}: {0}")]
    Coefficients(String),
    #[error(transparent)]
    Contract(#[from] ContractError),
}

/// A logged lens's values, checked before anything is widened: one non-null model name, and one non-null list of at
/// most `MAX_COEFFICIENTS` non-null float32 values.
pub(crate) struct LensInputs {
    model: String,
    coefficients: [f64; MAX_COEFFICIENTS],
    count: usize,
}

impl LensInputs {
    pub(crate) fn from_arrow(
        model: &dyn Array,
        coefficients: &dyn Array,
    ) -> Result<Self, LensError> {
        let model = model
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or(LensError::Model("not a string"))?;
        if model.len() != 1 || model.null_count() != 0 {
            return Err(LensError::Model("not one non-null string"));
        }
        let list = coefficients
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| LensError::Coefficients("not a list".to_owned()))?;
        if list.len() != 1 || list.null_count() != 0 {
            return Err(LensError::Coefficients("not one non-null list".to_owned()));
        }
        let offsets = list.value_offsets();
        let (start, end) = (offsets[0] as usize, offsets[1] as usize);
        if end - start > MAX_COEFFICIENTS {
            return Err(LensError::Coefficients(format!(
                "{} values, the contract has at most {MAX_COEFFICIENTS}",
                end - start
            )));
        }
        let values = list
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| LensError::Coefficients("not float32".to_owned()))?;
        let values = values.slice(start, end - start);
        if values.null_count() != 0 {
            return Err(LensError::Coefficients(format!(
                "{} null values",
                values.null_count()
            )));
        }
        let mut widened = [0.0; MAX_COEFFICIENTS];
        for (slot, value) in widened.iter_mut().zip(values.values().iter()) {
            *slot = f64::from(*value);
        }
        Ok(Self {
            model: model.value(0).to_owned(),
            coefficients: widened,
            count: values.len(),
        })
    }

    /// The same for the same values bit for bit, with the same `Pinhole` (`fx fy cx cy`).
    fn key(&self, focal_and_principal_point: [f64; 4]) -> u64 {
        use std::hash::{Hash as _, Hasher as _};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.model.hash(&mut hasher);
        for value in focal_and_principal_point
            .iter()
            .chain(&self.coefficients[..self.count])
        {
            value.to_bits().hash(&mut hasher);
        }
        hasher.finish()
    }

    fn lens(&self, focal_and_principal_point: [f64; 4]) -> Result<Lens, LensError> {
        Ok(Lens::new(
            focal_and_principal_point,
            &self.model,
            &self.coefficients[..self.count],
        )?)
    }
}

/// The lens of a `Pinhole` (`fx fy cx cy`) from the contract's two Arrow arrays.
#[cfg(test)]
pub(crate) fn lens_from_arrow(
    focal_and_principal_point: [f64; 4],
    model: &dyn Array,
    coefficients: &dyn Array,
) -> Result<Lens, LensError> {
    LensInputs::from_arrow(model, coefficients)?.lens(focal_and_principal_point)
}

/// Parsed lenses by their logged values: a calibration is parsed once (the Brown-Conrady fold search is the costly
/// part), not on every frame of every view.
#[derive(Default)]
pub(crate) struct LensCache {
    lenses: std::collections::HashMap<u64, Result<Lens, String>>,
}

impl re_viewer::external::re_viewer_context::Cache for LensCache {
    fn name(&self) -> &'static str {
        "LensCache"
    }

    fn purge_memory(&mut self) {
        self.lenses.clear();
    }
}

impl re_byte_size::MemUsageTreeCapture for LensCache {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        re_byte_size::MemUsageTree::Bytes(
            (self.lenses.len() * size_of::<(u64, Result<Lens, String>)>()) as u64,
        )
    }
}

/// The entities that log a `Pinhole` at any time (a scan of the recording), for frames no ancestor of the view's
/// entity defines, and whether any of them logs a temporal `Pinhole:child_frame`: cleared whenever the recording
/// changes.
#[derive(Default)]
pub(crate) struct PinholeIndex {
    index: Option<Pinholes>,
}

#[derive(Clone)]
struct Pinholes {
    /// Sorted entity paths.
    entities: std::sync::Arc<[EntityPath]>,
    /// Whether some entity logs `Pinhole:child_frame` on a timeline. Without one, a frame's owner never changes over
    /// time, so the nearest static owner is the answer.
    any_temporal_child_frame: bool,
}

impl re_viewer::external::re_viewer_context::Cache for PinholeIndex {
    fn name(&self) -> &'static str {
        "LensPinholeIndex"
    }

    fn purge_memory(&mut self) {
        self.index = None;
    }

    fn on_store_events(
        &mut self,
        _events: &[&re_viewer::external::re_chunk_store::ChunkStoreEvent],
        _entity_db: &re_viewer::external::re_entity_db::EntityDb,
    ) {
        self.index = None;
    }
}

impl re_byte_size::MemUsageTreeCapture for PinholeIndex {
    fn capture_mem_usage_tree(&self) -> re_byte_size::MemUsageTree {
        re_byte_size::MemUsageTree::Bytes(
            (self.index.as_ref().map_or(0, |i| i.entities.len()) * 64) as u64,
        )
    }
}

fn pinholes(ctx: &ViewContext<'_>) -> Pinholes {
    ctx.viewer_ctx
        .store_context
        .memoizer(|index: &mut PinholeIndex| {
            index
                .index
                .get_or_insert_with(|| {
                    let engine = ctx.recording().storage_engine();
                    let store = engine.store();
                    let [k, child_frame] = [
                        Pinhole::descriptor_image_from_camera().component,
                        Pinhole::descriptor_child_frame().component,
                    ];
                    let mut entities: Vec<EntityPath> = store
                        .all_entities()
                        .into_iter()
                        .filter(|path| store.entity_has_component(path, k))
                        .collect();
                    entities.sort();
                    let any_temporal_child_frame = entities
                        .iter()
                        .any(|path| store.entity_has_temporal_component(path, child_frame));
                    Pinholes {
                        entities: entities.into(),
                        any_temporal_child_frame,
                    }
                })
                .clone()
        })
}

/// The frame a `Pinhole` on `entity` defines: its `child_frame`, else the entity's own.
pub(crate) fn pinhole_frame(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    entity: &EntityPath,
) -> TransformFrameIdHash {
    let component = Pinhole::descriptor_child_frame().component;
    ctx.recording()
        .latest_at(query, entity, [component])
        .component_batch_raw(component)
        .and_then(|array| TransformFrameId::from_arrow(&array).ok())
        .and_then(|frames| frames.first().map(TransformFrameIdHash::new))
        .unwrap_or_else(|| TransformFrameIdHash::from_entity_path(entity))
}

fn logs_pinhole(ctx: &ViewContext<'_>, query: &LatestAtQuery, entity: &EntityPath) -> bool {
    let component = Pinhole::descriptor_image_from_camera().component;
    ctx.recording()
        .latest_at(query, entity, [component])
        .component_batch_raw(component)
        .is_some()
}

/// How `entity` defines `frame` at `query`: `None` if it does not, else whether by temporal data (a temporal
/// `child_frame` takes the frame over from a static one at its sample, as Rerun's transform resolver does).
fn defines(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    frame: TransformFrameIdHash,
    entity: &EntityPath,
) -> Option<bool> {
    if !logs_pinhole(ctx, query, entity) || pinhole_frame(ctx, query, entity) != frame {
        return None;
    }
    let component = Pinhole::descriptor_child_frame().component;
    Some(
        ctx.recording()
            .latest_at(query, entity, [component])
            .get(component)
            .is_some_and(|chunk| !chunk.is_static()),
    )
}

/// The entity whose `Pinhole` defines `frame` at `query`: among `near` and its ancestors, else among every entity of
/// the recording that logs a `Pinhole` (a camera reached through an explicit `child_frame` from outside its subtree);
/// a temporal definition wins over a static one wherever it is, as in Rerun's transform resolver. When no entity
/// logs a temporal `child_frame`, the nearest ancestor that defines `frame` answers without a scan.
pub(crate) fn pinhole_entity(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    frame: TransformFrameIdHash,
    near: &EntityPath,
) -> Option<EntityPath> {
    let pinholes = pinholes(ctx);
    let mut best: Option<(bool, EntityPath)> = None;
    let candidates = std::iter::successors(Some(near.clone()), EntityPath::parent)
        .chain(pinholes.entities.iter().cloned());
    for path in candidates {
        let Some(temporal) = defines(ctx, query, frame, &path) else {
            continue;
        };
        if temporal || !pinholes.any_temporal_child_frame {
            return Some(path);
        }
        best.get_or_insert((temporal, path));
    }
    best.map(|(_, path)| path)
}

/// A lens camera, read from the one entity that logs its `Pinhole`.
pub(crate) struct Camera {
    pub lens: Lens,
    /// The image size in pixels: `Pinhole:resolution`, else twice the principal point.
    pub size: [f64; 2],
    /// Whether `size` is the logged `Pinhole:resolution` (else a decoded image's size should replace it).
    pub size_logged: bool,
    /// Rotation from the camera's own axes to RDF (x right, y down, z forward), the lens models' frame.
    pub rdf_from_cam: DMat3,
}

/// The image size: the logged resolution, else twice the principal point.
fn image_size(resolution: Option<Resolution>, k: &PinholeProjection) -> [f64; 2] {
    resolution.map_or_else(
        || {
            let c = k.principal_point();
            [2.0 * f64::from(c.x), 2.0 * f64::from(c.y)]
        },
        |r| [f64::from(r.x()), f64::from(r.y())],
    )
}

/// The lens camera logged on `entity` (which logs the `Pinhole`); `None` when it logs no lens.
///
/// A camera logs a lens with `DistortionModel` + `DistortionCoefficients`, or with a field limit alone
/// (`MaxHalfFieldAngle` on a plain pinhole, which the limit does not depend on): that camera is a pinhole cut to its
/// cone.
pub(crate) fn camera(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    entity: &EntityPath,
) -> Option<Result<Camera, String>> {
    let [k_id, resolution_id, xyz_id] = [
        Pinhole::descriptor_image_from_camera().component,
        Pinhole::descriptor_resolution().component,
        Pinhole::descriptor_camera_xyz().component,
    ];
    let (model_id, coefficients_id, max_angle_id) = (
        ComponentIdentifier::from(MODEL),
        ComponentIdentifier::from(COEFFICIENTS),
        ComponentIdentifier::from(MAX_ANGLE),
    );
    let results = ctx.recording().latest_at(
        query,
        entity,
        [
            k_id,
            resolution_id,
            xyz_id,
            model_id,
            coefficients_id,
            max_angle_id,
        ],
    );
    let first = |id| results.component_batch_raw(id);
    let model = first(model_id);
    // The legacy MSD radius, read once: it gives a plain pinhole a field limit too.
    let legacy = legacy_max_angle(ctx, query, entity);
    if model.is_none() && first(max_angle_id).is_none() && legacy.is_none() {
        return None;
    }
    Some((|| {
        let k = first(k_id)
            .and_then(|a| PinholeProjection::from_arrow(&a).ok())
            .and_then(|k| k.first().copied())
            .ok_or_else(|| format!("{entity}: the lens has no Pinhole"))?;
        let focal = k.focal_length_in_pixels();
        let principal = k.principal_point();
        let intrinsics = [
            f64::from(focal.x()),
            f64::from(focal.y()),
            f64::from(principal.x),
            f64::from(principal.y),
        ];
        let lens = match model {
            Some(model) => {
                let coefficients = first(coefficients_id)
                    .ok_or_else(|| format!("{entity}: {COEFFICIENTS} missing"))?;
                let inputs = LensInputs::from_arrow(&model, &coefficients)
                    .map_err(|err| format!("{entity}: {err}"))?;
                let key = inputs.key(intrinsics);
                ctx.viewer_ctx
                    .store_context
                    .memoizer(|cache: &mut LensCache| {
                        cache
                            .lenses
                            .entry(key)
                            .or_insert_with(|| {
                                inputs.lens(intrinsics).map_err(|err| err.to_string())
                            })
                            .clone()
                    })
                    .map_err(|err| format!("{entity}: {err}"))?
            }
            // A plain pinhole with a field limit: Brown-Conrady with no distortion is the pinhole.
            None => Lens::new(intrinsics, "brown_conrady", &[0.0; 4])
                .map_err(|err| format!("{entity}: {err}"))?,
        };
        let max_angle = match first(max_angle_id) {
            Some(array) => Some(
                max_angle_from_arrow(&array)
                    .map_err(|err| format!("{entity}: {MAX_ANGLE}: {err}"))?,
            ),
            None => legacy,
        };
        let lens = lens
            .with_max_angle(max_angle)
            .map_err(|err| format!("{entity}: {MAX_ANGLE}: {err}"))?;
        let resolution = first(resolution_id)
            .and_then(|a| Resolution::from_arrow(&a).ok())
            .and_then(|r| r.first().copied());
        let view_coordinates = first(xyz_id)
            .and_then(|a| ViewCoordinates::from_arrow(&a).ok())
            .and_then(|v| v.first().copied())
            .unwrap_or(Pinhole::DEFAULT_CAMERA_XYZ);
        Ok(Camera {
            lens,
            size: image_size(resolution, &k),
            size_logged: resolution.is_some(),
            rdf_from_cam: view_coordinates.from_rdf().transpose().as_dmat3(),
        })
    })())
}

/// The logged field limit: exactly one non-null float64. Its range, `(0, pi]` radians, is checked by
/// [`Lens::with_max_angle`].
pub(crate) fn max_angle_from_arrow(array: &dyn Array) -> Result<f64, &'static str> {
    let values = array
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or("not float64")?;
    if values.len() != 1 || values.null_count() != 0 {
        return Err("not one non-null value");
    }
    Ok(values.value(0))
}

/// The legacy MSD limit on the camera node above `entity` (the pinhole): `atan(rpmax)` for a positive, finite
/// `rpmax`; `None` when it is absent or non-positive (basalt's "no check").
fn legacy_max_angle(
    ctx: &ViewContext<'_>,
    query: &LatestAtQuery,
    entity: &EntityPath,
) -> Option<f64> {
    let node = entity.parent()?;
    let component = ComponentIdentifier::from(LEGACY_VALID_RADIUS);
    let array = ctx
        .recording()
        .latest_at(query, &node, [component])
        .component_batch_raw(component)?;
    legacy_max_angle_from_arrow(&array)
}

pub(crate) fn legacy_max_angle_from_arrow(array: &dyn Array) -> Option<f64> {
    let values = array.as_any().downcast_ref::<Float64Array>()?;
    if values.len() != 1 || values.null_count() != 0 {
        return None;
    }
    let rpmax = values.value(0);
    (rpmax.is_finite() && rpmax > 0.0).then(|| rpmax.atan())
}

#[cfg(test)]
mod tests {

    use std::sync::Arc;

    use arrow::array::{Float32Array, ListArray, StringArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{DataType, Field};

    use super::{LensError, lens_from_arrow};
    use re_viewer::external::arrow;

    #[test]
    fn the_field_limit_is_one_float64_and_the_legacy_radius_is_its_tangent() {
        use arrow::array::Float64Array;

        use super::{legacy_max_angle_from_arrow, max_angle_from_arrow};
        // Decoding takes exactly one non-null float64; its range is the lens's to check (`Lens::with_max_angle`).
        let read = |v: Vec<Option<f64>>| max_angle_from_arrow(&Float64Array::from(v));
        assert_eq!(read(vec![Some(1.2)]), Ok(1.2));
        assert!(read(vec![]).is_err(), "an empty batch");
        assert!(read(vec![Some(1.2), Some(99.0)]).is_err(), "two values");
        assert!(read(vec![None]).is_err(), "a null");
        assert!(
            max_angle_from_arrow(&Float32Array::from(vec![1.0_f32])).is_err(),
            "float32 is not the wire type"
        );
        // MSD Reverb G2 cam0: rpmax 2.727637... is 69.87 degrees; 0 or less means "no check" in basalt, and a
        // non-finite radius is ignored.
        let legacy = |v: f64| legacy_max_angle_from_arrow(&Float64Array::from(vec![v]));
        assert!((legacy(2.727_637_290_954_59).unwrap().to_degrees() - 69.87).abs() < 0.01);
        for ignored in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(legacy(ignored), None, "{ignored}");
        }
    }

    const K: [f64; 4] = [100.0, 100.0, 50.0, 50.0];

    fn list(values: Vec<Option<f32>>) -> ListArray {
        let len = i32::try_from(values.len()).unwrap();
        ListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            OffsetBuffer::new(vec![0, len].into()),
            Arc::new(Float32Array::from(values)),
            None,
        )
    }

    #[test]
    fn a_logged_lens_reads_back() {
        let lens = lens_from_arrow(
            K,
            &StringArray::from(vec!["double_sphere"]),
            &list(vec![Some(0.1), Some(0.6)]),
        );
        assert!(lens.is_ok(), "{lens:?}");
    }

    #[test]
    fn a_null_coefficient_is_an_error_not_its_backing_value() {
        let err = lens_from_arrow(
            K,
            &StringArray::from(vec!["double_sphere"]),
            &list(vec![Some(0.1), None]),
        )
        .unwrap_err();
        assert_eq!(
            err,
            LensError::Coefficients("1 null values".to_owned()),
            "{err}"
        );
    }

    #[test]
    fn an_oversized_list_is_rejected_before_it_is_widened() {
        let err = lens_from_arrow(
            K,
            &StringArray::from(vec!["kannala_brandt"]),
            &list(vec![Some(0.0); 1_000_000]),
        )
        .unwrap_err();
        assert!(
            matches!(err, LensError::Coefficients(ref m) if m.starts_with("1000000 values")),
            "{err}"
        );
    }

    #[test]
    fn a_null_or_repeated_model_is_an_error() {
        let coefficients = list(vec![Some(0.1), Some(0.6)]);
        for model in [
            StringArray::from(vec![None::<&str>]),
            StringArray::from(vec!["double_sphere", "double_sphere"]),
        ] {
            assert_eq!(
                lens_from_arrow(K, &model, &coefficients).unwrap_err(),
                LensError::Model("not one non-null string")
            );
        }
    }
}
