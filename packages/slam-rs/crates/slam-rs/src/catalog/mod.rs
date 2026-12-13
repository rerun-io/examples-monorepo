//! Schema-driven reader rules for any `exoego:v2` segment (rig layout, framesets, IMU pairing, clocks).
//! Python calls these same functions through `_core` so the two readers cannot disagree.
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, Matrix4, Quaternion, UnitQuaternion, Vector3};

use crate::calib::catalog::CatalogError;

#[cfg(feature = "catalog")]
pub mod reader;

#[derive(Debug, PartialEq)]
pub struct ImuRow {
    pub t_ns: i64,
    pub gyro: [f64; 3],
    pub accel: [f64; 3],
}

pub type Frameset = (i64, Vec<usize>);

/// Nearest unused image, ties to the later image; retain future images on failure.
pub fn frame_nearest_anchor(
    times: &[i64],
    cursor: usize,
    anchor: i64,
    tolerance: i64,
) -> (Option<usize>, usize) {
    let mut index = cursor;
    if index >= times.len() {
        return (None, cursor);
    }
    while index + 1 < times.len()
        && times[index + 1].abs_diff(anchor) <= times[index].abs_diff(anchor)
    {
        index += 1;
    }
    if times[index].abs_diff(anchor) > tolerance as u64 {
        return (
            None,
            if times[index] < anchor {
                index + 1
            } else {
                cursor
            },
        );
    }
    (Some(index), cursor)
}

/// Match every camera to camera zero, consuming complete groups once and using their integer median timestamp.
pub fn match_framesets(cameras: &[&[i64]], tolerance: i64) -> Result<Vec<Frameset>, CatalogError> {
    if cameras.is_empty() {
        return Err(CatalogError("a frameset needs at least one camera".into()));
    }
    for (index, times) in cameras.iter().enumerate() {
        if times.is_empty() {
            return Err(CatalogError(format!(
                "camera {index} has no frames, so it is not part of this recording"
            )));
        }
    }
    let overlap_start = cameras.iter().map(|t| t[0]).max().unwrap_or(0);
    let overlap_end = cameras.iter().map(|t| t[t.len() - 1]).min().unwrap_or(0);
    let mut cursors = vec![0; cameras.len()];
    let mut sets: Vec<Frameset> = Vec::new();
    let (mut interior, mut drops) = (0usize, 0usize);
    for (anchor_index, &anchor) in cameras[0].iter().enumerate() {
        let inside = (overlap_start..=overlap_end).contains(&anchor);
        interior += usize::from(inside);
        let mut selected = vec![anchor_index];
        for camera in 1..cameras.len() {
            let (index, cursor) =
                frame_nearest_anchor(cameras[camera], cursors[camera], anchor, tolerance);
            cursors[camera] = cursor;
            let Some(index) = index else {
                break;
            };
            selected.push(index);
        }
        if selected.len() != cameras.len() {
            drops += usize::from(inside);
            continue;
        }
        for camera in 1..cameras.len() {
            cursors[camera] = selected[camera] + 1;
        }
        let mut times: Vec<i64> = cameras
            .iter()
            .zip(&selected)
            .map(|(times, &index)| times[index])
            .collect();
        times.sort();
        let middle = times.len() / 2;
        let t = if times.len() % 2 == 1 {
            times[middle]
        } else {
            times[middle - 1] + (times[middle] - times[middle - 1]) / 2
        };
        if let Some(previous) = sets.last().filter(|s| s.0 >= t) {
            return Err(CatalogError(format!(
                "frameset timestamps are not strictly increasing: {t} follows {}",
                previous.0
            )));
        }
        sets.push((t, selected));
    }
    let allowed = interior.div_ceil(1000).max(1);
    if drops > allowed {
        return Err(CatalogError(format!(
            "{drops} of {interior} interior framesets are incomplete, more than the {allowed} basalt allows: the cameras are not one recording within {tolerance} ns"
        )));
    }
    Ok(sets)
}

/// Pair as stored when both channels share their timestamps; otherwise interpolate acceleration onto the gyro
/// within its coverage, keeping the first of duplicate accel samples.
pub fn pair_imu(
    mut gyro: Vec<(i64, [f64; 3])>,
    mut accel: Vec<(i64, [f64; 3])>,
) -> Result<Vec<ImuRow>, CatalogError> {
    gyro.sort_by_key(|v| v.0);
    accel.sort_by_key(|v| v.0);
    if !gyro.windows(2).all(|w| w[0].0 < w[1].0) {
        return Err(CatalogError(
            "IMU gyro timestamps are not strictly increasing".into(),
        ));
    }
    if gyro.iter().map(|v| v.0).eq(accel.iter().map(|v| v.0)) {
        return Ok(gyro
            .into_iter()
            .zip(accel)
            .map(|((t_ns, gyro), (_, accel))| ImuRow { t_ns, gyro, accel })
            .collect());
    }
    accel.dedup_by_key(|v| v.0);
    if gyro.is_empty() || accel.len() < 2 {
        return Err(CatalogError(format!(
            "pairing needs a gyroscope sample and two accelerometer samples to interpolate between; got {} gyro and {} accel samples",
            gyro.len(),
            accel.len()
        )));
    }
    let gyro_start = gyro[0].0;
    let gyro_end = gyro[gyro.len() - 1].0;
    let mut cursor = 0;
    let mut rows = Vec::new();
    for (t_ns, gyro) in gyro {
        if t_ns < accel[0].0 || t_ns > accel[accel.len() - 1].0 {
            continue;
        }
        while cursor + 1 < accel.len() - 1 && accel[cursor + 1].0 <= t_ns {
            cursor += 1;
        }
        let (ta, a) = accel[cursor];
        let (tb, b) = accel[cursor + 1];
        // Match numpy.interp's evaluation order and exact endpoint values. The
        // Python feed has always used it; both readers must now give the same bits.
        let accel = if t_ns == ta {
            a
        } else if t_ns == tb {
            b
        } else {
            std::array::from_fn(|axis| {
                let slope = (b[axis] - a[axis]) / (tb - ta) as f64;
                slope * (t_ns - ta) as f64 + a[axis]
            })
        };
        rows.push(ImuRow { t_ns, gyro, accel });
    }
    if rows.is_empty() {
        return Err(CatalogError(format!(
            "the two inertial channels do not overlap, so nothing pairs: the gyroscope spans {gyro_start}..{gyro_end} ns and the accelerometer {}..{} ns",
            accel[0].0,
            accel[accel.len() - 1].0
        )));
    }
    Ok(rows)
}

#[derive(Debug, Clone, Copy)]
pub struct LayoutColumn<'a> {
    pub entity: &'a str,
    pub component: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigLayout {
    pub rig: String,
    pub cameras: Vec<String>,
    pub imu: String,
}

impl RigLayout {
    pub fn video(camera: &str) -> String {
        format!("{camera}/pinhole/video")
    }
}

fn indexed(part: &str, prefix: &str) -> Option<u32> {
    let digits = part.strip_prefix(prefix)?;
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| digits.parse().ok())
        .flatten()
}

fn parse_id(id: Option<&str>, prefix: &str, kind: &str) -> Result<Option<u32>, CatalogError> {
    id.map(|s| {
        indexed(s, prefix)
            .ok_or_else(|| CatalogError(format!("{kind} {s:?} is not a {prefix}NN id")))
    })
    .transpose()
}

fn pick_one(
    found: &[u32],
    prefix: &str,
    empty_msg: impl FnOnce() -> String,
    many_msg: impl FnOnce(String) -> String,
) -> Result<u32, CatalogError> {
    match found {
        [one] => Ok(*one),
        [] => Err(CatalogError(empty_msg())),
        many => Err(CatalogError(many_msg(
            many.iter()
                .map(|n| format!("{prefix}{n:02}"))
                .collect::<Vec<_>>()
                .join(", "),
        ))),
    }
}

/// Find the rig, cameras and IMU from the schema alone; only `/world` counts so `/preview/world/...` copies are ignored.
pub fn rig_layout(
    columns: &[LayoutColumn<'_>],
    rig: Option<&str>,
    imu: Option<&str>,
) -> Result<RigLayout, CatalogError> {
    let mut cameras: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut channels: BTreeMap<(u32, u32), BTreeSet<&str>> = BTreeMap::new();
    for column in columns {
        let parts: Vec<&str> = column.entity.split('/').collect();
        let Some(rig_index) = parts.get(2).and_then(|p| indexed(p, "rig_")) else {
            continue;
        };
        if parts.get(1) != Some(&"world") {
            continue;
        }
        match parts.as_slice() {
            [_, _, _, cam, "pinhole", "video"] if column.component == "VideoStream:sample" => {
                if let Some(i) = indexed(cam, "cam_") {
                    cameras.entry(rig_index).or_default().insert(i);
                }
            }
            [_, _, _, sensor, ch @ ("gyro" | "accel")] if column.component == "Scalars:scalars" => {
                if let Some(i) = indexed(sensor, "imu_") {
                    channels.entry((rig_index, i)).or_default().insert(ch);
                }
            }
            _ => {}
        }
    }
    let imus = |r: u32| -> Vec<u32> {
        channels
            .iter()
            .filter(|((cr, _), found)| *cr == r && found.len() == 2)
            .map(|((_, i), _)| *i)
            .collect()
    };
    let wanted_rig = parse_id(rig, "rig_", "rig")?;
    let candidates: Vec<u32> = cameras
        .keys()
        .copied()
        .filter(|&r| wanted_rig.is_none_or(|w| w == r) && !imus(r).is_empty())
        .collect();
    let rig_index = pick_one(
        &candidates,
        "rig_",
        || {
            match rig {
            Some(id) => format!(
                "rig {id} has no video camera together with an IMU (imu_NN/gyro and imu_NN/accel)"
            ),
            None => "no rig has both a video camera (cam_NN/pinhole/video) and an IMU (imu_NN/gyro and imu_NN/accel)".into(),
        }
        },
        |list| format!("rigs {list} each have video cameras and an IMU; choose one with --rig"),
    )?;
    let wanted_imu = parse_id(imu, "imu_", "IMU")?;
    let found: Vec<u32> = imus(rig_index)
        .into_iter()
        .filter(|&i| wanted_imu.is_none_or(|w| w == i))
        .collect();
    let imu_index = pick_one(
        &found,
        "imu_",
        || {
            format!(
                "rig_{rig_index:02} has no {} with both gyro and accel",
                imu.unwrap_or("IMU")
            )
        },
        |list| format!("rig_{rig_index:02} has IMUs {list}; choose one with --imu"),
    )?;
    let rig = format!("/world/rig_{rig_index:02}");
    Ok(RigLayout {
        cameras: cameras[&rig_index]
            .iter()
            .map(|c| format!("{rig}/cam_{c:02}"))
            .collect(),
        imu: format!("{rig}/imu_{imu_index:02}"),
        rig,
    })
}

/// Feed positions of the wanted cameras, by their `name` static (`-` and `_` alike) or their `cam_NN` id.
///
/// `names[i]` is the `name` static of `cameras[i]`, None when the camera states none. Without `wanted`, every camera
/// is fed in rig order. The subset and its order are a replay choice, not a property of the data.
pub fn select_cameras(
    cameras: &[String],
    names: &[Option<String>],
    wanted: Option<&[String]>,
) -> Result<Vec<usize>, CatalogError> {
    let Some(wanted) = wanted else {
        return Ok((0..cameras.len()).collect());
    };
    let key = |name: &str| name.replace('-', "_");
    let mut chosen = Vec::with_capacity(wanted.len());
    for want in wanted {
        let matches: Vec<usize> = (0..cameras.len())
            .filter(|&i| {
                names[i].as_deref().is_some_and(|n| key(n) == key(want))
                    || cameras[i].rsplit('/').next() == Some(want.as_str())
            })
            .collect();
        match matches.as_slice() {
            [one] if !chosen.contains(one) => chosen.push(*one),
            [one] => {
                return Err(CatalogError(format!(
                    "camera {want:?} is asked for twice ({})",
                    cameras[*one]
                )));
            }
            [] => {
                let known: Vec<String> = cameras
                    .iter()
                    .zip(names)
                    .map(|(c, n)| {
                        format!(
                            "{} ({})",
                            c.rsplit('/').next().unwrap_or(c),
                            n.as_deref().unwrap_or("unnamed")
                        )
                    })
                    .collect();
                return Err(CatalogError(format!(
                    "no camera named {want:?}; the rig has {}",
                    known.join(", ")
                )));
            }
            _ => {
                return Err(CatalogError(format!(
                    "more than one camera is named {want:?}"
                )));
            }
        }
    }
    Ok(chosen)
}

/// Median gap between consecutive timestamps, or None with fewer than two.
pub fn median_period_ns(times: &[i64]) -> Option<i64> {
    let mut gaps: Vec<i64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_unstable();
    Some(gaps[gaps.len() / 2])
}

/// How far a camera's frame may sit from camera zero's and still join its frameset, from the stamps alone.
///
/// Cameras with identical stamp lists (hardware sync, or a conversion that kept only shared frames) need exact
/// matches: 0. Otherwise just under half the shortest median frame period, the widest bound at which one frameset
/// can never take two frames of the same camera.
pub fn frameset_tolerance_ns(cameras: &[&[i64]]) -> Result<i64, CatalogError> {
    if cameras.iter().all(|times| *times == cameras[0]) {
        return Ok(0);
    }
    let mut shortest = i64::MAX;
    for (index, times) in cameras.iter().enumerate() {
        let period = median_period_ns(times).ok_or_else(|| {
            CatalogError(format!(
                "camera {index} has {} frames: a frame period, and so a frameset tolerance, needs two",
                times.len()
            ))
        })?;
        if period <= 0 {
            return Err(CatalogError(format!(
                "camera {index} has no positive frame period"
            )));
        }
        shortest = shortest.min(period);
    }
    Ok((shortest - 1) / 2)
}

/// What to add to `video_time` to get the capture clock (`property:capture:start_time_ns`): 0 when `video_time`
/// already is that clock, the start time when `video_time` counts from it.
///
/// The first video stamp says which: it sits near the start time on the capture clock (RoboCap starts 60 ms before
/// it, EuRoC on it) and near zero on a relative timeline (MSD).
pub fn video_time_offset_ns(
    first_video_ns: i64,
    capture_start_ns: Option<i64>,
) -> Result<i64, CatalogError> {
    let start = capture_start_ns.ok_or_else(|| {
        CatalogError("the segment states no property:capture:start_time_ns, so whether video_time is the capture clock cannot be told".into())
    })?;
    let to_start = first_video_ns.abs_diff(start);
    let to_zero = first_video_ns.unsigned_abs();
    match to_start.cmp(&to_zero) {
        std::cmp::Ordering::Less => Ok(0),
        std::cmp::Ordering::Greater => Ok(start),
        std::cmp::Ordering::Equal => Err(CatalogError(format!(
            "video_time starts at {first_video_ns} ns, as far from 0 as from the capture start {start} ns"
        ))),
    }
}

/// Per-element median of per-frame values (numpy's: the mean of the two middle values for an even count), and the
/// largest absolute deviation of any row from it.
///
/// The estimator needs fixed intrinsics; a camera that ships a K per frame (autofocus, schema section 6.2) is
/// calibrated by the median over the frames that are replayed.
pub fn median_rows(rows: &[Vec<f64>]) -> Result<(Vec<f64>, f64), CatalogError> {
    let width = rows
        .first()
        .map(Vec::len)
        .ok_or_else(|| CatalogError("no per-frame values to take a median of".into()))?;
    if rows
        .iter()
        .any(|r| r.len() != width || r.iter().any(|v| !v.is_finite()))
    {
        return Err(CatalogError(
            "per-frame values differ in length or are not finite".into(),
        ));
    }
    let mut median = Vec::with_capacity(width);
    for column in 0..width {
        let mut values: Vec<f64> = rows.iter().map(|r| r[column]).collect();
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        median.push(if values.len() % 2 == 1 {
            values[middle]
        } else {
            (values[middle - 1] + values[middle]) / 2.0
        });
    }
    let deviation = rows
        .iter()
        .flat_map(|r| r.iter().zip(&median).map(|(a, b)| (a - b).abs()))
        .fold(0.0, f64::max);
    Ok((median, deviation))
}

/// The video codecs a `VideoStream:codec` static names (`rerun::components::VideoCodec`, a FourCC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    H265,
    Av1,
}

impl VideoCodec {
    /// The codec of a `VideoStream:codec` value.
    pub fn from_fourcc(value: u32) -> Result<Self, CatalogError> {
        match &value.to_be_bytes() {
            b"avc1" => Ok(Self::H264),
            b"hev1" => Ok(Self::H265),
            b"av01" => Ok(Self::Av1),
            other => Err(CatalogError(format!(
                "unsupported video codec {:?}",
                String::from_utf8_lossy(other)
            ))),
        }
    }
}

/// Static `Transform3D` as stored: `mat3x3` (column-major) or `quaternion_xyzw`, `translation`, and `relation` (1 ParentFromChild, 2 ChildFromParent).
#[derive(Debug, Clone, Copy)]
pub struct StoredTransform {
    pub mat3x3: Option<[f64; 9]>,
    pub quaternion_xyzw: Option<[f64; 4]>,
    pub translation: [f64; 3],
    pub relation: Option<i64>,
}

pub(crate) const IDENTITY: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn se3_row_major(r: Matrix3<f64>, t: Vector3<f64>) -> [f64; 16] {
    let mut m = [0.0; 16];
    for row in 0..3 {
        for col in 0..3 {
            m[row * 4 + col] = r[(row, col)];
        }
        m[row * 4 + 3] = t[row];
    }
    m[15] = 1.0;
    m
}

impl StoredTransform {
    /// `sensor_T_rig` (row-major) for a sensor node under the rig.
    pub fn sensor_t_rig(&self) -> Result<[f64; 16], CatalogError> {
        let r = match (self.mat3x3, self.quaternion_xyzw) {
            (Some(m), _) => Matrix3::from_column_slice(&m),
            (None, Some([x, y, z, w])) => {
                let q = Quaternion::new(w, x, y, z);
                let n = q.norm();
                if !(n.is_finite() && (n - 1.0).abs() < 1e-6) {
                    return Err(CatalogError(format!(
                        "quaternion {x} {y} {z} {w} is not a unit rotation"
                    )));
                }
                *UnitQuaternion::new_unchecked(q)
                    .to_rotation_matrix()
                    .matrix()
            }
            (None, None) => {
                return Err(CatalogError(
                    "Transform3D has neither mat3x3 nor quaternion".into(),
                ));
            }
        };
        let t = Vector3::from(self.translation);
        match self.relation.unwrap_or(1) {
            1 => {
                let rt = r.transpose();
                Ok(se3_row_major(rt, -(rt * t)))
            }
            2 => Ok(se3_row_major(r, t)),
            other => Err(CatalogError(format!(
                "unknown Transform3D relation {other}"
            ))),
        }
    }

    /// `child_T_parent` as column-major `mat3x3` + translation; passes ChildFromParent mat3x3 through untouched to avoid double-inversion rounding.
    pub fn child_from_parent(&self) -> Result<([f64; 9], [f64; 3]), CatalogError> {
        if let (Some(2), Some(mat3x3)) = (self.relation, self.mat3x3) {
            return Ok((mat3x3, self.translation));
        }
        let m = self.sensor_t_rig()?;
        Ok((
            [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]],
            [m[3], m[7], m[11]],
        ))
    }
}

/// `imu_T_cam` from `imu_T_rig` and `rig_T_cam`; identity passes through untouched to avoid rounding.
pub fn imu_t_cam(imu_t_rig: &[f64; 16], rig_t_cam: &[f64; 16]) -> [f64; 16] {
    if *imu_t_rig == IDENTITY {
        *rig_t_cam
    } else {
        let m = Matrix4::from_row_slice(imu_t_rig) * Matrix4::from_row_slice(rig_t_cam);
        std::array::from_fn(|i| m[(i / 4, i % 4)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_unused_frames_use_integer_medians() -> Result<(), CatalogError> {
        assert_eq!(
            match_framesets(
                &[
                    &[100, 200, 300],
                    &[99, 202, 300],
                    &[101, 201, 302],
                    &[100, 199, 301]
                ],
                2
            )?,
            vec![(100, vec![0; 4]), (200, vec![1; 4]), (300, vec![2; 4])]
        );
        assert_eq!(
            match_framesets(&[&[100], &[90, 110]], 20)?,
            vec![(105, vec![0, 1])]
        );
        Ok(())
    }

    #[test]
    fn accel_pairing_keeps_first_duplicates_and_drops_uncovered_gyro() -> Result<(), CatalogError> {
        let gyro = vec![
            (0, [1.0; 3]),
            (10, [2.0; 3]),
            (20, [3.0; 3]),
            (30, [4.0; 3]),
            (40, [5.0; 3]),
        ];
        let accel = vec![
            (10, [2.0, 4.0, 6.0]),
            (10, [90.0; 3]),
            (30, [6.0, 8.0, 10.0]),
        ];
        let paired = pair_imu(gyro, accel)?;
        assert_eq!(
            paired.iter().map(|s| s.t_ns).collect::<Vec<_>>(),
            [10, 20, 30]
        );
        assert_eq!(paired[0].accel, [2.0, 4.0, 6.0]);
        assert_eq!(paired[1].accel, [4.0, 6.0, 8.0]);
        assert_eq!(paired[1].gyro, [3.0; 3]);
        assert_eq!(paired[2].accel, [6.0, 8.0, 10.0]);
        Ok(())
    }

    #[test]
    fn interpolation_preserves_the_python_feeds_float64_rounding() -> Result<(), CatalogError> {
        let rows = pair_imu(
            vec![(2, [0.0; 3]), (3, [0.0; 3])],
            vec![(0, [0.1; 3]), (3, [0.8; 3])],
        )?;
        // numpy.interp([2, 3], [0, 3], [0.1, 0.8]); divide before
        // multiplying by the timestamp delta, and preserve exact endpoints.
        assert_eq!(rows[0].accel[0].to_bits(), 0x3fe2_2222_2222_2223);
        assert_eq!(rows[1].accel, [0.8; 3]);
        Ok(())
    }

    #[test]
    fn channels_on_one_clock_pair_as_stored() -> Result<(), CatalogError> {
        let rows = pair_imu(
            vec![(1, [1.0; 3]), (2, [2.0; 3])],
            vec![(1, [3.0; 3]), (2, [4.0; 3])],
        )?;
        assert_eq!(
            rows[1],
            ImuRow {
                t_ns: 2,
                gyro: [2.0; 3],
                accel: [4.0; 3]
            }
        );
        Ok(())
    }

    fn column<'a>(entity: &'a str, component: &'a str) -> LayoutColumn<'a> {
        LayoutColumn { entity, component }
    }

    #[test]
    fn the_layout_is_the_rig_with_video_cameras_and_a_full_imu() -> Result<(), CatalogError> {
        let columns = [
            column("/world/rig_00/cam_01/pinhole/video", "VideoStream:sample"),
            column("/world/rig_00/cam_00/pinhole/video", "VideoStream:sample"),
            column("/world/rig_00/cam_00/pinhole/video", "VideoStream:codec"),
            column(
                "/world/rig_00/cam_02/pinhole/depth",
                "DepthVideoStream:sample",
            ),
            column("/world/rig_00/imu_00/gyro", "Scalars:scalars"),
            column("/world/rig_00/imu_00/accel", "Scalars:scalars"),
            column(
                "/preview/world/rig_00/cam_05/pinhole/video",
                "VideoStream:sample",
            ),
            // An exo rig with video but no IMU is not a VIO rig.
            column("/world/rig_01/cam_00/pinhole/video", "VideoStream:sample"),
        ];
        assert_eq!(
            rig_layout(&columns, None, None)?,
            RigLayout {
                rig: "/world/rig_00".into(),
                cameras: vec!["/world/rig_00/cam_00".into(), "/world/rig_00/cam_01".into()],
                imu: "/world/rig_00/imu_00".into(),
            }
        );
        Ok(())
    }

    #[test]
    fn two_candidate_imus_are_an_error_that_names_the_option() {
        let columns = [
            column("/world/rig_00/cam_00/pinhole/video", "VideoStream:sample"),
            column("/world/rig_00/imu_00/gyro", "Scalars:scalars"),
            column("/world/rig_00/imu_00/accel", "Scalars:scalars"),
            column("/world/rig_00/imu_01/gyro", "Scalars:scalars"),
            column("/world/rig_00/imu_01/accel", "Scalars:scalars"),
        ];
        let Err(error) = rig_layout(&columns, None, None) else {
            panic!("two IMUs were accepted");
        };
        let error = error.to_string();
        assert!(
            error.contains("imu_00, imu_01") && error.contains("--imu"),
            "{error}"
        );
        assert_eq!(
            rig_layout(&columns, None, Some("imu_01"))
                .map(|l| l.imu)
                .ok()
                .as_deref(),
            Some("/world/rig_00/imu_01")
        );
        assert!(
            rig_layout(&columns[..2], None, None).is_err(),
            "an IMU without accel is no IMU"
        );
    }

    #[test]
    fn cameras_are_chosen_by_name_or_id_in_the_asked_order() -> Result<(), CatalogError> {
        let cameras: Vec<String> = (0..3)
            .map(|i| format!("/world/rig_00/cam_{i:02}"))
            .collect();
        let names = [
            Some("left-front".to_string()),
            None,
            Some("right".to_string()),
        ];
        assert_eq!(select_cameras(&cameras, &names, None)?, [0, 1, 2]);
        let wanted = [
            "right".to_string(),
            "left_front".to_string(),
            "cam_01".to_string(),
        ];
        assert_eq!(select_cameras(&cameras, &names, Some(&wanted))?, [2, 0, 1]);
        assert!(select_cameras(&cameras, &names, Some(&["top".to_string()])).is_err());
        assert!(
            select_cameras(
                &cameras,
                &names,
                Some(&["right".to_string(), "cam_02".to_string()])
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn the_tolerance_is_zero_for_shared_stamps_and_under_half_a_period_otherwise()
    -> Result<(), CatalogError> {
        let same: &[i64] = &[0, 100, 200];
        assert_eq!(frameset_tolerance_ns(&[same, same])?, 0);
        let other: &[i64] = &[1, 101, 201, 301];
        assert_eq!(frameset_tolerance_ns(&[same, other])?, 49);
        assert!(frameset_tolerance_ns(&[same, &[5]]).is_err());
        Ok(())
    }

    #[test]
    fn video_time_is_the_capture_clock_when_it_starts_near_the_capture_start()
    -> Result<(), CatalogError> {
        // RoboCap: 60 ms before the start; MSD: zero; EuRoC: on it.
        assert_eq!(
            video_time_offset_ns(113_616_973_168, Some(113_677_029_000))?,
            0
        );
        assert_eq!(
            video_time_offset_ns(0, Some(5_422_527_461_389))?,
            5_422_527_461_389
        );
        assert_eq!(
            video_time_offset_ns(1_403_636_579_758_555_392, Some(1_403_636_579_763_555_584))?,
            0
        );
        assert!(video_time_offset_ns(0, None).is_err());
        Ok(())
    }

    #[test]
    fn the_median_of_an_even_count_is_the_middle_mean() -> Result<(), CatalogError> {
        let (median, deviation) = median_rows(&[
            vec![1.0, 10.0],
            vec![3.0, 10.0],
            vec![2.0, 13.0],
            vec![9.0, 10.0],
        ])?;
        assert_eq!(median, [2.5, 10.0]);
        assert_eq!(deviation, 6.5);
        Ok(())
    }

    #[test]
    fn codecs_are_read_from_their_fourcc() {
        assert_eq!(
            VideoCodec::from_fourcc(u32::from_be_bytes(*b"av01")).ok(),
            Some(VideoCodec::Av1)
        );
        assert_eq!(
            VideoCodec::from_fourcc(u32::from_be_bytes(*b"avc1")).ok(),
            Some(VideoCodec::H264)
        );
        assert!(VideoCodec::from_fourcc(u32::from_be_bytes(*b"vp09")).is_err());
    }

    #[test]
    fn an_imu_off_the_rig_origin_moves_the_cameras_into_its_frame() -> Result<(), CatalogError> {
        // The IMU sits 1 m along the rig's x, rotated 90 degrees about z, stored ParentFromChild (rig_T_imu).
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let imu = StoredTransform {
            mat3x3: None,
            quaternion_xyzw: Some([0.0, 0.0, s, s]),
            translation: [1.0, 0.0, 0.0],
            relation: None,
        };
        let imu_t_rig = imu.sensor_t_rig()?;
        // A camera at the rig origin, axis-aligned: the IMU sees it at (0, 1, 0) after the rotation.
        let pose = imu_t_cam(&imu_t_rig, &IDENTITY);
        assert!(
            (pose[3] - 0.0).abs() < 1e-12 && (pose[7] - 1.0).abs() < 1e-12,
            "{pose:?}"
        );
        let camera = [0.5; 16];
        assert_eq!(
            imu_t_cam(&IDENTITY, &camera),
            camera,
            "identity passes through bit-exact"
        );
        Ok(())
    }
}
