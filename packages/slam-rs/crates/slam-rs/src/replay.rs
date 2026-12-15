//! Shared input, clip I/O, replay loop, and timing conventions for native replay tools.

use crate::calib::Calibration;
use crate::catalog::ImuRow;
use crate::config::VioConfig;
use crate::frontend::flow::FrontendOptions;
use crate::{Backend, Divergence, ImageView, MonoRecovery, Vio, VioResult};
use bytes::{Bytes, BytesMut};
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Nearest-rank percentile of sorted measurements; an empty sample is unscored.
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Feed samples through the first one strictly after the frame, retaining the next cursor.
/// A failed push leaves that sample available for a retry.
pub fn feed_imu_through<T, E>(
    samples: &[T],
    cursor: &mut usize,
    t_ns: i64,
    timestamp: impl Fn(&T) -> i64,
    mut push: impl FnMut(&T) -> Result<(), E>,
) -> Result<(), E> {
    while let Some(sample) = samples.get(*cursor) {
        push(sample)?;
        *cursor += 1;
        if timestamp(sample) > t_ns {
            break;
        }
    }
    Ok(())
}

/// Drift of a trajectory that should stay put (a standing robot, a rig on a table), with no ground truth.
/// Constant memory: a live tracker can keep one for hours.
#[derive(Debug, Clone, Default)]
pub struct DriftStats {
    poses: u64,
    first: Option<(i64, Vector3<f64>, f64)>,
    last: Option<(i64, Vector3<f64>, f64)>,
    mean: Vector3<f64>,
    m2: f64,
    max_excursion_m: f64,
}

/// [`DriftStats`] over the poses so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct DriftSummary {
    pub duration_s: f64,
    pub endpoint_drift_m: f64,
    pub drift_m_per_min: f64,
    pub position_std_m: f64,
    pub max_excursion_m: f64,
    pub yaw_drift_deg: f64,
    pub yaw_deg_per_min: f64,
}

impl DriftStats {
    /// Add a pose `[tx, ty, tz, qx, qy, qz, qw]` (the layout of `VioPose::world_from_rig`).
    pub fn push(&mut self, t_ns: i64, world_from_rig: &[f64; 7]) {
        let [x, y, z, qx, qy, qz, qw] = *world_from_rig;
        let position = Vector3::new(x, y, z);
        let yaw_deg: f64 = (2.0 * (qw * qz + qx * qy))
            .atan2(1.0 - 2.0 * (qy * qy + qz * qz))
            .to_degrees();
        let (_, first, _) = *self.first.get_or_insert((t_ns, position, yaw_deg));
        self.last = Some((t_ns, position, yaw_deg));
        self.poses += 1;
        let delta = position - self.mean;
        self.mean += delta / self.poses as f64;
        self.m2 += delta.dot(&(position - self.mean));
        self.max_excursion_m = self.max_excursion_m.max((position - first).norm());
    }

    pub fn summary(&self) -> DriftSummary {
        let (Some((t0, p0, yaw0)), Some((t1, p1, yaw1))) = (self.first, self.last) else {
            return DriftSummary::default();
        };
        let duration_s: f64 = (t1 - t0) as f64 / 1e9;
        let minutes: f64 = (duration_s / 60.0).max(1e-6);
        let endpoint_drift_m: f64 = (p1 - p0).norm();
        let yaw_drift_deg: f64 = (yaw1 - yaw0 + 180.0).rem_euclid(360.0) - 180.0;
        DriftSummary {
            duration_s,
            endpoint_drift_m,
            drift_m_per_min: endpoint_drift_m / minutes,
            position_std_m: (self.m2 / self.poses as f64).sqrt(),
            max_excursion_m: self.max_excursion_m,
            yaw_drift_deg,
            yaw_deg_per_min: yaw_drift_deg.abs() / minutes,
        }
    }
}

/// Metadata of a local or decoded clip (`clip.json`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Clip {
    pub segment_id: String,
    pub num_cameras: usize,
    pub framesets: usize,
    pub frame_t_ns: Vec<i64>,
    pub resolution_wh: Vec<(usize, usize)>,
}

impl Clip {
    pub fn frameset_bytes(&self) -> usize {
        self.resolution_wh.iter().map(|&(w, h)| w * h).sum()
    }

    pub fn duration_s(&self) -> f64 {
        match (self.frame_t_ns.first(), self.frame_t_ns.last()) {
            (Some(a), Some(b)) if self.frame_t_ns.len() >= 2 => (b - a) as f64 / 1e9,
            _ => 0.0,
        }
    }
}

pub fn read_text(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

pub fn parse_imu(text: &str) -> Result<Vec<ImuRow>, String> {
    text.lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let bad = || format!("imu.csv: bad line {line:?}");
            if fields.len() < 7 {
                return Err(bad());
            }
            let t_ns: i64 = fields[0].parse().map_err(|_| bad())?;
            let mut v = [0.0f64; 6];
            for (slot, field) in v.iter_mut().zip(&fields[1..7]) {
                *slot = field.parse().map_err(|_| bad())?;
            }
            Ok(ImuRow {
                t_ns,
                gyro: [v[0], v[1], v[2]],
                accel: [v[3], v[4], v[5]],
            })
        })
        .collect()
}

pub fn read_imu(path: &Path) -> Result<Vec<ImuRow>, String> {
    parse_imu(&read_text(path)?)
}

fn read_pgm(path: &Path) -> Result<(usize, usize, Vec<u8>), String> {
    let bytes: Vec<u8> =
        std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    // "P5\n<w> <h>\n255\n" then the raster: dump_clip.py writes exactly that.
    let mut fields: Vec<usize> = Vec::with_capacity(3);
    let mut cursor: usize = 2;
    while fields.len() < 3 {
        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        let start: usize = cursor;
        while bytes
            .get(cursor)
            .is_some_and(|byte| !byte.is_ascii_whitespace())
        {
            cursor += 1;
        }
        let text = std::str::from_utf8(&bytes[start..cursor])
            .map_err(|_| format!("{}: bad PGM header", path.display()))?;
        fields.push(
            text.parse()
                .map_err(|_| format!("{}: bad PGM header", path.display()))?,
        );
    }
    let (width, height) = (fields[0], fields[1]);
    let pixels: Vec<u8> = bytes[cursor + 1..].to_vec();
    if pixels.len() != width * height {
        return Err(format!(
            "{}: {} bytes of raster for {width}x{height}",
            path.display(),
            pixels.len()
        ));
    }
    Ok((width, height, pixels))
}

// Current and hinted frames can coexist with two previous uploads in the GPU lane.
const STREAM_SLOTS: usize = 4;

type StreamPair<'a> = (&'a Bytes, Option<&'a Bytes>);

/// Streaming frameset ring backed by a sequential reader.
pub struct StreamSource {
    reader: Box<dyn std::io::Read>,
    bufs: Box<[Bytes; STREAM_SLOTS]>,
    loaded: [Option<usize>; STREAM_SLOTS],
    next_frame: usize,
    last_frame: Option<usize>,
    read_ns: u64,
}

impl StreamSource {
    fn new(reader: impl std::io::Read + 'static, frameset_bytes: usize) -> Self {
        Self {
            reader: Box::new(reader),
            bufs: Box::new(std::array::from_fn(|_| {
                BytesMut::zeroed(frameset_bytes).freeze()
            })),
            loaded: [None; STREAM_SLOTS],
            next_frame: 0,
            last_frame: None,
            read_ns: 0,
        }
    }

    fn read_s(&self) -> f64 {
        self.read_ns as f64 / 1e9
    }

    fn pair(&mut self, frame: usize, need_next: bool) -> Result<StreamPair<'_>, String> {
        if self.last_frame.is_some_and(|prev| frame < prev) {
            return Err(format!(
                "stream frameset {frame} asked after {:?}",
                self.last_frame
            ));
        }
        self.last_frame = Some(frame);
        let target_end = frame + usize::from(need_next);
        while self.next_frame <= target_end {
            let f = self.next_frame;
            let slot = f % STREAM_SLOTS;
            // A retained keyframe can outlive the ring. Never overwrite its pixels.
            let mut bytes = std::mem::take(&mut self.bufs[slot])
                .try_into_mut()
                .unwrap_or_else(|held| BytesMut::zeroed(held.len()));
            let started = Instant::now();
            let result = self.reader.read_exact(&mut bytes);
            self.read_ns += started.elapsed().as_nanos() as u64;
            self.bufs[slot] = bytes.freeze();
            result.map_err(|e| format!("stream frameset {f}: {e}"))?;
            self.loaded[slot] = Some(f);
            self.next_frame += 1;
        }
        let slot = |f: usize, index: usize| -> Result<&Bytes, String> {
            (self.loaded[index] == Some(f))
                .then(|| &self.bufs[index])
                .ok_or_else(|| format!("stream buffer missed frameset {f}"))
        };
        let current = frame % STREAM_SLOTS;
        Ok((
            slot(frame, current)?,
            need_next
                .then(|| slot(frame + 1, (frame + 1) % STREAM_SLOTS))
                .transpose()?,
        ))
    }
}

/// Frameset pixels preloaded in RAM or streamed through a bounded ring.
pub enum PixelSource {
    Memory(Vec<u8>),
    Stream(StreamSource),
}

impl PixelSource {
    pub fn from_reader(reader: impl std::io::Read + 'static, frameset_bytes: usize) -> Self {
        Self::Stream(StreamSource::new(reader, frameset_bytes))
    }

    pub fn read_s(&self) -> f64 {
        match self {
            Self::Memory(_) => 0.0,
            Self::Stream(stream) => stream.read_s(),
        }
    }

    /// Ensure `frame` (and optionally `frame + 1` for lookahead) are loaded, then return slices.
    pub fn pair(
        &mut self,
        frame: usize,
        need_next: bool,
        frameset_bytes: usize,
    ) -> Result<(&[u8], Option<&[u8]>), String> {
        match self {
            Self::Memory(pixels) => {
                let s = frame * frameset_bytes;
                let next = need_next.then(|| &pixels[s + frameset_bytes..s + 2 * frameset_bytes]);
                Ok((&pixels[s..s + frameset_bytes], next))
            }
            Self::Stream(stream) => {
                let (current, next) = stream.pair(frame, need_next)?;
                Ok((current, next.map(Bytes::as_ref)))
            }
        }
    }
}

/// Fully prepared inputs; neither loader does any work inside the replay clock.
pub struct ReplayInput {
    pub clip: Clip,
    pub calibration: Calibration<f64>,
    pub imu: Vec<ImuRow>,
    pub pixels: PixelSource,
}

pub fn load_clip(
    clip_dir: &Path,
    max_framesets: Option<usize>,
    frames: Option<&Path>,
    stream_frames: bool,
) -> Result<ReplayInput, String> {
    let mut clip: Clip = serde_json::from_str(&read_text(&clip_dir.join("clip.json"))?)
        .map_err(|error| format!("clip.json: {error}"))?;
    if clip.frame_t_ns.len() < clip.framesets || clip.resolution_wh.len() != clip.num_cameras {
        return Err(format!(
            "clip.json: {} frame times for {} framesets, {} resolutions for {} cameras",
            clip.frame_t_ns.len(),
            clip.framesets,
            clip.resolution_wh.len(),
            clip.num_cameras
        ));
    }
    let calibration: Calibration<f64> =
        Calibration::from_json_str(&read_text(&clip_dir.join("calib.json"))?)
            .map_err(|error| format!("calib.json: {error:?}"))?;
    let imu: Vec<ImuRow> = read_imu(&clip_dir.join("imu.csv"))?;
    let framesets: usize = max_framesets.map_or(clip.framesets, |limit| limit.min(clip.framesets));
    clip.framesets = framesets;
    clip.frame_t_ns.truncate(framesets);

    let sizes: Vec<usize> = clip
        .resolution_wh
        .iter()
        .map(|&(width, height)| width * height)
        .collect();
    let frameset_bytes: usize = sizes.iter().sum();
    let pixels: PixelSource = match frames {
        Some(path) => {
            use std::io::Read as _;
            let raw: Box<dyn std::io::Read> = if path == Path::new("-") {
                Box::new(std::io::stdin())
            } else {
                Box::new(
                    std::fs::File::open(path)
                        .map_err(|error| format!("{}: {error}", path.display()))?,
                )
            };
            let mut reader =
                std::io::BufReader::with_capacity((frameset_bytes * 2).max(4 << 20), raw);
            if stream_frames {
                PixelSource::from_reader(reader, frameset_bytes)
            } else {
                let mut buf: Vec<u8> = vec![0; framesets * frameset_bytes];
                reader
                    .read_exact(&mut buf)
                    .map_err(|error| format!("{}: {error}", path.display()))?;
                PixelSource::Memory(buf)
            }
        }
        None => {
            if stream_frames {
                return Err("--stream-frames requires --frames".into());
            }
            let mut buf: Vec<u8> = vec![0; framesets * frameset_bytes];
            for frame in 0..framesets {
                let mut offset: usize = frame * frameset_bytes;
                for (camera, &size) in sizes.iter().enumerate() {
                    let (width, height, raster) =
                        read_pgm(&clip_dir.join(format!("frame_{frame:03}_cam{camera}.pgm")))?;
                    if (width, height) != clip.resolution_wh[camera] {
                        return Err(format!(
                            "frame {frame} cam {camera}: {width}x{height} is not the clip's resolution"
                        ));
                    }
                    buf[offset..offset + size].copy_from_slice(&raster);
                    offset += size;
                }
            }
            PixelSource::Memory(buf)
        }
    };
    Ok(ReplayInput {
        clip,
        calibration,
        imu,
        pixels,
    })
}

/// Write `input` as a clip directory (`clip.json`, `calib.json`, `imu.csv`, `frames.u8`).
/// `clip.json` is written last so its presence marks a complete clip.
pub fn write_clip(input: &ReplayInput, dir: &Path) -> Result<(), String> {
    let PixelSource::Memory(pixels) = &input.pixels else {
        return Err("write_clip needs the framesets in memory".into());
    };
    let write = |name: &str, bytes: &[u8]| {
        let path = dir.join(name);
        std::fs::write(&path, bytes).map_err(|error| format!("{}: {error}", path.display()))
    };
    std::fs::create_dir_all(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let calibration = input
        .calibration
        .to_json_string()
        .map_err(|error| format!("calib.json: {error:?}"))?;
    write("calib.json", calibration.as_bytes())?;
    let mut imu = String::from("#t_ns,gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z\n");
    for row in &input.imu {
        let [gx, gy, gz] = row.gyro;
        let [ax, ay, az] = row.accel;
        // `{:?}` keeps every bit of an f64 so the clip replays identically to the catalog.
        let _ = writeln!(
            imu,
            "{},{gx:?},{gy:?},{gz:?},{ax:?},{ay:?},{az:?}",
            row.t_ns
        );
    }
    write("imu.csv", imu.as_bytes())?;
    write("frames.u8", pixels)?;
    let clip = serde_json::to_string(&input.clip).map_err(|error| format!("clip.json: {error}"))?;
    write("clip.json", clip.as_bytes())
}

pub fn slice_views<'a>(resolution_wh: &[(usize, usize)], data: &'a [u8]) -> Vec<ImageView<'a>> {
    let mut offset = 0usize;
    resolution_wh
        .iter()
        .map(|&(width, height)| {
            let view = ImageView {
                width,
                height,
                stride: width,
                data: &data[offset..offset + width * height],
            };
            offset += width * height;
            view
        })
        .collect()
}

/// `#t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z` rows from `(t_ns, [tx, ty, tz, qx, qy, qz, qw])`.
pub fn trajectory_csv(rows: impl IntoIterator<Item = (i64, [f64; 7])>) -> String {
    let mut text = String::from("#t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z\n");
    for (t_ns, p) in rows {
        let _ = writeln!(
            text,
            "{t_ns},{:?},{:?},{:?},{:?},{:?},{:?},{:?}",
            p[0], p[1], p[2], p[6], p[3], p[4], p[5]
        );
    }
    text
}

#[derive(Debug, Clone, Copy)]
pub struct ReplayOptions {
    pub backend: Backend,
    pub threads: usize,
    pub pace_fps: Option<f64>,
    pub drop_late: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ReplayStep {
    pub frames: usize,
    pub tracked: usize,
    pub track_ms: f64,
}

/// Published (recovery-filtered) replay trajectory poses `(t_ns, [tx, ty, tz, qx, qy, qz, qw])`.
///
/// Distinct from `&[(i64, [f64; 7])]` so callers cannot accidentally pass a
/// `MonoRecovery`-filtered trajectory directly to [`crate::backend::MapResult::reanchor`];
/// use [`ReplayRun::reanchor`] or [`ReplayAnchor::reanchor`] instead.
#[cfg_attr(
    feature = "backend",
    doc = r#"
```compile_fail,E0308
use slam_rs::backend::MapResult;
use slam_rs::replay::PublishedPoses;

fn must_not_reanchor_published_directly(map: &MapResult, poses: &PublishedPoses) {
    let _ = map.reanchor(poses);
}
```

```compile_fail,E0609
use slam_rs::backend::MapResult;
use slam_rs::replay::ReplayRun;

fn must_not_access_private_raw_field(map: &MapResult, run: &ReplayRun) {
    let _ = map.reanchor(&run.raw);
}
```

```compile_fail,E0599
use slam_rs::backend::MapResult;
use slam_rs::replay::ReplayRun;

fn must_not_leak_slice_via_iter(map: &MapResult, run: &ReplayRun) {
    let _ = map.reanchor(run.published().iter().as_slice());
}
```
"#
)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PublishedPoses(Vec<(i64, [f64; 7])>);

impl PublishedPoses {
    /// Wrap published `(t_ns, [tx, ty, tz, qx, qy, qz, qw])` rows.
    pub fn new(rows: Vec<(i64, [f64; 7])>) -> Self {
        Self(rows)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn first(&self) -> Option<&(i64, [f64; 7])> {
        self.0.first()
    }

    pub fn last(&self) -> Option<&(i64, [f64; 7])> {
        self.0.last()
    }

    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &(i64, [f64; 7])> + DoubleEndedIterator + '_ {
        self.0.iter()
    }

    #[cfg(feature = "backend")]
    pub(crate) fn as_slice(&self) -> &[(i64, [f64; 7])] {
        &self.0
    }
}

impl From<Vec<(i64, [f64; 7])>> for PublishedPoses {
    fn from(rows: Vec<(i64, [f64; 7])>) -> Self {
        Self(rows)
    }
}

/// Why [`ReplayAnchor::reanchor`] refused its inputs.
#[cfg(feature = "backend")]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReplayAnchorError {
    /// Underlying map re-anchoring error (bad timestamps, missing keyframe, or invalid quaternion).
    #[error(transparent)]
    Anchor(#[from] crate::backend::AnchorError),
    /// The passed `raw` slice is shorter than the active epoch's start offset.
    #[error("replay anchor expects at least {expected_min} raw poses, got {actual}")]
    RawSliceTooShort {
        /// Minimum number of rows required to reach the active epoch.
        expected_min: usize,
        /// Length of the `raw` slice that was supplied.
        actual: usize,
    },
    /// A published pose timestamp in `raw` was not recorded in the active epoch's estimator poses.
    #[error("published frame at {t_ns} ns is missing from the active epoch's estimator poses")]
    PublishedFrameNotEstimated {
        /// The unmatched published timestamp.
        t_ns: i64,
    },
}

/// Estimator-frame bookkeeping for the active mono `Vio` epoch.
///
/// `MonoRecovery` filters and transforms [`ReplayRun::published`] after `Vio` has already
/// tracked a frame and submitted any keyframe stamp to `MapBackend` (withholding
/// poses during IMU shocks without resetting `Vio`, clamping stationary
/// translations, or resetting `Vio` into a new world frame). Re-anchoring must
/// compute `T_opt · T_raw⁻¹` against the active `Vio` epoch's unmodified
/// estimator poses so every map keyframe has its raw pose in the map's world
/// frame, then apply the resulting rigid corrections onto [`ReplayRun::published`].
#[cfg(feature = "backend")]
#[derive(Debug, Default)]
struct MonoReanchorEpoch {
    estimator_raw: Vec<(i64, [f64; 7])>,
    raw_start: usize,
    anchor: Option<crate::lie::Se3<f64>>,
}

#[cfg(feature = "backend")]
impl MonoReanchorEpoch {
    fn reset(&mut self, raw_start: usize, anchor: Option<crate::lie::Se3<f64>>) {
        self.estimator_raw.clear();
        self.raw_start = raw_start;
        self.anchor = anchor;
    }

    fn reanchor(
        &self,
        raw: &[(i64, [f64; 7])],
        map: &crate::backend::MapResult,
    ) -> Result<Vec<[f64; 7]>, ReplayAnchorError> {
        let Some(published) = raw.get(self.raw_start..) else {
            return Err(ReplayAnchorError::RawSliceTooShort {
                expected_min: self.raw_start,
                actual: raw.len(),
            });
        };
        // Validate the active epoch unconditionally, even if shock withholding hid every published row.
        let anchored: Vec<[f64; 7]> = map.reanchor(&self.estimator_raw)?;
        let mut out: Vec<[f64; 7]> = raw.iter().map(|&(_, pose)| pose).collect();
        if published.is_empty() {
            return Ok(out);
        }
        // `MonoRecovery` aligns from the first valid estimate of the epoch (before any shock
        // withholding); anchoring from `anchored[0]` preserves motion during a shock-hidden prefix.
        let epoch_align: Option<(crate::lie::Se3<f64>, crate::lie::Se3<f64>)> = match self.anchor {
            Some(anchor) => {
                let Some(&(first_t, first_est_arr)) = self.estimator_raw.first() else {
                    return Err(ReplayAnchorError::PublishedFrameNotEstimated {
                        t_ns: published[0].0,
                    });
                };
                let first_est = crate::pose_from_xyzw(&first_est_arr)
                    .ok_or(crate::backend::AnchorError::NoRotation { t_ns: first_t })?;
                let first_anchored = crate::pose_from_xyzw(&anchored[0])
                    .ok_or(crate::backend::AnchorError::NoRotation { t_ns: first_t })?;
                Some((
                    anchor * first_est.inverse(),
                    anchor * first_anchored.inverse(),
                ))
            }
            None => None,
        };
        let mut cursor = 0usize;
        for (offset, &(t_ns, pub_arr)) in published.iter().enumerate() {
            while self
                .estimator_raw
                .get(cursor)
                .is_some_and(|&(est_t, _)| est_t < t_ns)
            {
                cursor += 1;
            }
            let Some(&(est_t, est_arr)) = self.estimator_raw.get(cursor) else {
                return Err(ReplayAnchorError::PublishedFrameNotEstimated { t_ns });
            };
            if est_t != t_ns {
                return Err(ReplayAnchorError::PublishedFrameNotEstimated { t_ns });
            }
            let anchored_arr = anchored[cursor];
            let pose: [f64; 7] = match epoch_align {
                None if pub_arr == est_arr => anchored_arr,
                None => {
                    // Preserve stationary holds by applying the rigid correction `T_anc · T_est⁻¹`.
                    let est = crate::pose_from_xyzw(&est_arr)
                        .ok_or(crate::backend::AnchorError::NoRotation { t_ns })?;
                    let anc = crate::pose_from_xyzw(&anchored_arr)
                        .ok_or(crate::backend::AnchorError::NoRotation { t_ns })?;
                    let held = crate::pose_from_xyzw(&pub_arr)
                        .ok_or(crate::backend::AnchorError::NoRotation { t_ns })?;
                    crate::pose_to_xyzw(&((anc * est.inverse()) * held))
                }
                Some((raw_align, post_align)) => {
                    let est = crate::pose_from_xyzw(&est_arr)
                        .ok_or(crate::backend::AnchorError::NoRotation { t_ns })?;
                    let anc = crate::pose_from_xyzw(&anchored_arr)
                        .ok_or(crate::backend::AnchorError::NoRotation { t_ns })?;
                    let expected_unheld = crate::pose_to_xyzw(&(raw_align * est));
                    if pub_arr == expected_unheld {
                        crate::pose_to_xyzw(&(post_align * anc))
                    } else {
                        let held = crate::pose_from_xyzw(&pub_arr)
                            .ok_or(crate::backend::AnchorError::NoRotation { t_ns })?;
                        let est_w1 = raw_align * est;
                        let anc_w1 = post_align * anc;
                        crate::pose_to_xyzw(&((anc_w1 * est_w1.inverse()) * held))
                    }
                }
            };
            out[self.raw_start + offset] = pose;
            cursor += 1;
        }
        Ok(out)
    }
}

/// Re-anchors a replay's published trajectory ([`ReplayRun::published`]) onto its final map.
///
/// Stereo and multi-camera runs delegate directly to [`crate::backend::MapResult::reanchor`];
/// mono runs re-anchor through the active `Vio` epoch's unmodified estimator poses.
#[cfg(feature = "backend")]
#[derive(Debug, Default)]
pub struct ReplayAnchor {
    mono_epoch: Option<MonoReanchorEpoch>,
}

#[cfg(feature = "backend")]
impl ReplayAnchor {
    /// Re-anchor `published` onto `map`, preserving the timestamps of `published`.
    ///
    /// # Errors
    ///
    /// Returns [`ReplayAnchorError`] when `published` does not match the replay epoch or
    /// [`crate::backend::MapResult::reanchor`] fails.
    pub fn reanchor(
        &self,
        published: &PublishedPoses,
        map: &crate::backend::MapResult,
    ) -> Result<Vec<[f64; 7]>, ReplayAnchorError> {
        match &self.mono_epoch {
            None => Ok(map.reanchor(published.as_slice())?),
            Some(epoch) => epoch.reanchor(published.as_slice(), map),
        }
    }
}

/// Completed replay state, published trajectory, and per-frame timing breakdown.
pub struct ReplayRun {
    pub vio: Vio<f32>,
    pub clip: Clip,
    pub setup_s: f64,
    pub io_read_s: f64,
    pub wall_s: f64,
    pub total_wall_s: f64,
    pub clip_duration_s: f64,
    pub processed_frames: usize,
    pub dropped_frames: usize,
    pub late_frames: usize,
    published: PublishedPoses,
    #[cfg(feature = "backend")]
    pub anchor: ReplayAnchor,
    pub resets: Vec<(i64, Divergence)>,
    pub track_ms: Vec<f64>,
    pub frontend_ms: Vec<f64>,
    pub call_latency_ms: Vec<f64>,
    pub pose_latency_ms: Vec<f64>,
    pub pyramid_ns: u64,
    pub detect_ns: u64,
    pub track_ns: u64,
    pub stereo_ns: u64,
    pub imu_ns: u64,
    pub estimator_timings: crate::estimator::StageTimings,
    pub overlap_estimator_ns: u64,
    pub overlap_wait_ns: u64,
    pub keyframes: usize,
    pub lm_iters: usize,
    pub gpu_lookahead_frames: usize,
    pub gpu_one_wait_frames: usize,
    pub gpu_presubmitted_frames: usize,
}

impl ReplayRun {
    /// Published (recovery-filtered) trajectory poses from this replay.
    pub fn published(&self) -> &PublishedPoses {
        &self.published
    }

    /// Borrow `vio` mutably alongside the read-only published trajectory and re-anchor state.
    #[cfg(feature = "backend")]
    pub fn finish_parts(&mut self) -> (&mut Vio<f32>, &PublishedPoses, &ReplayAnchor) {
        (&mut self.vio, &self.published, &self.anchor)
    }

    /// Re-anchor [`Self::published`] onto `map` (after [`Vio::finish_map`]).
    ///
    /// # Errors
    ///
    /// Propagates [`ReplayAnchorError`] from [`ReplayAnchor::reanchor`].
    #[cfg(feature = "backend")]
    pub fn reanchor(
        &self,
        map: &crate::backend::MapResult,
    ) -> Result<Vec<[f64; 7]>, ReplayAnchorError> {
        self.anchor.reanchor(&self.published, map)
    }
}

enum ReplayPixels {
    Memory(Bytes),
    Stream(StreamSource),
}

impl ReplayPixels {
    fn from_source(source: PixelSource) -> Self {
        match source {
            PixelSource::Memory(data) => Self::Memory(Bytes::from(data)),
            PixelSource::Stream(stream) => Self::Stream(stream),
        }
    }

    fn pair(
        &mut self,
        frame: usize,
        need_next: bool,
        frameset_bytes: usize,
    ) -> Result<(Bytes, Option<Bytes>), String> {
        match self {
            Self::Memory(data) => {
                let slice = |f: usize| data.slice(f * frameset_bytes..(f + 1) * frameset_bytes);
                Ok((slice(frame), need_next.then(|| slice(frame + 1))))
            }
            Self::Stream(source) => {
                let (current, next) = source.pair(frame, need_next)?;
                Ok((current.clone(), next.cloned()))
            }
        }
    }

    fn read_s(&self) -> f64 {
        match self {
            Self::Memory(_) => 0.0,
            Self::Stream(source) => source.read_s(),
        }
    }
}

pub fn run_replay(
    input: ReplayInput,
    config: VioConfig,
    options: ReplayOptions,
    stop: Option<&AtomicBool>,
    mut on_step: impl FnMut(ReplayStep),
) -> Result<ReplayRun, String> {
    let ReplayInput {
        clip,
        calibration,
        imu,
        pixels,
    } = input;
    let mut pixels = ReplayPixels::from_source(pixels);
    let mut recovery = (clip.num_cameras == 1).then(|| MonoRecovery::for_config(&config));
    #[cfg(feature = "backend")]
    let mut mono_epoch =
        (recovery.is_some() && config.backend_enabled).then(MonoReanchorEpoch::default);
    let framesets = clip.framesets;
    let frameset_bytes = clip.frameset_bytes();
    let frontend_options = FrontendOptions {
        threads: options.threads,
        ..FrontendOptions::default()
    };
    let setup_started = Instant::now();
    let mut vio: Vio<f32> =
        Vio::with_backend(config, calibration, frontend_options, options.backend)
            .map_err(|error| format!("Vio: {error}"))?;
    if options.pace_fps.is_some() && options.backend == Backend::Gpu {
        vio.warm_up()
            .map_err(|error| format!("Vio warm_up: {error}"))?;
    }
    let setup_s = setup_started.elapsed().as_secs_f64();

    let mut raw: Vec<(i64, [f64; 7])> = Vec::with_capacity(framesets);
    let mut track_ms: Vec<f64> = Vec::with_capacity(framesets);
    let mut frontend_ms: Vec<f64> = Vec::with_capacity(framesets);
    let (mut call_latency_ms, mut pose_latency_ms) = (Vec::new(), Vec::new());
    let mut arrival_by_t_ns: HashMap<i64, Instant> = HashMap::new();
    let (mut dropped_frames, mut late_frames, mut processed_frames) = (0usize, 0, 0);
    let (mut pyramid_ns, mut detect_ns, mut track_ns, mut stereo_ns, mut imu_ns) =
        (0u64, 0, 0, 0, 0);
    let mut estimator_timings = crate::estimator::StageTimings::default();
    let (mut overlap_estimator_ns, mut overlap_wait_ns) = (0u64, 0u64);
    let (mut keyframes, mut lm_iters) = (0usize, 0usize);
    let mut gpu_presubmitted_frames = 0;
    let (mut gpu_lookahead_frames, mut gpu_one_wait_frames) = (0usize, 0usize);
    let pace_period_s: Option<f64> = options
        .pace_fps
        .filter(|&fps| fps > 0.0)
        .map(|fps| 1.0 / fps);
    let mut cursor = 0usize;
    let started = Instant::now();
    let mut frame = 0usize;
    while frame < framesets {
        if stop.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            break;
        }
        let mut frame_arrival: Option<Instant> = None;
        if let Some(period_s) = pace_period_s {
            let mut arrival = started + Duration::from_secs_f64(frame as f64 * period_s);
            let now = Instant::now();
            if now < arrival {
                std::thread::sleep(arrival - now);
            } else if options.drop_late {
                let latest = ((now.duration_since(started).as_secs_f64() / period_s).floor()
                    as usize)
                    .min(framesets - 1);
                if latest > frame {
                    dropped_frames += latest - frame;
                    frame = latest;
                    arrival = started + Duration::from_secs_f64(frame as f64 * period_s);
                }
            }
            frame_arrival = Some(arrival);
        }
        let t_ns = clip.frame_t_ns[frame];
        if let Some(arrival) = frame_arrival {
            arrival_by_t_ns.insert(t_ns, arrival);
        }
        // In paced mode, lookahead is only available if the next frame has already arrived.
        let lookahead_ready = pace_period_s.is_none_or(|p| {
            Instant::now() >= started + Duration::from_secs_f64((frame + 1) as f64 * p)
        });
        let gpu_hint = options.backend == Backend::Gpu && frame + 1 < framesets && lookahead_ready;
        feed_imu_through(
            &imu,
            &mut cursor,
            // A mono recovery reset would lose the next interval. Only the
            // synchronous multi-camera path can consume speculative stereo.
            if gpu_hint && recovery.is_none() && !vio.frontend().config().port_frontend_lag {
                clip.frame_t_ns[frame + 1]
            } else {
                t_ns
            },
            |row| row.t_ns,
            |row| {
                if let Some(guard) = &mut recovery {
                    guard.push_imu(row.t_ns, row.gyro, row.accel);
                }
                vio.push_imu(row.t_ns, row.gyro, row.accel)
                    .map_err(|error| format!("imu: {error}"))
            },
        )?;
        // CPU hints need only pixels. Keep IMU delivery on the current frame.
        let need_next = gpu_hint
            || (options.backend == Backend::Cpu
                && options.threads > 1
                && !vio.frontend().config().port_frontend_lag
                && frame + 1 < framesets
                && lookahead_ready);
        let (cur_bytes, next_bytes) = pixels.pair(frame, need_next, frameset_bytes)?;
        let views = slice_views(&clip.resolution_wh, &cur_bytes);
        let next_views = next_bytes
            .as_ref()
            .map(|bytes| slice_views(&clip.resolution_wh, bytes))
            .unwrap_or_default();
        let lookahead = (!next_views.is_empty()).then(|| {
            crate::pipeline::Frameset::with_owner(
                clip.frame_t_ns[frame + 1],
                next_views.as_slice(),
                next_bytes.as_ref(),
            )
        });
        let call = Instant::now();
        let mut result: VioResult = vio
            .track_frameset(
                crate::pipeline::Frameset::with_owner(t_ns, &views, Some(&cur_bytes)),
                lookahead,
            )
            .map_err(|error| format!("frameset {frame}: {error}"))?;
        #[cfg(feature = "backend")]
        let est_pose: Option<[f64; 7]> = result.pose.as_ref().map(|p| p.world_from_rig);
        if recovery
            .as_mut()
            .and_then(|g| g.inspect(&mut result))
            .is_some()
        {
            vio.reset().map_err(|e| e.to_string())?;
            #[cfg(feature = "backend")]
            if let Some(epoch) = &mut mono_epoch {
                epoch.reset(
                    raw.len(),
                    raw.last().and_then(|(_, p)| crate::pose_from_xyzw(p)),
                );
            }
        } else {
            #[cfg(feature = "backend")]
            if let (Some(epoch), Some(pose)) = (&mut mono_epoch, est_pose) {
                epoch.estimator_raw.push((result.t_ns, pose));
            }
        }
        let done = Instant::now();
        let elapsed_ms = done.duration_since(call).as_secs_f64() * 1e3;
        track_ms.push(elapsed_ms);
        processed_frames += 1;
        if let Some(arrival) = frame_arrival {
            let lat_ms = done.duration_since(arrival).as_secs_f64() * 1e3;
            call_latency_ms.push(lat_ms);
            if pace_period_s.is_some_and(|p| lat_ms > p * 1e3) {
                late_frames += 1;
            }
        }
        let timings = vio.frontend_timings();
        let flow = &timings.flow;
        pyramid_ns += flow.pyramid_ns;
        detect_ns += flow.detect_ns;
        track_ns += flow.track_ns;
        stereo_ns += flow.stereo_ns;
        imu_ns += timings.imu_ns;
        frontend_ms.push(
            (flow.pyramid_ns + flow.detect_ns + flow.track_ns + flow.stereo_ns + timings.imu_ns)
                as f64
                / 1e6,
        );
        gpu_presubmitted_frames += usize::from(flow.gpu_presubmitted);
        gpu_lookahead_frames += usize::from(flow.gpu_lookahead);
        gpu_one_wait_frames += usize::from(flow.gpu_one_wait);
        let overlap = vio.overlap_timings();
        overlap_estimator_ns += overlap.estimator_ns;
        overlap_wait_ns += overlap.wait_ns;
        if let Some(stats) = vio.last_stats() {
            estimator_timings += &stats.timings;
            keyframes += usize::from(stats.took_keyframe);
            lm_iters += stats.lm.len();
        }
        if let Some(def) = vio.last_deferred_keyframe() {
            estimator_timings += &def.timings;
            lm_iters += def.lm.len();
        }
        if let Some(estimate) = &result.pose {
            raw.push((result.t_ns, estimate.world_from_rig));
            if let Some(pose_arrival) = arrival_by_t_ns.remove(&result.t_ns) {
                pose_latency_ms.push(done.duration_since(pose_arrival).as_secs_f64() * 1e3);
            }
        }
        on_step(ReplayStep {
            frames: frame + 1,
            tracked: raw.len(),
            track_ms: elapsed_ms,
        });
        frame += 1;
    }
    if let Some(mut result) = vio.flush().map_err(|error| format!("flush: {error}"))? {
        #[cfg(feature = "backend")]
        let est_pose: Option<[f64; 7]> = result.pose.as_ref().map(|p| p.world_from_rig);
        let diverged = recovery
            .as_mut()
            .and_then(|g| g.inspect(&mut result))
            .is_some();
        #[cfg(feature = "backend")]
        if !diverged && let (Some(epoch), Some(pose)) = (&mut mono_epoch, est_pose) {
            epoch.estimator_raw.push((result.t_ns, pose));
        }
        if !diverged && let Some(estimate) = &result.pose {
            raw.push((result.t_ns, estimate.world_from_rig));
            if let Some(pose_arrival) = arrival_by_t_ns.remove(&result.t_ns) {
                pose_latency_ms.push(pose_arrival.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    let total_wall_s = started.elapsed().as_secs_f64();
    let io_read_s = pixels.read_s();
    let wall_s = (total_wall_s - io_read_s).max(0.0);
    let clip_duration_s = clip.duration_s();
    Ok(ReplayRun {
        vio,
        clip,
        setup_s,
        io_read_s,
        wall_s,
        total_wall_s,
        clip_duration_s,
        processed_frames,
        dropped_frames,
        late_frames,
        published: PublishedPoses::new(raw),
        #[cfg(feature = "backend")]
        anchor: ReplayAnchor { mono_epoch },
        resets: recovery.map_or_else(Vec::new, |g| g.resets),
        track_ms,
        frontend_ms,
        call_latency_ms,
        pose_latency_ms,
        pyramid_ns,
        detect_ns,
        track_ns,
        stereo_ns,
        imu_ns,
        estimator_timings,
        overlap_estimator_ns,
        overlap_wait_ns,
        keyframes,
        lm_iters,
        gpu_lookahead_frames,
        gpu_one_wait_frames,
        gpu_presubmitted_frames,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn drift_summary_matches_the_closed_form() {
        // Out to x = 0.3 m and back to 0.1 m over 60 s while the yaw turns 0 -> 90 deg.
        let yaw90 = std::f64::consts::FRAC_1_SQRT_2;
        let mut stats = DriftStats::default();
        for (i, (x, qz, qw)) in [(0.0, 0.0, 1.0), (0.3, yaw90, yaw90), (0.1, yaw90, yaw90)]
            .into_iter()
            .enumerate()
        {
            stats.push(i as i64 * 30_000_000_000, &[x, 0.0, 0.0, 0.0, 0.0, qz, qw]);
        }
        let s = stats.summary();
        assert!((s.duration_s - 60.0).abs() < 1e-12);
        assert!((s.endpoint_drift_m - 0.1).abs() < 1e-12);
        assert!((s.drift_m_per_min - 0.1).abs() < 1e-12);
        assert!((s.max_excursion_m - 0.3).abs() < 1e-12);
        // Population std of {0, 0.3, 0.1} around their mean 0.1333 m.
        assert!(
            (s.position_std_m - 0.124_721_9).abs() < 1e-6,
            "{}",
            s.position_std_m
        );
        assert!((s.yaw_drift_deg - 90.0).abs() < 1e-9);
        assert_eq!(DriftStats::default().summary(), DriftSummary::default());
    }

    #[test]
    fn percentile_uses_the_nearest_rank_and_keeps_empty_reports_unscored() {
        assert_eq!(percentile(&[2.0, 3.0, 9.0, 20.0], 0.5), 9.0);
        assert_eq!(percentile(&[2.0, 3.0, 9.0, 20.0], 0.95), 20.0);
        assert!(percentile(&[], 0.5).is_nan());
    }

    #[test]
    fn imu_feed_includes_one_sample_after_the_frame_without_repeating_it() -> Result<(), ()> {
        let samples = [10, 20, 30, 40];
        let mut cursor = 0;
        let mut fed = Vec::new();
        feed_imu_through(
            &samples,
            &mut cursor,
            20,
            |&t| t,
            |&t| {
                fed.push(t);
                Ok::<(), ()>(())
            },
        )?;
        assert_eq!(fed, [10, 20, 30]);
        feed_imu_through(
            &samples,
            &mut cursor,
            40,
            |&t| t,
            |&t| {
                fed.push(t);
                Ok::<(), ()>(())
            },
        )?;
        assert_eq!(fed, [10, 20, 30, 40]);
        Ok(())
    }

    #[test]
    fn imu_lines_parse_and_comments_are_skipped() {
        let rows =
            parse_imu("#t_ns,gx,gy,gz,ax,ay,az\n10,0.1,0.2,0.3,1,2,9.8\n\n20,0,0,0,0,0,9.81\n")
                .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].t_ns, 10);
        assert_eq!(rows[0].gyro, [0.1, 0.2, 0.3]);
        assert_eq!(rows[1].accel, [0.0, 0.0, 9.81]);
        assert!(parse_imu("10,0.1,0.2\n").is_err());
    }

    #[test]
    fn streamed_hint_keeps_its_storage_and_survives_ring_wrap() {
        let mut source = StreamSource::new(std::io::Cursor::new((0u8..32).collect::<Vec<_>>()), 4);
        let (_, hint) = source.pair(0, true).unwrap();
        let hint = hint.unwrap().clone();
        let (current, _) = source.pair(1, true).unwrap();
        assert_eq!(current.as_ptr(), hint.as_ptr());
        let (later, _) = source.pair(5, false).unwrap();
        assert_eq!(&later[..], &[20, 21, 22, 23]);
        assert_eq!(&hint[..], &[4, 5, 6, 7]);
    }

    #[test]
    fn stream_pixels_come_in_order_with_lookahead_and_skips() {
        let data: Vec<u8> = (0u8..5).flat_map(|i| [i, i]).collect();
        let mut source = PixelSource::from_reader(std::io::Cursor::new(data), 2);
        let (cur, next) = source.pair(0, true, 2).unwrap();
        assert_eq!((cur, next), (&[0u8, 0][..], Some(&[1u8, 1][..])));
        let (cur, next) = source.pair(1, false, 2).unwrap();
        assert_eq!((cur, next), (&[1u8, 1][..], None));
        let (cur, _) = source.pair(3, false, 2).unwrap();
        assert_eq!(cur, &[3u8, 3][..]);
        assert!(source.pair(2, false, 2).is_err());
        assert!(source.pair(5, false, 2).is_err());
    }

    #[test]
    fn trajectory_csv_is_written_w_first() {
        let text = trajectory_csv([(5, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])]);
        assert_eq!(text.lines().nth(1), Some("5,1.0,2.0,3.0,1.0,0.0,0.0,0.0"));
    }

    #[cfg(feature = "backend")]
    #[test]
    fn mono_anchor_handles_shock_withholding_and_preserves_stationary_holds() {
        use crate::backend::{AnchorError, MapResult};
        use crate::lie::Se3;

        let pose_x = |x: f64| [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let se3_x = |x: f64| {
            let mut p = Se3::<f64>::identity();
            p.translation.x = x;
            p
        };

        // Estimator produced t=10, 15, 20, 30, 40; MonoRecovery held t=10 and non-keyframe t=15
        // at x=0.0 (estimator drifted to 0.01 and 0.02) and withheld t=20 during an IMU shock.
        let epoch = MonoReanchorEpoch {
            estimator_raw: vec![
                (10, pose_x(0.01)),
                (15, pose_x(0.02)),
                (20, pose_x(2.0)),
                (30, pose_x(3.0)),
                (40, pose_x(4.0)),
            ],
            raw_start: 0,
            anchor: None,
        };
        let raw = vec![
            (10, pose_x(0.0)),
            (15, pose_x(0.0)),
            (30, pose_x(3.0)),
            (40, pose_x(4.0)),
        ];

        // With identity map corrections, stationary holds on both keyframe (t=10) and
        // non-keyframe (t=15) survive intact instead of restoring estimator drift.
        let identity_map = MapResult {
            keyframe_t_ns: vec![10, 20],
            keyframe_poses_before_gba: vec![se3_x(0.01), se3_x(2.0)],
            keyframe_poses: vec![se3_x(0.01), se3_x(2.0)],
            gba: None,
            gba_failure: None,
        };
        let published = PublishedPoses::from(raw.clone());
        let anchored_id = ReplayAnchor {
            mono_epoch: Some(MonoReanchorEpoch {
                estimator_raw: epoch.estimator_raw.clone(),
                raw_start: 0,
                anchor: None,
            }),
        }
        .reanchor(&published, &identity_map)
        .unwrap();
        assert!((anchored_id[0][0] - 0.0).abs() < 1e-12);
        assert!((anchored_id[1][0] - 0.0).abs() < 1e-12);
        assert!((anchored_id[2][0] - 3.0).abs() < 1e-12);
        assert!((anchored_id[3][0] - 4.0).abs() < 1e-12);

        // With t=20 (the withheld shock keyframe) shifted +0.5 m:
        // t=10 stays held at 0.0, t=15 (halfway 10->20) gets +0.25 m on top of its hold,
        // and t=30, 40 get t=20's full +0.5 m correction.
        let shifted_map = MapResult {
            keyframe_t_ns: vec![10, 20],
            keyframe_poses_before_gba: vec![se3_x(0.01), se3_x(2.5)],
            keyframe_poses: vec![se3_x(0.01), se3_x(2.5)],
            gba: None,
            gba_failure: None,
        };
        assert_eq!(
            shifted_map.reanchor(&raw),
            Err(AnchorError::KeyframeNotAFrame { t_ns: 20 })
        );
        let anchored = ReplayAnchor {
            mono_epoch: Some(epoch),
        }
        .reanchor(&published, &shifted_map)
        .unwrap();
        assert_eq!(anchored.len(), 4);
        assert!((anchored[0][0] - 0.0).abs() < 1e-12);
        assert!((anchored[1][0] - 0.25).abs() < 1e-12);
        assert!((anchored[2][0] - 3.5).abs() < 1e-12);
        assert!((anchored[3][0] - 4.5).abs() < 1e-12);
    }

    #[cfg(feature = "backend")]
    #[test]
    fn mono_anchor_post_reset_aligns_from_first_estimate_through_shock_prefix() {
        use crate::backend::MapResult;
        use crate::lie::{Se3, So3};

        let se3_xy_yaw = |x: f64, y: f64, yaw: f64| {
            Se3::new(
                So3::exp(&Vector3::new(0.0, 0.0, yaw)),
                Vector3::new(x, y, 0.0),
            )
        };
        let arr = |p: Se3<f64>| crate::pose_to_xyzw(&p);

        // Pre-reset W1 ends at x=10, y=0, yaw=0.
        let anchor_w1 = se3_xy_yaw(10.0, 0.0, 0.0);
        // Post-reset epoch starts at t=30 (withheld by shock!) with non-identity local yaw=0.5,
        // then moves +1 m along local x and rotates +pi/2 by t=40 (first published), then moves
        // to (1, 1) at t=50. MonoRecovery aligned from estimator_raw[0] before shock suppression.
        let yaw0 = 0.5_f64;
        let est30 = se3_xy_yaw(0.0, 0.0, yaw0);
        let est40 = se3_xy_yaw(1.0, 0.0, yaw0 + std::f64::consts::FRAC_PI_2);
        let est50 = se3_xy_yaw(1.0, 1.0, yaw0 + std::f64::consts::FRAC_PI_2);
        let raw_align = anchor_w1 * est30.inverse();

        let raw = vec![
            (10, arr(se3_xy_yaw(9.0, 0.0, 0.0))),
            (20, arr(anchor_w1)),
            (40, arr(raw_align * est40)),
            (50, arr(raw_align * est50)),
        ];
        let mut epoch = MonoReanchorEpoch::default();
        epoch.reset(2, Some(anchor_w1));
        epoch.estimator_raw = vec![(30, arr(est30)), (40, arr(est40)), (50, arr(est50))];

        // Identity map corrections must preserve the exact motion & rotation from the shock prefix.
        let identity_map = MapResult {
            keyframe_t_ns: vec![30, 40],
            keyframe_poses_before_gba: vec![est30, est40],
            keyframe_poses: vec![est30, est40],
            gba: None,
            gba_failure: None,
        };
        let published = PublishedPoses::from(raw.clone());
        let anchored_id = ReplayAnchor {
            mono_epoch: Some(MonoReanchorEpoch {
                estimator_raw: epoch.estimator_raw.clone(),
                raw_start: 2,
                anchor: Some(anchor_w1),
            }),
        }
        .reanchor(&published, &identity_map)
        .unwrap();
        assert_eq!(anchored_id.len(), 4);
        assert!((anchored_id[0][0] - 9.0).abs() < 1e-12);
        assert!((anchored_id[1][0] - 10.0).abs() < 1e-12);
        for (got, expected) in anchored_id[2].iter().zip(&raw[2].1) {
            assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
        }
        for (got, expected) in anchored_id[3].iter().zip(&raw[3].1) {
            assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
        }

        // With GBA shifting t=40 by +0.5 m in W2's local frame (t=30 unchanged), post-reset
        // poses keep the shock-prefix alignment from t=30 plus the rotated +0.5 m GBA shift.
        let mut opt40 = est40;
        opt40.translation.x += 0.5;
        let gba_map = MapResult {
            keyframe_t_ns: vec![30, 40],
            keyframe_poses_before_gba: vec![est30, opt40],
            keyframe_poses: vec![est30, opt40],
            gba: None,
            gba_failure: None,
        };
        let anchored_gba = ReplayAnchor {
            mono_epoch: Some(epoch),
        }
        .reanchor(&published, &gba_map)
        .unwrap();
        let expected_40 = raw_align * opt40;
        let expected_40_arr = arr(expected_40);
        for (got, expected) in anchored_gba[2].iter().zip(&expected_40_arr) {
            assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
        }
    }

    #[cfg(feature = "backend")]
    #[test]
    fn mono_anchor_validates_stray_keyframes_and_shorter_slices() {
        use crate::backend::{AnchorError, MapResult};
        use crate::lie::Se3;

        let pose_x = |x: f64| [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let stray_map = MapResult {
            keyframe_t_ns: vec![20],
            keyframe_poses_before_gba: vec![Se3::identity()],
            keyframe_poses: vec![Se3::identity()],
            gba: None,
            gba_failure: None,
        };

        // Stray keyframe with non-empty published rows is refused.
        let anchor_with_rows = ReplayAnchor {
            mono_epoch: Some(MonoReanchorEpoch {
                estimator_raw: vec![(10, pose_x(0.0)), (30, pose_x(2.0))],
                raw_start: 0,
                anchor: None,
            }),
        };
        let raw_with_rows = PublishedPoses::from(vec![(10, pose_x(0.0)), (30, pose_x(2.0))]);
        assert_eq!(
            anchor_with_rows.reanchor(&raw_with_rows, &stray_map),
            Err(ReplayAnchorError::Anchor(AnchorError::KeyframeNotAFrame {
                t_ns: 20
            }))
        );

        // Stray keyframe with an EMPTY published suffix (shock hid all post-reset rows) is still refused.
        let anchor_empty_suffix = ReplayAnchor {
            mono_epoch: Some(MonoReanchorEpoch {
                estimator_raw: vec![(10, pose_x(0.0)), (30, pose_x(2.0))],
                raw_start: 2,
                anchor: None,
            }),
        };
        let raw_only_pre_reset = PublishedPoses::from(vec![(1, pose_x(0.0)), (2, pose_x(1.0))]);
        assert_eq!(
            anchor_empty_suffix.reanchor(&raw_only_pre_reset, &stray_map),
            Err(ReplayAnchorError::Anchor(AnchorError::KeyframeNotAFrame {
                t_ns: 20
            }))
        );

        // Passing a shorter raw slice than `raw_start` returns a typed error instead of panicking.
        let anchor_after_reset = ReplayAnchor {
            mono_epoch: Some(MonoReanchorEpoch {
                estimator_raw: vec![(100, pose_x(0.0))],
                raw_start: 5,
                anchor: None,
            }),
        };
        let short_raw = PublishedPoses::from(vec![(1, pose_x(0.0)), (2, pose_x(1.0))]);
        assert_eq!(
            anchor_after_reset.reanchor(&short_raw, &stray_map),
            Err(ReplayAnchorError::RawSliceTooShort {
                expected_min: 5,
                actual: 2
            })
        );
    }
}
