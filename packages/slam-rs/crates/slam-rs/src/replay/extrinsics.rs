//! CSV reader for per-frameset camera-to-IMU extrinsics (`T_i_c`) on articulated rigs.

use super::read_text;
use crate::lie::Se3;
use std::collections::HashMap;
use std::path::Path;

/// Parse per-frameset camera-to-IMU extrinsics from CSV:
/// `#t_ns,cam_idx,px,py,pz,qx,qy,qz,qw` (one row per `(frame_t_ns, cam_idx)`).
pub fn read_frame_extrinsics(
    path: &Path,
    frame_t_ns: &[i64],
    num_cameras: usize,
) -> Result<Vec<Vec<Se3<f64>>>, String> {
    fn line_err(path: &Path, line_no: usize, msg: impl std::fmt::Display) -> String {
        format!("{}:{}: {msg}", path.display(), line_no + 1)
    }

    let text = read_text(path)?;
    let mut by_t: HashMap<i64, Vec<Option<Se3<f64>>>> = HashMap::with_capacity(frame_t_ns.len());
    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() != 9 {
            return Err(line_err(path, line_no, "expected 9 fields"));
        }
        let t_ns: i64 = fields[0]
            .parse()
            .map_err(|_| line_err(path, line_no, "bad t_ns"))?;
        let cam: usize = fields[1]
            .parse()
            .map_err(|_| line_err(path, line_no, "bad cam_idx"))?;
        if cam >= num_cameras {
            return Err(line_err(
                path,
                line_no,
                format_args!("cam_idx {cam} >= {num_cameras}"),
            ));
        }
        let mut v = [0.0f64; 7];
        for (dst, s) in v.iter_mut().zip(&fields[2..9]) {
            *dst = s
                .parse()
                .map_err(|_| line_err(path, line_no, format_args!("bad float {s:?}")))?;
        }
        let pose = crate::pose_from_xyzw(&v)
            .ok_or_else(|| line_err(path, line_no, "invalid quaternion"))?;
        by_t.entry(t_ns).or_insert_with(|| vec![None; num_cameras])[cam] = Some(pose);
    }
    let mut out = Vec::with_capacity(frame_t_ns.len());
    for (frame, &t_ns) in frame_t_ns.iter().enumerate() {
        let cams = by_t
            .remove(&t_ns)
            .ok_or_else(|| format!("{}: missing frame {frame} (t_ns={t_ns})", path.display()))?;
        let row: Vec<Se3<f64>> = cams
            .into_iter()
            .enumerate()
            .map(|(cam, p)| {
                p.ok_or_else(|| {
                    format!(
                        "{}: missing cam {cam} for frame {frame} (t_ns={t_ns})",
                        path.display()
                    )
                })
            })
            .collect::<Result<_, _>>()?;
        out.push(row);
    }
    Ok(out)
}
