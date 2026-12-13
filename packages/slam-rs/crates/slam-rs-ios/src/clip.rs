//! The clip directory the CLI replays (`clip.json`, `calib.json`, `imu.csv`, `frames.u8`), read on the device.

use slam_rs::catalog_timing::ImuRow;
use std::path::Path;

/// The fields of `clip.json` the replay reads (the CLI's `clip::Clip`).
#[derive(Debug, Clone, serde::Deserialize)]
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
}

/// `imu.csv`: `t_ns,gyro_xyz,accel_xyz` per line, `#` comments. Twin of the CLI's `clip::read_imu` (a bin crate,
/// so not importable); merge the two when the CLI grows a library.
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

pub fn read_text(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

pub fn read_clip(dir: &Path) -> Result<Clip, String> {
    let clip: Clip = serde_json::from_str(&read_text(&dir.join("clip.json"))?)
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
    Ok(clip)
}

/// Framesets from any byte source, in order, with the next one read ahead when the GPU lookahead asks for it.
/// Holds at most two framesets: a 55 s clip at 480x640 is 1 GB, too much to load on an iPad.
pub struct FrameReader<R> {
    source: R,
    bytes: usize,
    current: Vec<u8>,
    next: Option<Vec<u8>>,
    /// Index of `current`, `None` before the first read.
    index: Option<usize>,
    read_s: f64,
}

impl<R: std::io::Read> FrameReader<R> {
    pub fn new(source: R, frameset_bytes: usize) -> Self {
        Self {
            source,
            bytes: frameset_bytes,
            current: vec![0; frameset_bytes],
            next: None,
            index: None,
            read_s: 0.0,
        }
    }

    fn read_one(&mut self) -> Result<Vec<u8>, String> {
        let started = std::time::Instant::now();
        let mut buffer = vec![0; self.bytes];
        self.source
            .read_exact(&mut buffer)
            .map_err(|error| format!("frames: {error}"))?;
        self.read_s += started.elapsed().as_secs_f64();
        Ok(buffer)
    }

    /// Frameset `frame` and, with `want_next`, frameset `frame + 1`. Frames are visited in order; skipping ahead
    /// reads and discards the frames in between (paced replay may drop late frames).
    pub fn pair(
        &mut self,
        frame: usize,
        want_next: bool,
    ) -> Result<(&[u8], Option<&[u8]>), String> {
        while self.index.is_none_or(|i| i < frame) {
            self.current = match self.next.take() {
                Some(buffer) => buffer,
                None => self.read_one()?,
            };
            self.index = Some(self.index.map_or(0, |i| i + 1));
        }
        if self.index != Some(frame) {
            return Err(format!(
                "frames: frameset {frame} asked after {:?}",
                self.index
            ));
        }
        if want_next && self.next.is_none() {
            self.next = Some(self.read_one()?);
        }
        Ok((
            &self.current,
            if want_next {
                self.next.as_deref()
            } else {
                None
            },
        ))
    }

    /// Seconds spent reading, which the summary subtracts from the wall time as the CLI does.
    pub fn read_s(&self) -> f64 {
        self.read_s
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn imu_lines_parse_and_comments_are_skipped() {
        let rows =
            parse_imu("#t_ns,gx,gy,gz,ax,ay,az\n10,0.1,0.2,0.3,1,2,9.8\n\n20,0,0,0,0,0,9.81\n")
                .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].t_ns, 10);
        assert_eq!(rows[0].gyro, [0.1, 0.2, 0.3]);
        assert_eq!(rows[1].accel, [0.0, 0.0, 9.81]);
    }

    #[test]
    fn a_short_imu_line_is_an_error() {
        assert!(parse_imu("10,0.1,0.2\n").is_err());
    }

    #[test]
    fn frames_come_in_order_with_lookahead_and_skips() {
        let data: Vec<u8> = (0u8..5).flat_map(|i| [i, i]).collect();
        let mut reader = FrameReader::new(data.as_slice(), 2);
        let (cur, next) = reader.pair(0, true).unwrap();
        assert_eq!((cur, next), (&[0u8, 0][..], Some(&[1u8, 1][..])));
        let (cur, next) = reader.pair(1, false).unwrap();
        assert_eq!((cur, next), (&[1u8, 1][..], None));
        let (cur, _) = reader.pair(3, false).unwrap();
        assert_eq!(cur, &[3u8, 3][..]);
        assert!(reader.pair(2, false).is_err());
        assert!(reader.pair(5, false).is_err());
    }
}
