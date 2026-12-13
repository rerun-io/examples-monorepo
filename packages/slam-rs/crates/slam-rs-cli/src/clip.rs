//! Load the dump_clip.py clip format before replay starts.

use slam_rs::calib::Calibration;
use std::path::Path;

/// The fields of `clip.json` the replay reads.
#[derive(Debug, serde::Deserialize, serde::Serialize)]
pub(super) struct Clip {
    pub(super) segment_id: String,
    pub(super) num_cameras: usize,
    pub(super) framesets: usize,
    pub(super) frame_t_ns: Vec<i64>,
    pub(super) resolution_wh: Vec<(usize, usize)>,
}

/// One gray8 raster of a PGM.
struct Raster {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

fn read_pgm(path: &Path) -> Result<Raster, String> {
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
    Ok(Raster {
        width,
        height,
        pixels,
    })
}

/// One sample of `imu.csv`.
use slam_rs::catalog::ImuRow;

pub(super) fn read_imu(path: &Path) -> Result<Vec<ImuRow>, String> {
    let text: String =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    text.lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            let value = |index: usize| -> Result<f64, String> {
                fields
                    .get(index)
                    .and_then(|field| field.parse().ok())
                    .ok_or_else(|| format!("imu.csv: bad line {line:?}"))
            };
            Ok(ImuRow {
                t_ns: fields[0]
                    .parse()
                    .map_err(|_| format!("imu.csv: bad line {line:?}"))?,
                gyro: [value(1)?, value(2)?, value(3)?],
                accel: [value(4)?, value(5)?, value(6)?],
            })
        })
        .collect()
}

/// Source of frameset pixels: preloaded in RAM or streamed on demand from a raw frames file.
pub(super) enum PixelSource {
    Memory(Vec<u8>),
    Stream {
        reader: Box<dyn std::io::Read>,
        bufs: [Vec<u8>; 2],
        loaded: [Option<usize>; 2],
        next_frame: usize,
        read_ns: u64,
    },
}

impl PixelSource {
    pub(super) fn read_s(&self) -> f64 {
        match self {
            Self::Memory(_) => 0.0,
            Self::Stream { read_ns, .. } => *read_ns as f64 / 1e9,
        }
    }

    /// Ensure `frame` (and optionally `frame + 1` for GPU lookahead) are loaded, then return slices.
    pub(super) fn pair(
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
            Self::Stream {
                reader,
                bufs,
                loaded,
                next_frame,
                read_ns,
            } => {
                let target_end = frame + usize::from(need_next);
                let started = std::time::Instant::now();
                while *next_frame <= target_end {
                    let f = *next_frame;
                    reader
                        .read_exact(&mut bufs[f % 2])
                        .map_err(|e| format!("stream frameset {f}: {e}"))?;
                    loaded[f % 2] = Some(f);
                    *next_frame += 1;
                }
                *read_ns += started.elapsed().as_nanos() as u64;
                let slot = |f: usize| -> Result<&[u8], String> {
                    (loaded[f % 2] == Some(f))
                        .then(|| bufs[f % 2].as_slice())
                        .ok_or_else(|| format!("stream buffer missed frameset {f}"))
                };
                Ok((
                    slot(frame)?,
                    need_next.then(|| slot(frame + 1)).transpose()?,
                ))
            }
        }
    }
}

/// Fully prepared inputs; neither loader does any work inside the replay clock.
pub(super) struct ReplayInput {
    pub(super) clip: Clip,
    pub(super) calibration: Calibration<f64>,
    pub(super) imu: Vec<ImuRow>,
    pub(super) pixels: PixelSource,
}

pub(super) fn load_clip(
    clip_dir: &Path,
    max_framesets: Option<usize>,
    frames: Option<&Path>,
    stream_frames: bool,
) -> Result<ReplayInput, String> {
    let mut clip: Clip = serde_json::from_str(
        &std::fs::read_to_string(clip_dir.join("clip.json")).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("clip.json: {error}"))?;
    let calibration: Calibration<f64> = Calibration::from_json_str(
        &std::fs::read_to_string(clip_dir.join("calib.json")).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("calib.json: {error:?}"))?;
    let imu: Vec<ImuRow> = read_imu(&clip_dir.join("imu.csv"))?;
    let framesets: usize = max_framesets.map_or(clip.framesets, |limit| limit.min(clip.framesets));
    clip.framesets = framesets;
    clip.frame_t_ns.truncate(framesets);

    // Every frame in one buffer, frameset-major then camera, before the clock starts.
    let sizes: Vec<usize> = clip
        .resolution_wh
        .iter()
        .map(|&(width, height)| width * height)
        .collect();
    if sizes.len() != clip.num_cameras {
        return Err(format!(
            "clip.json: {} resolutions for {} cameras",
            sizes.len(),
            clip.num_cameras
        ));
    }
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
            let mut reader: Box<dyn std::io::Read> =
                Box::new(std::io::BufReader::with_capacity(frameset_bytes * 2, raw));
            if stream_frames {
                PixelSource::Stream {
                    reader,
                    bufs: [vec![0u8; frameset_bytes], vec![0u8; frameset_bytes]],
                    loaded: [None, None],
                    next_frame: 0,
                    read_ns: 0,
                }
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
                    let raster: Raster =
                        read_pgm(&clip_dir.join(format!("frame_{frame:03}_cam{camera}.pgm")))?;
                    if (raster.width, raster.height) != clip.resolution_wh[camera] {
                        return Err(format!(
                            "frame {frame} cam {camera}: {}x{} is not the clip's resolution",
                            raster.width, raster.height
                        ));
                    }
                    buf[offset..offset + size].copy_from_slice(&raster.pixels);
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

/// Write `input` as a clip directory that [`load_clip`] (with `--frames <dir>/frames.u8`) and the iOS replay read:
/// `clip.json`, `calib.json`, `imu.csv` and the gray8 framesets in one raw `frames.u8`. `clip.json` is written last,
/// so its presence marks a complete clip.
pub(super) fn write_clip(input: &ReplayInput, dir: &Path) -> Result<(), String> {
    use std::fmt::Write as _;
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
        // `{:?}` keeps every bit of an f64, so the clip replays as the catalog does.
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
