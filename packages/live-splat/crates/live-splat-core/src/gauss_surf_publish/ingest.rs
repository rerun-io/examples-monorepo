use super::{
    CameraTag, DepthCodes, References, RenderCamera,
    grid::{TIME, UW, WIDE, decode_depth, decode_rgb},
};
use crate::{
    camera::FrameCamera,
    frame::{DepthObservation, FrameSplit, NormalObservation, PosedFrame},
    surface::capped_size,
};
use anyhow::{Context, Result, ensure};
use exoego_reader::{Segment, VideoCodec, decode_depth_video_luma, decode_video_rgb24};
use glam::{Mat3, UVec2, Vec3};
use image::RgbImage;
use rayon::prelude::*;
use rerun::{
    ComponentIdentifier as Id, Mesh3D,
    components::{
        Blob, Color, DepthMeter, IsKeyframe, Position3D, Vector3D, VideoCodec as Codec, VideoSample,
    },
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const PROMPT: &str = "world/rig_00/cam_00/pinhole/pred/promptda/depth";
const MESH: &str = "world/pred/promptda/mesh";
const MOGE: &str = "world/rig_00/cam_00/pinhole_moge/normals";

pub struct MeshSeed {
    pub vertices: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
}

pub struct TrainingData {
    pub frames: Vec<PosedFrame>,
    pub normals: Vec<RgbImage>,
    pub mesh: MeshSeed,
    pub refs: References,
    pub scene_scale_m: f32,
}

fn decode_normal_component(v: u8) -> f32 {
    if v == 128 {
        0.0
    } else {
        f32::from(v) / 255.0 * 2.0 - 1.0
    }
}

fn downscale_depth_codes(codes: &[u16], meter: f32, src: UVec2, dst: UVec2) -> Vec<f32> {
    if src == dst {
        return codes.iter().map(|&v| f32::from(v) / meter).collect();
    }
    let (sw, sh) = (src.x as usize, src.y as usize);
    let (dw, dh) = (dst.x as usize, dst.y as usize);
    let inv_meter = 1.0 / meter;
    let mut out = vec![0.0_f32; dw * dh];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut sum = 0u64;
            let mut count = 0u32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    let c = codes[row + sx];
                    if c > 0 {
                        sum += u64::from(c);
                        count += 1;
                    }
                }
            }
            if count > 0 {
                out[y * dw + x] = (sum as f32 / count as f32) * inv_meter;
            }
        }
    }
    out
}

fn decode_normal_observation(img: &RgbImage, max_dim: Option<u32>) -> NormalObservation {
    let src = UVec2::new(img.width(), img.height());
    let dst = capped_size(src, max_dim);
    let raw = img.as_raw();
    if src == dst {
        let normal_f32 = raw
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[x, y, z]| {
                [
                    decode_normal_component(x),
                    decode_normal_component(y),
                    decode_normal_component(z),
                ]
            })
            .collect();
        return NormalObservation {
            width: dst.x,
            height: dst.y,
            normal_f32,
        };
    }
    let (sw, sh) = (src.x as usize, src.y as usize);
    let (dw, dh) = (dst.x as usize, dst.y as usize);
    let mut normal_f32 = vec![[0.0_f32; 3]; dw * dh];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let (mut nx, mut ny, mut nz) = (0.0_f32, 0.0_f32, 0.0_f32);
            let mut count = 0u32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    let base = (row + sx) * 3;
                    let vx = decode_normal_component(raw[base]);
                    let vy = decode_normal_component(raw[base + 1]);
                    let vz = decode_normal_component(raw[base + 2]);
                    if vx * vx + vy * vy + vz * vz > 0.25 {
                        nx += vx;
                        ny += vy;
                        nz += vz;
                        count += 1;
                    }
                }
            }
            if count > 0 {
                let norm = (nx * nx + ny * ny + nz * nz).sqrt();
                if norm > 1e-6 {
                    normal_f32[y * dw + x] = [nx / norm, ny / norm, nz / norm];
                }
            }
        }
    }
    NormalObservation {
        width: dst.x,
        height: dst.y,
        normal_f32,
    }
}

pub fn scene_scale_from_cameras(cameras: &[RenderCamera]) -> f32 {
    if cameras.is_empty() {
        return 1.0;
    }
    let mut mean_pos = Vec3::ZERO;
    let mut mean_up = Vec3::ZERO;
    for c in cameras {
        let m = c.transform_matrix;
        mean_pos += Vec3::new(m[0][3], m[1][3], m[2][3]);
        // OpenGL camera-to-world column 1 is camera +Y (up), matching cache.py.
        mean_up += Vec3::new(m[0][1], m[1][1], m[2][1]);
    }
    mean_pos /= cameras.len() as f32;
    let up = if mean_up.length() > 1e-6 {
        mean_up.normalize()
    } else {
        Vec3::Z
    };
    let z = Vec3::Z;
    let v = up.cross(z);
    let c_dot = up.dot(z);
    let s2 = v.length_squared();
    let rot = if s2 > 1e-12 {
        let k = Mat3::from_cols(
            Vec3::new(0.0, v.z, -v.y),
            Vec3::new(-v.z, 0.0, v.x),
            Vec3::new(v.y, -v.x, 0.0),
        );
        Mat3::IDENTITY + k + (k * k) * ((1.0 - c_dot) / s2)
    } else if c_dot < 0.0 {
        Mat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0))
    } else {
        Mat3::IDENTITY
    };
    let mut max_abs = 0.0_f32;
    for c in cameras {
        let m = c.transform_matrix;
        let t = rot * (Vec3::new(m[0][3], m[1][3], m[2][3]) - mean_pos);
        max_abs = max_abs.max(t.x.abs()).max(t.y.abs()).max(t.z.abs());
    }
    if max_abs.is_finite() && max_abs > 0.0 {
        max_abs
    } else {
        1.0
    }
}

async fn mesh(seg: &mut Segment) -> Result<MeshSeed> {
    let mut vertices = vec![];
    let mut colors = vec![];
    let mut normals = vec![];
    let ids = seg.static_chunks(&[MESH.into()]);
    seg.fetch(&ids, |c| {
        for batch in c.iter_component::<Position3D>(Mesh3D::descriptor_vertex_positions().component)
        {
            vertices.extend(batch.as_slice().iter().map(|v| v.0.0));
        }
        for batch in c.iter_component::<Color>(Mesh3D::descriptor_vertex_colors().component) {
            colors.extend(batch.as_slice().iter().map(|v| {
                let [r, g, b, _] = v.to_array();
                [r, g, b]
            }));
        }
        for batch in c.iter_component::<Vector3D>(Mesh3D::descriptor_vertex_normals().component) {
            normals.extend(batch.as_slice().iter().map(|v| v.0.0));
        }
        Ok(())
    })
    .await?;
    ensure!(
        !vertices.is_empty() && vertices.len() == colors.len(),
        "missing or unaligned PromptDA mesh colors"
    );
    let normals = (normals.len() == vertices.len()).then_some(normals);
    Ok(MeshSeed {
        vertices,
        colors,
        normals,
    })
}

async fn blobs(
    seg: &mut Segment,
    path: &str,
    field: &'static str,
) -> Result<BTreeMap<i64, Vec<u8>>> {
    let id = Id::from_static_str(field);
    let ids = seg.temporal_ids_in(&[(path, id)], TIME, (i64::MIN, i64::MAX));
    let mut rows = BTreeMap::new();
    seg.fetch(&ids, |c| {
        for ((time, _), batch) in c
            .iter_component_indices(TIME.into(), id)
            .zip(c.iter_component::<Blob>(id))
        {
            let [blob] = batch.as_slice() else {
                anyhow::bail!("expected one {field} at {path}")
            };
            ensure!(
                rows.insert(time.as_i64(), blob.as_ref().to_vec()).is_none(),
                "duplicate {path} at {time:?}"
            );
        }
        Ok(())
    })
    .await?;
    Ok(rows)
}

struct Packets {
    codec: VideoCodec,
    meter: Option<f32>,
    times: Vec<i64>,
    data: Vec<Vec<u8>>,
    starts: Vec<usize>,
}

impl Packets {
    async fn read(seg: &mut Segment, path: &str, kind: &'static str) -> Result<Option<Self>> {
        let field = |name| Id::from_archetype_field(kind.into(), name);
        let sample = field("sample");
        let key = field("is_keyframe");
        let ids = seg.temporal_ids_in(&[(path, sample), (path, key)], TIME, (i64::MIN, i64::MAX));
        if ids.is_empty() {
            return Ok(None);
        }
        let mut packets = BTreeMap::new();
        let mut keys = HashSet::new();
        seg.fetch(&ids, |c| {
            for ((time, _), batch) in c
                .iter_component_indices(TIME.into(), sample)
                .zip(c.iter_component::<VideoSample>(sample))
            {
                let [pkt] = batch.as_slice() else {
                    anyhow::bail!("expected one video packet at {path}")
                };
                ensure!(
                    packets
                        .insert(time.as_i64(), pkt.0.as_ref().to_vec())
                        .is_none(),
                    "duplicate video packet at {time:?}"
                );
            }
            for ((time, _), batch) in c
                .iter_component_indices(TIME.into(), key)
                .zip(c.iter_component::<IsKeyframe>(key))
            {
                if batch.as_slice().first().is_some_and(|k| k.0.0) {
                    keys.insert(time.as_i64());
                }
            }
            Ok(())
        })
        .await?;
        let (mut codec, mut meter) = (None, None);
        let ids = seg.static_chunks(&[path.to_owned()]);
        seg.fetch(&ids, |c| {
            for batch in c.iter_component::<Codec>(field("codec")) {
                if let Some(v) = batch.as_slice().first() {
                    codec = Some(VideoCodec::from_rerun_codec(*v)?);
                }
            }
            for batch in c.iter_component::<DepthMeter>(field("meter")) {
                if let Some(v) = batch.as_slice().first() {
                    meter = Some(v.0.0);
                }
            }
            Ok(())
        })
        .await?;
        ensure!(!packets.is_empty(), "missing {path} samples");
        let (times, data): (Vec<_>, Vec<_>) = packets.into_iter().unzip();
        let mut starts = vec![0];
        starts.extend((1..times.len()).filter(|&i| keys.contains(&times[i])));
        starts.push(times.len());
        Ok(Some(Self {
            codec: codec.context("missing static codec")?,
            meter,
            times,
            data,
            starts,
        }))
    }

    fn decode_av1_rgb_ffmpeg(
        &self,
        w: u32,
        h: u32,
        wanted: Option<&HashSet<i64>>,
    ) -> Result<BTreeMap<i64, exoego_reader::video::RgbFrame>> {
        let keep = |t: &i64| wanted.is_none_or(|s| s.contains(t));
        let Some(last_idx) = self.times.iter().rposition(keep) else {
            return Ok(BTreeMap::new());
        };
        let mut wanted_times = Vec::new();
        let mut ivf = Vec::with_capacity(
            32 + (last_idx + 1) * 12 + self.data[..=last_idx].iter().map(Vec::len).sum::<usize>(),
        );
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0u16.to_le_bytes());
        ivf.extend_from_slice(&32u16.to_le_bytes());
        ivf.extend_from_slice(b"AV01");
        ivf.extend_from_slice(&(w as u16).to_le_bytes());
        ivf.extend_from_slice(&(h as u16).to_le_bytes());
        ivf.extend_from_slice(&60u32.to_le_bytes());
        ivf.extend_from_slice(&1u32.to_le_bytes());
        ivf.extend_from_slice(&((last_idx + 1) as u32).to_le_bytes());
        ivf.extend_from_slice(&0u32.to_le_bytes());
        for (i, (&t, pkt)) in self.times[..=last_idx]
            .iter()
            .zip(&self.data[..=last_idx])
            .enumerate()
        {
            let sel = keep(&t);
            if sel {
                wanted_times.push(t);
            }
            // Odd PTS marks selected frames; -copyts preserves parity through ffmpeg's select filter.
            let pts = (i as u64) * 2 + u64::from(sel);
            ivf.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
            ivf.extend_from_slice(&pts.to_le_bytes());
            ivf.extend_from_slice(pkt);
        }
        let frame_bytes = (w as usize) * (h as usize) * 3;
        for (decoder, extra_args) in [
            ("av1_cuvid", &[][..]),
            ("libdav1d", &["-threads", "16"][..]),
        ] {
            let mut cmd = Command::new("ffmpeg");
            cmd.args(["-hide_banner", "-loglevel", "error", "-c:v", decoder])
                .args(extra_args)
                .args([
                    "-f",
                    "ivf",
                    "-i",
                    "pipe:0",
                    "-copyts",
                    "-vf",
                    "select=mod(pts\\,2)",
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let Ok(mut child) = cmd.spawn() else {
                continue;
            };
            let mut stdin = child.stdin.take().context("missing ffmpeg stdin")?;
            let ivf_ref = &ivf;
            let mut stdout = child.stdout.take().context("missing ffmpeg stdout")?;
            let read_res = std::thread::scope(|scope| -> Result<Vec<Vec<u8>>> {
                let writer = scope.spawn(move || -> std::io::Result<()> {
                    let _ = stdin.write_all(ivf_ref);
                    let _ = stdin.flush();
                    drop(stdin);
                    Ok(())
                });
                let mut frames = Vec::with_capacity(wanted_times.len());
                let mut buf = vec![0u8; frame_bytes];
                loop {
                    let mut got = 0usize;
                    while got < frame_bytes {
                        let n = stdout.read(&mut buf[got..])?;
                        if n == 0 {
                            break;
                        }
                        got += n;
                    }
                    if got == 0 {
                        break;
                    }
                    ensure!(got == frame_bytes, "truncated ffmpeg rgb24 frame");
                    frames.push(buf.clone());
                }
                let _ = writer.join();
                Ok(frames)
            });
            let output = child.wait_with_output()?;
            if output.status.success()
                && let Ok(frames) = read_res
                && frames.len() == wanted_times.len()
            {
                return Ok(wanted_times
                    .into_iter()
                    .zip(frames)
                    .map(|(t, rgb)| {
                        (
                            t,
                            exoego_reader::video::RgbFrame {
                                width: w,
                                height: h,
                                rgb,
                            },
                        )
                    })
                    .collect());
            }
        }
        anyhow::bail!("ffmpeg fast AV1 RGB decode unavailable")
    }

    fn decode_av1_depth_ffmpeg(
        &self,
        wanted: Option<&HashSet<i64>>,
    ) -> Result<BTreeMap<i64, exoego_reader::video::DepthLumaFrame>> {
        let keep = |t: &i64| wanted.is_none_or(|s| s.contains(t));
        let Some(last_idx) = self.times.iter().rposition(keep) else {
            return Ok(BTreeMap::new());
        };
        let mut wanted_times = Vec::new();
        let mut ivf = Vec::with_capacity(
            32 + (last_idx + 1) * 12 + self.data[..=last_idx].iter().map(Vec::len).sum::<usize>(),
        );
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0u16.to_le_bytes());
        ivf.extend_from_slice(&32u16.to_le_bytes());
        ivf.extend_from_slice(b"AV01");
        ivf.extend_from_slice(&0u16.to_le_bytes());
        ivf.extend_from_slice(&0u16.to_le_bytes());
        ivf.extend_from_slice(&60u32.to_le_bytes());
        ivf.extend_from_slice(&1u32.to_le_bytes());
        ivf.extend_from_slice(&((last_idx + 1) as u32).to_le_bytes());
        ivf.extend_from_slice(&0u32.to_le_bytes());
        for (i, (&t, pkt)) in self.times[..=last_idx]
            .iter()
            .zip(&self.data[..=last_idx])
            .enumerate()
        {
            let sel = keep(&t);
            if sel {
                wanted_times.push(t);
            }
            let pts = (i as u64) * 2 + u64::from(sel);
            ivf.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
            ivf.extend_from_slice(&pts.to_le_bytes());
            ivf.extend_from_slice(pkt);
        }
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-c:v",
                "libdav1d",
                "-threads",
                "16",
                "-f",
                "ivf",
                "-i",
                "pipe:0",
                "-copyts",
                "-vf",
                "select=mod(pts\\,2),extractplanes=y",
                "-fps_mode",
                "passthrough",
                "-strict",
                "-1",
                "-f",
                "yuv4mpegpipe",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().context("missing ffmpeg stdin")?;
        let stdout = child.stdout.take().context("missing ffmpeg stdout")?;
        let ivf_ref = &ivf;
        let frames = std::thread::scope(
            |scope| -> Result<Vec<exoego_reader::video::DepthLumaFrame>> {
                let writer = scope.spawn(move || {
                    let _ = stdin.write_all(ivf_ref);
                    let _ = stdin.flush();
                    drop(stdin);
                });
                let mut reader = BufReader::new(stdout);
                let mut hdr = String::new();
                reader.read_line(&mut hdr)?;
                ensure!(hdr.starts_with("YUV4MPEG2 "), "invalid Y4M header");
                let mut width = 0u32;
                let mut height = 0u32;
                let mut bit_depth = 8u8;
                for tok in hdr.split_whitespace().skip(1) {
                    if let Some(v) = tok.strip_prefix('W') {
                        width = v.parse()?;
                    } else if let Some(v) = tok.strip_prefix('H') {
                        height = v.parse()?;
                    } else if let Some(v) = tok.strip_prefix('C') {
                        if v.contains("10") {
                            bit_depth = 10;
                        } else if v.contains("12") {
                            bit_depth = 12;
                        } else if v.contains("16") {
                            bit_depth = 16;
                        }
                    }
                }
                ensure!(width > 0 && height > 0, "missing Y4M dimensions");
                let px = (width as usize) * (height as usize);
                let plane_bytes = if bit_depth == 8 { px } else { px * 2 };
                let mut buf = vec![0u8; plane_bytes];
                let mut out = Vec::with_capacity(wanted_times.len());
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line)? == 0 {
                        break;
                    }
                    ensure!(line.starts_with("FRAME"), "unexpected Y4M marker");
                    reader.read_exact(&mut buf)?;
                    let codes = if bit_depth == 8 {
                        buf.iter().map(|&b| u16::from(b)).collect()
                    } else {
                        buf.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| u16::from_le_bytes(c))
                            .collect()
                    };
                    out.push(exoego_reader::video::DepthLumaFrame {
                        width,
                        height,
                        bit_depth,
                        codes,
                    });
                }
                let _ = writer.join();
                Ok(out)
            },
        )?;
        let output = child.wait_with_output()?;
        ensure!(
            output.status.success() && frames.len() == wanted_times.len(),
            "ffmpeg fast AV1 depth decode failed ({}/{})",
            frames.len(),
            wanted_times.len()
        );
        Ok(wanted_times.into_iter().zip(frames).collect())
    }

    fn decode<T: Send>(
        &self,
        wanted: Option<&HashSet<i64>>,
        decode: impl Fn(&[Vec<u8>]) -> Result<Vec<T>> + Sync,
    ) -> Result<BTreeMap<i64, T>> {
        // A sample depends on its preceding keyframe. Drop unselected rows within
        // each GOP before decoding another, especially for 60 Hz phone video.
        let groups = self
            .starts
            .par_windows(2)
            .map(|pair| -> Result<Vec<_>> {
                let times = &self.times[pair[0]..pair[1]];
                let keep = |t: &i64| wanted.is_none_or(|s| s.contains(t));
                let Some(last) = times.iter().rposition(keep) else {
                    return Ok(vec![]);
                };
                let frames = decode(&self.data[pair[0]..=pair[0] + last])?;
                ensure!(
                    frames.len() == last + 1,
                    "decoded frame count differs from packet count"
                );
                Ok(times
                    .iter()
                    .copied()
                    .zip(frames)
                    .filter(|(t, _)| keep(t))
                    .collect())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(groups.into_iter().flatten().collect())
    }
}

impl References {
    pub async fn load(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Ok(Self::default());
        }
        Self::read(&mut Segment::open_local(paths).await?, None).await
    }

    async fn read(seg: &mut Segment, wanted: Option<&HashSet<i64>>) -> Result<Self> {
        let mut wide = BTreeMap::new();
        if let Some(stream) = Packets::read(seg, PROMPT, "DepthVideoStream").await? {
            let meter = stream.meter.context("missing PromptDA meter")?;
            ensure!(meter.is_finite() && meter > 0., "invalid meter");
            // Training uses the last depth sample at or before the RGB packet.
            // Publication keeps the depth clock so MAE only sees exact joins.
            let samples = wanted.map(|times| {
                times
                    .iter()
                    .filter_map(|t| {
                        let end = stream.times.partition_point(|s| s <= t);
                        stream.times[..end].last().copied()
                    })
                    .collect::<HashSet<_>>()
            });
            let frames = stream.decode(samples.as_ref(), |packets| {
                decode_depth_video_luma(stream.codec, packets)
            })?;
            for (t, f) in frames {
                wide.insert(
                    t,
                    DepthCodes {
                        w: f.width,
                        h: f.height,
                        codes: f.codes,
                        meter,
                    },
                );
            }
        }
        Ok(Self {
            wide,
            uw_depth: blobs(seg, &format!("{UW}/depth"), "EncodedDepthImage:blob").await?,
            uw_rgb: blobs(seg, &format!("{UW}/rgb"), "EncodedImage:blob").await?,
            uw_normals: blobs(seg, &format!("{UW}/normals"), "EncodedImage:blob").await?,
        })
    }
}

pub async fn load_bundle(paths: &[PathBuf], bundle: &Path) -> Result<TrainingData> {
    load_bundle_with_options(paths, bundle, None, true).await
}

pub async fn load_bundle_for_training(
    paths: &[PathBuf],
    bundle: &Path,
    surface_max_dim: Option<u32>,
) -> Result<TrainingData> {
    load_bundle_with_options(paths, bundle, surface_max_dim, false).await
}

async fn load_bundle_with_options(
    paths: &[PathBuf],
    bundle: &Path,
    surface_max_dim: Option<u32>,
    keep_raw_normals: bool,
) -> Result<TrainingData> {
    #[derive(Deserialize)]
    struct Frame {
        #[serde(flatten)]
        camera: RenderCamera,
        holdout: bool,
    }
    #[derive(Deserialize)]
    struct Manifest {
        frames: Vec<Frame>,
    }
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read(bundle.join("transforms.json"))?)?;
    let mut holdout = HashSet::new();
    let mut cameras = vec![];
    for f in manifest.frames {
        let c = f.camera;
        if f.holdout {
            holdout.insert(c.stem.clone());
        }
        cameras.push(c);
    }
    load_posed_frames_inner(paths, &cameras, &holdout, surface_max_dim, keep_raw_normals).await
}

pub async fn load_posed_frames(
    paths: &[PathBuf],
    cameras: &[RenderCamera],
    holdout: &HashSet<String>,
) -> Result<TrainingData> {
    load_posed_frames_inner(paths, cameras, holdout, None, true).await
}

async fn load_posed_frames_inner(
    paths: &[PathBuf],
    cameras: &[RenderCamera],
    holdout: &HashSet<String>,
    surface_max_dim: Option<u32>,
    keep_raw_normals: bool,
) -> Result<TrainingData> {
    ensure!(
        !paths.is_empty() && !cameras.is_empty(),
        "empty training input"
    );
    let t0 = std::time::Instant::now();
    let scene_scale_m = scene_scale_from_cameras(cameras);
    let mut seg = Segment::open_local(paths).await?;
    let t_open = t0.elapsed().as_secs_f64();
    let mesh = mesh(&mut seg).await?;
    let wide: HashSet<_> = cameras
        .iter()
        .filter(|c| c.camera == CameraTag::Wide)
        .map(|c| c.timestamp_ns)
        .collect();
    let prompt_stream = Packets::read(&mut seg, PROMPT, "DepthVideoStream").await?;
    let wide_stream = if let Some(c) = cameras.iter().find(|c| c.camera == CameraTag::Wide) {
        Some((
            c.w,
            c.h,
            Packets::read(&mut seg, &format!("{WIDE}/video"), "VideoStream")
                .await?
                .context("missing wide video")?,
        ))
    } else {
        None
    };
    let uw_depth = blobs(&mut seg, &format!("{UW}/depth"), "EncodedDepthImage:blob").await?;
    let uw_rgb = blobs(&mut seg, &format!("{UW}/rgb"), "EncodedImage:blob").await?;
    let uw_normals = blobs(&mut seg, &format!("{UW}/normals"), "EncodedImage:blob").await?;
    let moge = blobs(&mut seg, MOGE, "EncodedImage:blob").await?;
    let t_read = t0.elapsed().as_secs_f64();

    // Decode PromptDA depth AV1 and wide RGB AV1 concurrently across the thread pool.
    let (wide_depth_res, wide_rgb_res) = rayon::join(
        || -> Result<BTreeMap<i64, DepthCodes>> {
            let mut wide_map = BTreeMap::new();
            if let Some(stream) = &prompt_stream {
                let meter = stream.meter.context("missing PromptDA meter")?;
                ensure!(meter.is_finite() && meter > 0., "invalid meter");
                // Decode every PromptDA sample so `refs.wide` covers all 651 full-grid
                // publication timestamps, not only the chosen-frame subset.
                let frames = if stream.codec == VideoCodec::Av1 {
                    stream.decode_av1_depth_ffmpeg(None).or_else(|_| {
                        stream.decode(None, |packets| {
                            decode_depth_video_luma(stream.codec, packets)
                        })
                    })?
                } else {
                    stream.decode(None, |packets| {
                        decode_depth_video_luma(stream.codec, packets)
                    })?
                };
                for (t, f) in frames {
                    wide_map.insert(
                        t,
                        DepthCodes {
                            w: f.width,
                            h: f.height,
                            codes: f.codes,
                            meter,
                        },
                    );
                }
            }
            Ok(wide_map)
        },
        || -> Result<BTreeMap<i64, _>> {
            if let Some((w, h, stream)) = &wide_stream {
                if stream.codec == VideoCodec::Av1 {
                    stream
                        .decode_av1_rgb_ffmpeg(*w, *h, Some(&wide))
                        .or_else(|_| {
                            stream.decode(Some(&wide), |packets| {
                                decode_video_rgb24(stream.codec, *w, *h, packets)
                            })
                        })
                } else {
                    stream.decode(Some(&wide), |packets| {
                        decode_video_rgb24(stream.codec, *w, *h, packets)
                    })
                }
            } else {
                Ok(BTreeMap::new())
            }
        },
    );
    let refs = References {
        wide: wide_depth_res?,
        uw_depth,
        uw_rgb,
        uw_normals,
    };
    let mut rgb = wide_rgb_res?;
    let t_video = t0.elapsed().as_secs_f64();

    let rows = cameras
        .iter()
        .map(|c| {
            let t = c.timestamp_ns;
            (
                c,
                if c.camera == CameraTag::Wide {
                    rgb.remove(&t)
                        .zip(refs.wide.range(..=t).next_back().map(|(_, d)| d))
                } else {
                    None
                },
            )
        })
        .collect::<Vec<_>>();
    let decoded = rows
        .into_par_iter()
        .enumerate()
        .map(|(i, (c, video))| -> Result<_> {
            let t = c.timestamp_ns;
            let split = if holdout.contains(&c.stem) {
                FrameSplit::Holdout
            } else {
                FrameSplit::Train
            };
            let camera = FrameCamera::pinhole(c.w, c.h, c.fl_x, c.fl_y, c.cx, c.cy)?;
            let pose = c.rdf();
            if split == FrameSplit::Holdout && !keep_raw_normals {
                let rgb_bytes = match c.camera {
                    CameraTag::Wide => {
                        let (color, _) = video.with_context(|| format!("missing RGB at {t}"))?;
                        ensure!(
                            (color.width, color.height) == (c.w, c.h),
                            "wide video resolution mismatch"
                        );
                        color.rgb
                    }
                    CameraTag::Uw => {
                        decode_rgb(refs.uw_rgb.get(&t).context("missing uw RGB")?, c.w, c.h)?
                    }
                };
                let frame = PosedFrame {
                    frame_id: i.try_into()?,
                    seq_index: i,
                    timestamp_ns: t,
                    split,
                    rgb: rgb_bytes,
                    camera,
                    source_camera: None,
                    position: pose.position,
                    rotation: pose.rotation,
                    depth: None,
                    normal: None,
                    sparse_points: None,
                    pose_source: c.stem.clone(),
                };
                return Ok((frame, None));
            }
            let uw_depth_decoded;
            let (rgb_bytes, depth, normals_blob) = match c.camera {
                CameraTag::Wide => {
                    let (color, d) = video.with_context(|| format!("missing RGB/depth at {t}"))?;
                    ensure!(
                        (color.width, color.height) == (c.w, c.h),
                        "wide video resolution mismatch"
                    );
                    (color.rgb, d, moge.range(..=t).next_back().map(|(_, b)| b))
                }
                CameraTag::Uw => {
                    uw_depth_decoded =
                        decode_depth(refs.uw_depth.get(&t).context("missing uw depth")?)?;
                    (
                        decode_rgb(refs.uw_rgb.get(&t).context("missing uw RGB")?, c.w, c.h)?,
                        &uw_depth_decoded,
                        refs.uw_normals.get(&t),
                    )
                }
            };
            ensure!(
                (depth.w, depth.h) == (c.w, c.h),
                "training depth resolution mismatch"
            );
            let normals_img =
                image::load_from_memory(normals_blob.context("missing normals")?)?.into_rgb8();
            ensure!(
                c.camera == CameraTag::Wide || normals_img.dimensions() == (c.w, c.h),
                "unaligned uw normals"
            );
            let depth_src = UVec2::new(depth.w, depth.h);
            let depth_dst = capped_size(depth_src, surface_max_dim);
            let sx = f64::from(depth_dst.x) / f64::from(c.w);
            let sy = f64::from(depth_dst.y) / f64::from(c.h);
            let depth_camera = FrameCamera::pinhole(
                depth_dst.x,
                depth_dst.y,
                c.fl_x * sx,
                c.fl_y * sy,
                c.cx * sx,
                c.cy * sy,
            )?;
            let depth_m = downscale_depth_codes(&depth.codes, depth.meter, depth_src, depth_dst);
            let normal_obs = decode_normal_observation(&normals_img, surface_max_dim);
            let frame = PosedFrame {
                frame_id: i.try_into()?,
                seq_index: i,
                timestamp_ns: t,
                split,
                rgb: rgb_bytes,
                camera,
                source_camera: None,
                position: pose.position,
                rotation: pose.rotation,
                depth: Some(DepthObservation {
                    depth_m,
                    camera: depth_camera,
                    rgb_t_depth: glam::Mat4::IDENTITY,
                    confidence: None,
                    min_confidence: 0,
                    min_depth_m: 0.01,
                    max_depth_m: 65.535,
                }),
                normal: Some(normal_obs),
                sparse_points: None,
                pose_source: c.stem.clone(),
            };
            Ok((frame, keep_raw_normals.then_some(normals_img)))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut frames = Vec::with_capacity(decoded.len());
    let mut normals = Vec::with_capacity(if keep_raw_normals { decoded.len() } else { 0 });
    for (frame, raw_normal) in decoded {
        frames.push(frame);
        if let Some(img) = raw_normal {
            normals.push(img);
        }
    }
    let t_png = t0.elapsed().as_secs_f64();
    eprintln!(
        "ingest breakdown: open={t_open:.2}s read={:.2}s av1={:.2}s png={:.2}s total={t_png:.2}s",
        t_read - t_open,
        t_video - t_read,
        t_png - t_video,
    );
    Ok(TrainingData {
        frames,
        normals,
        mesh,
        refs,
        scene_scale_m,
    })
}
