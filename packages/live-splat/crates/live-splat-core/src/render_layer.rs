//! Offline "splat render" layer: the live map, rendered from every logged camera pose, as AV1 video.
//!
//! Reads the `SogSplats3D` snapshots and the camera poses a `live` run wrote to its `.rrd`, decodes each snapshot with
//! `gsplat-core`, renders RGB (and alpha-weighted mean depth) with Brush at each frame's own camera model, encodes
//! both with ffmpeg (SVT-AV1, low delay, so one temporal unit per frame) and logs them as a `VideoStream` and a
//! `DepthVideoStream` under the camera's pinhole, with the run's recording id, so the layer stacks onto the run's
//! `.rrd`. It runs after training and never touches the training loop.

use crate::{camera::FrameCamera, frame::PosedFrame};
use anyhow::{Context, Result, bail, ensure};
use brush_render::{
    TextureMode,
    gaussian_splats::{SplatRenderMode, Splats},
    render_splats,
    shaders::SH_C0,
};
use burn::tensor::s;
use exoego_reader::Segment;
use glam::{Quat, Vec3, uvec2};
use rerun::{
    ComponentDescriptor, ComponentIdentifier, RecordingStream, SerializedComponentBatch,
    TimelineName,
};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

pub const MAP_ENTITY: &str = "/world/runs/live_splat/splats";
pub const CAM_ENTITY: &str = "/world/rig_00/cam_00";
const TIMELINE: &str = "video_time";
const SOG_FIELDS: [&str; 8] = [
    "meta",
    "means_l",
    "means_u",
    "quats",
    "scales",
    "sh0",
    "shN_centroids",
    "shN_labels",
];
const DEPTH_ARCHETYPE: &str = "rerun.archetypes.DepthVideoStream";

/// What to render and where to write it.
#[derive(Debug, Clone)]
pub struct RenderLayerOptions {
    /// The `.rrd` a `live` run wrote (`--out-rrd`): `SogSplats3D` snapshots and camera poses on `video_time`.
    pub splat_rrd: PathBuf,
    /// The layer `.rrd` to write.
    pub out_rrd: PathBuf,
    /// Entity of the RGB render (`VideoStream`).
    pub rgb_entity: String,
    /// Entity of the depth render (`DepthVideoStream`); `None` skips depth.
    pub depth_entity: Option<String>,
    /// Depth codes per metre (10-bit codes, so `1023 / meter` m is the farthest depth).
    pub depth_meter: f32,
    /// Colormap range of the depth render, in metres.
    pub depth_range_m: f32,
    /// ffmpeg binary with libsvtav1.
    pub ffmpeg: String,
    /// SVT-AV1 CRF (lower = better).
    pub crf: u32,
    /// Keyframe interval in frames.
    pub keyint: u32,
    /// Recording id of the layer; `None` reuses the splat `.rrd`'s, so the two stack in one recording.
    pub recording_id: Option<String>,
}

/// What a run of [`render_layer`] produced.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RenderLayerStats {
    pub frames: usize,
    pub snapshots: usize,
    pub skipped_before_first_snapshot: usize,
    pub width: u32,
    pub height: u32,
    pub rgb_bytes: usize,
    pub depth_bytes: usize,
    pub render_s: f64,
}

type Planes = BTreeMap<&'static str, Vec<u8>>;

fn comp(field: &str) -> ComponentIdentifier {
    ComponentIdentifier::from_archetype_field("SogSplats3D".into(), field)
}

/// `video_time -> SOG planes` of every snapshot in the run's `.rrd` (`meta` stored as UTF-8 bytes).
async fn load_snapshots(seg: &mut Segment) -> Result<BTreeMap<i64, Planes>> {
    let tl = TimelineName::from(TIMELINE);
    let mut out: BTreeMap<i64, Planes> = BTreeMap::new();
    for field in SOG_FIELDS {
        let c = comp(field);
        let ids = seg.temporal_ids_in(&[(MAP_ENTITY, c)], TIMELINE, (i64::MIN, i64::MAX));
        seg.fetch(&ids, |chunk| {
            let times: Vec<i64> = chunk
                .iter_component_indices(tl, c)
                .map(|(t, _)| t.as_i64())
                .collect();
            if field == "meta" {
                for (t, v) in times.iter().zip(chunk.iter_slices::<String>(c)) {
                    if let Some(s) = v.first() {
                        out.entry(*t)
                            .or_default()
                            .insert(field, s.as_bytes().to_vec());
                    }
                }
            } else {
                for (t, v) in times.iter().zip(chunk.iter_slices::<u8>(c)) {
                    out.entry(*t).or_default().insert(field, v.to_vec());
                }
            }
            Ok(())
        })
        .await?;
    }
    out.retain(|_, p| {
        ["meta", "means_l", "means_u", "quats", "scales", "sh0"]
            .iter()
            .all(|k| p.contains_key(k))
    });
    Ok(out)
}

/// `video_time -> (position, rotation)` of the camera as the run logged it (after any pose revision).
async fn load_poses(seg: &mut Segment) -> Result<BTreeMap<i64, (Vec3, Quat)>> {
    let tl = TimelineName::from(TIMELINE);
    let (tc, qc) = (
        ComponentIdentifier::from_static_str("Transform3D:translation"),
        ComponentIdentifier::from_static_str("Transform3D:quaternion"),
    );
    let mut t_map = BTreeMap::new();
    let mut q_map = BTreeMap::new();
    for (c, is_t) in [(tc, true), (qc, false)] {
        let ids = seg.temporal_ids_in(&[(CAM_ENTITY, c)], TIMELINE, (i64::MIN, i64::MAX));
        seg.fetch(&ids, |chunk| {
            let times: Vec<i64> = chunk
                .iter_component_indices(tl, c)
                .map(|(t, _)| t.as_i64())
                .collect();
            if is_t {
                for (t, v) in times.iter().zip(chunk.iter_slices::<[f32; 3]>(c)) {
                    if let Some(p) = v.first() {
                        t_map.insert(*t, Vec3::from_array(*p));
                    }
                }
            } else {
                for (t, v) in times.iter().zip(chunk.iter_slices::<[f32; 4]>(c)) {
                    if let Some(q) = v.first() {
                        q_map.insert(*t, Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize());
                    }
                }
            }
            Ok(())
        })
        .await?;
    }
    Ok(t_map
        .into_iter()
        .filter_map(|(t, p)| q_map.get(&t).map(|q| (t, (p, *q))))
        .collect())
}

fn decode_snapshot(planes: &Planes, device: &burn::tensor::Device) -> Result<Splats> {
    let meta = std::str::from_utf8(&planes["meta"])?;
    let webp = gsplat_core::sog::SogWebp {
        means_l: &planes["means_l"],
        means_u: &planes["means_u"],
        quats: &planes["quats"],
        scales: &planes["scales"],
        sh0: &planes["sh0"],
        sh_centroids: planes.get("shN_centroids").map(Vec::as_slice),
        sh_labels: planes.get("shN_labels").map(Vec::as_slice),
    };
    let g = gsplat_core::sog::decode(meta, &webp)
        .map_err(|e| anyhow::anyhow!("decode SOG snapshot: {e:?}"))?;
    let n = g.raw_opacities.len();
    ensure!(n > 0, "empty SOG snapshot");
    let (mut pos, mut rot, mut scale) = (
        Vec::with_capacity(3 * n),
        Vec::with_capacity(4 * n),
        Vec::with_capacity(3 * n),
    );
    for t in &g.transforms {
        pos.extend_from_slice(&t[0..3]);
        rot.extend_from_slice(&t[3..7]);
        scale.extend_from_slice(&t[7..10]);
    }
    let coeffs: Vec<f32> = g.sh_coefficients.iter().flatten().copied().collect();
    Ok(Splats::from_raw(
        pos,
        rot,
        scale,
        coeffs,
        g.raw_opacities,
        SplatRenderMode::Default,
        device,
    ))
}

/// Far end (m) of the linear depth colour: a splat at `z` m gets colour `z / DEPTH_COLOR_MAX_M` through the DC term.
const DEPTH_COLOR_MAX_M: f32 = 50.0;

/// The same splats, coloured by their camera depth through the DC term (as the trainer's depth loss does, but linear in
/// depth): the render divided by alpha is the alpha-weighted mean depth. Inverse depth, which the loss uses, lets
/// near, faint floaters pull the whole pixel toward the camera; linear depth weighs them by their opacity only.
async fn depth_splats(splats: &Splats, cam_pos: Vec3, cam_fwd: Vec3) -> Result<Splats> {
    let device = splats.device();
    let tr = splats
        .transforms
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    let n = tr.len() / 10;
    let mut pos = Vec::with_capacity(3 * n);
    let mut rot = Vec::with_capacity(4 * n);
    let mut scale = Vec::with_capacity(3 * n);
    let mut dc = Vec::with_capacity(3 * n);
    for t in tr.as_chunks::<10>().0 {
        let m = Vec3::new(t[0], t[1], t[2]);
        let z = (m - cam_pos).dot(cam_fwd).clamp(0.0, DEPTH_COLOR_MAX_M);
        let v = (z / DEPTH_COLOR_MAX_M - 0.5) / SH_C0;
        pos.extend_from_slice(&t[0..3]);
        rot.extend_from_slice(&t[3..7]);
        scale.extend_from_slice(&t[7..10]);
        dc.extend_from_slice(&[v, v, v]);
    }
    let opac = splats
        .raw_opacities
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()?;
    Ok(Splats::from_raw(
        pos,
        rot,
        scale,
        dc,
        opac,
        SplatRenderMode::Default,
        &device,
    ))
}

/// ffmpeg reading raw frames on stdin and writing an AV1 low-overhead OBU stream on stdout.
struct Av1Encoder {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    reader: Option<std::thread::JoinHandle<std::io::Result<Vec<u8>>>>,
}

impl Av1Encoder {
    fn new(ffmpeg: &str, pix_fmt: &str, w: u32, h: u32, crf: u32, keyint: u32) -> Result<Self> {
        let mut child = Command::new(ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                pix_fmt,
                "-s",
                &format!("{w}x{h}"),
                "-r",
                "30",
                "-i",
                "-",
            ])
            .args([
                "-c:v",
                "libsvtav1",
                "-preset",
                "8",
                "-crf",
                &crf.to_string(),
                "-g",
                &keyint.to_string(),
            ])
            .args(["-svtav1-params", "pred-struct=1", "-f", "obu", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("start {ffmpeg} (libsvtav1)"))?;
        let mut stdout = child.stdout.take().context("ffmpeg stdout")?;
        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            stdout.read_to_end(&mut buf).map(|_| buf)
        });
        Ok(Self {
            stdin: child.stdin.take(),
            child,
            reader: Some(reader),
        })
    }

    fn push(&mut self, frame: &[u8]) -> Result<()> {
        self.stdin
            .as_mut()
            .context("encoder closed")?
            .write_all(frame)
            .context("write frame to ffmpeg")
    }

    /// Close stdin, wait, and split the stream into one temporal unit per frame.
    fn finish(mut self) -> Result<Vec<Vec<u8>>> {
        drop(self.stdin.take());
        let bytes = self
            .reader
            .take()
            .context("reader")?
            .join()
            .map_err(|_| anyhow::anyhow!("ffmpeg reader panicked"))??;
        let status = self.child.wait()?;
        ensure!(status.success(), "ffmpeg exited with {status}");
        split_temporal_units(&bytes)
    }
}

fn leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut v = 0usize;
    for (i, b) in data.iter().take(8).enumerate() {
        v |= ((b & 0x7f) as usize) << (7 * i);
        if b & 0x80 == 0 {
            return Some((v, i + 1));
        }
    }
    None
}

/// Split a low-overhead AV1 OBU stream at temporal delimiters. A temporal unit holding a key frame without its own
/// sequence header gets the stream's sequence header prepended, so every keyframe sample decodes on its own (seeking).
pub fn split_temporal_units(bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut units: Vec<Vec<u8>> = Vec::new();
    let mut seq_header: Option<Vec<u8>> = None;
    let mut cur: Vec<u8> = Vec::new();
    let (mut has_seq, mut is_key) = (false, false);
    let mut pos = 0;
    let flush = |cur: &mut Vec<u8>,
                 has_seq: bool,
                 is_key: bool,
                 seq: &Option<Vec<u8>>,
                 units: &mut Vec<Vec<u8>>| {
        if cur.is_empty() {
            return;
        }
        if is_key
            && !has_seq
            && let Some(sh) = seq
        {
            // Insert after the temporal delimiter (2 bytes: header + zero size).
            let mut u = cur[..2].to_vec();
            u.extend_from_slice(sh);
            u.extend_from_slice(&cur[2..]);
            units.push(u);
        } else {
            units.push(std::mem::take(cur));
        }
        cur.clear();
    };
    while pos < bytes.len() {
        let header = bytes[pos];
        let obu_type = (header >> 3) & 0x0f;
        let has_ext = header & 0x04 != 0;
        let has_size = header & 0x02 != 0;
        ensure!(has_size, "AV1 OBU without a size field");
        let hdr_len = 1 + usize::from(has_ext);
        let (size, n) = leb128(&bytes[pos + hdr_len..]).context("bad OBU size")?;
        let end = pos + hdr_len + n + size;
        ensure!(end <= bytes.len(), "truncated OBU");
        let payload = &bytes[pos + hdr_len + n..end];
        match obu_type {
            2 => {
                flush(&mut cur, has_seq, is_key, &seq_header, &mut units);
                has_seq = false;
                is_key = false;
            }
            1 => {
                has_seq = true;
                seq_header = Some(bytes[pos..end].to_vec());
            }
            3 | 6 => {
                // Frame header / frame: show_existing_frame (1 bit), then frame_type (2 bits; 0 = KEY_FRAME).
                if let Some(b) = payload.first()
                    && b & 0x80 == 0
                    && (b >> 5) & 0x03 == 0
                {
                    is_key = true;
                }
            }
            _ => {}
        }
        cur.extend_from_slice(&bytes[pos..end]);
        pos = end;
    }
    flush(&mut cur, has_seq, is_key, &seq_header, &mut units);
    Ok(units)
}

/// A `DepthVideoStream` field with its component type: the depth visualizer matches its required `codec` by type.
fn depth_field(field: &str, component_type: rerun::ComponentType) -> ComponentDescriptor {
    ComponentDescriptor::partial(ComponentIdentifier::from_archetype_field(
        DEPTH_ARCHETYPE.into(),
        field,
    ))
    .with_archetype(DEPTH_ARCHETYPE.into())
    .with_component_type(component_type)
}

fn log_depth_static(
    rec: &RecordingStream,
    entity: &str,
    meter: f32,
    range_codes: f64,
) -> Result<()> {
    use rerun::{Component as _, ComponentBatch as _, components};
    let batches = vec![
        SerializedComponentBatch::new(
            [components::VideoCodec::AV1].to_arrow()?,
            depth_field("codec", components::VideoCodec::name()),
        ),
        SerializedComponentBatch::new(
            [components::DepthMeter::from(meter)].to_arrow()?,
            depth_field("meter", components::DepthMeter::name()),
        ),
        SerializedComponentBatch::new(
            [components::ValueRange::from([0.0, range_codes])].to_arrow()?,
            depth_field("depth_range", components::ValueRange::name()),
        ),
    ];
    rec.log_serialized_batches(entity, true, batches)?;
    Ok(())
}

fn log_depth_sample(rec: &RecordingStream, entity: &str, unit: Vec<u8>) -> Result<()> {
    use rerun::{Component as _, ComponentBatch as _, components};
    let desc = depth_field("sample", components::VideoSample::name());
    let arr = [components::VideoSample::from(unit)].to_arrow()?;
    rec.log_serialized_batches(
        entity,
        false,
        vec![SerializedComponentBatch::new(arr, desc)],
    )?;
    Ok(())
}

fn even(v: u32) -> u32 {
    v & !1
}

/// Render the run's map at every frame and write the layer. `frames` are the run's training frames, in capture order
/// (the ones it logged poses for); their timestamps map to `video_time` as `t - frames[0].timestamp_ns`.
pub async fn render_layer(
    frames: &[PosedFrame],
    device: &burn::tensor::Device,
    opts: &RenderLayerOptions,
) -> Result<RenderLayerStats> {
    let started = std::time::Instant::now();
    ensure!(!frames.is_empty(), "no frames to render");
    let mut seg = Segment::open_local(std::slice::from_ref(&opts.splat_rrd)).await?;
    let snapshots = load_snapshots(&mut seg).await?;
    ensure!(
        !snapshots.is_empty(),
        "{}: no SogSplats3D snapshots on {MAP_ENTITY}",
        opts.splat_rrd.display()
    );
    let poses = load_poses(&mut seg).await?;
    let first_ts = frames[0].timestamp_ns;
    let cam0: &FrameCamera = &frames[0].camera;
    let (w, h) = (even(cam0.width), even(cam0.height));
    ensure!(w >= 16 && h >= 16, "frame too small to encode");

    let recording_id = match &opts.recording_id {
        Some(id) => id.clone(),
        None => seg.manifest().store_id().recording_id().to_string(),
    };
    let rec = rerun::RecordingStreamBuilder::new("live-splat")
        .recording_id(recording_id)
        .save(&opts.out_rrd)?;
    rec.log_static(
        opts.rgb_entity.as_str(),
        &rerun::VideoStream::new(rerun::components::VideoCodec::AV1),
    )?;
    let max_code = 1023.0f32;
    if let Some(de) = &opts.depth_entity {
        log_depth_static(
            &rec,
            de,
            opts.depth_meter,
            f64::from(opts.depth_range_m * opts.depth_meter).min(1023.0),
        )?;
    }

    let mut rgb_enc = Av1Encoder::new(&opts.ffmpeg, "rgb24", w, h, opts.crf, opts.keyint)?;
    let mut depth_enc = opts
        .depth_entity
        .as_ref()
        .map(|_| Av1Encoder::new(&opts.ffmpeg, "yuv420p10le", w, h, opts.crf, opts.keyint))
        .transpose()?;
    let mut times = Vec::new();
    let mut current: Option<(i64, Splats)> = None;
    let mut skipped = 0;
    let mut used = std::collections::BTreeSet::new();
    for f in frames {
        let t = f.timestamp_ns - first_ts;
        let Some((&snap_t, planes)) = snapshots.range(..=t).next_back() else {
            skipped += 1;
            continue;
        };
        if current.as_ref().is_none_or(|(ct, _)| *ct != snap_t) {
            current = Some((snap_t, decode_snapshot(planes, device)?));
            used.insert(snap_t);
        }
        let splats = &current.as_ref().unwrap().1;
        // The pose the run logged for this frame (within 1 ms), else the input pose.
        let (pos, rot) = poses
            .range(t - 1_000_000..=t + 1_000_000)
            .next()
            .map(|(_, p)| *p)
            .unwrap_or((f.position, f.rotation));
        if f.camera.width != cam0.width || f.camera.height != cam0.height {
            bail!(
                "frame size changes inside the run ({}x{} vs {}x{})",
                f.camera.width,
                f.camera.height,
                cam0.width,
                cam0.height
            );
        }
        let camera = f.camera.to_brush_camera(pos, rot)?;
        let size = uvec2(f.camera.width, f.camera.height);
        let (img, _) = render_splats(
            splats.clone(),
            &camera,
            size,
            Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        let px = img.into_data_async().await?.try_into_vec::<f32>()?;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let i = ((y * size.x + x) * 4) as usize;
                for c in 0..3 {
                    rgb.push((px[i + c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                }
            }
        }
        rgb_enc.push(&rgb)?;
        if let Some(enc) = depth_enc.as_mut() {
            let ds = depth_splats(splats, pos, rot * Vec3::Z).await?;
            let (dimg, _) =
                render_splats(ds, &camera, size, Vec3::ZERO, None, TextureMode::Float).await;
            let d = dimg
                .slice(s![.., .., 0..4])
                .into_data_async()
                .await?
                .try_into_vec::<f32>()?;
            // yuv420p10le: Y = depth code (10 bit), U = V = 512 (neutral).
            let mut yuv = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * size.x + x) * 4) as usize;
                    let (c, a) = (d[i], d[i + 3]);
                    let code = if a > 0.05 && c > 0.0 {
                        let z = c / a * DEPTH_COLOR_MAX_M;
                        (z * opts.depth_meter).round().clamp(0.0, max_code) as u16
                    } else {
                        0
                    };
                    yuv.extend_from_slice(&code.to_le_bytes());
                }
            }
            yuv.extend(std::iter::repeat_n([0x00u8, 0x02u8], (w * h / 2) as usize).flatten());
            enc.push(&yuv)?;
        }
        times.push(t);
    }
    let rgb_units = rgb_enc.finish()?;
    ensure!(
        rgb_units.len() == times.len(),
        "RGB encoder returned {} units for {} frames",
        rgb_units.len(),
        times.len()
    );
    let rgb_bytes = rgb_units.iter().map(Vec::len).sum();
    for (t, unit) in times.iter().zip(rgb_units) {
        rec.set_time(TIMELINE, rerun::TimeCell::from_duration_nanos(*t));
        rec.log(
            opts.rgb_entity.as_str(),
            &rerun::VideoStream::update_fields().with_sample(unit),
        )?;
    }
    let mut depth_bytes = 0;
    if let (Some(enc), Some(de)) = (depth_enc, &opts.depth_entity) {
        let units = enc.finish()?;
        ensure!(
            units.len() == times.len(),
            "depth encoder returned {} units for {} frames",
            units.len(),
            times.len()
        );
        depth_bytes = units.iter().map(Vec::len).sum();
        for (t, unit) in times.iter().zip(units) {
            rec.set_time(TIMELINE, rerun::TimeCell::from_duration_nanos(*t));
            log_depth_sample(&rec, de, unit)?;
        }
    }
    rec.flush_blocking()?;
    Ok(RenderLayerStats {
        frames: times.len(),
        snapshots: used.len(),
        skipped_before_first_snapshot: skipped,
        width: w,
        height: h,
        rgb_bytes,
        depth_bytes,
        render_s: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obu(kind: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![(kind << 3) | 0x02, payload.len() as u8];
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn splits_at_temporal_delimiters_and_repeats_the_sequence_header_on_keyframes() {
        let seq = obu(1, &[0xaa, 0xbb]);
        let key = obu(6, &[0x10, 0x01]); // show_existing 0, frame_type 0 (key)
        let inter = obu(6, &[0x30, 0x01]); // frame_type 1
        let td = obu(2, &[]);
        let stream = [
            td.clone(),
            seq.clone(),
            key.clone(),
            td.clone(),
            inter.clone(),
            td.clone(),
            key.clone(),
        ]
        .concat();
        let units = split_temporal_units(&stream).unwrap();
        assert_eq!(units.len(), 3);
        assert_eq!(units[0], [td.clone(), seq.clone(), key.clone()].concat());
        assert_eq!(units[1], [td.clone(), inter].concat());
        assert_eq!(
            units[2],
            [td, seq, key].concat(),
            "second keyframe gets the sequence header"
        );
    }
}
