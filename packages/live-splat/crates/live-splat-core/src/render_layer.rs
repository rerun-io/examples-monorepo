//! Offline "splat render" layer: the live map, rendered from every logged camera pose, as AV1 video.
//!
//! Reads the `SogSplats3D` snapshots and the camera poses a `live` run wrote to its `.rrd`, decodes each snapshot with
//! `gsplat-core`, renders RGB (and alpha-weighted mean depth) with Brush at each frame's own camera model, encodes
//! both with ffmpeg (SVT-AV1, low delay, so one temporal unit per frame) and logs them as a `VideoStream` and a
//! `DepthVideoStream` under the camera's pinhole, with the run's recording id, so the layer stacks onto the run's
//! `.rrd`. It runs after training and never touches the training loop.

use crate::rerun_log::{
    FRAME_TIMELINE, MAP_ENTITY, PINHOLE_ENTITY, RIG_CAM_ENTITY, VIDEO_TIMELINE,
};
use crate::{camera::FrameCamera, frame::PosedFrame};
use anyhow::{Context, Result, bail, ensure};
use brush_render::{
    TextureMode,
    gaussian_splats::{SplatRenderMode, Splats},
    render_splats,
    shaders::SH_C0,
};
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

/// Largest 10-bit depth code; depth beyond `MAX_CODE / meter` is written as invalid (0), not clamped.
const MAX_CODE: f32 = 1023.0;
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
    /// SVT-AV1 CRF of the RGB stream (lower = better). Depth is always encoded lossless.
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
    /// Input frames the run logged no pose for (not trained on, or other input flags); not rendered.
    pub skipped_without_pose: usize,
    pub width: u32,
    pub height: u32,
    pub rgb_bytes: usize,
    pub depth_bytes: usize,
    pub render_s: f64,
}

/// What the layer needs of an input frame: its index (the run's `frame_index`) and camera model. Built from a
/// [`PosedFrame`] as frames are read, so the decoded RGB is not kept.
#[derive(Debug, Clone)]
pub struct LayerFrame {
    pub seq_index: usize,
    pub camera: FrameCamera,
}

impl From<&PosedFrame> for LayerFrame {
    fn from(f: &PosedFrame) -> Self {
        Self {
            seq_index: f.seq_index,
            camera: f.camera,
        }
    }
}

/// The camera pose the run logged for one frame, and the `video_time` it logged it at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoggedPose {
    pub video_time_ns: i64,
    pub position: Vec3,
    pub rotation: Quat,
}

type Planes = BTreeMap<&'static str, Vec<u8>>;

fn comp(field: &str) -> ComponentIdentifier {
    ComponentIdentifier::from_archetype_field("SogSplats3D".into(), field)
}

/// `video_time -> SOG planes` of every snapshot in the run's `.rrd` (`meta` stored as UTF-8 bytes).
async fn load_snapshots(seg: &mut Segment) -> Result<BTreeMap<i64, Planes>> {
    let tl = TimelineName::from(VIDEO_TIMELINE);
    let mut out: BTreeMap<i64, Planes> = BTreeMap::new();
    for field in SOG_FIELDS {
        let c = comp(field);
        let ids = seg.temporal_ids_in(&[(MAP_ENTITY, c)], VIDEO_TIMELINE, (i64::MIN, i64::MAX));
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

/// `frame_index -> pose` of the camera as the run logged it at capture (`rerun_log::log_frame_stream` writes the
/// pose on both `frame_index` and `video_time`). Joining on `frame_index` does not depend on how the run turned
/// timestamps into `video_time` (frame 0 and timestamp-less datasets get the run's wall clock there).
pub async fn load_poses(seg: &mut Segment) -> Result<BTreeMap<i64, LoggedPose>> {
    let (frame_tl, video_tl) = (
        TimelineName::from(FRAME_TIMELINE),
        TimelineName::from(VIDEO_TIMELINE),
    );
    let (tc, qc) = (
        ComponentIdentifier::from_static_str("Transform3D:translation"),
        ComponentIdentifier::from_static_str("Transform3D:quaternion"),
    );
    let mut t_map: BTreeMap<i64, (i64, Vec3)> = BTreeMap::new();
    let mut q_map: BTreeMap<i64, Quat> = BTreeMap::new();
    for c in [tc, qc] {
        let ids = seg.temporal_ids_in(&[(RIG_CAM_ENTITY, c)], FRAME_TIMELINE, (i64::MIN, i64::MAX));
        seg.fetch(&ids, |chunk| {
            let frames: Vec<i64> = chunk
                .iter_component_indices(frame_tl, c)
                .map(|(t, _)| t.as_i64())
                .collect();
            let times: Vec<i64> = chunk
                .iter_component_indices(video_tl, c)
                .map(|(t, _)| t.as_i64())
                .collect();
            ensure!(
                frames.len() == times.len(),
                "{RIG_CAM_ENTITY}: pose rows without both {FRAME_TIMELINE} and {VIDEO_TIMELINE}"
            );
            if c == tc {
                for ((f, t), v) in frames
                    .iter()
                    .zip(&times)
                    .zip(chunk.iter_slices::<[f32; 3]>(c))
                {
                    if let Some(p) = v.first() {
                        t_map.insert(*f, (*t, Vec3::from_array(*p)));
                    }
                }
            } else {
                for (f, v) in frames.iter().zip(chunk.iter_slices::<[f32; 4]>(c)) {
                    if let Some(q) = v.first() {
                        q_map.insert(*f, Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize());
                    }
                }
            }
            Ok(())
        })
        .await?;
    }
    Ok(t_map
        .into_iter()
        .filter_map(|(f, (t, p))| {
            q_map.get(&f).map(|q| {
                (
                    f,
                    LoggedPose {
                        video_time_ns: t,
                        position: p,
                        rotation: *q,
                    },
                )
            })
        })
        .collect())
}

/// Resolution of `PINHOLE_ENTITY` logged in `seg`, if present.
async fn load_pinhole_resolution(seg: &mut Segment) -> Result<Option<(u32, u32)>> {
    let res_comp = ComponentIdentifier::from_static_str("Pinhole:resolution");
    let tl = TimelineName::from(VIDEO_TIMELINE);
    let ids = seg.temporal_ids_in(
        &[(PINHOLE_ENTITY, res_comp)],
        VIDEO_TIMELINE,
        (i64::MIN, i64::MAX),
    );
    let mut found = None;
    seg.fetch(&ids, |chunk| {
        for (_, v) in chunk
            .iter_component_indices(tl, res_comp)
            .zip(chunk.iter_slices::<[f32; 2]>(res_comp))
        {
            if let Some(&[w, h]) = v.first()
                && w > 0.0
                && h > 0.0
            {
                found = Some((w.round() as u32, h.round() as u32));
                break;
            }
        }
        Ok(())
    })
    .await?;
    Ok(found)
}

fn is_child_of_pinhole(entity: &str) -> bool {
    entity
        .strip_prefix(PINHOLE_ENTITY)
        .is_some_and(|rest| rest.starts_with('/'))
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

/// How a stream is encoded.
#[derive(Debug, Clone, Copy)]
enum Av1Recipe {
    /// 8-bit RGB → BT.709 limited-range 4:2:0, tagged, so decoders do not guess the colour matrix.
    Rgb { crf: u32 },
    /// 10-bit depth codes in Y (U = V = 512), full range and lossless, so codes (and invalid 0) survive exactly.
    Depth,
}

/// ffmpeg reading raw frames on stdin and writing an AV1 low-overhead OBU stream on stdout.
struct Av1Encoder {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    reader: Option<std::thread::JoinHandle<std::io::Result<Vec<u8>>>>,
}

impl Av1Encoder {
    fn new(ffmpeg: &str, recipe: Av1Recipe, w: u32, h: u32, keyint: u32) -> Result<Self> {
        let size = format!("{w}x{h}");
        let keyint = keyint.to_string();
        // pred-struct=1 (low delay) gives one temporal unit per input frame. SVT-AV1 4.2 lossless mode is not
        // lossless on detailed inter frames at preset 6 and above (the encoder test checks this), so depth uses 4.
        let (preset, input, output): (&str, Vec<String>, Vec<String>) = match recipe {
            Av1Recipe::Rgb { crf } => (
                "8",
                vec!["-pix_fmt".into(), "rgb24".into()],
                [
                    "-vf",
                    "scale=out_color_matrix=bt709:out_range=tv",
                    "-pix_fmt",
                    "yuv420p",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-color_range",
                    "tv",
                    "-crf",
                    &crf.to_string(),
                    "-svtav1-params",
                    "pred-struct=1",
                ]
                .map(String::from)
                .to_vec(),
            ),
            // `-color_range pc` on the input only tags the samples; as an output option it would rescale them.
            Av1Recipe::Depth => (
                "4",
                ["-pix_fmt", "yuv420p10le", "-color_range", "pc"]
                    .map(String::from)
                    .to_vec(),
                ["-svtav1-params", "lossless=1:pred-struct=1"]
                    .map(String::from)
                    .to_vec(),
            ),
        };
        let mut child = Command::new(ffmpeg)
            .args(["-hide_banner", "-loglevel", "error", "-f", "rawvideo"])
            .args(&input)
            .args(["-s", &size, "-r", "30", "-i", "-"])
            .args(["-c:v", "libsvtav1", "-preset", preset, "-g", &keyint])
            .args(&output)
            .args(["-f", "obu", "-"])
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
            // Insert after the temporal delimiter (2 bytes: header + zero size; checked when it was read).
            let mut u = cur[..2].to_vec();
            u.extend_from_slice(sh);
            u.extend_from_slice(&cur[2..]);
            units.push(u);
        } else {
            units.push(std::mem::take(cur));
        }
        cur.clear();
    };
    ensure!(
        bytes.is_empty() || (bytes[0] >> 3) & 0x0f == 2,
        "AV1 stream does not start with a temporal delimiter"
    );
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
                ensure!(
                    end - pos == 2,
                    "AV1 temporal delimiter with an extension or payload"
                );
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

/// RGBA float render (row stride `stride` pixels) → `w x h` rgb24 bytes.
pub fn pack_rgb24(px: &[f32], stride: u32, w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let i = ((y * stride + x) * 4) as usize;
            for c in 0..3 {
                rgb.push((px[i + c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }
    }
    rgb
}

/// Depth render (RGBA: depth colour `c` in [0, 1] through the DC term, alpha `a`) → yuv420p10le with the 10-bit depth
/// code in Y and neutral chroma (U = V = 512). Pixels with little alpha, no depth, or depth beyond `MAX_CODE / meter`
/// get code 0 (invalid).
pub fn pack_depth_yuv420p10(d: &[f32], stride: u32, w: u32, h: u32, meter: f32) -> Vec<u8> {
    let mut yuv = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let i = ((y * stride + x) * 4) as usize;
            let (c, a) = (d[i], d[i + 3]);
            let code = if a > 0.05 && c > 0.0 {
                let scaled = (c / a * DEPTH_COLOR_MAX_M * meter).round();
                if scaled <= MAX_CODE { scaled as u16 } else { 0 }
            } else {
                0
            };
            yuv.extend_from_slice(&code.to_le_bytes());
        }
    }
    yuv.extend(std::iter::repeat_n([0x00u8, 0x02u8], (w * h / 2) as usize).flatten());
    yuv
}

/// Render the run's map at every frame and write the layer. `frames` are the run's training frames, in capture order;
/// each is rendered at the pose and `video_time` the run logged for its `frame_index`.
pub async fn render_layer(
    frames: &[LayerFrame],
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
    let cam0: &FrameCamera = &frames[0].camera;
    let (w, h) = (even(cam0.width), even(cam0.height));
    ensure!(w >= 16 && h >= 16, "frame too small to encode");
    if let Some(f) = frames
        .iter()
        .find(|f| f.camera.width != cam0.width || f.camera.height != cam0.height)
    {
        bail!(
            "frame size changes inside the run ({}x{} vs {}x{})",
            f.camera.width,
            f.camera.height,
            cam0.width,
            cam0.height
        );
    }

    if let Some((pw, ph)) = load_pinhole_resolution(&mut seg).await?
        && (even(pw), even(ph)) != (w, h)
    {
        let child_matches = is_child_of_pinhole(&opts.rgb_entity)
            || opts
                .depth_entity
                .as_deref()
                .is_some_and(is_child_of_pinhole);
        ensure!(
            !child_matches,
            "render resolution {w}x{h} does not match {PINHOLE_ENTITY} ({pw}x{ph}) in {}; \
             omit --downscale to match the camera pinhole or log under a separate pinhole entity",
            opts.splat_rrd.display()
        );
    }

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
    if let Some(de) = &opts.depth_entity {
        log_depth_static(
            &rec,
            de,
            opts.depth_meter,
            f64::from((opts.depth_range_m * opts.depth_meter).min(MAX_CODE)),
        )?;
    }

    let mut rgb_enc = Av1Encoder::new(
        &opts.ffmpeg,
        Av1Recipe::Rgb { crf: opts.crf },
        w,
        h,
        opts.keyint,
    )?;
    let mut depth_enc = opts
        .depth_entity
        .as_ref()
        .map(|_| Av1Encoder::new(&opts.ffmpeg, Av1Recipe::Depth, w, h, opts.keyint))
        .transpose()?;
    // (frame_index, video_time) of every rendered frame.
    let mut rows: Vec<(i64, i64)> = Vec::new();
    let mut current: Option<(i64, Splats)> = None;
    let (mut skipped, mut skipped_without_pose, mut decoded) = (0, 0, 0);
    for f in frames {
        let frame_index = f.seq_index as i64;
        let Some(&LoggedPose {
            video_time_ns: t,
            position: pos,
            rotation: rot,
        }) = poses.get(&frame_index)
        else {
            skipped_without_pose += 1;
            continue;
        };
        let Some((&snap_t, planes)) = snapshots.range(..=t).next_back() else {
            skipped += 1;
            continue;
        };
        if current.as_ref().is_none_or(|(ct, _)| *ct != snap_t) {
            current = Some((snap_t, decode_snapshot(planes, device)?));
            decoded += 1;
        }
        let splats = &current.as_ref().unwrap().1;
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
        rgb_enc.push(&pack_rgb24(&px, size.x, w, h))?;
        if let Some(enc) = depth_enc.as_mut() {
            let ds = depth_splats(splats, pos, rot * Vec3::Z).await?;
            let (dimg, _) =
                render_splats(ds, &camera, size, Vec3::ZERO, None, TextureMode::Float).await;
            let d = dimg.into_data_async().await?.try_into_vec::<f32>()?;
            enc.push(&pack_depth_yuv420p10(&d, size.x, w, h, opts.depth_meter))?;
        }
        rows.push((frame_index, t));
    }
    let rgb_units = rgb_enc.finish()?;
    ensure!(
        rgb_units.len() == rows.len(),
        "RGB encoder returned {} units for {} frames",
        rgb_units.len(),
        rows.len()
    );
    let rgb_bytes = rgb_units.iter().map(Vec::len).sum();
    for (&(frame_index, t), unit) in rows.iter().zip(rgb_units) {
        rec.set_time(VIDEO_TIMELINE, rerun::TimeCell::from_duration_nanos(t));
        rec.set_time_sequence(FRAME_TIMELINE, frame_index);
        rec.log(
            opts.rgb_entity.as_str(),
            &rerun::VideoStream::update_fields().with_sample(unit),
        )?;
    }
    let mut depth_bytes = 0;
    if let (Some(enc), Some(de)) = (depth_enc, &opts.depth_entity) {
        let units = enc.finish()?;
        ensure!(
            units.len() == rows.len(),
            "depth encoder returned {} units for {} frames",
            units.len(),
            rows.len()
        );
        depth_bytes = units.iter().map(Vec::len).sum();
        for (&(frame_index, t), unit) in rows.iter().zip(units) {
            rec.set_time(VIDEO_TIMELINE, rerun::TimeCell::from_duration_nanos(t));
            rec.set_time_sequence(FRAME_TIMELINE, frame_index);
            log_depth_sample(&rec, de, unit)?;
        }
    }
    rec.flush_blocking()?;
    Ok(RenderLayerStats {
        frames: rows.len(),
        snapshots: decoded,
        skipped_before_first_snapshot: skipped,
        skipped_without_pose,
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

    #[test]
    fn depth_codes_pack_into_y_with_neutral_chroma_and_far_or_faint_pixels_invalid() {
        // 2x2 RGBA depth render with a row stride of 3 pixels: (colour, alpha) per pixel.
        let px = |c: f32, a: f32| [c, c, c, a];
        let d: Vec<f32> = [
            px(1.0 / DEPTH_COLOR_MAX_M * 0.5, 0.5), // 1 m at alpha 0.5 -> code 100
            px(2.0 / DEPTH_COLOR_MAX_M, 1.0),       // 2 m -> 200
            px(0.0, 0.0),                           // padding column
            px(0.5, 0.01),                          // too faint -> 0
            px(20.0 / DEPTH_COLOR_MAX_M, 1.0),      // 20 m > 1023 / 100 -> invalid 0, not clamped
            px(0.0, 0.0),
        ]
        .concat();
        let yuv = pack_depth_yuv420p10(&d, 3, 2, 2, 100.0);
        let y: Vec<u16> = yuv[..8]
            .chunks(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(y, [100, 200, 0, 0]);
        assert_eq!(
            yuv.len(),
            2 * 2 * 3,
            "Y plus two quarter-size 10-bit chroma planes"
        );
        assert!(
            yuv[8..]
                .chunks(2)
                .all(|b| u16::from_le_bytes([b[0], b[1]]) == 512)
        );
    }

    #[test]
    fn rgb_pack_drops_alpha_and_row_padding() {
        let px: Vec<f32> = [
            [0.0, 0.5, 1.0, 1.0],
            [2.0, -1.0, 0.25, 1.0],
            [9.0, 9.0, 9.0, 9.0],
        ]
        .concat();
        assert_eq!(pack_rgb24(&px, 3, 2, 1), [0, 128, 255, 255, 0, 64]);
    }

    #[test]
    fn depth_field_descriptors_match_the_depth_video_viewer_archetype() {
        let d = depth_field(
            "codec",
            <rerun::components::VideoCodec as rerun::Component>::name(),
        );
        assert_eq!(d.component.as_str(), "DepthVideoStream:codec");
        assert_eq!(
            d.archetype.map(|a| a.to_string()).as_deref(),
            Some("rerun.archetypes.DepthVideoStream")
        );
        assert_eq!(
            d.component_type.map(|t| t.to_string()).as_deref(),
            Some("rerun.components.VideoCodec")
        );
    }

    #[tokio::test]
    async fn poses_join_on_frame_index_whatever_video_time_the_run_used() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("render-layer-poses-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("run.rrd");
        {
            let rec = rerun::RecordingStreamBuilder::new("live-splat").save(&path)?;
            // Frame 0 at the run's wall clock (not 0) and frame 1 earlier, as live.rs logs timestamp-less frames.
            for (frame, t, x) in [
                (0i64, 7_000_000i64, 1.0f32),
                (1, 5_000_000, 2.0),
                (3, 9_000_000, 3.0),
            ] {
                rec.set_time(VIDEO_TIMELINE, rerun::TimeCell::from_duration_nanos(t));
                rec.set_time_sequence(FRAME_TIMELINE, frame);
                rec.log(
                    RIG_CAM_ENTITY,
                    &rerun::Transform3D::from_translation_rotation(
                        [x, 0.0, 0.0],
                        rerun::Quaternion::IDENTITY,
                    ),
                )?;
            }
            rec.flush_blocking()?;
        }
        let mut seg = Segment::open_local(std::slice::from_ref(&path)).await?;
        let poses = load_poses(&mut seg).await?;
        assert_eq!(poses.keys().copied().collect::<Vec<_>>(), [0, 1, 3]);
        assert_eq!(poses[&0].video_time_ns, 7_000_000);
        assert_eq!(poses[&1].position, Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(poses[&3].rotation, Quat::IDENTITY);
        std::fs::remove_file(&path)?;
        Ok(())
    }

    /// The real ffmpeg recipe: one temporal unit per frame, and depth codes come back exactly (lossless, full range).
    #[test]
    fn depth_encoder_is_lossless_with_one_unit_per_frame() -> Result<()> {
        let (w, h, n) = (64u32, 48u32, 5usize);
        let frames: Vec<Vec<u8>> = (0..n)
            .map(|k| {
                let d: Vec<f32> = (0..w * h)
                    .flat_map(|i| {
                        let z = 0.2 + ((i as usize * 7 + k * 13) % 900) as f32 / 100.0; // 0.2..9.2 m
                        [z / DEPTH_COLOR_MAX_M, 0.0, 0.0, 1.0]
                    })
                    .collect();
                pack_depth_yuv420p10(&d, w, w, h, 100.0)
            })
            .collect();
        let mut enc = Av1Encoder::new("ffmpeg", Av1Recipe::Depth, w, h, 3)?;
        for f in &frames {
            enc.push(f)?;
        }
        let units = enc.finish()?;
        assert_eq!(units.len(), n);
        let dir = std::env::temp_dir().join(format!("render-layer-enc-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let obu = dir.join("depth.obu");
        std::fs::write(&obu, units.concat())?;
        let out = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&obu)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"])
            .output()?;
        ensure!(out.status.success(), "ffmpeg decode failed");
        let want = frames.concat();
        let first_diff = out.stdout.iter().zip(&want).position(|(a, b)| a != b);
        assert!(
            out.stdout == want,
            "depth codes changed through the encoder: {} vs {} bytes, first difference at byte {first_diff:?}",
            out.stdout.len(),
            want.len()
        );
        std::fs::remove_file(&obu)?;
        Ok(())
    }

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

    #[tokio::test]
    async fn load_pinhole_resolution_reads_logged_source_resolution() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("render-layer-pinhole-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("pinhole.rrd");
        {
            let rec = rerun::RecordingStreamBuilder::new("live-splat").save(&path)?;
            rec.set_time(VIDEO_TIMELINE, rerun::TimeCell::from_duration_nanos(0));
            rec.log(
                PINHOLE_ENTITY,
                &rerun::Pinhole::from_focal_length_and_resolution(
                    [1600.0, 1600.0],
                    [1440.0, 1920.0],
                ),
            )?;
            rec.flush_blocking()?;
        }
        let mut seg = Segment::open_local(std::slice::from_ref(&path)).await?;
        assert_eq!(load_pinhole_resolution(&mut seg).await?, Some((1440, 1920)));
        assert!(is_child_of_pinhole("/world/rig_00/cam_00/pinhole/splat_rgb"));
        assert!(!is_child_of_pinhole("/world/rig_00/cam_00/splat_pinhole/splat_rgb"));
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
