//! Native H.265 prefix decoding. `FFmpeg` must produce exactly one display picture.
use std::io::{self, Read as _, Write as _};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::decoder::{DecodeError, LumaFrame, Sample};

const MAX_PIXELS: usize = 128 * 1024 * 1024;

pub fn decode<K, D: AsRef<[u8]>>(
    samples: &[Sample<K, D>],
    checked_sps: &mut Vec<u8>,
) -> Result<LumaFrame, DecodeError> {
    let input: Vec<_> = samples.iter().map(|s| s.data.as_ref()).collect();
    for unit in &input {
        check_sequence_headers(unit, checked_sps)?;
    }

    // Y4M carries the native plane layout in a header, so we never parse diagnostics or ask for a pixel conversion.
    // Drop preroll inside FFmpeg to bound memory even for a long GOP. Extra frames must still fail the size check.
    let mut command = Command::new("ffmpeg");
    command.args([
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-noauto_conversion_filters",
        "-max_pixels",
        &MAX_PIXELS.to_string(),
        "-threads",
        "2",
        "-f",
        "hevc",
        "-i",
        "pipe:0",
        "-vf",
        &format!("select=gte(n\\,{})", samples.len() - 1),
        "-frames:v",
        "2",
        "-fps_mode",
        "passthrough",
        "-strict",
        "-1",
        "-f",
        "yuv4mpegpipe",
        "pipe:1",
    ]);
    let output = run(
        &mut command,
        input,
        Duration::from_secs(30),
        MAX_PIXELS * 6 + 65536,
    )?;
    y4m_luma(&output)
}

pub fn y4m_luma(output: &[u8]) -> Result<LumaFrame, DecodeError> {
    let invalid = || DecodeError::Ffmpeg("expected one complete Y4M frame".into());
    let end = output
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(invalid)?;
    let header = std::str::from_utf8(&output[..end]).map_err(|_err| invalid())?;
    if header.split_whitespace().next() != Some("YUV4MPEG2") {
        return Err(invalid());
    }
    let field = |tag| {
        header
            .split_whitespace()
            .find_map(|s| s.strip_prefix(tag))
            .ok_or_else(invalid)
    };
    let width = field('W')?.parse::<u32>().map_err(|_err| invalid())?;
    let height = field('H')?.parse::<u32>().map_err(|_err| invalid())?;
    let (bits, chroma) = match field('C')? {
        "mono" => (8, false),
        "mono10" => (10, false),
        "mono12" => (12, false),
        "420" | "420jpeg" | "420mpeg2" | "420paldv" => (8, true),
        "420p10" => (10, true),
        "420p12" => (12, true),
        fmt => return Err(DecodeError::Ffmpeg(format!("unsupported Y4M format {fmt}"))),
    };
    let data = output[end + 1..]
        .strip_prefix(b"FRAME\n")
        .ok_or_else(invalid)?;
    let (w, h) = (width as usize, height as usize);
    let bytes = if bits == 8 { 1 } else { 2 };
    let pixels = w
        .checked_mul(h)
        .filter(|&n| (1..=MAX_PIXELS).contains(&n))
        .ok_or_else(invalid)?;
    let luma = pixels.checked_mul(bytes).ok_or_else(invalid)?;
    let uv = if chroma {
        w.div_ceil(2)
            .checked_mul(h.div_ceil(2))
            .and_then(|n| n.checked_mul(2 * bytes))
            .ok_or_else(invalid)?
    } else {
        0
    };
    if Some(data.len()) != luma.checked_add(uv) {
        return Err(invalid());
    }
    Ok(LumaFrame {
        width,
        height,
        bit_depth: bits,
        data: data[..luma].to_vec().into(),
    })
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        // Child::kill is a no-op once try_wait has reaped the child.
        drop(self.0.kill());
        drop(self.0.wait());
    }
}

fn run(
    command: &mut Command,
    input: Vec<&[u8]>,
    timeout: Duration,
    limit: usize,
) -> Result<Vec<u8>, DecodeError> {
    let mut output = Vec::new();
    let mut diagnostics = Vec::new();
    let start = Instant::now();
    let status = std::thread::scope(|scope| -> Result<_, DecodeError> {
        // Drop inside the scope, before any implicit joins, including on thread startup failure.
        let mut child = ChildGuard(
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?,
        );
        let mut stdin = child
            .0
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("missing stdin"))?;
        let stdout = child
            .0
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("missing stdout"))?;
        let mut stderr = child
            .0
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("missing stderr"))?;

        let (tx, rx) = std::sync::mpsc::sync_channel(3);
        let writer = tx.clone();
        std::thread::Builder::new().spawn_scoped(scope, move || {
            let result = input.into_iter().try_for_each(|unit| stdin.write_all(unit));
            drop(writer.send(result));
        })?;
        let reader = tx.clone();
        let bytes = &mut output;
        std::thread::Builder::new().spawn_scoped(scope, move || {
            let result = stdout
                .take(limit as u64 + 1)
                .read_to_end(bytes)
                .and_then(|n| {
                    if n > limit {
                        Err(io::Error::other("FFmpeg output limit exceeded"))
                    } else {
                        Ok(())
                    }
                });
            drop(reader.send(result));
        })?;
        let errors = &mut diagnostics;
        std::thread::Builder::new().spawn_scoped(scope, move || {
            let result = stderr
                .by_ref()
                .take(65536)
                .read_to_end(errors)
                .and_then(|_| io::copy(&mut stderr, &mut io::sink()))
                .map(|_| ());
            drop(tx.send(result));
        })?;

        let timed_out = || DecodeError::Ffmpeg("decode timed out".into());
        for _ in 0..3 {
            rx.recv_timeout(timeout.saturating_sub(start.elapsed()))
                .map_err(|_err| timed_out())??;
        }
        // Closing the pipes does not guarantee process exit.
        loop {
            if let Some(status) = child.0.try_wait()? {
                return Ok(status);
            }
            if start.elapsed() >= timeout {
                return Err(timed_out());
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    })?;
    if !status.success() {
        return Err(DecodeError::Ffmpeg(format!(
            "{status}: {}",
            String::from_utf8_lossy(&diagnostics)
        )));
    }
    Ok(output)
}

// Annex B start codes (including the trailing three bytes of a four-byte code).
fn check_sequence_headers(unit: &[u8], checked: &mut Vec<u8>) -> Result<(), DecodeError> {
    let starts = unit
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| (w == [0, 0, 1]).then_some(i));
    let mut starts = starts.peekable();
    while let Some(start) = starts.next() {
        let end = starts.peek().copied().unwrap_or(unit.len());
        let nal = &unit[start + 3..end];
        if nal.len() < 2 || (nal[0] >> 1) & 63 != 33 {
            continue;
        }
        // Only the prefix through sub-layer ordering is needed. Bound both parsing and cache size.
        let prefix = &nal[2..nal.len().min(1026)];
        if !checked.is_empty() && prefix == checked {
            continue;
        }
        match sps_reorders(prefix) {
            Some(false) => {
                checked.clear();
                checked.extend_from_slice(prefix);
            }
            Some(true) => return Err(DecodeError::Ffmpeg("H.265 stream uses B-frame reordering (sps_max_num_reorder_pics > 0); re-encode losslessly with bframes=0".into())),
            None => return Err(DecodeError::Ffmpeg("invalid H.265 sequence parameter set".into())),
        }
    }
    Ok(())
}

struct Bits<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn read(&mut self, count: usize) -> Option<u32> {
        let mut value = 0;
        for _ in 0..count {
            let byte = self.bytes.get(self.pos / 8)?;
            value = value * 2 + u32::from((byte >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        Some(value)
    }

    // Unsigned Exp-Golomb.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.read(1)? == 0 {
            zeros += 1;
            if zeros >= 32 {
                return None;
            }
        }
        Some((1u32 << zeros) - 1 + self.read(zeros)?)
    }
}

/// H.265 7.3.2.2.1, through `sps_max_num_reorder_pics`. Missing lower layers inherit the highest.
fn sps_reorders(payload: &[u8]) -> Option<bool> {
    let rbsp: Vec<_> = payload
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(i, byte)| (i < 2 || payload[i - 2..=i] != [0, 0, 3]).then_some(byte))
        .collect();
    // Skip sps_video_parameter_set_id.
    let mut bits = Bits {
        bytes: &rbsp,
        pos: 4,
    };
    let layers = bits.read(3)? as usize;
    if layers > 6 {
        return None;
    }
    // temporal nesting flag and profile_tier_level: general profile (88 bits), level (8).
    bits.pos += 1 + 96;
    if layers > 0 {
        let mut flags = [0; 6];
        for flag in &mut flags[..layers] {
            *flag = bits.read(2)?;
        }
        bits.pos += 2 * (8 - layers);
        for flag in &flags[..layers] {
            if flag & 2 != 0 {
                bits.pos += 88;
            }
            if flag & 1 != 0 {
                bits.pos += 8;
            }
        }
    }
    bits.ue()?; // SPS id
    if bits.ue()? == 3 {
        bits.read(1)?; // separate_colour_plane_flag
    }
    bits.ue()?; // width
    bits.ue()?; // height
    if bits.read(1)? != 0 {
        for _ in 0..4 {
            bits.ue()?; // conformance window
        }
    }
    bits.ue()?; // luma bit depth
    bits.ue()?; // chroma bit depth
    bits.ue()?; // log2_max_pic_order_cnt_lsb_minus4
    let first = if bits.read(1)? == 0 { layers } else { 0 };
    for _ in first..=layers {
        bits.ue()?; // sps_max_dec_pic_buffering_minus1
        if bits.ue()? != 0 {
            return Some(true);
        }
        bits.ue()?; // sps_max_latency_increase_plus1
    }
    Some(false)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_failure_leaves_no_live_or_zombie_child() {
        let mut pid = 0;
        let mut setup = || -> io::Result<()> {
            let child = ChildGuard(Command::new("sleep").arg("30").spawn()?);
            pid = child.0.id();
            Err(io::Error::other("input thread startup failed"))
        };
        assert!(setup().is_err());
        assert_ne!(pid, 0);
        assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
    }

    #[test]
    fn timeout_reaps_stalled_child_before_joining_blocked_writer() {
        let err = run(
            Command::new("sleep").arg("30"),
            vec![&vec![0; 1024 * 1024]],
            Duration::from_millis(100),
            32,
        )
        .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");
    }

    #[test]
    fn bounds_output_and_drains_long_diagnostics() {
        let err = run(
            Command::new("yes").arg("data"),
            vec![],
            Duration::from_secs(5),
            32,
        )
        .unwrap_err();
        assert!(err.to_string().contains("output limit"), "{err}");
        let err = run(
            Command::new("sh").args(["-c", "head -c 1000000 /dev/zero >&2; exit 1"]),
            vec![],
            Duration::from_secs(5),
            32,
        )
        .unwrap_err();
        assert!((65536..66000).contains(&err.to_string().len()));
    }
}
