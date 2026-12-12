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

    // Drop preroll in FFmpeg. Allow a second frame so the size check catches extra pictures.
    let skip = samples.len() - 1;
    let args = format!(
        "-v error -nostdin -xerror -noauto_conversion_filters -max_pixels {MAX_PIXELS} \
         -threads 2 -f hevc -i pipe:0 -vf select=gte(n\\,{skip}) -frames:v 2 \
         -fps_mode passthrough -strict -1 -f yuv4mpegpipe pipe:1"
    );
    let mut command = Command::new("ffmpeg");
    command.args(args.split_whitespace());
    let timeout = Duration::from_secs(30);
    y4m_luma(&run(&mut command, input, timeout, MAX_PIXELS * 6 + 65536)?)
}

pub fn y4m_luma(output: &[u8]) -> Result<LumaFrame, DecodeError> {
    let invalid = || DecodeError::Ffmpeg("expected one complete Y4M frame".into());
    let mut parts = output.splitn(2, |&b| b == b'\n');
    let header =
        std::str::from_utf8(parts.next().ok_or_else(invalid)?).map_err(|_err| invalid())?;
    let data = parts
        .next()
        .and_then(|p| p.strip_prefix(b"FRAME\n"))
        .ok_or_else(invalid)?;
    let mut fields = header.split_whitespace();
    if fields.next() != Some("YUV4MPEG2") {
        return Err(invalid());
    }
    let field = |tag| fields.clone().find_map(|s| s.strip_prefix(tag));
    let size = |tag| {
        field(tag)
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or_else(invalid)
    };
    let (width, height) = (size('W')?, size('H')?);
    let (bits, chroma) = match field('C').ok_or_else(invalid)? {
        "mono" => (8, false),
        "mono10" => (10, false),
        "mono12" => (12, false),
        "420" | "420jpeg" | "420mpeg2" | "420paldv" => (8, true),
        "420p10" => (10, true),
        "420p12" => (12, true),
        fmt => return Err(DecodeError::Ffmpeg(format!("unsupported Y4M format {fmt}"))),
    };
    let (w, h) = (width as usize, height as usize);
    let bytes = if bits == 8 { 1 } else { 2 };
    let pixels = w
        .checked_mul(h)
        .filter(|&n| (1..=MAX_PIXELS).contains(&n))
        .ok_or_else(invalid)?;
    // The pixel cap leaves room for six bytes per pixel even on 32-bit targets.
    let luma = pixels * bytes;
    let uv = usize::from(chroma) * w.div_ceil(2) * h.div_ceil(2) * 2 * bytes;
    if data.len() != luma + uv {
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
        let pipes = &mut child.0;
        let (Some(mut stdin), Some(stdout), Some(mut stderr)) =
            (pipes.stdin.take(), pipes.stdout.take(), pipes.stderr.take())
        else {
            return Err(io::Error::other("missing FFmpeg pipes").into());
        };
        // Drain all three pipes concurrently. Report errors before joining blocked peers.
        type Job<'a> = Box<dyn FnOnce() -> io::Result<()> + Send + 'a>;
        let (bytes, errors) = (&mut output, &mut diagnostics);
        let jobs: [Job<'_>; 3] = [
            Box::new(move || input.into_iter().try_for_each(|unit| stdin.write_all(unit))),
            Box::new(move || {
                if stdout.take(limit as u64 + 1).read_to_end(bytes)? > limit {
                    return Err(io::Error::other("FFmpeg output limit exceeded"));
                }
                Ok(())
            }),
            Box::new(move || {
                stderr.by_ref().take(65536).read_to_end(errors)?;
                io::copy(&mut stderr, &mut io::sink())?;
                Ok(())
            }),
        ];
        let count = jobs.len();
        let (tx, rx) = std::sync::mpsc::sync_channel(count);
        for job in jobs {
            let tx = tx.clone();
            std::thread::Builder::new().spawn_scoped(scope, move || drop(tx.send(job())))?;
        }
        let timed_out = || DecodeError::Ffmpeg("decode timed out".into());
        for _ in 0..count {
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

fn check_sequence_headers(unit: &[u8], checked: &mut Vec<u8>) -> Result<(), DecodeError> {
    let mut starts = unit
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| (w == [0, 0, 1]).then_some(i))
        .peekable();
    while let Some(start) = starts.next() {
        let nal = &unit[start + 3..starts.peek().copied().unwrap_or(unit.len())];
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

fn unsigned_exp_golomb(bits: &mut impl Iterator<Item = u8>) -> Option<u32> {
    let zeros = bits.position(|b| b != 0)?;
    if zeros >= 32 {
        return None;
    }
    let value = (0..zeros).try_fold(1_u32, |v, _| Some(v * 2 + u32::from(bits.next()?)))?;
    Some(value - 1)
}

// H.265 §7.3.2.2.1. Rerun rejects x265 lossless level 255 and reports only the highest layer.
fn sps_reorders(payload: &[u8]) -> Option<bool> {
    let layers = (payload.first()? >> 1) & 7;
    let bits = payload
        .iter()
        .enumerate()
        .filter(|&(i, _)| i < 2 || payload[i - 2..=i] != [0, 0, 3])
        .flat_map(|(_, byte)| (0..8).rev().map(move |i| (byte >> i) & 1));
    if layers > 6 {
        return None;
    }
    // Sub-layer profiles vary in length after the first byte and 96 general profile/level bits.
    let mut bits = bits.skip(8 + 96);
    if layers > 0 {
        let mut skip = 2 * u32::from(8 - layers);
        for _ in 0..layers {
            skip += 88 * u32::from(bits.next()?) + 8 * u32::from(bits.next()?);
        }
        bits.nth(skip as usize - 1)?;
    }
    unsigned_exp_golomb(&mut bits)?;
    if unsigned_exp_golomb(&mut bits)? == 3 {
        bits.next()?;
    }
    unsigned_exp_golomb(&mut bits)?;
    unsigned_exp_golomb(&mut bits)?;
    // A conformance window adds four offsets before the bit depths and POC size.
    let fields = if bits.next()? == 0 { 3 } else { 7 };
    for _ in 0..fields {
        unsigned_exp_golomb(&mut bits)?;
    }
    let first = if bits.next()? == 0 { layers } else { 0 };
    for _ in first..=layers {
        unsigned_exp_golomb(&mut bits)?;
        if unsigned_exp_golomb(&mut bits)? != 0 {
            return Some(true);
        }
        unsigned_exp_golomb(&mut bits)?;
    }
    Some(false)
}

#[cfg(test)]
#[cfg(unix)]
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
