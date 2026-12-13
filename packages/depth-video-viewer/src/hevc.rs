//! Native H.265 prefix decoding. `FFmpeg` must produce exactly one display picture.
use crate::decoder::{DecodeError, LumaFrame, Sample};
use std::io::{self, Read as _, Write as _};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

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
    let mut cmd = Command::new("ffmpeg");
    cmd.args(args.split_whitespace());
    let limit = MAX_PIXELS * 6 + 65536;
    y4m_luma(&run(&mut cmd, input, Duration::from_secs(30), limit)?)
}

pub fn y4m_luma(output: &[u8]) -> Result<LumaFrame, DecodeError> {
    let bad = || DecodeError::Ffmpeg("expected one complete Y4M frame".into());
    let i = output.iter().position(|&b| b == b'\n').ok_or_else(bad)?;
    let header = std::str::from_utf8(&output[..i]).ok().ok_or_else(bad)?;
    let data = output[i + 1..].strip_prefix(b"FRAME\n").ok_or_else(bad)?;
    let mut fields = header.split_whitespace();
    if fields.next() != Some("YUV4MPEG2") {
        return Err(bad());
    }
    let tag = |t| fields.clone().find_map(|s| s.strip_prefix(t));
    let parse_u32 = |t| tag(t).and_then(|s| s.parse::<u32>().ok()).ok_or_else(bad);
    let (width, height) = (parse_u32('W')?, parse_u32('H')?);
    let (bit_depth, chroma) = match tag('C').ok_or_else(bad)? {
        "mono" => (8, false),
        "mono10" => (10, false),
        "mono12" => (12, false),
        "420" | "420jpeg" | "420mpeg2" | "420paldv" => (8, true),
        "420p10" => (10, true),
        "420p12" => (12, true),
        fmt => return Err(DecodeError::Ffmpeg(format!("unsupported Y4M format {fmt}"))),
    };
    let (w, h, bpp) = (
        width as usize,
        height as usize,
        if bit_depth == 8 { 1 } else { 2 },
    );
    let pixels = w
        .checked_mul(h)
        .filter(|&n| (1..=MAX_PIXELS).contains(&n))
        .ok_or_else(bad)?;
    let luma = pixels * bpp;
    let uv = usize::from(chroma) * w.div_ceil(2) * h.div_ceil(2) * 2 * bpp;
    if data.len() != luma + uv {
        return Err(bad());
    }
    Ok(LumaFrame {
        width,
        height,
        bit_depth,
        data: data[..luma].to_vec().into(),
    })
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        drop(self.0.kill());
        drop(self.0.wait());
    }
}

fn spawn_pipe<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    index: u8,
    fail_at: Option<u8>,
    f: impl FnOnce() + Send + 'scope,
) -> io::Result<()> {
    if fail_at == Some(index) {
        return Err(io::Error::other(format!(
            "injected pipe spawn failure #{index}"
        )));
    }
    std::thread::Builder::new().spawn_scoped(scope, f)?;
    Ok(())
}

fn run(
    cmd: &mut Command,
    input: Vec<&[u8]>,
    timeout: Duration,
    limit: usize,
) -> Result<Vec<u8>, DecodeError> {
    run_inner(cmd, input, timeout, limit, None, None)
}

fn run_inner(
    cmd: &mut Command,
    input: Vec<&[u8]>,
    timeout: Duration,
    limit: usize,
    fail_spawn_at: Option<u8>,
    pid_out: Option<&mut u32>,
) -> Result<Vec<u8>, DecodeError> {
    let (mut output, mut diag, start) = (Vec::new(), Vec::new(), Instant::now());
    let timed_out = || DecodeError::Ffmpeg("decode timed out".into());
    let status = std::thread::scope(|scope| -> Result<_, DecodeError> {
        // Drop inside the scope, before any implicit joins, including on thread startup failure.
        let mut child = ChildGuard(
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?,
        );
        if let Some(slot) = pid_out {
            *slot = child.0.id();
        }
        let mut stdin = child.0.stdin.take().expect("piped stdin");
        let stdout = child.0.stdout.take().expect("piped stdout");
        let mut stderr = child.0.stderr.take().expect("piped stderr");
        let (tx, rx) = mpsc::sync_channel::<io::Result<()>>(3);
        let (t1, t2, out_ref, diag_ref) = (tx.clone(), tx.clone(), &mut output, &mut diag);
        spawn_pipe(scope, 0, fail_spawn_at, move || {
            drop(t1.send(input.into_iter().try_for_each(|u| stdin.write_all(u))));
        })?;
        spawn_pipe(scope, 1, fail_spawn_at, move || {
            let res = stdout
                .take(limit as u64 + 1)
                .read_to_end(out_ref)
                .and_then(|n| {
                    (n <= limit)
                        .then_some(())
                        .ok_or_else(|| io::Error::other("FFmpeg output limit exceeded"))
                });
            drop(t2.send(res));
        })?;
        spawn_pipe(scope, 2, fail_spawn_at, move || {
            let res = stderr
                .by_ref()
                .take(65536)
                .read_to_end(diag_ref)
                .and_then(|_| io::copy(&mut stderr, &mut io::sink()).map(|_| ()));
            drop(tx.send(res));
        })?;
        for _ in 0..3 {
            rx.recv_timeout(timeout.saturating_sub(start.elapsed()))
                .ok()
                .ok_or_else(timed_out)??;
        }
        while start.elapsed() < timeout {
            if let Some(status) = child.0.try_wait()? {
                return Ok(status);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(timed_out())
    })?;
    status
        .success()
        .then_some(output)
        .ok_or_else(|| DecodeError::Ffmpeg(format!("{status}: {}", String::from_utf8_lossy(&diag))))
}

fn check_sequence_headers(unit: &[u8], checked: &mut Vec<u8>) -> Result<(), DecodeError> {
    let mut starts = unit
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| (w == [0, 0, 1]).then_some(i))
        .peekable();
    while let Some(s) = starts.next() {
        let nal = &unit[s + 3..starts.peek().copied().unwrap_or(unit.len())];
        if nal.len() < 2 || (nal[0] >> 1) & 63 != 33 {
            continue;
        }
        // Only the prefix through sub-layer ordering is needed; bound both parsing and cache size.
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

fn ue(bits: &mut impl Iterator<Item = u8>) -> Option<u32> {
    let zeros = bits.position(|b| b != 0)?;
    (zeros < 32)
        .then(|| (0..zeros).try_fold(1_u32, |v, _| Some(v * 2 + u32::from(bits.next()?))))
        .flatten()
        .map(|v| v - 1)
}

// H.265 §7.3.2.2.1. Rerun rejects x265 lossless level 255 and reports only the highest layer.
fn sps_reorders(payload: &[u8]) -> Option<bool> {
    let layers = (payload.first()? >> 1) & 7;
    (layers <= 6).then_some(())?;
    let mut bits = payload
        .iter()
        .enumerate()
        .filter(|&(i, _)| i < 2 || payload[i - 2..=i] != [0, 0, 3])
        .flat_map(|(_, b)| (0..8).rev().map(move |i| (b >> i) & 1))
        .skip(8 + 96);
    if layers > 0 {
        let mut skip = 2 * u32::from(8 - layers);
        for _ in 0..layers {
            skip += 88 * u32::from(bits.next()?) + 8 * u32::from(bits.next()?);
        }
        bits.nth(skip as usize - 1)?;
    }
    ue(&mut bits)?;
    let chroma = ue(&mut bits)?;
    if chroma == 3 {
        bits.next()?;
    }
    ue(&mut bits)?;
    ue(&mut bits)?;
    for _ in 0..if bits.next()? == 0 { 3 } else { 7 } {
        ue(&mut bits)?;
    }
    for _ in if bits.next()? == 0 { layers } else { 0 }..=layers {
        ue(&mut bits)?;
        if ue(&mut bits)? != 0 {
            return Some(true);
        }
        ue(&mut bits)?;
    }
    Some(false)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn second_pipe_spawn_failure_returns_error_and_reaps_child() {
        let big = vec![0; 1024 * 1024];
        let mut cmd = Command::new("sleep");
        cmd.arg("30");
        let mut pid = 0;
        let err = run_inner(
            &mut cmd,
            vec![big.as_slice()],
            Duration::from_secs(5),
            32,
            Some(1),
            Some(&mut pid),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::Io(_)), "{err}");
        let proc_dir = format!("/proc/{pid}");
        assert!(pid != 0 && !std::path::Path::new(&proc_dir).exists());
    }

    #[test]
    fn timeout_and_output_limits_bound_child() {
        let big = vec![0; 1024 * 1024];
        for (cmd, args, inp, ms, expect) in [
            ("sleep", &["30"][..], Some(big.as_slice()), 100, "timed out"),
            ("yes", &["data"], None, 5000, "output limit"),
        ] {
            let mut c = Command::new(cmd);
            c.args(args);
            let err = run(
                &mut c,
                inp.into_iter().collect(),
                Duration::from_millis(ms),
                32,
            )
            .unwrap_err()
            .to_string();
            assert!(err.contains(expect), "{err}");
        }
        let mut c = Command::new("sh");
        c.args(["-c", "head -c 1000000 /dev/zero >&2; exit 1"]);
        let err = run(&mut c, vec![], Duration::from_secs(5), 32).unwrap_err();
        assert!((65536..66000).contains(&err.to_string().len()));
    }
}
