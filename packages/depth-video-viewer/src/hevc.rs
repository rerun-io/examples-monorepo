//! Native H.265 decoding over a persistent `FFmpeg` process. Each sample must produce one picture.
use crate::decoder::{DecodeError, LumaFrame, Sample};
use re_viewer::external::parking_lot::Mutex;
use std::io::{self, BufRead as _, BufReader, Read as _, Write as _};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MAX_PIXELS: usize = 128 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 4096;
const STDERR_LIMIT: usize = 65536;
const DECODE_TIMEOUT: Duration = Duration::from_secs(30);
const EXIT_WAIT: Duration = Duration::from_millis(200);
// Appending an Access Unit Delimiter (NAL 35, pic_type=2) tells FFmpeg's raw HEVC parser that the
// current access unit is complete so it emits the decoded picture without waiting for the next one.
const FLUSH_AUD: [u8; 7] = [0, 0, 0, 1, 0x46, 0x01, 0x50];

pub struct HevcDecoder {
    session: Option<Session>,
    checked_sps: Vec<u8>,
    #[cfg(test)]
    spawns: u64,
}

impl HevcDecoder {
    pub const fn new() -> Self {
        Self {
            session: None,
            checked_sps: Vec::new(),
            #[cfg(test)]
            spawns: 0,
        }
    }

    pub const fn is_active(&self) -> bool {
        self.session.is_some()
    }

    #[cfg(test)]
    pub const fn spawns(&self) -> u64 {
        self.spawns
    }

    #[cfg(test)]
    pub fn pid(&self) -> Option<u32> {
        let session = self.session.as_ref()?;
        session.child.as_ref().map(Child::id)
    }

    pub fn decode<K, D: AsRef<[u8]>>(
        &mut self,
        samples: &[Sample<K, D>],
        restart: bool,
    ) -> Result<LumaFrame, DecodeError> {
        re_tracing::profile_function!();
        let mut sps_changed = false;
        for sample in samples {
            let unit = sample.data.as_ref();
            sps_changed |= check_sequence_headers(unit, &mut self.checked_sps)?;
            if count_pictures(unit) != 1 {
                return Err(DecodeError::Ffmpeg(
                    "expected one complete Y4M frame".into(),
                ));
            }
        }
        // A new SPS may change dimensions or pixel format, which Y4M declares only once per stream.
        // Non-IDR IRAPs (CRA/BLA) also need a clean decoder state so leading pictures do not reference old DPB entries.
        if sps_changed || (restart && !is_idr(samples[0].data.as_ref())) {
            self.session = None;
        }
        let reused = self.session.is_some();
        match self.decode_prefix(samples) {
            Ok(frame) => Ok(frame),
            Err(_) if reused && restart => self.decode_prefix(samples),
            Err(err) => Err(err),
        }
    }

    fn decode_prefix<K, D: AsRef<[u8]>>(
        &mut self,
        samples: &[Sample<K, D>],
    ) -> Result<LumaFrame, DecodeError> {
        if self.session.is_none() {
            self.session = Some(Session::spawn_ffmpeg()?);
            #[cfg(test)]
            {
                self.spawns += 1;
            }
        }
        let mut last = None;
        for sample in samples {
            let unit = sample.data.as_ref();
            let res = self
                .session
                .as_mut()
                .expect("session spawned above")
                .decode_unit(unit, DECODE_TIMEOUT);
            match res {
                Ok(frame) => last = Some(frame),
                Err(err) => {
                    let err = match self.session.take() {
                        Some(session) => session.finish_err(err),
                        None => err.into_decode_error(),
                    };
                    return Err(err);
                }
            }
        }
        last.ok_or_else(|| DecodeError::Ffmpeg("expected one complete Y4M frame".into()))
    }
}

enum StreamError {
    /// Explicit protocol, limit, or timeout error: kill the child and preserve this error.
    Protocol(DecodeError),
    /// The child closed stdout or logged a fatal error: close stdin and report exit status + stderr.
    ChildFailed,
}

impl StreamError {
    fn into_decode_error(self) -> DecodeError {
        match self {
            Self::Protocol(err) => err,
            Self::ChildFailed => DecodeError::Ffmpeg("expected one complete Y4M frame".into()),
        }
    }
}

struct Y4mFormat {
    width: u32,
    height: u32,
    bit_depth: u8,
    luma_bytes: usize,
    uv_bytes: usize,
}

impl Y4mFormat {
    fn parse(line: &[u8]) -> Result<Self, DecodeError> {
        let bad = || DecodeError::Ffmpeg("expected one complete Y4M frame".into());
        let header = std::str::from_utf8(line).ok().ok_or_else(bad)?;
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
        let luma_bytes = pixels * bpp;
        let uv_bytes = usize::from(chroma) * w.div_ceil(2) * h.div_ceil(2) * 2 * bpp;
        Ok(Self {
            width,
            height,
            bit_depth,
            luma_bytes,
            uv_bytes,
        })
    }
}

#[cfg(test)]
pub fn y4m_luma(output: &[u8]) -> Result<LumaFrame, DecodeError> {
    let bad = || DecodeError::Ffmpeg("expected one complete Y4M frame".into());
    let i = output.iter().position(|&b| b == b'\n').ok_or_else(bad)?;
    let fmt = Y4mFormat::parse(&output[..i])?;
    let data = output[i + 1..].strip_prefix(b"FRAME\n").ok_or_else(bad)?;
    if data.len() != fmt.luma_bytes + fmt.uv_bytes {
        return Err(bad());
    }
    Ok(LumaFrame {
        width: fmt.width,
        height: fmt.height,
        bit_depth: fmt.bit_depth,
        data: data[..fmt.luma_bytes].to_vec().into(),
    })
}

fn read_bounded_line(
    reader: &mut impl io::BufRead,
    buf: &mut Vec<u8>,
    limit: usize,
) -> Result<bool, DecodeError> {
    buf.clear();
    let n = reader.take(limit as u64 + 1).read_until(b'\n', buf)?;
    if n == 0 {
        return Ok(false);
    }
    if buf.len() > limit {
        return Err(DecodeError::Ffmpeg("FFmpeg output limit exceeded".into()));
    }
    if buf.last() != Some(&b'\n') {
        return Err(DecodeError::Ffmpeg(
            "expected one complete Y4M frame".into(),
        ));
    }
    Ok(true)
}

fn read_y4m_stream(
    stdout: std::process::ChildStdout,
    frame_tx: &mpsc::SyncSender<Result<LumaFrame, StreamError>>,
) {
    let mut reader = BufReader::new(stdout);
    let mut line = Vec::with_capacity(128);
    let fmt = match read_bounded_line(&mut reader, &mut line, MAX_LINE_BYTES) {
        Ok(true) => match Y4mFormat::parse(&line[..line.len() - 1]) {
            Ok(fmt) => fmt,
            Err(err) => {
                drop(frame_tx.send(Err(StreamError::Protocol(err))));
                return;
            }
        },
        Ok(false) => return,
        Err(err) => {
            drop(frame_tx.send(Err(StreamError::Protocol(err))));
            return;
        }
    };
    loop {
        match read_bounded_line(&mut reader, &mut line, MAX_LINE_BYTES) {
            Ok(true) => {}
            Ok(false) => return,
            Err(err) => {
                drop(frame_tx.send(Err(StreamError::Protocol(err))));
                return;
            }
        }
        if line != b"FRAME\n" {
            drop(frame_tx.send(Err(StreamError::Protocol(DecodeError::Ffmpeg(
                "expected one complete Y4M frame".into(),
            )))));
            return;
        }
        let mut luma = vec![0_u8; fmt.luma_bytes];
        if reader.read_exact(&mut luma).is_err() {
            return;
        }
        if fmt.uv_bytes > 0 {
            let copied = io::copy(
                &mut reader.by_ref().take(fmt.uv_bytes as u64),
                &mut io::sink(),
            );
            if !matches!(copied, Ok(n) if n == fmt.uv_bytes as u64) {
                return;
            }
        }
        let frame = LumaFrame {
            width: fmt.width,
            height: fmt.height,
            bit_depth: fmt.bit_depth,
            data: luma.into(),
        };
        if frame_tx.send(Ok(frame)).is_err() {
            return;
        }
    }
}

fn read_stderr_stream(
    mut stderr: std::process::ChildStderr,
    abort_tx: Option<&mpsc::SyncSender<Result<LumaFrame, StreamError>>>,
) -> Vec<u8> {
    let mut diag = Vec::new();
    let mut chunk = [0_u8; 4096];
    let mut signaled = false;
    while let Ok(n) = stderr.read(&mut chunk) {
        if n == 0 {
            break;
        }
        let remaining = STDERR_LIMIT.saturating_sub(diag.len());
        if remaining > 0 {
            diag.extend_from_slice(&chunk[..n.min(remaining)]);
        }
        // Under `-v error -xerror -err_detect explode`, FFmpeg terminates its decoder thread on
        // corrupt samples while its demuxer thread stays blocked on stdin; wake the caller at once.
        if !signaled && let Some(tx) = abort_tx {
            signaled = true;
            drop(tx.try_send(Err(StreamError::ChildFailed)));
        }
    }
    diag
}

#[cfg(test)]
thread_local! {
    static FAIL_SPAWN_AT: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    static LAST_PID: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn spawn_pipe<T: Send + 'static>(
    #[cfg_attr(not(test), expect(unused_variables))] index: u8,
    name: &'static str,
    f: impl FnOnce() -> T + Send + 'static,
) -> io::Result<JoinHandle<T>> {
    #[cfg(test)]
    if FAIL_SPAWN_AT.get() == Some(index) {
        return Err(io::Error::other(format!(
            "injected pipe spawn failure #{index}"
        )));
    }
    std::thread::Builder::new().name(name.into()).spawn(f)
}

struct Session {
    child: Option<Child>,
    write_tx: Option<mpsc::SyncSender<Vec<u8>>>,
    // `mpsc::Receiver` is `!Sync`, while `StreamCache` must be `Sync`; `get_mut` avoids locking.
    frame_rx: Option<Mutex<mpsc::Receiver<Result<LumaFrame, StreamError>>>>,
    writer: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<Vec<u8>>>,
    sent_any: bool,
}

impl Session {
    fn spawn_ffmpeg() -> Result<Self, DecodeError> {
        re_tracing::profile_function!();
        // Keep probe minimal without `-fflags nobuffer` (which discards the probed first IDR packet).
        // `-threads 1 -flags low_delay` eliminates frame-thread buffering so each AU yields one picture at once.
        let args = format!(
            "-v error -nostdin -xerror -err_detect explode -noauto_conversion_filters -max_pixels {MAX_PIXELS} \
             -probesize 32 -analyzeduration 0 -flags low_delay -threads 1 -f hevc -i pipe:0 \
             -fps_mode passthrough -strict -1 -flush_packets 1 -f yuv4mpegpipe pipe:1"
        );
        let mut cmd = Command::new("ffmpeg");
        cmd.args(args.split_whitespace());
        Self::spawn(&mut cmd, true)
    }

    fn spawn(cmd: &mut Command, abort_on_stderr: bool) -> Result<Self, DecodeError> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        #[cfg(test)]
        LAST_PID.set(child.id());
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let (write_tx, write_rx) = mpsc::sync_channel::<Vec<u8>>(1);
        let (frame_tx, frame_rx) = mpsc::sync_channel::<Result<LumaFrame, StreamError>>(1);
        let abort_tx = abort_on_stderr.then(|| frame_tx.clone());
        // Construct `Self` before spawning threads so `Drop` always kills and reaps the child on error.
        let mut session = Self {
            child: Some(child),
            write_tx: Some(write_tx),
            frame_rx: Some(Mutex::new(frame_rx)),
            writer: None,
            reader: None,
            stderr_thread: None,
            sent_any: false,
        };
        session.writer = Some(spawn_pipe(0, "depth-hevc-stdin", move || {
            while let Ok(buf) = write_rx.recv() {
                if stdin.write_all(&buf).is_err() || stdin.flush().is_err() {
                    break;
                }
            }
        })?);
        session.reader = Some(spawn_pipe(1, "depth-hevc-stdout", move || {
            read_y4m_stream(stdout, &frame_tx);
        })?);
        session.stderr_thread = Some(spawn_pipe(2, "depth-hevc-stderr", move || {
            read_stderr_stream(stderr, abort_tx.as_ref())
        })?);
        Ok(session)
    }

    fn decode_unit(&mut self, unit: &[u8], timeout: Duration) -> Result<LumaFrame, StreamError> {
        re_tracing::profile_function!();
        let body = if self.sent_any {
            strip_leading_aud(unit)
        } else {
            unit
        };
        let mut payload = Vec::with_capacity(body.len() + FLUSH_AUD.len());
        payload.extend_from_slice(body);
        payload.extend_from_slice(&FLUSH_AUD);
        self.sent_any = true;

        let write_tx = self.write_tx.as_ref().expect("active writer");
        drop(write_tx.send(payload));
        let frame_rx = self.frame_rx.as_mut().expect("active reader").get_mut();
        match frame_rx.recv_timeout(timeout) {
            Ok(res) => res,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(StreamError::Protocol(
                DecodeError::Ffmpeg("decode timed out".into()),
            )),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(StreamError::ChildFailed),
        }
    }

    fn finish_err(mut self, err: StreamError) -> DecodeError {
        let StreamError::ChildFailed = err else {
            return err.into_decode_error();
        };
        self.write_tx = None;
        self.frame_rx = None;
        let status = self.child.take().and_then(|mut child| {
            let start = Instant::now();
            while start.elapsed() < EXIT_WAIT {
                match child.try_wait() {
                    Ok(Some(status)) => return Some(status),
                    Ok(None) => std::thread::sleep(Duration::from_millis(1)),
                    Err(_) => break,
                }
            }
            drop(child.kill());
            child.wait().ok()
        });
        let _ = self.writer.take().map(JoinHandle::join);
        let _ = self.reader.take().map(JoinHandle::join);
        let diag = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if let Some(status) = status
            && (!status.success() || !diag.is_empty())
        {
            return DecodeError::Ffmpeg(format!("{status}: {}", String::from_utf8_lossy(&diag)));
        }
        StreamError::ChildFailed.into_decode_error()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.write_tx = None;
        self.frame_rx = None;
        if let Some(mut child) = self.child.take() {
            drop(child.kill());
            drop(child.wait());
        }
        let _ = self.writer.take().map(JoinHandle::join);
        let _ = self.reader.take().map(JoinHandle::join);
        let _ = self.stderr_thread.take().map(JoinHandle::join);
    }
}

fn is_idr(unit: &[u8]) -> bool {
    unit.windows(5)
        .any(|n| n[..3] == [0, 0, 1] && matches!((n[3] >> 1) & 63, 19 | 20))
}

fn count_pictures(unit: &[u8]) -> usize {
    // H.265 §7.4.7.1: each coded picture has exactly one VCL NAL (type 0..=31) with
    // first_slice_segment_in_pic_flag (the top bit of the slice header) set.
    unit.windows(3)
        .enumerate()
        .filter(|&(i, w)| {
            w == [0, 0, 1]
                && unit.get(i + 5).is_some_and(|&b| {
                    let nal_type = (unit[i + 3] >> 1) & 63;
                    nal_type <= 31 && (b & 0x80) != 0
                })
        })
        .count()
}

fn strip_leading_aud(mut unit: &[u8]) -> &[u8] {
    // After writing `FLUSH_AUD`, a sample's own leading AUD would create an empty access unit.
    loop {
        let sc = if unit.starts_with(&[0, 0, 0, 1]) {
            4
        } else if unit.starts_with(&[0, 0, 1]) {
            3
        } else {
            return unit;
        };
        if unit.get(sc).is_some_and(|&h| (h >> 1) & 63 == 35) {
            let rest = &unit[sc + 1..];
            let Some(rel) = rest.windows(3).position(|w| w == [0, 0, 1]) else {
                return &[];
            };
            let next = sc + 1 + rel;
            unit = if next > sc + 1 && unit[next - 1] == 0 {
                &unit[next - 1..]
            } else {
                &unit[next..]
            };
        } else {
            return unit;
        }
    }
}

fn check_sequence_headers(unit: &[u8], checked: &mut Vec<u8>) -> Result<bool, DecodeError> {
    let mut changed = false;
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
                if !checked.is_empty() {
                    changed = true;
                }
                checked.clear();
                checked.extend_from_slice(prefix);
            }
            Some(true) => return Err(DecodeError::Ffmpeg("H.265 stream uses B-frame reordering (sps_max_num_reorder_pics > 0); re-encode losslessly with bframes=0".into())),
            None => return Err(DecodeError::Ffmpeg("invalid H.265 sequence parameter set".into())),
        }
    }
    Ok(changed)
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
        let mut cmd = Command::new("sleep");
        cmd.arg("30");
        LAST_PID.set(0);
        FAIL_SPAWN_AT.set(Some(1));
        let err = Session::spawn(&mut cmd, false).err().unwrap();
        FAIL_SPAWN_AT.set(None);
        let pid = LAST_PID.get();
        assert!(matches!(err, DecodeError::Io(_)), "{err}");
        let proc_dir = format!("/proc/{pid}");
        assert!(pid != 0 && !std::path::Path::new(&proc_dir).exists());
    }

    #[test]
    fn timeout_and_output_limits_bound_child() {
        let big = vec![0; 1024 * 1024];
        for (cmd, args, inp, ms, expect) in [
            ("sleep", &["30"][..], big.as_slice(), 100, "timed out"),
            (
                "sh",
                &["-c", "tr '\\0' 'a' < /dev/zero | head -c 100000"][..],
                &[][..],
                5000,
                "output limit",
            ),
            ("yes", &["data"][..], &[][..], 5000, "one complete Y4M"),
        ] {
            let mut c = Command::new(cmd);
            c.args(args);
            let mut s = Session::spawn(&mut c, false).unwrap();
            let err = s.decode_unit(inp, Duration::from_millis(ms)).err().unwrap();
            let err = s.finish_err(err).to_string();
            assert!(err.contains(expect), "{err}");
        }
        let mut c = Command::new("sh");
        c.args(["-c", "head -c 1000000 /dev/zero >&2; exit 1"]);
        let mut s = Session::spawn(&mut c, false).unwrap();
        let err = s.decode_unit(&[], Duration::from_secs(5)).err().unwrap();
        let err = s.finish_err(err);
        assert!((65536..66000).contains(&err.to_string().len()));
    }
}
