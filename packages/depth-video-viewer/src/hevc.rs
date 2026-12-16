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

fn bad_y4m() -> DecodeError {
    DecodeError::Ffmpeg("expected one complete Y4M frame".into())
}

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

    #[cfg(test)]
    pub const fn spawns(&self) -> u64 {
        self.spawns
    }

    #[cfg(test)]
    pub fn pid(&self) -> Option<u32> {
        self.session.as_ref()?.child.id()
    }

    pub fn decode<K, D: AsRef<[u8]>>(
        &mut self,
        samples: &[Sample<K, D>],
        restart: bool,
    ) -> Result<LumaFrame, DecodeError> {
        re_tracing::profile_function!();
        let mut infos = samples
            .iter()
            .map(|s| inspect_unit(s.data.as_ref(), &mut self.checked_sps));
        let first = infos.next().ok_or_else(bad_y4m)??;
        let mut sps_changed = first.sps_changed;
        for info in infos {
            sps_changed |= info?.sps_changed;
        }
        // A new SPS may change dimensions or pixel format, which Y4M declares only once per stream.
        // Non-IDR IRAPs (CRA/BLA) need a clean decoder so leading pictures cannot reference old DPB entries.
        if sps_changed || (restart && !first.idr) {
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
        let mut session = if let Some(session) = self.session.take() {
            session
        } else {
            let session = Session::spawn_ffmpeg()?;
            #[cfg(test)]
            {
                self.spawns += 1;
            }
            session
        };
        let mut last = None;
        for sample in samples {
            match session.decode_unit(sample.data.as_ref(), DECODE_TIMEOUT) {
                Ok(frame) => last = Some(frame),
                Err(err) => return Err(session.finish_err(err)),
            }
        }
        self.session = Some(session);
        last.ok_or_else(bad_y4m)
    }
}

enum StreamError {
    Protocol(DecodeError),
    ChildFailed,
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
        let header = std::str::from_utf8(line).ok().ok_or_else(bad_y4m)?;
        let mut fields = header.split_whitespace();
        if fields.next() != Some("YUV4MPEG2") {
            return Err(bad_y4m());
        }
        let tag = |t| fields.clone().find_map(|s| s.strip_prefix(t));
        let parse_u32 = |t| {
            tag(t)
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or_else(bad_y4m)
        };
        let (width, height) = (parse_u32('W')?, parse_u32('H')?);
        let (bit_depth, chroma) = match tag('C').ok_or_else(bad_y4m)? {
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
            .ok_or_else(bad_y4m)?;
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
    let (tx, rx) = mpsc::sync_channel(2);
    read_y4m_stream(&mut io::Cursor::new(output), &tx)?;
    drop(tx);
    match (rx.recv(), rx.recv()) {
        (Ok(Ok(frame)), Err(_)) => Ok(frame),
        _ => Err(bad_y4m()),
    }
}

fn read_bounded_line(
    reader: &mut impl io::BufRead,
    buf: &mut Vec<u8>,
    limit: usize,
) -> Result<bool, DecodeError> {
    buf.clear();
    if reader.take(limit as u64 + 1).read_until(b'\n', buf)? == 0 {
        return Ok(false);
    }
    if buf.len() > limit {
        return Err(DecodeError::Ffmpeg("FFmpeg output limit exceeded".into()));
    }
    if buf.last() != Some(&b'\n') {
        return Err(bad_y4m());
    }
    Ok(true)
}

fn read_y4m_stream(
    reader: &mut impl io::BufRead,
    frame_tx: &mpsc::SyncSender<Result<LumaFrame, StreamError>>,
) -> Result<(), DecodeError> {
    let mut line = Vec::with_capacity(128);
    if !read_bounded_line(reader, &mut line, MAX_LINE_BYTES)? {
        return Ok(());
    }
    let fmt = Y4mFormat::parse(&line[..line.len() - 1])?;
    while read_bounded_line(reader, &mut line, MAX_LINE_BYTES)? {
        if line != b"FRAME\n" {
            return Err(bad_y4m());
        }
        let mut luma = vec![0_u8; fmt.luma_bytes];
        // A short read means ffmpeg died mid-frame; returning quietly lets `ChildFailed` report
        // ffmpeg's stderr instead of replacing it with a bare unexpected-EOF error.
        if reader.read_exact(&mut luma).is_err() {
            return Ok(());
        }
        let n = io::copy(
            &mut reader.by_ref().take(fmt.uv_bytes as u64),
            &mut io::sink(),
        )?;
        if n != fmt.uv_bytes as u64 {
            return Ok(());
        }
        let frame = LumaFrame {
            width: fmt.width,
            height: fmt.height,
            bit_depth: fmt.bit_depth,
            data: luma.into(),
        };
        if frame_tx.send(Ok(frame)).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

fn read_stderr_stream(
    mut stderr: std::process::ChildStderr,
    abort_tx: &mpsc::SyncSender<Result<LumaFrame, StreamError>>,
) -> Vec<u8> {
    let (mut diag, mut chunk, mut signaled) = (Vec::new(), [0_u8; 4096], false);
    while let Ok(n) = stderr.read(&mut chunk)
        && n > 0
    {
        let take = n.min(STDERR_LIMIT - diag.len());
        diag.extend_from_slice(&chunk[..take]);
        // Under `-v error -xerror -err_detect explode`, FFmpeg terminates its decoder thread on
        // corrupt samples while its demuxer thread stays blocked on stdin; wake the caller at once.
        if !signaled {
            signaled = true;
            drop(abort_tx.try_send(Err(StreamError::ChildFailed)));
        }
    }
    diag
}

/// Owns a spawned child process and guarantees kill + reap on drop, even if pipe thread setup fails.
struct ChildGuard(Option<Child>);

impl ChildGuard {
    const fn new(child: Child) -> Self {
        Self(Some(child))
    }

    #[cfg(test)]
    fn id(&self) -> Option<u32> {
        self.0.as_ref().map(Child::id)
    }

    fn wait_or_kill(mut self, grace: Duration) -> Option<std::process::ExitStatus> {
        let mut child = self.0.take()?;
        let start = Instant::now();
        while start.elapsed() < grace {
            match child.try_wait() {
                Ok(Some(status)) => return Some(status),
                Ok(None) => std::thread::sleep(Duration::from_millis(1)),
                Err(_) => break,
            }
        }
        drop(child.kill());
        child.wait().ok()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            drop(child.kill());
            drop(child.wait());
        }
    }
}

// Field drop order matters: close the channels first so pipe threads unblock, then reap `child`.
struct Session {
    write_tx: mpsc::SyncSender<Vec<u8>>,
    // `mpsc::Receiver` is `!Sync`, while `StreamCache` must be `Sync`; `get_mut` avoids locking.
    frame_rx: Mutex<mpsc::Receiver<Result<LumaFrame, StreamError>>>,
    child: ChildGuard,
    writer: JoinHandle<()>,
    reader: JoinHandle<()>,
    stderr_thread: JoinHandle<Vec<u8>>,
}

impl Session {
    fn spawn_ffmpeg() -> Result<Self, DecodeError> {
        re_tracing::profile_function!();
        // Keep probe minimal without `-fflags nobuffer` (which discards the probed first IDR packet).
        // `-flags low_delay -threads 1` removes frame-thread buffering so each AU yields one picture at once.
        let args = format!(
            "-v error -nostdin -xerror -err_detect explode -noauto_conversion_filters -max_pixels {MAX_PIXELS} \
             -probesize 32 -analyzeduration 0 -flags low_delay -threads 1 -f hevc -i pipe:0 \
             -fps_mode passthrough -strict -1 -flush_packets 1 -f yuv4mpegpipe pipe:1"
        );
        let mut cmd = Command::new("ffmpeg");
        cmd.args(args.split_whitespace());
        Self::spawn(&mut cmd)
    }

    fn spawn(cmd: &mut Command) -> Result<Self, DecodeError> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let child = ChildGuard::new(child);
        let (write_tx, write_rx) = mpsc::sync_channel::<Vec<u8>>(1);
        let (frame_tx, frame_rx) = mpsc::sync_channel::<Result<LumaFrame, StreamError>>(1);
        let abort_tx = frame_tx.clone();
        let writer = std::thread::Builder::new()
            .name("depth-hevc-stdin".into())
            .spawn(move || {
                while let Ok(buf) = write_rx.recv() {
                    if stdin.write_all(&buf).is_err() || stdin.flush().is_err() {
                        break;
                    }
                }
            })?;
        let reader = std::thread::Builder::new()
            .name("depth-hevc-stdout".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                if let Err(err) = read_y4m_stream(&mut reader, &frame_tx) {
                    drop(frame_tx.send(Err(StreamError::Protocol(err))));
                }
            })?;
        let stderr_thread = std::thread::Builder::new()
            .name("depth-hevc-stderr".into())
            .spawn(move || read_stderr_stream(stderr, &abort_tx))?;
        Ok(Self {
            write_tx,
            frame_rx: Mutex::new(frame_rx),
            child,
            writer,
            reader,
            stderr_thread,
        })
    }

    fn decode_unit(&mut self, unit: &[u8], timeout: Duration) -> Result<LumaFrame, StreamError> {
        re_tracing::profile_function!();
        if self.write_tx.send([unit, &FLUSH_AUD].concat()).is_err() {
            return Err(StreamError::ChildFailed);
        }
        match self.frame_rx.get_mut().recv_timeout(timeout) {
            Ok(res) => res,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(StreamError::Protocol(
                DecodeError::Ffmpeg("decode timed out".into()),
            )),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(StreamError::ChildFailed),
        }
    }

    fn finish_err(self, err: StreamError) -> DecodeError {
        match err {
            StreamError::Protocol(err) => err,
            StreamError::ChildFailed => {
                let (status, diag) = self.close(EXIT_WAIT);
                if let Some(status) = status
                    && (!status.success() || !diag.is_empty())
                {
                    DecodeError::Ffmpeg(format!("{status}: {}", String::from_utf8_lossy(&diag)))
                } else {
                    bad_y4m()
                }
            }
        }
    }

    fn close(self, grace: Duration) -> (Option<std::process::ExitStatus>, Vec<u8>) {
        let Self {
            write_tx,
            frame_rx,
            child,
            writer,
            reader,
            stderr_thread,
        } = self;
        drop(write_tx);
        drop(frame_rx);
        let status = child.wait_or_kill(grace);
        drop(writer.join());
        drop(reader.join());
        let diag = stderr_thread.join().unwrap_or_default();
        (status, diag)
    }
}

struct UnitInfo {
    sps_changed: bool,
    idr: bool,
}

fn inspect_unit(unit: &[u8], checked: &mut Vec<u8>) -> Result<UnitInfo, DecodeError> {
    let (mut sps_changed, mut idr, mut pictures) = (false, false, 0_usize);
    let mut starts = unit
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| (w == [0, 0, 1]).then_some(i))
        .peekable();
    while let Some(s) = starts.next() {
        let nal = &unit[s + 3..starts.peek().copied().unwrap_or(unit.len())];
        if nal.len() < 2 {
            continue;
        }
        let nal_type = (nal[0] >> 1) & 63;
        match nal_type {
            // H.265 §7.4.7.1: each coded picture has one VCL NAL with first_slice_segment_in_pic_flag set.
            0..=31 => {
                idr |= matches!(nal_type, 19 | 20);
                if nal.get(2).is_some_and(|&b| b & 0x80 != 0) {
                    pictures += 1;
                }
            }
            33 => {
                // Only the prefix through sub-layer ordering is needed; bound both parsing and cache size.
                let prefix = &nal[2..nal.len().min(1026)];
                if checked.is_empty() || prefix != checked.as_slice() {
                    match sps_reorders(prefix) {
                        Some(false) => {
                            sps_changed |= !checked.is_empty();
                            checked.clear();
                            checked.extend_from_slice(prefix);
                        }
                        Some(true) => {
                            return Err(DecodeError::Ffmpeg(
                                "H.265 stream uses B-frame reordering (sps_max_num_reorder_pics > 0); re-encode losslessly with bframes=0".into(),
                            ));
                        }
                        None => {
                            return Err(DecodeError::Ffmpeg(
                                "invalid H.265 sequence parameter set".into(),
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if pictures != 1 {
        return Err(DecodeError::Ffmpeg(
            "H.265 sample must hold exactly one picture".into(),
        ));
    }
    Ok(UnitInfo { sps_changed, idr })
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
    fn child_guard_drop_kills_and_reaps_child() {
        let child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let guard = ChildGuard::new(child);
        let pid = guard.id().unwrap();
        drop(guard);
        let proc_dir = format!("/proc/{pid}");
        assert!(!std::path::Path::new(&proc_dir).exists());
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
            let mut s = Session::spawn(&mut c).unwrap();
            let err = s.decode_unit(inp, Duration::from_millis(ms)).err().unwrap();
            let err = s.finish_err(err).to_string();
            assert!(err.contains(expect), "{err}");
        }
        let mut c = Command::new("sh");
        c.args(["-c", "head -c 1000000 /dev/zero >&2; exit 1"]);
        let mut s = Session::spawn(&mut c).unwrap();
        let err = s.decode_unit(&[], Duration::from_secs(5)).err().unwrap();
        let err = s.finish_err(err);
        assert!((65536..66000).contains(&err.to_string().len()));
    }
}
