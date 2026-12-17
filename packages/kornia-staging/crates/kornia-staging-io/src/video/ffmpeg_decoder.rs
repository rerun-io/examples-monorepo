//! Subprocess `ffmpeg` packet decoder (`PacketDecoder`) for codecs without an in-process CPU
//! decoder (such as Annex-B H.265 / HEVC on non-Apple Unix targets).
//!
//! Feeds Annex-B packets on `stdin` and parses `yuv4mpegpipe` (`Y4M`) on `stdout` from a
//! background reader thread so writing packets never deadlocks against buffered output frames
//! and frame geometry + color range are read directly from the decoded stream without rescaling
//! native coded luma.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{
    Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError, channel, sync_channel,
};
use std::thread::JoinHandle;
use std::time::Duration;

use kornia_image::ImageSize;

use super::decoder::{ColorRange, DecodeError, PacketDecoder, PlaneCallback, validate_y_plane};

/// Bitstream format accepted by [`FfmpegDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfmpegCodec {
    /// Annex-B H.265 / HEVC (`-f hevc`).
    H265,
}

impl FfmpegCodec {
    fn input_format(self) -> &'static str {
        match self {
            Self::H265 => "hevc",
        }
    }
}

struct DecodedYPlane {
    y: Vec<u8>,
    size: ImageSize,
    range: ColorRange,
}

#[derive(Debug, Clone, Copy)]
struct Y4mHeader {
    size: ImageSize,
    uv_bytes: usize,
    range: ColorRange,
}

fn parse_y4m_header(line: &str) -> Result<Y4mHeader, DecodeError> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split(' ');
    if parts.next() != Some("YUV4MPEG2") {
        return Err(DecodeError::Other(format!(
            "ffmpeg y4m: unexpected header {trimmed:?}"
        )));
    }
    let mut width = 0usize;
    let mut height = 0usize;
    let mut chroma = "420";
    let mut range = ColorRange::Unknown;
    for tag in parts {
        if let Some(w) = tag.strip_prefix('W') {
            width = w
                .parse()
                .map_err(|_| DecodeError::Other(format!("ffmpeg y4m: bad width {tag:?}")))?;
        } else if let Some(h) = tag.strip_prefix('H') {
            height = h
                .parse()
                .map_err(|_| DecodeError::Other(format!("ffmpeg y4m: bad height {tag:?}")))?;
        } else if let Some(c) = tag.strip_prefix('C') {
            chroma = c;
        } else if let Some(r) = tag.strip_prefix("XCOLORRANGE=") {
            range = match r {
                "FULL" => ColorRange::Full,
                "LIMITED" => ColorRange::Limited,
                _ => ColorRange::Unknown,
            };
        }
    }
    if width == 0 || height == 0 {
        return Err(DecodeError::InvalidPlane);
    }
    let y_bytes = width
        .checked_mul(height)
        .ok_or(DecodeError::PlaneOverflow)?;
    let uv_bytes = if chroma.starts_with("420") {
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        cw.checked_mul(ch)
            .and_then(|n| n.checked_mul(2))
            .ok_or(DecodeError::PlaneOverflow)?
    } else if chroma.starts_with("422") {
        width
            .div_ceil(2)
            .checked_mul(height)
            .and_then(|n| n.checked_mul(2))
            .ok_or(DecodeError::PlaneOverflow)?
    } else if chroma.starts_with("444") {
        y_bytes.checked_mul(2).ok_or(DecodeError::PlaneOverflow)?
    } else if chroma.starts_with("mono") {
        0
    } else {
        return Err(DecodeError::Other(format!(
            "ffmpeg y4m: unsupported chroma format C{chroma}"
        )));
    };
    Ok(Y4mHeader {
        size: ImageSize { width, height },
        uv_bytes,
        range,
    })
}

fn read_y4m_stream<R: Read>(
    stdout: R,
    tx: Sender<Result<DecodedYPlane, DecodeError>>,
    recycle_rx: Receiver<Vec<u8>>,
) {
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => return,
        Ok(_) => {}
        Err(err) => {
            let _ = tx.send(Err(DecodeError::Other(format!(
                "ffmpeg y4m header read: {err}"
            ))));
            return;
        }
    }
    let header = match parse_y4m_header(&line) {
        Ok(h) => h,
        Err(err) => {
            let _ = tx.send(Err(err));
            return;
        }
    };
    let y_bytes = header.size.width * header.size.height;
    let mut uv_scratch = vec![0u8; header.uv_bytes];
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return,
            Ok(_) => {}
            Err(err) => {
                let _ = tx.send(Err(DecodeError::Other(format!(
                    "ffmpeg y4m frame header read: {err}"
                ))));
                return;
            }
        }
        if !line.starts_with("FRAME") {
            let _ = tx.send(Err(DecodeError::Other(format!(
                "ffmpeg y4m: expected FRAME header, got {:?}",
                line.trim_end()
            ))));
            return;
        }
        let mut y = recycle_rx
            .try_recv()
            .ok()
            .filter(|buf| buf.len() == y_bytes)
            .unwrap_or_else(|| vec![0u8; y_bytes]);
        if let Err(err) = reader.read_exact(&mut y) {
            let _ = tx.send(Err(DecodeError::Other(format!(
                "ffmpeg y4m Y plane read: {err}"
            ))));
            return;
        }
        if header.uv_bytes > 0 {
            if let Err(err) = reader.read_exact(&mut uv_scratch) {
                let _ = tx.send(Err(DecodeError::Other(format!(
                    "ffmpeg y4m chroma read: {err}"
                ))));
                return;
            }
        }
        if tx
            .send(Ok(DecodedYPlane {
                y,
                size: header.size,
                range: header.range,
            }))
            .is_err()
        {
            return;
        }
    }
}

/// Maximum packets submitted ahead of decoded frames before pacing against `ffmpeg` output.
const MAX_IN_FLIGHT_PACKETS: usize = 16;
/// Bounded wait used when pacing `stdin` against `stdout`; timing out lets callers keep feeding
/// packets if `ffmpeg` still needs more input (e.g., stream probing or leading non-IDR packets).
const PACE_TIMEOUT: Duration = Duration::from_millis(50);

/// Streaming `ffmpeg` subprocess packet decoder delivering native 8-bit luma planes via Y4M.
pub struct FfmpegDecoder {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Option<Receiver<Result<DecodedYPlane, DecodeError>>>,
    recycle_tx: SyncSender<Vec<u8>>,
    reader: Option<JoinHandle<()>>,
    stderr: Option<JoinHandle<String>>,
    packets_in: usize,
    frames_out: usize,
    flushed: bool,
}

impl FfmpegDecoder {
    /// Spawn `ffmpeg` from `PATH` configured to decode `codec` Annex-B packets to Y4M.
    ///
    /// # Errors
    /// Returns [`DecodeError::Other`] if `ffmpeg` cannot be spawned or its stdio pipes fail.
    pub fn open(codec: FfmpegCodec) -> Result<Self, DecodeError> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-flags",
                "low_delay",
                "-threads",
                "1",
                "-f",
                codec.input_format(),
                "-i",
                "pipe:0",
                "-f",
                "yuv4mpegpipe",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| {
                DecodeError::Other(format!(
                    "spawn ffmpeg for {} decode: {err}",
                    codec.input_format()
                ))
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| DecodeError::Other("ffmpeg stdin pipe unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DecodeError::Other("ffmpeg stdout pipe unavailable".into()))?;
        let stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| DecodeError::Other("ffmpeg stderr pipe unavailable".into()))?;
        let (tx, rx) = channel::<Result<DecodedYPlane, DecodeError>>();
        let (recycle_tx, recycle_rx) = sync_channel::<Vec<u8>>(MAX_IN_FLIGHT_PACKETS + 2);
        let reader = std::thread::Builder::new()
            .name("ks-ffmpeg-decode".into())
            .spawn(move || read_y4m_stream(stdout, tx, recycle_rx))
            .map_err(|err| DecodeError::Other(format!("spawn ffmpeg reader thread: {err}")))?;
        let stderr = std::thread::Builder::new()
            .name("ks-ffmpeg-stderr".into())
            .spawn(move || {
                let mut buf = String::new();
                let mut limited = stderr_pipe.take(4096);
                let _ = limited.read_to_string(&mut buf);
                buf
            })
            .map_err(|err| DecodeError::Other(format!("spawn ffmpeg stderr thread: {err}")))?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            rx: Some(rx),
            recycle_tx,
            reader: Some(reader),
            stderr: Some(stderr),
            packets_in: 0,
            frames_out: 0,
            flushed: false,
        })
    }

    fn emit_plane(
        &mut self,
        frame: DecodedYPlane,
        on_plane: PlaneCallback<'_>,
    ) -> Result<(), DecodeError> {
        validate_y_plane(&frame.y, frame.size, frame.size.width)?;
        let res = on_plane(&frame.y, frame.size, frame.size.width, frame.range);
        self.frames_out += 1;
        let _ = self.recycle_tx.try_send(frame.y);
        res
    }

    fn drain_ready(&mut self, on_plane: PlaneCallback<'_>) -> Result<(), DecodeError> {
        loop {
            let next = match self.rx.as_ref() {
                Some(rx) => rx.try_recv(),
                None => return Ok(()),
            };
            match next {
                Ok(Ok(frame)) => self.emit_plane(frame, on_plane)?,
                Ok(Err(err)) => return Err(err),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return Ok(()),
            }
        }
    }

    fn take_stderr(&mut self) -> String {
        self.stderr
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default()
            .trim()
            .to_owned()
    }
}

impl PacketDecoder for FfmpegDecoder {
    fn decode_packet(
        &mut self,
        packet: &[u8],
        _pts_ns: i64,
        on_plane: PlaneCallback<'_>,
    ) -> Result<(), DecodeError> {
        if let Some(stdin) = self.stdin.as_mut() {
            if let Err(err) = stdin.write_all(packet) {
                if err.kind() != io::ErrorKind::BrokenPipe {
                    return Err(DecodeError::Other(format!("ffmpeg stdin write: {err}")));
                }
            }
        }
        self.packets_in += 1;
        self.drain_ready(on_plane)?;
        // Only pace after the first frame is out so initial stream probing never stalls.
        if self.frames_out > 0
            && self.packets_in.saturating_sub(self.frames_out) >= MAX_IN_FLIGHT_PACKETS
        {
            if let Some(rx) = self.rx.as_ref() {
                match rx.recv_timeout(PACE_TIMEOUT) {
                    Ok(item) => {
                        self.emit_plane(item?, on_plane)?;
                        self.drain_ready(on_plane)?;
                    }
                    Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {}
                }
            }
        }
        Ok(())
    }

    fn flush(&mut self, on_plane: PlaneCallback<'_>) -> Result<(), DecodeError> {
        if self.flushed {
            return Ok(());
        }
        self.flushed = true;
        // Close stdin so ffmpeg flushes its DPB and closes stdout.
        self.stdin.take();
        while let Some(item) = self.rx.as_ref().and_then(|rx| rx.recv().ok()) {
            let frame = item?;
            self.emit_plane(frame, on_plane)?;
        }
        self.rx.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        let status = self
            .child
            .wait()
            .map_err(|err| DecodeError::Other(format!("wait for ffmpeg: {err}")))?;
        let stderr = self.take_stderr();
        if !status.success() {
            return Err(DecodeError::Other(if stderr.is_empty() {
                format!("ffmpeg exited with {status}")
            } else {
                format!("ffmpeg exited with {status}: {stderr}")
            }));
        }
        Ok(())
    }
}

impl Drop for FfmpegDecoder {
    fn drop(&mut self) {
        self.stdin.take();
        self.rx.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        if let Some(stderr) = self.stderr.take() {
            let _ = stderr.join();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::video::{AccessUnitSplitter, Codec};

    #[test]
    fn parses_y4m_headers_and_color_range() {
        let h = parse_y4m_header(
            "YUV4MPEG2 W544 H448 F25:1 Ip A0:0 C420mpeg2 XYSCSS=420MPEG2 XCOLORRANGE=LIMITED\n",
        )
        .unwrap();
        assert_eq!(
            h.size,
            ImageSize {
                width: 544,
                height: 448
            }
        );
        assert_eq!(h.uv_bytes, 544 * 448 / 2);
        assert_eq!(h.range, ColorRange::Limited);

        let full = parse_y4m_header("YUV4MPEG2 W16 H16 F30:1 C420 XCOLORRANGE=FULL\n").unwrap();
        assert_eq!(full.range, ColorRange::Full);
    }

    #[test]
    fn decodes_h265_packets_to_luma_planes() {
        const N_FRAMES: usize = 32; // > MAX_IN_FLIGHT_PACKETS to exercise steady-state pacing.
        let out = match Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=30",
                "-frames:v",
                "32",
                "-c:v",
                "libx265",
                "-pix_fmt",
                "yuv420p",
                "-x265-params",
                "bframes=0:keyint=15:repeat-headers=1:log-level=error",
                "-f",
                "hevc",
                "pipe:1",
            ])
            .output()
        {
            Ok(out) if out.status.success() => out,
            _ => return, // Skip cleanly on hosts without ffmpeg/libx265.
        };
        let mut splitter = AccessUnitSplitter::with_codec(Codec::H265);
        let mut aus = Vec::new();
        splitter.push(&out.stdout, &mut aus);
        if let Some(last) = splitter.finish() {
            aus.push(last);
        }
        assert_eq!(aus.len(), N_FRAMES);

        let mut dec = FfmpegDecoder::open(FfmpegCodec::H265).unwrap();
        let mut frames = 0usize;
        let mut on_plane = |y: &[u8], size: ImageSize, stride: usize, _range: ColorRange| {
            assert_eq!(size, ImageSize { width: 64, height: 48 });
            assert_eq!(stride, 64);
            assert_eq!(y.len(), 64 * 48);
            frames += 1;
            Ok(())
        };
        for (i, au) in aus.iter().enumerate() {
            dec.decode_packet(&au.data, i as i64 * 33_333_333, &mut on_plane)
                .unwrap();
        }
        dec.flush(&mut on_plane).unwrap();
        assert_eq!(frames, N_FRAMES);
    }
}
