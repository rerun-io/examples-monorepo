//! A clip read over HTTP from the host's transport proxy (`apple/host/clip_server.py`), so the device runs the SLAM
//! on a catalog segment without a copy on disk. Plain HTTP/1.1 over `std::net`: the proxy is on the tailnet, needs no
//! TLS, and one GET per file or frame chunk keeps the client to a few lines.

use crate::clip::{Clip, FrameReader, parse_imu};
use crate::replay::ReplayInput;
use std::io::{BufRead as _, BufReader, Read, Write as _};
use std::net::TcpStream;
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::Duration;

/// Frames per GET: 30 frames of 640x480 are 9 MB, half a second of 60 Hz video.
const CHUNK_FRAMES: usize = 30;
/// Chunks fetched ahead of the estimator.
const PREFETCH_CHUNKS: usize = 4;

/// `http://host:port` -> `host:port` (port 80 by default).
pub fn authority(base: &str) -> Result<String, String> {
    let rest = base
        .strip_prefix("http://")
        .ok_or_else(|| format!("stream url {base:?}: only http:// is served by the clip proxy"))?;
    let host = rest.trim_end_matches('/');
    if host.is_empty() || host.contains('/') {
        return Err(format!("stream url {base:?}: expected http://host[:port]"));
    }
    Ok(if host.contains(':') {
        host.to_owned()
    } else {
        format!("{host}:80")
    })
}

/// One GET; the body of a 200 response.
pub fn get(authority: &str, path: &str) -> Result<Vec<u8>, String> {
    let fail = |what: &str| format!("GET http://{authority}{path}: {what}");
    let mut stream = TcpStream::connect(authority).map_err(|e| fail(&e.to_string()))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .map_err(|e| fail(&e.to_string()))?;
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n"
    )
    .map_err(|e| fail(&e.to_string()))?;
    let mut reader = BufReader::with_capacity(1 << 20, stream);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| fail(&e.to_string()))?;
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| fail(&format!("bad status line {line:?}")))?;
    let mut length: Option<usize> = None;
    loop {
        line.clear();
        reader
            .read_line(&mut line)
            .map_err(|e| fail(&e.to_string()))?;
        let header = line.trim_end();
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().ok();
        }
    }
    let mut body = Vec::new();
    match length {
        Some(n) => {
            body.resize(n, 0);
            reader
                .read_exact(&mut body)
                .map_err(|e| fail(&e.to_string()))?;
        }
        None => {
            reader
                .read_to_end(&mut body)
                .map_err(|e| fail(&e.to_string()))?;
        }
    }
    if status != 200 {
        return Err(fail(&format!(
            "status {status}: {}",
            String::from_utf8_lossy(&body).trim()
        )));
    }
    Ok(body)
}

fn get_text(authority: &str, path: &str) -> Result<String, String> {
    String::from_utf8(get(authority, path)?).map_err(|_| format!("GET {path}: not UTF-8"))
}

/// The frames of a clip as one byte stream, fetched in chunks on a background thread.
pub struct HttpFrames {
    chunks: Receiver<Result<Vec<u8>, String>>,
    current: Vec<u8>,
    offset: usize,
}

impl HttpFrames {
    pub fn spawn(authority: String, segment: String, framesets: usize) -> Self {
        let (sender, chunks) = sync_channel(PREFETCH_CHUNKS);
        std::thread::spawn(move || {
            for start in (0..framesets).step_by(CHUNK_FRAMES) {
                let count = CHUNK_FRAMES.min(framesets - start);
                let chunk = get(
                    &authority,
                    &format!("/clip/{segment}/frames?start={start}&count={count}"),
                );
                let failed = chunk.is_err();
                if sender.send(chunk).is_err() || failed {
                    return;
                }
            }
        });
        Self {
            chunks,
            current: Vec::new(),
            offset: 0,
        }
    }
}

impl Read for HttpFrames {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.offset == self.current.len() {
            match self.chunks.recv() {
                Ok(Ok(chunk)) => {
                    self.current = chunk;
                    self.offset = 0;
                }
                Ok(Err(error)) => return Err(std::io::Error::other(error)),
                Err(_) => return Ok(0),
            }
        }
        let n = buf.len().min(self.current.len() - self.offset);
        buf[..n].copy_from_slice(&self.current[self.offset..self.offset + n]);
        self.offset += n;
        Ok(n)
    }
}

/// The clip's files from the proxy, the frames streamed. The config stays local (it ships with the app).
pub fn load(
    base_url: &str,
    segment: &str,
    config_json: String,
) -> Result<ReplayInput<HttpFrames>, String> {
    let authority = authority(base_url)?;
    let clip: Clip = serde_json::from_str(&get_text(
        &authority,
        &format!("/clip/{segment}/clip.json"),
    )?)
    .map_err(|error| format!("clip.json: {error}"))?;
    let calibration_json = get_text(&authority, &format!("/clip/{segment}/calib.json"))?;
    let imu = parse_imu(&get_text(&authority, &format!("/clip/{segment}/imu.csv"))?)?;
    let bytes = clip.frameset_bytes();
    let frames = FrameReader::new(
        HttpFrames::spawn(authority, segment.to_owned(), clip.framesets),
        bytes,
    );
    Ok(ReplayInput {
        clip,
        calibration_json,
        config_json,
        imu,
        frames,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// A server answering each connection from `respond(path)`; returns its base URL.
    fn serve(respond: fn(&str) -> (u16, Vec<u8>)) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap() > 2 {
                    line.clear();
                }
                let path = first.split_whitespace().nth(1).unwrap().to_owned();
                let (status, body) = respond(&path);
                write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        format!("http://{address}")
    }

    fn frames(path: &str) -> (u16, Vec<u8>) {
        // Two-byte frames whose bytes are the frame index; 70 frames in the clip.
        let query = path.split_once('?').map(|(_, q)| q).unwrap_or("");
        let value = |key: &str| -> usize {
            query
                .split('&')
                .find_map(|kv| kv.strip_prefix(key))
                .unwrap()
                .parse()
                .unwrap()
        };
        if path.ends_with("clip.json") {
            return (200, br#"{"segment_id":"s","num_cameras":1,"framesets":70,"frame_t_ns":[],"resolution_wh":[[2,1]]}"#.to_vec());
        }
        if !path.contains("/frames?") {
            return (404, b"no".to_vec());
        }
        let (start, count) = (value("start="), value("count="));
        (
            200,
            (start..start + count)
                .flat_map(|i| [i as u8, i as u8])
                .collect(),
        )
    }

    #[test]
    fn urls_name_host_and_port() {
        assert_eq!(
            authority("http://pablo-dl-server:8790/").unwrap(),
            "pablo-dl-server:8790"
        );
        assert_eq!(authority("http://h").unwrap(), "h:80");
        assert!(authority("https://h:1").is_err());
        assert!(authority("http://h:1/clip").is_err());
    }

    #[test]
    fn a_get_returns_the_body_and_an_error_status_is_an_error() {
        let base = serve(frames);
        let host = authority(&base).unwrap();
        assert!(get(&host, "/clip/s/clip.json").unwrap().starts_with(b"{"));
        let error = get(&host, "/clip/s/imu.csv").unwrap_err();
        assert!(error.contains("status 404"), "{error}");
    }

    #[test]
    fn streamed_frames_arrive_in_order_across_chunks() {
        let base = serve(frames);
        let mut reader = FrameReader::new(
            HttpFrames::spawn(authority(&base).unwrap(), "s".into(), 70),
            2,
        );
        for frame in 0..70 {
            let (current, _) = reader.pair(frame, false).unwrap();
            assert_eq!(current, &[frame as u8, frame as u8][..]);
        }
        assert!(reader.pair(70, false).is_err());
    }
}
