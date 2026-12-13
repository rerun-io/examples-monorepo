//! Native twin of the node smoke test: same Session calls, same IMU feed rule.
//! Args: config profile calib imu.csv clip.json frames.u8 frames_in_file cameras_in_file use_cameras n_frames out.csv
#![allow(clippy::unwrap_used, clippy::expect_used)]
use std::io::{Read as _, Write as _};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let read = |p: &str| std::fs::read_to_string(p).unwrap();
    let profile = if a[2] == "-" {
        String::new()
    } else {
        read(&a[2])
    };
    let mut session = slam_rs_web::Session::new(&read(&a[1]), &profile, &read(&a[3])).unwrap();
    let imu: Vec<(i64, [f64; 6])> = read(&a[4])
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let v: Vec<f64> = f[1..7].iter().map(|x| x.parse().unwrap()).collect();
            (f[0].parse().unwrap(), [v[0], v[1], v[2], v[3], v[4], v[5]])
        })
        .collect();
    let clip: serde_json::Value = serde_json::from_str(&read(&a[5])).unwrap();
    let frame_t: Vec<i64> = clip["frame_t_ns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let (w, h) = {
        let r = &clip["resolution_wh"][0];
        (
            r[0].as_u64().unwrap() as usize,
            r[1].as_u64().unwrap() as usize,
        )
    };
    let mut input = std::fs::File::open(&a[6]).unwrap();
    let cams_in_file: usize = a[8].parse().unwrap();
    let use_cams: usize = a[9].parse().unwrap();
    let n: usize = a[10].parse::<usize>().unwrap().min(a[7].parse().unwrap());
    let size = w * h;
    let mut frames = vec![0; cams_in_file * size];
    let mut out = std::fs::File::create(&a[11]).unwrap();
    writeln!(out, "t_ns,status,tx,ty,tz,qx,qy,qz,qw,ms,vx,vy,vz").unwrap();
    // IMU lookahead (ms, env SLAM_IMU_LOOKAHEAD_MS, default 0 = the old rule):
    // a live page has the IMU up to the frame's delivery time, a few tens of
    // ms after capture, which a positive camera-IMU offset needs.
    let lookahead_ns: i64 = std::env::var("SLAM_IMU_LOOKAHEAD_MS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(0, |ms| (ms * 1e6) as i64);
    let mut cursor = 0usize;
    let mut total_ms = 0.0;
    let mut tracked = 0;
    for &t in frame_t.iter().take(n) {
        input.read_exact(&mut frames).unwrap();
        let start = std::time::Instant::now();
        while cursor < imu.len() {
            let (ti, s) = imu[cursor];
            session
                .push_imu(ti, [s[0], s[1], s[2]], [s[3], s[4], s[5]])
                .unwrap();
            cursor += 1;
            if ti > t + lookahead_ns {
                break;
            }
        }
        let state = session
            .push_frame(t, &frames[..use_cams * size], w, h)
            .unwrap();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        total_ms += ms;
        if state[0] == 1.0 {
            tracked += 1;
        }
        // Stamp with the result's own frame time (index 1): with a camera-IMU
        // time offset the session may answer for an earlier, queued frame.
        let t_res = state[1] as i64;
        writeln!(
            out,
            "{t_res},{},{},{},{},{},{},{},{},{ms:.3},{},{},{}",
            state[0],
            state[2],
            state[3],
            state[4],
            state[5],
            state[6],
            state[7],
            state[8],
            state[9],
            state[10],
            state[11]
        )
        .unwrap();
    }
    eprintln!(
        "native: {n} frames, {tracked} tracking, mean {:.2} ms/frame, landmarks {}, features {}",
        total_ms / n as f64,
        session.landmarks().len() / 3,
        session.tracked_features().len() / 4
    );
}
