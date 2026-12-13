//! The live path on a host, without sensors: a clip played through `LiveRun` in real time as the iPad's sensor threads
//! feed it (IMU in CoreMotion's units and sign, frames at their times, H.264 video from openh264 standing in for
//! VideoToolbox, `gt.csv` poses turned back into ARKit's frames). Writes the run's dataforge layers into `<run dir>`.
//! `live_from_clip <clip dir> <config> <run dir> [backend] [frames] [quarter turns]`; prints the final summary. With
//! quarter turns the video is turned as the app's VideoToolbox rotation turns it, and the layers record it upright.
use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use slam_rs_ios::layers::zup_from_arkit_world;
use slam_rs_ios::live::{Intrinsics, STANDARD_GRAVITY};
use slam_rs_ios::live_run::{LiveRequest, LiveRun};
use std::time::{Duration, Instant};

/// ARKit's column-major world_from_camera for a z-up, OpenCV-axes `world_T_cam` (the inverse of the layer's mapping).
fn arkit_matrix(t: Vector3<f64>, q: UnitQuaternion<f64>) -> [f32; 16] {
    let zup = zup_from_arkit_world();
    let flip = Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0));
    let r = zup.inverse().matrix() * q.to_rotation_matrix().matrix() * flip;
    let p = zup.inverse() * t;
    let mut m = [0f32; 16];
    for c in 0..3 {
        for r_ in 0..3 {
            m[c * 4 + r_] = r[(r_, c)] as f32;
        }
    }
    m[12] = p.x as f32;
    m[13] = p.y as f32;
    m[14] = p.z as f32;
    m[15] = 1.0;
    m
}

/// A gray image turned `q` quarter turns counter-clockwise (what VTPixelRotationSession does on the iPad).
fn turn(src: &[u8], w: usize, h: usize, q: u8) -> Vec<u8> {
    match q % 4 {
        0 => src.to_vec(),
        2 => src.iter().rev().copied().collect(),
        q => {
            let mut out = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    // CCW: (x, y) -> (y, w - 1 - x) in an h-wide image; CW (q = 3): (x, y) -> (h - 1 - y, x).
                    let (nx, ny) = if q == 1 { (y, w - 1 - x) } else { (h - 1 - y, x) };
                    out[ny * h + nx] = src[y * w + x];
                }
            }
            out
        }
    }
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let (clip_dir, config, run_dir) = (std::path::PathBuf::from(&a[1]), a[2].clone(), a[3].clone());
    let backend = a.get(4).cloned().unwrap_or_else(|| "gpu".into());
    let clip = slam_rs_ios::clip::read_clip(&clip_dir)?;
    let frames_wanted = a.get(5).and_then(|n| n.parse().ok()).unwrap_or(clip.framesets).min(clip.framesets);
    let quarter_turns: u8 = a.get(6).and_then(|n| n.parse().ok()).unwrap_or(0);
    let imu = slam_rs_ios::clip::parse_imu(&slam_rs_ios::clip::read_text(&clip_dir.join("imu.csv"))?)?;
    let calib: serde_json::Value = serde_json::from_str(&slam_rs_ios::clip::read_text(&clip_dir.join("calib.json"))?).map_err(|e| e.to_string())?;
    let k = &calib["value0"]["intrinsics"][0]["intrinsics"];
    let f = |key: &str| k[key].as_f64().unwrap_or(0.0);
    let k = Intrinsics { fx: f("fx"), fy: f("fy"), cx: f("cx"), cy: f("cy") };
    let gt: Vec<(i64, Vector3<f64>, UnitQuaternion<f64>)> = slam_rs_ios::clip::read_text(&clip_dir.join("gt.csv"))?
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let v: Vec<f64> = l.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() >= 8).then(|| {
                (v[0] as i64, Vector3::new(v[1], v[2], v[3]), UnitQuaternion::from_quaternion(Quaternion::new(v[7], v[4], v[5], v[6])))
            })
        })
        .collect();
    let t0 = clip.frame_t_ns[0];
    let run = LiveRun::start(LiveRequest {
        config: config.into(),
        run_dir: run_dir.into(),
        arkit: true,
        backend,
        proxy_url: None,
        start_ns: t0 - 1_000_000,
        quarter_turns,
    })?;
    let (w, h) = clip.resolution_wh[0];
    let mut frames = slam_rs_ios::clip::FrameReader::new(std::fs::File::open(clip_dir.join("frames.u8")).map_err(|e| e.to_string())?, w * h);
    // Every frame, at a rate that keeps the features (openh264's default is 120 kbit/s and skips frames).
    let config = openh264::encoder::EncoderConfig::new()
        .bitrate(openh264::encoder::BitRate::from_bps(4_000_000))
        .max_frame_rate(openh264::encoder::FrameRate::from_hz(60.0))
        .skip_frames(false);
    let mut encoder =
        openh264::encoder::Encoder::with_api_config(openh264::OpenH264API::from_source(), config).map_err(|e| e.to_string())?;
    let chroma = vec![128u8; (w / 2) * (h / 2)];
    let (vw, vh) = if quarter_turns % 2 == 1 { (h, w) } else { (w, h) };
    let started = Instant::now();
    let (mut cursor, mut g) = (0usize, 0usize);
    for (i, &t) in clip.frame_t_ns.iter().take(frames_wanted).enumerate() {
        let due = started + Duration::from_nanos((t - t0).max(0) as u64);
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        // A camera frame reaches the app a few ms after its capture time; CoreMotion's samples arrive as they are
        // taken, so by then the IMU is about 10 ms past the frame.
        while cursor < imu.len() && imu[cursor].t_ns <= t + 10_000_000 {
            let r = &imu[cursor];
            run.push_gyro(r.t_ns, r.gyro);
            run.push_accel(r.t_ns, r.accel.map(|v| -v / STANDARD_GRAVITY));
            cursor += 1;
        }
        while g + 1 < gt.len() && gt[g + 1].0 <= t - t0 {
            g += 1;
        }
        let (frame, _) = frames.pair(i, false)?;
        let turned = turn(frame, w, h, quarter_turns);
        let yuv = openh264::formats::YUVSlices::new((&turned, &chroma, &chroma), (vw, vh), (vw, vw / 2, vw / 2));
        let sample = encoder.encode(&yuv).map_err(|e| e.to_string())?.to_vec();
        run.push_video(t, &sample);
        run.push_frame(t, frame, (w, h, w), k, Some(arkit_matrix(gt[g].1, gt[g].2)))?;
    }
    std::thread::sleep(Duration::from_millis(300));
    println!("{}", run.stop());
    Ok(())
}
