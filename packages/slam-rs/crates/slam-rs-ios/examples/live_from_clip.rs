//! The live path on a host, without sensors: a clip played through `LiveRun` in real time as the iPad's sensor threads
//! would feed it (IMU back in CoreMotion's units and sign, frames at 60 fps, `gt.csv` poses as ARKit's).
//! `live_from_clip <clip dir> <config> <run dir> [backend]`; prints the final summary.
use slam_rs_ios::live::{Intrinsics, STANDARD_GRAVITY};
use slam_rs_ios::live_run::{LiveRequest, LiveRun};
use std::time::{Duration, Instant};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let (clip_dir, config, run_dir) = (std::path::PathBuf::from(&a[1]), a[2].clone(), a[3].clone());
    let backend = a.get(4).cloned().unwrap_or_else(|| "gpu".into());
    let server = slam_rs_ios::viz::Viz::serve(19877, "host test")?;
    let clip = slam_rs_ios::clip::read_clip(&clip_dir)?;
    let imu = slam_rs_ios::clip::parse_imu(&slam_rs_ios::clip::read_text(&clip_dir.join("imu.csv"))?)?;
    let calib: serde_json::Value = serde_json::from_str(&slam_rs_ios::clip::read_text(&clip_dir.join("calib.json"))?).map_err(|e| e.to_string())?;
    let k = &calib["value0"]["intrinsics"][0]["intrinsics"];
    let k = Intrinsics { fx: k["fx"].as_f64().unwrap_or(0.0), fy: k["fy"].as_f64().unwrap_or(0.0), cx: k["cx"].as_f64().unwrap_or(0.0), cy: k["cy"].as_f64().unwrap_or(0.0) };
    let gt: Vec<(i64, [f32; 3])> = slam_rs_ios::clip::read_text(&clip_dir.join("gt.csv"))?
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let f: Vec<f64> = l.split(',').filter_map(|x| x.parse().ok()).collect();
            (f.len() >= 4).then(|| (f[0] as i64, [f[1] as f32, f[2] as f32, f[3] as f32]))
        })
        .collect();
    let run = LiveRun::start(LiveRequest {
        config: config.into(),
        run_dir: run_dir.into(),
        arkit: true,
        backend,
        proxy_url: "rerun+http://127.0.0.1:19877/proxy".into(),
    })?;
    let (w, h) = clip.resolution_wh[0];
    let mut frames = slam_rs_ios::clip::FrameReader::new(std::fs::File::open(clip_dir.join("frames.u8")).map_err(|e| e.to_string())?, w * h);
    let t0 = clip.frame_t_ns[0];
    let started = Instant::now();
    let (mut cursor, mut g) = (0usize, 0usize);
    for (i, &t) in clip.frame_t_ns.iter().enumerate() {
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
        let mut pose = [0f32; 16];
        pose[12..15].copy_from_slice(&gt[g].1);
        let (frame, _) = frames.pair(i, false)?;
        run.push_frame(t, frame, (w, h, w), k, Some(pose))?;
    }
    std::thread::sleep(Duration::from_millis(300));
    println!("{}", run.stop());
    drop(server);
    Ok(())
}
