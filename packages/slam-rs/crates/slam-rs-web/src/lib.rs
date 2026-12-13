use slam_rs::calib::Calibration;
use slam_rs::config::VioConfig;
use slam_rs::frontend::flow::FrontendOptions;
use slam_rs::{ImageView, Vio, VioResult, VioStatus};
use std::collections::VecDeque;

// Four frames cover a 35 ms offset at 60 Hz without unbounded buffering.
const MAX_QUEUED_FRAMES: usize = 4;

pub const STATE_LEN: usize = 18;

pub struct Session {
    vio: Vio<f32>,
    cameras: usize,
    offset_ns: i64,
    queue: VecDeque<(i64, i64, Vec<u8>)>,
    last_vio_t_ns: Option<i64>,
    recovery: Option<slam_rs::MonoRecovery>,
}

fn status_code(status: VioStatus) -> f64 {
    match status {
        VioStatus::NeedMoreImu => 0.0,
        VioStatus::Tracking => 1.0,
        VioStatus::Buffered => 2.0,
        VioStatus::NoVisualFeatures => 3.0,
    }
}

impl Session {
    pub fn new(config_json: &str, profile_json: &str, calib_json: &str) -> Result<Self, String> {
        let config: VioConfig = if profile_json.trim().is_empty() {
            VioConfig::from_json_str(config_json)
        } else {
            VioConfig::with_overlay(config_json, profile_json)
        }
        .map_err(|error| format!("config: {error:?}"))?;
        let calibration: Calibration<f64> =
            Calibration::from_json_str(calib_json).map_err(|error| format!("calib: {error:?}"))?;
        let cameras: usize = calibration.camera_count();
        let offset_ns: i64 = calibration.cam_time_offset_ns;
        let recovery = (cameras == 1).then(|| slam_rs::MonoRecovery::for_config(&config));
        let options = FrontendOptions {
            threads: 1,
            ..FrontendOptions::default()
        };
        let vio =
            Vio::new(config, calibration, options).map_err(|error| format!("vio: {error:?}"))?;
        Ok(Self {
            vio,
            cameras,
            offset_ns,
            queue: VecDeque::new(),
            last_vio_t_ns: None,
            recovery,
        })
    }

    pub fn restarts(&self) -> u32 {
        self.recovery.as_ref().map_or(0, |r| r.resets.len() as u32)
    }

    pub fn last_restart_reason(&self) -> String {
        self.recovery
            .as_ref()
            .and_then(|r| r.resets.last())
            .map(|(_, reason)| reason.to_string())
            .unwrap_or_default()
    }

    pub fn health(&self) -> [f64; 7] {
        // Preserve the seven-slot browser ABI after retiring the probation and clock-replay counters.
        [
            1.,
            self.restarts() as f64,
            0.,
            0.,
            0.,
            self.offset_ns as f64 * 1e-6,
            0.,
        ]
    }

    pub fn time_offset_ns(&self) -> i64 {
        self.offset_ns
    }

    pub fn cameras(&self) -> usize {
        self.cameras
    }

    pub fn push_imu(&mut self, t_ns: i64, gyro: [f64; 3], accel: [f64; 3]) -> Result<(), String> {
        self.vio
            .push_imu(t_ns, gyro, accel)
            .map_err(|error| format!("push_imu: {error:?}"))?;
        if let Some(r) = self.recovery.as_mut() {
            r.push_imu(t_ns, gyro, accel);
        }
        Ok(())
    }

    pub fn push_frame(
        &mut self,
        t_ns: i64,
        gray: &[u8],
        width: usize,
        height: usize,
    ) -> Result<[f64; STATE_LEN], String> {
        if gray.len() != width * height * self.cameras {
            return Err(format!(
                "push_frame: {} bytes for {} cameras of {width}x{height}",
                gray.len(),
                self.cameras
            ));
        }
        if self.offset_ns == 0 {
            return Ok(state_of(&self.track(t_ns, gray, width, height)?, t_ns));
        }
        self.queue
            .push_back((t_ns, t_ns + self.offset_ns, gray.to_vec()));
        if self.queue.len() > MAX_QUEUED_FRAMES {
            self.queue.pop_front();
        }
        let mut out = [f64::NAN; STATE_LEN];
        out[0] = status_code(VioStatus::NeedMoreImu);
        out[1] = t_ns as f64;
        while let Some((cam, imu, frame)) = self.queue.pop_front() {
            if self.last_vio_t_ns.is_some_and(|last| imu <= last) {
                continue;
            }
            let result = self.track(imu, &frame, width, height)?;
            if result.status == VioStatus::NeedMoreImu {
                self.queue.push_front((cam, imu, frame));
                break;
            }
            self.last_vio_t_ns = Some(imu);
            out = state_of(&result, cam);
        }
        Ok(out)
    }

    fn track(
        &mut self,
        t_ns: i64,
        gray: &[u8],
        width: usize,
        height: usize,
    ) -> Result<VioResult, String> {
        let size: usize = width * height;
        let views: Vec<ImageView<'_>> = (0..self.cameras)
            .map(|camera| ImageView {
                width,
                height,
                stride: width,
                data: &gray[camera * size..(camera + 1) * size],
            })
            .collect();
        let mut result = self.vio.track(t_ns, &views).map_err(|e| e.to_string())?;
        if self
            .recovery
            .as_mut()
            .and_then(|r| r.inspect(&mut result))
            .is_some()
        {
            self.vio.reset().map_err(|e| e.to_string())?;
        }
        Ok(result)
    }

    pub fn landmarks(&self) -> Vec<f32> {
        self.vio
            .estimator()
            .snapshot()
            .landmarks
            .iter()
            .flat_map(|lm| [lm.position_w.x, lm.position_w.y, lm.position_w.z])
            .collect()
    }

    pub fn tracked_features(&self) -> Vec<f32> {
        if self.vio.frontend().t_ns().is_none() {
            return Vec::new();
        }
        self.vio
            .frontend()
            .frame()
            .cameras
            .iter()
            .enumerate()
            .flat_map(|(camera, kpts)| {
                kpts.ids.iter().enumerate().flat_map(move |(slot, id)| {
                    let warp = kpts.transforms.coefficients(slot);
                    [camera as f32, id.0 as f32, warp[4], warp[5]]
                })
            })
            .collect()
    }
}

fn state_of(result: &VioResult, t_cam_ns: i64) -> [f64; STATE_LEN] {
    let mut out: [f64; STATE_LEN] = [f64::NAN; STATE_LEN];
    out[0] = status_code(result.status);
    out[1] = t_cam_ns as f64;
    if let Some(pose) = &result.pose {
        out[2..9].copy_from_slice(&pose.world_from_rig);
        out[9..12].copy_from_slice(&pose.velocity);
        out[12..15].copy_from_slice(&pose.gyro_bias);
        out[15..18].copy_from_slice(&pose.accel_bias);
    }
    out
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::Session;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct SlamRs {
        inner: Session,
    }

    #[wasm_bindgen]
    impl SlamRs {
        #[wasm_bindgen(constructor)]
        pub fn new(
            config_json: &str,
            profile_json: &str,
            calib_json: &str,
        ) -> Result<SlamRs, JsError> {
            Session::new(config_json, profile_json, calib_json)
                .map(|inner| SlamRs { inner })
                .map_err(|error| JsError::new(&error))
        }

        pub fn cameras(&self) -> usize {
            self.inner.cameras()
        }

        #[allow(clippy::too_many_arguments)]
        pub fn push_imu(
            &mut self,
            t_ns: f64,
            gx: f64,
            gy: f64,
            gz: f64,
            ax: f64,
            ay: f64,
            az: f64,
        ) -> Result<(), JsError> {
            self.inner
                .push_imu(t_ns as i64, [gx, gy, gz], [ax, ay, az])
                .map_err(|error| JsError::new(&error))
        }

        pub fn push_frame(
            &mut self,
            t_ns: f64,
            gray: &[u8],
            w: usize,
            h: usize,
        ) -> Result<Vec<f64>, JsError> {
            self.inner
                .push_frame(t_ns as i64, gray, w, h)
                .map(|state| state.to_vec())
                .map_err(|error| JsError::new(&error))
        }

        pub fn landmarks(&self) -> Vec<f32> {
            self.inner.landmarks()
        }

        pub fn tracked_features(&self) -> Vec<f32> {
            self.inner.tracked_features()
        }

        pub fn time_offset_ns(&self) -> f64 {
            self.inner.time_offset_ns() as f64
        }

        pub fn restarts(&self) -> u32 {
            self.inner.restarts()
        }

        pub fn last_restart_reason(&self) -> String {
            self.inner.last_restart_reason()
        }

        pub fn health(&self) -> Vec<f64> {
            self.inner.health().to_vec()
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    const CONFIG: &str = include_str!("../../../configs/msdmg_config.json");

    fn calib() -> String {
        r#"{"value0": {
          "T_imu_cam": [{"px": 0.0, "py": 0.0, "pz": 0.0, "qx": 1.0, "qy": 0.0, "qz": 0.0, "qw": 0.0}],
          "intrinsics": [{"camera_type": "pinhole", "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0}}],
          "resolution": [[320, 240]], "vignette": [],
          "calib_accel_bias": [0,0,0,0,0,0,0,0,0], "calib_gyro_bias": [0,0,0,0,0,0,0,0,0,0,0,0],
          "imu_update_rate": 60.0,
          "accel_noise_std": [0.0144, 0.0144, 0.0144], "gyro_noise_std": [0.0072, 0.0072, 0.0072],
          "accel_bias_std": [2.1e-5, 2.1e-5, 2.1e-5], "gyro_bias_std": [5.1e-6, 5.1e-6, 5.1e-6],
          "cam_time_offset_ns": 0}}"#
            .to_owned()
    }

    #[test]
    fn a_positive_clock_offset_queues_the_frame_until_imu_arrives() {
        let calib = calib().replace("offset_ns\": 0", "offset_ns\": 30000000");
        let mut session = Session::new(CONFIG, "", &calib).unwrap();
        assert_eq!(session.time_offset_ns(), 30_000_000);
        let gray = vec![0; 320 * 240];
        for t in [0, 10_000_000, 20_000_000] {
            session.push_imu(t, [0.; 3], [0., 0., 9.81]).unwrap();
        }
        let waiting = session.push_frame(0, &gray, 320, 240).unwrap();
        assert_eq!(waiting[0], status_code(VioStatus::NeedMoreImu));
        session
            .push_imu(40_000_000, [0.; 3], [0., 0., 9.81])
            .unwrap();
        let ready = session.push_frame(33_333_333, &gray, 320, 240).unwrap();
        assert_eq!(ready[0], status_code(VioStatus::NoVisualFeatures));
        assert_eq!(ready[1], 0.);
    }

    #[test]
    fn a_stationary_camera_stays_in_the_inertial_bootstrap() {
        let mut s = Session::new(CONFIG, "", &calib()).unwrap();
        let gray: Vec<u8> = (0..320 * 240)
            .map(|i| (((i % 320) / 8 * 37 + (i / 320) / 8 * 91) % 251) as u8)
            .collect();
        let mut imu_t: i64 = 0;
        let mut statuses: Vec<f64> = Vec::new();
        for frame in 0..60 {
            let t: i64 = frame * 33_333_333;
            while imu_t <= t + 40_000_000 {
                s.push_imu(imu_t, [0.001, 0.0, 0.0], [0.0, 9.81, 0.0])
                    .unwrap();
                imu_t += 16_666_667;
            }
            statuses.push(s.push_frame(t, &gray, 320, 240).unwrap()[0]);
        }
        assert_eq!(statuses[0], 3.0);
        assert!(statuses.iter().all(|&c| c != 1.0), "{statuses:?}");
        assert!(s.vio.bootstrap_report().is_some());
        assert_eq!(s.restarts(), 0);
    }
}
