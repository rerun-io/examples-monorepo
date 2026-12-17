//! The cap's magnetometer (the vendor recorder's `MAGWriter_dev3`, ~110 Hz), polled through IIO sysfs.
//!
//! The device is found by its channels (`in_magn_{x,y,z}_raw`), not by a driver name. Values are raw counts times the IIO
//! scale, which the IIO ABI defines in gauss; without a scale file the counts are logged as they are and no unit is named.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::thread::JoinHandle;
use std::time::Duration;

use super::CaptureError;

/// One magnetometer reading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagSample {
    /// CLOCK_MONOTONIC nanoseconds when the reading was taken (the frames' clock).
    pub timestamp_ns: i64,
    /// x, y, z in [`MagDevice::unit`] (gauss), or raw counts when the device has no scale.
    pub field: [f64; 3],
}

/// A magnetometer IIO device.
#[derive(Clone, Debug)]
pub struct MagDevice {
    /// `/sys/bus/iio/devices/iio:deviceN`.
    pub root: PathBuf,
    /// Units per count, per axis.
    pub scale: [f64; 3],
    /// `Some("G")` when the device states a scale.
    pub unit: Option<&'static str>,
}

const AXES: [&str; 3] = ["x", "y", "z"];

fn read_f64(path: &Path) -> Option<f64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

impl MagDevice {
    /// The first device under `iio_root` (normally `/sys/bus/iio/devices`) with all three `in_magn_*_raw` channels.
    pub fn find(iio_root: &Path) -> Option<Self> {
        let mut roots: Vec<PathBuf> = std::fs::read_dir(iio_root)
            .ok()?
            .flatten()
            .map(|entry| entry.path())
            .collect();
        roots.sort();
        let root = roots.into_iter().find(|root| {
            AXES.iter()
                .all(|axis| root.join(format!("in_magn_{axis}_raw")).is_file())
        })?;
        let shared = read_f64(&root.join("in_magn_scale"));
        let per_axis = AXES.map(|axis| read_f64(&root.join(format!("in_magn_{axis}_scale"))));
        let scaled = shared.is_some() || per_axis.iter().all(Option::is_some);
        let scale = std::array::from_fn(|i| per_axis[i].or(shared).unwrap_or(1.0));
        Some(Self {
            root,
            scale,
            unit: scaled.then_some("G"),
        })
    }

    /// One reading, scaled.
    ///
    /// # Errors
    ///
    /// [`CaptureError::Attribute`] when a channel cannot be read or parsed.
    pub fn read(&self) -> Result<[f64; 3], CaptureError> {
        let mut field = [0.0; 3];
        for (i, axis) in AXES.iter().enumerate() {
            let path = self.root.join(format!("in_magn_{axis}_raw"));
            let raw = read_f64(&path).ok_or_else(|| CaptureError::Attribute {
                path: path.clone(),
                message: "unreadable magnetometer channel".into(),
            })?;
            field[i] = raw * self.scale[i];
        }
        Ok(field)
    }

    /// Poll at `rate_hz` on a thread until `stop`, sending each reading stamped with CLOCK_MONOTONIC (the frames' clock). A
    /// full channel drops the reading (the logger is behind); a closed one or `stop` ends the thread; read errors are skipped.
    #[cfg(target_os = "linux")]
    pub fn spawn(self, rate_hz: f64, stop: Arc<AtomicBool>, tx: SyncSender<MagSample>) -> std::io::Result<JoinHandle<()>> {
        let period = Duration::from_secs_f64(1.0 / rate_hz.max(1.0));
        std::thread::Builder::new()
            .name("rl-mag".into())
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if let (Ok(field), Ok(timestamp_ns)) = (self.read(), super::device::monotonic_ns()) {
                        match tx.try_send(MagSample { timestamp_ns, field }) {
                            Ok(()) | Err(std::sync::mpsc::TrySendError::Full(_)) => {}
                            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => return,
                        }
                    }
                    std::thread::sleep(period);
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_iio(name: &str, devices: &[(&str, &[(&str, &str)])]) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("robocap-live-mag-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (device, files) in devices {
            let dir = root.join(device);
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
            for (file, text) in *files {
                std::fs::write(dir.join(file), text).unwrap_or_else(|e| panic!("{e}"));
            }
        }
        root
    }

    #[test]
    fn the_magnetometer_is_found_by_its_channels_and_scaled_to_gauss() {
        let root = fake_iio(
            "found",
            &[
                (
                    "iio:device0",
                    &[("name", "icm42688-gyro"), ("in_anglvel_x_raw", "1")],
                ),
                (
                    "iio:device3",
                    &[
                        ("in_magn_x_raw", "-4819"),
                        ("in_magn_y_raw", "-364"),
                        ("in_magn_z_raw", "8833\n"),
                        ("in_magn_scale", "0.0001"),
                    ],
                ),
            ],
        );
        let mag = MagDevice::find(&root).unwrap_or_else(|| panic!("no magnetometer found"));
        assert!(mag.root.ends_with("iio:device3"));
        assert_eq!(mag.unit, Some("G"));
        let field = mag.read().unwrap_or_else(|e| panic!("{e}"));
        let expected = [-0.4819, -0.0364, 0.8833];
        assert!(
            field
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-9),
            "{field:?}"
        );
    }

    #[test]
    fn without_a_scale_the_counts_pass_through_and_no_unit_is_named() {
        let root = fake_iio(
            "raw",
            &[(
                "iio:device1",
                &[
                    ("in_magn_x_raw", "1"),
                    ("in_magn_y_raw", "2"),
                    ("in_magn_z_raw", "3"),
                ],
            )],
        );
        let mag = MagDevice::find(&root).unwrap_or_else(|| panic!("no magnetometer found"));
        assert_eq!(mag.unit, None);
        assert_eq!(
            mag.read().unwrap_or_else(|e| panic!("{e}")),
            [1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn no_magnetometer_channels_means_none() {
        let root = fake_iio("none", &[("iio:device0", &[("in_accel_x_raw", "1")])]);
        assert!(MagDevice::find(&root).is_none());
    }
}
