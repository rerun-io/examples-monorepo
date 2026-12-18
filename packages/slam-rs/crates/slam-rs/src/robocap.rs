//! The two RoboCap caps' factory calibrations at the live 640x360, one Basalt document per cap.
//!
//! Replay reads a cap's calibration from the catalog (`Calibration::from_catalog` over the session's statics). The caps
//! cannot reach a catalog, so live capture embeds these documents, which `tools/apps/robocap_calibration.py` writes with
//! that same converter; its `--check` (and `tests/test_robocap_calibration.py`) holds them equal to the catalog.

use crate::calib::{CalibError, Calibration};

/// Cap A's device-tree serial (`robocap_f403b0`).
pub const CAP_A_SERIAL: &str = "f408193e6447b3b0";
/// Cap B's device-tree serial (`robocap_fe62fa`).
pub const CAP_B_SERIAL: &str = "fe6fede545c972fa";
/// Cap A's calibration document.
pub const CAP_A_CALIBRATION: &str = include_str!("../../../configs/robocap/f408193e6447b3b0.json");
/// Cap B's calibration document.
pub const CAP_B_CALIBRATION: &str = include_str!("../../../configs/robocap/fe6fede545c972fa.json");

/// The calibration document of the cap with device-tree serial `serial`.
pub fn calibration_document(serial: &str) -> Option<&'static str> {
    match serial {
        CAP_A_SERIAL => Some(CAP_A_CALIBRATION),
        CAP_B_SERIAL => Some(CAP_B_CALIBRATION),
        _ => None,
    }
}

/// What a live source adds to the cap's raw IIO timestamps to put the IMU on the camera clock: the document's
/// `cam_time_offset_ns` (camera to IMU clock, Basalt's sense) taken the other way, as DataForge's RoboCap ingestion
/// shifts the IMU the catalog replays.
///
/// # Errors
///
/// [`CalibError`] when `document` is not a calibration.
pub fn imu_time_offset_ns(document: &str) -> Result<i64, CalibError> {
    Ok(-Calibration::<f64>::from_json_str(document)?.cam_time_offset_ns)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn each_cap_has_its_own_factory_document_and_shift() {
        let a = Calibration::<f64>::from_json_str(CAP_A_CALIBRATION).unwrap();
        let b = Calibration::<f64>::from_json_str(CAP_B_CALIBRATION).unwrap();
        for calibration in [&a, &b] {
            assert_eq!(calibration.resolution, vec![[640, 360]; 4]);
        }
        assert_ne!(a.intrinsics, b.intrinsics);
        assert_eq!(imu_time_offset_ns(CAP_A_CALIBRATION).unwrap(), -15_246_320);
        assert_eq!(imu_time_offset_ns(CAP_B_CALIBRATION).unwrap(), -1_221_003);
        assert_eq!(calibration_document(CAP_B_SERIAL), Some(CAP_B_CALIBRATION));
        assert_eq!(calibration_document("0000000000000000"), None);
    }
}
