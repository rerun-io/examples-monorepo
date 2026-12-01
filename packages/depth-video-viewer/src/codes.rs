//! Log codes (`depth_video_viewer.encode.LogCodes`): with `a = ln(depth_min)` and `b = ln(depth_max)`, code `c > 0` is
//! depth `exp(a + (c - 1) (b - a) / 1022)` metres; code 0 means no depth.
//!
//! The decode runs on the CPU through a table of the 1024 depths, computed in `f64` and rounded once to `f32`, so the
//! texture holds the `f32` nearest to the float64 reference. Rerun's depth shaders only scale a sample linearly; a log
//! decode there would need a patch to both the rectangle and the depth-cloud shader, and WGSL's `exp` is not exact.

use crate::decoder::LumaFrame;
use re_viewer::external::re_sdk_types::encodings::Blob;

/// The largest code of a 10-bit stream, the code of `depth_max`.
const MAX_CODE: usize = 1023;

/// The range of log codes, in metres, as the Python encoder wrote it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogCodes {
    pub depth_min: f64,
    pub depth_max: f64,
}

impl LogCodes {
    /// The same check as the encoder: finite `0 < depth_min < depth_max`.
    pub fn new(depth_min: f64, depth_max: f64) -> Result<Self, String> {
        if depth_max.is_finite() && 0.0 < depth_min && depth_min < depth_max {
            Ok(Self {
                depth_min,
                depth_max,
            })
        } else {
            Err(format!(
                "log codes need finite 0 < depth_min < depth_max, got {depth_min}, {depth_max}"
            ))
        }
    }

    /// The depth in metres of every code; code 0 (no depth) is 0 and the range ends are exact.
    fn metres_per_code(self) -> [f32; MAX_CODE + 1] {
        let a = self.depth_min.ln();
        let step = (self.depth_max.ln() - a) / (MAX_CODE - 1) as f64;
        let mut table = [0.0; MAX_CODE + 1];
        for (i, depth) in table[1..].iter_mut().enumerate() {
            *depth = (a + i as f64 * step).exp() as f32;
        }
        table[1] = self.depth_min as f32;
        table[MAX_CODE] = self.depth_max as f32;
        table
    }

    /// A decoded 10-bit frame as depth in metres: packed little-endian `f32` rows (an `F32` depth image).
    pub fn to_metres(self, frame: &LumaFrame) -> Result<Blob, String> {
        if frame.bit_depth != 10 {
            return Err(format!(
                "log codes need a 10-bit stream, got {} bits",
                frame.bit_depth
            ));
        }
        let table = self.metres_per_code();
        // rav1d keeps 10-bit samples below 1024, so the index is in range.
        let metres: Vec<u8> = frame
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&code| table[usize::from(u16::from_le_bytes(code)) & MAX_CODE].to_le_bytes())
            .collect();
        Ok(metres.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Depths printed by the Python encoder (`LogCodes.metres_per_code`, float64): the table holds each one rounded
    /// once to `f32`, so it is within half an `f32` step of the float64 reference.
    #[test]
    fn the_table_is_the_float64_reference_rounded_to_f32() {
        let log = LogCodes::new(0.1, 10.0).unwrap();
        let table = log.metres_per_code();
        for (code, reference) in [
            (0, 0.0),
            (1, 0.1),
            (2, 0.100_451_620_481_624_72),
            (512, 1.000_000_000_000_000_4),
            (1022, 9.955_040_995_908_35),
            (1023, 10.0),
        ] {
            assert_eq!(table[code], reference as f32, "code {code}");
            assert!(
                (f64::from(table[code]) - reference).abs()
                    <= f64::from(f32::EPSILON) / 2.0 * reference
            );
        }
        assert!(table[1..].windows(2).all(|w| w[0] < w[1]), "increasing");
    }

    #[test]
    fn a_frame_becomes_metres_with_zero_kept_as_no_depth() {
        let log = LogCodes::new(0.1, 10.0).unwrap();
        let codes: Vec<u8> = [0_u16, 1, 512, 1023]
            .iter()
            .flat_map(|c| c.to_le_bytes())
            .collect();
        let frame = LumaFrame {
            width: 4,
            height: 1,
            bit_depth: 10,
            data: codes.into(),
        };
        let metres: Vec<f32> = log
            .to_metres(&frame)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(metres, [0.0, 0.1, log.metres_per_code()[512], 10.0]);
        assert!(
            log.to_metres(&LumaFrame {
                bit_depth: 12,
                ..frame
            })
            .is_err()
        );
    }

    #[test]
    fn ranges_that_cannot_quantise_are_rejected() {
        for (min, max) in [(0.0, 10.0), (1.0, 1.0), (0.1, f64::INFINITY)] {
            assert!(LogCodes::new(min, max).is_err());
        }
    }
}
