//! How decoded codes map to depth (`depth_video_viewer.encode.LinearCodes` / `LogCodes`).
//!
//! Code 0 means no depth, and so do codes 1 to `guard`: a lossy encoder (NVENC) turns a hole into a small code, which
//! would otherwise draw a point at the camera. Linear codes are `code / meter` metres. Log codes are `LeRobot`'s depth
//! quantizer at 10 bits: with `a = ln(depth_min + shift)`, `b = ln(depth_max + shift)` and `k = 1022 - guard` steps,
//! code `c > guard` is `exp(a + (c - guard - 1) (b - a) / k) - shift` metres.
//!
//! Log codes decode on the CPU through a table of the 1024 depths, computed in `f64` and rounded once to `f32`, so the
//! texture holds the `f32` nearest to the float64 reference. Rerun's depth shaders only scale a sample linearly; a log
//! decode there would need a patch to both the rectangle and the depth-cloud shader, and WGSL's `exp` is not exact.

use crate::decoder::LumaFrame;
use re_viewer::external::re_sdk_types::encodings::Blob;

/// The largest code of a 10-bit stream, the code of `depth_max`.
const MAX_CODE: usize = 1023;

/// The parameters of log codes, in metres, as the Python encoder wrote them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogCodes {
    pub depth_min: f64,
    pub depth_max: f64,
    pub shift: f64,
}

/// How a stream's codes map to depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CodeMap {
    /// Depth is `code / meter` metres.
    Linear {
        meter: f32,
        guard: u16,
    },
    Log {
        log: LogCodes,
        guard: u16,
    },
}

impl CodeMap {
    /// Log codes, with the encoder's checks: finite `0 < depth_min < depth_max`, `depth_min + shift > 0`, and a guard
    /// that leaves depth codes.
    pub fn log(depth_min: f64, depth_max: f64, shift: f64, guard: f64) -> Result<Self, String> {
        let valid = [depth_min, depth_max, shift].iter().all(|v| v.is_finite())
            && 0.0 < depth_min
            && depth_min < depth_max
            && depth_min + shift > 0.0;
        if !valid {
            return Err(format!(
                "log codes need finite 0 < depth_min < depth_max and depth_min + shift > 0, got \
                 depth_min {depth_min}, depth_max {depth_max}, shift {shift}"
            ));
        }
        let log = LogCodes {
            depth_min,
            depth_max,
            shift,
        };
        let guard = guard_codes(guard)?;
        // A huge shift makes the shifted range collapse in floating point: every depth code must still decode to a
        // finite depth above the one before.
        let table = Self::metres_per_code(log, guard);
        let depths = &table[usize::from(guard) + 1..];
        if !depths.iter().all(|d| d.is_finite()) || !depths.windows(2).all(|w| w[0] < w[1]) {
            return Err(format!(
                "log codes with depth_min {depth_min}, depth_max {depth_max}, shift {shift} do not decode to \
                 increasing depths"
            ));
        }
        Ok(Self::Log { log, guard })
    }

    pub fn linear(meter: f32, guard: f64) -> Result<Self, String> {
        Ok(Self::Linear {
            meter,
            guard: guard_codes(guard)?,
        })
    }

    /// Bits of the parameters, for cache keys.
    pub fn key(self) -> [u64; 4] {
        match self {
            Self::Linear { meter, guard } => [0, u64::from(meter.to_bits()), u64::from(guard), 0],
            Self::Log { log, guard } => [
                log.depth_min.to_bits(),
                log.depth_max.to_bits(),
                log.shift.to_bits(),
                u64::from(guard) + 1,
            ],
        }
    }

    /// The depth in metres of every code; codes 0 to `guard` (no depth) are 0 and the range ends are exact.
    fn metres_per_code(log: LogCodes, guard: u16) -> [f32; MAX_CODE + 1] {
        let first = usize::from(guard) + 1;
        let a = (log.depth_min + log.shift).ln();
        let step = ((log.depth_max + log.shift).ln() - a) / (MAX_CODE - first) as f64;
        let mut table = [0.0; MAX_CODE + 1];
        for (i, depth) in table[first..].iter_mut().enumerate() {
            *depth = ((a + i as f64 * step).exp() - log.shift) as f32;
        }
        table[first] = log.depth_min as f32;
        table[MAX_CODE] = log.depth_max as f32;
        table
    }

    /// The frame as the depth image to upload: `None` when the codes upload as they are (linear, no guard); linear
    /// codes with a guard as `U16` codes with the guard codes zeroed; log codes as metres, packed little-endian `f32`.
    pub fn convert(self, frame: &LumaFrame) -> Result<Option<Blob>, String> {
        let codes = frame
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b));
        match self {
            Self::Linear { guard: 0, .. } => Ok(None),
            Self::Linear { guard, .. } => Ok(Some(
                codes
                    .flat_map(|c| if c <= guard { 0 } else { c }.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .into(),
            )),
            Self::Log { log, guard } => {
                if frame.bit_depth != 10 {
                    return Err(format!(
                        "log codes need a 10-bit stream, got {} bits",
                        frame.bit_depth
                    ));
                }
                let table = Self::metres_per_code(log, guard);
                // rav1d keeps 10-bit samples below 1024, so the index is in range.
                Ok(Some(
                    codes
                        .flat_map(|c| table[usize::from(c) & MAX_CODE].to_le_bytes())
                        .collect::<Vec<u8>>()
                        .into(),
                ))
            }
        }
    }
}

/// The guard as a code count: a whole number that leaves at least two depth codes.
fn guard_codes(guard: f64) -> Result<u16, String> {
    if guard.fract() == 0.0 && (0.0..(MAX_CODE - 1) as f64).contains(&guard) {
        Ok(guard as u16)
    } else {
        Err(format!(
            "guard must be a whole number in [0, {}], got {guard}",
            MAX_CODE - 2
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(codes: &[u16]) -> LumaFrame {
        LumaFrame {
            width: codes.len() as u32,
            height: 1,
            bit_depth: 10,
            data: codes
                .iter()
                .flat_map(|c| c.to_le_bytes())
                .collect::<Vec<u8>>()
                .into(),
        }
    }

    fn f32s(blob: &Blob) -> Vec<f32> {
        blob.as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    /// Depths printed by the Python encoder (`LogCodes.metres_per_code`, float64): the table holds each one rounded
    /// once to `f32`, so it is within half an `f32` step of the float64 reference.
    #[test]
    fn the_table_is_the_float64_reference_rounded_to_f32() {
        type Case = ((f64, f64, f64, u16), [(usize, f64); 6]);
        let cases: [Case; 3] = [
            (
                (0.1, 10.0, 0.0, 0),
                [
                    (0, 0.0),
                    (1, 0.1),
                    (2, 0.100_451_620_481_624_72),
                    (512, 1.000_000_000_000_000_4),
                    (1022, 9.955_040_995_908_35),
                    (1023, 10.0),
                ],
            ),
            (
                (0.01, 10.0, 3.5, 0),
                [
                    (0, 0.0),
                    (1, 0.01),
                    (2, 0.014_629_497_021_616_977),
                    (512, 3.383_676_343_350_259_7),
                    (1022, 9.982_217_696_105_717),
                    (1023, 10.0),
                ],
            ),
            (
                (0.1, 10.0, 0.0, 24),
                [
                    (0, 0.0),
                    (24, 0.0),
                    (25, 0.1),
                    (26, 0.100_462_506_171_734_15),
                    (1022, 9.953_962_309_984_242),
                    (1023, 10.0),
                ],
            ),
        ];
        for ((min, max, shift, guard), expected) in cases {
            let log = LogCodes {
                depth_min: min,
                depth_max: max,
                shift,
            };
            let table = CodeMap::metres_per_code(log, guard);
            for (code, reference) in expected {
                assert_eq!(table[code], reference as f32, "{log:?} code {code}");
                let half_step = f64::from(f32::EPSILON) / 2.0 * reference;
                assert!((f64::from(table[code]) - reference).abs() <= half_step);
            }
            let first = usize::from(guard) + 1;
            assert!(table[first..].windows(2).all(|w| w[0] < w[1]), "increasing");
        }
    }

    #[test]
    fn log_frames_become_metres_with_the_guard_as_no_depth() {
        let map = CodeMap::log(0.1, 10.0, 0.0, 24.0).unwrap();
        let CodeMap::Log { log, guard } = map else {
            unreachable!()
        };
        let table = CodeMap::metres_per_code(log, guard);
        let metres = map.convert(&frame(&[0, 3, 24, 25, 512, 1023])).unwrap();
        assert_eq!(
            f32s(&metres.unwrap()),
            [0.0, 0.0, 0.0, 0.1, table[512], 10.0]
        );
        let twelve_bit = LumaFrame {
            bit_depth: 12,
            ..frame(&[0])
        };
        assert!(map.convert(&twelve_bit).is_err());
    }

    #[test]
    fn linear_frames_upload_as_codes_with_the_guard_zeroed() {
        let codes = frame(&[0, 3, 8, 9, 1023]);
        assert!(
            CodeMap::linear(1000.0, 0.0)
                .unwrap()
                .convert(&codes)
                .unwrap()
                .is_none()
        );
        let guarded = CodeMap::linear(1000.0, 8.0)
            .unwrap()
            .convert(&codes)
            .unwrap()
            .unwrap();
        assert_eq!(
            frame(&[0, 0, 0, 9, 1023]).data.as_ref(),
            guarded.as_ref() as &[u8]
        );
    }

    #[test]
    fn parameters_that_cannot_quantise_are_rejected() {
        for (min, max, shift, guard) in [
            (0.0, 10.0, 0.0, 0.0),
            (1.0, 1.0, 0.0, 0.0),
            (0.1, f64::INFINITY, 0.0, 0.0),
            (0.1, 10.0, -0.2, 0.0),
            (0.1, 10.0, 0.0, 2.5),
            (0.1, 10.0, 0.0, 1022.0),
            (0.1, 20.0, 1e20, 0.0),
            (0.1, 20.0, 1e15, 0.0),
        ] {
            assert!(CodeMap::log(min, max, shift, guard).is_err());
        }
    }
}
