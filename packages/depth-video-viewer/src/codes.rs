//! Depth ranges decode on the CPU because the depth shaders only support a linear scale.
//! Rounding once to f32 keeps the legacy 10-bit log table stable.

use crate::decoder::LumaFrame;
use re_viewer::external::re_sdk_types::encodings::Blob;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthMapping {
    pub depth_min: f64,
    pub depth_max: f64,
    pub shift: Option<f64>,
    pub use_log: bool,
}

impl DepthMapping {
    pub fn new(
        depth_min: f64,
        depth_max: f64,
        shift: Option<f64>,
        use_log: bool,
    ) -> Result<Self, String> {
        let offset = shift.unwrap_or_default();
        if !(0.0 <= depth_min
            && depth_min < depth_max
            && depth_max.is_finite()
            && offset.is_finite())
            || (use_log && (depth_min + offset <= 0.0 || !(depth_max + offset).is_finite()))
        {
            return Err(format!(
                "invalid depth range {depth_min}..{depth_max} with shift {shift:?}"
            ));
        }
        Ok(Self {
            depth_min,
            depth_max,
            shift,
            use_log,
        })
    }

    fn metres_per_code(self, bits: u8) -> Result<Vec<f32>, String> {
        if !(8..=16).contains(&bits) || (self.shift.is_none() && bits != 10) {
            return Err(format!("invalid bit depth {bits} for {self:?}"));
        }
        // Only the legacy log quantizer reserves zero for missing depth.
        let first = usize::from(self.shift.is_none());
        let last = (1_usize << bits) - 1;
        let offset = self.shift.unwrap_or_default();
        let transform = |d: f64| if self.use_log { (d + offset).ln() } else { d };
        let lo = transform(self.depth_min);
        let step = (transform(self.depth_max) - lo) / (last - first) as f64;
        let mut table = vec![0.0; last + 1];
        for (i, depth) in table[first..].iter_mut().enumerate() {
            let value = lo + i as f64 * step;
            *depth = if self.use_log {
                value.exp() - offset
            } else {
                value
            } as f32;
        }
        table[first] = self.depth_min as f32;
        table[last] = self.depth_max as f32;
        Ok(table)
    }

    pub fn to_metres(self, frame: &LumaFrame) -> Result<Blob, String> {
        let table = self.metres_per_code(frame.bit_depth)?;
        let mut metres = Vec::with_capacity(frame.width as usize * frame.height as usize * 4);
        if frame.bit_depth == 8 {
            for &code in frame.data.iter() {
                metres.extend_from_slice(&table[usize::from(code)].to_le_bytes());
            }
        } else {
            for &bytes in frame.data.as_chunks::<2>().0 {
                let code = usize::from(u16::from_le_bytes(bytes));
                metres.extend_from_slice(&table[code].to_le_bytes());
            }
        }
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
        let log = DepthMapping::new(0.1, 10.0, None, true).unwrap();
        let table = log.metres_per_code(10).unwrap();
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

    /// Applying the full-range formula here would turn missing legacy depth into a surface.
    #[test]
    fn a_frame_becomes_metres_with_zero_kept_as_no_depth() {
        let log = DepthMapping::new(0.1, 10.0, None, true).unwrap();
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
        assert_eq!(
            metres,
            [0.0, 0.1, log.metres_per_code(10).unwrap()[512], 10.0]
        );
        assert!(
            log.to_metres(&LumaFrame {
                bit_depth: 12,
                ..frame
            })
            .is_err()
        );
    }

    /// Nonpositive log arguments would put invalid values into the depth texture.
    #[test]
    fn ranges_that_cannot_quantise_are_rejected() {
        assert!(DepthMapping::new(0.0, 1.0, Some(0.0), true).is_err());
        assert!(DepthMapping::new(0.0, 1.0, Some(1.0), true).is_ok());
        for (min, max) in [(0.0, 10.0), (1.0, 1.0), (0.1, f64::INFINITY)] {
            assert!(DepthMapping::new(min, max, None, true).is_err());
        }
    }

    /// Reserving zero or dividing by 1022 corrupts `LeRobot`'s full-range shifted log codes.
    #[test]
    fn lerobot_uses_every_code() {
        let range = DepthMapping::new(0.01, 10.0, Some(3.5), true).unwrap();
        let table = range.metres_per_code(12).unwrap();
        assert_eq!(
            [table[0], table[2048], table[4095]],
            [0.01, 3.3848086, 10.0]
        );
        for bits in 8..=16 {
            let linear = DepthMapping::new(1.0, 4.0, Some(0.0), false).unwrap();
            let values = linear.metres_per_code(bits).unwrap();
            assert_eq!(values.len(), 1 << bits);
            assert_eq!(values[0], 1.0);
            assert_eq!(values[values.len() - 1], 4.0);
        }
    }
}
