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
        let off = shift.unwrap_or_default();
        let ok = 0.0 <= depth_min
            && depth_min < depth_max
            && depth_max.is_finite()
            && off.is_finite()
            && (!use_log || (depth_min + off > 0.0 && (depth_max + off).is_finite()));
        if !ok {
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
        let (first, last, off) = (
            usize::from(self.shift.is_none()),
            (1_usize << bits) - 1,
            self.shift.unwrap_or_default(),
        );
        let fwd = |d: f64| if self.use_log { (d + off).ln() } else { d };
        let inv = |v: f64| if self.use_log { v.exp() - off } else { v };
        let (lo, step) = (
            fwd(self.depth_min),
            (fwd(self.depth_max) - fwd(self.depth_min)) / (last - first) as f64,
        );
        let mut table = vec![0.0; last + 1];
        for (i, d) in table[first..].iter_mut().enumerate() {
            *d = inv(lo + i as f64 * step) as f32;
        }
        (table[first], table[last]) = (self.depth_min as f32, self.depth_max as f32);
        Ok(table)
    }

    pub fn to_metres(self, frame: &LumaFrame) -> Result<Blob, String> {
        let table = self.metres_per_code(frame.bit_depth)?;
        let w = if frame.bit_depth == 8 { 1 } else { 2 };
        let mut out = Vec::with_capacity(frame.data.len() / w * 4);
        for b in frame.data.chunks_exact(w) {
            let code = u16::from_le_bytes([b[0], b.get(1).copied().unwrap_or(0)]);
            out.extend_from_slice(&table[usize::from(code)].to_le_bytes());
        }
        Ok(out.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_log_table_and_frame_conversion() {
        let log = DepthMapping::new(0.1, 10.0, None, true).unwrap();
        let table = log.metres_per_code(10).unwrap();
        for (code, r) in [
            (0, 0.0),
            (1, 0.1),
            (2, 0.100_451_620_481_624_72),
            (512, 1.000_000_000_000_000_4),
            (1022, 9.955_040_995_908_35),
            (1023, 10.0),
        ] {
            assert_eq!(table[code], r as f32, "code {code}");
            assert!((f64::from(table[code]) - r).abs() <= f64::from(f32::EPSILON) / 2.0 * r);
        }
        assert!(table[1..].windows(2).all(|w| w[0] < w[1]), "increasing");

        let data: Vec<u8> = [0_u16, 1, 512, 1023]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let frame = LumaFrame {
            width: 4,
            height: 1,
            bit_depth: 10,
            data: data.into(),
        };
        let out = log.to_metres(&frame).unwrap();
        let metres: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(metres, [0.0, 0.1, table[512], 10.0]);
        assert!(
            log.to_metres(&LumaFrame {
                bit_depth: 12,
                ..frame
            })
            .is_err()
        );
    }

    #[test]
    fn ranges_and_lerobot_codes() {
        assert!(DepthMapping::new(0.0, 1.0, Some(0.0), true).is_err());
        assert!(DepthMapping::new(0.0, 1.0, Some(1.0), true).is_ok());
        for (min, max) in [(0.0, 10.0), (1.0, 1.0), (0.1, f64::INFINITY)] {
            assert!(DepthMapping::new(min, max, None, true).is_err());
        }
        let t = DepthMapping::new(0.01, 10.0, Some(3.5), true)
            .unwrap()
            .metres_per_code(12)
            .unwrap();
        assert_eq!([t[0], t[2048], t[4095]], [0.01, 3.3848086, 10.0]);
        for bits in 8..=16 {
            let v = DepthMapping::new(1.0, 4.0, Some(0.0), false)
                .unwrap()
                .metres_per_code(bits)
                .unwrap();
            assert_eq!((v.len(), v[0], v[v.len() - 1]), (1 << bits, 1.0, 4.0));
        }
    }
}
