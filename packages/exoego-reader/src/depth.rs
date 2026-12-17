//! Depth code-to-metres mappings aligned with `depth-video-viewer` and `depth_video_viewer.encode`.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Canonical mapping from decoded depth values to metres (`0` means missing depth except
/// when `LeRobotCodes` sets an explicit `shift`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DepthRangeMapping {
    /// Floating-point metres directly.
    MetersF32,
    /// Linear integer codes (`metres = code / meter`; `code == 0` is invalid).
    LinearCodes { bits: u8, meter: f32 },
    /// 10-bit logarithmic codes (`0 = invalid`, `1..=1023` log-spaced over `[depth_min, depth_max]`).
    LogCodes {
        bits: u8,
        depth_min: f64,
        depth_max: f64,
    },
    /// Shifted log/linear LeRobot codes (`0..=(2^bits - 1)` with `code 0 == depth_min`).
    LeRobotCodes {
        bits: u8,
        depth_min: f64,
        depth_max: f64,
        shift: f64,
        use_log: bool,
    },
}

/// Static `DepthVideoStream` metadata read from an `exoego:v2` recording.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthStreamMeta {
    pub mapping: DepthRangeMapping,
    pub depth_range: Option<(f64, f64)>,
}

/// Shift MSB-aligned `gray16le` luma pixels (e.g. from 10-bit or 12-bit FFmpeg video decode)
/// down to exact `bits`-bit integer depth codes (`raw16 >> (16 - bits)`).
///
/// Mirrors `depth_video_viewer.encode.gray16le_to_codes` and avoids the systematic
/// bit-replication bias of dividing `raw16` by `64.0`.
#[inline]
pub fn gray16le_to_codes(raw16: &[u16], bits: u8) -> Result<Vec<u16>> {
    ensure!(
        (1..=16).contains(&bits),
        "bits must be in 1..=16, got {bits}"
    );
    let shift = 16 - bits;
    Ok(raw16.iter().map(|&v| v >> shift).collect())
}

impl DepthRangeMapping {
    pub fn bits(self) -> u8 {
        match self {
            Self::MetersF32 => 16,
            Self::LinearCodes { bits, .. }
            | Self::LogCodes { bits, .. }
            | Self::LeRobotCodes { bits, .. } => bits,
        }
    }

    /// Build the per-code lookup table in metres, bit-exact with `depth-video-viewer/src/codes.rs`.
    pub fn metres_table(self) -> Result<Vec<f32>> {
        match self {
            Self::MetersF32 => Ok(Vec::new()),
            Self::LinearCodes { bits, meter } => {
                ensure!((1..=16).contains(&bits), "invalid bit depth {bits}");
                ensure!(meter.is_finite() && meter > 0.0, "invalid meter {meter}");
                let n = 1usize << bits;
                let inv = 1.0 / f64::from(meter);
                Ok((0..n).map(|c| (c as f64 * inv) as f32).collect())
            }
            Self::LogCodes {
                bits,
                depth_min,
                depth_max,
            } => {
                ensure!(bits == 10, "legacy log codes require 10 bits, got {bits}");
                ensure!(
                    depth_min > 0.0 && depth_min < depth_max && depth_max.is_finite(),
                    "invalid log range {depth_min}..{depth_max}"
                );
                let last = (1usize << bits) - 1;
                let lo = depth_min.ln();
                let step = (depth_max.ln() - lo) / (last - 1) as f64;
                let mut table = vec![0.0_f32; last + 1];
                for (i, d) in table[1..].iter_mut().enumerate() {
                    *d = (lo + i as f64 * step).exp() as f32;
                }
                table[1] = depth_min as f32;
                table[last] = depth_max as f32;
                Ok(table)
            }
            Self::LeRobotCodes {
                bits,
                depth_min,
                depth_max,
                shift,
                use_log,
            } => {
                ensure!((8..=16).contains(&bits), "invalid bit depth {bits}");
                ensure!(
                    depth_min >= 0.0
                        && depth_min < depth_max
                        && depth_max.is_finite()
                        && shift.is_finite()
                        && (!use_log
                            || (depth_min + shift > 0.0 && (depth_max + shift).is_finite())),
                    "invalid LeRobot range {depth_min}..{depth_max} shift={shift}"
                );
                let last = (1usize << bits) - 1;
                let fwd = |d: f64| if use_log { (d + shift).ln() } else { d };
                let inv = |v: f64| if use_log { v.exp() - shift } else { v };
                let lo = fwd(depth_min);
                let step = (fwd(depth_max) - lo) / last as f64;
                let mut table = vec![0.0_f32; last + 1];
                for (i, d) in table.iter_mut().enumerate() {
                    *d = inv(lo + i as f64 * step) as f32;
                }
                table[0] = depth_min as f32;
                table[last] = depth_max as f32;
                Ok(table)
            }
        }
    }

    /// Decode already-shifted integer depth codes (`0..2^bits`) to metres.
    pub fn codes_to_metres(self, codes: &[u16]) -> Result<Vec<f32>> {
        let table = self.metres_table()?;
        if table.is_empty() {
            return Ok(codes.iter().map(|&c| f32::from(c)).collect());
        }
        let max_code = table.len() - 1;
        let mut out = Vec::with_capacity(codes.len());
        for &c in codes {
            out.push(table[usize::from(c).min(max_code)]);
        }
        Ok(out)
    }

    /// Decode raw MSB-aligned `gray16le` FFmpeg samples directly to metres (`raw16 >> (16 - bits)`).
    pub fn gray16le_to_metres(self, raw16: &[u16]) -> Result<Vec<f32>> {
        let codes = gray16le_to_codes(raw16, self.bits())?;
        self.codes_to_metres(&codes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_depth_video_viewer_linear_and_lerobot_vectors() -> Result<()> {
        // Exact test vectors from depth_video_viewer/tests/test_encode.py (b371fa71 44252f4d5).
        let linear = DepthRangeMapping::LinearCodes {
            bits: 10,
            meter: 125.0,
        };
        let raw16 = [0u16, 125 << 6, 250 << 6, 1023 << 6];
        let codes = gray16le_to_codes(&raw16, 10)?;
        assert_eq!(codes, [0, 125, 250, 1023]);
        let metres = linear.codes_to_metres(&codes)?;
        assert_eq!(metres, [0.0, 1.0, 2.0, 1023.0 / 125.0]);

        // FFmpeg bit-replication pads low 6 bits with the top 6 bits: code 512 -> (512<<6)|32.
        let replicated = [(512u16 << 6) | 32];
        assert_eq!(linear.gray16le_to_metres(&replicated)?[0], 512.0 / 125.0);

        let lerobot = DepthRangeMapping::LeRobotCodes {
            bits: 12,
            depth_min: 0.2,
            depth_max: 6.0,
            shift: 0.1,
            use_log: true,
        };
        let lr = lerobot.codes_to_metres(&[0, 4095])?;
        assert!((lr[0] - 0.2).abs() < 1e-6);
        assert!((lr[1] - 6.0).abs() < 1e-6);

        // Exact test vector from depth-video-viewer/src/codes.rs.
        let log = DepthRangeMapping::LogCodes {
            bits: 10,
            depth_min: 0.1,
            depth_max: 10.0,
        };
        let t = log.metres_table()?;
        assert_eq!(t[0], 0.0);
        assert_eq!(t[1], 0.1);
        assert!((t[512] - 1.0).abs() < 1e-5);
        assert_eq!(t[1023], 10.0);
        Ok(())
    }
}
