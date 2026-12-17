//! Subprocess depth provider (`MOGE0001` framing) for MoGe-2 TensorRT or external depth workers.
//!
//! Keeps `live-splat-core` 100% free of Python/CUDA/PyTorch linkage while allowing any
//! out-of-process depth predictor (e.g. `monoprior`'s `MoGeV2TrtPredictor`) to supply
//! per-frame depth over stdin/stdout binary pipes.

use crate::frame::{DepthObservation, DepthProvider, DepthScaleKind, RgbFrameRef};
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use std::io::{BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub const MAGIC: &[u8; 8] = b"MOGE0001";

/// External binary-pipe depth provider implementing `DepthProvider`.
pub struct SubprocessDepthProvider {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl SubprocessDepthProvider {
    /// Spawn a worker command speaking the `MOGE0001` framing protocol.
    ///
    /// Request:  `b"MOGE0001" | u32 w | u32 h | f32 fov_x_deg | u8[w*h*3] rgb24`
    /// Response: `b"MOGE0001" | u32 dw | u32 dh | f32[dw*dh] depth_m`
    pub fn spawn(program: &str, args: &[String]) -> Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("failed to spawn depth worker {program:?} {args:?}"))?;
        let stdin = child.stdin.take().context("missing depth worker stdin")?;
        let stdout = BufReader::new(child.stdout.take().context("missing depth worker stdout")?);
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn fov_x_deg(frame: &RgbFrameRef<'_>) -> f32 {
        let (fx, _, _, _) = frame.camera.intrinsics_xy();
        (2.0 * (f64::from(frame.camera.width) / (2.0 * fx)).atan()).to_degrees() as f32
    }
}

impl DepthProvider for SubprocessDepthProvider {
    fn warmup(&mut self, first_frame: &RgbFrameRef<'_>) -> Result<()> {
        let _ = self.depth_for(first_frame)?;
        Ok(())
    }

    fn depth_for(&mut self, frame: &RgbFrameRef<'_>) -> Result<Option<DepthObservation>> {
        let w = frame.camera.width;
        let h = frame.camera.height;
        ensure!(
            frame.rgb.len() == (w as usize) * (h as usize) * 3,
            "RGB buffer size mismatch for depth worker"
        );
        let fov_x = Self::fov_x_deg(frame);
        self.stdin.write_all(MAGIC)?;
        self.stdin.write_all(&w.to_le_bytes())?;
        self.stdin.write_all(&h.to_le_bytes())?;
        self.stdin.write_all(&fov_x.to_le_bytes())?;
        self.stdin.write_all(frame.rgb)?;
        self.stdin.flush()?;

        let mut hdr = [0u8; 16];
        self.stdout
            .read_exact(&mut hdr)
            .context("short read on MOGE0001 response header")?;
        ensure!(&hdr[0..8] == MAGIC, "invalid MOGE0001 response magic");
        let dw = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let dh = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        ensure!(
            dw > 0 && dh > 0,
            "depth worker returned empty dimensions {dw}x{dh}"
        );
        let depth_camera = frame.camera.resized(dw, dh)?;
        let n = (dw as usize) * (dh as usize);
        let mut raw = vec![0u8; n * 4];
        self.stdout
            .read_exact(&mut raw)
            .context("short read on MOGE0001 depth payload")?;
        let depth_m: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(Some(DepthObservation {
            depth_m,
            camera: depth_camera,
            rgb_t_depth: Mat4::IDENTITY,
            confidence: None,
            min_confidence: 0,
            min_depth_m: 0.2,
            max_depth_m: 20.0,
            scale_kind: DepthScaleKind::Metric,
        }))
    }
}

impl Drop for SubprocessDepthProvider {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::FrameCamera;

    #[test]
    fn subprocess_depth_provider_roundtrip_with_mock_worker() -> Result<()> {
        let script = r#"
import struct, sys
while True:
    hdr = sys.stdin.buffer.read(20)
    if not hdr:
        break
    magic, w, h, fov = struct.unpack("<8sIIf", hdr)
    assert magic == b"MOGE0001"
    rgb = sys.stdin.buffer.read(w * h * 3)
    assert len(rgb) == w * h * 3
    sys.stdout.buffer.write(struct.pack("<8sII", b"MOGE0001", w, h))
    sys.stdout.buffer.write(struct.pack(f"<{w*h}f", *([2.5] * (w * h))))
    sys.stdout.buffer.flush()
"#;
        let mut provider =
            SubprocessDepthProvider::spawn("python3", &["-c".into(), script.into()])?;
        let cam = FrameCamera::pinhole(4, 2, 100.0, 100.0, 2.0, 1.0)?;
        let rgb = vec![64u8; 4 * 2 * 3];
        let obs = provider
            .depth_for(&RgbFrameRef {
                frame_id: 0,
                timestamp_ns: 0,
                rgb: &rgb,
                camera: &cam,
            })?
            .expect("depth observation");
        assert_eq!(obs.depth_m, vec![2.5; 8]);
        assert_eq!((obs.camera.width, obs.camera.height), (4, 2));
        Ok(())
    }

    #[test]
    fn subprocess_depth_provider_rescales_coarser_depth_camera() -> Result<()> {
        let script = r#"
import struct, sys
hdr = sys.stdin.buffer.read(20)
magic, w, h, fov = struct.unpack("<8sIIf", hdr)
assert magic == b"MOGE0001"
_ = sys.stdin.buffer.read(w * h * 3)
dw, dh = w // 2, h // 2
sys.stdout.buffer.write(struct.pack("<8sII", b"MOGE0001", dw, dh))
sys.stdout.buffer.write(struct.pack(f"<{dw*dh}f", *([1.5] * (dw * dh))))
sys.stdout.buffer.flush()
"#;
        let mut provider =
            SubprocessDepthProvider::spawn("python3", &["-c".into(), script.into()])?;
        let cam = FrameCamera::pinhole(8, 4, 200.0, 100.0, 4.0, 2.0)?;
        let rgb = vec![64u8; 8 * 4 * 3];
        let obs = provider
            .depth_for(&RgbFrameRef {
                frame_id: 0,
                timestamp_ns: 0,
                rgb: &rgb,
                camera: &cam,
            })?
            .expect("depth observation");
        assert_eq!((obs.camera.width, obs.camera.height), (4, 2));
        assert_eq!(obs.camera.intrinsics_xy(), (100.0, 50.0, 2.0, 1.0));
        assert_eq!(obs.depth_m, vec![1.5; 8]);
        Ok(())
    }
}
