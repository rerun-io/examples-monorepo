//! Lossless raw 8-bit luma tracks (`cam_NN/pinhole/luma`) packed into replay framesets.

use kornia_image::ImageSize;

use super::Frameset;
use super::decode::build_converters;
use super::reader::Packet;

/// Pack each frameset's raw luma frames, camera after camera, area-downscaled by `downscale`.
pub(super) fn pack_raw_luma(
    luma: &[Vec<Packet>],
    framesets: &[Frameset],
    resolution_wh: &[(usize, usize)],
    downscale: u32,
) -> Result<crate::replay::PixelSource, String> {
    let d = downscale.max(1) as usize;
    let converters = build_converters(resolution_wh, downscale.max(1))?;
    let frame_bytes: usize = resolution_wh.iter().map(|&(w, h)| w * h).sum();
    let total = frame_bytes
        .checked_mul(framesets.len())
        .ok_or_else(|| "luma buffer size overflow".to_owned())?;
    let mut pixels = vec![0u8; total];
    for (f_idx, set) in framesets.iter().enumerate() {
        let mut cam_off = f_idx * frame_bytes;
        for (cam, &(w, h)) in resolution_wh.iter().enumerate() {
            let (src_w, src_h) = (w * d, h * d);
            let data = luma[cam][set.1[cam]].data.as_ref();
            if data.len() != src_w * src_h {
                return Err(format!(
                    "cam {cam} frame {f_idx}: luma buffer is {} bytes, expected {src_w}x{src_h}",
                    data.len()
                ));
            }
            converters[cam]
                .convert(
                    data,
                    ImageSize {
                        width: src_w,
                        height: src_h,
                    },
                    src_w,
                    true,
                    Some(&mut pixels[cam_off..cam_off + w * h]),
                )
                .map_err(|e| format!("cam {cam} frame {f_idx}: {e}"))?;
            cam_off += w * h;
        }
    }
    Ok(crate::replay::PixelSource::Memory(pixels))
}
