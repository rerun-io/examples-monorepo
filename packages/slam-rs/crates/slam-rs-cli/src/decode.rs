//! Catalog replay conversion over borrowed decoder planes.
use crate::catalog::Packet;
use anyhow::{Result, bail, ensure};
use kornia_image::ImageSize;
use kornia_staging_io::video::{ColorRange, PacketCodec, decode_packets};
use slam_rs::catalog::VideoCodec;

fn dav1d_library() -> String {
    std::env::var("SLAM_RS_DAV1D_LIB").unwrap_or_else(|_| {
        if cfg!(target_os = "macos") {
            // The conda toolchain gives macOS binaries no rpath, so name the active env's copy.
            std::env::var("CONDA_PREFIX").map_or("libdav1d.6.dylib".into(), |prefix| {
                format!("{prefix}/lib/libdav1d.6.dylib")
            })
        } else {
            // The conda toolchain writes the env's lib directory into the binary's RUNPATH.
            "libdav1d.so.6".into()
        }
    })
}

pub(super) fn decode<'a>(
    packets: &[Packet],
    codec: VideoCodec,
    downscale: u32,
    width: usize,
    height: usize,
    mut output: impl FnMut(usize) -> Option<&'a mut [u8]>,
) -> Result<()> {
    let geometry = LumaConverter::new(ImageSize { width, height }, downscale as usize)?;
    let library = dav1d_library();
    let codec = match codec {
        VideoCodec::H264 => PacketCodec::H264,
        VideoCodec::Av1 => PacketCodec::Av1 { library: &library },
        VideoCodec::H265 => bail!("H.265 video has no CPU decoder in this build"),
    };
    let count = decode_packets(
        packets.iter().map(|p| p.data.as_ref()),
        codec,
        |index, y, size, stride, range| {
            geometry.validate_plane(y, size, stride)?;
            // Legacy replay copies H.264 luma without range expansion, regardless of metadata.
            let bypass_range = codec == PacketCodec::H264 || range == ColorRange::Full;
            geometry.copy_validated(y, stride, bypass_range, output(index))
        },
    )?;
    ensure!(
        count == packets.len(),
        "decoded {count} frames from {} packets",
        packets.len()
    );
    Ok(())
}

// Fixed limited-range conversion, shared by every decoded frame.
const STUDIO_RANGE: [u8; 256] = {
    let mut values = [0; 256];
    let mut i = 0;
    while i < 256 {
        let value = ((i as i32 - 16) * 255 + 109).div_euclid(219);
        values[i] = if value < 0 {
            0
        } else if value > 255 {
            255
        } else {
            value as u8
        };
        i += 1;
    }
    values
};

struct LumaConverter {
    output: ImageSize,
    input: ImageSize,
    downscale: usize,
}
impl LumaConverter {
    fn new(output: ImageSize, downscale: usize) -> Result<Self> {
        let Some((width, height)) = output
            .width
            .checked_mul(downscale)
            .zip(output.height.checked_mul(downscale))
        else {
            bail!("geometry overflow");
        };
        ensure!(
            width > 0 && height > 0 && output.width.checked_mul(output.height).is_some(),
            "zero or overflowing geometry"
        );
        Ok(Self {
            output,
            input: ImageSize { width, height },
            downscale,
        })
    }

    fn validate_plane(&self, y: &[u8], size: ImageSize, stride: usize) -> Result<()> {
        kornia_staging_io::video::validate_y_plane(y, size, stride)?;
        ensure!(size == self.input, "decoded geometry disagrees with output");
        Ok(())
    }

    fn copy_validated(
        &self,
        y: &[u8],
        stride: usize,
        full_range: bool,
        out: Option<&mut [u8]>,
    ) -> Result<()> {
        let Some(gray) = out else {
            return Ok(());
        };
        ensure!(
            gray.len() == self.output.width * self.output.height,
            "output buffer size mismatch"
        );
        if self.downscale > 1 {
            kornia_staging_imgproc::resize::resize_area_u8_into::<1>(
                y,
                (self.input.width, self.input.height),
                stride,
                gray,
                (self.output.width, self.output.height),
            )?;
        } else {
            for (source, row) in y
                .chunks(stride)
                .take(self.input.height)
                .zip(gray.chunks_exact_mut(self.output.width))
            {
                if full_range {
                    row.copy_from_slice(&source[..self.input.width]);
                } else {
                    for (target, &pixel) in row.iter_mut().zip(source) {
                        *target = STUDIO_RANGE[usize::from(pixel)];
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl LumaConverter {
    fn convert(
        &self,
        y: &[u8],
        size: ImageSize,
        stride: usize,
        full_range: bool,
        out: Option<&mut [u8]>,
    ) -> Result<()> {
        self.validate_plane(y, size, stride)?;
        self.copy_validated(y, stride, full_range, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h264_replay_preserves_native_luma_without_range_conversion() -> Result<()> {
        let packets = [Packet {
            t: 0,
            data: include_bytes!(
                "../../../../kornia-staging/crates/kornia-staging-io/tests/data/black-16.h264"
            )
            .to_vec()
            .into(),
        }];
        for downscale in [1, 2] {
            let width = 16 / downscale as usize;
            let mut pixels = vec![0; width * width];
            let mut destination = Some(pixels.as_mut_slice());
            decode(
                &packets,
                VideoCodec::H264,
                downscale,
                width,
                width,
                |index| {
                    assert_eq!(index, 0);
                    destination.take()
                },
            )?;
            assert!(destination.is_none());
            assert_eq!(pixels, vec![16; width * width]);
        }
        Ok(())
    }

    #[test]
    fn invalid_picture_does_not_request_output_storage() {
        let geometry = LumaConverter::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            1,
        )
        .unwrap();
        let mut requests = 0;
        let result = decode_packets(
            [include_bytes!(
                "../../../../kornia-staging/crates/kornia-staging-io/tests/data/black-16.h264"
            )
            .as_slice()],
            PacketCodec::H264,
            |_, y, size, stride, range| {
                geometry.validate_plane(y, size, stride)?;
                requests += 1;
                geometry.copy_validated(y, stride, range == ColorRange::Full, None)
            },
        );
        assert!(result.is_err());
        assert_eq!(requests, 0);
    }

    #[test]
    fn limited_range_downscale_retains_the_observed_lut_gap() -> Result<()> {
        let y = [16, 16, 99, 99, 16, 16];
        let size = ImageSize {
            width: 2,
            height: 2,
        };
        let mut full = [255; 4];
        LumaConverter::new(size, 1)?.convert(&y, size, 4, false, Some(&mut full))?;
        assert_eq!(full, [0; 4]);
        let mut small = [0];
        LumaConverter::new(
            ImageSize {
                width: 1,
                height: 1,
            },
            2,
        )?
        .convert(&y, size, 4, false, Some(&mut small))?;
        assert_eq!(
            small,
            [16],
            "SF-18: downscale >1 bypasses the limited-range LUT"
        );
        Ok(())
    }
    #[test]
    fn full_range_copies_visible_rows_and_checks_destination() -> Result<()> {
        let size = ImageSize {
            width: 2,
            height: 2,
        };
        let converter = LumaConverter::new(size, 1)?;
        let mut out = [0; 4];
        converter.convert(&[1, 2, 99, 99, 3, 4], size, 4, true, Some(&mut out))?;
        assert_eq!(out, [1, 2, 3, 4]);
        assert!(
            converter
                .convert(&[1, 2, 3], size, 2, true, Some(&mut out))
                .is_err()
        );
        assert!(
            converter
                .convert(&[1, 2, 3, 4], size, 2, true, Some(&mut [0; 3]))
                .is_err()
        );
        assert!(
            converter
                .convert(
                    &[1; 8],
                    ImageSize {
                        width: 4,
                        height: 2
                    },
                    4,
                    true,
                    None
                )
                .is_err()
        );
        converter.convert(&[1, 2, 3, 4], size, 2, true, None)?;
        assert!(LumaConverter::new(size, 0).is_err());
        Ok(())
    }
}
