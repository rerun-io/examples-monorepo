//! Shared luma range conversion and area downscale over borrowed decoder planes.
use anyhow::{Result, bail, ensure};
use kornia_image::ImageSize;

/// Fixed studio-range (16..=235) to full-range (0..=255) luma lookup table.
pub const STUDIO_RANGE: [u8; 256] = {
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

/// Validates decoded luma geometry and writes into the destination gray8 buffer with optional area downscale.
#[derive(Debug, Clone, Copy)]
pub struct LumaConverter {
    pub output: ImageSize,
    pub input: ImageSize,
    pub downscale: usize,
}

impl LumaConverter {
    pub fn new(output: ImageSize, downscale: usize) -> Result<Self> {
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

    pub fn validate_plane(&self, y: &[u8], size: ImageSize, stride: usize) -> Result<()> {
        let extent = size
            .height
            .checked_sub(1)
            .and_then(|n| n.checked_mul(stride))
            .and_then(|n| n.checked_add(size.width));
        ensure!(
            size.width > 0 && stride >= size.width && extent.is_some_and(|n| n <= y.len()),
            "invalid decoded Y plane extent"
        );
        ensure!(
            size == self.input,
            "decoded geometry {}x{} disagrees with expected {}x{}",
            size.width,
            size.height,
            self.input.width,
            self.input.height
        );
        Ok(())
    }

    pub fn copy_validated(
        &self,
        y: &[u8],
        stride: usize,
        bypass_range: bool,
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
                if bypass_range {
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

    pub fn convert(
        &self,
        y: &[u8],
        size: ImageSize,
        stride: usize,
        bypass_range: bool,
        out: Option<&mut [u8]>,
    ) -> Result<()> {
        self.validate_plane(y, size, stride)?;
        self.copy_validated(y, stride, bypass_range, out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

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
