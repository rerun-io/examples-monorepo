//! Integer grayscale depth conversion.
use kornia_image::{Image, ImageError};

/// Densify padded byte rows during widening, without an intermediate copy.
///
/// # Arguments
/// * `src` - Byte storage covering `stride * dst.height()` elements.
/// * `stride` - Source row pitch in bytes.
/// * `dst` - Dense destination; its size defines the visible source rectangle.
///
/// # Errors
/// Returns [`ImageError::InvalidImageSize`] if the source row is too short or
/// the storage does not contain the requested number of full rows.
pub fn widen_u8_shift8_strided(
    src: &[u8],
    stride: usize,
    dst: &mut Image<u16, 1>,
) -> Result<(), ImageError> {
    let width = dst.width();
    let height = dst.height();
    if stride < width {
        return Err(ImageError::InvalidImageSize(stride, height, width, height));
    }
    if let Some(source_rows) = src.len().checked_div(stride) {
        if source_rows < height {
            return Err(ImageError::InvalidImageSize(
                stride,
                source_rows,
                stride,
                height,
            ));
        }
    }
    widen_u8_shift8_strided_unchecked(src, stride, dst);
    Ok(())
}

/// Widen previously validated padded byte rows into a dense image.
///
/// Each visible byte becomes `u16::from(byte) << 8`. Storage and size checks
/// belong at the caller's ingest boundary; this operation allocates no memory.
///
/// # Arguments
/// * `src` - Byte storage covering `stride * dst.height()` elements.
/// * `stride` - Source row pitch, at least `dst.width()`.
/// * `dst` - Dense destination defining the visible source rectangle.
///
/// # Panics
/// May panic if the caller has not met the source storage and stride requirements.
#[inline]
pub fn widen_u8_shift8_strided_unchecked(src: &[u8], stride: usize, dst: &mut Image<u16, 1>) {
    let width = dst.width();
    if width == 0 {
        return;
    }
    let src = &src[..stride * dst.height()];
    let dst = dst.as_slice_mut();
    // Camera-level parallelism already covers small views. Split large
    // images only on an existing worker, never on Rayon's global pool.
    if dst.len() >= 512 * 1024 && crate::caller_pool_threads().is_some() {
        use rayon::prelude::*;
        let rows = (dst.len() / width).div_ceil(2);
        dst.par_chunks_mut(rows * width)
            .zip(src.par_chunks(rows * stride))
            .for_each(|(out, input)| widen_rows(input, stride, width, out));
    } else {
        widen_rows(src, stride, width, dst);
    }
}

#[allow(unsafe_code)]
fn widen_rows(src: &[u8], stride: usize, width: usize, dst: &mut [u16]) {
    let (width, stride) = if width == stride {
        (dst.len(), dst.len())
    } else {
        (width, stride)
    };
    if width == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(
        kornia_staging_algebra::linalg::simd::simd_tier(),
        kornia_staging_algebra::linalg::simd::SimdTier::Avx2
            | kornia_staging_algebra::linalg::simd::SimdTier::Avx512
    ) {
        // SAFETY: active SIMD tier guarantees AVX2 support.
        return unsafe { widen_avx2(src, stride, width, dst) };
    }
    for (source, target) in src.chunks_exact(stride).zip(dst.chunks_exact_mut(width)) {
        #[cfg(target_arch = "aarch64")]
        let (source, target) = {
            use core::arch::aarch64::*;
            let (bytes, tail) = source[..width].as_chunks::<16>();
            let (words, rest) = target.as_chunks_mut::<16>();
            for (input, output) in bytes.iter().zip(words) {
                // SAFETY: one 16-byte input and two eight-word outputs.
                unsafe {
                    let v = vld1q_u8(input.as_ptr());
                    vst1q_u16(
                        output.as_mut_ptr(),
                        vshlq_n_u16::<8>(vmovl_u8(vget_low_u8(v))),
                    );
                    vst1q_u16(
                        output.as_mut_ptr().add(8),
                        vshlq_n_u16::<8>(vmovl_high_u8(v)),
                    );
                }
            }
            (tail, rest)
        };
        for (pixel, byte) in target.iter_mut().zip(source) {
            *pixel = u16::from(*byte) << 8;
        }
    }
}

/// Widen `u8` rows to `u16 << 8` using AVX2.
///
/// # Safety
/// - The CPU must support AVX2.
/// - `stride >= width`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn widen_avx2(src: &[u8], stride: usize, width: usize, dst: &mut [u16]) {
    use core::arch::x86_64::*;
    debug_assert!(stride >= width);
    for (source, target) in src.chunks_exact(stride).zip(dst.chunks_exact_mut(width)) {
        let (bytes, tail) = source[..width].as_chunks::<16>();
        let (words, rest) = target.as_chunks_mut::<16>();
        for (input, output) in bytes.iter().zip(words) {
            // SAFETY: the chunks span exactly 16 bytes and 16 words.
            unsafe {
                let v = _mm_loadu_si128(input.as_ptr().cast());
                _mm256_storeu_si256(
                    output.as_mut_ptr().cast(),
                    _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(v)),
                );
            }
        }
        for (pixel, byte) in rest.iter_mut().zip(tail) {
            *pixel = u16::from(*byte) << 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::zeros;

    #[test]
    fn rejects_short_rows_and_unrepresentable_source_geometry() {
        let mut image = zeros(2, 2);
        for (bytes, stride) in [(&[0; 4][..], 1), (&[0; 3][..], 2), (&[][..], usize::MAX)] {
            assert!(matches!(
                widen_u8_shift8_strided(bytes, stride, &mut image),
                Err(ImageError::InvalidImageSize(..))
            ));
            assert_eq!(image.as_slice(), &[0; 4]);
        }
    }

    #[test]
    fn widens_padded_rows_without_changing_allocation() {
        let mut image = zeros(2, 2);
        let pointer = image.as_slice().as_ptr();
        widen_u8_shift8_strided(&[0, 255, 99, 1, 128, 99], 3, &mut image).unwrap();
        assert_eq!(image.as_slice(), &[0, 65280, 256, 32768]);
        assert_eq!(image.as_slice().as_ptr(), pointer);
    }

    #[test]
    fn widens_odd_row_bands_with_padding_and_vector_tails() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (width, height) = (1027, 513);
        for stride in [width, width + 7] {
            let src: Vec<u8> = (0..stride * height).map(|i| i as u8).collect();
            let mut image = zeros(width, height);
            pool.install(|| widen_u8_shift8_strided(&src, stride, &mut image))
                .unwrap();
            for (i, &value) in image.as_slice().iter().enumerate() {
                assert_eq!(value, u16::from(src[i / width * stride + i % width]) << 8);
            }
        }
    }

    #[test]
    fn accepts_empty_images() {
        widen_u8_shift8_strided(&[], 0, &mut zeros(0, 4)).unwrap();
        widen_u8_shift8_strided(&[], 4, &mut zeros(4, 0)).unwrap();
    }
}
