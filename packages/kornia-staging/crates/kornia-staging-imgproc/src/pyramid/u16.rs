//! Exact integer Gaussian downsampling with reusable row scratch.
use super::geometry::{reflect101_composed, reflect101_high, reflect101_low};
use kornia_image::{Image, ImageError};

const KERNEL: [i32; 5] = [1, 4, 6, 4, 1];

/// Filter with `[1,4,6,4,1]` in both axes and floor-half the dimensions.
/// Borders use reflect-101; i32 intermediates retain all precision until the
/// final `(sum + 128) >> 8`. This convenience entry point allocates one temporary row. Use
/// [`super::PyramidPlanU16`] to reuse storage across frames.
///
/// # Arguments
/// * `src` - Dense, single-channel u16 image, at least 3 by 3.
/// * `dst` - Destination with dimensions `(src.width()/2, src.height()/2)`.
///
/// # Errors
/// Rejects incompatible geometry before writing output.
///
/// # Examples
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_staging_imgproc::pyramid::pyrdown_floor_u16;
/// let src = Image::from_size_val(ImageSize { width: 9, height: 7 }, 4242u16)?;
/// let mut dst = Image::from_size_val(ImageSize { width: 4, height: 3 }, 0u16)?;
/// pyrdown_floor_u16(&src, &mut dst)?;
/// assert!(dst.as_slice().iter().all(|&pixel| pixel == 4242));
/// # Ok::<(), kornia_image::ImageError>(())
/// ```
pub fn pyrdown_floor_u16(src: &Image<u16, 1>, dst: &mut Image<u16, 1>) -> Result<(), ImageError> {
    if src.width() < 3 || src.height() < 3 {
        return Err(ImageError::InvalidImageSize(
            src.width(),
            src.height(),
            3,
            3,
        ));
    }
    if dst.width() != src.width() / 2 || dst.height() != src.height() / 2 {
        return Err(ImageError::InvalidImageSize(
            dst.width(),
            dst.height(),
            src.width() / 2,
            src.height() / 2,
        ));
    }
    let mut scratch = vec![0; src.width()];
    pyrdown_floor_u16_with_scratch(src, dst, &mut scratch);
    Ok(())
}

/// Filter five reflected `u16` rows vertically into `band` and horizontally into `out` using AVX2.
///
/// Returns the first remaining source column and destination column. Column zero is reflected
/// separately by the caller.
///
/// # Safety
/// - The CPU must support AVX2.
/// - Every slice in `rows` must have length `>= band.len()`, and `out.len() >= band.len() / 2`.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn filter_row(rows: [&[u16]; 5], band: &mut [i32], out: &mut [u16]) -> (usize, usize) {
    use core::arch::x86_64::*;
    debug_assert!(rows.iter().all(|r| r.len() >= band.len()));
    debug_assert!(out.len() >= band.len() / 2);
    let kernel = |a, b, c, d, e| {
        let odd = _mm256_slli_epi32::<2>(_mm256_add_epi32(b, d));
        let even = _mm256_add_epi32(a, e);
        _mm256_add_epi32(
            _mm256_add_epi32(odd, even),
            _mm256_mullo_epi32(c, _mm256_set1_epi32(6)),
        )
    };
    let mut x = 0;
    // SAFETY: all rows and band have the same length. Each iteration
    // widens eight consecutive samples before multiplying or adding.
    unsafe {
        while x + 8 <= band.len() {
            let load =
                |i: usize| _mm256_cvtepu16_epi32(_mm_loadu_si128(rows[i].as_ptr().add(x).cast()));
            let sum = kernel(load(0), load(1), load(2), load(3), load(4));
            _mm256_storeu_si256(band.as_mut_ptr().add(x).cast(), sum);
            x += 8;
        }
    }
    let mut c = 1;
    // SAFETY: x columns have been written. Three overlapping 16-sample
    // windows end at 2*c+17. The last output corresponds to 2*c+14.
    unsafe {
        while 2 * c + 18 <= x {
            let load =
                |offset: usize| _mm256_loadu_si256(band.as_ptr().add(2 * c - 2 + offset).cast());
            // shufps selects even/odd columns in order 0,1,4,5,2,3,6,7.
            // Packing the two halves below undoes this permutation.
            let split = |a, b| {
                let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
                (
                    _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b)),
                    _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(a, b)),
                )
            };
            let (a, b) = split(load(0), load(8));
            let (mid, d) = split(load(2), load(10));
            let (e, _) = split(load(4), load(12));
            let sum = kernel(a, b, mid, d, e);
            let rounded = _mm256_srli_epi32::<8>(_mm256_add_epi32(sum, _mm256_set1_epi32(128)));
            let packed = _mm_packus_epi32(
                _mm256_castsi256_si128(rounded),
                _mm256_extracti128_si256::<1>(rounded),
            );
            _mm_storeu_si128(
                out.as_mut_ptr().add(c).cast(),
                _mm_shuffle_epi32::<0xd8>(packed),
            );
            c += 8;
        }
    }
    (x, c)
}

/// Filter five reflected `u16` rows vertically into `band` and horizontally into `out` using NEON.
///
/// Returns the first remaining source column and destination column.
///
/// # Safety
/// - The CPU must support NEON.
/// - Every slice in `rows` must have length `>= band.len()`, and `out.len() >= band.len() / 2`.
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn filter_row(rows: [&[u16]; 5], band: &mut [i32], out: &mut [u16]) -> (usize, usize) {
    use core::arch::aarch64::*;
    debug_assert!(rows.iter().all(|r| r.len() >= band.len()));
    debug_assert!(out.len() >= band.len() / 2);
    let mut x = 0;
    let mut c = 1;
    // SAFETY: equal row lengths, four widened samples per vertical
    // iteration. Horizontal loads end at 2*c+13 within the written band.
    // Every sum fits in 24 bits and out has floor(band.len()/2) entries.
    unsafe {
        let kernel = |a, b, m, d, e| {
            let odd = vshlq_n_s32::<2>(vaddq_s32(b, d));
            vmlaq_n_s32(vaddq_s32(vaddq_s32(a, e), odd), m, 6)
        };
        while x + 4 <= band.len() {
            let load =
                |i: usize| vreinterpretq_s32_u32(vmovl_u16(vld1_u16(rows[i].as_ptr().add(x))));
            vst1q_s32(
                band.as_mut_ptr().add(x),
                kernel(load(0), load(1), load(2), load(3), load(4)),
            );
            x += 4;
        }
        // Adjacent windows share eight inputs. Keep even and odd columns
        // in registers so only one new deinterleaving load is needed.
        if x >= 16 {
            let mut current = vld2q_s32(band.as_ptr());
            while 2 * c + 14 <= x && c + 4 <= out.len() {
                let next = vld2q_s32(band.as_ptr().add(2 * c + 6));
                let sum = kernel(
                    current.0,
                    current.1,
                    vextq_s32::<1>(current.0, next.0),
                    vextq_s32::<1>(current.1, next.1),
                    vextq_s32::<2>(current.0, next.0),
                );
                vst1_u16(
                    out.as_mut_ptr().add(c),
                    vreinterpret_u16_s16(vrshrn_n_s32::<8>(sum)),
                );
                current = next;
                c += 4;
            }
        }
    }
    (x, c)
}

/// Filter a level whose geometry and scratch have already been checked.
///
/// # Arguments
/// As [`pyrdown_floor_u16`]. Source sides must be at least three, destination sides
/// must be floor-halved, and scratch must cover the source width.
///
/// # Panics
/// Indexing may panic if these preconditions are not met.
#[inline]
pub(super) fn pyrdown_floor_u16_with_scratch(
    src: &Image<u16, 1>,
    dst: &mut Image<u16, 1>,
    scratch: &mut [i32],
) {
    let src_width: usize = src.width();
    let src_height: usize = src.height();
    let dst_width: usize = dst.width();
    debug_assert_eq!(dst_width, src_width >> 1);
    debug_assert_eq!(dst.height(), src_height >> 1);
    let pixels = src.as_slice();
    let output = dst.as_slice_mut();
    #[cfg(target_arch = "x86_64")]
    let simd = matches!(
        kornia_staging_algebra::linalg::simd::simd_tier(),
        kornia_staging_algebra::linalg::simd::SimdTier::Avx2
            | kornia_staging_algebra::linalg::simd::SimdTier::Avx512
    );
    #[cfg(target_arch = "aarch64")]
    let simd = true;

    // Vertical convolution, one accumulator row per destination row.
    for (r, out_row) in output.chunks_exact_mut(dst_width).enumerate() {
        let row2 = 2 * r;
        let rows = [
            reflect101_low(row2, 2),
            reflect101_low(row2, 1),
            row2,
            reflect101_high(row2 + 1, src_height),
            reflect101_high(row2 + 2, src_height),
        ];
        let [row_m2, row_m1, row_0, row_p1, row_p2] =
            rows.map(|row| &pixels[row * src_width..][..src_width]);
        // `tmp(r, c)`, one contiguous run of `c` rather than one column of it.
        let band: &mut [i32] = &mut scratch[..src_width];
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let (start, tail) = if simd {
            // SAFETY: AVX2 checked or baseline NEON. All five rows and
            // band span src_width, out_row spans src_width/2.
            #[allow(unsafe_code)]
            unsafe {
                filter_row([row_m2, row_m1, row_0, row_p1, row_p2], band, out_row)
            }
        } else {
            (0, 1)
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (start, tail) = (0, 1);
        for c in start..src_width {
            band[c] = KERNEL[0] * i32::from(row_m2[c])
                + KERNEL[1] * i32::from(row_m1[c])
                + KERNEL[2] * i32::from(row_0[c])
                + KERNEL[3] * i32::from(row_p1[c])
                + KERNEL[4] * i32::from(row_p2[c]);
        }
        // Consume the vertical row immediately. Reflection is about the source
        // width, and rounding still occurs only after both integer passes.
        for c in std::iter::once(0).chain(tail..dst_width) {
            let pixel = &mut out_row[c];
            // Interior five-tap windows are contiguous. Peel low/high border columns to keep
            // reflection arithmetic out of the large interior loop.
            let value: i32 = match (2 * c)
                .checked_sub(2)
                .and_then(|first| band.get(first..)?.first_chunk::<5>())
            {
                Some(window) => {
                    KERNEL[0] * window[0]
                        + KERNEL[1] * window[1]
                        + KERNEL[2] * window[2]
                        + KERNEL[3] * window[3]
                        + KERNEL[4] * window[4]
                }
                None => {
                    // Floor halving puts the last tap at most one past the edge.
                    let columns =
                        [0, 1, 2, 3, 4].map(|k| reflect101_composed(2 * c + k, src_width));
                    KERNEL[0] * band[columns[0]]
                        + KERNEL[1] * band[columns[1]]
                        + KERNEL[2] * band[columns[2]]
                        + KERNEL[3] * band[columns[3]]
                        + KERNEL[4] * band[columns[4]]
                }
            };
            // `T val = ((val_int + (1 << 7)) >> 8)`. The
            // accumulator peaks at 65535 * 16 * 16, so the shift lands back in
            // `u16` exactly and the cast never truncates.
            *pixel = ((value + (1 << 7)) >> 8) as u16;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    use crate::test_fixtures::{random_image, zeros};

    #[test]
    fn checked_boundary_rejects_invalid_geometry_before_writing() {
        let source = zeros(9, 7);
        let mut wrong = Image::from_size_val(
            kornia_image::ImageSize {
                width: 5,
                height: 3,
            },
            123,
        )
        .unwrap();
        assert!(pyrdown_floor_u16(&source, &mut wrong).is_err());
        assert!(wrong.as_slice().iter().all(|&value| value == 123));
        assert!(pyrdown_floor_u16(&zeros(2, 7), &mut zeros(1, 3)).is_err());
    }
    /// Independent reflect-101 implementation that repeatedly mirrors into `[0, n)`.
    fn reflect101_naive(mut index: i64, n: i64) -> i64 {
        assert!(n >= 2, "reflect-101 needs at least two samples");
        loop {
            if index < 0 {
                index = -index;
            } else if index >= n {
                index = 2 * (n - 1) - index;
            } else {
                return index;
            }
        }
    }

    /// Independent direct 5x5 convolution with reflect-101 borders and one final rounding.
    fn subsample_naive(src: &Image<u16, 1>) -> Image<u16, 1> {
        let width: usize = src.width() >> 1;
        let height: usize = src.height() >> 1;
        let mut dst: Image<u16, 1> = zeros(width, height);
        for r in 0..height {
            for c in 0..width {
                let mut sum: i64 = 0;
                for (dy, ky) in KERNEL.iter().enumerate() {
                    let y: i64 =
                        reflect101_naive(2 * r as i64 + dy as i64 - 2, src.height() as i64);
                    for (dx, kx) in KERNEL.iter().enumerate() {
                        let x: i64 =
                            reflect101_naive(2 * c as i64 + dx as i64 - 2, src.width() as i64);
                        let pixel: i64 =
                            i64::from(src.get_pixel(x as usize, y as usize, 0).copied().unwrap());
                        sum += i64::from(*ky) * i64::from(*kx) * pixel;
                    }
                }
                dst.set_pixel(c, r, 0, ((sum + 128) >> 8) as u16).unwrap();
            }
        }
        dst
    }

    #[test]
    fn border101_matches_the_naive_reflection_over_its_whole_domain() {
        for n in 2i64..24 {
            // Check high-end reflection on `[0, 2*(n-1)]` and absolute-value reflection below
            // zero against the independent implementation.
            for x in 0..=2 * (n - 1) {
                assert_eq!(
                    reflect101_high(x as usize, n as usize) as i64,
                    reflect101_naive(x, n),
                    "border101({x}, {n})"
                );
            }
            for x in -(n - 1)..0 {
                assert_eq!(
                    reflect101_low(0, (-x) as usize) as i64,
                    reflect101_naive(x, n),
                    "abs({x}) for n = {n}"
                );
            }
        }
    }

    /// Compare with kornia's independent integer pyramid filter.
    /// Both use `[1,4,6,4,1]`, reflect-101 and one rounding `(sum + 128) >> 8`.
    /// Use unshifted values 0–255: filtering widened `v << 8` and narrowing afterwards
    /// rounds at a different magnitude and need not agree. Even dimensions avoid
    /// kornia's ceil-half versus this crate's floor-half geometry difference.
    #[test]
    fn subsample_matches_kornia_pyrdown_u8_on_byte_valued_pixels() {
        use kornia_image::{Image, ImageSize};

        for (width, height, seed) in [(16usize, 12usize, 11u64), (64, 64, 12), (34, 18, 13)] {
            let bytes: Vec<u8> = {
                let mut state: u64 = seed | 1;
                (0..width * height)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        (state >> 33) as u8
                    })
                    .collect()
            };

            let source: Image<u8, 1> =
                Image::new(ImageSize { width, height }, bytes.clone()).unwrap();
            let mut kornia_out: Image<u8, 1> = Image::from_size_val(
                ImageSize {
                    width: width / 2,
                    height: height / 2,
                },
                0u8,
            )
            .unwrap();
            kornia_imgproc::pyramid::pyrdown_u8(&source, &mut kornia_out).unwrap();

            // Our own subsample over the same values, held in `u16` with no shift.
            let mut ours: Image<u16, 1> = zeros(width, height);
            for (pixel, byte) in ours.as_slice_mut().iter_mut().zip(&bytes) {
                *pixel = u16::from(*byte);
            }
            let mut got: Image<u16, 1> = zeros(width / 2, height / 2);
            pyrdown_floor_u16(&ours, &mut got).unwrap();

            let expected: Vec<u16> = kornia_out
                .as_slice()
                .iter()
                .map(|byte| u16::from(*byte))
                .collect();
            assert_eq!(got.as_slice(), expected.as_slice(), "{width}x{height}");
        }
    }

    #[test]
    fn full_range_rows_match_naive_across_vector_tails() {
        let large = random_image(515, 519, 71);
        let mut pyramid = crate::pyramid::PyramidPlanU16::new(large.size(), 1).unwrap();
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| pyramid.run(&large))
            .unwrap();
        assert_eq!(
            pyramid.levels()[1].as_slice(),
            subsample_naive(&large).as_slice()
        );
        for width in 63..98 {
            let image = random_image(width, 13, width as u64);
            let mut got = zeros(width / 2, 6);
            pyrdown_floor_u16(&image, &mut got).unwrap();
            assert_eq!(got.as_slice(), subsample_naive(&image).as_slice());
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// The separable, `abs`/`border101` implementation with its
        /// row-major accumulator and a direct 5x5 convolution with true
        /// reflect-101 borders agree bit for bit, on even and odd sizes alike.
        #[test]
        fn subsample_matches_a_naive_5x5_convolution(
            width in 3usize..40,
            height in 3usize..40,
            seed in any::<u64>(),
        ) {
            let image: Image<u16, 1> = random_image(width, height, seed);
            let expected: Image<u16, 1> = subsample_naive(&image);
            let mut got: Image<u16, 1> = zeros(width >> 1, height >> 1);
            pyrdown_floor_u16(&image, &mut got).unwrap();
            prop_assert_eq!(got.as_slice(), expected.as_slice());
        }

        /// Every level of a whole pyramid, not just the first subsample.
        #[test]
        fn every_pyramid_level_matches_the_naive_reference(
            width in 24usize..70,
            height in 24usize..70,
            seed in any::<u64>(),
        ) {
            let image: Image<u16, 1> = random_image(width, height, seed);
            let mut pyramid = super::super::PyramidPlanU16::new(image.size(), 3).unwrap();
            pyramid.run(&image).unwrap();
            let mut expected: Image<u16, 1> = image.clone();
            for level in 1..pyramid.levels().len() {
                expected = subsample_naive(&expected);
                prop_assert_eq!(pyramid.levels().get(level).unwrap().as_slice(), expected.as_slice());
            }
        }

        /// A subsampled level never exceeds the source's range: the kernel is a
        /// normalized average, so it cannot overshoot and cannot wrap the cast.
        #[test]
        fn subsample_stays_inside_the_source_range(
            width in 3usize..40,
            height in 3usize..40,
            seed in any::<u64>(),
        ) {
            let image: Image<u16, 1> = random_image(width, height, seed);
            let mut pyramid = super::super::PyramidPlanU16::new(image.size(), 1).unwrap();
            pyramid.run(&image).unwrap();
            let low: u16 = *image.as_slice().iter().min().unwrap();
            let high: u16 = *image.as_slice().iter().max().unwrap();
            for pixel in pyramid.levels().get(1).unwrap().as_slice() {
                prop_assert!(*pixel >= low && *pixel <= high);
            }
        }
    }
}
