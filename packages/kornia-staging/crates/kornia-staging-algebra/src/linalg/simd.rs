//! Internal fixed-width SIMD helpers shared by `kornia-staging-{algebra,imgproc,slam}`.
//!
//! `mul_add` / `mul_sub` are strictly non-FMA (`add`/`sub` after `mul`) for scalar bit-exactness;
//! `fmadd` is separate for FMA-enabled kernels.
#![allow(unsafe_code)]

use std::any::TypeId;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

/// Runtime SIMD dispatch tier, detected once per process and optionally capped in tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SimdTier {
    /// Portable scalar fallback.
    Scalar = 0,
    /// x86_64 AVX2 (256-bit vectors without AVX-512).
    Avx2 = 1,
    /// x86_64 AVX2 + AVX-512F (512-bit vectors).
    Avx512 = 2,
    /// AArch64 NEON (128-bit vectors).
    Neon = 3,
}

static DETECTED_TIER: OnceLock<SimdTier> = OnceLock::new();
static DETECTED_FMA: OnceLock<bool> = OnceLock::new();
static TEST_TIER_CAP: AtomicU8 = AtomicU8::new(u8::MAX);
static TEST_TIER_LOCK: Mutex<()> = Mutex::new(());

fn detected_tier() -> SimdTier {
    *DETECTED_TIER.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                if std::is_x86_feature_detected!("avx512f") {
                    SimdTier::Avx512
                } else {
                    SimdTier::Avx2
                }
            } else {
                SimdTier::Scalar
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            SimdTier::Neon
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            SimdTier::Scalar
        }
    })
}

fn detected_fma() -> bool {
    *DETECTED_FMA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("fma")
        }
        #[cfg(target_arch = "aarch64")]
        {
            true
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            false
        }
    })
}

/// Active SIMD dispatch tier, respecting any test-only tier cap.
#[inline]
pub fn simd_tier() -> SimdTier {
    let detected = detected_tier();
    let cap = TEST_TIER_CAP.load(Ordering::Relaxed);
    if cap == u8::MAX {
        return detected;
    }
    match (detected, cap) {
        (_, 0) => SimdTier::Scalar,
        (SimdTier::Avx512, 1) => SimdTier::Avx2,
        _ => detected,
    }
}

/// Every SIMD tier supported by this host, from scalar up to the native maximum.
pub fn supported_simd_tiers() -> Vec<SimdTier> {
    match detected_tier() {
        SimdTier::Scalar => vec![SimdTier::Scalar],
        SimdTier::Avx2 => vec![SimdTier::Scalar, SimdTier::Avx2],
        SimdTier::Avx512 => vec![SimdTier::Scalar, SimdTier::Avx2, SimdTier::Avx512],
        SimdTier::Neon => vec![SimdTier::Scalar, SimdTier::Neon],
    }
}

/// Run `f` with the active SIMD tier capped at `cap` (test-only seam so lower tiers run on AVX-512 hosts).
///
/// The cap is process-global: concurrent tests that read [`simd_tier`] while `f` is executing
/// also observe the capped tier.
#[doc(hidden)]
pub fn with_simd_tier_cap<R>(cap: SimdTier, f: impl FnOnce() -> R) -> R {
    struct Reset(u8);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_TIER_CAP.store(self.0, Ordering::Release);
        }
    }
    let _lock = TEST_TIER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prev = TEST_TIER_CAP.swap(cap as u8, Ordering::AcqRel);
    let _reset = Reset(prev);
    f()
}

/// Narrow a generic slice to `&[f32]` when `S` is `f32`.
#[inline(always)]
pub fn as_f32_slice<S: 'static>(slice: &[S]) -> Option<&[f32]> {
    if TypeId::of::<S>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` equality guarantees `S` is `f32`, with identical layout and alignment.
        Some(unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<f32>(), slice.len()) })
    } else {
        None
    }
}

/// Narrow a generic mutable slice to `&mut [f32]` when `S` is `f32`.
#[inline(always)]
pub fn as_f32_slice_mut<S: 'static>(slice: &mut [S]) -> Option<&mut [f32]> {
    if TypeId::of::<S>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` equality guarantees `S` is `f32`, with identical layout and alignment.
        Some(unsafe {
            std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), slice.len())
        })
    } else {
        None
    }
}

/// True when `S` is `f32` and the active SIMD tier is vectorized (AVX2/AVX-512/NEON).
#[inline]
pub fn has_f32_simd<S: 'static>() -> bool {
    TypeId::of::<S>() == TypeId::of::<f32>() && simd_tier() != SimdTier::Scalar
}

/// True when `S` is `f32`, the active SIMD tier is vectorized, and the host has hardware FMA.
#[inline]
pub fn has_fma_f32_simd<S: 'static>() -> bool {
    has_f32_simd::<S>() && detected_fma()
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
macro_rules! simd_wrap {
    ($name:ident, $raw:ty, $elem:ty, $(#[$tf:meta])*, $splat:ident, $load:ident, $store:ident, $mul:ident, $comb:ident, $op:ident) => {
        #[derive(Clone, Copy)]
        pub struct $name(pub(super) $raw);
        impl $name {
            #[inline] $(#[$tf])* pub unsafe fn splat(v: $elem) -> Self { Self($splat(v)) }
            #[inline] $(#[$tf])* pub unsafe fn load(p: *const $elem) -> Self { Self($load(p)) }
            #[inline] $(#[$tf])* pub unsafe fn store(self, p: *mut $elem) { $store(p, self.0); }
            #[inline] $(#[$tf])* pub unsafe fn $op(self, b: Self, acc: Self) -> Self { Self($comb(acc.0, $mul(self.0, b.0))) }
        }
    };
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
macro_rules! simd_f32_extra {
    ($name:ident, $n:literal, $(#[$tf:meta])*, $zero:expr, |$a:ident, $b:ident, $acc:ident| $fmadd:expr $(, $(#[$etf:meta])* $extra_name:ident ($($p:ident : $pt:ty),*) -> $ret:ty { |$s:ident| $body:expr })*) => {
        impl $name {
            #[inline] $(#[$tf])* pub unsafe fn zero() -> Self { Self($zero) }
            #[inline] $(#[$tf])* pub unsafe fn to_array(self) -> [f32; $n] { let mut o = [0.0; $n]; self.store(o.as_mut_ptr()); o }
            #[inline] $(#[$tf])* #[cfg_attr(target_arch = "x86_64", target_feature(enable = "fma"))] pub unsafe fn fmadd(self, $b: Self, $acc: Self) -> Self { let $a = self; $fmadd }
            $(#[inline] $(#[$etf])* pub unsafe fn $extra_name(self, $($p: $pt),*) -> $ret { let $s = self; $body })*
        }
    };
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use std::arch::aarch64::*;
    simd_wrap!(F32x4, float32x4_t, f32, , vdupq_n_f32, vld1q_f32, vst1q_f32, vmulq_f32, vaddq_f32, mul_add);
    simd_wrap!(F64x2, float64x2_t, f64, , vdupq_n_f64, vld1q_f64, vst1q_f64, vmulq_f64, vsubq_f64, mul_sub);
    simd_f32_extra!(F32x4, 4, , vdupq_n_f32(0.0), |a, b, acc| Self(vfmaq_f32(acc.0, a.0, b.0)),
        update_nonzero(x: Self, y: Self) -> Self { |s| Self(vbslq_f32(vceqzq_f32(s.0), y.0, s.mul_add(x,y).0)) },
        add(b: Self) -> Self { |s| Self(vaddq_f32(s.0, b.0)) },
        mul(b: Self) -> Self { |s| Self(vmulq_f32(s.0, b.0)) });
    macro_rules! pair_simd {
        ($name:ident, $half:ident, $elem:ty, $half_n:literal, $op:ident) => {
            #[derive(Clone, Copy)]
            pub struct $name(pub(super) [$half; 2]);
            impl $name {
                #[inline]
                pub unsafe fn splat(v: $elem) -> Self {
                    Self([$half::splat(v); 2])
                }
                #[inline]
                pub unsafe fn load(p: *const $elem) -> Self {
                    Self([$half::load(p), $half::load(p.add($half_n))])
                }
                #[inline]
                pub unsafe fn store(self, p: *mut $elem) {
                    self.0[0].store(p);
                    self.0[1].store(p.add($half_n));
                }
                #[inline]
                pub unsafe fn $op(self, b: Self, acc: Self) -> Self {
                    Self([
                        self.0[0].$op(b.0[0], acc.0[0]),
                        self.0[1].$op(b.0[1], acc.0[1]),
                    ])
                }
            }
        };
    }
    pair_simd!(F32x8, F32x4, f32, 4, mul_add);
    pair_simd!(F64x4, F64x2, f64, 2, mul_sub);
    simd_f32_extra!(F32x8, 8, , [F32x4::zero(); 2], |a, b, acc| Self([a.0[0].fmadd(b.0[0], acc.0[0]), a.0[1].fmadd(b.0[1], acc.0[1])]),
        add(b: Self) -> Self { |s| Self([s.0[0].add(b.0[0]), s.0[1].add(b.0[1])]) },
        fold_sum_4() -> F32x4 { |s| s.0[0].add(s.0[1]) });
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;
    simd_wrap!(F32x4, __m128, f32, , _mm_set1_ps, _mm_loadu_ps, _mm_storeu_ps, _mm_mul_ps, _mm_add_ps, mul_add);
    simd_wrap!(F32x8, __m256, f32, #[target_feature(enable = "avx2")], _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_mul_ps, _mm256_add_ps, mul_add);
    simd_wrap!(F64x2, __m128d, f64, , _mm_set1_pd, _mm_loadu_pd, _mm_storeu_pd, _mm_mul_pd, _mm_sub_pd, mul_sub);
    simd_wrap!(F64x4, __m256d, f64, #[target_feature(enable = "avx2")], _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_mul_pd, _mm256_sub_pd, mul_sub);
    simd_f32_extra!(F32x4, 4, , _mm_setzero_ps(), |a, b, acc| Self(_mm_fmadd_ps(a.0, b.0, acc.0)),
        add(b: Self) -> Self { |s| Self(_mm_add_ps(s.0, b.0)) },
        update_nonzero(x: Self, y: Self) -> Self { |s| { let mask = _mm_cmpeq_ps(s.0,_mm_setzero_ps()); Self(_mm_or_ps(_mm_and_ps(mask,y.0),_mm_andnot_ps(mask,s.mul_add(x,y).0))) } },
        mul(b: Self) -> Self { |s| Self(_mm_mul_ps(s.0, b.0)) });
    simd_f32_extra!(F32x8, 8, #[target_feature(enable = "avx2")], _mm256_setzero_ps(), |a, b, acc| Self(_mm256_fmadd_ps(a.0, b.0, acc.0)),
        #[target_feature(enable = "avx2")] add(b: Self) -> Self { |s| Self(_mm256_add_ps(s.0, b.0)) },
        #[target_feature(enable = "avx2")] fold_sum_4() -> F32x4 { |s| F32x4(_mm_add_ps(_mm256_castps256_ps128(s.0), _mm256_extractf128_ps(s.0, 1))) });

    impl From<__m256> for F32x8 {
        #[inline(always)]
        fn from(v: __m256) -> Self {
            Self(v)
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub use imp::{F32x4, F32x8, F64x2, F64x4};

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl F32x8 {
    /// Fold 8 lanes into a scalar in `nalgebra::dotx`'s exact 8-way non-FMA order.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub unsafe fn fold_dot8(self) -> f32 {
        let l = self.fold_sum_4().to_array();
        let mut d = 0.0f32;
        d += l[0];
        d += l[1];
        d += l[2];
        d += l[3];
        d
    }

    /// Fold 8 lanes to 4 with an optional `c * t` four-lane remainder fused in where each architecture's kernel did
    /// before the unification (aarch64 into the low half before the fold, x86 after it), so both stay bit-identical.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    pub unsafe fn fold_sum_4_fma(self, tail: Option<(F32x4, F32x4)>) -> F32x4 {
        #[cfg(target_arch = "aarch64")]
        {
            let low = match tail {
                Some((c, t)) => c.fmadd(t, self.0[0]),
                None => self.0[0],
            };
            low.add(self.0[1])
        }
        #[cfg(target_arch = "x86_64")]
        {
            let folded = self.fold_sum_4();
            match tail {
                Some((c, t)) => c.fmadd(t, folded),
                None => folded,
            }
        }
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod tests {
    use super::*;

    /// At 1e8 an f32 ulp is 8, so the two fold orders differ: the remainder must land where each kernel put it.
    #[test]
    #[allow(unsafe_code)]
    fn the_remainder_fuses_where_each_architecture_did_before() {
        if !has_fma_f32_simd::<f32>() {
            return;
        }
        let (low, high) = ([1.0e8f32, 3.0, -2.5, 0.1], [-1.0e8f32, 0.7, 4.0, 1e-3]);
        let (c, t) = ([0.3f32, -1.1, 2.2, 5.5], [7.0f32, 0.9, -0.4, 1.25]);
        let lanes: Vec<f32> = low.iter().chain(&high).copied().collect();
        // SAFETY: the CPU check above; every load reads 4 or 8 initialised f32.
        let got = unsafe {
            F32x8::load(lanes.as_ptr())
                .fold_sum_4_fma(Some((F32x4::load(c.as_ptr()), F32x4::load(t.as_ptr()))))
                .to_array()
        };
        let want: [f32; 4] = std::array::from_fn(|k| {
            if cfg!(target_arch = "aarch64") {
                c[k].mul_add(t[k], low[k]) + high[k]
            } else {
                c[k].mul_add(t[k], low[k] + high[k])
            }
        });
        assert_eq!(got, want);
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl F32x4 {
    /// Transpose four 4-lane column vectors into four 4-lane row vectors.
    ///
    /// # Safety
    /// The CPU must support SSE (on x86_64) or NEON (on aarch64).
    #[inline]
    pub unsafe fn transpose(columns: [Self; 4]) -> [Self; 4] {
        #[cfg(target_arch = "x86_64")]
        {
            let [mut a, mut b, mut c, mut d] = columns.map(|v| v.0);
            std::arch::x86_64::_MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
            [a, b, c, d].map(Self)
        }
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let [a, b, c, d] = columns.map(|v| v.0);
            let (ac, bd) = (vzipq_f32(a, c), vzipq_f32(b, d));
            [
                vzip1q_f32(ac.0, bd.0),
                vzip2q_f32(ac.0, bd.0),
                vzip1q_f32(ac.1, bd.1),
                vzip2q_f32(ac.1, bd.1),
            ]
            .map(Self)
        }
    }
}
