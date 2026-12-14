//! Linear algebra kernels.

/// Deterministic pivoted fixed-size LDLT.
pub mod ldlt;

/// In-place Householder QR and scaled Givens rotations.
pub mod qr;

#[doc(hidden)]
#[allow(missing_docs)]
pub mod simd;
