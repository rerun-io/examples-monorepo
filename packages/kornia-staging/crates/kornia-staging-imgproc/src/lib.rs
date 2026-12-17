//! Image processing extensions prepared for kornia-imgproc.
//!
//! # Parallelism convention
//!
//! Helpers in [`color`], [`pyramid`], and [`features`] fan out across Rayon only when invoked
//! from inside a caller-owned multi-thread Rayon pool (`rayon::current_thread_index().is_some()`
//! and `rayon::current_num_threads() > 1`), and never touch Rayon's global thread pool. Calling
//! them from a regular thread or a 1-thread pool always runs serially.
#![deny(missing_docs)]

/// Image resizing and pooling.
pub mod resize;

/// Image interpolation.
pub mod interpolation;

/// Feature extraction and decoding.
#[cfg(feature = "features")]
pub mod features;

/// Contour geometry.
pub mod contours;

/// Pixel depth and color conversions.
pub mod color;

/// Gaussian image pyramids.
pub mod pyramid;

/// Fixed-point remap tables, and the dual-fisheye stitch into equirectangular hemisphere tiles.
pub mod panorama;

/// Sparse optical flow.
pub mod optical_flow;

#[cfg(all(any(test, feature = "test-fixtures"), feature = "features"))]
pub mod test_fixtures;

/// Worker count of the enclosing Rayon pool when invoked from a multi-thread worker.
/// Returns `None` outside a pool or on a single-thread pool so helpers never touch Rayon's global pool.
#[inline]
pub(crate) fn caller_pool_threads() -> Option<usize> {
    rayon::current_thread_index()
        .is_some()
        .then(rayon::current_num_threads)
        .filter(|&threads| threads > 1)
}
