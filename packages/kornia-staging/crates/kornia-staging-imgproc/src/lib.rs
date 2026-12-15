//! Image processing extensions prepared for kornia-imgproc.
#![deny(missing_docs)]

pub mod anneal_scan;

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
