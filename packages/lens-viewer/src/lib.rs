//! Canonical-viewer extension for lens (fisheye) cameras.

#[cfg(test)]
#[path = "../tests/common/calibrations.rs"]
#[expect(
    dead_code,
    reason = "shared with the surface and GPU tests of the next PR"
)]
mod calibrations;
pub mod contract;
