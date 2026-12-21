//! The canonical Rerun viewer as an iOS static library (`librerun_ios.a`).
//!
//! Call [`host::rerun_ios_main`] from the host app's `main()` (it runs `UIKit` and never returns).
//! Any overlay controls can call [`host::rerun_ios_open_url`] and [`host::rerun_ios_set_extra_insets`]
//! from any thread.

pub mod launch;

#[cfg(target_os = "ios")]
pub mod host;

#[cfg(target_os = "ios")]
mod videotoolbox;
