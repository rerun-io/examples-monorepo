//! The canonical viewer as an iOS static library.
//!
//! winit calls `UIApplicationMain` inside `EventLoop::run_app`, so the Xcode app's `main()` calls `rerun_ios_main`
//! (iOS only) and never gets control back. A native overlay (`SwiftUI` in a passthrough `UIWindow` above `winit`'s window)
//! drives the running viewer through the other `rerun_ios_*` functions. The host app defines three telemetry
//! functions this library calls: `rerun_ios_phys_footprint_bytes`, `rerun_ios_process_cpu_seconds` and
//! `rerun_ios_thermal_state` (`packages/slam-rs/apple/SlamViewer/main.m`).

pub mod launch;

#[cfg(target_os = "ios")]
mod host;
