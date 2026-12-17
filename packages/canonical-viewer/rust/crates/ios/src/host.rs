//! `rerun_ios_main` and the C ABI the host app's overlay calls.

use std::ffi::{CStr, c_char};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use kornia_staging_vt::HwMode;
use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};
use re_video::DecodeHardwareAcceleration;
use re_viewer::external::parking_lot::Mutex;
use re_viewer::external::re_sdk_types::blueprint::components::PanelState;
use re_viewer::external::{eframe, egui};

use crate::launch::{LaunchConfig, resolve_target};

#[global_allocator]
static GLOBAL: re_memory::AccountingAllocator<std::alloc::System> =
    re_memory::AccountingAllocator::new(std::alloc::System);

fn process_rusage() -> (f64, f64) {
    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `ru` is a valid out-pointer to `libc::rusage` for `RUSAGE_SELF`.
    #[expect(unsafe_code)]
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return (0.0, 0.0);
    }
    // SAFETY: `getrusage` returned 0, initializing `ru`.
    #[expect(unsafe_code)]
    let ru = unsafe { ru.assume_init() };
    let cpu_s = ru.ru_utime.tv_sec as f64
        + f64::from(ru.ru_utime.tv_usec) * 1e-6
        + ru.ru_stime.tv_sec as f64
        + f64::from(ru.ru_stime.tv_usec) * 1e-6;
    // On Darwin/iOS, `ru_maxrss` is reported in bytes.
    let max_rss_mb = ru.ru_maxrss as f64 / (1024.0 * 1024.0);
    (cpu_s, max_rss_mb)
}

fn thermal_state() -> &'static str {
    let state = NSProcessInfo::processInfo().thermalState();
    match state {
        NSProcessInfoThermalState::Nominal => "nominal",
        NSProcessInfoThermalState::Fair => "fair",
        NSProcessInfoThermalState::Serious => "serious",
        NSProcessInfoThermalState::Critical => "critical",
        _ => "unknown",
    }
}

/// Commands from the overlay, run on the viewer's thread before its next frame.
enum BridgeCommand {
    Open(String),
    SetExtraInsets { top: f32, bottom: f32 },
}

static COMMANDS: Mutex<Vec<BridgeCommand>> = Mutex::new(Vec::new());
static EGUI_CTX: OnceLock<egui::Context> = OnceLock::new();

fn push(command: BridgeCommand) {
    COMMANDS.lock().push(command);
    if let Some(ctx) = EGUI_CTX.get() {
        ctx.request_repaint();
    }
}

/// Opens a gRPC URL (`rerun+http://…/proxy`) or a `.rrd`/`.rbl` (absolute path or `bundle:<file>`). Any thread.
///
/// # Safety
/// If `url` is non-null, it must point to a valid NUL-terminated C string for the duration of this call.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rerun_ios_open_url(url: *const c_char) {
    if url.is_null() {
        return;
    }
    // SAFETY: the caller passes a NUL-terminated string that lives for this call.
    let Ok(url) = unsafe { CStr::from_ptr(url) }.to_str() else {
        return;
    };
    push(BridgeCommand::Open(resolve_target(
        url,
        bundle_dir().as_deref(),
    )));
}

/// Reserves `top` and `bottom` points (beyond the OS safe area) for the host's overlay.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn rerun_ios_set_extra_insets(top: f32, bottom: f32) {
    let clean = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    push(BridgeCommand::SetExtraInsets {
        top: clean(top),
        bottom: clean(bottom),
    });
}

fn bundle_dir() -> Option<std::path::PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.to_path_buf())
}

/// [`re_viewer::App`] plus overlay commands and opt-in `--perf-log` telemetry.
struct IosViewerApp {
    inner: re_viewer::App,
    perf_log: bool,
    launch: Instant,
    window_start: Instant,
    frames_in_window: u32,
    last_cpu_s: f64,
}

impl IosViewerApp {
    fn drain_commands(&mut self, ctx: &egui::Context) {
        let pending = std::mem::take(&mut *COMMANDS.lock());
        for command in pending {
            match command {
                BridgeCommand::Open(target) => {
                    re_log::debug!("[ios] open {target}");
                    canonical_viewer::open_target(&self.inner, ctx, &target);
                }
                BridgeCommand::SetExtraInsets { top, bottom } => {
                    self.inner.set_extra_safe_area_insets(top, bottom);
                }
            }
        }
    }

    fn record_frame(&mut self) {
        if !self.perf_log {
            return;
        }
        self.frames_in_window += 1;
        let now = Instant::now();
        let elapsed = now.duration_since(self.window_start);
        if elapsed < Duration::from_secs(2) {
            return;
        }
        let (cpu_s, max_rss_mb) = process_rusage();
        let heap_mb = re_memory::accounting_allocator::global_allocs()
            .map_or(0.0, |s| s.size as f64 / (1024.0 * 1024.0));
        re_log::debug!(
            "[ios-perf] elapsed_s={:.1} fps={:.1} max_rss_mb={max_rss_mb:.1} rust_heap_mb={heap_mb:.1} cpu_pct={:.0} thermal={}",
            now.duration_since(self.launch).as_secs_f64(),
            f64::from(self.frames_in_window) / elapsed.as_secs_f64(),
            (cpu_s - self.last_cpu_s) / elapsed.as_secs_f64() * 100.0,
            thermal_state(),
        );
        self.last_cpu_s = cpu_s;
        self.frames_in_window = 0;
        self.window_start = now;
    }
}

impl eframe::App for IosViewerApp {
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        self.inner.clear_color(visuals)
    }

    fn persist_egui_memory(&self) -> bool {
        self.inner.persist_egui_memory()
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.inner.save(storage);
    }

    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.drain_commands(ctx);
        self.inner.logic(ctx, frame);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.record_frame();
        self.inner.ui(ui, frame);
    }
}

/// The app's entry point: call it from `main()`; it runs `UIKit` and never returns.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn rerun_ios_main() {
    let launch = Instant::now();
    if std::env::var_os("RUST_LOG").is_none() {
        // SAFETY: process start, before any thread exists.
        #[expect(unsafe_code)]
        unsafe {
            std::env::set_var(
                "RUST_LOG",
                "info,rerun_ios=debug,winit=error,wgpu_core=warn,wgpu_hal=warn,naga=warn",
            );
        }
    }
    re_log::setup_logging();
    canonical_viewer::install_hooks();

    let config = LaunchConfig::parse(std::env::args().skip(1), bundle_dir().as_deref());
    crate::videotoolbox::register(config.hw_mode == HwMode::RequireHardware);

    let video_hw_accel = match config.hw_mode {
        HwMode::Auto => DecodeHardwareAcceleration::Auto,
        HwMode::PreferHardware | HwMode::RequireHardware => {
            DecodeHardwareAcceleration::PreferHardware
        }
        HwMode::PreferSoftware => DecodeHardwareAcceleration::PreferSoftware,
    };

    // Below the iOS memory limit of a 4 GB device unless the host asks otherwise.
    let memory_limit_mb = config.memory_limit_mb.unwrap_or(1000);
    re_log::info!("[ios] canonical viewer: {config:?}");

    let main_thread_token = re_viewer::MainThreadToken::i_promise_i_am_on_the_main_thread();
    // run_native_app never returns on iOS (UIApplicationMain), so the runtime lives for the process.
    let runtime: &'static tokio::runtime::Runtime = Box::leak(Box::new(
        tokio::runtime::Runtime::new().expect("a tokio runtime"),
    ));
    let _guard = runtime.enter();
    let runtime_handle = re_viewer::AsyncRuntimeHandle::new_native(runtime.handle().clone());

    let mut startup_options = re_viewer::StartupOptions {
        persist_state: false,
        hide_welcome_screen: !config.urls_or_paths.is_empty(),
        check_for_updates_on_startup: Some(false),
        video_decoder_hw_acceleration: Some(video_hw_accel),
        ..Default::default()
    };
    if config.hide_panels {
        let panels = &mut startup_options.panel_state_overrides;
        panels.top = Some(PanelState::Hidden);
        panels.blueprint = Some(PanelState::Hidden);
        panels.selection = Some(PanelState::Hidden);
        panels.time = Some(PanelState::Collapsed);
    }

    let (last_cpu_s, _) = process_rusage();
    let result = re_viewer::run_native_app(
        main_thread_token,
        Box::new(move |cc| {
            EGUI_CTX.get_or_init(|| cc.egui_ctx.clone());
            if let Some(render_state) = &cc.wgpu_render_state {
                let info = render_state.adapter.get_info();
                re_log::info!("[ios] wgpu adapter {:?} ({:?})", info.name, info.backend);
            }
            let mut app = re_viewer::App::new(
                main_thread_token,
                // As main.rs: the Rerun release version, which the SDK checks when it connects.
                re_build_info::BuildInfo {
                    version: re_build_info::CrateVersion::LOCAL,
                    ..re_build_info::cargo_build_info!()
                },
                re_viewer::AppEnvironment::Custom("ios".to_owned()),
                startup_options,
                cc,
                None,
                runtime_handle,
            );
            app.app_options_mut().memory_limit =
                re_memory::MemoryLimit::from_bytes(memory_limit_mb * 1_000_000);
            // A local .rbl applies to the live gRPC recording only when it streams into the store hub directly.
            app.app_options_mut().use_viewer_catalog = false;
            for target in &config.urls_or_paths {
                canonical_viewer::open_target(&app, &cc.egui_ctx, target);
            }
            Ok(Box::new(IosViewerApp {
                inner: app,
                perf_log: config.perf_log,
                launch,
                window_start: Instant::now(),
                frames_in_window: 0,
                last_cpu_s,
            }))
        }),
        Some("metal"),
    );
    if let Err(err) = result {
        re_log::error!("[ios] the viewer exited with an error: {err}");
    }
}
